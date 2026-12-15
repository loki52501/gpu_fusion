"""Hardware-aware flags. Writes results/hardware.json and STATE.md."""
from __future__ import annotations

import importlib.metadata as md
import importlib.util
import os
import pathlib
import shutil

from common import DIRS, MIN_VLLM, VLLM_PIN, append_log, gate, run, save_json, update_state


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def check_vllm_version() -> str:
    from packaging.version import Version

    v = _ver("vllm")
    print(f"installed vllm == {v}")
    if v is None:
        raise SystemExit("vllm is not installed. Run the Setup install cell.")
    if Version(v) < Version(MIN_VLLM):
        raise SystemExit(f"vllm {v} is older than the required {MIN_VLLM}. "
                         f"Run the Setup install cell (pins vllm=={VLLM_PIN}) and restart the session.")
    if v != VLLM_PIN:
        print(f"NOTE: vllm {v} is installed but this notebook is pinned to {VLLM_PIN}; "
              "the implementation check below decides whether the compiler phases can work.")
    return v


def qwen35_impl(arch: str = "Qwen3_5ForConditionalGeneration") -> dict:
    """Which Qwen3.5 implementation will this vLLM load on CUDA, and is it torch.compiled?

    Reads the model registry and the resolved source file without importing the
    model (no GPU work). vLLM <= 0.33 maps the architecture to
    vllm/model_executor/models/qwen3_5.py (decorated with @support_torch_compile);
    vLLM >= 0.34 maps it to the package vllm.models.qwen3_5, whose CUDA branch is
    the eager nvidia/model.py with no @support_torch_compile.
    """
    from vllm.model_executor.models import registry

    entry = registry._VLLM_MODELS.get(arch)
    if entry is None:
        return {"arch": arch, "found": False, "compiled": False}
    mod = entry[0] if entry[0].startswith("vllm.") else f"vllm.model_executor.models.{entry[0]}"
    spec = importlib.util.find_spec(mod)
    origin = pathlib.Path(spec.origin) if spec and spec.origin else None
    files = []
    if origin is not None:
        files.append(origin)
        nvidia = origin.parent / "nvidia" / "model.py"
        if origin.name == "__init__.py" and nvidia.exists():
            files.append(nvidia)   # the CUDA branch of the hardware-isolated package
    model_file = files[-1] if files else None
    src = model_file.read_text() if model_file else ""
    compiled = "@support_torch_compile" in src
    return {"arch": arch, "found": True, "module": mod,
            "model_file": str(model_file) if model_file else None,
            "compiled": compiled,
            "eager_hand_fused": mod.startswith("vllm.models.") and not compiled}


def detect() -> dict:
    q = run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
             "--format=csv,noheader,nounits"], quiet=True)
    if q.returncode != 0:
        raise SystemExit("No NVIDIA GPU visible. Runtime -> Change runtime type -> GPU.")
    name, mem_mb, cc, driver = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
    major, minor = (int(x) for x in cc.split("."))
    sm = major * 10 + minor
    vram_gb = round(int(mem_mb) / 1024, 1)

    if sm == 75:
        raise SystemExit("T4 not allowed for benchmarks")
    if sm < 80:
        raise SystemExit(f"sm_{sm} ({name}) is below sm_80; not allowed for benchmarks")

    nsys_path = shutil.which("nsys")
    nsys_ver = None
    if nsys_path:
        p = run([nsys_path, "--version"], quiet=True)
        nsys_ver = (p.stdout or p.stderr).strip().splitlines()[0] if p.returncode == 0 else None

    # Capability flags (see README_REFERENCES.md for sources):
    #  sm_80 A100: no FP8 tensor cores, no PDL
    #  sm_89 L4:   FP8 yes, PDL no
    #  sm_90 H100 / sm_100+ / sm_120 (RTX PRO 6000 Blackwell): FP8 yes, PDL yes
    fp8 = sm >= 89
    pdl = sm >= 90   # matches vllm/platforms/cuda.py is_arch_support_pdl(): major >= 9
    big = vram_gb >= 40
    concurrencies = [1, 4, 16, 32] + ([64, 128] if big else [])

    hw = {
        "gpu_name": name, "sm": sm, "compute_capability": cc, "vram_gb": vram_gb,
        "driver": driver,
        "vllm": _ver("vllm"), "torch": _ver("torch"), "triton": _ver("triton"),
        "nsys": nsys_ver, "nsys_path": nsys_path,
        "flags": {
            "fp8": fp8, "pdl": pdl, "big_vram": big,
            "concurrencies": concurrencies,
            "colocate_stock_and_tuned": big,
            "colocated_gpu_memory_utilization": 0.4 if big else None,
        },
    }
    return hw


def summary_line(hw: dict) -> str:
    f = hw["flags"]
    cols = [
        ("GPU", hw["gpu_name"]), ("sm", hw["sm"]), ("VRAM GB", hw["vram_gb"]),
        ("vllm", hw["vllm"]), ("torch", hw["torch"]), ("triton", hw["triton"]),
        ("nsys", "yes" if hw["nsys"] else "no"), ("FP8", f["fp8"]), ("PDL", f["pdl"]),
        ("conc", ",".join(map(str, f["concurrencies"]))),
        ("co-locate", f"yes@0.4" if f["colocate_stock_and_tuned"] else "no (sequential)"),
    ]
    head = " | ".join(f"{k:^{max(len(k), len(str(v)))}}" for k, v in cols)
    row = " | ".join(f"{str(v):^{max(len(k), len(str(v)))}}" for k, v in cols)
    return head + "\n" + row


def main() -> dict:
    v = check_vllm_version()
    hw = detect()
    impl = qwen35_impl()
    hw["qwen35_impl"] = impl
    print(summary_line(hw))
    print("Qwen3.5 implementation this vLLM will load:", impl)
    save_json(DIRS["results"] / "hardware.json", hw)
    update_state({"hardware": hw})
    append_log("Hardware", [f"`{k}` = {v}" for k, v in hw.items() if k != "flags"]
               + [f"flags = {hw['flags']}"])
    gate("hardware_allowed", True, f"{hw['gpu_name']} sm_{hw['sm']} vllm {v}")
    ok = gate("qwen35_impl_is_torch_compiled", impl.get("compiled", False),
              f"{impl.get('module')} -> {impl.get('model_file')}")
    if not ok and os.environ.get("CORAL_ALLOW_UNCOMPILED") != "1":
        raise SystemExit(
            f"vllm {v} loads Qwen3.5 from {impl.get('model_file')}, which is not torch.compiled "
            "(vLLM >= 0.34 uses an eager, hand-fused implementation on CUDA). Fusion passes, "
            "PassConfig and the custom pass cannot take effect, so Phases 2-4 would only measure "
            f"stock vs stock. Rerun the Setup install cell to get vllm=={VLLM_PIN}, then "
            "Runtime -> Restart session. (Set CORAL_ALLOW_UNCOMPILED=1 to continue anyway.)")
    return hw


if __name__ == "__main__":
    main()
