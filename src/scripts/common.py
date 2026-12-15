"""Shared helpers for the Coral Bricks compiler demo.

Everything the notebook needs to survive a Colab reset lives on Google Drive
under ROOT. STATE.md holds a machine-readable JSON block (so a fresh runtime can
recover what earlier phases found) followed by an append-only human log.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import pathlib
import shlex
import signal
import subprocess
import time

ROOT = pathlib.Path(os.environ.get("CORAL_ROOT", "/content/drive/MyDrive/compiler_demo"))
SUBDIRS = ["scripts", "passes", "profiles", "results", "demo", "cache", "logs"]
DIRS = {k: ROOT / k for k in SUBDIRS}
STATE_PATH = ROOT / "STATE.md"

PRIMARY_MODEL = "Qwen/Qwen3.5-0.8B"
FALLBACK_MODEL = "Qwen/Qwen3-0.6B"
PORT_TIER1, PORT_STOCK, PORT_TUNED = 8010, 8000, 8001
MIN_VLLM = "0.17.0"
CLEAN_GPU_MB = 500

# vLLM 0.35 auto-enables "breakable CUDA graphs" for Qwen3.5 on NVIDIA, which sets
# compilation mode to NONE: no torch.compile, no Inductor, no fusion passes (built-in
# or custom). See vllm/config/vllm.py _QWEN3_5_ARCHITECTURES (L88-97),
# default_breakable_cudagraph_architectures (L144-176), _maybe_enable_breakable_cudagraph
# (L931-955). Every compile-based config therefore runs with this opt-out; true stock
# (no env) stays the baseline.
COMPILE_ENV = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}


def with_compile(env: dict | None = None) -> dict:
    return {**COMPILE_ENV, **(env or {})}

_BEGIN = "<!-- STATE_JSON_BEGIN"
_END = "STATE_JSON_END -->"


def ensure_dirs() -> None:
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    (DIRS["cache"] / "inductor").mkdir(exist_ok=True)
    (DIRS["cache"] / "vllm").mkdir(exist_ok=True)


def now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# --------------------------------------------------------------------------- state
def _split_state_file() -> tuple[dict, str]:
    if not STATE_PATH.exists():
        return {}, ""
    text = STATE_PATH.read_text()
    if _BEGIN in text and _END in text:
        head, rest = text.split(_BEGIN, 1)
        blob, log = rest.split(_END, 1)
        try:
            return json.loads(blob), log
        except json.JSONDecodeError:
            return {}, log
    return {}, text


def load_state() -> dict:
    return _split_state_file()[0]


def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def save_state(state: dict) -> None:
    _, log = _split_state_file()
    if not log.strip():
        log = "\n\n## Log\n"
    body = (
        "# Coral Bricks compiler demo: STATE\n\n"
        "Machine-readable state below (do not hand-edit unless you know why); "
        "human log after it.\n\n"
        f"{_BEGIN}\n{json.dumps(state, indent=2, sort_keys=True, default=str)}\n{_END}"
        f"{log}"
    )
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(STATE_PATH)


def update_state(patch: dict) -> dict:
    st = load_state()
    _deep_merge(st, patch)
    save_state(st)
    return st


def append_log(section: str, lines: list[str] | str) -> None:
    """Append exact commands / hardware / gates / raw metrics to STATE.md."""
    if isinstance(lines, str):
        lines = [lines]
    st, log = _split_state_file()
    if not STATE_PATH.exists():
        save_state({})
        st, log = _split_state_file()
    block = f"\n### [{now()}] {section}\n" + "\n".join(f"- {l}" for l in lines) + "\n"
    with STATE_PATH.open("a") as f:
        f.write(block)


def gate(name: str, ok: bool, detail: str = "") -> bool:
    """Print and persist a PASS/FAIL exit gate."""
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" :: {detail}" if detail else ""))
    update_state({"gates": {name: {"ok": bool(ok), "detail": detail, "at": now()}}})
    return ok


def require_state(*keys: str) -> dict:
    """Stop with a clear message if an earlier phase hasn't recorded what we need."""
    st = load_state()
    missing = []
    for k in keys:
        cur = st
        for part in k.split("."):
            if not isinstance(cur, dict) or part not in cur:
                missing.append(k)
                break
            cur = cur[part]
    if missing:
        raise SystemExit(
            f"STATE.md is missing {missing}. Run the section that produces it first "
            f"(Setup -> hardware cell -> earlier phases)."
        )
    return st


# --------------------------------------------------------------------------- shell
def run(cmd, timeout: float | None = None, env: dict | None = None, check: bool = False,
        quiet: bool = False) -> subprocess.CompletedProcess:
    if isinstance(cmd, str):
        shell, printable = True, cmd
    else:
        shell, printable = False, " ".join(shlex.quote(str(c)) for c in cmd)
        cmd = [str(c) for c in cmd]
    if not quiet:
        print(f"$ {printable}")
    full_env = os.environ.copy()
    if env:
        full_env.update({k: str(v) for k, v in env.items()})
    p = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout,
                       env=full_env)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {printable}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p


def gpu_used_mb() -> int:
    p = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], quiet=True)
    if p.returncode != 0:
        raise RuntimeError("nvidia-smi failed: is this a GPU runtime?\n" + p.stderr)
    return max(int(x.strip()) for x in p.stdout.strip().splitlines() if x.strip())


def kill_servers(wait_s: int = 90) -> None:
    """Kill any stray `vllm serve` (and nsys wrappers around it)."""
    # list form (no shell): a `sh -c 'pkill -f "vllm serve"'` would match its own parent shell
    run(["pkill", "-f", "vllm serve"], quiet=True)
    run(["pkill", "-f", "nsys profile"], quiet=True)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if run(["pgrep", "-f", "vllm serve"], quiet=True).returncode != 0 and gpu_used_mb() < CLEAN_GPU_MB:
            return
        time.sleep(2)
    run(["pkill", "-9", "-f", "vllm serve"], quiet=True)
    time.sleep(5)


def assert_clean_gpu(label: str = "") -> int:
    """Pre-benchmark ritual: kill stray servers, then nvidia-smi must show < 500 MB used."""
    kill_servers()
    used = gpu_used_mb()
    ok = used < CLEAN_GPU_MB
    print(f"[{'PASS' if ok else 'FAIL'}] clean GPU before {label or 'benchmark'}: {used} MB used (< {CLEAN_GPU_MB} MB required)")
    if not ok:
        raise SystemExit(
            f"GPU still has {used} MB in use. Something other than vllm serve holds memory "
            "(a previous notebook cell that imported torch on the GPU?). Restart the session "
            "or free it, then rerun."
        )
    return used


def model_from_state(st: dict | None = None) -> str:
    st = st if st is not None else load_state()
    return st.get("model", PRIMARY_MODEL)


def vllm_env(extra: dict | None = None) -> dict:
    env = {
        "TORCHINDUCTOR_CACHE_DIR": str(DIRS["cache"] / "inductor"),
        "VLLM_CACHE_ROOT": str(DIRS["cache"] / "vllm"),
        "PYTHONPATH": f"{DIRS['passes']}:{ROOT}:{DIRS['scripts']}:" + os.environ.get("PYTHONPATH", ""),
    }
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env


def save_json(path: pathlib.Path, obj) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def load_json(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())
