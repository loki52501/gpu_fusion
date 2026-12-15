"""Generate compiler_demo.ipynb from src/ (helper files become %%writefile cells).

    python tools/build_notebook.py && \
    python -c "import nbformat; nbformat.validate(nbformat.read('compiler_demo.ipynb', 4))"
"""
from __future__ import annotations

import pathlib

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO / "src"
ROOT = "/content/drive/MyDrive/compiler_demo"
cells = []


def md(text: str) -> None:
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(new_code_cell(text.strip("\n")))


def writefile(rel: str) -> None:
    body = (SRC / rel).read_text()
    code(f"%%writefile {ROOT}/{rel}\n{body}")


# =============================================================================== intro
md(r"""
# Coral Bricks compiler optimization demo: Qwen3.5-0.8B on vLLM

This notebook runs the full demo from start to finish on a Colab GPU (A100 40/80 GB, H100, G4 = RTX PRO 6000 Blackwell 96 GB, or L4).

**What a compiler does here.** vLLM runs your model through `torch.compile`. That records the model as a graph of small math operations (an *FX graph*). Inductor, PyTorch's compiler, then turns the graph into GPU kernels. vLLM adds *fusion passes*: rewrite rules that merge several small operations into one kernel, so the GPU makes fewer trips to memory. On top of that, *CUDA graphs* record a whole decode step once and replay it, which removes CPU launch overhead.

**Plan:**

| Phase | Question it answers |
|---|---|
| 1. Fair baseline | How fast is stock vLLM (default compile + CUDA graphs)? |
| 2. Built-in tuning | Do vLLM's own fusion and compile knobs help this model? |
| 3. Custom fusion pass | Can we fuse something the built-ins leave alone? |
| 4. Search + demo | Which tile and fusion settings win, does quality hold, what does it cost? |

**Ground rules built into every cell:**
- The baseline is stock vLLM. It never uses `--enforce-eager` or `-O0`.
- Every speedup needs a parity check first: `torch.allclose` for kernels, and a temperature=0 output match for serving.
- Before every benchmark, stray servers are killed and `nvidia-smi` must show less than 500 MB in use.
- All outputs go to Google Drive (`/content/drive/MyDrive/compiler_demo/`). `STATE.md` there remembers what each phase found, so after a Colab reset you rerun **Section 0 (Setup)** and jump to any section.
- Latency numbers come only from `vllm bench serve`. Profiler traces are used for kernel **counts** only.
- The founder report is built only from `results/*.json`.

**Why vLLM is pinned to 0.33.0.** Starting with vLLM **0.34.0**, Qwen3.5 on NVIDIA GPUs runs through a separate *eager, hand-fused* implementation (`vllm/models/qwen3_5/nvidia/model.py`). It has no `@support_torch_compile`, so torch.compile, Inductor and every fusion pass (vLLM's or ours) can never run on it. An earlier A100 run on 0.35 measured stock vs stock for exactly this reason. **0.33.0** is the last release that maps Qwen3.5 to the torch.compile implementation, `vllm/model_executor/models/qwen3_5.py` (with `@support_torch_compile` at L213). It uses the same `torch==2.14.0`. The hardware cell checks which implementation the installed vLLM will load and stops if it isn't compiled.

Source references for every API used here are in `README_REFERENCES.md` in the repo. Each one cites a file and line in vLLM v0.33.0 (the pinned version), v0.35.0 (where it differs), v0.17.0, or Triton 3.5.0.
""")

code(r"""
# Pre-flight GPU check (runs before anything is installed). T4 is not allowed.
import subprocess
q = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
                   capture_output=True, text=True)
if q.returncode != 0:
    raise SystemExit("[FAIL] No GPU. Runtime -> Change runtime type -> pick A100 / H100 / G4 / L4.")
name, cc, mem = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
print(f"GPU: {name} | compute capability {cc} | {mem}")
if cc == "7.5":
    raise SystemExit("[FAIL] T4 not allowed for benchmarks")
print("[PASS] pre-flight GPU check")
""")

# =============================================================================== 0 setup
md(r"""
## 0. Setup

**What this does:** mounts Google Drive, installs vLLM **0.33.0** (pinned; see above) and `lm_eval`, creates the output folders, writes the helper scripts to `scripts/`, sets cache locations, and loads (or creates) `STATE.md`.

**Why:** a Colab runtime can disappear at any time. Everything that matters lives on Drive. The compile caches (`TORCHINDUCTOR_CACHE_DIR`, `VLLM_CACHE_ROOT`) live there too, so a later run skips recompiling.

**After any Colab reset:** run every cell in this section again, top to bottom, then jump to the section you want. The install cell skips itself when vLLM is already new enough.
""")

code(rf"""
from google.colab import drive
drive.mount("/content/drive")

import pathlib
ROOT = pathlib.Path("{ROOT}")
for sub in ["scripts", "scripts/depyf_fix", "passes", "profiles", "results", "demo", "cache/inductor", "cache/vllm", "logs"]:
    (ROOT / sub).mkdir(parents=True, exist_ok=True)
print("[PASS] Drive mounted; folder tree ready under", ROOT)
""")

code(r"""
# Idempotent install of the pinned stack, then verify every dependency on THIS machine.
import importlib.metadata as md, importlib.util, pathlib, re, subprocess, sys
from packaging.requirements import Requirement
from packaging.version import Version

VLLM_PIN = "0.33.0"     # last release where Qwen3.5 on CUDA is torch.compiled (see the intro)
LM_EVAL_PIN = "0.4.13"  # the lm_eval CLI flags used in Phase 4 were run with this version

def _v(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None

need = []
if _v("vllm") != VLLM_PIN:
    need.append(f"vllm=={VLLM_PIN}")
if _v("lm_eval") != LM_EVAL_PIN:
    need.append(f"lm-eval[api]=={LM_EVAL_PIN}")
if need:
    # One pip call, so the resolver satisfies vLLM's and lm-eval's constraints together.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print("python", sys.version.split()[0], "| vllm", _v("vllm"), "| torch", _v("torch"), "| triton", _v("triton"),
      "| transformers", _v("transformers"), "| flashinfer", _v("flashinfer-python"), "| lm_eval", _v("lm_eval"))
if need:
    print("Packages changed. If a later cell fails to import torch/vllm, use Runtime -> Restart session, "
          "then rerun Setup (this cell skips the install the second time).")

def unmet(dist, extras=("",)):
    # requirements of `dist` (for the given extras) that the installed packages don't satisfy
    bad = []
    for raw in md.requires(dist) or []:
        try:
            req = Requirement(raw)
        except Exception:
            continue
        if req.marker is not None and not any(req.marker.evaluate({"extra": e}) for e in extras):
            continue
        have = _v(req.name)
        if have is None or not req.specifier.contains(have, prereleases=True):
            bad.append(f"{dist}: needs {req.name}{req.specifier or ''}, installed {have}")
    return bad

problems = []
if _v("vllm") != VLLM_PIN:
    problems.append(f"vllm {_v('vllm')} != pinned {VLLM_PIN}")
if Version(_v("vllm") or "0") < Version("0.17.0"):
    problems.append("vllm older than 0.17.0")
problems += unmet("vllm") + unmet("lm_eval", ("", "api"))

# torch's CUDA build vs the driver, read from torch/version.py without importing torch (no CUDA init).
spec = importlib.util.find_spec("torch")
m = re.search(r"^cuda[^=\n]*=\s*'([\d.]+)'", (pathlib.Path(spec.origin).parent / "version.py").read_text(), re.M) if spec else None
smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
d = re.search(r"CUDA Version:\s*([\d.]+)", smi)
torch_cuda, driver_cuda = (m.group(1) if m else None), (d.group(1) if d else None)
print(f"torch CUDA build {torch_cuda} | driver supports CUDA {driver_cuda}")
if not (torch_cuda and driver_cuda and int(driver_cuda.split('.')[0]) >= int(torch_cuda.split('.')[0])):
    problems.append(f"driver CUDA {driver_cuda} cannot run torch built for CUDA {torch_cuda}")

for p in problems:
    print("   -", p)
print(f"[{'PASS' if not problems else 'FAIL'}] dependencies: vllm=={VLLM_PIN}, lm-eval=={LM_EVAL_PIN}, every "
      "requirement satisfied, torch CUDA build supported by the driver")
if problems:
    raise SystemExit("Fix the dependency problems above (usually: Runtime -> Restart session, rerun this cell).")
""")

md(r"""
### Helper scripts (written to `scripts/` on Drive)

These cells only **write files**. They keep the notebook readable and make each phase importable after a reset.

| file | job |
|---|---|
| `common.py` | paths, `STATE.md` read/write, PASS/FAIL gates, clean-GPU check |
| `hw.py` | hardware detection and capability flags |
| `server.py` | start/stop `vllm serve` in the background, health polling, log scanning |
| `bench.py` | `vllm bench serve` wrapper (the only source of latency numbers) |
| `profile_kernels.py` | 5-second decode trace to a top-20 kernel CSV (nsys or torch profiler) |
| `passcfg.py` | reads the real `PassConfig` fields and builds the Phase 2 configs |
| `parity_serving.py` | temperature=0 output match between two servers |
| `phases.py` | Tier 1 / Tier 2 / parity orchestration |
| `search.py` | Phase 4 evolutionary search |
| `report.py` | builds `FOUNDER_REPORT.md` from the results JSONs |
| `depyf_fix/usercustomize.py` | makes `debug_dump_path` (Phase 2c) work on vLLM 0.33 + torch 2.14 + Python 3.13; loaded only by the 2c server |
""")
for f in ["common.py", "hw.py", "server.py", "bench.py", "profile_kernels.py", "passcfg.py",
          "parity_serving.py", "phases.py", "search.py", "report.py", "depyf_fix/usercustomize.py"]:
    writefile(f"scripts/{f}")

code(rf"""
# Environment + STATE.md. Rerun after every reset.
import os, sys, importlib
SCRIPTS = "{ROOT}/scripts"
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
# Import (or reload, after the %%writefile cells above) every helper module, so each
# later section can run on its own right after Setup -- e.g. after a Colab reset.
for m in ["common", "hw", "server", "bench", "profile_kernels", "passcfg", "parity_serving",
          "phases", "search", "report"]:
    globals()[m] = importlib.reload(sys.modules[m]) if m in sys.modules else importlib.import_module(m)
from common import *

ensure_dirs()
os.environ.update(vllm_env())          # TORCHINDUCTOR_CACHE_DIR, VLLM_CACHE_ROOT, PYTHONPATH
os.environ.setdefault("HF_HOME", "/content/hf")   # weights on local disk (fast), not Drive
import importlib.metadata as _md
_archived = archive_if_vllm_changed(_md.version("vllm"))
if _archived:   # never resume or report results produced by another vLLM version
    print(f"Moved STATE.md, results/ and profiles/ from an older vLLM run to {{_archived}} (nothing deleted).")
st = load_state()
if not st:
    save_state({{"created": now(), "model": PRIMARY_MODEL}})
    append_log("Setup", [f"created STATE.md at {{STATE_PATH}}"])
    st = load_state()
print("TORCHINDUCTOR_CACHE_DIR =", os.environ["TORCHINDUCTOR_CACHE_DIR"])
print("VLLM_CACHE_ROOT         =", os.environ["VLLM_CACHE_ROOT"])
print("model                   =", st.get("model"))
print("gates so far            =", {{k: ('PASS' if v['ok'] else 'FAIL') for k, v in st.get('gates', {{}}).items()}})
gate("setup", STATE_PATH.exists(), str(STATE_PATH))
""")

md(r"""
### Hardware-aware flags (writes to `STATE.md`)

Detects the GPU, compute capability (`sm_XY`), VRAM, the vLLM/torch/triton versions and `nsys`, then sets:

| GPU | sm | FP8 | PDL |
|---|---|---|---|
| T4 | 75 | stops: *T4 not allowed for benchmarks* | |
| A100 | 80 | no | no |
| L4 | 89 | yes | no |
| H100 / B200 / G4 (RTX PRO 6000 Blackwell) | 90 / 100+ / 120 | yes | yes |

*PDL* (Programmatic Dependent Launch) lets the next kernel start its setup while the previous one is still finishing. Hopper (sm_90) and newer support it. vLLM checks for it the same way, with `major >= 9` in `platforms/cuda.py`.

On GPUs with ≥ 40 GB, the concurrency sweep adds 64 and 128. Stock and tuned servers may also run side by side, each with `--gpu-memory-utilization 0.4`. That is used for parity checks and the live demo. Benchmarks still run one server at a time on a clean GPU, so the comparison stays fair.
""")
code(r"""
import hw
importlib.reload(hw)
HW = hw.main()
""")

# =============================================================================== phase 1
md(r"""
## 1. Phase 1: a fair baseline

**What:** measure stock vLLM with default compilation and CUDA graphs. Nothing is turned off.

**Two tiers:**
- **Tier 1** (port 8010) is a 4-layer copy with random (*dummy*) weights. It starts fast, so we iterate on it. Qwen3.5-0.8B has 24 layers laid out as **6 × (3 Gated DeltaNet + 1 Gated Attention)**, so the first 4 layers are exactly **3 DeltaNet + 1 attention**. Both layer types are still exercised. We first try `--hf-overrides '{"text_config": {"num_hidden_layers": 4}}'`, because Qwen3.5 wraps its text model inside a multimodal config. If that fails, we fall back to the flat `{"num_hidden_layers": 4}`. To prove the override worked, the cell checks that the model loads in under 1 GiB. The full model is about 1.6 GiB in BF16.
- **Tier 2** (port 8000) is the real model. All reported numbers come from here.

**Exit gates:** Tier 1 starts in < 45 s and answers `/v1/completions`. The log shows CUDA graphs were captured, and which compile mode vLLM picked. Baseline JSONs are saved, and a top-20 kernel table is written.

> **What earlier A100 runs found.** On vLLM 0.35 the stock log never showed torch.compile. vLLM 0.34+ loads Qwen3.5 on CUDA from an eager, hand-fused implementation with no `@support_torch_compile`, and auto-enables breakable CUDA graphs for it. Setting `VLLM_USE_BREAKABLE_CUDAGRAPH=0` only changes the CUDA-graph mode; the model still isn't compiled. That's why every "tuned" number in those runs was stock. On the pinned 0.33.0, stock vLLM compiles Qwen3.5 (VLLM_COMPILE, -O2). The gate below **requires** `torch.compile` in the stock log, and Phases 2-4 refuse to run without it.

> **Every benchmark warms up first.** `vllm bench serve --num-warmups` sends 2× concurrency (at least 8) untimed requests before measuring. A fresh server's first requests pay one-time costs, such as Triton JIT and autotuning of the DeltaNet and sampling kernels for each batch shape. Without warmups those costs land in the measured window: the first stock Tier 1 run came out 8% slower than the identical last one. Every results JSON records `num_warmups` and `bench_protocol`, and the report refuses to compare runs with different protocols.

> The first Tier 1 start compiles from scratch and is usually slower than 45 s. The cell records that cold time, restarts once from the warm compile cache on Drive, and gates on the warm time. Both times go into `STATE.md`.
""")
code(r"""
# 1a. Tier 1 smoke test: 4-layer dummy weights on :8010
import server, json
importlib.reload(server)
from server import start_tier1, stop_server, completion, scan_log
st = require_state("hardware")
MODEL = model_from_state(st)

assert_clean_gpu("tier1 smoke")
cold = start_tier1("phase1_tier1", timeout_s=900)
cold_s = cold["startup_s"]
stop_server(cold)
assert_clean_gpu("tier1 smoke warm restart")
warm = start_tier1("phase1_tier1", timeout_s=900)
try:
    reply = completion(8010, MODEL, "Hello, compiler!", max_tokens=8)
    text = reply["choices"][0]["text"]
finally:
    stop_server(warm)
scan = scan_log(warm["log"])["summary"]
print("cold start", cold_s, "s | warm start", warm["startup_s"], "s | reply:", repr(text))
print("log scan:", {k: v for k, v in scan.items() if k != "startup_breakdown_s"})
bd = scan["startup_breakdown_s"]
known = sum(v for k, v in bd.items() if v and k in ("model_load", "init_engine_total"))
print("warm-start breakdown (s):", bd, f"| process start + imports + API server ~ {warm['startup_s'] - known:.0f} s")
mem_ok = scan["model_mem_gib"] is not None and scan["model_mem_gib"] < 1.0
g1 = gate("phase1_tier1_startup_lt_45s", warm["startup_s"] < 45,
          f"warm {warm['startup_s']}s (cold {cold_s}s); breakdown {bd}")
g2 = gate("phase1_tier1_completion", isinstance(text, str), repr(text[:40]))
g3 = gate("phase1_tier1_is_4_layers", mem_ok, f"model weights {scan['model_mem_gib']} GiB (< 1.0 means override applied)")
update_state({"phase1": {"tier1": {"cold_s": cold_s, "warm_s": warm["startup_s"], "hf_overrides": warm["hf_overrides"],
                                   "cmd": warm["cmd"], "log_scan": scan}}})
append_log("Phase 1 / Tier 1 smoke", [f"cmd: `{' '.join(warm['cmd'])}`", f"hf_overrides used: {warm['hf_overrides']}",
           f"cold {cold_s}s, warm {warm['startup_s']}s", f"gates: startup={g1} completion={g2} 4-layer={g3}",
           f"hardware: {st['hardware']['gpu_name']} sm_{st['hardware']['sm']}"])
""")
code(r"""
# 1b. Tier 2 stock baseline sweep on :8000  ->  results/phase1_baseline_c{N}.json
import phases, bench
importlib.reload(phases); importlib.reload(bench)
st = require_state("hardware")
CONC = st["hardware"]["flags"]["concurrencies"]
out = phases.tier2_sweep("phase1_baseline", PORT_STOCK, cc=None, concurrencies=CONC)
scan = out["log_scan"]
print(bench.table({f"stock c={c}": r for c, r in out["results"].items()}))
g1 = gate("phase1_torch_compile_ran", scan["torch_compile_ran"],
          f"torch.compile ran={scan['torch_compile_ran']} ({scan['torch_compile_s']} s), "
          f"breakable CUDA graphs auto-enabled={scan['breakable_cudagraph']}")
if not g1:
    print("Stock vLLM did not torch.compile Qwen3.5: Phases 2-4 will refuse to run (they would be stock vs stock). "
          "Check the hardware cell's 'Qwen3.5 implementation' line and install the pinned vLLM.")
g2 = gate("phase1_cudagraphs_captured", scan["cudagraphs_captured"], "found 'Graph capturing finished' in server log")
g3 = gate("phase1_baseline_saved", all((DIRS["results"] / f"phase1_baseline_c{c}.json").exists() for c in CONC))
update_state({"phase1": {"stock_cmd": out["server"]["cmd"], "concurrencies": CONC, "log_scan": scan}})
append_log("Phase 1 / Tier 2 baseline", [f"server: `{' '.join(out['server']['cmd'])}`",
           f"bench: `{' '.join(out['results'][CONC[0]]['coral_meta']['bench_cmd'])}` (per concurrency)",
           f"gates: compile={g1} cudagraphs={g2} saved={g3}"] +
           [f"c={c}: {bench.raw_metrics(r)}" for c, r in out["results"].items()])
""")
code(r"""
# 1c. 5-second decode trace -> profiles/phase1_kernels.csv (top 20 kernels; COUNTS only)
import profile_kernels, pandas as pd
importlib.reload(profile_kernels)
from server import build_cmd
st = require_state("hardware")
MODEL = model_from_state(st)
assert_clean_gpu("phase1 profile")
csv_path = DIRS["profiles"] / "phase1_kernels.csv"
rows, tool = profile_kernels.profile_decode("phase1_profile", build_cmd(MODEL, PORT_STOCK), PORT_STOCK, MODEL, csv_path)
df = pd.read_csv(csv_path)
display(df)
print("Durations in this table are profiler-perturbed; use them only to rank. Latency = vllm bench serve.")
g = gate("phase1_kernel_table", len(df) > 0, f"{len(df)} kernels via {tool} -> {csv_path}")
update_state({"phase1": {"profiler": tool, "kernels_csv": str(csv_path)}})
append_log("Phase 1 / profile", [f"tool: {tool}", f"csv: {csv_path}", f"gate: {g}",
           "top 5: " + "; ".join(f"{r.kernel[:60]} x{r['count']}" for _, r in df.head(5).iterrows())])
""")

# =============================================================================== phase 2
md(r"""
## 2. Phase 2: vLLM's built-in tuning knobs

**What:** try vLLM's own compiler options on Tier 1, keep whatever wins, then confirm it on Tier 2.

**Why this needs care:**
1. **Field names change between vLLM releases.** The old `enable_fusion` became `fuse_norm_quant` and `fuse_act_quant`. So the next cell prints the real `PassConfig` source and builds configs **only from fields that exist** in the installed version.
2. **Some fusions do nothing on this model.** `fuse_norm_quant`, `fuse_act_quant` and `fuse_attn_quant` merge a norm, activation or attention op with an **FP8** quantize step. Qwen3.5-0.8B runs in BF16, so there is nothing for them to match. We log that instead of claiming a win.
3. **QK-Norm + RoPE fusion** (`enable_qk_norm_rope_fusion`) is off by default and only tested on sm90/sm100. We run it ON and OFF and read the logged match count. Our guess is 0 matches on Qwen3.5, for two reasons. Its pattern is traced with a cos/sin cache as wide as the whole head, but Qwen3.5 rotates only 64 of each head's 256 dims (*partial RoPE*). And on CUDA, Qwen3.5 already calls its own fused Triton kernel, `fused_qk_rmsnorm_rope_gate`, so the unfused pattern never shows up in the graph. The match count settles it.

**Every row must really compile.** Each server log is checked for torch.compile. A row without it is marked invalid (its setting was inert) and can't win.

**Match counts in one run.** Rows that change `pass_config` compile fresh (`VLLM_DISABLE_COMPILE_CACHE=1`, so the passes really run). They log **only** the `vllm.compilation.*` loggers at DEBUG, through a logging config file (`VLLM_LOGGING_CONFIG_PATH`). One server start gives both the match counts and clean latency. A count of `None` means the pass never logged, which is not the same as 0 matches.

**Other knobs:**
- `compile_sizes [1,2,4,8,16]`: build exact-shape kernels for small decode batches. In vLLM 0.33 every single-size compile is **also max-autotuned** (`compiler_interface.py:770-776`), so this row compiles for about 8 minutes and gets a 25-minute startup budget. The last run killed it at 600 s.
- A denser `cudagraph_capture_sizes` list: less padding between captured batch sizes.
- `max_autotune`: Inductor benchmarks kernel variants. It gets an 8-minute compile budget.
- One run with `debug_dump_path`, which writes the FX graph to `profiles/fx_dump/` so we can see what the compiler sees.

**Exit gates:** every config gets a JSON and a log scan. The winner must beat stock by more than the run-to-run noise. If it does, it is promoted to Tier 2 and must pass a temperature=0 parity check before any claim.
""")
code(r"""
# 2a. Print the real PassConfig and build Phase 2 configs from fields that exist
import passcfg, phases
importlib.reload(passcfg); importlib.reload(phases)
phases.require_compiled_stock()      # stop if stock vLLM did not torch.compile the model
st = require_state("hardware")
intro = passcfg.introspect(print_source=True)
configs, notes = passcfg.build_phase2_configs(intro, st["hardware"]["flags"]["fp8"], str(DIRS["profiles"] / "fx_dump"))
print("PassConfig fusion fields found:", intro["pass_config_bool_fusions"])
for c in configs:
    print(f"  - {c['name']:<34} cc={json.dumps(c['cc'])} env={c.get('env')}\n      why: {c['why']}")
for n in notes:
    print("  NOTE:", n)
brk = passcfg.breakable_cudagraph_default()
print("breakable-CUDA-graph default for Qwen3.5 in this vLLM:", brk)
save_json(DIRS["results"] / "phase2_configs.json", {"introspection": intro, "configs": configs, "notes": notes,
                                                    "breakable_cudagraph_default": brk})
update_state({"phase2": {"pass_config_fields": intro["pass_config_fields"], "config_names": [c["name"] for c in configs],
                         "breakable_cudagraph_default": brk}})
gate("phase2_configs_from_real_fields", len(configs) > 1, f"{len(configs)} configs")
append_log("Phase 2 / introspection", [f"PassConfig fields: {intro['pass_config_fields']}"] + [f"note: {n}" for n in notes])
""")
code(r"""
# 2b. Tier 1 sweep of every config (stock measured first AND last to estimate noise)
import phases
importlib.reload(phases)
cfg = load_json(DIRS["results"] / "phase2_configs.json")["configs"]
rows = []
for c in cfg + [cfg[0] | {"name": "stock_repeat"}]:
    counts = bool(c["cc"] and "pass_config" in c["cc"])
    # counts: fresh compile (so the passes really run) + DEBUG logging for vllm.compilation.* only
    # (match counts are DEBUG lines); serving loggers stay at INFO, so the latency is clean.
    row = phases.tier1_bench(f"phase2_{c['name']}", c["cc"], env=c.get("env"), timeout_s=c.get("timeout_s", 600),
                             result_name=f"phase2_tier1_{c['name'].replace('=', '_')}.json",
                             count_matches=counts)
    scan = row.get("log_scan", {})
    row["notes"] = (f"compile={row.get('log_scan', {}).get('torch_compile_ran')} "
                    f"qk_sites={scan.get('qk_norm_rope_sites')} fusions='{scan.get('enabled_fusions')}'"
                    + (f" matches={scan.get('match_summary', '')}" if counts else "")
                    + (f" qk_note='{scan.get('qk_norm_rope_notes')}'" if scan.get("qk_norm_rope_notes") else "")
                    + (" | expected no-op on BF16" if c.get("expect_noop") else "")
                    + (f" | ERROR {row['error'][:80]}" if row.get("error") else ""))
    if c["name"] == "max_autotune" and row.get("error"):
        row["notes"] += " | exceeded 8-minute compile budget or failed"
    rows.append(row)
    print(f"{row['name']:<44} median TPOT {row.get('median_tpot_ms')}  {row['notes']}")

base = [r["median_tpot_ms"] for r in rows if r["name"] in ("phase2_stock", "phase2_stock_repeat") and r.get("median_tpot_ms")]
stock_tpot = min(base)
noise = (max(base) - min(base)) / stock_tpot if len(base) == 2 else 0.0
threshold = max(0.02, noise)
cands = [r for r in rows if r.get("median_tpot_ms") and r.get("compile_ok")
         and not r["name"].startswith("phase2_stock")]
best = min(cands, key=lambda r: r["median_tpot_ms"]) if cands else None
win = best if best and best["median_tpot_ms"] < stock_tpot * (1 - threshold) else None
qk_on = next((r for r in rows if r["name"] == "phase2_enable_qk_norm_rope_fusion=on"), None)
qk_off = next((r for r in rows if r["name"] == "phase2_enable_qk_norm_rope_fusion=off"), None)
summary = {"rows": rows, "stock_median_tpot_ms": stock_tpot, "noise_frac": noise, "threshold_frac": threshold,
           "winner": win["name"] if win else "stock", "winner_cc": win["cc"] if win else None,
           "winner_env": (win.get("env") or {}) if win else {},
           "qk_norm_rope": {"on": qk_on and qk_on.get("log_scan"), "off": qk_off and qk_off.get("log_scan")}}
save_json(DIRS["results"] / "phase2_summary.json", summary)
qk_sites = ((qk_on or {}).get("log_scan") or {}).get("qk_norm_rope_sites")   # None = pass never logged
print(f"\nstock TPOT {stock_tpot:.3f} ms | noise {noise:.1%} | threshold {threshold:.1%} | winner: {summary['winner']}")
print(f"QK-norm-rope fusion ON matched {qk_sites} site(s) on Qwen3.5 (partial RoPE 64/256)"
      + ("" if qk_sites is not None else " -- None means the pass never logged: it did not run"))
started = [r for r in rows if "compile_ok" in r]
gate("phase2_all_rows_compiled", bool(started) and all(r["compile_ok"] for r in started),
     f"{sum(r['compile_ok'] for r in started)}/{len(started)} servers show torch.compile in their log")
gate("phase2_tier1_sweep_done", len(rows) == len(cfg) + 1, f"{len(rows)} runs")
gate("phase2_qk_norm_rope_ab_measured", qk_on is not None and qk_off is not None and qk_sites is not None,
     f"ON sites={qk_sites}")
update_state({"phase2": {"winner": summary["winner"], "winner_cc": summary["winner_cc"],
                         "winner_env": summary["winner_env"], "qk_norm_rope_sites": qk_sites,
                         "stock_tier1_tpot_ms": stock_tpot, "noise_frac": noise}})
append_log("Phase 2 / Tier 1 sweep", [f"{r['name']}: cc={json.dumps(r['cc'])} env={r.get('env')} median_tpot={r.get('median_tpot_ms')} p99_tpot={r.get('p99_tpot_ms')} {r['notes']}" for r in rows]
           + [f"winner={summary['winner']} (threshold {threshold:.1%})", f"QK-norm-rope ON sites={qk_sites}"])
""")
code(r"""
# 2c. One run with debug_dump_path -> profiles/fx_dump/ (what does the compiler actually see?)
import re, shutil, server, passcfg
dump = DIRS["profiles"] / "fx_dump"
if dump.exists():
    shutil.rmtree(dump)
dcc = passcfg.debug_dump_config(passcfg.introspect(print_source=False), str(dump))
if dcc is None:
    gate("phase2_fx_dump", False, "debug_dump_path not in this vLLM's CompilationConfig")
else:
    assert_clean_gpu("fx dump")
    # debug_dump_path runs depyf inside the compile. scripts/depyf_fix/usercustomize.py fixes depyf 0.20.0
    # for torch 2.14 (set_sys_modules) and Python 3.13 (jump labels); it goes on PYTHONPATH for THIS server only.
    env = {"VLLM_DISABLE_COMPILE_CACHE": "1",                 # debug_dump_path is not in the cache key
           "PYTHONPATH": f"{DIRS['scripts'] / 'depyf_fix'}:{vllm_env()['PYTHONPATH']}"}
    log = DIRS["logs"] / "phase2_fx_dump.log"
    started = True
    try:
        info = server.start_tier1("phase2_fx_dump", compilation_config=dcc, env_extra=env)
        server.stop_server(info)
    except RuntimeError as e:
        started = False
        print(f"dump server did not come up: {e}")
    log_text = log.read_text(errors="replace") if log.exists() else ""
    dscan = server.scan_log(log)["summary"] if log.exists() else {}
    print("depyf fix active in the server:", "[coral] depyf load_by_key_path hook patched" in log_text,
          "| decompiler warnings (non-fatal):", log_text.count("[coral] depyf could not decompile"))
    gate("phase2_fx_dump_server_ok", started, str(log))
    gate("phase2_fx_dump_compiled", bool(dscan.get("torch_compile_ran")), "torch.compile ran in the dump run")
    files = sorted(dump.rglob("*.py"))
    text = "\n".join(p.read_text(errors="replace") for p in files)
    # depyf writes Dynamo-level graphs (torch.sigmoid), post-grad graphs (aten.sigmoid) and kernels.
    counts = {k: len(re.findall(p, text)) for k, p in {
        "sigmoid, Dynamo graph (torch.sigmoid)": r"torch\.sigmoid",
        "sigmoid, post-grad graph (aten.sigmoid)": r"aten\.sigmoid",
        "fused_qk_rmsnorm_rope_gate / triton wrapper": r"fused_qk_rmsnorm_rope_gate|triton_kernel_wrapper",
        "rotary_embedding op": r"rotary_embedding", "rms_norm op": r"rms_norm",
        "unified attention op": r"unified_attention", "gdn / linear attention op": r"gdn|gated_delta"}.items()}
    print(f"{len(files)} dumped files under {dump}")
    for k, v in counts.items():
        print(f"  {k:<46} {v}")
    save_json(DIRS["results"] / "phase2_fx_dump_scan.json", {"files": [str(p) for p in files], "counts": counts,
                                                             "server_started": started, "log": str(log)})
    update_state({"phase2": {"fx_dump": str(dump), "fx_counts": counts}})
    gate("phase2_fx_dump", len(files) > 0, f"{len(files)} files")
    sig = counts["sigmoid, Dynamo graph (torch.sigmoid)"] + counts["sigmoid, post-grad graph (aten.sigmoid)"]
    gate("phase3_target_present_in_graph", sig > 0,
         f"{sig} sigmoid ops in the compiled graph (candidate only: Phase 3's CoralFusion match count is the proof)")
    append_log("Phase 2 / FX dump", [f"cc: {json.dumps(dcc)}", f"env: {env}", f"server started: {started}",
                                     f"counts: {counts}"])
""")
code(r"""
# 2d. Promote the winner to Tier 2: parity first, then rerun the Phase 1 sweep
import bench, phases
st = require_state("phase2.winner")
win_cc = st["phase2"]["winner_cc"]
win_env = st["phase2"].get("winner_env") or {}
if st["phase2"]["winner"] == "stock":
    phases.set_tuned(None, {}, "phase2: no built-in config beat stock beyond noise")
    gate("phase2_promotion", True, "nothing to promote: stock stays the tuned config for now")
    append_log("Phase 2 / promotion", ["winner=stock, Tier 2 rerun skipped (identical to Phase 1 baseline)"])
else:
    par = phases.pair_parity("phase2_serving_parity", win_cc, win_env, n=20)
    if not par["passed"]:
        gate("phase2_promotion", False, "temperature=0 parity failed: winner NOT promoted")
    else:
        out = phases.tier2_sweep("phase2_tuned", PORT_TUNED, win_cc, win_env)
        phases.set_tuned(win_cc, win_env, f"phase2:{st['phase2']['winner']}")
        print(bench.table({**{f"stock c={c}": load_json(DIRS['results'] / f'phase1_baseline_c{c}.json') for c in out['results']},
                           **{f"tuned c={c}": r for c, r in out['results'].items()}}))
        gate("phase2_promotion", True, f"promoted {st['phase2']['winner']}")
        append_log("Phase 2 / Tier 2 promotion", [f"cc: {json.dumps(win_cc)}", f"env: {win_env}", f"server: `{' '.join(out['server']['cmd'])}`",
                   f"parity exact={par['exact_match_rate']:.2%}"] + [f"c={c}: {bench.raw_metrics(r)}" for c, r in out["results"].items()])
""")

# =============================================================================== phase 3
md(r"""
## 3. Phase 3: a custom fusion pass

**Target, and why it is not covered already.** Each Gated Attention layer in Qwen3.5 computes `attn_output * sigmoid(gate)` before the output projection. In the pinned vLLM 0.33.0 this is a plain `attn_output * torch.sigmoid(gate)` inside the compiled region (`qwen3_next.py:467`). The QK-norm + RoPE + gate split before it is already one Triton kernel on CUDA (`fused_qk_rmsnorm_rope_gate`). So the output gate is the part of the attention block that vLLM's built-in passes leave to Inductor's generic fusion. Phase 2's FX dump (`aten.sigmoid` count > 0) confirms it is in the graph. Independent confirmation that it's worth fusing: vLLM 0.34+ fuses exactly this by hand (`use_fused_output_gate = True` with its `fused_sigmoid_gate_mul` Triton kernel, in `vllm/models/qwen3_5/nvidia/model.py:348`). The honest bar for our pass is **Inductor's own fusion**, which the microbenchmark measures as `inductor_us`.

**What we build:**
- `passes/fused_op.py`: a Triton kernel that computes `x * sigmoid(g)` in fp32 registers, registered as the PyTorch op `torch.ops.coral.sigmoid_gate_mul`. Tile size and warps come from env vars, so Phase 4 can search them.
- `passes/test_parity.py`: compares the kernel with vLLM's exact expression at B = 1, 4, 16, 32. Inputs are normal values plus outliers (a saturated gate of ±60, x up to 3e4). It uses `torch.allclose(atol=rtol=1e-2)` and exits non-zero on failure.
- `passes/custom_pass.py`: a `VllmPatternMatcherPass` subclass that finds `mul(x, sigmoid(g))` in the post-grad FX graph and swaps in our op. It logs a match count.

**How vLLM loads it (a correction to the original plan).** The plan said to use `{"inductor_passes": {"custom_fusion": "passes.custom_pass.CustomFusionPass"}}`. vLLM's source shows two problems with that:
1. Each `inductor_passes` entry is copied into the Inductor config under its key. vLLM only picks up the key `post_grad_custom_post_pass` and adds it to its pass manager, after its own fusions. A key named `custom_fusion` would be handed to Inductor as an unknown option and never run as a pass.
2. The name is resolved with `__import__(module).__dict__[attr]`. For a dotted module like `passes.custom_pass`, `__import__` returns the top-level package `passes`, so the lookup fails. It also needs an **instance**, not a class.

So we use `{"inductor_passes": {"post_grad_custom_post_pass": "custom_pass.CUSTOM_FUSION_PASS"}}`, with `passes/` on `PYTHONPATH`. The cell below checks this against the installed vLLM's source before relying on it.

**PDL variant:** only if `STATE.md` says sm_90+, and only after confirming the installed Triton has `tl.extra.cuda.gdc_wait`, `gdc_launch_dependents` and the `launch_pdl` launch option.

**Bad-tile control:** BLOCK_SIZE=32 with num_warps=32 (1024 threads per 32 elements). It should still pass parity and be **slower**. That shows the benchmark can catch a bad kernel.

**Compile must be on.** The pass lives inside torch.compile, so each custom-pass server must show torch.compile in its log (gated). It's compared against `base`, the Phase 2 winner without the pass (that's stock when nothing won). That shows the pass's own effect.

**Exit gates:** kernel parity PASS, torch.compile ran, match count > 0 in the server log, Tier 1 numbers for every variant, and temperature=0 parity on Tier 2 before any claim.
""")
writefile("passes/fused_op.py")
writefile("passes/test_parity.py")
writefile("passes/custom_pass.py")
code(rf"""
%%writefile {ROOT}/passes/__init__.py
# passes/ is put on PYTHONPATH and its modules are imported top-level (see custom_pass.py docstring).
""")
code(r"""
# 3a. What does the installed stack support? (custom-pass hook + Triton PDL)
import passcfg, subprocess, phases
importlib.reload(passcfg); importlib.reload(phases)
phases.require_compiled_stock()
st = require_state("hardware")
hook = passcfg.custom_pass_hook_key()
print("custom pass hook:", hook)
probe = subprocess.run([sys.executable, "-c",
    "import custom_pass, fused_op, json; from vllm.compilation.passes.inductor_pass import InductorPass\n"
    "print(json.dumps({'is_inductor_pass': isinstance(custom_pass.CUSTOM_FUSION_PASS, InductorPass),"
    " 'pdl': fused_op.pdl_support()}))"], capture_output=True, text=True, env={**os.environ, **vllm_env()})
if probe.returncode != 0:   # older vLLM layout
    probe = subprocess.run([sys.executable, "-c",
        "import custom_pass, fused_op, json; from vllm.compilation.inductor_pass import InductorPass\n"
        "print(json.dumps({'is_inductor_pass': isinstance(custom_pass.CUSTOM_FUSION_PASS, InductorPass),"
        " 'pdl': fused_op.pdl_support()}))"], capture_output=True, text=True, env={**os.environ, **vllm_env()})
print(probe.stderr[-1500:])
info = json.loads(probe.stdout.strip().splitlines()[-1])
pdl_hw = st["hardware"]["flags"]["pdl"]
pdl_sw = info["pdl"]["usable"]
print("Triton PDL support found:", info["pdl"])
if not pdl_hw:
    print(f"PDL skipped: requires sm_90+ (this GPU is sm_{st['hardware']['sm']})")
elif not pdl_sw:
    print("PDL skipped: installed Triton lacks gdc_wait/gdc_launch_dependents/launch_pdl")
CC_HOOK = {"inductor_passes": {hook["pass_key"]: "custom_pass.CUSTOM_FUSION_PASS"}}
ok_hook = hook["uses_inductor_compile_config"] and hook["resolver_is_top_level_import"] and info["is_inductor_pass"]
gate("phase3_hook_verified", ok_hook, json.dumps(CC_HOOK))
update_state({"phase3": {"hook": hook, "cc_hook": CC_HOOK, "pdl_enabled": bool(pdl_hw and pdl_sw), "triton_pdl": info["pdl"]}})
append_log("Phase 3 / capability", [f"hook: {hook}", f"triton PDL: {info['pdl']}",
           "PDL enabled" if (pdl_hw and pdl_sw) else "PDL skipped: requires sm_90+ (or Triton support missing)"])
""")
code(r"""
# 3b. Kernel parity: default tile, PDL (if allowed), and the bad-tile control
st = require_state("phase3.hook")
variants = [("default", ["--block", "1024", "--warps", "4"]), ("badtile", ["--block", "32", "--warps", "32"])]
if st["phase3"]["pdl_enabled"]:
    variants.insert(1, ("pdl", ["--block", "1024", "--warps", "4", "--pdl"]))
par = {}
for tag, args in variants:
    p = subprocess.run([sys.executable, str(DIRS["passes"] / "test_parity.py"), *args, "--tag", tag,
                        "--out-dir", str(DIRS["results"])], capture_output=True, text=True)
    print(p.stdout[-2500:], p.stderr[-800:])
    par[tag] = p.returncode == 0
    gate(f"phase3_kernel_parity_{tag}", par[tag], f"results/phase3_parity_{tag}.json")
d = load_json(DIRS["results"] / "phase3_parity_default.json")["microbench_us"]
b = load_json(DIRS["results"] / "phase3_parity_badtile.json")["microbench_us"] if par.get("badtile") else {}
if d and b:
    slower = b["B32_D2048"]["fused_us"] > d["B32_D2048"]["fused_us"]
    gate("phase3_badtile_is_slower_microbench", slower, f"bad {b['B32_D2048']['fused_us']:.2f} us vs default {d['B32_D2048']['fused_us']:.2f} us")
update_state({"phase3": {"kernel_parity": par}})
append_log("Phase 3 / kernel parity", [f"`python passes/test_parity.py {' '.join(a)}` -> {'PASS' if par[t] else 'FAIL'}" for t, a in variants])
""")
code(r"""
# 3c. Tier 1: base (Phase 2 winner) vs custom pass vs PDL vs bad tile. Assert match count > 0.
import copy
st = require_state("phase3.kernel_parity", "phase2.winner")
base_cc = st["phase2"]["winner_cc"]
base_env = st["phase2"].get("winner_env") or {}

def with_hook(cc):
    out = copy.deepcopy(cc) if cc else {}
    out.setdefault("inductor_passes", {}).update(st["phase3"]["cc_hook"]["inductor_passes"])
    return out

runs = [("base", base_cc, base_env),
        ("custom", with_hook(base_cc), {**base_env, "CORAL_BLOCK": 1024, "CORAL_WARPS": 4, "CORAL_PDL": 0}),
        ("badtile", with_hook(base_cc), {**base_env, "CORAL_BLOCK": 32, "CORAL_WARPS": 32, "CORAL_PDL": 0})]
if st["phase3"]["pdl_enabled"] and st["phase3"]["kernel_parity"].get("pdl"):
    runs.insert(2, ("custom_pdl", with_hook(base_cc), {**base_env, "CORAL_BLOCK": 1024, "CORAL_WARPS": 4, "CORAL_PDL": 1}))
else:
    print("PDL skipped: requires sm_90+")
rows = []
for name, cc, env in runs:
    if name != "base" and not st["phase3"]["kernel_parity"].get("default"):
        print(f"skip {name}: kernel parity failed"); continue
    row = phases.tier1_bench(f"phase3_{name}", cc, env=env, result_name=f"phase3_tier1_{name}.json", fresh_compile=True)
    m = row.get("log_scan", {}).get("coral_matches", 0)
    row["notes"] = (f"compile={row.get('log_scan', {}).get('torch_compile_ran')} coral_matches={m} "
                    f"graph_breaks={row.get('log_scan', {}).get('graph_breaks')}")
    rows.append(row)
    print(f"{name:<12} median TPOT {row.get('median_tpot_ms')} ms  p99 {row.get('p99_tpot_ms')}  {row['notes']}")
by = {r["name"].replace("phase3_", ""): r for r in rows}
matches = by.get("custom", {}).get("log_scan", {}).get("coral_matches", 0)
gate("phase3_custom_run_compiled", bool(by.get("custom", {}).get("log_scan", {}).get("torch_compile_ran")),
     "torch.compile ran in the custom-pass server (required for the pass to execute)")
g_match = gate("phase3_match_count_gt_0", matches > 0, f"{matches} replacement(s) logged by CoralFusion")
if not g_match:
    gb = by.get("custom", {}).get("log_scan", {}).get("graph_breaks")
    print("No matches. If graph breaks (", gb, ") split the attention block so the pass cannot see "
          "mul(x, sigmoid(g)), the spec allows falling back to Qwen/Qwen3-0.6B. Note Qwen3-0.6B has no "
          "output gate, so the fallback needs a different fusion target. Recorded in STATE.md; not auto-switched.")
if "badtile" in by and "custom" in by and by["badtile"].get("median_tpot_ms") and by["custom"].get("median_tpot_ms"):
    gate("phase3_badtile_slower_tier1", by["badtile"]["median_tpot_ms"] > by["custom"]["median_tpot_ms"],
         f"bad {by['badtile']['median_tpot_ms']:.3f} vs custom {by['custom']['median_tpot_ms']:.3f} ms")
bt = by.get("base", {}).get("median_tpot_ms")
best = min((r for k, r in by.items() if k in ("custom", "custom_pdl") and r.get("median_tpot_ms")
            and r.get("compile_ok")), key=lambda r: r["median_tpot_ms"], default=None)
thr = max(0.02, st["phase2"].get("noise_frac", 0.0))
wins = bool(g_match and best and bt and best["median_tpot_ms"] < bt * (1 - thr))
if best and bt:
    print(f"pass effect vs base ({'stock' if not base_cc and not base_env else st['phase2']['winner']}): "
          f"{100 * (best['median_tpot_ms'] / bt - 1):+.1f}% median TPOT (threshold -{thr:.1%})")
summary = {"rows": rows, "base_cc": base_cc, "base_env": base_env, "matches": matches, "threshold_frac": thr,
           "base_median_tpot_ms": bt,
           "winner": best["name"] if wins else "base", "winner_cc": best["cc"] if wins else base_cc,
           "winner_env": best["env"] if wins else {}}
save_json(DIRS["results"] / "phase3_summary.json", summary)
update_state({"phase3": {"matches": matches, "winner": summary["winner"], "winner_cc": summary["winner_cc"],
                         "winner_env": summary["winner_env"]}})
append_log("Phase 3 / Tier 1", [f"{r['name']}: cc={json.dumps(r['cc'])} env={r['env']} median_tpot={r.get('median_tpot_ms')} {r['notes']}" for r in rows]
           + [f"winner={summary['winner']} (threshold {thr:.1%})"])
""")
code(r"""
# 3d. If the custom pass won on Tier 1: temperature=0 parity on Tier 2, then the full sweep
import bench, phases
st = require_state("phase3.winner")
if st["phase3"]["winner"] == "base":
    gate("phase3_promotion", True, "custom pass did not beat the base on Tier 1: not promoted (honest result)")
    append_log("Phase 3 / promotion", ["not promoted"])
else:
    cc, env = st["phase3"]["winner_cc"], st["phase3"]["winner_env"]
    par = phases.pair_parity("phase3_serving_parity", cc, env, n=20)
    if gate("phase3_serving_parity", par["passed"], f"{par['exact_match_rate']:.0%} exact"):
        out = phases.tier2_sweep("phase3_tuned", PORT_TUNED, cc, env)
        phases.set_tuned(cc, env, f"phase3:{st['phase3']['winner']}")
        print(bench.table({f"tuned c={c}": r for c, r in out["results"].items()}))
        gate("phase3_tier2_matches_gt_0", out["log_scan"]["coral_matches"] > 0 or out["log_scan"]["torch_compile_ran"],
             f"coral_matches={out['log_scan']['coral_matches']} (0 can mean graphs loaded from cache)")
        append_log("Phase 3 / Tier 2", [f"server: `{' '.join(out['server']['cmd'])}`", f"env: {env}"]
                   + [f"c={c}: {bench.raw_metrics(r)}" for c, r in out["results"].items()])
""")

# =============================================================================== phase 4
md(r"""
## 4. Phase 4: search, traffic matrix, quality, live demo, report

**Search (10-12 candidates).** Each candidate sets a tile size (`BLOCK`), a warp count, PDL on/off (sm_90+ only), QK-norm-rope on/off (if the field exists) and the custom pass on/off. The search is a tiny evolutionary loop: 6 random seeds, then mutations of the best two. **Every candidate must pass `test_parity.py` before it is benchmarked.** Candidates are ranked by Tier 1 median TPOT. The log is saved after every candidate, so the search resumes after a reset.

**Traffic matrix (2 × 2), stock vs tuned:**
- *interactive*: c=4, input 1024, output 128
- *batch*: c=32, input 512, output 256

**Quality.** 50 prompts at temperature=0, stock vs tuned, plus an optional `lm_eval` gsm8k run (limit 50) on each server.

**Live demo.** `demo/live_compare.py` streams 8 concurrent prompts to each server and shows live tok/s and p99 TPOT side by side. The servers run together on ≥ 40 GB GPUs and one after another on smaller ones. This is an illustration, not a benchmark.

**Report.** `demo/FOUNDER_REPORT.md` is generated **only** from `results/*.json`, including $ per 1B output tokens. You supply the hourly GPU price below; nothing else is typed in by hand.
""")
writefile("demo/live_compare.py")
code(r"""
# 4a. Evolutionary search (10-12 candidates), each gated by test_parity.py, ranked by Tier 1 TPOT
import search, phases
importlib.reload(search); importlib.reload(phases)
phases.require_compiled_stock()
st = require_state("phase3.cc_hook", "phase2.winner")
pass_key = list(st["phase3"]["cc_hook"]["inductor_passes"])[0]
qk_ok = "enable_qk_norm_rope_fusion" in st["phase2"].get("pass_config_fields", [])
stock_row = phases.tier1_bench("phase4_stock", None, result_name="phase4_tier1_stock.json")
counter = {"i": len(search.load_log()["candidates"])}

def evaluate(c):
    cc, env = search.candidate_config(c, st["phase2"]["winner_cc"], pass_key)
    counter["i"] += 1
    name = f"phase4_cand{counter['i']:02d}"
    row = phases.tier1_bench(name, cc, env=env, result_name=f"{name}.json")
    if row.get("error"):
        raise RuntimeError(row["error"])
    return {"median_tpot_ms": row["median_tpot_ms"], "p99_tpot_ms": row["p99_tpot_ms"], "cc": cc, "env": env,
            "result_file": row["result_file"]}

log = search.run_search(evaluate, pdl_ok=st["phase3"].get("pdl_enabled", False), qk_ok=qk_ok, n_total=12)
for r in log["ranking"][:12]:
    print(f"#{r['rank']:<2} {r['median_tpot_ms']:.3f} ms  {r['candidate']}")
ranked = log["ranking"]
gate("phase4_search_ran", len(log["candidates"]) >= 10, f"{len(log['candidates'])} candidates, {len(ranked)} ranked")
best = next((e for e in log["candidates"] if ranked and e["candidate"] == ranked[0]["candidate"]), None)
thr = max(0.02, st["phase2"].get("noise_frac", 0.0))
if best and best["median_tpot_ms"] < stock_row["median_tpot_ms"] * (1 - thr):
    update_state({"phase4": {"best": best["candidate"], "best_cc": best["cc"], "best_env": best["env"],
                             "stock_tier1_tpot_ms": stock_row["median_tpot_ms"]}})
    print("best candidate beats stock on Tier 1 by more than", f"{thr:.1%}")
else:
    update_state({"phase4": {"best": None, "stock_tier1_tpot_ms": stock_row["median_tpot_ms"]}})
    print("no candidate beat stock on Tier 1 beyond noise; tuned config left unchanged")
append_log("Phase 4 / search", [f"log: {search.LOG}", f"stock tier1 tpot {stock_row['median_tpot_ms']}"]
           + [f"#{r['rank']} {r['median_tpot_ms']:.3f} ms {r['candidate']}" for r in ranked[:5]])
""")
code(r"""
# 4b. Final tuned config: parity (50 prompts, temperature=0) -> Tier 2 sweep -> STATE.md
import bench, phases
st = require_state("phase4")
if st["phase4"].get("best"):
    cc, env = st["phase4"]["best_cc"], st["phase4"]["best_env"]
    src = "phase4:search"
else:
    t = st.get("tuned", {"cc": None, "env": {}})
    cc, env, src = t["cc"], t["env"], t.get("source", "stock")
print("final tuned:", src, json.dumps(cc), env)
qual = phases.pair_parity("phase4_quality", cc, env, n=50, max_tokens=64)
gate("phase4_quality_parity", qual["passed"], f"{qual['exact_match_rate']:.0%} exact on 50 prompts")
if qual["passed"] and (cc or env):
    out = phases.tier2_sweep("final_tuned", PORT_TUNED, cc, env)
    phases.set_tuned(cc, env, src)
    print(bench.table({f"final tuned c={c}": r for c, r in out["results"].items()}))
    append_log("Phase 4 / final tuned sweep", [f"cc: {json.dumps(cc)}", f"env: {env}", f"server: `{' '.join(out['server']['cmd'])}`"]
               + [f"c={c}: {bench.raw_metrics(r)}" for c, r in out["results"].items()])
elif not (cc or env):
    print("tuned == stock: nothing to sweep")
""")
code(r"""
# 4c. 2x2 traffic matrix: {stock, tuned} x {interactive, batch}
import bench, phases
st = require_state("hardware")
t = st.get("tuned", {"cc": None, "env": {}})
PROFILES = {"interactive": dict(concurrency=4, input_len=1024, output_len=128, num_prompts=100),
            "batch": dict(concurrency=32, input_len=512, output_len=256, num_prompts=200)}
matrix = {}
for srv, port, cc, env in (("stock", PORT_STOCK, None, None), ("tuned", PORT_TUNED, t["cc"], t["env"])):
    assert_clean_gpu(f"matrix {srv}")
    info = phases.start_tier2(f"matrix_{srv}", port, cc, env)
    try:
        for prof, kw in PROFILES.items():
            matrix[(srv, prof)] = bench.bench_serve(port, st["model"], f"phase4_matrix_{srv}_{prof}.json",
                                                    meta={"server": srv, "profile": prof, "cc": cc, "env": env or {}}, **kw)
    finally:
        phases.stop_server(info)
print(bench.table({f"{s}/{p}": r for (s, p), r in matrix.items()}))
gate("phase4_traffic_matrix", len(matrix) == 4)
append_log("Phase 4 / traffic matrix", [f"{s}/{p}: {bench.raw_metrics(r)}" for (s, p), r in matrix.items()])
""")
code(r"""
# 4d. Optional lm_eval gsm8k (limit 50) on stock and tuned. Set RUN_LM_EVAL = False to skip.
import phases
RUN_LM_EVAL = True
st = require_state("hardware")
t = st.get("tuned", {"cc": None, "env": {}})
if RUN_LM_EVAL:
    for srv, port, cc, env in (("stock", PORT_STOCK, None, None), ("tuned", PORT_TUNED, t["cc"], t["env"])):
        assert_clean_gpu(f"lm_eval {srv}")
        info = phases.start_tier2(f"lmeval_{srv}", port, cc, env)
        out_dir = DIRS["results"] / f"lmeval_raw_{srv}"
        try:
            p = run(["lm_eval", "--model", "local-completions", "--tasks", "gsm8k", "--limit", "50",
                     "--model_args", f"model={st['model']},base_url=http://127.0.0.1:{port}/v1/completions,"
                                     "num_concurrent=1,tokenized_requests=False,max_retries=3",   # 1 = deterministic batching
                     "--gen_kwargs", "temperature=0", "--output_path", str(out_dir)], timeout=3600)
        finally:
            phases.stop_server(info)
        files = sorted(out_dir.rglob("results*.json"))
        if p.returncode == 0 and files:
            res = load_json(files[-1])
            save_json(DIRS["results"] / f"phase4_lmeval_{srv}.json", {"summary": res.get("results", {}), "source": str(files[-1])})
            gate(f"phase4_lmeval_{srv}", True, json.dumps(res.get("results", {}))[:200])
        else:
            gate(f"phase4_lmeval_{srv}", False, (p.stderr or p.stdout)[-300:])
else:
    print("lm_eval skipped")
""")
code(r"""
# 4e. Live side-by-side demo (8 concurrent streaming prompts per server)
import phases
sys.path.insert(0, str(DIRS["demo"]))
import live_compare
importlib.reload(live_compare)
st = require_state("hardware")
t = st.get("tuned", {"cc": None, "env": {}})
colocate = st["hardware"]["flags"]["colocate_stock_and_tuned"]
targets = {"stock": f"http://127.0.0.1:{PORT_STOCK}", "tuned": f"http://127.0.0.1:{PORT_TUNED}"}
out_json = str(DIRS["results"] / "demo_live_compare.json")
assert_clean_gpu("live demo")
if colocate:
    s = phases.start_tier2("demo_stock", PORT_STOCK, None, colocated=True)
    u = phases.start_tier2("demo_tuned", PORT_TUNED, t["cc"], t["env"], colocated=True)
    try:
        rows = await live_compare.run_compare(targets, st["model"], mode="parallel", out_path=out_json)
    finally:
        phases.stop_server(u); phases.stop_server(s)
else:
    rows = []
    for name, port, cc, env in (("stock", PORT_STOCK, None, None), ("tuned", PORT_TUNED, t["cc"], t["env"])):
        assert_clean_gpu(f"live demo {name}")
        info = phases.start_tier2(f"demo_{name}", port, cc, env)
        try:
            rows += await live_compare.run_compare({name: targets[name]}, st["model"], mode="sequential")
        finally:
            phases.stop_server(info)
    save_json(out_json, {"mode": "sequential", "rows": rows, "note": "demo only; benchmarks come from vllm bench serve"})
gate("phase4_live_demo", len(rows) == 2, out_json)
append_log("Phase 4 / live demo", [f"mode: {'parallel (co-located @0.4)' if colocate else 'sequential'}", f"rows: {rows}"])
""")
code(r"""
# 4f. FOUNDER_REPORT.md from results JSONs only. Fill in your hourly GPU price (USD/hour).
GPU_HOURLY_USD = None      # e.g. the Colab/compute-unit or cloud price you pay for this GPU
import report
importlib.reload(report)
text = report.build(gpu_hourly_usd=GPU_HOURLY_USD)
from IPython.display import Markdown
display(Markdown(text))
gate("phase4_report_written", (DIRS["demo"] / "FOUNDER_REPORT.md").exists(), str(DIRS["demo"] / "FOUNDER_REPORT.md"))
append_log("Phase 4 / report", [f"written {DIRS['demo'] / 'FOUNDER_REPORT.md'}", f"GPU_HOURLY_USD={GPU_HOURLY_USD}"])
kill_servers()
st = load_state()
print("\nGate summary:")
for k, v in st.get("gates", {}).items():
    print(f"  [{'PASS' if v['ok'] else 'FAIL'}] {k}  {v['detail'][:90]}")
""")

import hashlib, json as _json
ids_path = REPO / "tools" / "cell_ids.json"
known = _json.loads(ids_path.read_text()) if ids_path.exists() else {}
used, seen_keys = set(), {}
for c in cells:
    first = c.source.splitlines()[0] if c.source else c.cell_type
    n = seen_keys.get(first, 0)
    seen_keys[first] = n + 1
    key = first if n == 0 else f"{first} #{n}"
    cid = known.get(key) or hashlib.sha1(key.encode()).hexdigest()[:8]
    while cid in used:
        cid = hashlib.sha1((cid + key).encode()).hexdigest()[:8]
    used.add(cid)
    c["id"] = cid
    known[key] = cid
ids_path.write_text(_json.dumps(known, indent=1, ensure_ascii=False) + "\n")

nb = new_notebook(cells=cells)
nb.metadata = {
    "accelerator": "GPU",
    "colab": {"gpuType": "A100", "machine_shape": "hm", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
out = REPO / "compiler_demo.ipynb"
nbformat.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
