"""Start / stop `vllm serve` in the background with logs on Drive.

Ports: 8010 = Tier 1 (4-layer dummy), 8000 = stock, 8001 = tuned.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time

import requests

from common import (DIRS, PRIMARY_MODEL, append_log, load_state, now, update_state,
                    vllm_env)

# Qwen3.5-0.8B has 24 decoder layers laid out as 6 x (3 Gated DeltaNet + 1 Gated
# Attention): HF config text_config.layer_types repeats
# [linear_attention, linear_attention, linear_attention, full_attention].
# Truncating to 4 layers therefore keeps exactly 3 DeltaNet + 1 attention layer
# (vLLM builds layer i from config.layer_types[i], qwen3_5.py), so Tier 1 still
# exercises both layer kinds.
TIER1_OVERRIDES = [
    {"text_config": {"num_hidden_layers": 4}},   # nested: Qwen3.5 is multimodal-wrapped
    {"num_hidden_layers": 4},                    # flat: fallback
]


def build_cmd(model: str, port: int, extra_args: list[str] | None = None,
              compilation_config: dict | None = None, hf_overrides: dict | None = None,
              dummy: bool = False, gpu_util: float | None = None) -> list[str]:
    cmd = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", str(port),
           "--max-model-len", "4096", "--seed", "0"]
    if model == PRIMARY_MODEL or "Qwen3.5" in model:
        cmd += ["--language-model-only"]
    if dummy:
        cmd += ["--load-format", "dummy"]
    if hf_overrides:
        cmd += ["--hf-overrides", json.dumps(hf_overrides)]
    if compilation_config:
        cmd += ["--compilation-config", json.dumps(compilation_config)]
    if gpu_util:
        cmd += ["--gpu-memory-utilization", str(gpu_util)]
    # NOTE: never --enforce-eager / -O0 here: the baseline is stock compile + CUDA graphs.
    assert "--enforce-eager" not in (extra_args or []) and "-O0" not in (extra_args or [])
    cmd += list(extra_args or [])
    return cmd


def _tail(path, n=60) -> str:
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return ""


def _root_cause(path, max_lines: int = 45) -> str:
    """First traceback in the log (usually the EngineCore's real error) + the last error line."""
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return ""
    starts = [i for i, l in enumerate(lines) if "Traceback (most recent call last)" in l]
    errs = [l for l in lines if re.search(r"\b(\w+Error|\w+Exception|CUDA out of memory)\b", l)]
    out = []
    if starts:
        out += ["--- first traceback in log ---"] + lines[starts[0]: starts[0] + max_lines]
    if errs:
        out += ["--- last error line ---", errs[-1]]
    return "\n".join(out) if out else _tail(path)


def start_server(name: str, cmd: list[str], port: int, env_extra: dict | None = None,
                 timeout_s: int = 900, wrapper: list[str] | None = None) -> dict:
    """Popen `vllm serve` in its own process group, poll /health, return info incl. PID."""
    log_path = DIRS["logs"] / f"{name}.log"
    env = os.environ.copy()
    env.update(vllm_env(env_extra))
    full = (wrapper or []) + cmd
    print(f"[{name}] $ {' '.join(full)}")
    logf = open(log_path, "w")
    logf.write(f"# {now()}\n# cmd: {json.dumps(full)}\n# env_extra: {json.dumps(env_extra or {})}\n")
    logf.flush()
    t0 = time.time()
    proc = subprocess.Popen(full, stdout=logf, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    url = f"http://127.0.0.1:{port}/health"
    ready = False
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            break
        try:
            if requests.get(url, timeout=2).status_code == 200:
                ready = True
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    startup_s = round(time.time() - t0, 1)
    info = {"name": name, "pid": proc.pid, "port": port, "log": str(log_path),
            "cmd": full, "env_extra": env_extra or {}, "startup_s": startup_s, "ready": ready}
    if not ready:
        exited = proc.poll() is not None
        _kill_group(proc.pid)
        reason = (f"process exited (code {proc.returncode})" if exited else
                  f"not healthy within the notebook's {timeout_s}s startup budget; killed by the notebook")
        info["error"] = reason
        print(f"[{name}] FAILED to become healthy: {reason}. Log: {log_path}\n"
              + (_root_cause(log_path) if exited else _tail(log_path, 25)))
        update_state({"servers": {name: {**info, "alive": False}}})
        raise RuntimeError(f"server {name} not healthy: {reason}")
    print(f"[{name}] healthy on :{port} after {startup_s}s (pid {proc.pid}); log {log_path}")
    update_state({"servers": {name: {**info, "alive": True}}})
    return info


def _kill_group(pid: int, grace_s: int = 30) -> None:
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGINT, grace_s), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < wait:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(1)


def stop_server(info_or_name) -> None:
    if isinstance(info_or_name, str):
        info = load_state().get("servers", {}).get(info_or_name)
        if not info:
            print(f"no server named {info_or_name} in STATE")
            return
    else:
        info = info_or_name
    _kill_group(info["pid"])
    update_state({"servers": {info["name"]: {"alive": False, "stopped_at": now()}}})
    print(f"[{info['name']}] stopped (pid {info['pid']})")


def completion(port: int, model: str, prompt: str, max_tokens: int = 16,
               temperature: float = 0.0, timeout: int = 120) -> dict:
    r = requests.post(f"http://127.0.0.1:{port}/v1/completions", timeout=timeout,
                      json={"model": model, "prompt": prompt, "max_tokens": max_tokens,
                            "temperature": temperature, "seed": 0})
    r.raise_for_status()
    return r.json()


# ---- log inspection ---------------------------------------------------------------
LOG_PATTERNS = {
    # vllm/compilation/monitor.py: "torch.compile took %.2f s in total"
    "torch_compile": r"torch\.compile took ([\d.]+) s in total",
    # vllm/compilation/backends.py: "Dynamo bytecode transform time: %.2f s"
    "dynamo": r"Dynamo bytecode transform time: ([\d.]+) s",
    # vllm/compilation/backends.py: "Compiling a graph for compile range ... takes %.2f s"
    "inductor_compile": r"Compiling a graph for .* takes ([\d.]+) s",
    "cache_hit": r"Directly load the compiled graph",
    # vllm/compilation/monitor.py + decorators.py (AOT compile cache: on by default with torch >= 2.10)
    "starting_compile": r"Starting torch\.compile",
    "aot_load": r"Directly load AOT compilation",
    # vllm/config/vllm.py _maybe_enable_breakable_cudagraph: compile mode forced to NONE
    "breakable_cg": r"Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1|auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1",
    # vllm/v1/worker/gpu/model_runner.py: "Graph capturing finished in %.0f secs, took %.2f GiB"
    "cudagraph": r"Graph capturing finished in ([\d.]+) secs?, took ([\d.]+) GiB",
    # vllm/v1/worker/gpu/model_runner.py: "Model loading took %s GiB memory and %.6f seconds"
    "model_mem_gib": r"Model loading took ([\d.]+) GiB",
    "model_load_s": r"Model loading took [\d.]+ GiB memory and ([\d.]+) seconds",
    # vllm/compilation/monitor.py: "Initial profiling/warmup run took %.2f s"
    "profile_warmup_s": r"Initial profiling/warmup run took ([\d.]+) s",
    # vllm/v1/engine/core.py: "init engine (profile, create kv cache, warmup model) took %.2f s"
    "init_engine_s": r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+) s",
    # vllm/compilation/passes/fusion/qk_norm_rope_fusion.py early-return warnings
    "qk_norm_rope_notes": r"(QK Norm\+RoPE fusion (?:not enabled|enabled, but)[^\n]*)",
    # vllm/config/compilation.py PassConfig.log_enabled_passes
    "enabled_fusions": r"Enabled custom fusions: (.*)",
    # vllm/compilation/passes/fusion/qk_norm_rope_fusion.py (DEBUG level)
    "qk_norm_rope_sites": r"Fused QK Norm\+RoPE on (\d+) sites",
    # vllm/compilation/passes/vllm_inductor_pass.py log_match_summary (DEBUG level)
    "match_summary": r"fusion pass matches: (\{.*\})",
    # our pass (passes/custom_pass.py, INFO level)
    "coral_matches": r"CoralFusion: replaced (\d+) sigmoid-gate-mul site",
    "graph_break": r"[Gg]raph break",
}


def scan_log(path) -> dict:
    text = open(path, errors="replace").read()
    out: dict = {}
    for k, pat in LOG_PATTERNS.items():
        m = re.findall(pat, text)
        out[k] = m
    out["summary"] = {
        "torch_compile_ran": bool(out["torch_compile"] or out["dynamo"] or out["cache_hit"]
                                  or out["starting_compile"] or out["aot_load"]),
        "breakable_cudagraph": bool(out["breakable_cg"]),
        "cudagraphs_captured": bool(out["cudagraph"]),
        "torch_compile_s": float(out["torch_compile"][-1]) if out["torch_compile"] else None,
        "model_mem_gib": float(out["model_mem_gib"][-1]) if out["model_mem_gib"] else None,
        # None = the pass never logged (did not run / cache hit); 0 = it ran and matched nothing
        "qk_norm_rope_sites": (sum(int(x) for x in out["qk_norm_rope_sites"])
                               if out["qk_norm_rope_sites"] else None),
        "qk_norm_rope_notes": out["qk_norm_rope_notes"][-1] if out["qk_norm_rope_notes"] else "",
        "coral_matches": sum(int(x) for x in out["coral_matches"]),
        "coral_pass_ran": bool(out["coral_matches"]),
        "startup_breakdown_s": {
            "model_load": float(out["model_load_s"][-1]) if out["model_load_s"] else None,
            "torch_compile": float(out["torch_compile"][-1]) if out["torch_compile"] else None,
            "profile_warmup": float(out["profile_warmup_s"][-1]) if out["profile_warmup_s"] else None,
            "cudagraph_capture": float(out["cudagraph"][-1][0]) if out["cudagraph"] else None,
            "init_engine_total": float(out["init_engine_s"][-1]) if out["init_engine_s"] else None,
        },
        "graph_breaks": len(out["graph_break"]),
        "enabled_fusions": out["enabled_fusions"][-1] if out["enabled_fusions"] else "",
        "match_summary": out["match_summary"][-1] if out["match_summary"] else "",
    }
    return out


def start_tier1(name: str = "tier1", compilation_config: dict | None = None,
                env_extra: dict | None = None, timeout_s: int = 600,
                model: str | None = None) -> dict:
    """4-layer dummy-weight server on :8010; tries nested then flat hf_overrides."""
    st = load_state()
    model = model or st.get("model", PRIMARY_MODEL)
    if st.get("tier1_override") in (0, 1):
        # Phase 1 already found the working form: a later failure is a real failure of
        # that config (crash, timeout), not a rejected override, so never fall back.
        order = [TIER1_OVERRIDES[st["tier1_override"]]]
    else:
        order = TIER1_OVERRIDES
    last_err = None
    for i, ov in enumerate(order):
        cmd = build_cmd(model, 8010, compilation_config=compilation_config, hf_overrides=ov, dummy=True)
        try:
            info = start_server(name if i == 0 else f"{name}_flat_override", cmd, 8010,
                                env_extra=env_extra, timeout_s=timeout_s)
        except RuntimeError as e:
            last_err = e
            if i + 1 < len(order):
                print(f"hf_overrides {ov} failed; trying the next form")
            continue
        mem = scan_log(info["log"])["summary"]["model_mem_gib"]
        if mem is None or mem >= 1.0:
            stop_server(info)
            last_err = RuntimeError(f"hf_overrides {ov} did not truncate the model to 4 layers "
                                    f"(weights {mem} GiB, expected < 1.0)")
            print(last_err)
            continue
        info["hf_overrides"] = ov
        update_state({"tier1_override": TIER1_OVERRIDES.index(ov)})
        return info
    raise RuntimeError(f"Tier 1 server failed: {last_err}")
