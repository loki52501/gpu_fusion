"""Orchestration helpers shared by Phases 1-4 (keeps notebook cells short)."""
from __future__ import annotations

from bench import bench_serve, raw_metrics, sweep
from common import (DIRS, PORT_STOCK, PORT_TUNED, assert_clean_gpu, load_state, save_json,
                    update_state)
from parity_serving import collect, compare, exact_rate
from server import build_cmd, scan_log, start_server, start_tier1, stop_server

TIER1_BENCH = dict(concurrency=16, input_len=512, output_len=128, num_prompts=100)


def compile_debug_logging_config() -> "pathlib.Path":
    """dictConfig for vLLM (VLLM_LOGGING_CONFIG_PATH, read by vllm/config/logging.py:42-43
    and applied in vllm/logger.py:255-269): vLLM's default format, INFO for everything,
    DEBUG only for vllm.compilation.* (the pass match counts). Verified against the
    vLLM 0.33.0 logger: compilation DEBUG lines print, scheduler DEBUG lines don't."""
    import json
    import pathlib

    cfg = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"vllm": {
            "()": "vllm.logging_utils.NewLineFormatter",
            "datefmt": "%m-%d %H:%M:%S",
            "format": "(%(vllm_process_name)s pid=%(process)d) %(levelname)s %(asctime)s "
                      "[%(fileinfo)s:%(lineno)d] %(message)s",
            "log_level": "INFO"}},
        "handlers": {"vllm": {"class": "logging.StreamHandler", "formatter": "vllm",
                              "level": "DEBUG", "stream": "ext://sys.stdout"}},
        "loggers": {"vllm": {"handlers": ["vllm"], "level": "INFO", "propagate": False},
                    "vllm.compilation": {"level": "DEBUG"}},
    }
    path = pathlib.Path(DIRS["cache"]) / "coral_logging_compile_debug.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2))
    return path


def tier1_bench(name: str, cc: dict | None, env: dict | None = None, timeout_s: int = 600,
                result_name: str | None = None, model: str | None = None,
                fresh_compile: bool = False, count_matches: bool = False) -> dict:
    """Clean GPU -> start 4-layer dummy server -> bench c=16 -> stop. Returns a summary row.

    fresh_compile=True sets VLLM_DISABLE_COMPILE_CACHE=1 so the Inductor passes
    actually run (and log their match counts) instead of loading cached graphs.
    count_matches=True also turns on DEBUG logging for vllm.compilation.* only
    (vLLM's fusion passes log their match counts at DEBUG), via a logging config
    file. Serving-path loggers stay at INFO, so one run gives both the match
    counts and clean latency numbers (no second "probe" start, no extra compile).
    """
    st = load_state()
    model = model or st.get("model")
    env = dict(env or {})
    if fresh_compile or count_matches:
        env["VLLM_DISABLE_COMPILE_CACHE"] = "1"
    if count_matches:
        env["VLLM_LOGGING_CONFIG_PATH"] = str(compile_debug_logging_config())
    assert_clean_gpu(f"tier1 {name}")
    result_name = result_name or f"tier1_{name}.json"
    row = {"name": name, "cc": cc, "env": env, "result_file": result_name}
    try:
        info = start_tier1(name.replace("=", "_"), compilation_config=cc, env_extra=env, timeout_s=timeout_s,
                           model=model)
    except RuntimeError as e:
        row.update({"error": str(e), "notes": f"server failed: {e}"})
        return row
    try:
        scan = scan_log(info["log"])["summary"]
        r = bench_serve(8010, model, result_name, meta={"tier": 1, "config_name": name, "cc": cc, "env": env,
                                                        "server_cmd": info["cmd"]}, **TIER1_BENCH)
        row.update(raw_metrics(r))
        row.update({"startup_s": info["startup_s"], "log_scan": scan})
    finally:
        stop_server(info)
    row["log_scan"] = scan_log(info["log"])["summary"]
    # A row whose server never ran torch.compile measured the uncompiled model: any
    # compiler setting in it was inert, so it must not be ranked or promoted.
    row["compile_ok"] = bool(row["log_scan"].get("torch_compile_ran"))
    if not row["compile_ok"]:
        row["error"] = "torch.compile did not run in this server (config was inert)"
    return row


def require_compiled_stock() -> None:
    """Stop Phases 2-4 if Phase 1 showed stock vLLM did not torch.compile the model."""
    g = load_state().get("gates", {}).get("phase1_torch_compile_ran")
    if g is None:
        raise SystemExit("Run Phase 1 first: it checks that stock vLLM torch.compiles Qwen3.5.")
    if not g["ok"]:
        raise SystemExit(
            "Phase 1 found that stock vLLM did NOT run torch.compile on Qwen3.5 "
            f"({g['detail']}). Every compiler experiment would be inert (stock vs stock). "
            "Install the pinned vLLM from Setup, restart the session, and rerun Phase 1.")


def _gpu_util_for(colocated: bool):
    hw = load_state().get("hardware", {})
    return hw.get("flags", {}).get("colocated_gpu_memory_utilization") if colocated else None


def start_tier2(name: str, port: int, cc: dict | None, env: dict | None = None,
                colocated: bool = False, timeout_s: int = 1200) -> dict:
    model = load_state().get("model")
    cmd = build_cmd(model, port, compilation_config=cc, gpu_util=_gpu_util_for(colocated))
    return start_server(name, cmd, port, env_extra=env, timeout_s=timeout_s)


def tier2_sweep(prefix: str, port: int, cc: dict | None, env: dict | None = None,
                concurrencies: list[int] | None = None) -> dict:
    """Full Phase-1-style sweep on a clean GPU, one server alone (fair comparison)."""
    st = load_state()
    model = st.get("model")
    conc = concurrencies or st["hardware"]["flags"]["concurrencies"]
    assert_clean_gpu(f"tier2 sweep {prefix}")
    info = start_tier2(prefix, port, cc, env)
    try:
        res = sweep(port, model, prefix, conc, meta={"tier": 2, "cc": cc, "env": env or {},
                                                     "server_cmd": info["cmd"]})
    finally:
        stop_server(info)
    scan = scan_log(info["log"])
    save_json(DIRS["results"] / f"{prefix}_server_log_scan.json", {"summary": scan["summary"], "log": info["log"]})
    return {"results": res, "log_scan": scan["summary"], "server": info}


def pair_parity(label: str, tuned_cc: dict | None, tuned_env: dict | None = None, n: int = 20,
                max_tokens: int = 64, min_exact: float = 0.9, control: bool = True) -> dict:
    """temperature=0 stock-vs-tuned output match. Co-located on >= 40 GB GPUs, else sequential."""
    st = load_state()
    model = st.get("model")
    colocate = st["hardware"]["flags"]["colocate_stock_and_tuned"]
    assert_clean_gpu(f"parity {label}")
    if colocate:
        s = start_tier2("stock", PORT_STOCK, None, colocated=True)
        t = start_tier2("tuned", PORT_TUNED, tuned_cc, tuned_env, colocated=True)
        try:
            a = collect(PORT_STOCK, model, n, max_tokens)
            a2 = collect(PORT_STOCK, model, n, max_tokens) if control else None
            b = collect(PORT_TUNED, model, n, max_tokens)
        finally:
            stop_server(t)
            stop_server(s)
    else:
        s = start_tier2("stock", PORT_STOCK, None)
        try:
            a = collect(PORT_STOCK, model, n, max_tokens)
            a2 = collect(PORT_STOCK, model, n, max_tokens) if control else None
        finally:
            stop_server(s)
        assert_clean_gpu(f"parity {label} (tuned half)")
        t = start_tier2("tuned", PORT_TUNED, tuned_cc, tuned_env)
        try:
            b = collect(PORT_TUNED, model, n, max_tokens)
        finally:
            stop_server(t)
    ctrl = exact_rate(a, a2) if a2 is not None else None
    if ctrl is not None:
        print(f"control: stock vs stock (same server, sequential) exact match {ctrl:.0%}")
    return compare(a, b, label, min_exact=min_exact, control_rate=ctrl,
                   meta={"tuned_cc": tuned_cc, "tuned_env": tuned_env, "colocated": colocate,
                         "max_tokens": max_tokens, "requests": "sequential"})


def set_tuned(cc: dict | None, env: dict | None, source: str) -> None:
    """Replace (not deep-merge) the tuned server definition in STATE.md."""
    from common import save_state

    st = load_state()
    st["tuned"] = {"cc": cc, "env": env or {}, "source": source}
    save_state(st)
