"""5-second decode trace -> top-20 kernel table (COUNTS are the point).

Preferred: nsys with --cuda-graph-trace=node (kernels inside CUDA graphs are
listed one by one). That mode has the highest overhead, so the duration columns
are perturbed: use this table for kernel COUNTS, take latency from `vllm bench serve`.
Fallback when nsys is missing/blocked: vLLM's torch profiler
(--profiler-config in new vLLM; VLLM_TORCH_PROFILER_DIR env in older releases).
"""
from __future__ import annotations

import collections
import csv
import gzip
import io
import json
import pathlib
import shutil
import subprocess
import time
import typing

import requests

from common import DIRS, run, vllm_env
from server import start_server, stop_server


def profiler_support() -> dict:
    """What does the installed vLLM offer? (field names changed across releases)"""
    info = {"profiler_config": False, "kinds": [], "env_var": False}
    try:
        from vllm.config import ProfilerConfig  # noqa: F401
        import vllm.config.profiler as pc

        info["profiler_config"] = True
        kind = getattr(pc, "ProfilerKind", None)
        if kind is not None:
            info["kinds"] = list(typing.get_args(kind))
    except Exception:
        pass
    try:
        import vllm.envs as envs

        info["env_var"] = "VLLM_TORCH_PROFILER_DIR" in getattr(envs, "environment_variables", {})
    except Exception:
        pass
    return info


def _decode_load(port: int, model: str) -> subprocess.Popen:
    # Long outputs + short prompts so the 5 s window is decode-dominated.
    cmd = ["vllm", "bench", "serve", "--backend", "openai", "--base-url", f"http://127.0.0.1:{port}",
           "--model", model, "--dataset-name", "random", "--random-input-len", "128",
           "--random-output-len", "1024", "--num-prompts", "64", "--max-concurrency", "16",
           "--ignore-eos", "--seed", "0"]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _window(port: int, model: str, seconds: float = 5.0, warm_s: float = 15.0) -> None:
    load = _decode_load(port, model)
    time.sleep(warm_s)
    requests.post(f"http://127.0.0.1:{port}/start_profile", timeout=60).raise_for_status()
    time.sleep(seconds)
    requests.post(f"http://127.0.0.1:{port}/stop_profile", timeout=600).raise_for_status()
    load.terminate()
    try:
        load.wait(30)
    except subprocess.TimeoutExpired:
        load.kill()


def _write_csv(rows: list[dict], out_csv: pathlib.Path, source: str) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["count"], reverse=True)[:20]
    total = sum(r["count"] for r in rows) or 1
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "kernel", "count", "count_pct_top20",
                                          "total_time_us_perturbed", "source"])
        w.writeheader()
        for i, r in enumerate(rows, 1):
            w.writerow({"rank": i, "kernel": r["name"][:200], "count": r["count"],
                        "count_pct_top20": round(100 * r["count"] / total, 2),
                        "total_time_us_perturbed": round(r.get("time_us", 0.0), 1),
                        "source": source})
    return rows


def profile_with_nsys(name: str, serve_cmd: list[str], port: int, model: str,
                      out_csv: pathlib.Path) -> list[dict]:
    rep = DIRS["profiles"] / f"{name}_nsys"
    wrapper = ["nsys", "profile", "-t", "cuda", "--cuda-graph-trace=node",
               "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
               "--force-overwrite", "true", "-o", str(rep)]
    cmd = serve_cmd + ["--profiler-config", json.dumps({"profiler": "cuda"})]
    info = start_server(name, cmd, port, wrapper=wrapper, timeout_s=1200)
    try:
        _window(port, model)
    finally:
        stop_server(info)
    time.sleep(10)  # let nsys finalize the report
    rep_file = next(iter(sorted(DIRS["profiles"].glob(f"{name}_nsys*.nsys-rep"))), None)
    if rep_file is None:
        raise RuntimeError("nsys produced no report")
    p = run(["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv",
             "--output", "-", str(rep_file)], timeout=900)
    text = p.stdout
    start = text.find("Time (%)")
    rows = []
    for r in csv.DictReader(io.StringIO(text[start:] if start >= 0 else text)):
        try:
            rows.append({"name": r.get("Name", ""), "count": int(r.get("Instances", 0)),
                         "time_us": float(r.get("Total Time (ns)", 0)) / 1000})
        except (TypeError, ValueError):
            continue
    if not rows:
        raise RuntimeError("could not parse nsys stats output:\n" + text[:2000])
    return _write_csv(rows, out_csv, "nsys --cuda-graph-trace=node (counts only)")


def profile_with_torch(name: str, serve_cmd: list[str], port: int, model: str,
                       out_csv: pathlib.Path) -> list[dict]:
    tdir = DIRS["profiles"] / f"{name}_torch"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True)
    sup = profiler_support()
    env_extra = {}
    cmd = list(serve_cmd)
    if sup["profiler_config"]:
        cmd += ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(tdir),
                                                 "torch_profiler_with_stack": False})]
    else:
        env_extra["VLLM_TORCH_PROFILER_DIR"] = str(tdir)
    info = start_server(name, cmd, port, env_extra=env_extra, timeout_s=1200)
    try:
        _window(port, model)
        time.sleep(20)  # traces are written asynchronously
    finally:
        stop_server(info)
    agg: dict[str, dict] = collections.defaultdict(lambda: {"count": 0, "time_us": 0.0})
    files = [f for f in tdir.rglob("*") if f.is_file() and (".json" in f.name)]
    for f in files:
        opener = gzip.open if f.suffix == ".gz" else open
        try:
            with opener(f, "rt") as fh:
                data = json.load(fh)
        except Exception:
            continue
        for ev in data.get("traceEvents", []):
            if str(ev.get("cat", "")).lower() == "kernel":
                a = agg[ev.get("name", "?")]
                a["count"] += 1
                a["time_us"] += float(ev.get("dur", 0.0))
    rows = [{"name": k, **v} for k, v in agg.items()]
    if not rows:
        raise RuntimeError(f"no kernel events found in {tdir} ({len(files)} files)")
    return _write_csv(rows, out_csv, "torch profiler (counts; durations perturbed)")


def profile_decode(name: str, serve_cmd: list[str], port: int, model: str,
                   out_csv: pathlib.Path, prefer_nsys: bool = True) -> tuple[list[dict], str]:
    sup = profiler_support()
    print("profiler support in installed vLLM:", sup)
    if prefer_nsys and shutil.which("nsys") and "cuda" in sup["kinds"]:
        try:
            return profile_with_nsys(name, serve_cmd, port, model, out_csv), "nsys"
        except Exception as e:  # blocked / not permitted in container
            print(f"nsys path failed ({e}); falling back to torch profiler")
    else:
        print("nsys not installed (or vLLM lacks the 'cuda' profiler kind); using torch profiler")
    return profile_with_torch(name, serve_cmd, port, model, out_csv), "torch"
