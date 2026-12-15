"""`vllm bench serve` wrapper. Latency numbers come ONLY from here (never from nsys)."""
from __future__ import annotations

import json

from common import DIRS, load_json, load_state, run, save_json


def bench_serve(port: int, model: str, result_name: str, concurrency: int,
                input_len: int = 512, output_len: int = 128, num_prompts: int = 200,
                meta: dict | None = None, timeout_s: int = 3600) -> dict:
    out_dir = DIRS["results"]
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai", "--endpoint", "/v1/completions",
        "--base-url", f"http://127.0.0.1:{port}", "--model", model,
        "--dataset-name", "random",
        "--random-input-len", str(input_len), "--random-output-len", str(output_len),
        "--num-prompts", str(num_prompts), "--max-concurrency", str(concurrency),
        "--percentile-metrics", "ttft,tpot", "--metric-percentiles", "50,99",
        "--ignore-eos", "--seed", "0",
        "--save-result", "--result-dir", str(out_dir), "--result-filename", result_name,
    ]
    p = run(cmd, timeout=timeout_s)
    if p.returncode != 0:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise RuntimeError(f"vllm bench serve failed for {result_name}")
    path = out_dir / result_name
    res = load_json(path)
    st = load_state()
    res["coral_meta"] = {
        "bench_cmd": cmd, "hardware": st.get("hardware", {}),
        "concurrency": concurrency, "input_len": input_len, "output_len": output_len,
        "num_prompts": num_prompts, **(meta or {}),
    }
    save_json(path, res)
    print(f"  c={concurrency:<4} median TPOT {res.get('median_tpot_ms', float('nan')):8.2f} ms | "
          f"p99 TPOT {res.get('p99_tpot_ms', float('nan')):8.2f} ms | "
          f"median TTFT {res.get('median_ttft_ms', float('nan')):8.2f} ms | "
          f"out tok/s {res.get('output_throughput', float('nan')):9.1f}  -> {path.name}")
    return res


def sweep(port: int, model: str, prefix: str, concurrencies: list[int], meta: dict | None = None,
          **kw) -> dict[int, dict]:
    return {c: bench_serve(port, model, f"{prefix}_c{c}.json", c, meta=meta, **kw)
            for c in concurrencies}


KEYS = ["median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms", "output_throughput"]


def table(results: dict) -> str:
    lines = ["| run | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 1)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(
            f"{r[k]:.2f}" if isinstance(r.get(k), (int, float)) else "n/a" for k in KEYS) + " |")
    return "\n".join(lines)


def raw_metrics(r: dict) -> dict:
    return {k: r.get(k) for k in KEYS}
