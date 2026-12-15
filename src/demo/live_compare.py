"""Live side-by-side: 8 concurrent streaming prompts to stock (:8000) and tuned (:8001).

Shows live tok/s and p99 TPOT per server. In a notebook it redraws one HTML
table in place; as a script it prints. Mode "parallel" hits both servers at
once (needs both co-resident, >= 40 GB GPUs); "sequential" runs one after the
other (< 40 GB GPUs, where only one server fits at a time).

    python live_compare.py --model Qwen/Qwen3.5-0.8B --mode parallel \
        --target stock=http://127.0.0.1:8000 --target tuned=http://127.0.0.1:8001
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import time

import aiohttp

PROMPTS = [
    "Write a short story about a lighthouse keeper who finds a map.",
    "Explain how a compiler turns source code into machine code.",
    "Describe a day in the life of a coral reef.",
    "Give a step-by-step recipe for sourdough bread.",
    "Summarize the history of the printing press.",
    "Explain why the sky is blue to a ten-year-old.",
    "Write a product pitch for a solar-powered backpack.",
    "Compare trains and planes for a 500 km trip.",
]


class Stats:
    def __init__(self, name):
        self.name, self.tokens, self.t0, self.t_end = name, 0, None, None
        self.req_tpot = []      # per-request mean time per output token (excl. first)
        self.active = 0

    def snapshot(self):
        now = self.t_end or time.perf_counter()
        el = (now - self.t0) if self.t0 else 0.0
        tps = self.tokens / el if el > 0 else 0.0
        p99 = _pct(self.req_tpot, 99) if self.req_tpot else None
        return {"server": self.name, "tokens": self.tokens, "elapsed_s": round(el, 2),
                "tok_per_s": round(tps, 1), "p99_tpot_ms": None if p99 is None else round(1000 * p99, 2),
                "finished_requests": len(self.req_tpot), "active": self.active}


def _pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def one_request(session, url, model, prompt, max_tokens, st: Stats):
    st.active += 1
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
               "stream": True, "ignore_eos": True}
    times = []
    async with session.post(f"{url}/v1/completions", json=payload) as r:
        r.raise_for_status()
        async for raw in r.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("choices") and chunk["choices"][0].get("text"):
                times.append(time.perf_counter())
                st.tokens += 1   # vLLM streams one token per chunk for completions
    if len(times) > 1:
        st.req_tpot.append((times[-1] - times[0]) / (len(times) - 1))
    st.active -= 1


async def drive(name, url, model, max_tokens, st: Stats):
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        st.t0 = time.perf_counter()
        await asyncio.gather(*(one_request(s, url, model, p, max_tokens, st) for p in PROMPTS))
        st.t_end = time.perf_counter()


def _html(rows):
    head = "".join(f"<th style='padding:4px 12px'>{k}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(f"<td style='padding:4px 12px;text-align:right'>{v}</td>"
                                     for v in r.values()) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


async def _render_loop(stats, done_evt, in_notebook):
    handle = None
    if in_notebook:
        from IPython.display import HTML, display
        handle = display(HTML("starting..."), display_id=True)
    while not done_evt.is_set():
        rows = [s.snapshot() for s in stats]
        if handle:
            from IPython.display import HTML
            handle.update(HTML(_html(rows)))
        else:
            print(" | ".join(f"{r['server']}: {r['tok_per_s']} tok/s p99TPOT {r['p99_tpot_ms']} ms" for r in rows))
        await asyncio.sleep(0.5)
    rows = [s.snapshot() for s in stats]
    if handle:
        from IPython.display import HTML
        handle.update(HTML(_html(rows)))
    return rows


async def run_compare(targets: dict[str, str], model: str, mode: str = "parallel",
                      max_tokens: int = 256, in_notebook: bool = True,
                      out_path: str | None = None) -> list[dict]:
    stats = [Stats(n) for n in targets]
    done = asyncio.Event()
    render = asyncio.create_task(_render_loop(stats, done, in_notebook))
    if mode == "parallel":
        await asyncio.gather(*(drive(n, u, model, max_tokens, s) for (n, u), s in zip(targets.items(), stats)))
    else:
        for (n, u), s in zip(targets.items(), stats):
            await drive(n, u, model, max_tokens, s)
    done.set()
    rows = await render
    if out_path:
        pathlib.Path(out_path).write_text(json.dumps(
            {"mode": mode, "max_tokens": max_tokens, "concurrency_per_server": len(PROMPTS),
             "note": "demo only; benchmark numbers come from vllm bench serve", "rows": rows}, indent=2))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--target", action="append", required=True, help="name=url")
    ap.add_argument("--mode", choices=["parallel", "sequential"], default="parallel")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t = dict(x.split("=", 1) for x in a.target)
    asyncio.run(run_compare(t, a.model, a.mode, a.max_tokens, in_notebook=False, out_path=a.out))
