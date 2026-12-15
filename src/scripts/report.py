"""demo/FOUNDER_REPORT.md, generated ONLY from results/*.json.

Rule: every number in the report is read from a results JSON and is tagged with
its source file. The only number not from a JSON is the hourly GPU price,
which you pass in (gpu_hourly_usd) and which is labelled as an input.
Speedups are only stated when the serving parity gate (temperature=0 match)
passed; otherwise the report says so and shows raw numbers without a claim.
"""
from __future__ import annotations

import glob
import json
import pathlib

from common import DIRS

R = DIRS["results"]


def _j(name: str):
    p = R / name
    return (json.loads(p.read_text()), name) if p.exists() else (None, name)


def _f(x, nd=2):
    return f"{x:,.{nd}f}" if isinstance(x, (int, float)) else "n/a"


def usd_per_1b(tok_s, rate):
    if not isinstance(tok_s, (int, float)) or tok_s <= 0 or rate is None:
        return None
    return rate / (tok_s * 3600.0) * 1e9


def build(gpu_hourly_usd: float | None = None, out_path: pathlib.Path | None = None) -> str:
    out_path = out_path or (DIRS["demo"] / "FOUNDER_REPORT.md")
    used: list[str] = []
    L: list[str] = ["# Coral Bricks: compiler optimization report", "",
                    "_Generated from results/*.json only. Source file follows each number._", ""]

    hw, hwn = _j("hardware.json")
    if hw:
        used.append(hwn)
        L += ["## Hardware", f"- GPU: {hw['gpu_name']} (sm_{hw['sm']}, {hw['vram_gb']} GB) [{hwn}]",
              f"- vLLM {hw['vllm']}, torch {hw['torch']}, triton {hw['triton']} [{hwn}]", ""]

    scan, scann = _j("phase1_baseline_server_log_scan.json")
    hwq = (hw or {}).get("qwen35_impl")
    if scan or hwq:
        L.append("## Compile mode of the stock baseline")
        if hwq:
            L.append(f"- Qwen3.5 implementation loaded: `{hwq.get('module')}` "
                     f"(torch.compiled: {hwq.get('compiled')}) [{hwn}]")
        if scan:
            used.append(scann)
            sm = scan.get("summary", {})
            L.append(f"- torch.compile ran: {sm.get('torch_compile_ran')}; breakable CUDA graphs "
                     f"auto-enabled: {sm.get('breakable_cudagraph')}; CUDA graphs captured: "
                     f"{sm.get('cudagraphs_captured')} [{scann}]")
        L += ["- If torch.compile did not run, every compiler setting was inert and no tuned number "
              "below can be attributed to the compiler.", ""]

    par2, par2n = _j("phase2_serving_parity.json")
    par3, par3n = _j("phase3_serving_parity.json")
    qual, qualn = _j("phase4_quality.json")
    gates = [(n, g) for g, n in ((par2, par2n), (par3, par3n), (qual, qualn)) if g]
    parity_ok = bool(gates) and all(g.get("passed") for _, g in gates)
    L += ["## Parity gates (must pass before any speedup claim)"]
    if not gates:
        L.append("- No serving parity result found: **no speedup is claimed.**")
    for n, g in gates:
        used.append(n)
        L.append(f"- {g['label']}: {'PASS' if g['passed'] else 'FAIL'}, exact-match "
                 f"{_f(100 * g['exact_match_rate'], 1)}% of {g['n']} prompts (need "
                 f"{_f(100 * g['min_exact_required'], 0)}%) [{n}]")
    for p in sorted(glob.glob(str(R / "phase3_parity_*.json"))):
        d = json.loads(pathlib.Path(p).read_text())
        n = pathlib.Path(p).name
        used.append(n)
        L.append(f"- kernel allclose {d['tag']}: {'PASS' if d['passed'] else 'FAIL'} "
                 f"(atol=rtol={d['atol']}, {len(d['cases'])} cases) [{n}]")
    L.append("")

    # ---- headline sweep
    base = {int(pathlib.Path(p).stem.split("_c")[-1]): p for p in glob.glob(str(R / "phase1_baseline_c*.json"))}
    tuned_prefix = next((p for p in ("final_tuned", "phase3_tuned", "phase2_tuned")
                         if glob.glob(str(R / f"{p}_c*.json"))), "phase2_tuned")
    tuned = {int(pathlib.Path(p).stem.split("_c")[-1]): p for p in glob.glob(str(R / f"{tuned_prefix}_c*.json"))}
    if base:
        m0 = json.loads(pathlib.Path(base[min(base)]).read_text()).get("coral_meta", {})
        L += [f"## Serving sweep: stock vs tuned (`{tuned_prefix}`), vllm bench serve, random dataset, "
              f"input {m0.get('input_len', 'n/a')} / output {m0.get('output_len', 'n/a')} tokens, "
              f"{m0.get('num_prompts', 'n/a')} prompts [{pathlib.Path(base[min(base)]).name}]", "",
              f"Hourly GPU rate (input you supplied, not measured): "
              f"{'$' + _f(gpu_hourly_usd) if gpu_hourly_usd is not None else 'NOT SET: pass gpu_hourly_usd'}", "",
              "| conc | stock out tok/s | tuned out tok/s | stock p99 TPOT ms | tuned p99 TPOT ms | "
              "stock $/1B out tok | tuned $/1B out tok | throughput change | sources |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(base):
            b = json.loads(pathlib.Path(base[c]).read_text())
            bn = pathlib.Path(base[c]).name
            used.append(bn)
            t, tn = (None, "-")
            if c in tuned:
                t = json.loads(pathlib.Path(tuned[c]).read_text())
                tn = pathlib.Path(tuned[c]).name
                used.append(tn)
            bt, tt = b.get("output_throughput"), (t or {}).get("output_throughput")
            same_protocol = (t is not None and b.get("coral_meta", {}).get("bench_protocol")
                             == t.get("coral_meta", {}).get("bench_protocol"))
            if t and not same_protocol:
                change = "not comparable (different bench protocol: rerun Phase 1)"
            elif t and parity_ok and isinstance(bt, (int, float)) and isinstance(tt, (int, float)) and bt > 0:
                change = f"{_f(100 * (tt / bt - 1), 1)}%"
            elif t:
                change = "not claimed (parity gate not passed)"
            else:
                change = "n/a"
            L.append(f"| {c} | {_f(bt, 1)} | {_f(tt, 1)} | {_f(b.get('p99_tpot_ms'))} | "
                     f"{_f((t or {}).get('p99_tpot_ms'))} | {_f(usd_per_1b(bt, gpu_hourly_usd))} | "
                     f"{_f(usd_per_1b(tt, gpu_hourly_usd))} | {change} | {bn}, {tn} |")
        L += ["", "$/1B output tokens = hourly_rate / (output_throughput tok/s x 3600) x 1e9.", ""]

    # ---- traffic matrix
    cells = []
    for srv in ("stock", "tuned"):
        for prof in ("interactive", "batch"):
            d, n = _j(f"phase4_matrix_{srv}_{prof}.json")
            if d:
                used.append(n)
                cells.append((srv, prof, d, n))
    if cells:
        L += ["## Traffic matrix", "", "| server | profile | conc | in/out | median TTFT ms | p99 TPOT ms | out tok/s | $/1B out tok | source |",
              "|---|---|---|---|---|---|---|---|---|"]
        for srv, prof, d, n in cells:
            m = d.get("coral_meta", {})
            L.append(f"| {srv} | {prof} | {m.get('concurrency')} | {m.get('input_len')}/{m.get('output_len')} | "
                     f"{_f(d.get('median_ttft_ms'))} | {_f(d.get('p99_tpot_ms'))} | {_f(d.get('output_throughput'), 1)} | "
                     f"{_f(usd_per_1b(d.get('output_throughput'), gpu_hourly_usd))} | {n} |")
        L.append("")

    # ---- phase summaries
    for name, title in (("phase2_summary.json", "Phase 2: built-in tuning on Tier 1"),
                        ("phase3_summary.json", "Phase 3: custom fusion pass on Tier 1")):
        d, n = _j(name)
        if not d:
            continue
        used.append(n)
        L += [f"## {title}", "", "| config | median TPOT ms | p99 TPOT ms | matches / notes | source |", "|---|---|---|---|---|"]
        for row in d.get("rows", []):
            L.append(f"| {row.get('name')} | {_f(row.get('median_tpot_ms'))} | {_f(row.get('p99_tpot_ms'))} | "
                     f"{row.get('notes', '')} | {row.get('result_file', n)} |")
        if d.get("winner"):
            L.append(f"\nWinner recorded: **{d['winner']}** [{n}]")
        L.append("")

    s, sn = _j("phase4_search_log.json")
    if s and s.get("ranking"):
        used.append(sn)
        L += ["## Phase 4 search (top 5 by Tier 1 median TPOT)", "", "| rank | candidate | median TPOT ms |", "|---|---|---|"]
        for r in s["ranking"][:5]:
            L.append(f"| {r['rank']} | `{json.dumps(r['candidate'])}` | {_f(r['median_tpot_ms'])} |")
        skipped = [c for c in s["candidates"] if not c.get("parity_passed")]
        L += ["", f"Candidates rejected by kernel parity: {len(skipped)} of {len(s['candidates'])} [{sn}]", ""]

    for srv in ("stock", "tuned"):
        d, n = _j(f"phase4_lmeval_{srv}.json")
        if d:
            used.append(n)
            L.append(f"- lm_eval ({srv}): `{json.dumps(d.get('summary', {}))}` [{n}]")

    live, ln = _j("demo_live_compare.json")
    if live:
        used.append(ln)
        L += ["", "## Live demo (illustration only, not a benchmark)"]
        for r in live["rows"]:
            L.append(f"- {r['server']}: {r['tok_per_s']} tok/s, p99 TPOT {r['p99_tpot_ms']} ms [{ln}]")

    L += ["", "## Sources", *[f"- results/{u}" for u in dict.fromkeys(used)]]
    text = "\n".join(L) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    return text
