"""Phase 4: small evolutionary search over tile params + fusion toggles.

Each candidate must pass passes/test_parity.py (kernel allclose) before it is
benchmarked; ranking is by Tier 1 median TPOT from `vllm bench serve`.
The log (results/phase4_search_log.json) is rewritten after every candidate so
the search resumes after a Colab reset.
"""
from __future__ import annotations

import copy
import json
import random
import sys

from common import DIRS, load_json, run, save_json

LOG = DIRS["results"] / "phase4_search_log.json"


def space(pdl_ok: bool, qk_ok: bool) -> dict:
    return {
        "block": [256, 512, 1024, 2048, 4096],
        "warps": [1, 2, 4, 8],
        "pdl": [0, 1] if pdl_ok else [0],
        "qk_norm_rope": [False, True] if qk_ok else [None],
        "custom_pass": [True, True, False],  # weighted toward the pass being on
    }


def _key(c: dict) -> str:
    return json.dumps({k: c[k] for k in sorted(c)}, sort_keys=True)


def _random(sp: dict, rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in sp.items()}


def _mutate(c: dict, sp: dict, rng: random.Random) -> dict:
    m = dict(c)
    k = rng.choice(list(sp))
    m[k] = rng.choice(sp[k])
    return m


def load_log() -> dict:
    if LOG.exists():
        return load_json(LOG)
    return {"candidates": []}


def parity_gate(c: dict) -> tuple[bool, str]:
    if not c["custom_pass"]:
        return True, "custom pass off: kernel parity not applicable"
    tag = f"search_b{c['block']}_w{c['warps']}{'_pdl' if c['pdl'] else ''}"
    cmd = [sys.executable, str(DIRS["passes"] / "test_parity.py"), "--block", str(c["block"]),
           "--warps", str(c["warps"]), "--tag", tag, "--no-bench", "--out-dir", str(DIRS["results"])]
    if c["pdl"]:
        cmd.append("--pdl")
    p = run(cmd, timeout=600)
    return p.returncode == 0, f"results/phase3_parity_{tag}.json (exit {p.returncode})"


def candidate_config(c: dict, base_cc: dict | None, pass_key: str) -> tuple[dict | None, dict]:
    cc = copy.deepcopy(base_cc) if base_cc else {}
    if c["qk_norm_rope"] is not None:
        cc.setdefault("pass_config", {})["enable_qk_norm_rope_fusion"] = c["qk_norm_rope"]
    if c["custom_pass"]:
        cc.setdefault("inductor_passes", {})[pass_key] = "custom_pass.CUSTOM_FUSION_PASS"
    # every candidate needs torch.compile on (Qwen3.5 defaults to compile mode NONE in vLLM 0.35)
    env = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
           "CORAL_BLOCK": c["block"], "CORAL_WARPS": c["warps"], "CORAL_PDL": c["pdl"]}
    return (cc or None), env


def run_search(evaluate, pdl_ok: bool, qk_ok: bool, n_total: int = 12, n_seed: int = 6,
               seed: int = 0) -> dict:
    """evaluate(candidate) -> dict with 'median_tpot_ms' etc. (caller starts/stops servers)."""
    sp = space(pdl_ok, qk_ok)
    rng = random.Random(seed)
    log = load_log()
    done = {_key(e["candidate"]) for e in log["candidates"]}

    def record(c, entry):
        log["candidates"].append({"candidate": c, **entry})
        save_json(LOG, log)

    def try_one(c):
        if _key(c) in done:
            return
        done.add(_key(c))
        ok, detail = parity_gate(c)
        if not ok:
            print(f"  candidate {c}: parity FAIL -> skipped")
            record(c, {"parity_passed": False, "parity_detail": detail})
            return
        try:
            res = evaluate(c)
            record(c, {"parity_passed": True, "parity_detail": detail, **res})
        except Exception as e:
            record(c, {"parity_passed": True, "parity_detail": detail, "error": str(e)})

    attempts = 0
    while len(done) < n_seed and attempts < 200:
        try_one(_random(sp, rng))
        attempts += 1
    while len(done) < n_total and attempts < 400:
        ranked = sorted([e for e in log["candidates"] if e.get("median_tpot_ms")],
                        key=lambda e: e["median_tpot_ms"])
        parent = ranked[min(len(ranked) - 1, rng.randrange(2))]["candidate"] if ranked else _random(sp, rng)
        try_one(_mutate(parent, sp, rng))
        attempts += 1
    ranked = sorted([e for e in log["candidates"] if e.get("median_tpot_ms")],
                    key=lambda e: e["median_tpot_ms"])
    log["ranking"] = [{"rank": i + 1, "candidate": e["candidate"], "median_tpot_ms": e["median_tpot_ms"],
                       "result_file": e.get("result_file")} for i, e in enumerate(ranked)]
    save_json(LOG, log)
    return log
