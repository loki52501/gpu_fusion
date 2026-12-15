"""Kernel parity gate for passes/fused_op.py. Exit code 0 = PASS, 1 = FAIL.

Shapes: B in {1, 4, 16, 32} tokens x D, where D = num_heads * head_dim of
Qwen3.5-0.8B Gated Attention = 8 * 256 = 2048 (plus 4096 to cover larger models).
Inputs: normal N(0,1) and outliers (gate +/-60 saturating the sigmoid, x up to 3e4).
Check: torch.allclose(fused, x * sigmoid(g), atol=1e-2, rtol=1e-2) in bf16.
Also times fused vs eager vs torch.compile (Inductor) with triton.testing.do_bench.

    python test_parity.py --block 1024 --warps 4 [--pdl] [--tag name] [--no-bench]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import torch
import triton

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fused_op import pdl_support, reference, sigmoid_gate_mul_triton  # noqa: E402

BATCHES = [1, 4, 16, 32]
DIMS = [2048, 4096]
ATOL = RTOL = 1e-2


def make(kind: str, b: int, d: int, gen: torch.Generator):
    x = torch.randn(b, d, generator=gen, device="cuda", dtype=torch.float32)
    g = torch.randn(b, d, generator=gen, device="cuda", dtype=torch.float32)
    if kind == "outlier":
        idx = torch.randint(0, d, (max(1, d // 64),), generator=gen, device="cuda")
        g[:, idx] = 60.0
        g[:, idx.flip(0)[: max(1, d // 128)]] = -60.0
        x[:, idx[: max(1, d // 256)]] = 3.0e4
    return x.to(torch.bfloat16), g.to(torch.bfloat16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=int(os.environ.get("CORAL_BLOCK", "1024")))
    ap.add_argument("--warps", type=int, default=int(os.environ.get("CORAL_WARPS", "4")))
    ap.add_argument("--pdl", action="store_true", default=os.environ.get("CORAL_PDL", "0") == "1")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--out-dir", default=os.environ.get("CORAL_RESULTS",
                                                       str(pathlib.Path(__file__).resolve().parent.parent / "results")))
    a = ap.parse_args()
    tag = a.tag or f"b{a.block}_w{a.warps}{'_pdl' if a.pdl else ''}"
    sup = pdl_support()
    if a.pdl and not sup["usable"]:
        print(f"[FAIL] PDL requested but installed Triton lacks it: {sup}")
        return 1
    gen = torch.Generator(device="cuda").manual_seed(0)
    cases, ok_all = [], True
    for d in DIMS:
        for b in BATCHES:
            for kind in ("normal", "outlier"):
                x, g = make(kind, b, d, gen)
                try:
                    y = sigmoid_gate_mul_triton(x, g, block=a.block, warps=a.warps, pdl=a.pdl)
                    torch.cuda.synchronize()
                    ref = reference(x, g)
                    ok = bool(torch.allclose(y.float(), ref.float(), atol=ATOL, rtol=RTOL))
                    err = float((y.float() - ref.float()).abs().max())
                except Exception as e:  # bad tile configs can fail to compile/launch
                    ok, err = False, f"{type(e).__name__}: {e}"
                ok_all &= ok
                cases.append({"B": b, "D": d, "inputs": kind, "allclose": ok, "max_abs_err": err})
                print(f"  B={b:<3} D={d:<5} {kind:<8} allclose={ok} max_abs_err={err}")
    bench = {}
    if ok_all and not a.no_bench:
        compiled = torch.compile(reference)
        for b in (1, 32):
            x, g = make("normal", b, 2048, gen)
            compiled(x, g)
            bench[f"B{b}_D2048"] = {
                "fused_us": 1000 * triton.testing.do_bench(lambda: sigmoid_gate_mul_triton(x, g, a.block, a.warps, a.pdl)),
                "eager_us": 1000 * triton.testing.do_bench(lambda: reference(x, g)),
                "inductor_us": 1000 * triton.testing.do_bench(lambda: compiled(x, g)),
            }
        print("  microbench (us):", json.dumps(bench, indent=1))
    res = {"tag": tag, "block": a.block, "warps": a.warps, "pdl": a.pdl, "atol": ATOL, "rtol": RTOL,
           "passed": ok_all, "cases": cases, "microbench_us": bench, "pdl_support": sup,
           "device": torch.cuda.get_device_name(), "torch": torch.__version__,
           "triton": triton.__version__}
    out = pathlib.Path(a.out_dir) / f"phase3_parity_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"[{'PASS' if ok_all else 'FAIL'}] kernel parity {tag} -> {out}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
