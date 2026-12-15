"""Fused sigmoid output gate for Qwen3.5 Gated Attention: out = x * sigmoid(gate).

Why this op: in the torch.compile implementation of Qwen3.5 (vLLM <= 0.33,
vllm/model_executor/models/qwen3_next.py:467 at v0.33.0) the attention output is
gated with a plain `attn_output * torch.sigmoid(gate)`. The QK-norm+RoPE+gate
split before it is already one Triton kernel on CUDA (fused_qk_rmsnorm_rope_gate),
so the output gate is the piece of the Gated Attention block that vLLM's fusion
passes leave to Inductor's generic pointwise fusion. vLLM >= 0.34 hand-fuses the
same thing (use_fused_output_gate = True, vllm/models/qwen3_5/nvidia/model.py:348)
in an eager, uncompiled implementation, which is why this notebook pins 0.33.0.

Tunables come from env vars so Phase 4 can search them without code changes:
  CORAL_BLOCK  (default 1024)  elements per program along the hidden dim
  CORAL_WARPS  (default 4)
  CORAL_PDL    (default 0)     1 = programmatic dependent launch (sm_90+ only)
"""
from __future__ import annotations

import dataclasses
import os

import torch
import triton
import triton.language as tl


def pdl_support() -> dict:
    """Does the installed Triton have the PDL pieces? (checked, never assumed)"""
    info = {"triton": triton.__version__, "gdc_wait": False, "gdc_launch_dependents": False,
            "launch_pdl_option": False}
    try:
        cuda_ext = tl.extra.cuda
        info["gdc_wait"] = hasattr(cuda_ext, "gdc_wait")
        info["gdc_launch_dependents"] = hasattr(cuda_ext, "gdc_launch_dependents")
    except Exception:
        pass
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        info["launch_pdl_option"] = "launch_pdl" in {f.name for f in dataclasses.fields(CUDAOptions)}
    except Exception:
        pass
    info["usable"] = all(info[k] for k in ("gdc_wait", "gdc_launch_dependents", "launch_pdl_option"))
    return info


def _cfg():
    return (int(os.environ.get("CORAL_BLOCK", "1024")), int(os.environ.get("CORAL_WARPS", "4")),
            os.environ.get("CORAL_PDL", "0") == "1")


@triton.jit
def _sigmoid_gate_mul_kernel(x_ptr, g_ptr, out_ptr, x_row_stride, g_row_stride, out_row_stride,
                             n_cols, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    if USE_PDL:
        # wait for the producer kernel (attention) before reading its output
        tl.extra.cuda.gdc_wait()
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * g_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(g)
    if USE_PDL:
        # let the consumer (o_proj GEMM) start its prologue early
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * out_row_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def sigmoid_gate_mul_triton(x: torch.Tensor, g: torch.Tensor, block: int | None = None,
                            warps: int | None = None, pdl: bool | None = None) -> torch.Tensor:
    b0, w0, p0 = _cfg()
    block = block or b0
    warps = warps or w0
    pdl = p0 if pdl is None else pdl
    assert x.shape == g.shape and x.dim() == 2, (x.shape, g.shape)
    if x.stride(-1) != 1:
        x = x.contiguous()
    if g.stride(-1) != 1:
        g = g.contiguous()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n_rows, n_cols = x.shape
    if n_rows == 0:
        return out
    grid = (n_rows, triton.cdiv(n_cols, block))
    kwargs = {"num_warps": warps}
    if pdl:
        kwargs["launch_pdl"] = True
    _sigmoid_gate_mul_kernel[grid](x, g, out, x.stride(0), g.stride(0), out.stride(0), n_cols,
                                   BLOCK=block, USE_PDL=pdl, **kwargs)
    return out


def reference(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Exactly what vLLM runs today: attn_output * torch.sigmoid(gate)."""
    return x * torch.sigmoid(g)


# ---- torch custom op so the FX graph can call it (opaque to Inductor) ----------------
@torch.library.custom_op("coral::sigmoid_gate_mul", mutates_args=())
def sigmoid_gate_mul(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return sigmoid_gate_mul_triton(x, g)


@sigmoid_gate_mul.register_fake
def _(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)
