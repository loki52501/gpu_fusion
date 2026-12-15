"""Build Phase 2 configs ONLY from PassConfig / CompilationConfig fields that exist
in the installed vLLM. Field names changed across releases (e.g. the old
`enable_fusion` became fuse_norm_quant + fuse_act_quant), so nothing is hardcoded
without a membership check.
"""
from __future__ import annotations

import dataclasses
import inspect


def _field_names(cls) -> list[str]:
    try:
        return [f.name for f in dataclasses.fields(cls)]
    except TypeError:
        return list(getattr(cls, "model_fields", {}).keys())


def introspect(print_source: bool = True) -> dict:
    from vllm.config import CompilationConfig, PassConfig

    if print_source:
        print(inspect.getsource(PassConfig))
    pc_fields = _field_names(PassConfig)
    cc_fields = _field_names(CompilationConfig)
    hints = {}
    for name in pc_fields:
        try:
            hints[name] = str(PassConfig.__annotations__.get(name, ""))
        except Exception:
            hints[name] = ""
    bool_fields = [n for n in pc_fields if "bool" in hints.get(n, "")
                   and (n.startswith("fuse_") or n.startswith("enable_"))]
    return {"pass_config_fields": pc_fields, "pass_config_bool_fusions": bool_fields,
            "compilation_config_fields": cc_fields}


# Why each fusion would / would not fire on this model (BF16, single GPU, CUDA).
FUSION_NOTES = {
    "fuse_norm_quant": "RMSNorm + FP8 quant: only does something with FP8 quantization; "
                       "Qwen3.5-0.8B is BF16, so expect 0 matches (logged, not claimed as a win).",
    "fuse_act_quant": "SiluMul + FP8 quant: FP8 only; expect no effect on BF16.",
    "fuse_attn_quant": "Attention + FP8 output quant: FP8 only; expect no effect on BF16.",
    "fuse_allreduce_rms": "AllReduce + RMSNorm: needs tensor parallel >= 2; skipped on 1 GPU.",
    "enable_qk_norm_rope_fusion": "QK RMSNorm + RoPE: off by default, tested on sm90/sm100. "
                                  "Its pattern is traced with a full-head-dim cos/sin cache; "
                                  "Qwen3.5 uses partial RoPE (rotary_dim 64 of head_dim 256) and on "
                                  "CUDA already calls fused_qk_rmsnorm_rope_gate directly.",
    "enable_sp": "Sequence parallel: needs TP >= 2; skipped.",
    "fuse_gemm_comms": "GEMM + collective: needs TP >= 2; skipped.",
    "fuse_act_padding": "ROCm/AITER only; skipped on CUDA.",
    "fuse_mla_dual_rms_norm": "MLA models + ROCm only; skipped.",
    "fuse_rope_kvcache": "ROCm only in this release; skipped on CUDA.",
    "fuse_qk_norm_rope_kvcache": "ROCm/AITER only; skipped on CUDA.",
    "fuse_rope_kvcache_cat_mla": "MLA attention only; Qwen3.5 has no MLA; skipped.",
}
SINGLE_GPU_CUDA_CANDIDATES = ["fuse_norm_quant", "fuse_act_quant", "fuse_attn_quant",
                              "enable_qk_norm_rope_fusion"]


def build_phase2_configs(intro: dict, fp8: bool, fx_dump_dir: str) -> tuple[list[dict], list[str]]:
    pcf = set(intro["pass_config_fields"])
    ccf = set(intro["compilation_config_fields"])
    configs: list[dict] = [
        {"name": "stock", "cc": None, "env": None,
         "why": "stock vLLM defaults: torch.compile (VLLM_COMPILE, -O2) + CUDA graphs"},
    ]
    log: list[str] = []
    for f in intro["pass_config_bool_fusions"]:
        note = FUSION_NOTES.get(f, "no note: new field in this vLLM release")
        if f in SINGLE_GPU_CUDA_CANDIDATES:
            configs.append({"name": f"{f}=on", "cc": {"pass_config": {f: True}}, "why": note,
                            "expect_noop": f.endswith("_quant")})
        else:
            log.append(f"skip {f}: {note}")
    if "enable_qk_norm_rope_fusion" in pcf:
        configs.append({"name": "enable_qk_norm_rope_fusion=off",
                        "cc": {"pass_config": {"enable_qk_norm_rope_fusion": False}},
                        "why": "explicit OFF control for the QK-norm-rope A/B"})
    else:
        log.append("enable_qk_norm_rope_fusion not in PassConfig in this vLLM: QK A/B skipped")
    if "compile_sizes" in ccf:
        configs.append({"name": "compile_sizes", "cc": {"compile_sizes": [1, 2, 4, 8, 16]},
                        "why": "static-shape Inductor graphs for small decode batches. In vLLM 0.33 "
                               "every single-size compile is also max-autotuned + coordinate-descent "
                               "tuned (compiler_interface.py:770-776), so it compiles for ~8 min: "
                               "25-minute startup budget",
                        "timeout_s": 1500})
    if "cudagraph_capture_sizes" in ccf:
        configs.append({"name": "cudagraph_sizes_dense",
                        "cc": {"cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]},
                        "why": "denser capture list: less padding waste between captured sizes"})
    if "inductor_compile_config" in ccf:
        configs.append({"name": "max_autotune",
                        "cc": {"inductor_compile_config": {"max_autotune": True,
                                                           "coordinate_descent_tuning": True}},
                        "why": "Inductor autotuning; 8-minute compile budget", "timeout_s": 480})
    if not fp8:
        log.append("GPU has no FP8 (sm < 89): FP8 quant fusions are doubly irrelevant here.")
    log.append("Model is BF16: fuse_*_quant passes need FP8 quant ops in the graph; "
               "a 0-match result is the expected outcome, not a failure.")
    return configs, log


def breakable_cudagraph_default(architecture: str = "Qwen3_5ForConditionalGeneration") -> dict:
    """Is this architecture in vLLM's breakable-CUDA-graph default set (which forces
    compile mode NONE)? In 0.33.0 Qwen3.5 is not in the set; in 0.35.0 it is."""
    try:
        from vllm.config.vllm import default_breakable_cudagraph_architectures

        archs = default_breakable_cudagraph_architectures()
        return {"known": True, "architecture": architecture, "compile_off_by_default": architecture in archs}
    except Exception as e:  # older vLLM: no breakable CUDA graph default
        return {"known": False, "architecture": architecture, "compile_off_by_default": False,
                "note": f"{type(e).__name__}: {e}"}


def debug_dump_config(intro: dict, path: str) -> dict | None:
    if "debug_dump_path" not in intro["compilation_config_fields"]:
        return None
    return {"debug_dump_path": path}


def custom_pass_hook_key() -> dict:
    """Find how this vLLM wires `inductor_passes` (see README_REFERENCES.md).

    In vLLM 0.17..0.35, CompilationConfig.__post_init__ does
        self.inductor_compile_config[k] = <resolved pass>
    for each inductor_passes item, and VllmBackend.configure_post_pass() only
    picks up the entry stored under current_platform.pass_key
    ("post_grad_custom_post_pass") and appends it to the PostGradPassManager.
    Any other key would be handed to Inductor as an unknown config option.
    The qualified name is resolved with `__import__(module).__dict__[name]`,
    which returns the TOP-LEVEL package for dotted modules, so the module must
    be importable by a top-level name (we put passes/ on PYTHONPATH).
    """
    from vllm.config import CompilationConfig
    from vllm.platforms import current_platform

    src = inspect.getsource(CompilationConfig.__post_init__)
    key = getattr(current_platform, "pass_key", "post_grad_custom_post_pass")
    return {
        "pass_key": key,
        "uses_inductor_compile_config": "inductor_compile_config[k]" in src,
        "resolver_is_top_level_import": "__import__(module).__dict__[func_name]" in src,
    }
