# Source references for `compiler_demo.ipynb`

Each API the notebook depends on was checked against real source before it was used.
Pinned versions:

- **vLLM v0.35.0** (latest release, commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914`). Base URL:
  `https://github.com/vllm-project/vllm/blob/v0.35.0/`
- **vLLM v0.17.0** (the minimum required version), to check that field names and loading behaviour hold across the supported range. Base URL:
  `https://github.com/vllm-project/vllm/blob/v0.17.0/`
- **Triton 3.5.0** (wheel contents, paths are relative to site-packages). The PDL checks were also run on Triton 3.9.0.
- **Qwen/Qwen3.5-0.8B** `config.json` on the Hugging Face Hub.

Line numbers below are for v0.35.0 unless marked otherwise.

## Model facts (correction 1)

| Claim | Source |
|---|---|
| 24 layers = 6 × (3 `linear_attention` + 1 `full_attention`) | HF `Qwen/Qwen3.5-0.8B/config.json`: `text_config.layer_types`, `full_attention_interval: 4`, `num_hidden_layers: 24` |
| Layer *i* is built from `config.layer_types[i]`, so 4 layers = 3 Gated DeltaNet + 1 Gated Attention | `vllm/model_executor/models/qwen3_5.py:265` |
| `linear_attention` → `QwenGatedDeltaNetAttention`, `full_attention` → `Qwen3NextAttention` | `vllm/model_executor/models/qwen3_5.py:148-166` |
| head_dim 256, `partial_rotary_factor 0.25` → rotary dim 64; 8 Q heads / 2 KV heads; `attn_output_gate: true`; BF16 | HF config `text_config` |
| Nested `--hf-overrides` dicts are merged into sub-configs after loading (so `{"text_config": {...}}` is tried first) | `vllm/config/model.py:657-668` |
| `--language-model-only` exists | `vllm/config/multimodal.py:330` |
| Qwen3.5 norms are Gemma-style (`weight + 1`) | `vllm/model_executor/models/qwen3_5.py:46`, `vllm/model_executor/layers/layernorm.py` `GemmaRMSNorm.forward_native` |

## PassConfig fields (corrections 2 and 3)

| Claim | Source |
|---|---|
| v0.35 fields: `fuse_norm_quant`, `fuse_act_quant`, `fuse_attn_quant`, `eliminate_noops`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, `fuse_rope_kvcache_cat_mla`, ROCm-only `fuse_act_padding`, `fuse_mla_dual_rms_norm`, `fuse_rope_kvcache`, `fuse_qk_norm_rope_kvcache` | `vllm/config/compilation.py:256-301` |
| v0.17 has a different set (e.g. `enable_sp`, `fuse_gemm_comms`, no `fuse_rope_kvcache_cat_mla`). Hence the runtime introspection | v0.17.0 `vllm/config/compilation.py:102-138` |
| `fuse_norm_quant` = "Fuse the custom RMSNorm + quant ops", `fuse_act_quant` = "SiluMul + quant". Only FP8 quant ops are matched, so these are no-ops on BF16 | `vllm/config/compilation.py:270-273`; warning text "RMSNorm/SiluMul + quant (fp8) fusion" at `:371-374` |
| ROCm-only fields are force-disabled on CUDA | `vllm/config/compilation.py:398-428` |
| Enabled fusions are logged as `Enabled custom fusions: ...` (grepped by `server.scan_log`) | `vllm/config/compilation.py:430-448` |
| `compile_sizes`, `inductor_compile_config`, `inductor_passes`, `cudagraph_capture_sizes`, `debug_dump_path`, `mode` | `vllm/config/compilation.py:718, 738, 742, 802, 577, 563` |
| `debug_dump_path` gets a `rank_{tp}_dp_{dp}` subfolder | `vllm/config/vllm.py:3094-3104` |

## QK-Norm + RoPE fusion (correction 4)

| Claim | Source |
|---|---|
| `enable_qk_norm_rope_fusion` is off by default (v0.17: `= False`; v0.35: `None`, resolved by the optimization level) | v0.17.0 `vllm/config/compilation.py:132`; v0.35 `:280` |
| It adds `SplitCoalescingPass` + `QKNormRoPEFusionPass` | `vllm/compilation/passes/pass_manager.py:257-259` |
| Supported head dims are (64, 128, 256), and the pattern is traced with a cos/sin cache of width `head_dim` (full rotary) | `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py:31, 87-92`; `matcher_utils.py:128` |
| Match count is logged at DEBUG as `Fused QK Norm+RoPE on %s sites` | `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py:269` |
| On CUDA, Qwen3.5 attention already calls `fused_qk_rmsnorm_rope_gate` (split + QK-RMSNorm + partial NeoX RoPE + gate) directly, so the unfused pattern is not in the graph | `vllm/model_executor/models/qwen3_next.py:380-404, 420-446` |
| The **output gate** stays unfused: `use_fused_output_gate = False`, and no code in v0.35 sets it True (`grep -rn use_fused_output_gate vllm/` finds only the init and the check) | `vllm/model_executor/models/qwen3_next.py:405-407, 478-481` |
| The same `sigmoid(gate)` → `attn_output * gate` sequence exists in v0.17 | v0.17.0 `vllm/model_executor/models/qwen3_next.py:942-943` |

## Why the first A100 run showed no compiler effect (fixed)

| Claim | Source |
|---|---|
| All Qwen3.5 architectures (`Qwen3_5ForConditionalGeneration` included) are in vLLM 0.35's breakable-CUDA-graph default set on CUDA | `vllm/config/vllm.py:88-97, 144-176` |
| When enabled (logged as `Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.`), it sets `compilation_config.mode = CompilationMode.NONE`, so there is no torch.compile, no Inductor and no fusion passes | `vllm/config/vllm.py:931-955` |
| With mode NONE, `monitor_torch_compile` logs nothing (it only logs in `VLLM_COMPILE` mode), which is why `torch.compile took` was never found and `debug_dump_path` wrote 0 files | `vllm/compilation/monitor.py:15-60` |
| Opt-out env var | `vllm/envs.py:787-789` |
| vLLM 0.35 also uses an AOT compile cache by default (`Directly load AOT compilation`); `VLLM_DISABLE_COMPILE_CACHE=1` turns it off | `vllm/envs.py:404-411`; `vllm/compilation/decorators.py:288-326, 551-600` |

The notebook keeps true stock (no env) as the baseline. It runs every compiler experiment with `VLLM_USE_BREAKABLE_CUDAGRAPH=0`, and gates that torch.compile actually ran in those servers.

## Custom pass loading (Phase 3)

| Claim | Source |
|---|---|
| Each `inductor_passes[k]` is resolved and stored in `inductor_compile_config[k]`, using `__import__(module).__dict__[func_name]` (top-level package for a dotted module). A non-`InductorPass` object is wrapped in `CallableInductorPass` | `vllm/config/compilation.py:1132-1152`; identical in v0.17.0 `:831-846` |
| Only the entry under `current_platform.pass_key` is added to vLLM's `PostGradPassManager` | `vllm/compilation/backends.py:921-958` |
| `pass_key` is `"post_grad_custom_post_pass"` | `vllm/platforms/interface.py:184-187` |
| Pass order: vLLM passes, then `post_grad_custom_post_pass`, then `fix_functionalization` | `vllm/compilation/passes/pass_manager.py:99-105` |
| vLLM's own tests use that key | `tests/compile/test_compile_ranges.py:100-106` |
| `VllmPatternMatcherPass` / `VllmInductorPass` / `match_table` / `time_and_log`, and the debug summary `fusion pass matches: {...}` | `vllm/compilation/passes/vllm_inductor_pass.py:36-121` |
| Module path is `vllm/compilation/passes/` in both v0.17.0 and v0.35.0 (the old `vllm/compilation/vllm_inductor_pass.py` 404s at v0.17.0). The import fallback is kept for safety | checked via raw.githubusercontent.com |
| `VLLM_DISABLE_COMPILE_CACHE=1` forces passes to run, so their logs appear instead of a cache hit | `vllm/envs.py:405, 1560` |

## PDL (Phase 3)

| Claim | Source |
|---|---|
| vLLM gates PDL on `major >= 9` | `vllm/platforms/cuda.py:805-811` |
| vLLM's own Triton PDL pattern: `tl.extra.cuda.gdc_wait()` / `gdc_launch_dependents()` | `vllm/kernels/triton/fused_pre_fc_norms.py:92-117` |
| Triton exposes `gdc_wait`, `gdc_launch_dependents` and the `launch_pdl` launch option (a field of `CUDAOptions`) | Triton 3.5.0 `triton/language/extra/cuda/gdc.py:13, 28`; `triton/backends/nvidia/compiler.py:120`; `triton/backends/nvidia/driver.py:345` |

The notebook checks for all three at runtime (`fused_op.pdl_support()`) and logs what it finds.

## Benchmarking and profiling (correction 5)

| Claim | Source |
|---|---|
| `vllm bench serve` flags: `--backend` (default `openai`), `--endpoint`, `--base-url`, `--max-concurrency`, `--save-result`, `--result-dir`, `--result-filename`, `--percentile-metrics`, `--metric-percentiles`, `--random-input-len`, `--random-output-len` | `vllm/benchmarks/serve.py:1723-1901`; `vllm/benchmarks/datasets/datasets.py:1608-1916` |
| Result keys `median_tpot_ms`, `p99_tpot_ms`, `median_ttft_ms`, `output_throughput` | `vllm/benchmarks/serve.py:1394, 1497-1501` |
| `VLLM_TORCH_PROFILER_DIR` is gone (v0.17 and v0.35). Profiling uses `--profiler-config {"profiler": "torch" \| "cuda", "torch_profiler_dir": ...}` plus `POST /start_profile` and `/stop_profile`. The notebook still falls back to the env var if it exists | `vllm/config/profiler.py:66-79`; `vllm/engine/arg_utils.py:1948`; `vllm/entrypoints/serve/profile/api_router.py:38` |
| Log lines grepped: `torch.compile took`, `Dynamo bytecode transform time`, `Compiling a graph for`, `Directly load the compiled graph`, `Graph capturing finished`, `Model loading took` | `vllm/compilation/monitor.py:20`; `vllm/compilation/backends.py:272, 379, 1123`; `vllm/v1/worker/gpu/model_runner.py:462, 1248` |

## What was tested here (CPU only, no GPU cells run)

- `nbformat.validate` passes, and every code cell compiles (top-level `await` allowed).
- `custom_pass.CustomFusionPass` was run on a `make_fx` aten graph of `attn * sigmoid(gate) @ W`, with vLLM modules stubbed out. It replaced exactly 1 site. It left broadcast-shape, fp32 and scalar-mul sigmoid uses alone. It pickles, its `uuid()` changes with the tile knobs, and the rewritten graph matches the reference within 1e-2.
- `STATE.md` round-trip, `require_state`, the serving-parity comparison, the search (including resume and parity rejection), log scanning, and report generation (including the $/1B formula and the no-claim-without-parity rule) were exercised against fake results JSONs.
- **Not tested:** anything that needs a GPU or vLLM (server start, Triton kernel execution, real match counts, benchmarks).
