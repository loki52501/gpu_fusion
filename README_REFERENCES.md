# Source references for `compiler_demo.ipynb`

Each API the notebook depends on was checked against real source before it was used.
Pinned versions:

- **vLLM v0.33.0** is the version the notebook installs (`vllm==0.33.0`; its wheel requires `torch==2.14.0`). Base URL:
  `https://github.com/vllm-project/vllm/blob/v0.33.0/`
- **vLLM v0.35.0** (commit `4cc0dd4`) is cited only where it differs, which is why the notebook is pinned. Base URL:
  `https://github.com/vllm-project/vllm/blob/v0.35.0/`
- **vLLM v0.17.0** is the minimum in the project spec. It is used to check that field names and pass loading hold across the range.
- **Triton 3.5.0** (wheel contents). The PDL checks were also run on Triton 3.8.0 / 3.9.0.
- **Qwen/Qwen3.5-0.8B** `config.json` on the Hugging Face Hub.

Line numbers are for **v0.33.0** unless marked otherwise.

## Why the earlier A100 runs measured stock vs stock, and the fix

| Claim | Source |
|---|---|
| In **v0.34.0 and later**, the registry maps `Qwen3_5ForConditionalGeneration` to the package `vllm.models.qwen3_5`. In **v0.17.0-v0.33.0** it maps to `qwen3_5`, i.e. `vllm/model_executor/models/qwen3_5.py` | v0.35.0 `vllm/model_executor/models/registry.py:636-639`; v0.33.0 `registry.py:617` (checked at every minor tag from v0.17.0 to v0.35.0) |
| On CUDA, `vllm.models.qwen3_5` imports `nvidia/model.py`, described as "eager + breakable CUDA-graph modelling code with explicit fused kernels". Only non-CUDA/ROCm/XPU platforms keep the torch.compile implementation | v0.35.0 `vllm/models/qwen3_5/__init__.py:1-26` |
| That NVIDIA implementation has **no `@support_torch_compile`** (0 occurrences in the file). `class Qwen3_5Model(nn.Module, EagleModelMixin)` is a plain module, so no `--compilation-config`, PassConfig field, env var or custom Inductor pass can run on it | v0.35.0 `vllm/models/qwen3_5/nvidia/model.py:487` |
| It also sets `self.self_attn.use_fused_output_gate = True` for every attention layer, i.e. it hand-fuses the output gate with vLLM's `fused_sigmoid_gate_mul` | v0.35.0 `vllm/models/qwen3_5/nvidia/model.py:348` |
| v0.35 also auto-enables breakable CUDA graphs for the Qwen3.5 architectures, which forces compile mode NONE. `VLLM_USE_BREAKABLE_CUDAGRAPH=0` only undoes that part, and the model above still isn't compiled. That's why the second run still showed no torch.compile | v0.35.0 `vllm/config/vllm.py:88-97, 144-176, 931-955` |
| In **v0.33.0**, Qwen3.5 is **not** in the breakable-CUDA-graph default set (it lists DeepSeek-V4, Qwen4Exp and others) | v0.33.0 `vllm/config/vllm.py:76-109, 113-128`; `_maybe_enable_breakable_cudagraph` at `:842-866` |
| In v0.33.0, `Qwen3_5Model` is decorated with `@support_torch_compile`, so stock vLLM compiles it (VLLM_COMPILE, -O2) | v0.33.0 `vllm/model_executor/models/qwen3_5.py:213-223` |
| `monitor_torch_compile` only logs `torch.compile took ...` in VLLM_COMPILE mode, so a missing line means the model was not compiled | v0.33.0 `vllm/compilation/monitor.py:20, 40, 55-62` |

**Corrections to earlier statements.** Two things I said before were wrong:
- "Nothing in vLLM 0.35 sets `use_fused_output_gate` True." False: `nvidia/model.py:348` does. My source checkout had left out `vllm/models/`.
- "`VLLM_USE_BREAKABLE_CUDAGRAPH=0` restores torch.compile." False on 0.34+, for the reason in the table above.

**The fix:** pin `vllm==0.33.0`. The hardware cell reads the registry and the resolved model file and stops if the implementation isn't torch.compiled (`hw.qwen35_impl`). Phase 1 gates `phase1_torch_compile_ran` on the stock log, and Phases 2-4 call `phases.require_compiled_stock()` and refuse to run without it. Any Tier 1 row whose server log shows no torch.compile is marked invalid and can't win.

## Fixes from the first v0.33.0 A100 run

| Finding in the run | Source | Fix |
|---|---|---|
| `compile_sizes [1,2,4,8,16]`: `torch.compile took 468.07 s`, then 118 s of warmup, then the notebook's 600 s timeout killed it during CUDA-graph capture. Each single-size compile is also max-autotuned | `vllm/compilation/compiler_interface.py:769-776` (`set_inductor_config`: `max_autotune` and `coordinate_descent_tuning` for `is_single_size()` ranges); defaults `VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE=1`, `..._COORDINATE_DESCENT_TUNING=1` at `vllm/envs.py:2081-2088` | 25-minute startup budget for that row; the markdown states the cost |
| After the failure, the notebook retried with the flat `{"num_hidden_layers": 4}` override, which wrote over the first attempt's log (root cause lost), and the flat form doesn't truncate Qwen3.5's nested text config | the nested override merges into `text_config` (`vllm/config/model.py:625-629`) | Once Phase 1 records the working override, no fallback is tried. Every Tier 1 server must load < 1 GiB of weights or it's rejected. A fallback attempt gets its own log, and failures print the first traceback (the EngineCore's real error) |
| Stock vs stock on Tier 1: 4.68 vs 4.33 ms (8% "noise") with no warmup | `--num-warmups` (default 0) runs untimed requests at the benchmark concurrency before measuring: `vllm/benchmarks/serve.py:1781, 926-948` | `--num-warmups max(8, 2×concurrency)` on every benchmark; `bench_protocol: 2` recorded, and the report refuses to compare across protocols |
| `qk_sites=0` was ambiguous: `sum()` over zero log lines is also 0. The pass logs unconditionally when it runs, and logs warnings when it disables itself | `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py:267-269` (`__call__` → DEBUG line), `:215, 224, 231` (early-return warnings) | `None` = never logged, 0 = ran and matched nothing; warnings are captured |
| Match-count "probe" starts doubled the cost of every `pass_config` row (probe with cache disabled, then a second full compile) | A custom `VLLM_LOGGING_CONFIG_PATH` dictConfig replaces vLLM's config (`vllm/logger.py:255-269`), and vLLM's record factory is still installed (`:228-231`); the path is read by `LoggingConfig` (`vllm/config/logging.py:42-43`) | One run per row: fresh compile + DEBUG for `vllm.compilation.*` only. Tested against the real vLLM 0.33.0 logger: compilation DEBUG lines print, scheduler DEBUG lines don't |
| Tier 1 warm start 64 s (gate 45 s) with `torch.compile` only 0.38 s, so compile isn't the cost | `Model loading took ... seconds` (`model_runner.py:429`), `Initial profiling/warmup run took` (`vllm/compilation/monitor.py:92`), `Graph capturing finished` (`model_runner.py:1164`), `init engine (...) took` (`vllm/v1/engine/core.py:396-413`) | Phase 1a prints this breakdown; the gate stays honest (FAIL) |

## Phase 2c (`debug_dump_path`) on vLLM 0.33 + torch 2.14 + Python 3.13

| Problem | Source | Fix |
|---|---|---|
| `debug_dump_path` makes vLLM 0.33 call `depyf.prepare_debug()` (no compat layer) around the compile | v0.33.0 `vllm/compilation/monitor.py:42-49`; v0.35.0 adds `vllm/compilation/depyf_compat.py` for exactly the next row | `scripts/depyf_fix/usercustomize.py`, on `PYTHONPATH` for the 2c server only (Python's `site` module imports `usercustomize` at start-up) |
| depyf 0.20.0's hook is `patched_load_by_key_path(key, path, linemap=None, attrs=None)`, but torch 2.14's `PyCodeCache.load()` always passes `set_sys_modules=`, so the compile dies with `TypeError: patched_load_by_key_path() got an unexpected keyword argument 'set_sys_modules'` | depyf 0.20.0 `depyf/explain/patched_load_by_key_path.py`, `enable_debugging.py:176-185`; torch v2.14.0 `torch/_inductor/codecache.py:4785-4795` (callers include `async_compile.py:480`, `codecache.py:4889`, `select_algorithm.py:2962`) | Replace the hook with one that accepts and forwards `**kwargs`, the same patch as v0.35.0's `depyf_compat._patch_load_by_key_path`. **Reproduced on CPU** (torch 2.15, Python 3.13): TypeError without it, works with it |
| Python 3.13's `dis` prints jump targets as labels (`to L1`); depyf's `Instruction.get_jump_target` does `int("L1")`, and the `ValueError` escapes `DebuggableHook` (which only catches `DecompilationError`/`SyntaxError`) into Dynamo as `InternalTorchDynamoError` | depyf 0.20.0 `depyf/code_transform.py:39-41`, `explain/enable_debugging.py` (`DebuggableHook.__call__`) | For labels, use `argval` (already the absolute offset in 3.13); make any decompiler exception non-fatal (return `None`, so Dynamo keeps its own bytecode). **Reproduced on CPU**: a real `torch.compile` under `prepare_debug` crashes without it and compiles + dumps 4 files with it |
| The old target check counted only `aten.sigmoid`, but depyf's Dynamo-level dumps spell it `torch.sigmoid` (the CPU reproduction dumped 18 `torch.sigmoid`, 0 `aten.sigmoid`) | dumped files | Count both. A failed dump server is now a FAIL gate with its root cause, not an uncaught exception |

## Model facts

| Claim | Source |
|---|---|
| 24 layers = 6 × (3 `linear_attention` + 1 `full_attention`); head_dim 256; `partial_rotary_factor 0.25` → rotary dim 64; 8 Q / 2 KV heads; `attn_output_gate: true`; BF16 | HF `Qwen/Qwen3.5-0.8B/config.json` (`text_config`) |
| Layer *i* is built from `config.layer_types[i]`, so 4 layers = 3 Gated DeltaNet + 1 Gated Attention | `vllm/model_executor/models/qwen3_5.py:259` |
| `linear_attention` → `QwenGatedDeltaNetAttention`, `full_attention` → `Qwen3NextAttention` | `vllm/model_executor/models/qwen3_5.py:150, 158` |
| Norms are Gemma-style (`weight + 1`) | `vllm/model_executor/models/qwen3_5.py:49` |
| `--language-model-only` sets all modality limits to 0, so the vision tower inside `_mark_tower_model` is skipped | `vllm/config/multimodal.py:304`; `qwen3_5.py:513` |
| Nested `--hf-overrides` dicts are merged into sub-configs (so `{"text_config": {...}}` is tried first) | `vllm/config/model.py:625-629` |

## The Phase 3 target in the pinned version

| Claim | Source |
|---|---|
| On CUDA the split + QK-RMSNorm + partial RoPE + gate copy is one Triton kernel, `fused_qk_rmsnorm_rope_gate`. It returns `(q, k, gate)`, "all contiguous (n_tokens, heads * head_dim)" | `vllm/model_executor/models/qwen3_next.py:388, 415`; `vllm/model_executor/layers/fused_qk_norm_rope.py:138, 171` |
| The output gate stays a plain `attn_output * torch.sigmoid(gate)` in the compiled region | `vllm/model_executor/models/qwen3_next.py:465-467` |
| Attention returns a 2D `(num_tokens, num_heads * head_size)` view, so both operands are equal-shape contiguous 2D bf16, which is what `CustomFusionPass._eligible` requires | `vllm/model_executor/layers/attention/attention.py:532, 584` |

## PassConfig fields

| Claim | Source |
|---|---|
| v0.33 fields: `fuse_norm_quant`, `fuse_act_quant`, `fuse_attn_quant`, `eliminate_noops`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, `fuse_rope_kvcache_cat_mla`, plus ROCm-only `fuse_act_padding`, `fuse_mla_dual_rms_norm`, `fuse_rope_kvcache`, `fuse_qk_norm_rope_kvcache` | `vllm/config/compilation.py:114-181` |
| v0.17 has a different set (e.g. `enable_sp`, `fuse_gemm_comms`). Hence the runtime introspection | v0.17.0 `vllm/config/compilation.py:102-138` |
| The quant fusions are FP8-only ("RMSNorm/SiluMul + quant (fp8) fusion"), so they are no-ops on BF16 | `vllm/config/compilation.py:128, 245` |
| `Enabled custom fusions: ...` log line | `vllm/config/compilation.py:301-318` |
| `mode`, `debug_dump_path`, `compile_sizes`, `inductor_compile_config`, `inductor_passes`, `cudagraph_capture_sizes` | `vllm/config/compilation.py:432, 446, 578, 598, 602, 651` |
| `debug_dump_path` gets a `rank_{tp}_dp_{dp}` subfolder | `vllm/config/vllm.py:2797-2806` |

## QK-Norm + RoPE fusion

| Claim | Source |
|---|---|
| `enable_qk_norm_rope_fusion` adds `QKNormRoPEFusionPass` | `vllm/compilation/passes/pass_manager.py:216` |
| Supported head dims (64, 128, 256); the pattern is traced with a cos/sin cache as wide as the whole head (`empty_*(4096, head_dim)`) | `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py:31, 90-92` |
| Match count is logged at DEBUG as `Fused QK Norm+RoPE on %s sites` | `qk_norm_rope_fusion.py:269` |

## Custom pass loading (Phase 3)

| Claim | Source |
|---|---|
| Each `inductor_passes[k]` is resolved with `__import__(module).__dict__[func_name]` (which returns the top-level package for a dotted module) and stored in `inductor_compile_config[k]`. A non-`InductorPass` object is wrapped in `CallableInductorPass` | `vllm/config/compilation.py:947-962`; same in v0.17.0 `:831-846` and v0.35.0 `:1132-1152` |
| Only the entry under `current_platform.pass_key` is added to vLLM's `PostGradPassManager` | `vllm/compilation/backends.py:962-999` |
| `pass_key` is `"post_grad_custom_post_pass"` | `vllm/platforms/interface.py:184-186` |
| Pass order: vLLM's passes, then `post_grad_custom_post_pass`, then `fix_functionalization`; `fusion pass matches: {...}` summary at DEBUG | `vllm/compilation/passes/pass_manager.py:97, 137`; `vllm/compilation/passes/vllm_inductor_pass.py:94-121` |
| `InductorPass`, `CallableInductorPass`, `VllmInductorPass.time_and_log`, `VllmPatternMatcherPass.match_table` | `vllm/compilation/passes/inductor_pass.py:66, 112`; `vllm_inductor_pass.py:37, 60, 102` |
| The compile-cache hash includes `inductor_compile_config`; pass objects are hashed via `uuid()`, and ours includes the `CORAL_*` tile knobs, so variants never share a cached graph. `debug_dump_path` is excluded from the hash, so the dump run sets `VLLM_DISABLE_COMPILE_CACHE=1` | `vllm/config/compilation.py:790-822`; `vllm/config/utils.py:309-312` |
| AOT compile caching is on by default with torch ≥ 2.10 unless `VLLM_DISABLE_COMPILE_CACHE=1`; a cache hit logs `Directly load AOT compilation` / `Directly load the compiled graph(s)` | `vllm/envs.py:376, 379-388, 1450`; `vllm/compilation/decorators.py:327`; `vllm/compilation/backends.py:311` |

## PDL (Phase 3)

| Claim | Source |
|---|---|
| vLLM gates PDL on `major >= 9` | `vllm/platforms/cuda.py:738-744` |
| vLLM's own Triton PDL pattern: `tl.extra.cuda.gdc_wait()` / `gdc_launch_dependents()` behind a constexpr | `vllm/model_executor/layers/mamba/ops/scatter_states.py:28-37, 104` |
| Triton exposes `gdc_wait`, `gdc_launch_dependents` and the `launch_pdl` launch option (a field of `CUDAOptions`) | Triton 3.5.0 `triton/language/extra/cuda/gdc.py:13, 28`; `triton/backends/nvidia/compiler.py:120` |

## Benchmarking and profiling

| Claim | Source |
|---|---|
| `vllm bench serve` flags: `--backend`, `--max-concurrency`, `--save-result`, `--result-dir`, `--result-filename`, `--percentile-metrics`, `--metric-percentiles`; dataset flags `--dataset-name`, `--num-prompts`, `--random-input-len`, `--random-output-len` | `vllm/benchmarks/serve.py:1648-1865`; `vllm/benchmarks/datasets/datasets.py:1587-1894` |
| Result keys `median_tpot_ms`, `p{N}_tpot_ms`, `output_throughput` | `vllm/benchmarks/serve.py:1327, 1432, 1561` |
| Profiling via `--profiler-config {"profiler": "torch" \| "cuda", "torch_profiler_dir": ...}` plus `POST /start_profile` and `/stop_profile` | `vllm/config/profiler.py:15, 77, 117`; `vllm/engine/arg_utils.py:1908`; `vllm/entrypoints/serve/profile/api_router.py:38, 51` |
| Log lines grepped: `Model loading took`, `Graph capturing finished`, `KV cache size: N tokens`, `Compiling a graph for ...`, `Dynamo bytecode transform time` | `vllm/v1/worker/gpu/model_runner.py:429, 1164`; `vllm/v1/core/kv_cache_utils.py:1148`; `vllm/compilation/backends.py:418, 1188` |

## Dependencies (checked against PyPI metadata)

| Package | Version installed by the notebook | Why / source |
|---|---|---|
| `vllm` | `==0.33.0` | Last release with the torch.compile Qwen3.5 implementation (see above). Requires Python `>=3.11,<3.15` |
| `torch` | `==2.14.0` (pinned by vLLM) | CUDA 13 build (`nvidia-cudnn-cu13`, `nvidia-cuda-runtime 13.0.96`), so the driver must support CUDA 13. Your Colab A100 already ran this torch under vLLM 0.35 |
| `triton` | `~=3.8.0` (pinned by torch) | Your run on 3.8.0 confirmed `gdc_wait`, `gdc_launch_dependents`, the `launch_pdl` option and `triton.testing.do_bench` |
| `transformers` | `>=5.16.1,<5.21.0` (pinned by vLLM) → resolves to 5.20.2 | Qwen3.5 config classes |
| `flashinfer-python` | `==0.7.2.post1` (pinned by vLLM) | No separate cubin/JIT-cache package to fall out of sync |
| `lm-eval[api]` | `==0.4.13` | The `local-completions` CLI used in Phase 4 ran with this version. Its `api` extra adds requests, aiohttp, tenacity, tqdm, tiktoken |
| `pandas`, `IPython` | Colab preinstalled | `pandas` also comes in via `datasets` (an lm-eval dependency) |

- **Resolver check:** `pip install --dry-run --ignore-installed "vllm==0.33.0" "lm-eval[api]==0.4.13"` resolves to one consistent set of 233 packages with no conflicts (torch 2.14.0, triton 3.8.0, transformers 5.20.2, tokenizers 0.23.3, huggingface-hub 2.7.0, numpy 2.4.6, datasets 5.2.0).
- **`vllm bench serve` imports:** its top-level third-party imports in 0.33.0 are aiohttp, numpy, tqdm, PIL and pybase64, all core vLLM dependencies. `pandas` and `datasets` are optional imports (`vllm/benchmarks/serve.py`, `vllm/benchmarks/datasets/datasets.py`).
- **CLI flags at v0.33.0:**
  - `vllm serve`: `--language-model-only` (`vllm/engine/arg_utils.py:1497`), `--host`/`--port` (`vllm/entrypoints/common/cli_args.py:293-295`), `--profiler-config` (`arg_utils.py:1908`).
  - `vllm bench serve`: `--seed` comes from the shared dataset parser (`datasets.py:1585`, added at `serve.py:1639`).
- **On-machine check:** the Setup install cell re-checks all of this on the Colab machine itself after installing. Every non-optional requirement of vllm and of lm-eval[api] must be satisfied by the installed versions, and the driver's CUDA version must be at least torch's CUDA build. It prints `[PASS] dependencies` or stops with the unmet items.

## What was tested here (CPU only, no GPU cells run)

- `nbformat.validate` passes, and every code cell compiles (top-level `await` allowed).
- **Custom pass:** run on a `make_fx` aten graph of `attn * sigmoid(gate) @ W` with vLLM stubbed out. It replaced exactly 1 site and left broadcast, fp32 and scalar sigmoid uses alone. It pickles, its `uuid()` changes with the tile knobs, and the rewritten graph matches the reference.
- **`hw.qwen35_impl`:** run against fake vLLM trees laid out like v0.33.0 (compiled) and v0.35.0 (eager NVIDIA package). It must report compiled=True and compiled=False respectively.
- **State and orchestration:** `STATE.md` round-trip, `require_state`, `require_compiled_stock`, serving parity (with the stock-vs-stock control), the search (resume, parity rejection), log scanning, and report generation, all exercised against fake results JSONs.
- **Install cell:** run with pip and `nvidia-smi` stubbed. It passes with no reinstall when pins match; it fails and names the package when transformers is too new; it fails when the driver supports only CUDA 12; and it tries `vllm==0.33.0` when 0.35 is installed.
- **Phase 2c:** the depyf fix was reproduced and verified on CPU against the real depyf 0.20.0. The 2c cell's own source was run with the server stubbed out, both healthy and crashing.
- **Not tested:** anything that needs a GPU or a real vLLM install (server start, Triton execution, real match counts, benchmarks).
