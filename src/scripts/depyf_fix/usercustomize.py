"""Backport of vLLM 0.35's depyf fix (vllm/compilation/depyf_compat.py) to vLLM 0.33.

Python's `site` module imports `usercustomize` at interpreter start-up from sys.path,
so this runs in every process whose PYTHONPATH contains this folder: only the
Phase 2c `debug_dump_path` server (the API server and its EngineCore child).

Why: `debug_dump_path` makes vLLM 0.33 call `depyf.prepare_debug()` around the
compile (vllm/compilation/monitor.py:42-49). depyf 0.20.0 (the last release, and
vLLM's pin) swaps `PyCodeCache.load_by_key_path` for a hook with the frozen
signature (key, path, linemap=None, attrs=None), but torch 2.14's
`PyCodeCache.load()` always passes `set_sys_modules=` (torch/_inductor/codecache.py
4785-4795, pytorch#184285). Every Inductor compile with depyf active then dies with
"TypeError: patched_load_by_key_path() got an unexpected keyword argument
'set_sys_modules'". This replaces the hook with one that accepts and forwards
**kwargs, exactly as vLLM 0.35 does.

Two Python 3.13 fixes for depyf 0.20.0's bytecode decompiler (Colab runs 3.13):
  * 3.13's `dis` prints jump targets as labels ("to L1"); depyf's
    Instruction.get_jump_target does int("L1") -> ValueError. For labels,
    `argval` already holds the absolute target offset, so use it.
  * DebuggableHook only catches DecompilationError/SyntaxError; any other
    decompiler error escapes into Dynamo and kills the compile. Make it
    non-fatal (return None = Dynamo keeps its own bytecode, which is what depyf
    already does for the errors it knows). Only that function's decompiled
    source dump is lost; FX graphs and kernels are still dumped.
"""


def _coral_patch_depyf() -> None:
    import inspect
    import os
    import sys

    try:
        import depyf.explain.enable_debugging as enable_debugging
    except Exception:          # depyf not installed: nothing to patch
        return
    hook = enable_debugging.patched_load_by_key_path
    params = inspect.signature(hook).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return                 # a depyf release that already accepts new keywords

    def load_by_key_path(key, path, linemap=None, attrs=None, **kwargs):
        from depyf.explain.global_variables import data
        from depyf.explain.utils import get_current_compiled_fn_name, write_code_to_file_template

        with open(path) as f:
            src = f.read()
        dumped = write_code_to_file_template(
            src, os.path.join(data["dump_src_dir"], get_current_compiled_fn_name() + ".kernel_%s.py"))
        return data["unpatched_load_by_key_path"](key, dumped, linemap, attrs, **kwargs)

    # prepare_debug() looks this module global up when it installs the hook.
    enable_debugging.patched_load_by_key_path = load_by_key_path
    print(f"[coral] depyf load_by_key_path hook patched (pid {os.getpid()})", file=sys.stderr, flush=True)


def _coral_patch_depyf_py313() -> None:
    import sys

    try:
        import depyf.code_transform as code_transform
        import depyf.explain.enable_debugging as enable_debugging
    except Exception:
        return

    original_jump_target = code_transform.Instruction.get_jump_target

    def get_jump_target(self):
        target = self.argrepr.replace("to ", "").strip() if "to " in (self.argrepr or "") else ""
        if self.is_jump() and target and not target.lstrip("-").isdigit():
            return self.argval            # 3.13 label ("to L1"): argval is the absolute offset
        return original_jump_target(self)

    code_transform.Instruction.get_jump_target = get_jump_target

    original_call = enable_debugging.DebuggableHook.__call__

    def safe_call(self, code, new_code):
        try:
            return original_call(self, code, new_code)
        except Exception as e:            # decompiler bug: keep Dynamo's bytecode, don't crash
            print(f"[coral] depyf could not decompile {code.co_name}: {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
            return None

    enable_debugging.DebuggableHook.__call__ = safe_call


for _fn in (_coral_patch_depyf, _coral_patch_depyf_py313):
    try:
        _fn()
    except Exception as _e:    # never break interpreter start-up
        import sys as _sys

        print(f"[coral] {_fn.__name__} skipped: {type(_e).__name__}: {_e}", file=_sys.stderr)
