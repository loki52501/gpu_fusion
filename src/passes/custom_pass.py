"""CustomFusionPass: rewrite `mul(x, sigmoid(g))` -> `coral::sigmoid_gate_mul(x, g)`.

How vLLM loads it (checked against vLLM 0.17.0, 0.33.0 (pinned) and 0.35.0 source):
  --compilation-config '{"inductor_passes":
        {"post_grad_custom_post_pass": "custom_pass.CUSTOM_FUSION_PASS"}}'
with PYTHONPATH containing this folder.
  * CompilationConfig.__post_init__ stores each inductor_passes item in
    inductor_compile_config[key]; VllmBackend.configure_post_pass() appends only
    the one under current_platform.pass_key == "post_grad_custom_post_pass" to
    the PostGradPassManager (after vLLM's own fusion passes, before
    fix_functionalization). Other keys are passed to Inductor as config options.
  * The name is resolved with `__import__(module).__dict__[attr]`, which for a
    dotted module returns the top-level package, hence the top-level module
    name "custom_pass".
  * The resolved object must be an InductorPass instance (else it is wrapped in
    CallableInductorPass and called as a function), so we export a module-level
    instance built without a VllmConfig.
"""
from __future__ import annotations

import os
import pathlib
import sys

import torch
from torch import fx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fused_op  # noqa: E402,F401  (registers torch.ops.coral.sigmoid_gate_mul)

try:  # vLLM >= ~0.13 layout
    from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass, VllmPatternMatcherPass
except ImportError:  # older layout
    from vllm.compilation.vllm_inductor_pass import VllmInductorPass, VllmPatternMatcherPass
from vllm.logger import init_logger

logger = init_logger("vllm.coral.custom_pass")
aten = torch.ops.aten
_MUL = {aten.mul.Tensor}
_SIG = {aten.sigmoid.default}
_DTYPES = {torch.bfloat16, torch.float16}


def _val(n):
    return n.meta.get("val") if isinstance(n, fx.Node) else None


class CustomFusionPass(VllmPatternMatcherPass):
    """Sigmoid output-gate fusion for Gated Attention (Qwen3.5 / Qwen3-Next)."""

    def __init__(self, config=None):
        if config is not None:
            super().__init__(config)
        else:  # built at import time, before any VllmConfig exists
            self.pass_config = None
            self.model_dtype = None
            self.device = None
        self.pass_name = "CoralSigmoidGateMulPass"
        self.matched_count = 0
        self.enabled = os.environ.get("CORAL_PASS_DISABLE", "0") != "1"

    def __reduce__(self):  # picklable across vLLM's engine-core process boundary
        return (_singleton, ())

    def uuid(self):
        # Source hash + runtime knobs, so cached Inductor graphs are not reused
        # across pass variants.
        knobs = {k: os.environ.get(k, "") for k in ("CORAL_BLOCK", "CORAL_WARPS", "CORAL_PDL",
                                                     "CORAL_PASS_DISABLE")}
        return VllmInductorPass.hash_source(self, pathlib.Path(fused_op.__file__).read_text(),
                                            repr(sorted(knobs.items())))

    def _eligible(self, x, g, mul) -> bool:
        vx, vg, vm = _val(x), _val(g), _val(mul)
        if vx is None or vg is None or vm is None:
            return False
        return (vx.dim() == 2 and tuple(vx.shape) == tuple(vg.shape) == tuple(vm.shape)
                and vx.dtype == vg.dtype == vm.dtype and vx.dtype in _DTYPES
                and vx.stride(-1) == 1 and vg.stride(-1) == 1)

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        count = 0
        if self.enabled:
            for node in list(graph.nodes):
                if node.op != "call_function" or node.target not in _MUL or len(node.args) != 2:
                    continue
                a, b = node.args
                for x, s in ((a, b), (b, a)):
                    if (isinstance(s, fx.Node) and s.op == "call_function" and s.target in _SIG
                            and isinstance(x, fx.Node) and self._eligible(x, s.args[0], node)):
                        with graph.inserting_before(node):
                            new = graph.call_function(torch.ops.coral.sigmoid_gate_mul.default,
                                                      (x, s.args[0]))
                        new.meta.update(node.meta)
                        node.replace_all_uses_with(new)
                        graph.erase_node(node)
                        if not s.users:
                            graph.erase_node(s)
                        count += 1
                        break
        self.matched_count = count
        VllmPatternMatcherPass.match_table[self.pass_name] += count
        logger.info("CoralFusion: replaced %d sigmoid-gate-mul site(s) in this graph", count)


_INSTANCE = None


def _singleton():
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = CustomFusionPass()
    return _INSTANCE


CUSTOM_FUSION_PASS = _singleton()
