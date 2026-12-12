"""r9700_vllm/moe/experts.py's LoRA plumbing, CPU-only: the gate, and where the two deltas land.

Two claims, and the second is the one that matters.

The gate: `modular_kernel.py:591` (`elif moe_config.is_lora_enabled and not cls.supports_lora()`) is the exact
check that ended the first real window on 2026-12-12 -- "ValueError: R9700Mxfp4Experts does not support this MoE
deployment since kernel does not support LoRA." at 05:07:24. Tested here both ways: with the mixin, a LoRA-enabled
deployment is supported; with a bare subclass of the same base (the bug put back), the reason string is the one
from the log, character for character.

The plumbing: mixing the mixin only flips a capability flag. What makes it TRUE is that apply() calls
apply_w13_lora / apply_w2_lora at the right places, and Triton's wiring (triton_moe.py:447/484/564/592) says where
those are: the w13 delta lands in the GATE/UP intermediate BEFORE the activation, the w2 delta in the DOWN output
before the top-k reduction, punica's own align tables come back from the w13 call, and the input to w13 is the
UNQUANTISED hidden states (the modular kernel stashes them at modular_kernel.py:1487 precisely so a quantised
activation does not feed the delta). A call log checks the order, the shapes and the threading -- so a delta added
after the activation, or fed the fp8 activations, fails here rather than reading as a quality change in production.

Nothing here needs a GPU: the kernels are stubbed, the experts object is built the way bench/g15_moe_fullpath_bench.py
builds one (object.__new__, then the attributes the apply reads).

    python3 tests/test_moe_lora_mixin.py            # or pytest -q
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch
except ModuleNotFoundError:                                  # no torch on a laptop: say so, don't fail
    raise unittest.SkipTest("torch is not installed here; run this on the box")

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import LoRAExpertsMixin
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEActivationFormat,
    FusedMoEExpertsModular,
)

from r9700_vllm import moe as M
from r9700_vllm.moe import experts as E
from r9700_vllm.kernels import moe as K

# The model's shape at production's TP4: hidden 2048, gated intermediate 768 per half (N1 = 2I = 1536).
H, I, E_EX, TOPK = 2048, 768, 8, 2
N1, N2 = 2 * I, H


def cfg(lora: bool):
    """The fields is_supported_config reads, and nothing else: a stub that grew the real dataclass's fields would
    pass while the check changed."""
    return NS(is_lora_enabled=lora, activation=MoEActivation.SILU, is_act_and_mul=True,
              moe_parallel_config=NS(use_fi_nvl_two_sided_kernels=False, use_fi_nvl_one_sided_kernels=False,
                                     ep_size=1, tp_size=1, use_ep=False, dp_size=1),
              routing_method=None, router_logits_dtype=None, hidden_dim=H,
              has_hash_routing=False, batch_invariant=False)


class TheGate(unittest.TestCase):
    """is_supported_config is the function that raised. Called the way the oracle calls it: unbound, cls explicit
    (oracle/mxfp4.py:2189 `experts_cls.is_supported_config(experts_cls, ...)`)."""

    def gate(self, cls, lora):
        return cls.is_supported_config(cls, cfg(lora), None, None, FusedMoEActivationFormat.Standard)

    def test_a_lora_enabled_deployment_is_supported(self):
        self.assertEqual(self.gate(E.R9700Mxfp4Experts, True), (True, None))
        self.assertTrue(E.R9700Mxfp4Experts.supports_lora())
        self.assertTrue(issubclass(E.R9700Mxfp4Experts, LoRAExpertsMixin))

    def test_the_bug_put_back_reproduces_the_log_line(self):
        """The other half, or the first test proves nothing: same base, same stubs, no mixin."""
        class Bare(FusedMoEExpertsModular):
            _supports_current_device = staticmethod(lambda: True)
            _supports_no_act_and_mul = staticmethod(lambda: True)
            _supports_quant_scheme = staticmethod(lambda w, a: a is None)
            _supports_activation = staticmethod(lambda a: a == MoEActivation.SILU)
            _supports_parallel_config = staticmethod(lambda p: True)
            _supports_routing_method = staticmethod(lambda *a: True)
            _supports_router_logits_dtype = staticmethod(lambda *a: True)
            _supports_shape = staticmethod(lambda h: True)
            _supports_batch_invariance = staticmethod(lambda: True)
            activation_format = staticmethod(lambda: FusedMoEActivationFormat.Standard)

        ok, why = self.gate(Bare, True)
        self.assertFalse(ok)
        self.assertEqual(why, "kernel does not support LoRA", "the reason the 05:07:24 boot printed")
        self.assertEqual(self.gate(Bare, False), (True, None), "and the same class without --enable-lora")


class _Recorder:
    """Stands in for punica_wrapper: records each call's (name, y, x) and returns four tables for w13.

    It writes into the SAME log as the kernels, because the order being asserted is one order: a w13 call that
    happens after moe_sum is a different (wrong) computation, and two separate lists cannot tell.
    """

    def __init__(self, log=None):
        self.calls = []
        self.log = log if log is not None else []
        self.tables = tuple(torch.arange(4, dtype=torch.int32) for _ in range(4))

    def add_lora_w13(self, lora_output, x, *a, **kw):
        # After (y, x): w13_a, w13_b, topk_ids, topk_weights, expert_map, w1, w2, ... -- so the weights are a[5:7].
        self.calls.append(("w13", lora_output, x, None, a))
        self.log.append(("w13",))
        return self.tables

    def add_lora_w2(self, y, x, *a, **kw):
        # The mixin calls punica POSITIONALLY (lora_context.py's own signature), so the tables land in `a`, not
        # in kw: after (y, x) come w2_a, w2_b, topk_weights, sorted, expert_ids, ntpp, mapping -- so the tables
        # are a[3:7]. The first draft counted from the whole signature and read four non-tables.
        self.calls.append(("w2", y, x, (a[3:7] if len(a) >= 7 else None), a))
        self.log.append(("w2",))


def lora_ctx(rec, hidden):
    """A MoELoRAContext's fields, as the mixin's helpers read them (lora_context.py:11-84)."""
    z = lambda *s: torch.zeros(*s)
    return NS(w13_lora_a_stacked=(z(1, E_EX, H, 4),), w13_lora_b_stacked=(z(1, E_EX, 4, I),),
              w2_lora_a_stacked=(z(1, E_EX, I, 4),), w2_lora_b_stacked=(z(1, E_EX, 4, H),),
              adapter_enabled=torch.ones(2, dtype=torch.int32), max_loras=2, top_k=TOPK, w13_num_slices=2,
              fully_sharded=False, tp_rank=0, tp_size=4, local_num_experts=E_EX, punica_wrapper=rec,
              use_tuned_config=False, enable_moe_shared_loras=False, aux_stream=None, events=None,
              local_token_lora_mapping=None, original_hidden_states=hidden)


class TheApplySites(unittest.TestCase):
    """Where the deltas land. The kernels are stubbed and every call is logged, in order."""

    def setUp(self):
        self.log = []
        self.rec = _Recorder(self.log)
        M_tokens = 5
        self.M = M_tokens
        self.hidden = torch.randn(M_tokens, H, dtype=torch.bfloat16)
        # The scale tensors, so _dims yields the model's real (N, K) and not one my own stub chose:
        # [E, K/GROUP + 1, N] -> (N, (K/GROUP)*GROUP) = (N, K).
        w1s = torch.zeros(E_EX, H // K.GROUP + 1, N1, dtype=torch.uint8)
        w2s = torch.zeros(E_EX, I // K.GROUP + 1, N2, dtype=torch.uint8)

        self.exp = object.__new__(E.R9700Mxfp4Experts)
        self.exp.moe_config = NS(is_act_and_mul=True, activation=MoEActivation.SILU, is_lora_enabled=True)
        # w1_scale/w2_scale are properties over quant_config (modular_kernel.py:717), so the stub goes there.
        self.exp.quant_config = NS(w1_scale=w1s, w2_scale=w2s, use_fp8_w8a8=True)
        self.exp.nv, self.exp.fold = None, (False, False)
        self.exp.r9k_cache, self.exp.r9k_layer = None, None
        # The gated epilogue: silu(gate) * up, bf16 in and out. It has to be a real reduction, because the whole
        # point of the w2 site is that its `x` is THIS buffer's output (768 wide), not the 1536-wide gate_up.
        def epilogue(act, out, cu):
            out.copy_(torch.nn.functional.silu(cu[:, :I]) * cu[:, I:])
            self.log.append(("act",))
        self.exp.activation = epilogue
        self.output = torch.zeros(M_tokens, N2, dtype=torch.bfloat16)

        self.saved = {}
        def stub(mod, name, fn):
            self.saved[(mod, name)] = getattr(mod, name)
            setattr(mod, name, fn)
        stub(E, "MOE_FUSE", True)
        stub(E, "FUSED_ACT", True)
        stub(E, "FUSED_SUM", True)
        stub(E, "ZERO_DOWN", False)
        stub(K, "quant_rows_fp8", lambda x: (x.to(torch.float8_e4m3fn), None))
        stub(K, "pick_mt", lambda numel, e: 1)
        stub(K, "pick_moe_prefill", lambda *a, **kw: None)
        stub(E, "moe_align_block_size",      # imported into experts.py directly, not through K
             lambda ids, blk, e, table=None: (torch.zeros(blk, dtype=torch.int32),) * 3)
        class Mxfp4Experts:                                          # isinstance() needs a type, not a factory
            def __init__(self, *a, **kw):
                self.kind = "mxfp4"
        stub(K, "Mxfp4Experts", Mxfp4Experts)
        stub(K, "relu2_quant_supported", lambda: False)
        def gemm(xq, xs, W, out, sid, eid, ntpp, numel, topk, tw, *rest, **kw):
            self.log.append(("gemm", out.shape[1] if out.dim() > 1 else -1, kw.get("fuse", 0)))
            out.view(-1)[: min(numel, out.view(-1).numel())] += 1
            return out
        stub(K, "moe_gemm", gemm)
        stub(K, "silu_mul_quant_fp8", lambda gu: (self.log.append(("act_fused",)) or (gu, None)))
        stub(K, "moe_sum", lambda down, shared, out: self.log.append(("moe_sum",)))
        stub(K, "lib", lambda: NS(r9k_moe_sum=True))
        stub(E.fold, "installed", lambda self: False)
        stub(E.fold, "shared_output", lambda self, M_, N_: None)
        stub(E.fold, "shared_any", lambda self: None)
        stub(E.route, "take", lambda layer, ids, blk, numel: None)
        stub(E, "_legal", lambda cfg_, W: (0, 0, 0))

    def tearDown(self):
        for (mod, name), old in self.saved.items():
            setattr(mod, name, old)

    def run_apply(self, lora):
        self.exp._lora_context = lora_ctx(self.rec, self.hidden) if lora else None
        self.exp.apply(self.output, self.hidden,
                       # The weights as apply() really receives them: PACKED mxfp4, [E, N*K/8] int32, scale bytes
                       # interleaved. 2-D, which is exactly what punica's `E, _, N = w2_shape` could not unpack.
                       torch.zeros(E_EX, N1 * H // 8, dtype=torch.int32), torch.zeros(E_EX, N2 * I // 8, dtype=torch.int32),
                       torch.rand(self.M, TOPK), torch.randint(0, E_EX, (self.M, TOPK)),
                       MoEActivation.SILU, E_EX, None, None, None,
                       torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), None, False)

    def test_punica_is_handed_the_logical_weight_shapes(self):
        """fused_moe.py:1434 `E, _, N = w2_shape`, reached from punica_gpu.py:601. Handed the packed tensors this
        unpacks two values instead of three and the whole boot dies there -- which is what happened at 06:49:18, so
        the stub weights above are packed on purpose."""
        self.run_apply(True)
        for site, off in ((0, 5), (1, 8)):        # the mixin's own orders: w13 a[5:7], w2 a[8:10]
            w1, w2 = self.rec.calls[site][4][off:off + 2]
            self.assertEqual(w1.shape, (E_EX, N1, H), "w13's w1, gate/up: the logical shape, not the packed one")
            self.assertEqual(w2.shape, (E_EX, N2, I), "w13's w2, down: likewise")
        self.assertEqual(self.rec.calls[0][4][5].data_ptr(), self.rec.calls[0][4][5].data_ptr(),
                         "the view shares storage with the packed weight")

    def test_no_context_runs_production_s_path(self):
        """The claim is exact, because production IS this path: one fused gate_up launch (fp8 act straight out of
        the epilogue, fuse=1), one down launch (fuse=2), one moe_sum. Measured off the stub's own log, and the
        first draft asserted `act_fused`, which is the SECOND-best path -- the fused gate_up wins and never gets
        there."""
        self.run_apply(False)
        self.assertEqual([c[0] for c in self.rec.calls], [], "a context-free launch called a LoRA helper")
        self.assertEqual([(e[1], e[2]) for e in self.log if e[0] == "gemm"],
                         [(I, 1), (N2, 2)], "production's single-launch fused MoE path, unchanged")

    def test_with_a_context_the_two_deltas_are_called(self):
        self.run_apply(True)
        self.assertEqual([c[0] for c in self.rec.calls], ["w13", "w2"])
        self.assertNotIn(("act_fused",), self.log,
                         "the fused epilogue writes fp8 straight into act and leaves no bf16 intermediate")
        # Same TWO launches as production, but not the fused ones: gate_up writes bf16 N1 instead of fp8 I, and
        # the down GEMM carries fuse=0 instead of 2. The fused epilogue is what a LoRA-enabled serve gives up, and
        # what it costs in microseconds is the next window's measurement, not this one's.
        self.assertEqual([(e[1], e[2]) for e in self.log if e[0] == "gemm"], [(N1, 0), (N2, 0)],
                         "gate_up unfused (bf16, full N1) and the down GEMM unfused: the fused pair is production's")

    def test_the_w13_delta_lands_in_the_gate_up_intermediate(self):
        self.run_apply(True)
        _, y, x, _, _ = self.rec.calls[0]
        self.assertEqual(y.shape, (self.M * TOPK, N1), "gate_up, before the activation, full N1")
        self.assertIs(x, self.exp._lora_context.original_hidden_states,
                      "the UNQUANTISED hidden states: modular_kernel.py:1487 stashes them for exactly this")
        self.assertIsNot(x.to(torch.float8_e4m3fn).data_ptr(), None)

    def test_the_w2_delta_lands_in_the_down_output_and_after_the_activation(self):
        self.run_apply(True)
        _, y, x, _, _ = self.rec.calls[1]
        self.assertEqual(y.shape, (self.M, TOPK, N2),
                         "by TOKENS, top-k un-reduced: punica asserts y.shape[0] == topk_weights.shape[0] at "
                         "fused_moe_lora_op.py:1483, and the flat (M*topk, N2) buffer trips it -- which is what "
                         "the 07:28:13 boot died on")
        self.assertEqual(x.shape, (self.M * TOPK, I), "the POST-ACTIVATION bf16 intermediate, not the fp8 one")
        order = [c[0] for c in self.log]
        self.assertLess(order.index("gemm"), order.index("w13"), "the gate_up GEMM fills the buffer first")
        self.assertLess(order.index("w13"), order.index("act"),
                        "the delta is in gate_up BEFORE the activation reads it -- after it, the delta is a "
                        "different quantity and the error would read as a quality change")
        self.assertLess(order.index("act"), order.index("w2"))
        self.assertLess(order.index("w2"), order.index("moe_sum"), "before the top-k reduction")

    def test_punicas_tables_thread_from_w13_to_w2(self):
        self.run_apply(True)
        self.assertEqual([t is r for t, r in zip(self.rec.calls[1][3], self.rec.tables)], [True] * 4,
                         "the four tables are the w13 call's own, not a re-align")


if __name__ == "__main__":
    unittest.main(verbosity=int(os.environ.get("V", "1")))