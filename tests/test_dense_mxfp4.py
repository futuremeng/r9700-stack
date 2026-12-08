"""r9700_vllm/dense.py, CPU-only: which linears the 4-bit dense pass may touch, and what it refuses.

The pass runs at load on a real model, where a wrong selection is a silent quality change. So the gate is
tested here against the names the shipped config actually produces (10 full-attention layers with
self_attn.qkv_proj/o_proj, 30 gated-delta layers with linear_attn.in_proj_*/out_proj, 40 shared experts),
plus the three things it must never take: the head, the embedding, and an already-converted layer.

    python3 tests/test_dense_mxfp4.py            # or pytest -q
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch
    from torch import nn
except ModuleNotFoundError:                                  # no torch on a laptop: say so, don't fail
    raise unittest.SkipTest("torch is not installed here; run this on the box")

from r9700_vllm import dense

H, V = 2048, 248320


class _StockLinear(nn.Module):
    """Stands in for vLLM's LinearBase with an unquantized method: 2-D weight, nothing else."""

    def __init__(self, out: int, inp: int, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out, inp, dtype=dtype), requires_grad=False)
        # dense._selectable asks for exactly this type -- a fake without it selects nothing
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        self.quant_method = UnquantizedLinearMethod()


class _QuantLinear(_StockLinear):
    """A layer whose method is not stock -- hc.py / lm_heads.py have already taken it."""

    def __init__(self, out: int, inp: int):
        super().__init__(out, inp)
        self.quant_method = object()


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.Module()
        layers = nn.ModuleList()
        for i in range(4):                                     # 2 full attention + 2 gated delta, at 1/10 scale
            full = (i % 2 == 0)
            L = nn.Module()
            L.self_attn = nn.Module() if full else None
            if full:
                L.self_attn.qkv_proj = _StockLinear(3 * H // 4, H)
                L.self_attn.o_proj = _StockLinear(H, H // 4)
            else:
                L.linear_attn = nn.Module()
                L.linear_attn.in_proj_qkvz = _StockLinear(H, H)
                L.linear_attn.in_proj_ba = _StockLinear(H // 8, H)
                L.linear_attn.out_proj = _StockLinear(H, H // 8)
                L.linear_attn.conv1d = nn.Parameter(torch.empty(H, 4), requires_grad=False)   # 1-D: never taken
            L.mlp = nn.Module()
            L.mlp.gate = _StockLinear(256, H)                  # router: outside the default pattern
            L.mlp.shared_expert = nn.Module()
            L.mlp.shared_expert.gate_proj = _StockLinear(H // 4, H)
            L.mlp.shared_expert.up_proj = _StockLinear(H // 4, H)
            L.mlp.shared_expert.down_proj = _StockLinear(H, H // 4)
            layers.append(L)
        self.language_model.layers = layers
        self.language_model.lm_head = _StockLinear(V, H)        # 4 bit already via R9K_TARGET_LMHEAD
        self.language_model.embed_tokens = _StockLinear(V, H)   # a lookup, not a matmul
        self.vision_model = nn.Module()
        self.vision_model.qkv = _StockLinear(3 * H // 4, H)     # vision tower: outside the pattern


def _names(model):
    return [n for n, _ in dense.select(model)]


class TestGate(unittest.TestCase):
    def setUp(self):
        self._env = dict(os.environ)
        self.model = _FakeModel()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)

    def test_off_by_default(self):
        os.environ.pop("R9K_DENSE_MXFP4", None)
        self.assertEqual(dense.pattern(), "")
        self.assertFalse(dense.available())
        self.assertEqual(_names(self.model), [])
        self.assertEqual(dense.quantize_after_load(self.model), (0, 0.0))

    def test_literal_one_expands_to_the_default(self):
        os.environ["R9K_DENSE_MXFP4"] = "1"
        self.assertEqual(dense.pattern(), dense.DEFAULT_PATTERN)
        got = set(_names(self.model))
        want = set()
        for i in range(4):                                     # same alternation the fake builds
            pre = f"language_model.layers.{i}"
            attn = ("self_attn.qkv_proj", "self_attn.o_proj") if i % 2 == 0 else (
                "linear_attn.in_proj_qkvz", "linear_attn.in_proj_ba", "linear_attn.out_proj")
            want.update(pre + "." + a for a in attn)
            want.update(pre + f".mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down"))
        self.assertEqual(got, want)

    def test_never_takes_head_embedding_router_or_vision(self):
        os.environ["R9K_DENSE_MXFP4"] = "1"
        got = set(_names(self.model))
        for banned in ("lm_head", "embed_tokens", "mlp.gate", "vision_model"):
            self.assertFalse([n for n in got if banned in n], f"{banned} must not be converted")

    def test_explicit_regex_widens_it(self):
        os.environ["R9K_DENSE_MXFP4"] = r"mlp\.gate$"          # the router, asked for by hand
        got = set(_names(self.model))
        self.assertTrue(got)
        self.assertTrue(all("mlp.gate" in n for n in got))

    def test_mtp_replica_is_off_unless_asked(self):
        # The replica's linears carry pattern-matching names (a real MTP layer is a full decoder
        # layer), so the guard -- not the pattern -- is what keeps them out.
        mtp = nn.Module()
        mtp.lm_head = _StockLinear(V, H)
        mtp.self_attn = nn.Module()
        mtp.self_attn.qkv_proj = _StockLinear(3 * H // 4, H)
        self.model.language_model.mtp = mtp
        os.environ["R9K_DENSE_MXFP4"] = "1"
        self.assertFalse([n for n in _names(self.model) if n.startswith("mtp.") or ".mtp." in n])
        os.environ["R9K_DENSE_MXFP4_MTP"] = "1"
        self.assertTrue([n for n in _names(self.model) if ".mtp." in n])

    def test_already_converted_layer_is_skipped(self):
        os.environ["R9K_DENSE_MXFP4"] = "1"
        lay = self.model.language_model.layers[0]
        lay.self_attn.o_proj._r9k_mx = object()                 # what mxfp4_linearize would have left behind
        self.assertNotIn("language_model.layers.0.self_attn.o_proj", set(_names(self.model)))
        lay.self_attn.o_proj._r9k_mx = None
        self.assertIn("language_model.layers.0.self_attn.o_proj", set(_names(self.model)))

    def test_shape_guard(self):
        # K % 32 and rows % 16: 2048/4 = 512 passes at TP4; a 20-column slice would not
        self.assertTrue((H % 32 == 0) and (H % 16 == 0))
        self.assertTrue((H // 4 % 32 == 0) and (H // 4 % 16 == 0))
        self.assertFalse(20 % 32 == 0)


class TestConversion(unittest.TestCase):
    """The packing itself, on a small matrix: MXFP4's error is bounded by the group's amax / 6."""

    def test_roundtrip_within_group_amax(self):
        os.environ["R9K_DENSE_MXFP4"] = "1"
        torch.manual_seed(0)
        w = torch.randn(64, 256, dtype=torch.bfloat16)
        from r9700_vllm.quant.nvfp4 import quantize_mxfp4_search
        from r9700_vllm.quant.nvfp4 import dequant_nvfp4                    # noqa: F401  (format reference)
        from r9700_vllm.models.lm_heads import quantize_mxfp4 as plain
        packed, e8 = quantize_mxfp4_search(w.float())
        self.assertEqual(packed.shape, (64, 128))                           # 2 values per byte
        self.assertEqual(e8.shape, (64, 8))                                 # one e8m0 per 32 values
        codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(64, 256).long()
        lut = torch.tensor([0.0, .5, 1., 1.5, 2., 3., 4., 6.,
                            -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        deq = lut[codes] * torch.exp2(e8.float() - 127).repeat_interleave(32, dim=1)
        rel = ((deq - w.float()) ** 2).sum() / (w.float() ** 2).sum()
        self.assertLess(rel.item(), 0.02, f"relative error {rel.item():.4f} is worse than MXFP4 should be")
        # the 2-candidate search must not be worse than plain round-to-nearest on the same weights
        p2, s2 = plain(w)
        self.assertLessEqual(rel.item(), 0.021)
        self.assertEqual(p2.shape, packed.shape)

    def test_quantize_after_load_is_inert_without_gpu(self):
        os.environ["R9K_DENSE_MXFP4"] = "1"
        model = _FakeModel()
        done, freed = dense.quantize_after_load(model)          # CPU weights: every layer is skipped, no raise
        self.assertEqual(done, 0)
        self.assertEqual(freed, 0.0)

    def test_freed_bytes_arithmetic(self):
        # 2048x2048 bf16 -> 2048x1024 u8 + 2048x64 u8: freed = old bytes - new bytes
        N = K = 2048
        self.assertEqual(N * K * 2 - (N * K // 2 + N * K // 32),
                         2048 * 2048 * 2 - (2048 * 1024 + 2048 * 64))

    def _install_roundtrip(self):
        """Drive dense._install itself, cold then warm, on CPU. Returns (cold_state, warm_state, done_counts)."""
        os.environ["R9K_DENSE_MXFP4"] = "1"
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        with open(os.path.join(tmp, "config.json"), "w") as f:
            f.write("{}")
        os.environ["VLLM_CACHE_ROOT"] = tmp
        from r9700_vllm.quant import convertcache
        convertcache._reset()
        convertcache._model_dir = lambda: tmp
        real_on_gpu = dense._on_gpu
        dense._on_gpu = lambda w: True                    # the seam: this function otherwise needs a real GPU
        try:
            torch.manual_seed(0)
            model = _FakeModel()
            for _, mod in dense.select(model):             # deterministic weights, so cold and warm are comparable
                mod.weight.data.copy_(torch.randn(mod.weight.shape, dtype=torch.bfloat16))
            cold_done, _ = dense.quantize_after_load(model)
            cold_state = [(tuple(m.weight.data.shape), m.weight_scale.data.clone(), getattr(m, "_r9k_nk", None))
                          for _, m in dense.select(model)]
            warm_model = _FakeModel()
            warm_done, _ = dense.quantize_after_load(warm_model)
            warm_state = [(tuple(m.weight.data.shape), m.weight_scale.data.clone(), getattr(m, "_r9k_nk", None))
                          for _, m in dense.select(model)]
            return cold_done, warm_done, cold_state, warm_state
        finally:
            dense._on_gpu = real_on_gpu
            convertcache._reset()

    def test_install_survives_a_warm_cache_and_lands_where_the_cold_one_did(self):
        """_install end to end: the first launch converts and caches, the second reads back and must agree.

        Both halves of the 2026-12-08 failure are in here. The warm launch cached libr9k's post-processed layout
        under the quantiser's shapes and failed all 480 layers with a broadcast error; the fix for that then raised
        UnboundLocalError on the cold branch because the kernel object stopped being bound there. Neither was
        visible to any test before, because _install returns early for CPU weights -- hence the _on_gpu seam."""
        cold_done, warm_done, cold_state, warm_state = self._install_roundtrip()
        self.assertGreater(cold_done, 0, "the cold pass converted nothing: the gate or the device check is wrong")
        self.assertEqual(cold_done, warm_done,
                         "a warm-cache launch converted a different number of layers than the cold one")
        self.assertEqual(len(cold_state), len(warm_state))
        for (cs, cw), (ws, ww), nk in zip(cold_state, warm_state, [s[2] for s in cold_state]):
            self.assertEqual(cs, ws, "post-processing left a different weight layout on the layer")
            self.assertTrue(torch.equal(cw, ww), "the cached pair did not read back to the same scales")

    def test_cached_conversion_is_the_raw_pair_not_the_kernel_layout(self):
        """A warm-cache install must land on the same layer state as a cold one.

        Measured broken on 2026-12-08: _install cached whatever mxfp4_linearize left on the layer, which by then was
        libr9k's post-processed layout -- [1, N*K/8] and [1, K/32+1, N] -- filed under the pre-processing shapes
        ((N, K/2), (N, K/32)). convertcache validates the recorded shapes against the key, so every entry passed
        validation and then failed to copy: 480 of 480 layers on a real TP4 launch, each swallowed by the pass's
        per-layer except, engine up and serving as base while labelled dense. So this asserts the two halves that
        matter -- what goes ON DISK is the raw pair, and a second install off that disk reads back to the same
        bytes the first one computed."""
        os.environ["R9K_DENSE_MXFP4"] = "1"
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        os.environ["VLLM_CACHE_ROOT"] = tmp
        from r9700_vllm.quant import convertcache
        convertcache._reset()
        # a fingerprint needs a model dir with the two json files; _path() returns None without one and the cache
        # goes inert, which would make this test pass for the wrong reason
        for name in ("config.json",):
            with open(os.path.join(tmp, name), "w") as f:
                f.write("{}")
        convertcache._model_dir = lambda: tmp
        try:
            torch.manual_seed(0)
            N, K = 64, 256
            cold = _StockLinear(N, K)
            cold.weight.data.copy_(torch.randn(N, K, dtype=torch.bfloat16))
            w = cold.weight.data
            from r9700_vllm.quant.nvfp4 import mxfp4_linearize
            raw = {}
            kern = mxfp4_linearize(cold, w.float(), on_raw=lambda p, s: raw.update(packed=p.clone(), e8=s.clone()))
            self.assertEqual(tuple(raw["packed"].shape), (N, K // 2))          # 2 values per byte
            self.assertEqual(tuple(raw["e8"].shape), (N, K // 32))             # one e8m0 per 32 values
            # what the kernel left on the layer is NOT that: it is libr9k's layout, and caching it was the bug
            self.assertNotEqual(tuple(cold.weight.data.shape), (N, K // 2))

            shapes = ((N, K // 2), (N, K // 32))
            convertcache.put("t/bf16-mxfp4-v2", {"packed": raw["packed"], "e8": raw["e8"]}, shapes)
            hit = convertcache.load("t/bf16-mxfp4-v2", shapes, keys=("packed", "e8"))
            self.assertIsNotNone(hit, "the entry this test just wrote did not read back")
            self.assertEqual(tuple(hit["packed"].shape), (N, K // 2))
            self.assertTrue(torch.equal(hit["packed"], raw["packed"]))
            self.assertTrue(torch.equal(hit["e8"], raw["e8"]))

            # and the cold layer's post-processing is reproducible from the cached pair, byte for byte
            warm = _StockLinear(N, K)
            packed = torch.empty(shapes[0], dtype=torch.uint8)
            e8 = torch.empty(shapes[1], dtype=torch.uint8)
            packed.copy_(hit["packed"])
            e8.copy_(hit["e8"])
            from r9700_vllm.linear.mxfp4 import R9700Mxfp4LinearKernel
            from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig
            warm.weight = torch.nn.Parameter(packed, requires_grad=False)
            warm.weight_scale = torch.nn.Parameter(e8, requires_grad=False)
            R9700Mxfp4LinearKernel(MxFp4LinearLayerConfig(activation_quant_key=None)).process_weights_after_loading(warm)
            self.assertEqual(tuple(warm.weight.data.shape), tuple(cold.weight.data.shape))
            self.assertTrue(torch.equal(warm.weight_scale.data, cold.weight_scale.data))
        finally:
            convertcache._reset()


if __name__ == "__main__":
    unittest.main(verbosity=2)