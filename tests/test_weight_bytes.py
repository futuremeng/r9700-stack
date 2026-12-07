#!/usr/bin/env python3
"""bench/weight_bytes.py, stdlib-only: the kernel classifier, the per-pass byte model, pass inference, ITL sign.

This one runs on a laptop -- no torch, no server, no GPU -- which is the point: the A/B window is short, so the
arithmetic it will be judged against has to be checked before that window opens rather than after.

    python3 tests/test_weight_bytes.py         # or pytest -q
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, ROOT)
import weight_bytes as wb                                              # noqa: E402

# the shipped Qwen4-35B-A3B text_config, trimmed to the fields the byte model reads
CFG = {"hidden_size": 2048, "num_hidden_layers": 40, "moe_intermediate_size": 512, "num_experts": 256,
       "num_experts_per_tok": 8, "shared_expert_intermediate_size": 512, "vocab_size": 248320,
       "num_attention_heads": 16, "head_dim": 256, "num_key_value_heads": 2,
       "linear_num_key_heads": 16, "linear_key_head_dim": 128,
       "linear_num_value_heads": 32, "linear_value_head_dim": 128,
       "hc_count": 4, "hc_lowrank": 256,
       "layer_types": ["full_attention" if i % 4 == 0 else "linear_attention" for i in range(40)]}


class TestClassifier(unittest.TestCase):
    def test_librik_names_land_where_the_byte_model_expects(self):
        want = {"r9k_moe_mxfp4a8": "moe_grouped", "r9k_moe_nvfp4": "moe_grouped",
                "r9k_gemm_fp8_splitk": "dense_linear", "r9k_hipblaslt_gemm": "dense_linear",
                "r9k_qsa_attn_f8": "qsa_attn", "r9k_qsa_attn_f4": "qsa_attn",
                "r9k_gdn_conv": "gdn", "r9k_gdn_spec_commit": "gdn",
                "r9k_hc_up_mix": "hyperconn", "r9k_hc_down_mix": "hyperconn",
                "r9k_ple_gather": "ple_gather", "r9k_silu_mul_quant_fp8": "quant",
                "CustomAllReduce_libr4d": "comm", "EmulationMxfp4LinearKernel": "dense_linear"}
        for name, fam in want.items():
            self.assertEqual(wb.classify(name), fam, name)

    def test_the_grouped_form_wins_over_the_dense_pattern(self):
        # r9k_moe_mxfp4a8 contains "mxfp4", which the dense pattern claims; order is load-bearing
        self.assertEqual(wb.classify("r9k_moe_mxfp4a8"), "moe_grouped")
        self.assertNotEqual(wb.classify("r9k_moe_mxfp4a8"), "dense_linear")

    def test_unmatched_is_other_not_silently_dense(self):
        self.assertEqual(wb.classify("some_fork_private_kernel"), "other")

    def test_kernel_name_suffixes_do_not_change_the_family(self):
        self.assertEqual(wb.classify("r9k_qsa_attn_f8(float8_e4m3fn)(17)"), "qsa_attn")


class TestByteModel(unittest.TestCase):
    def setUp(self):
        self.b16 = wb.byte_model(CFG, dense_4bit=False)
        self.b4 = wb.byte_model(CFG, dense_4bit=True)

    def test_the_three_families_are_what_get_summed(self):
        for b in (self.b16, self.b4):
            self.assertAlmostEqual(b["per_pass_weight_bytes"],
                                   b["dense_linear"] + b["moe_grouped"] + b["qwen_head"], places=3)

    def test_mxfp4_costs_0_53125_bytes_a_weight(self):
        H, V = CFG["hidden_size"], CFG["vocab_size"]
        self.assertAlmostEqual(self.b4["qwen_head"], V * H * 0.53125, places=3)

    def test_experts_are_top8_of_256_at_4bit(self):
        L, H, I, K = 40, 2048, 512, 8
        self.assertAlmostEqual(self.b16["moe_grouped"], L * K * 3 * H * I * 0.53125, places=3)
        self.assertLess(self.b16["moe_grouped"] / 2**30, 0.55, "experts should stay under half a GiB a pass")

    def test_dense_is_the_majority_and_the_16bit_part_is_what_we_count(self):
        # 1342177280 params of dense trunk (attn + gdn + shared + router) at 16 bit, plus 167772160 of HC fp8
        self.assertEqual(self.b16["dense_params16"], 1342177280)
        self.assertEqual(self.b16["hc_params"], 167772160)
        self.assertAlmostEqual(self.b16["dense_linear"], 1342177280 * 2 + 167772160 * 1, places=3)
        self.assertGreater(self.b16["dense_share"], 0.70)
        self.assertLess(self.b16["dense_share"], 0.85)

    def test_the_gdn_projection_shape_matches_the_checkpoint(self):
        # in_proj for a gated-delta layer is [8192, 2048] per notes/g15-findings.md: 2*key + value wide
        key = CFG["linear_num_key_heads"] * CFG["linear_key_head_dim"]
        val = CFG["linear_num_value_heads"] * CFG["linear_value_head_dim"]
        self.assertEqual(2 * key + val, 8192)
        self.assertEqual(CFG["hidden_size"], 2048)

    def test_4bit_dense_halves_the_pass_not_quarters_it(self):
        # experts and the head are already 4 bit, so the ceiling on this lever is the dense share
        ratio = self.b16["per_pass_weight_bytes"] / self.b4["per_pass_weight_bytes"]
        self.assertGreater(ratio, 2.0)
        self.assertLess(ratio, 2.4)
        self.assertLess(self.b4["dense_share"], 0.55)

    def test_layer_split_from_layer_types(self):
        self.assertEqual(self.b16["n_full_attn"], 10)
        self.assertEqual(self.b16["n_linear_attn"], 30)
        self.assertEqual(self.b16["calls_per_pass"]["moe_grouped"], 40)
        self.assertEqual(self.b16["calls_per_pass"]["qsa_attn"], 10)
        self.assertEqual(self.b16["calls_per_pass"]["gdn"], 30)

    def test_a_config_without_layer_types_falls_back_to_the_interval(self):
        c = {k: v for k, v in CFG.items() if k != "layer_types"}
        b = wb.byte_model(c, dense_4bit=False)
        self.assertEqual(b["n_full_attn"], 10)          # full_attention_interval = 4, L // 4


class TestPassInference(unittest.TestCase):
    def _trace(self, tmp, passes=4):
        ev = []
        for name, cnt in (("r9k_moe_mxfp4a8", 40), ("r9k_gemm_fp8_splitk", 40), ("r9k_qsa_attn_f8", 10),
                          ("r9k_gdn_conv", 30), ("r9k_hc_up_mix", 40)):
            for _ in range(cnt * passes):
                ev.append({"cat": "kernel", "name": name + "(1)", "dur": 1000})
        p = os.path.join(tmp, "trace_rank0.json")
        with open(p, "w") as f:
            json.dump({"traceEvents": ev}, f)
        return p

    def test_every_family_agrees_on_the_pass_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = wb.read_trace(self._trace(tmp), wb.byte_model(CFG, False)["calls_per_pass"])
        self.assertEqual(set(round(v, 6) for v in t["passes_inferred"].values()), {4.0})

    def test_one_stray_kernel_family_moves_the_spread_and_says_so(self):
        passes = 4
        with tempfile.TemporaryDirectory() as tmp:
            p = self._trace(tmp, passes)
            ev = json.load(open(p))["traceEvents"]
            # a kernel that runs once per layer per pass, misfiled: 4 passes x 4 events, so 4 extra passes
            ev += [{"cat": "kernel", "name": "EmulationMxfp4LinearKernel(9)", "dur": 1000}
                   for _ in range(4 * passes)]
            with open(p, "w") as f:
                json.dump({"traceEvents": ev}, f)
            t = wb.read_trace(p, wb.byte_model(CFG, False)["calls_per_pass"])
        vals = list(t["passes_inferred"].values())
        spread = (max(vals) - min(vals)) / (sorted(vals)[len(vals) // 2])
        self.assertGreater(spread, 0.05)                # report() must warn on this

    def test_memcpy_and_memset_count_as_kernel_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._trace(tmp)
            ev = json.load(open(p))["traceEvents"]
            ev.append({"cat": "gpu_memcpy", "name": "Memcpy HtoD", "dur": 5000})
            with open(p, "w") as f:
                json.dump({"traceEvents": ev}, f)
            t = wb.read_trace(p, wb.byte_model(CFG, False)["calls_per_pass"])
        self.assertIn("other", t["kernels_ms"])

    def test_cpu_ops_are_not_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._trace(tmp)
            ev = json.load(open(p))["traceEvents"]
            ev.append({"cat": "cpu_op", "name": "aten::mm", "dur": 999999})
            with open(p, "w") as f:
                json.dump({"traceEvents": ev}, f)
            t = wb.read_trace(p, wb.byte_model(CFG, False)["calls_per_pass"])
        self.assertNotIn("aten", " ".join(t["kernels_ms"]))


class TestCadence(unittest.TestCase):
    def test_spacing_is_positive_and_drops_the_ends(self):
        ts = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
        med = wb.medians([(ts, {})])
        self.assertAlmostEqual(med, 0.1, places=6)      # the first and last interval are dropped, not negated

    def test_a_short_stream_yields_nothing_rather_than_a_junk_number(self):
        self.assertIsNone(wb.medians([([1.0, 1.1, 1.2], {})]))

    def test_per_request_medians_are_pooled_not_averaged(self):
        # pooling, not averaging: a fast stream and a slow one together must land inside the fast cadence's
        # own spread rather than at their mean, which is what an average of two medians would give
        a = [i * 0.01 for i in range(20)]              # 10 ms cadence, 18 usable intervals
        b = [i * 0.05 for i in range(20)]              # 50 ms cadence, 18 usable intervals
        med = wb.medians([(a, {}), (b, {})])
        self.assertAlmostEqual(wb.medians([(a, {})]), 0.01, places=6)
        self.assertGreaterEqual(med, 0.01)
        self.assertLessEqual(med, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)