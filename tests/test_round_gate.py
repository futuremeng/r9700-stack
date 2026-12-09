#!/usr/bin/env python3
"""r9700_vllm/spec/round_gate.py, stdlib-only: what a round may chain, and what one round is worth here.

Rung 4 of notes/reaching-16.md is a port of LoopMax's round structure, and its risky part is a rule about counts --
how many lanes, how many matched drafts, how many blocks -- which can be checked on a laptop. The kernels are not the
wall; the gate is, and a gate nobody has run is a gate that will be tuned on the box during the window.

    python3 tests/test_round_gate.py           # or pytest -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from r9700_vllm.spec import round_gate as rg           # noqa: E402
from r9700_vllm.spec import prefix_stage as ps          # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestTheGate(unittest.TestCase):
    def test_half_a_block_rounded_up_is_the_bar_and_it_is_theirs(self):
        self.assertEqual(rg.min_match(16), 8, "LoopMax's own: 16 rows, 8 must match")
        self.assertEqual(rg.min_match(8), 4, "DFlash2's block")
        self.assertEqual(rg.min_match(3), 2, "our MTP arm's 1 anchor + 2")
        self.assertEqual(rg.min_match(0), 0, "no drafter means no bar, not a bar of 1")

    def test_depth_defaults_to_their_default_and_clamps_to_their_maximum(self):
        for k in ("R9K_ROUND_BLOCKS",):
            os.environ.pop(k, None)
        self.assertEqual(rg.depth(), 2, "LoopMax's LOOPMAX_BLOCKS default")
        for raw, want in (("1", 1), ("0", 1), ("4", 4), ("9", 4), ("-3", 1), ("four", 2), ("", 2)):
            os.environ["R9K_ROUND_BLOCKS"] = raw
            self.assertEqual(rg.depth(), want, f"R9K_ROUND_BLOCKS={raw!r}")
        os.environ.pop("R9K_ROUND_BLOCKS", None)

    def test_depth_one_is_a_condition_and_not_an_absence(self):
        g = rg.gate(8, [4, 4], 2, d=1)
        self.assertFalse(g["extend"])
        self.assertEqual(g["blocks"], 1)
        self.assertIn("off", g["reason"], "depth 1 has to name itself as a condition")
        self.assertIn("legitimate arm", g["reason"], "depth 1 has to say it can be measured against")

    def test_half_the_lanes_at_half_a_block_is_the_rule_and_it_names_the_counts(self):
        g = rg.gate(8, [4, 4, 0, 0])                     # lanes are inferred from the list's length
        self.assertTrue(g["extend"])
        self.assertEqual(g["blocks"], 2)
        self.assertIn("2 of 4", g["reason"])
        bad = rg.gate(8, [4, 0, 0, 0])
        self.assertFalse(bad["extend"])
        self.assertEqual(bad["need"], 2)
        self.assertEqual(bad["at_gate"], 1)
        self.assertIn("another block would be drafted from a boundary the round has not earned", bad["reason"])

    def test_at_one_lane_the_gate_degenerates_to_that_lane_and_says_so(self):
        g = rg.gate(16, [8])
        self.assertTrue(g["extend"])
        self.assertIn("1 of 1", g["reason"])
        self.assertEqual(rg.gate(16, [0])["extend"], False,
                         "LoopMax's single-request rule: 8 of 16, or no extension")

    def test_a_lane_with_no_block_to_extend_is_not_a_crash(self):
        g = rg.gate(0, [], 0)
        self.assertFalse(g["extend"])
        self.assertIn("no drafter reported a block width", g["reason"])
        g = rg.gate(8, [], 0)
        self.assertIn("nothing to gate", g["reason"])

    def test_counting_lanes_and_counting_tokens_are_not_the_same_gate(self):
        # One lane holding a full block must NOT drag a round of eight through: their rule counts lanes.
        g = rg.gate(8, [8, 0, 0, 0, 0, 0, 0, 0])
        self.assertFalse(g["extend"], "one lane at 8 is 1 of 8 lanes; 4 are needed")
        self.assertEqual(g["at_gate"], 1, "the lane IS at the gate; it is not half the round")


class TestThePlan(unittest.TestCase):
    def test_the_ceiling_is_depth_times_width_and_8_by_2_is_the_16_this_question_was_about(self):
        p = rg.plan(8, mal=4.354, d=2, stage_cut=19)
        self.assertEqual(p["ceiling"], 16, "8 rows x 2 blocks -- the number the whole ladder was asking for")
        self.assertAlmostEqual(p["expectation"], 8.71, 2)
        self.assertEqual(rg.plan(8, mal=4.354, d=4, stage_cut=19)["ceiling"], 32)

    def test_a_plan_without_a_shallow_stage_is_refused_with_an_order_of_operations(self):
        p = rg.plan(8, mal=4.354, d=2)
        self.assertTrue(p["refused"])
        self.assertIn("no shallow stage", p["reason"])
        self.assertIn("Rung 3 first", p["reason"], "an unreachable ceiling has to say what to do before it")

    def test_a_plan_without_a_width_says_the_engine_has_not_reported_a_drafter(self):
        p = rg.plan(None, mal=4.354, stage_cut=19)
        self.assertTrue(p["refused"])
        self.assertIn("has not reported a drafter", p["reason"])

    def test_a_ceiling_without_an_expectation_says_it_is_aiming_at_nothing(self):
        p = rg.plan(8, mal=None, stage_cut=19)
        self.assertIn("upper bound nobody is aiming at", p["honest"])
        self.assertIsNone(p["expectation"])
        self.assertIn("spec_yield.py", p["honest"], "and it has to name the tool that would produce one")

    def test_a_narrow_block_says_its_ceiling_is_not_their_target(self):
        p = rg.plan(8, mal=4.354, stage_cut=19)
        self.assertIn("ours are narrower", p["comparator"])
        p = rg.plan(16, mal=13.04, stage_cut=19)
        self.assertIn("16-64 per round", p["comparator"])

    def test_the_comparator_is_evaluated_and_not_asserted(self):
        hi = rg.plan(16, mal=13.04, d=2, stage_cut=19)
        self.assertIn("clears LoopMax's tau of 13.04", hi["honest"])
        self.assertIn("receipt path", hi["honest"])
        lo = rg.plan(8, mal=4.664, d=2, stage_cut=19)     # 9.33: it does NOT clear 13.04
        self.assertIn("stays under", lo["honest"])
        self.assertIn("9.33", lo["honest"])
        self.assertIn("next depth is 3", lo["honest"], "a shortfall has to say what the next rung would be worth")
        self.assertIn("say which, not both", lo["honest"])


class TestTheReceipt(unittest.TestCase):
    """Rung 4 reads rung 1's receipt: the arm's own number beats a published one from another box."""

    def receipt(self, dirpath, label="dflash7", width=8, mal=4.354, git="abc1234"):
        os.makedirs(dirpath, exist_ok=True)
        path = os.path.join(dirpath, "spec-yield.json")
        with open(path, "w") as f:
            json.dump({"label": label, "git": git, "engine_reported_width": width,
                       "rows": {"prose": {"mal": mal, "engine_reported_width": width, "rounds": 100}}}, f)
        return path

    def test_a_receipt_supplies_both_numbers_and_the_arm_they_belong_to(self):
        tmp = tempfile.mkdtemp()
        try:
            r = rg.from_receipt(self.receipt(tmp))
            self.assertEqual(r["width"], 8)
            self.assertAlmostEqual(r["mal"], 4.354, 3)
            self.assertEqual(r["label"], "dflash7")
            self.assertEqual(r["git"], "abc1234")
            p = rg.plan(r["width"], r["mal"], stage_cut=19)
            self.assertEqual(p["ceiling"], 16)
            self.assertAlmostEqual(p["expectation"], 8.71, 2)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_receipt_with_no_rounds_supplies_a_width_and_no_expectation(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "spec-yield.json")
            with open(path, "w") as f:
                json.dump({"label": "mtp2", "rows": {"prose": {"rounds": 0}}}, f)
            r = rg.from_receipt(path)
            self.assertIsNone(r["width"])
            self.assertIsNone(r["mal"])
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


class TestTheBootCommand(unittest.TestCase):
    def test_it_prints_the_ceiling_the_gate_and_the_commit_rule(self):
        r = subprocess.run([sys.executable, "-m", "r9700_vllm.spec.round_gate"], cwd=ROOT,
                           capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=ROOT, R9K_BLOCK_WIDTH="8"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("depth        2 blocks", r.stdout)
        self.assertIn("ceiling      16", r.stdout)
        self.assertIn("shallow      cut at layer 19", r.stdout)
        self.assertIn("provisional", r.stdout, "the commit rule has to arrive with the plan")
        self.assertIn("spec_yield.py", r.stdout, "with no MAL it has to name what would produce one")

    def test_a_receipt_changes_the_plan_it_prints(self):
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "spec-yield.json")
            with open(path, "w") as f:
                json.dump({"label": "dflash7", "git": "abc1234", "engine_reported_width": 8,
                           "rows": {"prose": {"mal": 4.664, "engine_reported_width": 8, "rounds": 100}}}, f)
            r = subprocess.run([sys.executable, "-m", "r9700_vllm.spec.round_gate"], cwd=ROOT,
                               capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH=ROOT, R9K_RECEIPT=path))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("arm dflash7", r.stdout)
            self.assertIn("expectation  9.33", r.stdout, "4.664 x 2, computed and not typed")
            self.assertIn("stays under LoopMax's tau", r.stdout, "9.33 does not clear 13.04 and must not say it does")
            self.assertIn("next depth is 3", r.stdout)
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_receipt_that_cannot_be_read_is_a_named_skip_and_the_run_continues(self):
        r = subprocess.run([sys.executable, "-m", "r9700_vllm.spec.round_gate"], cwd=ROOT,
                           capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=ROOT, R9K_RECEIPT="/nope/none.json",
                                    R9K_BLOCK_WIDTH="8"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SKIP", r.stdout)
        self.assertIn("falling back to env", r.stdout)
        self.assertIn("ceiling", r.stdout, "a missing receipt must not cost the plan")

    def test_no_width_at_all_is_a_refused_plan_with_an_exit_code(self):
        for k in ("R9K_BLOCK_WIDTH", "R9K_MAL", "R9K_RECEIPT"):
            os.environ.pop(k, None)
        r = subprocess.run([sys.executable, "-m", "r9700_vllm.spec.round_gate"], cwd=ROOT,
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stdout)
        self.assertIn("has not reported a drafter", r.stdout)
        self.assertNotIn("ceiling", r.stdout, "a refused plan prints no ceiling")


class TestProvenance(unittest.TestCase):
    def test_their_bounds_are_kept_because_the_purpose_is_comparability(self):
        self.assertEqual(rg.MAX_DEPTH, 4)
        self.assertEqual(rg.DEFAULT_DEPTH, 2)
        src = read(os.path.join(ROOT, "r9700_vllm/spec/round_gate.py"))
        for want in ("LOOPMAX_BLOCKS", "MAX_DEPTH = 4", "rounds.py"):
            self.assertIn(want, src, f"the source must cite {want}")

    def test_the_stage_it_depends_on_is_the_one_it_names(self):
        src = read(os.path.join(ROOT, "r9700_vllm/spec/round_gate.py"))
        self.assertIn("prefix_stage", src)
        self.assertIn("affordable without it", " ".join(src.split()),
                      "a docstring line break must not be allowed to hide a dependency")

    def test_the_note_rows_rung_4_onto_this_module(self):
        note = read(os.path.join(ROOT, "notes/reaching-16.md"))
        self.assertIn("round_gate", note, "the ladder must name the module that hosts rung 4")


if __name__ == "__main__":
    unittest.main()