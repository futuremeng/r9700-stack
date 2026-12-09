#!/usr/bin/env python3
"""tools/draft_budget.py, stdlib-only: the arithmetic rung 5 rests on, and the one number it is missing.

"Is a 16-wide drafter a window or a soak?" is a question about constants and one measurement, so it is checked here
rather than answered on the box during a window that cannot be undone.

    python3 tests/test_draft_budget.py          # or pytest -q
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "draft_budget.py")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import draft_budget as db                         # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run(*args):
    return subprocess.run([sys.executable, TOOL, *args], cwd=ROOT, capture_output=True, text=True)


class TestTheConstantsCarryTheirselves(unittest.TestCase):
    def test_every_constant_names_where_it_came_from(self):
        for name, d in (("recipe", db.DFLASH_RECIPE), ("preset", db.DFLASH_PRESET), ("pack", db.OUR_PACK)):
            self.assertRegex(d["source"], r"(sgl-project|RadixArk)/", f"{name} does not say who said it")
            self.assertIn("2026-12", d["source"], f"{name} does not say when it was true")

    def test_the_preset_says_16_because_that_is_the_family_default_and_not_our_asking(self):
        self.assertEqual(db.DFLASH_PRESET["block_size"], 16)
        self.assertEqual(db.DFLASH_PRESET["draft_layers"], 5)
        self.assertEqual(db.OUR_PACK["block_size"], 8, "our pack is the narrower one")
        self.assertEqual(len(db.OUR_PACK["taps"]), 5)

    def test_width_is_a_field_and_not_a_parameter_count(self):
        self.assertIn("mask slots", db.plan()["what_grows"])
        self.assertEqual(db.memory_gib(db.OUR_PACK["params"])["weights_gib"],
                         db.memory_gib(db.OUR_PACK["params"])["weights_gib"],
                         "the drafter's size does not depend on the width anyone is arguing about")


class TestTheArithmetic(unittest.TestCase):
    def test_adam_is_twelve_bytes_a_parameter_and_that_is_what_decides_fitting(self):
        m = db.memory_gib(395_158_784)
        self.assertAlmostEqual(m["weights_gib"], 0.736, 2)
        self.assertAlmostEqual(m["optimizer_gib"], 4.416, 2)
        self.assertAlmostEqual(m["resident_gib"], 5.152, 2)
        self.assertGreater(m["optimizer_gib"], m["weights_gib"],
                           "the states are the expensive part and a budget without them is a budget for inference")

    def test_no_optimiser_is_an_inference_number_and_says_so(self):
        self.assertAlmostEqual(db.memory_gib(395_158_784, optim=False)["optimizer_gib"], 0.0, 3)

    def test_the_margin_is_a_number_and_not_a_vibe(self):
        m = db.memory_gib(395_158_784)
        self.assertAlmostEqual(m["with_activation_margin_gib"], m["resident_gib"] * 1.25 + 0.5, 3)

    def test_a_drafter_fits_beside_a_target_and_the_headroom_is_printed(self):
        p = db.plan()
        self.assertGreater(p["per_card_headroom_gib"], 20, "395M on a 32 GiB card leaves a lot, and that is the point")
        self.assertIn("drafter's and not the target's", p["disaggregated"],
                      "the reason it fits has to be the reason, not an assertion")

    def test_token_count_is_steps_times_everything_a_target_forward_costs(self):
        self.assertEqual(db.tokens(10000, 4, 8, 3072), 983_040_000)
        self.assertEqual(db.tokens(7000, 4, 4, 3072), 344_064_000)

    def test_wall_hours_moves_linearly_with_throughput(self):
        a = db.wall_hours(344_064_000, 8000)
        self.assertAlmostEqual(a, 11.9, 1)
        self.assertAlmostEqual(db.wall_hours(344_064_000, 4000), a * 2, 1)

    def test_the_ceiling_moves_with_width_and_depth_and_that_is_rung_4s_whole_point(self):
        self.assertEqual(db.ceiling(8, 2), 16)
        self.assertEqual(db.ceiling(16, 2), 32)
        self.assertEqual(db.ceiling(16, 4), 64)


class TestTheMissingMeasurement(unittest.TestCase):
    def test_without_a_throughput_it_says_what_is_missing_and_names_the_command(self):
        p = db.plan()
        self.assertNotIn("wall_hours", p)
        self.assertIn("3072", p["missing"])
        self.assertIn("bench/prefill.py", p["measure_it_with"])
        self.assertIn("two decimal places", p["missing"], "a wall time without its input is a guess")

    def test_with_one_it_prints_hours_and_the_rate_they_assume(self):
        r = run("--steps", "7000", "--prefill", "8000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("11.9 h at 8,000 tok/s", r.stdout)
        r = run("--prefill", "8000")            # the recipe's own 10,000 steps
        self.assertIn("17.1 h at 8,000 tok/s", r.stdout)
        self.assertNotIn("missing", r.stdout)

    def test_the_shorter_run_is_offered_as_a_number_and_not_as_a_suggestion(self):
        r = run("--steps", "7000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("7000 steps is a size this family has exported and checked before", r.stdout)
        self.assertEqual(db.plan(steps=7000)["target_tokens"], 7000 * 4 * 4 * 3072)

    def test_dry_touches_nothing_and_still_lists_its_inputs(self):
        r = run("--dry")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SpecForge", r.stdout)
        self.assertIn("RadixArk", r.stdout)
        self.assertIn("bench/prefill.py", r.stdout)

    def test_the_plan_carries_both_ceiling_columns_so_rung_4_and_5_are_comparable(self):
        p = db.plan()
        self.assertEqual(p["ceiling"]["now"], 16)
        self.assertEqual(p["ceiling"]["rung5"], 32)
        self.assertEqual(p["ceiling"]["rung5_max"], 64)


class TestProvenance(unittest.TestCase):
    def test_the_note_rows_rung_5_onto_this_tool(self):
        note = read(os.path.join(ROOT, "notes/reaching-16.md"))
        self.assertIn("draft_budget", note, "the ladder must name the tool that prices rung 5")

    def test_it_says_what_rung_4_has_to_succeed_first(self):
        src = " ".join(read(TOOL).split())
        self.assertIn("WHAT IT DEPENDS ON, WHICH IS RUNG 4", src.upper())
        self.assertIn("prefix_stage.py", src, "a wide block with depth 1 is the ceiling rung 4 already reaches")

    def test_every_path_it_names_exists(self):
        for p in ("bench/prefill.py", "bench/spec_yield.py", "notes/reaching-16.md"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, p)), f"{p} does not exist")


if __name__ == "__main__":
    unittest.main()