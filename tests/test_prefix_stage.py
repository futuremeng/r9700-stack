#!/usr/bin/env python3
"""r9700_vllm/spec/prefix_stage.py, stdlib-only: which layer a prefix may end at, and what agreement means.

Rung 3 of notes/reaching-16.md is the first rung that costs code rather than a flag, so its decisions get checked
here rather than at the terminal on the box: a cut nobody can trace, an agreement figure with no bar, and a shallow
pass quietly writing the caches the full pass would still read. None of those need a GPU to catch.

    python3 tests/test_prefix_stage.py          # or pytest -q
"""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from r9700_vllm.spec import prefix_stage as ps          # noqa: E402


class TestLayerPattern(unittest.TestCase):
    def test_the_pattern_is_the_pack_own(self):
        # Qwen4-35B-A3B: 40 layers, a full_attention layer every 4 -- 10 of them.
        t = ps.layer_types(40)
        self.assertEqual(len(t), 40)
        self.assertEqual(sum(1 for x in t if x == ps.FULL), 10)
        self.assertEqual(t[:8], [ps.FULL, ps.LINEAR, ps.LINEAR, ps.LINEAR] * 2)

    def test_a_different_interval_is_not_assumed_because_40_is_convenient(self):
        self.assertEqual(sum(1 for x in ps.layer_types(48, 4) if x == ps.FULL), 12)
        self.assertEqual(sum(1 for x in ps.layer_types(40, 8) if x == ps.FULL), 5)

    def test_a_cut_is_any_boundary_that_leaves_the_full_pass_something_to_run(self):
        cuts = ps.legal_cuts(40)
        self.assertEqual(cuts, list(range(39)), "0..38 are legal; 39 is a prefix of everything and no prefix")
        self.assertNotIn(39, cuts)

    def test_the_clean_subset_is_a_preference_and_not_a_fence(self):
        t = ps.layer_types(40)
        clean = ps.clean_cuts(40)
        self.assertTrue(all(t[k] == ps.FULL for k in clean))
        self.assertEqual(clean, [0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
        self.assertTrue(set(clean) <= set(ps.legal_cuts(40)), "clean is a subset of legal, never a superset")
        self.assertNotIn(19, clean, "DFlash2's own tap is on a linear_attention layer and stays legal anyway")

    def test_a_model_with_no_pattern_still_has_boundaries(self):
        self.assertEqual(len(ps.legal_cuts(8, types=[])), 7)
        self.assertEqual(len(ps.legal_cuts(8, types=[ps.LINEAR] * 8)), 7)
        self.assertEqual(ps.clean_cuts(8, types=[ps.LINEAR] * 8), [], "no attention layer means no clean cut")


class TestTheChoice(unittest.TestCase):
    def test_it_takes_a_boundary_the_engine_already_captures_and_says_so(self):
        c = ps.choose(40, drafter="dflash2")
        self.assertEqual(c["cut"], 19)
        self.assertEqual(c["source"], "dflash2")
        self.assertIn("no second capture path", c["reason"])
        self.assertIn("expensive half", c["reason"])

    def test_the_other_packS_boundaries_are_a_different_preference_not_an_error(self):
        c = ps.choose(40, drafter="dmtp")
        self.assertEqual(c["cut"], 0, "layer 0 is DMTP's earliest tap")
        self.assertEqual(c["source"], "dmtp")

    def test_an_unknown_drafter_falls_back_to_the_earliest_legal_cut_and_says_why(self):
        c = ps.choose(40, drafter="something-else")
        self.assertEqual(c["cut"], 0)
        self.assertEqual(c["source"], "first-legal")
        self.assertIn("cheapest shallow pass", c["reason"])

    def test_a_request_past_the_last_boundary_is_refused_with_the_number_it_may_use(self):
        c = ps.choose(40, drafter="dflash2", want=39)   # 8 is a full_attention layer but not a captured tap
        self.assertIsNone(c["cut"])
        self.assertEqual(c["source"], "refused")
        self.assertIn("not a legal cut", c["reason"])
        self.assertIn("last one here is 38", c["reason"], "the refusal must hand back a number that works")

    def test_a_request_that_is_legal_is_honoured_even_off_the_captured_set(self):
        c = ps.choose(40, drafter="dflash2", want=8)
        self.assertEqual(c["cut"], 8)
        self.assertEqual(c["source"], "requested")
        self.assertIn("does not already capture there", c["reason"])

    def test_a_model_too_small_to_host_a_stage_is_refused_with_a_number(self):
        c = ps.choose(3)
        self.assertIsNone(c["cut"])
        self.assertIn("cannot host", c["reason"])

    def test_a_model_too_small_for_the_packs_taps_is_refused_with_a_way_out(self):
        c = ps.choose(10, drafter="dflash2")
        self.assertIsNone(c["cut"])
        self.assertIn("too small", c["reason"])
        self.assertIn("R9K_SHALLOW_CUT", c["reason"], "the refusal has to say what to pass instead")
        c = ps.choose(24, drafter="dflash2")
        self.assertEqual(c["cut"], 19, "24 layers still hosts tap 19")

    def test_a_tap_on_a_linear_layer_says_which_clean_cuts_existed(self):
        c = ps.choose(40, drafter="dflash2")
        self.assertEqual(c["cut"], 19)
        self.assertIn("linear_attention", c["reason"])
        self.assertIn("clean cuts", c["reason"])
        self.assertIn("clean cuts are [0, 4, 8", c["reason"], "the preference it did NOT take has to be listed")


class TestTheMeter(unittest.TestCase):
    def test_accepted_prefix_stops_at_the_first_disagreement(self):
        self.assertEqual(ps.accepted_prefix([1, 2, 3, 4], [1, 2, 3, 4]), 4)
        self.assertEqual(ps.accepted_prefix([1, 2, 9, 4], [1, 2, 3, 4]), 2)
        self.assertEqual(ps.accepted_prefix([9, 1, 2], [1, 2, 3]), 0)
        self.assertEqual(ps.accepted_prefix([], [1, 2]), 0)

    def test_agreement_is_per_BLOCK_because_a_block_that_loses_one_token_still_commits_seven(self):
        r = ps.agreement([[1, 2, 3], [1, 2, 9]], [[1, 2, 3], [1, 2, 3]])
        self.assertEqual(r["agreement"], 0.5)
        self.assertAlmostEqual(r["mean_prefix"], 2.5, 3)
        self.assertEqual(r["max_prefix"], 3)

    def test_agreement_without_a_full_pass_is_a_named_gap_and_not_a_zero(self):
        r = ps.agreement([[1]], [])
        self.assertIsNone(r["agreement"])
        self.assertIn("nothing was measured", r["reason"])
        self.assertEqual(r["blocks"], 0)

    def test_usable_returns_a_verdict_and_the_bar_it_was_held_to(self):
        hi = ps.usable({"agreement": 0.71})
        self.assertTrue(hi["usable"])
        self.assertIn("clears", hi["reason"])
        lo = ps.usable({"agreement": 0.41})
        self.assertFalse(lo["usable"])
        self.assertIn("under", lo["reason"])
        self.assertIn("Rung 4 is not affordable", lo["reason"], "a failed bar has to say what it costs, not just fail")

    def test_usable_on_nothing_is_a_gap_and_not_a_failure(self):
        v = ps.usable({"agreement": None})
        self.assertIsNone(v["usable"])
        self.assertIn("nothing measured", v["reason"])

    def test_the_default_bar_is_a_minimum_and_not_a_comfortable_number(self):
        self.assertAlmostEqual(ps.MIN_USABLE, 0.60, 3)
        with open(os.path.join(ROOT, "r9700_vllm/spec/prefix_stage.py")) as f:
            doc = f.read()
        self.assertIn("Not tuned", doc, "the threshold has to say where it came from")


class TestTheKnobs(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in
                      ("R9K_SHALLOW_CUT", "R9K_SHALLOW_DRAFTER", "R9K_SHALLOW_MIN", "R9K_SHALLOW_ISOLATE")}

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_defaults_need_no_environment(self):
        for k in self.saved:
            os.environ.pop(k, None)
        k = ps.env()
        self.assertIsNone(k["cut"])
        self.assertEqual(k["drafter"], "dflash2")
        self.assertAlmostEqual(k["threshold"], ps.MIN_USABLE, 3)
        self.assertTrue(k["isolate"], "the shallow pass is read-only unless someone says otherwise")

    def test_a_cut_is_read_and_a_garbage_one_is_ignored_rather_than_raised(self):
        os.environ["R9K_SHALLOW_CUT"] = "12"
        self.assertEqual(ps.env()["cut"], 12)
        os.environ["R9K_SHALLOW_CUT"] = "eighteen"
        self.assertIsNone(ps.env()["cut"])

    def test_isolation_is_a_switch_and_the_direction_it_goes_is_written_down(self):
        os.environ["R9K_SHALLOW_ISOLATE"] = "0"
        self.assertFalse(ps.env()["isolate"])
        rule = ps.isolation_rule()
        self.assertIn("writes NEITHER", rule)
        self.assertIn("measurement switch", rule, "the dangerous direction has to say it is not for production")
        self.assertIn("still produces tokens", rule, "and why its failure mode is silent")


class TestThePlan(unittest.TestCase):
    def test_a_plan_is_what_turns_the_boot_into_a_measurement(self):
        for k in ("R9K_SHALLOW_CUT", "R9K_SHALLOW_DRAFTER", "R9K_SHALLOW_MIN"):
            os.environ.pop(k, None)
        p = ps.stage_plan(40)
        self.assertEqual(p["cut"], 19)
        self.assertAlmostEqual(p["shallow_share"], 0.5, 3)
        self.assertIn("per GRAPH", p["replay_floor_note"],
                      "the plan has to carry the reason a prefix pass is not half as cheap")
        self.assertEqual(p["legal_cuts"], 39)
        self.assertEqual(len(p["clean_cuts"]), 10)
        self.assertEqual(p["captured_boundaries"], ps.CAPTURED["dflash2"])

    def test_a_refused_plan_says_refused_rather_than_carrying_a_share(self):
        os.environ["R9K_SHALLOW_CUT"] = "39"    # past the last boundary: no prefix left for the full pass
        try:
            p = ps.stage_plan(40)
        finally:
            os.environ.pop("R9K_SHALLOW_CUT", None)
        self.assertTrue(p["refused"])
        self.assertNotIn("shallow_share", p)

    def test_the_module_imports_no_torch_so_this_suite_runs_on_a_laptop(self):
        with open(os.path.join(ROOT, "r9700_vllm/spec", "prefix_stage.py")) as f:
            src = f.read()
        self.assertNotIn("import torch", src, "a module that needs torch cannot be checked before the window")
        self.assertIn("Torch is imported lazily", src, "and the docstring has to say where it goes instead")


class TestTheBootCommand(unittest.TestCase):
    """A window that opens on a plan instead of a comment is a window that does not guess mid-run."""

    def test_it_prints_the_cut_and_why_and_the_bar(self):
        for k in ("R9K_SHALLOW_CUT", "R9K_SHALLOW_DRAFTER", "R9K_SHALLOW_MIN"):
            os.environ.pop(k, None)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "r9700_vllm", "spec", "prefix_stage.py")],
                           capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("cut          19", r.stdout)
        self.assertIn("no second capture path", r.stdout)
        self.assertIn("bar          agreement 60%", r.stdout)
        self.assertIn("per GRAPH", r.stdout)
        self.assertIn("agreement", r.stdout.split("what the boot has to produce")[1])
        self.assertIn("spec_yield.py", r.stdout, "the second measurement has to name the tool that already prints it")

    def test_a_refused_plan_exits_two_instead_of_printing_a_share(self):
        e = dict(os.environ, R9K_SHALLOW_CUT="39")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "r9700_vllm", "spec", "prefix_stage.py")],
                           capture_output=True, text=True, cwd=ROOT, env=e)
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stdout)
        self.assertIn("R9K_SHALLOW_CUT", r.stdout)
        self.assertNotIn("share", r.stdout)


class TestProvenance(unittest.TestCase):
    def test_the_captured_boundaries_are_the_packs_own(self):
        with open(os.path.join(ROOT, "r9700_vllm/spec/dflash_target.py")) as f:
            src = f.read()
        self.assertIn("[19, 23, 27, 31, 35]", src, "DFlash2's taps moved and CAPTURED did not follow")
        with open(os.path.join(ROOT, "r9700_vllm/spec/dmtp_draft.py")) as f:
            src = f.read()
        self.assertIn("0, 10, 20, 30, 39", src, "DMTP's taps moved and CAPTURED did not follow")

    def test_the_note_it_serves_names_the_module_and_the_rung(self):
        with open(os.path.join(ROOT, "notes/reaching-16.md")) as f:
            note = f.read()
        self.assertIn("prefix_stage", note, "the note must name the module that hosts rung 3")

    def test_the_loopmax_refusal_it_is_answering_is_quoted_where_it_can_be_checked(self):
        with open(os.path.join(ROOT, "r9700_vllm/spec/prefix_stage.py")) as f:
            src = f.read()
        self.assertIn("shallow_steps", src)
        self.assertIn("run_stage", src)


if __name__ == "__main__":
    unittest.main()