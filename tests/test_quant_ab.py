#!/usr/bin/env python3
"""tests/test_quant_ab.py -- the 4-bit A/B's promises, checked without a GPU, a torch, or a boot.

Three things have to hold for the on-box window to be survivable, and all three are testable here:

  1. every knob bench/quant_ab.sh and its neighbours promise in notes/quant-ab-window.md actually exists --
     a runbook naming a flag that 404s is a runbook that fails 40 minutes in, on a box that was serving;
  2. the arithmetic the window exists to test is the arithmetic the tools print -- 3.406 GiB a step, dense at
     78.0%, 1.497 GiB with 4-bit dense -- because a note that quotes a number the tool cannot reproduce is a
     number waiting to be re-litigated;
  3. the receipts are attributable: an arm's directory carries its env, the plugin version and the commit, so a
     figure cited in notes/ can be traced to the build that produced it.

Stdlib only, no torch, no GPU: `python3 tests/test_quant_ab.py`. The pieces that need a real serve have their
own tests (tests/test_weight_bytes.py, 19 checks, also stdlib) or skip cleanly (tests/test_dense_mxfp4.py).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts: str) -> str:
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def sh(*args: str, interp: str = "python3", **kw: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(kw.pop("env", {}))
    return subprocess.run([interp, *args], capture_output=True, text=True, env=env, cwd=ROOT,
                          timeout=kw.pop("timeout", 180))


class Runbook(unittest.TestCase):
    """notes/quant-ab-window.md must not name a thing that does not exist."""

    def setUp(self):
        self.doc = read("notes", "quant-ab-window.md")
        self.ab = read("bench", "quant_ab.sh")

    def test_doc_exists_and_is_a_window(self):
        self.assertIn("quant_ab.sh base", self.doc)
        self.assertIn("quant_ab.sh dense", self.doc)

    def test_the_ab_script_has_every_knob_the_doc_runs_with(self):
        for knob in ("QUALITY", "GSM8K", "LONGWAVE", "COMPARE", "DRY", "ARMS", "BASE", "MODEL_DIR"):
            with self.subTest(knob=knob):
                self.assertIn(knob, self.ab, f"the doc runs with {knob}= and the script never reads it")

    def test_the_preflight_tool_has_the_flags_the_doc_uses(self):
        pf = read("tools", "quant_preflight.py")
        for flag in ("--selftest", "--arms", "--model"):
            with self.subTest(flag=flag):
                self.assertIn(flag, pf)

    def test_weight_bytes_has_the_flags_the_doc_and_the_compare_step_use(self):
        wb = read("bench", "weight_bytes.py")
        for flag in ("--dry", "--compare", "--conc"):
            with self.subTest(flag=flag):
                self.assertIn(flag, wb)

    def test_longwave_honours_the_warm_up_convention_the_doc_cites(self):
        lw = read("bench", "longwave.py")
        self.assertIn("-W1", lw)
        self.assertTrue(re.search(r"warm[-_ ]?up", lw, re.I), "the doc tells the reader to treat wave 1 as "
                                                              "warm-up; the script has to say so too")

    def test_the_receipt_directory_the_doc_points_at_is_the_one_the_script_writes(self):
        self.assertRegex(self.ab, r"quant-ab-\$?\{?LABEL", "the doc cites quant-ab-<label>-<ts>/")
        self.assertIn("index.json", self.ab)

    def test_the_rollback_claim_is_true(self):
        """R9K_DENSE_MXFP4 is opt-in: production must be untouched by default, or the doc's stop-and-restore
        paragraph is a lie."""
        init = read("r9700_vllm", "__init__.py")
        self.assertIn("R9K_DENSE_MXFP4", init)
        for path in ("serve/native.sh", "serve/27b.sh", "serve/serve.sh"):
            with self.subTest(path=path):
                self.assertNotIn("R9K_DENSE_MXFP4=1", read(path),
                                 "a launcher turns 4-bit dense on by default; it is supposed to be opt-in")


class TheArithmeticTheWindowTests(unittest.TestCase):
    """The doc quotes three numbers; the tool that produces them must print the same three."""

    def test_dry_arithmetic_matches_the_doc(self):
        """weight_bytes.py --dry reproduces 3.406 / 1.497 GiB and 78.0 %. The pre-flight's selftest proves the
        same shape of arithmetic from a synthetic config; this proves the measuring tool's own figures."""
        env = {"MODEL_DIR": "/tmp/no-such-pack"}          # no pack here: --dry falls back to a synthetic config
        base = sh("bench/weight_bytes.py", "--dry", env=env)
        self.assertEqual(base.returncode, 0, (base.stdout + base.stderr)[-400:])
        out = base.stdout
        for n in ("3.406", "78.0"):
            with self.subTest(arm="base", number=n):
                self.assertIn(n, out, "the doc cites a number the base arm's tool does not print")
        dense = sh("bench/weight_bytes.py", "--dry", env={**env, "R9K_DENSE_MXFP4": "1"})
        self.assertEqual(dense.returncode, 0, (dense.stdout + dense.stderr)[-400:])
        with self.subTest(arm="dense", number="1.497"):
            self.assertIn("1.497", dense.stdout, "the 2.27x reduction the window exists to test must be printed")
        with self.subTest(arm="dense"):
            self.assertIn("dense_4bit=True", dense.stdout)
        # 2.27x and not 4x: MXFP4 is 0.53125 B/weight, so the ratio is a division, not a hope
        with self.subTest(ratio="2.27x not 4x"):
            self.assertAlmostEqual(3.406 / 1.497, 2.275, delta=0.01)

    def test_mxfp4_bytes_per_weight_is_the_number_the_reduction_rests_on(self):
        ct = read("r9700_vllm", "quant", "ct.py")
        self.assertTrue(re.search(r"0\.5312|1/32|e8m0|group scale", ct + read("r9700_vllm", "dense.py")),
                        "2.27x rather than 4x comes from MXFP4 being 0.53125 B/weight; nothing states it")


class ReceiptsAreAttributable(unittest.TestCase):
    def test_index_json_carries_build_attribution(self):
        ab = read("bench", "quant_ab.sh")
        # the receipt is written by echo inside a shell brace group, so its quotes are escaped in the source:
        # a literal '"git"' is not what the file contains, and the check would pass on a receipt with no owner
        for field in (r'\"plugin_version\"', r'\"git\"', r'\"arms\"', r'\"arm_env\"'):
            with self.subTest(field=field):
                self.assertIn(field, ab, "a receipt without attribution cannot be traced to a build")

    def test_a_receipt_written_by_a_dry_run_is_well_formed(self):
        """Run the script end to end against nothing and require parseable JSON -- a receipt format that only
        works when measurements succeed is a format nobody can diff."""
        tmp = tempfile.mkdtemp(prefix="r9k-quant-ab-")
        out = os.path.join(tmp, "receipt")
        r = sh("bench/quant_ab.sh", "selftest", interp="bash", env={
            "DRY": "1", "MODEL_DIR": "/tmp/does-not-exist", "OUT": out, "BASE": "http://127.0.0.1:1",
        }, timeout=180)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-600:])
        # DRY prints the receipt instead of writing it, so what is checked here is the generator itself: a
        # receipt format that is only exercised when measurements succeed has never been seen to fail.
        blob = r.stdout.split("--- what index.json would contain ---", 1)
        self.assertEqual(len(blob), 2, "DRY must print the receipt a real run would write")
        body = blob[1]
        data = json.loads(body[: body.rindex("}") + 1])
        for key in ("label", "ts", "base", "arm_env", "arms", "plugin_version", "git", "sidecars"):
            with self.subTest(key=key):
                self.assertIn(key, data)
        self.assertIn("residents", data["sidecars"])


class TheDrafterIsASingleHead(unittest.TestCase):
    """Upstream moved Qwen4's MTP weights on 2026-12-07; a window that spans the change measures two boxes.

    notes/quant-ab-window.md's four numbers are read against acceptance, and acceptance is a property of the
    drafter's weights. The pack on the box is rev 849378c8 and upstream HEAD is e45bb95 "Update MTP weights
    (1207)", so the note has to say which head a number was taken on -- or the A/B compares a quantisation
    change against a checkpoint change and cannot tell them apart afterwards.
    """

    def setUp(self):
        self.doc = read("notes", "quant-ab-window.md")
        self.note_path = os.path.join(ROOT, "notes", "qwen4-mtp-head-2026-12-07.md")
        self.note = read("notes", "qwen4-mtp-head-2026-12-07.md")

    def test_the_note_exists_and_names_both_revisions(self):
        self.assertTrue(os.path.exists(self.note_path))
        self.assertIn("e45bb95", self.note, "the upstream commit that moved the drafter")
        self.assertIn("849378c8", self.note, "the rev this repo's published numbers were taken on")
        self.assertIn("2026-12-07", self.note)

    def test_it_carries_the_measurement_it_is_acting_on(self):
        """A note that quotes a table without the table is a note nobody can check."""
        for fig in ("0.49", "0.68", "2.51", "3.07", "220.8"):
            self.assertIn(fig, self.note, f"the upstream acceptance figure {fig} is missing")

    def test_it_refuses_to_equate_two_different_meters(self):
        """mean accepted length (llama.cpp) and accepted tok/step (vLLM) sit close and are not the same thing."""
        low = self.note.lower()
        self.assertIn("not our", self.note)
        self.assertIn("different meters", low)

    def test_the_runbook_asks_before_it_measures(self):
        self.assertIn("step -1", self.doc, "the window no longer checks the head first")
        self.assertIn("qwen4-mtp-head-2026-12-07.md", self.doc)
        self.assertIn("not the same box", self.doc, "no comparison rule for a head that changes mid-window")

    def test_the_runbook_prices_the_step(self):
        """Every row of its cost table is a row this window can afford; an unpriced step is a step that gets skipped."""
        self.assertIn("MTP head check", self.doc)
        self.assertRegex(self.doc, r"MTP head check.*~5 min", "the new step has no cost row")

    def test_a_head_change_is_listed_as_a_failure_mode(self):
        """It will look like the arm working. It is the checkpoint moving."""
        i = self.doc.index("## 3. Failure modes")
        j = self.doc.index("## 4.", i)
        self.assertIn("MTP head", self.doc[i:j])

    def test_the_note_does_not_claim_a_measurement_it_has_not_taken(self):
        low = self.note.lower()
        self.assertIn("has not been grafted", low)
        self.assertIn("not a measurement", low)


class TheDenseArmOwesTheCell(unittest.TestCase):
    """notes/quant-ab-window.md §4b: base has the 4x256k receipt, dense does not, and the gap is one command."""

    def setUp(self):
        self.doc = read("notes", "quant-ab-window.md")
        self.lw = read("bench", "longwave.py")
        self.ab = read("bench", "quant_ab.sh")
        i = self.doc.index("### 4b.")
        self.sec = self.doc[i:i + self.doc.index("**Number 2 is still missing.**", i)]

    def test_the_command_names_every_knob_it_sets(self):
        for knob in ("R9K_DENSE_MXFP4", "LW_COMPARE"):
            self.assertIn(knob, self.sec)
            self.assertIn(knob, self.ab, f"{knob} is run with but no script reads it")
        self.assertIn("quant_ab.sh dense LONGWAVE=1", self.sec)

    def test_the_presets_it_runs_with_are_the_ones_the_receipt_it_names_carries(self):
        """The hole in the knob-existence check above: §4b never set LW_PRESETS, so it inherited a default, and the
        default's deep preset matched nothing in the receipt named beside it. --compare pairs on (preset, wave),
        so the table came back entirely "this run only" / "the receipt only" -- two regimes side by side, 30 minutes
        of window, and no failure anywhere to say so. Measured 2026-12-11 against the receipt on disk:

            bench/results/longwave-base-20261208/longwave-256k.json  presets=['4x260864']
            default LW_PRESETS                                      8x131072,4x262144

        "4x262144" != "4x260864" as strings, and the receipt is uncommitted, so the pair is checked here against the
        preset the runbook NAMES, not against a file that may only exist on the box that measured it.
        """
        # \S+ cannot be used for the value: the line ends "4x260864 \", so a greedy \S+ stops at the space and
        # the backslash it wants is one character later. Lazy value, whitespace before the continuation.
        run = re.search(r"LW_PRESETS=(\S+?)\s*\\\nLW_COMPARE=", self.sec)
        self.assertIsNotNone(run, "§4b sets LW_PRESETS beside LW_COMPARE, or the default decides the pairing")
        named = run.group(1)
        self.assertIn("longwave-base-20261208/longwave-256k.json", self.sec)
        receipt = os.path.join(ROOT, "bench", "results", "longwave-base-20261208", "longwave-256k.json")
        if os.path.exists(receipt):
            with open(receipt, encoding="utf-8") as f:
                have = {r.get("preset") for r in json.load(f).get("rows", [])}
            self.assertIn(named, have, f"the receipt carries {sorted(have)}; --compare would pair nothing")
        else:
            self.assertIn("box-local", self.sec,
                          "the receipt is not on this box, so §4b must say so -- LW_COMPARE points at a path that "
                          "does not exist after a clone")

    def test_the_deep_preset_fits_the_window_the_tree_launches(self):
        """260864 is not a round number because it is not a guess: WINDOW - MAXOUT - HEADROOM. The window is a fact
        of the tree (serve/native.sh's MAXLEN default, which is the checkpoint's max_position_embeddings), not of the
        box, so this check runs anywhere. Put 4x262144 back and longwave refuses the run before it sends anything.
        """
        native = read("serve", "native.sh")
        # Anchored at line start on purpose: native.sh's CTX case arms set MAXLEN to 32768 / 262144 / 1048576 and an
        # unanchored search found the 32k arm first -- a check that reads the wrong line and still passes is worse
        # than none. The unconditional default below them is what a bare launch gets.
        window = int(re.search(r"(?m)^:\s*\$\{MAXLEN:=([0-9]+)\}", native).group(1))
        self.assertEqual(window, 262144, "the window moved; re-derive the presets and the receipts' names")
        maxout = int(re.search(r"LW_MAXOUT:-(\d+)", self.ab).group(1))
        headroom = int(re.search(r'LW_HEADROOM",\s*(\d+)', read("bench", "longwave.py")).group(1))
        presets = re.search(r"LW_PRESETS=\$\{LW_PRESETS:-([^}]+)\}", self.ab).group(1)
        for spec in presets.split(","):
            conc, depth = (int(x) for x in spec.split("x"))
            with self.subTest(preset=spec):
                self.assertGreater(conc, 0)
                self.assertLessEqual(depth + maxout + headroom, window,
                                     f"{spec} needs {depth}+{maxout}+{headroom} = {depth + maxout + headroom} "
                                     f"of {window}; longwave refuses it before sending")
        # and the number the receipts and the runbook quote is the fit, not a rounder-looking neighbour of it
        self.assertIn(f"{window - maxout - headroom}", self.sec, "§4b should show the arithmetic it quotes")

    def test_the_receipt_it_compares_against_is_the_one_it_names(self):
        """A --compare path nobody produced is a flag that exits nonzero 10 minutes into a window."""
        self.assertIn("longwave-base-20261208/longwave-256k.json", self.sec)
        self.assertIn("longwave-base-20261208", self.doc, "the base receipt is cited in §4 as well")

    def test_the_compare_flag_exists_and_is_wired_from_the_arm(self):
        self.assertIn("--compare", self.lw)
        self.assertIn("LW_COMPARE", self.ab)
        self.assertRegex(self.ab, r"longwave\.py.*LW_COMPARE|LW_COMPARE.*--compare",
                         "the arm's longwave call must pass it through")

    def test_it_refuses_to_compare_two_regimes_quietly(self):
        """e44ceec was 334k of words in a 262k window; a delta across a window change is not an arm difference."""
        # "different regimes" is a SENTENCE, not a token: the warning is an f-string split across two lines, so the
        # contiguous phrase never appears in the source. Assert what the script must contain to print it.
        for needle in ("window differs", "max_tokens differs", "regimes, not a before and after"):
            self.assertIn(needle, self.lw, f"longwave.py will not say: {needle}")

    def test_it_names_a_receipt_whose_waves_lost_workers(self):
        """A 4-worker wave that ran 3 has an aggregate for a box that was never there."""
        self.assertIn("failed request", self.lw)

    def test_a_missing_wave_pair_falls_back_instead_of_going_silent(self):
        """Two runs need not take the same number of waves; the fallback has to say it did fall back."""
        self.assertIn("latest", self.lw)
        self.assertIn("wave_label", self.lw)
        self.assertIn("one arm lost this wave", self.lw)

    def test_the_runbook_prices_the_step(self):
        self.assertIn("dense + LONGWAVE=1", self.doc)
        # [^|] would be wrong here: the cost sits in the NEXT column of the row it prices.
        self.assertRegex(self.doc, r"dense \+ LONGWAVE=1.{0,60}\+10 min",
                         "no cost row for the step it schedules")

    def test_it_states_what_settles_the_question(self):
        """A measurement with no verdict attached is a number waiting to be re-litigated."""
        self.assertIn("max-num-batched-tokens", self.sec)
        self.assertIn("memory", self.sec, "the two ways the cell can come out must both be named")

    def test_the_bound_that_says_what_the_cell_can_see_is_derived_not_transcribed(self):
        """§4b now carries a bound: in the 4x256k regime the wall is prefill, so a step's weight read is amortised
        over 8192 tokens and dense's saving is worth ~0.1% of it -- 7.5x to 30x under the 3% threshold the section
        sets. Every input to that bound lives in git except the receipt, so the bound is recomputed here rather than
        believed: the receipt supplies the prefill rate, serve/native.sh supplies NBT, tools/quant_preflight.py
        supplies the bytes-per-step split and the 4x640 GB/s spec. When the receipt is not on this box the claim in
        the note still has to name its own numbers, because that is the only copy left.
        """
        receipt = os.path.join(ROOT, "bench", "results", "longwave-base-20261208", "longwave-256k.json")
        rows = []
        if os.path.exists(receipt):
            with open(receipt, encoding="utf-8") as f:
                rows = [r for r in json.load(f).get("rows", []) if r.get("wave") == 2 and "ptok" in r]
        self.assertTrue(rows, "no wave-2 rows; the bound cannot be recomputed on this box")
        wall = max(r["wall_s"] for r in rows)
        rate = sum(r["ptok"] for r in rows) / wall                # box-wide prefill tokens per second
        # The rate the NOTE quotes is the thing checked, not a literal in this file: a bound whose prose says a
        # number the receipt does not produce is a transcription with arithmetic attached. Parsed out of §4b and
        # compared, so a mis-copied digit fails here rather than in somebody's next reading.
        quoted = re.search(r"\*\*([0-9,]+) tok/s box-wide\*\*", self.sec)
        self.assertIsNotNone(quoted, "§4b should state the box-wide prefill rate it derived the bound from")
        q = float(quoted.group(1).replace(",", ""))
        self.assertAlmostEqual(rate, q, delta=max(1.0, q * 0.005), msg=f"the receipt says {rate:.0f} tok/s, §4b says {q:,.0f}")

        native = read("serve", "native.sh")
        # Anchored on the ASSIGNMENT NAME, the second time this exact trap has been sprung here (the MAXLEN check
        # above caught native.sh's `32k)` case arm first): an unanchored search for the TP4 pattern finds NSEQ's line
        # 405 and reads 32. `NBT:=` is on the line, so it is the needle.
        nbt = int(re.search(r"\$\{NBT:=[^\n]*?echo ([0-9]+)", native).group(1))
        self.assertEqual(nbt, 8192, "NBT moved; the bound and serve/native.sh:68's note both change")
        steps_s = rate / nbt

        pf = read("tools", "quant_preflight.py")
        gib = 1024 ** 3
        # per_step and dense_share are literals in the selftest's want dict (the note's own anchor); the dense bytes
        # are COMPUTED from DENSE_PARAMS x a width, so they are parsed from the constants and cross-checked against
        # that anchor rather than scraped as numbers that only exist after the tool runs.
        params = float(re.search(r"(?m)^DENSE_PARAMS = ([0-9.e+-]+)", pf).group(1))
        w16 = float(re.search(r"dense_bf16 = DENSE_PARAMS \* ([0-9.]+)", pf).group(1))
        w4 = float(re.search(r"dense_4 = DENSE_PARAMS \* ([0-9.]+)", pf).group(1))
        per_step = float(re.search(r'"per_step_weight_bytes_GiB": ([0-9.]+)', pf).group(1)) * gib
        want_share = float(re.search(r'"dense_share_of_weight_traffic": ([0-9.]+)', pf).group(1))
        tbs = float(re.search(r"BANDWIDTH_TBS = ([0-9.]+)", pf).group(1)) * 1e12
        dense_bf16, dense_4 = params * w16, params * w4
        self.assertAlmostEqual(dense_bf16 / gib, 2.81, delta=0.02, msg="the dense share moved; §4b's 2.81/0.75 pair is stale")
        self.assertAlmostEqual(dense_bf16 / per_step, want_share, delta=0.002,
                               msg="DENSE_PARAMS and the selftest's anchor disagree")

        share = per_step * steps_s / tbs                          # what the weight stream occupies, box-wide
        saving = (dense_bf16 - dense_4) * steps_s / tbs           # what taking dense to 4 bit could return
        self.assertLess(share, 0.01, f"weight traffic is {share:.3%} of spec bandwidth, not a rounding error")
        self.assertLess(saving, 0.005, f"dense's saving is bounded at {saving:.3%}")
        self.assertLess(saving * 4, 0.005, "even read as per-CARD bytes it stays under half a percent")
        self.assertAlmostEqual(saving, 0.0010, delta=0.0002, msg=f"§4b says 0.10%; the inputs give {saving:.3%}")
        # steps/s and the step's length are quoted in §4b and are pure arithmetic on rate/NBT, so they are checked as
        # such: a mis-copied 1.156 is a mis-copied number with a unit attached, and "0.865 s" is the same claim again
        # in seconds. Both are derived here rather than listed as strings to find.
        for needle in (f"{steps_s:.3f}", f"{1 / steps_s:.3f} s"):
            self.assertIn(needle, self.sec, f"§4b quotes steps/s and the step length; it should say {needle}")
        # Counted, not merely found: the table quotes steps/s three times (the ratio, and twice inside the two
        # products), and rewriting ONE of them still leaves the needle present -- measured, 1.156 -> 1.566 in the
        # first place and the check stayed green. One wrong copy of a number is a wrong number.
        self.assertGreaterEqual(self.sec.count(f"{steps_s:.3f}"), 3,
                                "every copy of steps/s in §4b should be the derived one")
        for needle in (f"{q:,.0f} tok/s", "0.17%", "0.10%", "0.40%", "3%"):
            self.assertIn(needle, self.sec, f"§4b should carry the bound it claims, as {needle}")
        self.assertRegex(self.sec, r"function of `NBT`",
                         "the bound depends on NBT; a bound quoted as a law is a bound waiting to be misread")

    def test_the_sensitivity_is_the_same_arithmetic_not_a_second_guess(self):
        """share goes as rate/NBT, so §4b's "at NBT=512 it would be 1.6-6.4%" has to BE 0.10% and 0.40% scaled by
        8192/512 = 16x, rather than a second pair of numbers someone re-typed."""
        ratio = 8192 / 512
        self.assertIn(f"{0.10 * ratio:.1f}-{0.40 * ratio:.1f}%", self.sec)


if __name__ == "__main__":
    unittest.main(verbosity=2)