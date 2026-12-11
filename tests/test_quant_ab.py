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


class TheInstancesKnob(unittest.TestCase):
    """"Run four independent instances instead of one TP4 serve" is a host-RAM question before it is a GPU one, and
    gate 3 of the quant pre-flight is where it is answered: INSTANCES=N charges N pinned PLE tables against
    MemAvailable. Measured on this box (93.85 GiB total, MemAvailable 15.4-16.0 with production up, table 19.07 fp8 /
    10.13 MXFP4): one table is today's engine, four need 76.29 fp8 / 40.53 MXFP4, and the headroom is 0.83 tables.
    The arithmetic is dp_host_plan's (tests/test_plebudget.py pins that side); what is checked here is that the gate
    ASKS it with sharing off and says the number out loud, because "one table shared per node" is what the default
    would have reported for four engines -- one table, and a gate that passes.
    """

    def setUp(self):
        self.pf = read("tools", "quant_preflight.py")

    def gate(self, **env):
        r = sh("tools/quant_preflight.py", "--selftest", interp=sys.executable, env=env)
        line = next((ln for ln in r.stdout.splitlines() if "host_ram" in ln), "")
        self.assertTrue(line, f"the selftest printed no host_ram gate; rc={r.returncode}\n{r.stdout[-400:]}")
        return line

    def test_the_knob_is_documented_where_someone_looking_will_find_it(self):
        self.assertIn("INSTANCES=N", self.pf)
        self.assertIn("per-card replicas, not DP replicas of one engine", self.pf,
                      "the difference between N engines and N DP ranks is the whole meaning of the knob")

    def test_n_engines_are_charged_n_tables_not_one_shared_table(self):
        line = self.gate(INSTANCES="4")
        self.assertIn("INSTANCES=4", line)
        self.assertIn("76.29 GiB fp8", line, "4 x 19.07 must be printed; the synthetic config's table is fixed")
        self.assertIn("40.53 GiB MXFP4", line, "and the escape hatch's price beside it")
        self.assertIn("one table per DP replica", line,
                      "dp_host_plan's own vocabulary for one-table-per-engine; if it says shared-per-node the gate "
                      "asked with sharing on")

    def test_the_default_is_todays_shape(self):
        line = self.gate()
        self.assertIn("INSTANCES=1", line)
        self.assertIn("19.07 GiB fp8 / 10.13 GiB MXFP4", line)

    def test_headroom_is_reported_in_tables_so_the_number_is_comparable(self):
        """0.83 tables says "not even one more engine" without anyone doing the division, and it moves with the box
        rather than being a constant someone typed. Read at INSTANCES=4 as well: headroom is a property of the free
        RAM and the table, NOT of n -- dividing it by n would answer a different question ("how many times this many
        engines fit") under the same word."""
        with open("/proc/meminfo") as f:
            mem = dict(ln.split(":")[:2] for ln in f)
        table = 10_000_000 * 2048                                  # bytes, from the selftest's own synthetic config
        avail_bytes = int(mem["MemAvailable"].split()[0]) * 1024    # meminfo is in kB, not KiB-squared of itself
        want = avail_bytes / table
        for env in ({}, {"INSTANCES": "4"}):
            line = self.gate(**env)
            got = float(line.split("headroom is")[1].split("tables")[0].strip())
            self.assertAlmostEqual(got, want, delta=0.05,
                                   msg=f"{env}: headroom should be free/table, not free/(n x table)")

    def test_the_rule_holds_at_its_boundary_and_not_only_where_this_box_lives(self):
        """The verdict's own arithmetic, at the box this box cannot reach: a box with between one and four tables free.
        On this box both INSTANCES=1 and INSTANCES=4 read BAD (15.9 vs 19.07 and 76.29), so a comparison of the gate's
        output against the arithmetic proves nothing here -- the multiplication has to have a boundary it can fail at."""
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import importlib
        qf = importlib.import_module("quant_preflight")
        tbl = int(19.07 * 1024 ** 3)
        cases = [(0, 1), (int(19 * 1024 ** 3), 1), (tbl + 1, 1), (tbl * 2, 4), (tbl * 4, 4), (tbl * 4 + 1, 4)]
        for avail, n in cases:
            with self.subTest(avail_GiB=round(avail / 1024 ** 3, 2), n=n):
                self.assertEqual(qf.host_ram_holds(avail, tbl, n), avail >= tbl * n)
        self.assertTrue(qf.host_ram_holds(0, 0, 4), "a checkpoint with no PLE table holds anything")
        self.assertFalse(qf.host_ram_holds(tbl * 3, tbl, 4), "three tables free, four asked for: BAD")
        self.assertTrue(qf.host_ram_holds(tbl * 4, tbl, 4), "four tables free, four asked for: ok")

    def test_the_verdict_is_the_box_s_not_a_constant(self):
        """OK when the tables fit, BAD when they do not -- recomputed, so this check follows a bigger box instead of
        pinning today's BAD. On this box four engines are BAD at 15.9 GiB available; that is the finding, not a rule."""
        with open("/proc/meminfo") as f:
            mem = dict(ln.split(":")[:2] for ln in f)
        avail = int(mem["MemAvailable"].split()[0]) * 1024          # kB -> bytes
        table = 10_000_000 * 2048
        line = self.gate(INSTANCES="4")
        self.assertEqual(line.startswith("[ok ]"), avail >= 4 * table,
                         f"avail {avail / 1024 ** 3:.1f} GiB vs 4 tables {4 * table / 1024 ** 3:.2f} GiB")


class TheFp8ResiduesSection(unittest.TestCase):
    """notes/qwen4-35b-a3b.md's "Where fp8 actually remains" is a SUMMARY, and a summary is the thing most likely to
    drift: three fp8 residues (the dense trunk, the KV cache, the PLE table), each with a reason, and two tables of
    bytes whose shares invert between capacity and traffic. So the tables are recomputed here, the knobs it names are
    checked against the tree, and every measured figure it leans on has to exist somewhere ELSE in the repo -- a
    summary whose number is only in the summary is a number with no source.
    """

    def setUp(self):
        self.note = read("notes", "qwen4-35b-a3b.md")
        i = self.note.index("## Where fp8 actually remains")
        self.sec = self.note[i:self.note.index("## Effect, not bits", i)]
        self.pf = read("tools", "quant_preflight.py")

    def test_the_two_byte_tables_are_recomputed_not_quoted(self):
        """Capacity and traffic split the same model in opposite directions -- experts are 83.0% of resident bytes and
        13.3% of a step's traffic, because only top-8 of 256 are read. Both tables come from the same constants, and
        the pair is cross-checked against the selftest's own anchors (3.53 GiB a step, dense 79.6%) so the literals
        below are the tool's arithmetic and not a second opinion."""
        params = float(re.search(r"(?m)^DENSE_PARAMS = ([0-9.e+-]+)", self.pf).group(1))
        head = float(re.search(r"(?m)^HEAD_PARAMS = ([0-9.e+-]+)", self.pf).group(1))
        gib = 1024 ** 3
        res = {"experts": 40 * 256 * 3 * 2048 * 512 * 0.5, "trunk": params * 2, "head": head * 0.53125}
        step = {"experts": 40 * 8 * 3 * 2048 * 512 * 0.5, "trunk": params * 2, "head": head * 0.53125}
        rt, st = sum(res.values()), sum(step.values())
        self.assertAlmostEqual(st / gib, 3.53, delta=0.01, msg="the tool's own anchor moved")
        self.assertAlmostEqual(res["trunk"] / st, 0.796, delta=0.002, msg="...and the other one")
        # Counted, not found -- the same trap as §4b's steps/s: the headline shares are quoted twice each (once in the
        # table, once in prose or the capacity list), so rewriting ONE copy of "83.0%" left every check green. Measured
        # 2026-12-11: mutating the first occurrence and seeing nothing fail is what this count is for.
        expect = {f"{res['experts'] / 1e9:.2f} GB": 2, f"{res['experts'] / rt:.1%}": 2, f"{rt / 1e9:.2f} GB": 1,
                  f"{res['trunk'] / 1e9:.2f} GB": 1, f"{res['head'] / 1e9:.2f} GB": 1,
                  f"{step['trunk'] / gib:.2f}": 1, f"{step['experts'] / gib:.2f}": 1, f"{step['head'] / gib:.2f}": 1,
                  f"{step['trunk'] / st:.1%}": 2}
        for needle, times in expect.items():
            with self.subTest(needle=needle):
                self.assertGreaterEqual(self.sec.count(needle), times,
                                        f"where fp8 quotes {needle!r} {times}x; it now quotes it "
                                        f"{self.sec.count(needle)}x")

    def test_every_knob_the_section_names_exists_somewhere_in_the_tree(self):
        """The knob block was read off the live process; a knob that exists nowhere but that note is a typo."""
        tree = self.sec + read("serve", "native.sh") + read("bench", "quant_ab.sh")
        named = set(re.findall(r"R9K_[A-Z0-9_]+", self.sec))
        self.assertGreaterEqual(len(named), 10, "the section should name the production residues, not a sample")
        for knob in sorted(named):
            with self.subTest(knob=knob):
                hits = [p for p in ("serve/native.sh", "r9700_vllm/dense.py", "tools/quant_preflight.py",
                                    "bench/quant_ab.sh", "r9700_vllm/__init__.py")
                        if knob in read(*p.split("/"))]
                self.assertTrue(hits, f"{knob} is named in the note and lives in no source file")

    def test_the_measured_figures_it_leans_on_have_a_home_other_than_the_summary(self):
        """Each of these is quoted in the section and measured elsewhere. If one is edited here and not there, the
        section is now the only record and nobody will know which of the two is right."""
        elsewhere = {
            "the AOT cache collision": ("serve/native.sh", "0ffa2afb"),
            "the crash it causes": ("serve/native.sh", "assert_size_stride(arg9_1, (3072, 2048)"),
            "the QAT claim": ("notes/qwen4-35b-a3b.md", "about 3.6x smaller than BF16 K/V"),
            "the allocation-only pool": ("notes/qwen4-35b-a3b.md", "2,509,549"),
            "the falsified block size": ("notes/qwen4-35b-a3b.md", "1056 for *both* dtypes"),
            "Octave's bytes": ("notes/qwen4-35b-a3b.md", "196 B at 3.06 b/value"),
            "our nvfp4 per K+V token": ("notes/qwen4-35b-a3b.md", "288 B per K+V token"),
            "the prefill bound": ("notes/quant-ab-window.md", "0.17% of the 2.56 TB/s"),
            "the instances gate": ("notes/percard-plan.md", "76.29 GiB fp8"),
            "the dense arm's speed": ("notes/quant-ab-window.md", "1572 vs 1523"),
            "the dense arm's quality": ("notes/quant-ab-window.md", "94.00% (188)"),
        }
        for what, (path, needle) in elsewhere.items():
            with self.subTest(what=what):
                self.assertIn(needle, read(path), f"{what}: {needle!r} is not in {path}")

    def test_the_summary_agrees_with_its_sources_where_it_repeats_them(self):
        """The check above proves each figure has a home; this one proves the summary did not RE-state it differently.
        Same string, in the section and in its source -- a figure that drifts by one digit in the summary is the
        failure mode a summary actually has, and "the source still says the right thing" does not catch it."""
        pairs = [("2,509,549", "notes/qwen4-35b-a3b.md"), ("+49.1%", "notes/qwen4-35b-a3b.md"),
                 ("196 B at 3.06 b/value", "notes/qwen4-35b-a3b.md"), ("288 B", "notes/qwen4-35b-a3b.md"),
                 ("1.491", "notes/qwen4-35b-a3b.md"), ("1056", "notes/qwen4-35b-a3b.md"),
                 ("about 3.6x smaller than BF16 K/V", "notes/qwen4-35b-a3b.md"),
                 ("0.17%", "notes/quant-ab-window.md"), ("1572 vs 1523", "notes/quant-ab-window.md"),
                 ("76.29 GiB fp8", "notes/percard-plan.md"), ("0ffa2afb", "serve/native.sh"),
                 ("assert_size_stride(arg9_1, (3072, 2048)", "serve/native.sh")]
        for needle, path in pairs:
            with self.subTest(needle=needle):
                self.assertIn(needle, self.sec, "the summary should carry the figure, not just point at it")
                self.assertIn(needle, read(path), f"...and so should {path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)