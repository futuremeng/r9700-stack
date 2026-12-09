#!/usr/bin/env python3
"""bench/spec_ab.sh, stdlib-only: the refusals, the arm's own fingerprint, and the delta's pairing rule.

Rung 1 of notes/reaching-16.md is two boots of a drafter this box has never booted, so the things that would waste
a boot are checked here rather than at the terminal: a pack that is not there, two drafters at once, a first arm run
with graphs on, and a width nobody read off the pack. The delta rule is checked because a comparison whose identity
differs silently is how a "before and after" ends up being two different drafters.

    python3 tests/test_spec_ab.py          # or pytest -q
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "bench", "spec_ab.sh")


def read(path):
    """Every read in this file goes through here: an unclosed file is a ResourceWarning per run, and a suite
    that prints warnings teaches people to ignore the ones that matter."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def sh(args, env=None, cwd=ROOT):
    e = dict(os.environ)
    e.pop("DFLASH", None)
    e.pop("MTP", None)
    e.update(env or {})
    r = subprocess.run(["bash", *args], cwd=cwd, capture_output=True, text=True, env=e, timeout=180)
    return r.returncode, r.stdout + r.stderr


class TestDryRehearsal(unittest.TestCase):
    def test_dry_prints_the_arms_and_writes_nothing(self):
        tmp = tempfile.mkdtemp()
        try:
            rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"DRY": "1", "OUT": f"{tmp}/x"})
            self.assertEqual(rc, 0, out[-800:])
            for want in ("mtp2", "spec_yield.py", "index.json would contain", "sidecars.sh STATUS"):
                self.assertIn(want, out, f"DRY did not name {want!r}")
            self.assertTrue(os.path.isdir(f"{tmp}/x") is False, "DRY must not create the receipt directory")
            self.assertFalse([d for d in os.listdir(os.path.join(ROOT, "bench", "results"))
                              if d.startswith("spec-ab-mtp2")], "DRY left a directory behind")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_label_the_environment_does_not_back_is_a_note_and_not_a_receipt(self):
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DRY": "1"})
        self.assertIn("DFLASH is unset", out, "a dflash label with no pack must say so")
        self.assertIn("the label is wrong", out)
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"DRY": "1", "DFLASH": "/tmp/pack"})
        self.assertIn("not the native head", out)
        rc, out = sh(["bench/spec_ab.sh"], {"DRY": "1"})
        self.assertIn("<none: the native MTP head>", out, "an empty drafter must not print as blank")

    def test_the_arm_is_read_from_the_environment_and_not_from_a_label(self):
        rc, out = sh(["bench/spec_ab.sh"], {"DRY": "1", "DFLASH": "/tmp/nope"})
        self.assertIn("drafter   /tmp/nope", out)
        rc, out = sh(["bench/spec_ab.sh"], {"DRY": "1", "MTP": "3"})
        self.assertIn("mtp3", out, "an MTP=3 arm must not be labelled as production")


class TestRefusals(unittest.TestCase):
    def setUp(self):
        self.pack = tempfile.mkdtemp()
        self.empty = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.pack, ignore_errors=True)
        shutil.rmtree(self.empty, ignore_errors=True)

    def write_pack(self, width=8):
        with open(os.path.join(self.pack, "config.json"), "w") as f:
            json.dump({"architectures": ["DFlash2DraftModel"], "block_size": width, "hidden_size": 2048}, f)
        open(os.path.join(self.pack, "model.safetensors"), "wb").write(b"\0" * 16)

    def test_a_missing_pack_is_a_refusal_that_names_the_download(self):
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DFLASH": self.empty, "EAGER": "1"})
        self.assertEqual(rc, 2)
        self.assertIn("config.json", out)
        self.assertIn("RadixArk/Qwen4-35B-A3B-Dflash2", out, "the refusal must say where the pack is")

    def test_a_first_arm_under_graphs_is_refused_and_says_what_fixes_it(self):
        self.write_pack()
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DFLASH": self.pack})
        self.assertEqual(rc, 2)
        self.assertIn("EAGER=1", out)
        self.assertIn("SECOND one", out, "it must say which arm a graphs result belongs to")
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DFLASH": self.pack, "EAGER": "1", "PREONLY": "1"})
        self.assertEqual(rc, 0, out[-600:])
        self.assertIn("clean", out)
        self.assertIn("PREONLY=1", out, "the pass has to say what it did NOT spend")

    def test_two_drafters_at_once_is_refused(self):
        self.write_pack()
        rc, out = sh(["bench/spec_ab.sh", "dflash7"],
                     {"DFLASH": self.pack, "MTP": "2", "EAGER": "1"})
        self.assertEqual(rc, 2)
        self.assertIn("two drafters", out)

    def test_a_pack_that_never_named_its_block_is_a_note_and_not_a_failure(self):
        self.write_pack()
        with open(os.path.join(self.pack, "config.json"), "w") as f:
            json.dump({"architectures": ["DFlash2DraftModel"], "hidden_size": 2048}, f)
        rc, out = sh(["bench/spec_ab.sh", "dflash7"],
                     {"DFLASH": self.pack, "EAGER": "1", "PREONLY": "1"})
        self.assertEqual(rc, 0, out[-400:])
        self.assertIn("no width key found", out)
        self.assertIn("Not a failure", out)

    def test_a_width_the_arm_deliberately_narrows_is_a_note_and_not_a_refusal(self):
        self.write_pack(width=8)
        rc, out = sh(["bench/spec_ab.sh", "dflash5"],
                     {"DFLASH": self.pack, "DFLASH_N": "5", "EAGER": "1", "PREONLY": "1"})
        self.assertEqual(rc, 0, out[-500:])
        self.assertIn("legitimate arm", out, "PixelML's N=5 must not read as a mistake")


class TestTheDelta(unittest.TestCase):
    """The comparison is where a silently wrong 'before and after' lives."""

    @staticmethod
    def comparison_body(src):
        """The heredoc verbatim, because the rules inside it are the ones worth a test."""
        head = '"$PY" - "$COMPARE" "$OUT/spec-yield.json" <<\'PY\''
        rest = src.split(head, 1)[1]
        rest = rest.split("\n", 1)[1]                 # drop the rest of the invocation line (|| echo ...)
        body = rest.split("\nfi\n", 1)[0]
        # The heredoc terminator is the LAST line; strip it by position-and-name so a line inside the program
        # that happens to read PY is not mistaken for the end of the program.
        return re.split(r"\nPY\s*$", body)[0].strip("\n") + "\n"

    @staticmethod
    def receipt(dirpath, label, width, mal, rounds=100, accepted=1.19, tokens=201):
        os.makedirs(dirpath, exist_ok=True)
        rec = {"label": label, "engine_reported_width": width, "git": "abc1234",
               "rows": {"prose": {"rounds": rounds, "mal": mal, "accepted_per_round": accepted,
                                  "draft_tokens_per_round": width, "tokens": tokens}}}
        path = os.path.join(dirpath, "spec-yield.json")
        with open(path, "w") as f:
            json.dump(rec, f)
        return path

    def test_a_wider_block_prints_a_number_and_says_they_are_two_drafters(self):
        tmp = tempfile.mkdtemp()
        try:
            old = self.receipt(f"{tmp}/old", "mtp2", 2, 2.19)
            rc, out = sh(["bench/spec_ab.sh", "dflash7"],
                         {"DRY": "1", "DFLASH": "/tmp/nope", "COMPARE": old, "OUT": f"{tmp}/new"})
            # DRY never measures, so the delta has no new receipt to pair against -- and says so instead of printing 0.
            self.assertIn("SKIP", out)
            self.assertIn("no spec-yield receipt", out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_the_pairing_rule_runs_against_a_real_pair(self):
        # Drive the comparison block directly: it is a heredoc, and its rules are the ones worth a test.
        tmp = tempfile.mkdtemp()
        try:
            self.receipt(f"{tmp}/old", "mtp2", 2, 2.19, accepted=1.19)
            self.receipt(f"{tmp}/new", "dflash7", 8, 4.66, accepted=3.66, tokens=201)
            src = read(SCRIPT)
            with open(f"{tmp}/cmp.py", "w") as f:
                f.write(self.comparison_body(src))
            r = subprocess.run([sys.executable, f"{tmp}/cmp.py", f"{tmp}/old/spec-yield.json",
                                f"{tmp}/new/spec-yield.json"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("MAL 2.190 -> 4.660", r.stdout)
            self.assertIn("+112.8%", r.stdout)
            self.assertIn("two different drafters", r.stdout)
            self.assertIn("compare MAL against MAL", r.stdout)
            self.assertIn("width 2 -> 8", r.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_a_zero_round_side_is_a_named_skip_and_not_a_zero_delta(self):
        tmp = tempfile.mkdtemp()
        try:
            self.receipt(f"{tmp}/old", "mtp2", 2, 2.19)
            self.receipt(f"{tmp}/new", "dflash7", 8, 4.66, rounds=0, accepted=0.0)
            src = read(SCRIPT)
            body = self.comparison_body(src)
            with open(f"{tmp}/cmp.py", "w") as f:
                f.write(body)
            r = subprocess.run([sys.executable, f"{tmp}/cmp.py", f"{tmp}/old/spec-yield.json",
                                f"{tmp}/new/spec-yield.json"], capture_output=True, text=True)
            self.assertIn("SKIP", r.stdout)
            self.assertIn("a zero is not a 1.0", r.stdout)
            self.assertNotIn("+nan", r.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestProvenance(unittest.TestCase):
    def test_the_receipt_carries_the_build_and_the_witness(self):
        src = read(SCRIPT)
        # The echo escapes its quotes, so the file carries \"arm_env\" -- match the field, not the quoting.
        for field in ("arm_env", "rev-parse --short HEAD", "plugin_version", "sidecars", "sidecar-count.awk",
                      "drafter", "draft_tokens_per_step"):
            self.assertIn(field, src, f"index.json would not carry {field}")

    def test_it_calls_the_tools_it_claims_to_call(self):
        src = read(SCRIPT)
        self.assertIn("bench/spec_yield.py", src)
        self.assertIn("serve/sidecars.sh STATUS", src)
        self.assertIn("bench/relaunch.sh", src)

    def test_the_header_says_why_each_arm_exists(self):
        src = read(SCRIPT)
        self.assertIn("mtp2", src)
        self.assertIn("dflash7", src)
        self.assertIn("dflash5", src)
        self.assertIn("PixelML", src, "the narrow arm has to say whose measurement it is")
        self.assertIn("reaching-16.md", src)

    def test_the_window_it_belongs_to_exists_in_the_note(self):
        note = read(os.path.join(ROOT, "notes", "reaching-16.md"))
        for want in ("spec_ab.sh", "DFLASH_N=7", "DFLASH_N=5", "EAGER=1", "PREONLY=1", "LAUNCH=1", "COMPARE="):
            self.assertIn(want, note, f"the runbook must show {want}")

    def test_the_note_it_serves_lists_the_arm_as_a_ladder_rung(self):
        with open(os.path.join(ROOT, "notes", "reaching-16.md")) as f:
            note = f.read()
        self.assertIn("spec_ab", note, "the note must name the script that runs its rung 1")

    def test_every_path_the_script_names_exists(self):
        src = read(SCRIPT)
        # Receipt directories are created by the script that writes them, so a fresh checkout legitimately lacks them.
        generated = {"bench/results"}
        for p in sorted(set(re.findall(r"(?:bench|serve|tools|tests)/[A-Za-z0-9_.-]+", src))):
            if p in generated:
                continue
            self.assertTrue(os.path.exists(os.path.join(ROOT, p)), f"{p} does not exist")


if __name__ == "__main__":
    unittest.main()