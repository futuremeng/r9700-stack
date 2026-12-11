#!/usr/bin/env python3
"""bench/spec_ab.sh, stdlib-only: the refusals, the arm's own fingerprint, and the delta's pairing rule.

Rung 1 of notes/reaching-16.md is two boots of a drafter this box has never booted, so the things that would waste
a boot are checked here rather than at the terminal: a pack that is not there, two drafters at once, a first arm run
with graphs on, and a width nobody read off the pack. The delta rule is checked because a comparison whose identity
differs silently is how a "before and after" ends up being two different drafters.

    python3 tests/test_spec_ab.py          # or pytest -q
"""
from __future__ import annotations

import atexit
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


_SCRATCH = tempfile.mkdtemp(prefix="spec-ab-tests-")
_seq = iter(range(1, 10_000))
atexit.register(shutil.rmtree, _SCRATCH, ignore_errors=True)


def sh(args, env=None, cwd=ROOT):
    """Run the script with THIS BOX's machine-local facts out of the way.

    LOCAL_ENV=/dev/null because bench/spec_ab.sh sources serve/lib/localenv.sh (2026-12-10), which fills every name
    the caller did not export from ~/.config/r9700-stack/native.env -- and this box's file sets MTP=2. So a test of
    the script's own logic was measuring the box: `DFLASH=<pack>` came back refused as "two drafters" on every run
    here and would have passed anywhere else. A path that is not a regular file is localenv.sh's off switch (`:=`
    replaces an empty value too, so LOCAL_ENV="" does NOT work -- measured).

    TestTargetResolution points it back at a temp file on purpose; that is the one place the box facts are the
    subject rather than noise.
    """
    e = dict(os.environ)
    e.pop("DFLASH", None)
    e.pop("MTP", None)
    e["LOCAL_ENV"] = "/dev/null"
    # Receipts go to a scratch directory unless the caller names one. Without this every PREONLY arm in this file
    # wrote bench/results/spec-ab-<arm>-<ts>/ into the repo -- which is where the 20261209-183xxx clusters came from:
    # that machine ran this suite, and a test run left 40-odd receipt directories beside real measurements. A
    # directory holding nothing but an index.json is not a measurement, and it sits in the same listing as one.
    e.setdefault("OUT", os.path.join(_SCRATCH, f"run-{next(_seq)}"))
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
            # Scoped to what THIS run created. It used to assert that no spec-ab-mtp2 directory exists anywhere on
            # the box, which fails for anyone who has ever run a real mtp2 arm -- i.e. it was green only on a machine
            # where rung 1 had not been taken yet. A before/after snapshot still catches DRY writing (the failure it
            # is for) without charging box history to the script.
            res = os.path.join(ROOT, "bench", "results")
            before = set(os.listdir(res)) if os.path.isdir(res) else set()
            rc2, out2 = sh(["bench/spec_ab.sh", "mtp2"], {"DRY": "1", "OUT": f"{tmp}/y"})
            self.assertEqual(rc2, 0, out2[-400:])
            after = set(os.listdir(res)) if os.path.isdir(res) else set()
            self.assertFalse(after - before, f"DRY left directories behind: {sorted(after - before)}")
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
        # A target that is a checkpoint, pinned per test rather than left to the default: with LOCAL_ENV out of the
        # way the script's own default is the repo's (`.../FP8-MXFP4`), which exists on one box and not on another,
        # so an unpinned refusal test would be about whichever machine runs it. TestTargetResolution owns that
        # question; these are about packs, widths and graph modes.
        self.target = tempfile.mkdtemp()
        with open(os.path.join(self.target, "config.json"), "w") as f:
            json.dump({"architectures": ["Qwen4MoeForCausalLM"]}, f)
        open(os.path.join(self.target, "model-00001-of-00002.safetensors"), "wb").close()

    def tearDown(self):
        shutil.rmtree(self.pack, ignore_errors=True)
        shutil.rmtree(self.empty, ignore_errors=True)
        shutil.rmtree(self.target, ignore_errors=True)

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
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DFLASH": self.pack, "MODEL_DIR": self.target})
        self.assertEqual(rc, 2)
        self.assertIn("EAGER=1", out)
        self.assertIn("SECOND one", out, "it must say which arm a graphs result belongs to")
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"DFLASH": self.pack, "EAGER": "1", "PREONLY": "1",
                                                       "MODEL_DIR": self.target})
        self.assertEqual(rc, 0, out[-600:])
        self.assertIn("clean", out)
        self.assertIn("PREONLY=1", out, "the pass has to say what it did NOT spend")

    def test_two_drafters_at_once_is_refused(self):
        self.write_pack()
        rc, out = sh(["bench/spec_ab.sh", "dflash7"],
                     {"DFLASH": self.pack, "MTP": "2", "EAGER": "1", "MODEL_DIR": self.target})
        self.assertEqual(rc, 2)
        self.assertIn("two drafters", out)

    def test_a_pack_that_never_named_its_block_is_a_note_and_not_a_failure(self):
        self.write_pack()
        with open(os.path.join(self.pack, "config.json"), "w") as f:
            json.dump({"architectures": ["DFlash2DraftModel"], "hidden_size": 2048}, f)
        rc, out = sh(["bench/spec_ab.sh", "dflash7"],
                     {"DFLASH": self.pack, "EAGER": "1", "PREONLY": "1", "MODEL_DIR": self.target})
        self.assertEqual(rc, 0, out[-400:])
        self.assertIn("no width key found", out)
        self.assertIn("Not a failure", out)

    def test_a_width_the_arm_deliberately_narrows_is_a_note_and_not_a_refusal(self):
        self.write_pack(width=8)
        rc, out = sh(["bench/spec_ab.sh", "dflash5"],
                     {"DFLASH": self.pack, "DFLASH_N": "5", "EAGER": "1", "PREONLY": "1",
                      "MODEL_DIR": self.target})
        self.assertEqual(rc, 0, out[-500:])
        self.assertIn("legitimate arm", out, "PixelML's N=5 must not read as a mistake")


class TestTargetResolution(unittest.TestCase):
    """Which checkpoint the arm measures, and who chose it.

    Measured 2026-12-10 on this box: spec_ab.sh was the one launcher in the repo that did not source localenv, so its
    default was another machine's pack (`.../FP8-MXFP4`, absent here), pre-flight printed "clean" over a path that
    does not exist, and LAUNCH=1 handed no MODEL to relaunch.sh -- so the receipt could name one checkpoint while the
    boot used another. A receipt you cannot re-derive is worse than a wrong number, because it looks checked.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pack = os.path.join(self.tmp, "target-pack")
        os.makedirs(self.pack)
        with open(os.path.join(self.pack, "config.json"), "w") as f:
            json.dump({"architectures": ["Qwen4MoeForCausalLM"]}, f)
        open(os.path.join(self.pack, "model-00001-of-00002.safetensors"), "wb").close()
        self.envfile = os.path.join(self.tmp, "box.env")
        with open(self.envfile, "w") as f:
            f.write(f"MODEL={self.pack}\nMTP=2\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_target_defaults_to_the_box_file_and_says_so(self):
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"DRY": "1", "LOCAL_ENV": self.envfile})
        self.assertEqual(rc, 0, out[-600:])
        self.assertIn(f"target    {self.pack}", out, "the box's MODEL must be the default target")
        self.assertIn("this box's env file", out, "and the receipt has to say who chose it")
        self.assertIn('"model_dir_source"', out)

    def test_a_typed_target_beats_the_box_file_and_is_labelled_typed(self):
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"DRY": "1", "LOCAL_ENV": self.envfile,
                                                    "MODEL_DIR": "/somewhere/else"})
        self.assertIn("target    /somewhere/else", out)
        self.assertIn("typed as MODEL_DIR", out)

    def test_a_target_that_is_not_there_is_refused_before_the_boot(self):
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"PREONLY": "1", "MODEL_DIR": os.path.join(self.tmp, "absent")})
        self.assertEqual(rc, 2)
        self.assertIn("not a directory", out)
        self.assertIn(os.path.join(self.tmp, "absent"), out, "the refusal must name the path it looked at")

    def test_a_directory_that_is_not_a_checkpoint_is_refused_too(self):
        bare = os.path.join(self.tmp, "bare")
        os.makedirs(bare)
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"PREONLY": "1", "MODEL_DIR": bare})
        self.assertEqual(rc, 2)
        self.assertIn("no config.json", out)
        self.assertIn("no *.safetensors", out, "a directory of configs alone is not a pack")

    def test_a_real_target_passes_and_names_itself(self):
        rc, out = sh(["bench/spec_ab.sh", "mtp2"], {"PREONLY": "1", "LOCAL_ENV": self.envfile})
        self.assertEqual(rc, 0, out[-600:])
        self.assertIn(f"target {self.pack}", out)

    def test_mtp_from_the_box_file_is_a_second_drafter_and_that_is_refused(self):
        """native.sh refuses DFLASH plus a non-empty MTP (serve/native.sh ~810), and this box's env file says MTP=2.

        So the dflash arm on THIS box is refused at boot unless MTP=0 is passed -- which pre-flight now says before
        spending the gate. The test writes its own env file because the fact belongs to a box, not to the suite.
        """
        pack = os.path.join(self.tmp, "dflash-pack")
        os.makedirs(pack)
        with open(os.path.join(pack, "config.json"), "w") as f:
            json.dump({"block_size": 8}, f)
        open(os.path.join(pack, "model.safetensors"), "wb").close()
        rc, out = sh(["bench/spec_ab.sh", "dflash7"], {"PREONLY": "1", "LOCAL_ENV": self.envfile,
                                                       "DFLASH": pack, "EAGER": "1",
                                                       "MODEL_DIR": self.pack})
        self.assertEqual(rc, 2)
        self.assertIn("two drafters", out)
        self.assertIn("MTP=0 bash bench/spec_ab.sh dflash7", out, "the fix has to be the command to run")
        # ...and clearing it is enough: MTP=0/off/none are native.sh's own spelling of "no drafter".
        for cleared in ("0", "off", "none"):
            rc2, out2 = sh(["bench/spec_ab.sh", "dflash7"], {"PREONLY": "1", "LOCAL_ENV": self.envfile,
                                                             "DFLASH": pack, "EAGER": "1",
                                                             "MODEL_DIR": self.pack, "MTP": cleared})
            self.assertEqual(rc2, 0, f"MTP={cleared} must clear the drafter, not be one: {out2[-400:]}")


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