#!/usr/bin/env python3
"""The eval handoff: it must name what is missing, and never invent the harness's CLI.

The rule this suite owns: a tool that has not reached the harness must say so. `run_eval.py`'s flags are
known here only from notes §5, so the tool prints them by RUNNING `--help` -- and when the files are
absent it exits 2 with a named list rather than printing a plausible command line.

Run: LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/x86_64-linux-gnu LOCAL_ENV=/dev/null \
     $HOME/venv-r9700/bin/python -m unittest tests.test_knlora_eval
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "knlora_eval.py"

NEED = ["eval/run_eval.py", "data/eval_questions.json", "data/authored_items.jsonl",
        "verdicts_q4.jsonl"]


def run(d: Path, **env: str) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e["KL_EVAL_DIR"] = str(d)
    e.update(env)
    return subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, env=e, timeout=180)


# The harness stub is a real script, not the help text: the tool RUNS it with --help, so a fixture
# that merely contains the words would answer SyntaxError and read as "the harness is broken".
STUB = '''#!/usr/bin/env python3
import sys
if "--help" in sys.argv:
    print("usage: run_eval.py [--vllm P] [--base P] [--port N]")
    raise SystemExit(0)
raise SystemExit(1)
'''


def fill(d: Path, stub: str = STUB) -> Path:
    for rel in NEED:
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(stub if rel.endswith("run_eval.py") else "{}\n")
    return d


class TheAbsentEval(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_it_names_every_missing_input_and_where_it_lives(self):
        r = run(self.d)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        for rel in NEED:
            self.assertIn(rel, r.stdout, "the missing list must name %s" % rel)
        self.assertIn("100:", r.stdout, "each row must say where the file lives today")
        self.assertIn("would land at:", r.stdout)

    def test_the_verdict_says_nothing_was_scored(self):
        r = run(self.d)
        self.assertIn("VERDICT: eval NOT RUN", r.stdout)
        self.assertIn("nothing was scored", r.stdout)

    def test_it_offers_the_three_ways_in_and_names_which_host_works(self):
        r = run(self.d)
        self.assertIn("github.com/futuremeng", r.stdout)
        self.assertIn("gitea.jiulultd.com does not resolve", r.stdout)
        self.assertIn("ssh-copy-id", r.stdout)

    def test_one_file_short_still_names_only_the_missing_one(self):
        fill(self.d)
        (self.d / "verdicts_q4.jsonl").unlink()
        r = run(self.d)
        self.assertEqual(r.returncode, 2)
        self.assertIn("MISSING 1 of 4", r.stdout)
        self.assertNotIn("[x] eval/run_eval.py", r.stdout, "a present file must not be listed as missing")

    def test_a_directory_in_the_way_counts_as_absent(self):
        (self.d / "eval").mkdir(parents=True)          # a dir, not the file
        r = run(self.d)
        self.assertEqual(r.returncode, 2)
        self.assertIn("MISSING 4 of 4", r.stdout)


class ThePresentEval(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = fill(Path(self._t.name))

    def tearDown(self):
        self._t.cleanup()

    def test_it_prints_the_harness_own_help_rather_than_a_remembered_command(self):
        r = run(self.d)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("usage: run_eval.py [--vllm P]", r.stdout, "the flags must come from --help")
        self.assertIn("PRESENT: all 4 inputs", r.stdout)

    def test_it_points_at_the_engine_this_box_serves(self):
        r = run(self.d, KL_PORT="8182", KL_BASE="/tmp/pack")
        self.assertIn("--vllm", r.stdout)
        self.assertIn("/tmp/pack", r.stdout)
        self.assertIn("http://127.0.0.1:8182", r.stdout)
        self.assertIn("knlora-adapters/q4m32", r.stdout, "the adapter's path belongs in the receipt")

    def test_a_harness_that_cannot_answer_help_is_not_read_as_present_and_working(self):
        (self.d / "eval/run_eval.py").write_text("import sys\nsys.exit(3)\n")
        r = run(self.d)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("[BAD] --help answered rc=3", r.stdout)

    def test_a_harness_that_prints_nothing_is_still_a_verdict_of_its_own(self):
        (self.d / "eval/run_eval.py").write_text("raise SystemExit(0)\n")
        r = run(self.d)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("assemble the command from its own flags", r.stdout)


class TheKnobs(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.d = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_KL_EVAL_DIR_moves_the_whole_search(self):
        other = self.d / "elsewhere"
        fill(other)
        r = run(self.d, KL_EVAL_DIR=str(other))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("KL_EVAL_DIR=%s" % other, r.stdout)

    def test_the_default_is_named_in_the_receipt(self):
        e = dict(os.environ)
        e.pop("KL_EVAL_DIR", None)          # the knob must be ABSENT for a default to be read
        r = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, env=e,
                           timeout=180)
        home = os.environ.get("HOME") or str(Path.home())
        self.assertIn("KL_EVAL_DIR=%s/data/knlora-eval" % home, r.stdout)


if __name__ == "__main__":
    unittest.main()
