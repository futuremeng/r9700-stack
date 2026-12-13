"""tests/test_reload_ladder.py -- the ladder that answers "what did the host do, and when".

The two windows that lost VllmWorker-1 on a reload (q4lora4t4, q4lora4t6, both 2026-12-12) reported "reload 500"
with nothing beside it. tools/reload_ladder.sh walks unload/load/hit per book and writes the host's numbers into
every row, so the tests here are about the ROWS: that a snapshot is arithmetic rather than transcription, that the
verdict names the step that died instead of counting failures, and that the whole ladder runs against a stub curl.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SH = (ROOT / "tools" / "reload_ladder.sh").read_text()

MEMINFO = """MemTotal:       98389896 kB
MemFree:         1329896 kB
MemAvailable:   21715516 kB
Shmem:          57467212 kB
ShmemHugePages:        0 kB
SwapTotal:       8388604 kB
SwapFree:        7340032 kB
"""


def mb(kb):
    return kb // 1024


class TheLadder(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="reloadsnap."))
        self.mi = self.tmp / "meminfo"
        self.mi.write_text(MEMINFO)
        self.parts = {}
        for n in ("snap", "step", "verdict"):
            self.parts[n] = re.search(r"(?ms)^# MARK:%s-begin\n(.*?)^# MARK:%s-end" % (n, n), SH).group(1)

    def sh(self, cmd, extra=""):
        script = ("set -u\n" + "\n".join(self.parts.values()) + "\n" + extra + "\n" + cmd + "\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=str(self.tmp),
                           env=dict(os.environ, MEMINFO=str(self.mi), PROCS=str(self.tmp / "procs"), OUT="rows",
                                    **dict(kv.split("=", 1) for kv in extra.split() if "=" in kv)))
        self.assertEqual(0, r.returncode, "the snippet died: %s" % r.stderr[-400:])
        return r.stdout.split()

    def test_a_snapshot_is_arithmetic_not_transcription(self):
        """Shmem/MemAvailable/SwapFree in kB become MB, and the fixture's numbers are the fixture's own."""
        got = self.sh('snap')
        self.assertEqual([str(mb(57467212)), str(mb(21715516)), str(mb(7340032))], got)

    def test_a_missing_key_reads_as_zero_rather_than_as_last_weeks_number(self):
        (self.tmp / "mi2").write_text("MemTotal:  98389896 kB\nShmem:  1048576 kB\n")
        script = ("set -u\n" + self.parts["snap"] + '\nsnap\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=str(self.tmp),
                           env=dict(os.environ, MEMINFO=str(self.tmp / "mi2")))
        self.assertEqual("1024 0 0", r.stdout.strip(), r.stdout + r.stderr[-200:])

    def test_shared_sums_what_the_workers_own_and_nothing_else(self):
        """PIDCMD names the pids, PROCS supplies smaps_rollup. 40MB and 41MB read as 81, not as the box's Shmem:
        the ladder's whole point is that the workers' OWN shared pages are a rounding error against 77552MB."""
        d = self.tmp / "procs"
        for pid, sc, sd in (("111", 37 * 1024, 0), ("222", 41 * 1024, 1024)):
            (d / pid).mkdir(parents=True)
            (d / pid / "smaps_rollup").write_text(
                "Rss:  21847040 kB\nShared_Clean: %d kB\nShared_Dirty: %d kB\nPrivate_Dirty: 21734400 kB\n" % (sc, sd))
        got = self.sh('shared', 'PIDCMD="echo 111; echo 222"')
        self.assertEqual(["79"], got, "37MB from the first worker, 41+1 from the second, and nothing from the box")

    def test_a_row_carries_the_step_and_the_three_host_numbers(self):
        out = self.sh('step book_a load 200')
        self.assertEqual(["book_a", "load", "200", "Shmem=", "56120MB", "avail=", "21206MB", "swapfree=", "7168MB",
                          "workers_shared=0MB"], out, out)
        rows = (self.tmp / "rows").read_text().splitlines()
        self.assertEqual(1, len(rows), rows)
        self.assertEqual("book_a\tload\t200\t56120\t21206\t7168", rows[0], rows)


class TheVerdict(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="reloadverdict."))
        self.parts = re.search(r"(?ms)^# MARK:verdict-begin\n(.*?)^# MARK:verdict-end", SH).group(1)

    def sh(self, rows, books="book_a book_b", cycles=2):
        f = self.tmp / "rows"
        f.write_text(rows)
        script = ("set -u\nCYCLES=%d\n" % cycles + self.parts + "\n"
                  + 'IFS=$\'\\t\' read -r st det <<< "$(verdict rows \"$BOOKS\")"\n'
                  + 'printf \'%s\\t%s\\n\' "$st" "$det"\n')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=str(self.tmp),
                           env=dict(os.environ, CYCLES=str(cycles), BOOKS=books))
        self.assertEqual(0, r.returncode, r.stderr[-400:])
        return r.stdout.rstrip("\n").split("\t", 1)

    def test_a_ladder_that_lost_nothing_passes_and_says_how_wide_it_was(self):
        rows = "".join("%s\t%s\t200\t77552\t1028\t1\n" % (b, v)
                       for _ in range(2) for b in ("book_a", "book_b") for v in ("drop", "load", "hit"))
        st, det = self.sh(rows)
        self.assertEqual("PASS", st, det)
        self.assertIn("book_a: 2/2 cycles answered, none lost", det, det)
        self.assertIn("book_b: 2/2 cycles answered, none lost", det, det)

    def test_the_first_bad_step_is_named_with_the_host_beside_it(self):
        rows = ("book_a\tdrop\t200\t77552\t1028\t1\n"
                "book_a\tload\t200\t77747\t732\t0\n"
                "book_a\thit\t200\t77748\t1004\t10\n"
                "book_a\tdrop\t200\t77748\t943\t10\n"
                "book_a\tload\t200\t78035\t734\t3\n"
                "book_a\thit\t200\t78039\t703\t5\n"
                "book_a\tdrop\t200\t78040\t622\t4\n"
                "book_a\tload\t500\t58630\t22988\t271\n")
        st, det = self.sh(rows, books="book_a", cycles=3)
        self.assertEqual("FAIL", st, det)
        self.assertIn("book_a: 2/3 cycles answered", det, det)
        self.assertIn("load #8 -> 500 at Shmem=58630MB avail=22988MB", det, det)

    def test_a_drop_that_did_not_answer_is_not_the_death(self):
        """The engine may already be gone when a drop is asked; the row is a fact, the verdict is about load/hit."""
        rows = ("book_a\tdrop\t000\t58599\t23933\t884\nbook_a\tload\t000\t50147\t34340\t2886\n"
                "book_a\thit\t000\t50093\t34403\t2906\n")
        st, det = self.sh(rows, books="book_a", cycles=1)
        self.assertEqual("FAIL", st, det)
        self.assertIn("load #2 -> 000 at Shmem=50147MB", det, "the first non-200 is the LOAD, not the drop")
        self.assertNotIn("drop #1", det, det)

    def test_no_rows_is_a_failure_rather_than_a_pass(self):
        st, det = self.sh("")
        self.assertEqual("FAIL", st, det)
        self.assertIn("never ran", det, det)

    def test_an_engine_with_no_lora_route_is_named_as_a_missing_route_and_not_a_wedge(self):
        """lora-armcut80k, 03:38 (~/logs/ladder-armcut80k.txt): 36 rows, every one 404, and the verdict blamed the
        reload ("the first bad step was load #2 -> 404"). An engine without --enable-lora answers 404 on
        /v1/load_lora_adapter; that is a claim about the DOOR, and only the first load can tell the two apart."""
        rows = "".join("%s\t%s\t404\t38047\t36971\t6487\n"
                       % (b, v) for _ in range(6) for b in ("book_a", "book_b") for v in ("drop", "load", "hit"))
        st, det = self.sh(rows, cycles=6)
        self.assertEqual("FAIL", st, det)
        self.assertIn("no LoRA route", det, det)
        self.assertIn("NOT a reload that failed", det, det)
        self.assertNotIn("the first bad step", det, det)
        self.assertNotIn("cycles answered", det, det)

    def test_the_first_row_is_a_DROP_and_a_404_there_is_the_normal_fresh_engine(self):
        """The rule is the first LOAD, not the first row: an unload of a book that was never loaded is asked
        before the first load, and its code says nothing about whether the route exists."""
        rows = ("book_a\tdrop\t404\t38047\t36971\t6487\nbook_a\tload\t200\t38047\t36971\t6487\n"
                "book_a\thit\t200\t38047\t36971\t6487\n")
        st, det = self.sh(rows, books="book_a", cycles=1)
        self.assertEqual("PASS", st, det)
        self.assertIn("book_a: 1/1 cycles answered, none lost", det, det)

    def test_a_first_load_that_answers_500_is_a_wedge_and_not_a_missing_door(self):
        """The prose quotes the book, so the two claims are told apart by NAME and CODE: 500 on the first load is a
        model that refused, and only 404 is the route not existing."""
        rows = "book_a\tdrop\t200\t1028\t900\t1\nbook_a\tload\t500\t1028\t900\t1\n"
        st, det = self.sh(rows, books="book_a", cycles=1)
        self.assertEqual("FAIL", st, det)
        self.assertIn("load #2 -> 500", det, det)
        self.assertNotIn("no LoRA route", det, det)

    def test_the_missing_route_names_the_book_whose_load_asked(self):
        rows = ("book_b\tdrop\t404\t38047\t36971\t6487\nbook_b\tload\t404\t38047\t36971\t6487\n"
                "book_a\tload\t404\t38047\t36971\t6487\n")
        st, det = self.sh(rows, books="book_b book_a", cycles=1)
        self.assertEqual("FAIL", st, det)
        self.assertIn("the first load of book_b", det, det)

    def test_a_single_404_among_answers_is_still_the_first_bad_step(self):
        """The rule is the FIRST load, not the count of 404s: one book that loaded and then stopped is a wedge."""
        rows = ("book_a\tload\t200\t77552\t1028\t1\nbook_a\thit\t200\t77552\t1028\t1\n"
                "book_a\tdrop\t200\t77552\t1028\t1\nbook_a\tload\t404\t38047\t36971\t6487\n")
        st, det = self.sh(rows, books="book_a", cycles=2)
        self.assertEqual("FAIL", st, det)
        self.assertIn("book_a: 1/2 cycles answered", det, det)
        self.assertIn("load #4 -> 404", det, det)
        self.assertNotIn("no LoRA route", det, det)


class TheRun(unittest.TestCase):
    """The whole ladder against a stub curl, so the ROWS are evidence and not a claim about rows.

    Where the observation point sits is part of the test. A mutation that made the ladder stop where a book died
    escaped twice before it was caught, for two different reasons: once because the guard went after the inner
    `done` (so it broke out of a loop that had already finished), and once because it went after the `hit` step --
    and the death it was meant to stop at was a LOAD, whose row the very next hit writes past. "Stops at the death"
    is only a claim about rows if the death is NOT on the last row of the ladder.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="reloadrun."))
        self.mi = self.tmp / "meminfo"
        self.mi.write_text(MEMINFO)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "curl").write_text(
            "#!/bin/sh\nn=$(cat \"$STUB_N\" 2>/dev/null || echo 0); n=$((n+1)); echo \"$n\" > \"$STUB_N\"\n"
            "last=$(grep -c . \"$STUB_CODES\"); [ \"$n\" -gt \"$last\" ] && n=\"$last\"\n"
            "awk -v n=\"$n\" 'NR==n' \"$STUB_CODES\"\n")
        (self.bin / "curl").chmod(0o755)
        (self.bin / "sleep").write_text("#!/bin/sh\nexit 0\n")
        (self.bin / "sleep").chmod(0o755)
        (self.bin / "pgrep").write_text("#!/bin/sh\nexit 1\n")
        (self.bin / "pgrep").chmod(0o755)

    def run_ladder(self, codes, cycles=2, books="book_a=/p/a,book_b=/p/b"):
        (self.tmp / "codes").write_text("\n".join(codes) + "\n")
        (self.tmp / "n").write_text("0\n")
        script = SH
        env = dict(os.environ, PATH="%s:%s" % (self.bin, os.environ["PATH"]), BASE="http://x:1", CYCLES=str(cycles),
                   BOOKS=books, MEMINFO=str(self.mi), PROCS=str(self.tmp / "procs"), SLEEPS="0",
                   OUT=str(self.tmp / "rows"), STUB_CODES=str(self.tmp / "codes"), STUB_N=str(self.tmp / "n"))
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=str(self.tmp), env=env)
        return r, (self.tmp / "rows").read_text().splitlines() if (self.tmp / "rows").exists() else []

    def test_an_engine_with_no_route_stops_after_the_first_cycle(self):
        """CYCLES more 404s are CYCLES more claims about a door. lora-armcut80k spent all six cycles on one."""
        r, rows = self.run_ladder(["404"], cycles=3)
        self.assertEqual(1, r.returncode, r.stdout[-300:])
        self.assertEqual(6, len(rows), "2 books x 1 cycle x 3 verbs, not 18: %r" % rows)
        self.assertIn("stop after cycle 1", r.stdout, r.stdout[-400:])
        self.assertIn("no LoRA route", r.stdout, r.stdout[-400:])

    def test_two_books_two_cycles_write_twelve_rows_and_the_verdict_reads_them(self):
        r, rows = self.run_ladder(["200"], cycles=2)
        self.assertEqual(0, r.returncode, r.stdout[-300:] + r.stderr[-300:])
        self.assertEqual(12, len(rows), "2 books x 2 cycles x 3 verbs: %r" % rows)
        verbs = [l.split("\t")[1] for l in rows]
        self.assertEqual(["drop", "load", "hit"] * 4, verbs, verbs)
        self.assertIn("PASS", r.stdout, r.stdout[-300:])
        self.assertIn("book_a: 2/2 cycles answered, none lost", r.stdout, r.stdout[-300:])

    def test_a_ladder_that_turns_fails_and_says_at_which_step(self):
        codes = ["200"] * 10 + ["500"] + ["200"] * 2      # the twelfth row: book_b second cycle, load
        r, rows = self.run_ladder(codes, cycles=2)
        self.assertEqual(1, r.returncode, "a lost ladder exits nonzero: %s" % r.stdout[-300:])
        self.assertEqual(12, len(rows), "the ladder carries on to the end rather than stopping at the death")
        self.assertIn("FAIL", r.stdout, r.stdout[-300:])
        self.assertIn("book_b: 1/2 cycles answered", r.stdout, r.stdout[-300:])

    def test_the_stations_are_named_in_the_rows_and_the_stub_curl_is_really_used(self):
        r, rows = self.run_ladder(["404"], cycles=1)
        self.assertEqual(1, r.returncode)
        self.assertTrue(all(l.split("\t")[2] == "404" for l in rows), rows)
        self.assertIn("404", r.stdout, "the stub's code reached the rows, so the request was really made")

    def test_no_books_is_a_refusal_before_any_request(self):
        r, rows = self.run_ladder(["200"], books="")
        self.assertEqual(2, r.returncode, r.stdout[-200:] + r.stderr[-200:])
        self.assertIn("BOOKS is empty", r.stderr, r.stderr[-200:])

    def test_the_knobs_are_documented_in_the_header(self):
        head = SH.split("set -u", 1)[0]
        for k in ("BASE", "CYCLES", "BOOKS", "MEMINFO", "PROCS", "TIMEOUT", "OUT"):
            self.assertIn(k, head, "%s is a knob no reader is told about" % k)


if __name__ == "__main__":
    unittest.main(verbosity=2)