#!/usr/bin/env python3
"""bench/greedy_stability.py's ANSWER GRADER, stdlib-only and offline.

MODE=answers grades a greedy reply by pulling the answer out of it: the last number for `num`, one of the listed
words for `word`. That extraction is what decides benign vs DEFECT -- a probe whose replies move but all grade
correct is diagnostics, while one that moves AND grades wrong "should cost throughput" (the tool's own words). So a
bug in it does not skew a number, it reclassifies the run.

Two bugs lived there and both were found on 2026-12-11 by reading raw replies off the live serve after probe 8
("If all Bloops are Razzies ... are all Bloops definitely Lazzies? yes or no", correct answer YES) came back as
moved-and-wrong:

    probe  8: agree=10/12 correct=2/12 DEFECT answers=['no', 'yes'] expect=yes|no reasoning~52

  * `text.rfind(word)` -- a bare substring search, so "no" matched inside **"not"**, and this family's yes/no
    answers routinely end with a caveat containing it.
  * then, after boundaries were fixed, `max(hits)` over `(pos, word)` tuples: max compares the POSITION first, so
    switching pos[-1] to pos[0] changed which occurrence was compared without changing which WORD won. yes@2 vs
    no@300 still selected "no". Three runs reproduced it while 36 hand-run samples of the same question all
    extracted "yes" -- the disagreement between a hand-written `y < n` and the tool's max() is what found it.

The functions are lifted out of the script verbatim rather than imported: greedy_stability.py does its work at
module level (resolve(BASE), then a warmup sweep), so importing it needs a live serve, and a grader test that
needs the thing it grades cannot run when the box is down. Same pattern tests/test_spec_ab.py uses for the
--compare heredoc.

    python3 tests/test_greedy_stability.py          # or pytest -q
"""
from __future__ import annotations

import os
import re
import textwrap
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "bench", "greedy_stability.py")


def grader():
    """(extract, ok) as the script defines them, dedented out of the MODE=answers block."""
    src = open(SRC, encoding="utf-8").read()
    start = src.index("    def extract(text, kind, expect):")
    end = src.index("\n    agree_sum =", start)
    body = textwrap.dedent(src[start:end])
    ns: dict = {"re": re}
    exec(compile(body, "<greedy_stability grader>", "exec"), ns)   # noqa: S102 -- the script's own two functions
    return ns["extract"], ns["ok"]


EXTRACT, OK = grader()

# The replies that broke it, and the ones a naive fix would break. Each is (reply, kind, expect, expected answer).
CASES = [
    # probe 8 as measured on the live serve: verdict leads, caveat carries "not" later.
    ("**Yes.**\n\nThis is a valid syllogism (Barbara form): if every Bloop is a Razzie and every Razzie is a "
     "Lazzie, then every Bloop is a Lazzie.\n\n(Note: the reverse doesn't hold -- not all Lazzies are Bloops.)",
     "word", "yes|no", "yes"),
    # ...and the same shape with a standalone `no` in the caveat rather than inside "not". This is the case that
    # survived fixing the substring and still picked the wrong word, because max() compared positions.
    ("**Yes.**\n\nValid by transitivity.\n\nNo: the converse fails -- not all Lazzies need be Bloops.",
     "word", "yes|no", "yes"),
    # A genuine no must still read as a no (the fix cannot make every yes/no probe pass).
    ("No. All Bloops are Razzies and all Razzies are Lazzies, but that does not force the conclusion.",
     "word", "yes|no", "no"),
    # The other two-valued expectation in PROBES: neither word is a substring of the other, so both rules agree.
    ("3^4 is larger: 81 against 64.", "word", "3^4|4^3", "3^4"),
    ("4^3 wins at 64 versus 81.", "word", "3^4|4^3", "4^3"),
    # num kind is untouched by any of this: the LAST number is the answer (probe 12 plants 4731 twice). The
    # trailing period comes back with it -- `-?\d[\d,]*\.?\d*` eats the sentence's full stop -- and ok() parses a
    # float, so 86.80 vs 86.8 already depends on that tolerance. Written down because it looks like a bug.
    ("The haystack says the secret number is 4731, and again: 4731.", "num", "4731", "4731."),
    ("A reply with no digits at all.", "num", "4731", None),
]


class TestExtraction(unittest.TestCase):
    def test_every_case(self):
        for text, kind, expect, want in CASES:
            self.assertEqual(EXTRACT(text, kind, expect), want, f"{kind}/{expect} on {text[:48]!r}")

    def test_the_substring_bug_is_gone(self):
        """"no" inside "not" is not an answer. Measured: 5 of 12 live replies for probe 8 contained it."""
        text = "**Yes.**\n\nValid -- note the converse fails, since not all Lazzies are Bloops."
        self.assertEqual(EXTRACT(text, "word", "yes|no"), "yes")

    def test_a_caveat_after_the_verdict_does_not_win(self):
        """The max()-over-positions bug: earliest occurrence wins, and the tuple's first element is a position."""
        text = "**Yes.**\n\nNo -- I mean yes. The premise forces it."
        self.assertEqual(EXTRACT(text, "word", "yes|no"), "yes")

    def test_a_word_that_appears_nowhere_is_none_not_an_error(self):
        self.assertIsNone(EXTRACT("Nothing here matches.", "word", "yes|no"))

    def test_case_insensitive_and_whitespace_tolerant_expectations(self):
        self.assertEqual(EXTRACT("YES, it is grammatical.", "word", " yes | no "), "yes")


class TestGrading(unittest.TestCase):
    """ok() compares against the FIRST listed alternative on purpose: for `yes|no` probes the list exists so
    extract can find whichever word appears, and the first entry is the truth. Probe 5 ("Is this grammatical:
    'The cats are sleeping.'") and probe 8 both expect yes|no with yes correct -- accepting either would grade a
    wrong "No." as right."""

    def test_the_first_alternative_is_the_truth(self):
        self.assertTrue(OK("yes", "yes|no"))
        self.assertFalse(OK("no", "yes|no"), "a genuine No. on a yes-expecting probe must read as wrong")

    def test_numbers_compare_with_a_relative_tolerance(self):
        self.assertTrue(OK("86.80", "86.8"))          # the reply formats it; the gate should not care
        self.assertTrue(OK("391", "391"))
        self.assertFalse(OK("392", "391"))

    def test_nothing_extracted_is_wrong(self):
        self.assertFalse(OK(None, "yes|no"))
        self.assertFalse(OK(None, "4731"))


class TestTheScriptStillSaysWhatItMeans(unittest.TestCase):
    """Guards on the text around the fix: a grader that silently stops being called is worse than a wrong one."""

    def test_the_answers_mode_still_uses_these_two_functions(self):
        src = open(SRC, encoding="utf-8").read()
        seg = src[src.index('if os.environ.get("MODE") == "answers"'):]
        self.assertIn("extract(txt, kind, expect)", seg)
        self.assertIn("ok(g, expect)", seg)

    def test_defect_still_means_moved_and_wrong(self):
        """The classification is what the summary's headline number is made of: raw text moved AND some repeat
        graded wrong. Benign is moved-but-all-correct -- which is exactly what probe 8 became once the grader read
        the verdict instead of a caveat."""
        src = open(SRC, encoding="utf-8").read()
        self.assertIn('moved = len(set(raw)) > 1', src)
        self.assertIn('"benign" if ncorrect == reps else "DEFECT"', src)

    def test_the_docstring_records_why_it_is_min_and_not_max(self):
        """The next person to touch this will be tempted to 'simplify' max(hits) back. The reason is measured."""
        src = open(SRC, encoding="utf-8").read()
        self.assertIn("min, not max", src)
        self.assertIn("compares position FIRST", src)


if __name__ == "__main__":
    unittest.main()
