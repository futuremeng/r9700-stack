#!/usr/bin/env python3
"""bench/asr-score.py -- character error rate for the ASR profiles, from a manifest and per-profile artifacts.

Split out of bench/asr-profile-compare.sh so the arithmetic can be tested (tests/test_asr_scorers.py): a scorer
that is wrong says the expensive model is the cheap one, and nothing else in the run would notice.

  bench/asr-score.py <tmpdir> <outfile> "<profile names, space separated>"

Reads <tmpdir>/refs.tsv (wav \\t reference \\t label \\t seconds), <tmpdir>/<profile>-clipN.asr.txt (one line per
VAD segment, "start -- end: text", in manifest order), and <tmpdir>/journal.jsonl (the run ledger written by
serve/percept.sh). A missing artifact is scored as all-error and said out loud -- silence in a comparison is how
a broken profile starts looking like a good one.
"""
import collections
import json
import pathlib
import re
import sys

NORM = re.compile(r"[，。、？！：；\s,.!?;:\"“”'()（）]")


def norm(t):
    return NORM.sub("", t or "")


def edit(a, b):
    """Levenshtein over characters. Written as a full two-row DP rather than cleverly, because this number is a
    verdict and a rolled-up index bug in it would flip the conclusion of a whole measurement."""
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[len(b)]


def main():
    tmp, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    profiles = sys.argv[3].split()
    refs = [l.rstrip("\n").split("\t") for l in (tmp / "refs.tsv").read_text(encoding="utf-8").splitlines() if l.strip()]
    jf = tmp / "journal.jsonl"
    rows = [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()] if jf.exists() else []
    asr = [r for r in rows if r.get("task") == "asr"]

    # answered is counted separately on purpose: on far-field meeting audio the dominant failure is the ASR
    # answering nothing for a slice, and a single CER would fold that together with mis-hearing and read as
    # "the model gets two thirds of the characters wrong" when what happened is mostly "it did not speak up".
    per = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0, 0])  # err, chars, wall, audio, answered, ans_err, ans_chars
    lab = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    missing = []
    for prof in profiles:
        chunk = [r for r in asr if r.get("engine") == prof][:len(refs)]
        for i, row in enumerate(refs):
            wav, ref = row[0], row[1]
            label = row[2] if len(row) > 2 else ""
            art = tmp / ("%s-clip%d.asr.txt" % (prof, i + 1))
            if not art.exists():
                missing.append(str(art))
                got = ""
            else:
                got = " ".join(l.split(": ", 1)[1] if ": " in l else l
                               for l in art.read_text(encoding="utf-8").splitlines())
            r, h = norm(ref), norm(got)
            e = edit(r, h)
            per[prof][0] += e
            per[prof][1] += len(r)
            if h:
                per[prof][4] += 1
                per[prof][5] += e
                per[prof][6] += len(r)
            r_ = chunk[i] if i < len(chunk) else {}
            per[prof][2] += float(r_.get("wall_s", 0) or 0)
            per[prof][3] += float(r_.get("audio_s", 0) or 0)
            if label:
                lab[label][prof][0] += e
                lab[label][prof][1] += len(r)

    with open(out, "a", encoding="utf-8") as fh:
        fh.write("\n%-12s %7s %16s %26s %34s\n"
                 % ("profile", "CER", "chars (err/ref)", "audio s / wall s", "answered / CER over answered"))
        for prof, v in sorted(per.items(), key=lambda kv: kv[1][0] / max(1, kv[1][1])):
            e, rl, wall, aud, ans, ae, ar = v
            fh.write("%-12s %6.1f%% %8d / %-7d %9.1f / %-8.1f (%.1fx with every wake paid) | answered %d/%d"
                     " -> CER over answered only %.1f%%\n"
                     % (prof, 100.0 * e / max(1, rl), e, rl, aud, wall, aud / wall if wall else 0,
                        ans, len(refs), 100.0 * ae / max(1, ar)))
        if lab:
            fh.write("\nby label (the axis an accuracy profile claims an advantage on):\n")
            for name, m in sorted(lab.items(), key=lambda kv: -sum(v[1] for v in kv[1].values())):
                parts = ["%s %.1f%% (%d/%d)" % (p, 100.0 * v[0] / max(1, v[1]), v[0], v[1]) for p, v in m.items()]
                fh.write("  %-18s %s\n" % (name, "  ".join(parts)))
        if missing:
            fh.write("MISSING ARTIFACTS scored as all-error (a broken profile is not a good one): %d of %d\n"
                     % (len(missing), len(refs) * len(profiles)))
            fh.write("  e.g. %s\n" % missing[0])
        fh.write("(punctuation ignored in the comparison; every profile read the same bytes; every run pays a model "
                 "load, which for short utterances is most of the wall -- that is the on-demand design's cost, stated. "
                 "'answered' counts slices that produced any text at all: an unanswered slice is a detection failure, "
                 "not a mis-transcription, and the two must not share one number.)\n")


if __name__ == "__main__":
    main()
