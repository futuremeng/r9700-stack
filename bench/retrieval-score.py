#!/usr/bin/env python3
"""bench/retrieval-score.py -- can a person find the sentence they remember, in a transcript this layer made?

The claim the perception layer makes is not "publishable transcript", it is "searchable record": you remember
something was said, you type some of it, you want the timestamp and the voice. That is a retrieval question, and
it has to be scored as one, because at 14-26 % character error a verbatim Ctrl-F fails on most of the things a
person would actually search for -- and reporting only the fuzzy number would hide how much of the record is
wrong. Both numbers are printed, always.

  bench/retrieval-score.py <record.jsonl> <probes.tsv> [--tol 5] [--examples 3]

record.jsonl: one line per diarized segment (start, end, speaker, text).
probes.tsv:   probe_text \t ref_start \t ref_end \t reference_speaker   -- taken from the corpus's own
              annotation, never from the transcript being scored.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

NORM = re.compile(r"[，。、？！：；\s,.!?;:\"“”'()（）]")


def norm(t):
    return NORM.sub("", t or "")


def bigrams(t):
    return collections.Counter(t[i:i + 2] for i in range(len(t) - 1)) or collections.Counter(t)


def dice(a, b):
    ba, bb = bigrams(norm(a)), bigrams(norm(b))
    inter = sum((ba & bb).values())
    return 2.0 * inter / (sum(ba.values()) + sum(bb.values()))


def containment(a, b):
    """How much of the *probe* is inside the line, ignoring how long the line is.

    Dice punishes length, and the diarizer's segments are not sentences: one 50-second segment contains a
    10-character sentence plus everything else said in it. A length-symmetric score calls that a 0.28 match and
    a reader would conclude the record is not searchable, when in fact the line it matched is the right line at
    the right time. Both scores are reported because they answer different questions: Dice asks "is this the
    same sentence", containment asks "is the sentence in there"."""
    ba, bb = bigrams(norm(a)), bigrams(norm(b))
    return sum((ba & bb).values()) / max(1, min(sum(ba.values()), sum(bb.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("probes")
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    rec = [json.loads(l) for l in pathlib.Path(args.record).read_text(encoding="utf-8").splitlines() if l.strip()]
    probes = []
    for line in pathlib.Path(args.probes).read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) >= 4 and f[0].strip():
            probes.append((f[0], float(f[1]), float(f[2]), f[3]))
    if not probes or not rec:
        sys.exit("empty record or probes")

    # speaker mapping learned from the record's own overlap with the reference windows -- the diarizer's names
    # mean nothing, so agreement has to be measured through a mapping, not asserted
    co = collections.Counter()
    for text, a, b, spk in probes:
        for r in rec:
            if min(b, r["end"]) - max(a, r["start"]) > 0.5:
                co[(spk, r["speaker"])] += 1
    used_r, used_s, mapping = set(), set(), {}
    for (ref, hyp), c in sorted(co.items(), key=lambda kv: -kv[1]):
        if ref in used_r or hyp in used_s or c == 0:
            continue
        mapping[hyp] = ref
        used_r.add(ref)
        used_s.add(hyp)

    exact = hits = 0
    c_hits = 0
    rr = 0.0
    top_scores, cont_scores, time_errs, spk_ok, spk_seen = [], [], [], [], []
    shown = 0
    for text, a, b, spk in probes:
        scored = sorted(((dice(text, r["text"]), r) for r in rec), key=lambda x: -x[0])
        best_score, best = scored[0]
        top_scores.append(best_score)
        cscored = sorted(((containment(text, r["text"]), r) for r in rec), key=lambda x: -x[0])
        cs, cbest = cscored[0]
        cont_scores.append(cs)
        if min(b + args.tol, cbest["end"]) - max(a - args.tol, cbest["start"]) > 0:
            c_hits += 1
        if any(norm(text) in norm(r["text"]) for r in rec):
            exact += 1
        overlap = min(b + args.tol, best["end"]) - max(a - args.tol, best["start"])
        hit = overlap > 0
        hits += 1 if hit else 0
        # MRR is over the first line in the ranking that actually lands in the reference window: if the answer
        # is in the record but the scorer put something else first, that is a ranking failure worth seeing,
        # and a top-1-only number would hide it
        hit_rank = None
        for k, (_score, r) in enumerate(scored, start=1):
            if min(b + args.tol, r["end"]) - max(a - args.tol, r["start"]) > 0:
                hit_rank = k
                break
        rr += (1.0 / hit_rank) if hit_rank else 0.0
        if hit:
            time_errs.append(min(abs(best["start"] - a), abs(best["end"] - b)))
            if best["speaker"] in mapping:
                spk_seen.append(1)
                spk_ok.append(1 if mapping[best["speaker"]] == spk else 0)
        if shown < args.examples:
            shown += 1
            print("  probe   %s\n  wanted  [%.1f-%.1f] %s (%s)\n  got     [%.1f-%.1f] %s (%s) score %.2f%s"
                  % (text[:38], a, b, spk, "reference", best["start"], best["end"], best["speaker"],
                     best["text"][:38], best_score, "" if hit else "   <-- MISS"),
                  file=sys.stderr)

    n = len(probes)
    ts = sorted(top_scores)
    print("probes %d (from the corpus's own annotation, tol %.1f s)" % (n, args.tol))
    print("verbatim findable (the probe appears exactly in some line): %d/%d = %.1f %%" % (exact, n, 100.0 * exact / n))
    print("fuzzy top-1 inside the reference window:                    %d/%d = %.1f %%" % (hits, n, 100.0 * hits / n))
    cs_sorted = sorted(cont_scores)
    print("same probes, length-insensitive score (containment): top-1 in window %d/%d = %.1f %%, median score %.2f"
          % (c_hits, n, 100.0 * c_hits / n, cs_sorted[len(cs_sorted) // 2]))
    print("MRR over the fuzzy ranking (1.0 = the right line is first, 0.5 = it is second, 0 = not found): %.3f "
          "| median best-match score %.2f (0.9+ is the same sentence, 0.4 is a different one)"
          % (rr / n, ts[len(ts) // 2]))
    if time_errs:
        print("when found, boundary error: median %.1f s, worst %.1f s" %
              (sorted(time_errs)[len(time_errs) // 2], max(time_errs)))
    if spk_seen:
        print("and the voice on the winning line is the right voice: %d/%d = %.1f %%"
              % (sum(spk_ok), len(spk_seen), 100.0 * sum(spk_ok) / len(spk_seen)))


if __name__ == "__main__":
    main()
