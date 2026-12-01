#!/usr/bin/env python3
"""bench/diarize-score.py -- who-spoke-when, scored against an RTTM on a 10 ms frame grid.

Split out of bench/diarize-real.sh so the arithmetic is testable (tests/test_asr_scorers.py). Two numbers are
printed on purpose, because one of them is a ceiling: the layer's diarizer reports one speaker per frame, so on
a meeting with overlap the speaker-set metric can never reach 0 % error, and reporting only that number would
make the model look worse than the interface allows. Presence-only is what the interface can reach.

  bench/diarize-score.py <artifact> <ref.rttm> <meeting.wav> [rttm-offset]

An excerpt cut from the middle of a meeting needs the offset: the corpus timestamps are absolute, the excerpt's
are not, and scoring one against the other without shifting turns a good answer into 100 % miss.


Artifact lines are the launcher's diarize shape: "start -- end speaker_NN". The mapping from the diarizer's
names to the corpus's names is learned from co-occurrence, because the diarizer's names mean nothing.
"""
import collections
import sys
import wave


def main():
    art, rttm, meet = sys.argv[1], sys.argv[2], sys.argv[3]
    off = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    w = wave.open(meet)
    dur = w.getnframes() / float(w.getframerate())
    w.close()
    step = 0.01
    n = int(dur / step) + 1

    ref = [set() for _ in range(n)]
    ref_spk = set()
    for line in open(rttm, encoding="utf-8", errors="replace"):
        f = line.split()
        if len(f) < 8 or f[0] != "SPEAKER":
            continue
        st, du, sp = float(f[3]) - off, float(f[4]), f[7]
        if st < 0:
            du, st = du + st, 0.0
        ref_spk.add(sp)
        for k in range(int(st / step), min(n, int((st + du) / step))):
            ref[k].add(sp)

    hyp = [set() for _ in range(n)]
    hyp_spk = set()
    unparsed = 0
    for line in open(art, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            rng, sp = line.split(" speaker_", 1)
            a, b = rng.split("--")
            a, b = float(a), float(b)
        except ValueError:
            unparsed += 1
            continue
        sp = "speaker_" + sp.split()[0]
        hyp_spk.add(sp)
        for k in range(int(a / step), min(n, int(b / step))):
            hyp[k].add(sp)

    co = collections.Counter()
    for r, h in zip(ref, hyp):
        for a in r:
            for b in h:
                co[(a, b)] += 1
    used_h, used_r, m = set(), set(), {}
    for (r, h), c in sorted(co.items(), key=lambda kv: -kv[1]):
        if r in used_r or h in used_h or c == 0:
            continue
        m[h] = r
        used_h.add(h)
        used_r.add(r)

    miss = fa = conf = exact = present_ok = speech = overlap = 0
    for r, h in zip(ref, hyp):
        hh = {m[x] for x in h if x in m}
        if r:
            speech += 1
            if len(r) > 1:
                overlap += 1
        if r and not hh:
            miss += 1
        elif hh and not r:
            fa += 1
        elif r and hh:
            if r == hh:
                exact += 1
            else:
                conf += 1
        if r and bool(r) == bool(hh):
            present_ok += 1

    den = max(1, speech)
    print("audio %.0f s | reference speech %.0f s (%.1f %%, %.1f %% of it overlapped) | ref speakers %d, answered %d"
          % (dur, speech * step, 100.0 * speech / n, 100.0 * overlap / max(1, speech), len(ref_spk), len(hyp_spk)))
    print("speaker mapping learned from the audio: %s"
          % (", ".join("%s->%s" % (k, v) for k, v in sorted(m.items())) or "none"))
    print("of the frames with reference speech: exact set %d, wrong/confused %d, missed (silence answered) %d, false speech %d"
          % (exact, conf, miss, fa))
    print("frame error (miss+conf+fa)/ref = %.1f %%; presence-only (the ceiling for a diarizer that reports one "
          "voice per frame) = %.1f %%" % (100.0 * (miss + conf + fa) / den, 100.0 * (speech - present_ok) / den))
    if unparsed:
        print("NOTE: %d artifact line(s) did not parse as 'start -- end speaker_NN' and were ignored" % unparsed)
    if hyp_spk and len(hyp_spk) != len(ref_spk):
        print("NOTE: speaker count answered %d, reference is %d -- the layer never invents a headcount, so read the "
              "permutation as partial" % (len(hyp_spk), len(ref_spk)))


if __name__ == "__main__":
    main()
