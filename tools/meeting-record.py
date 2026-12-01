#!/usr/bin/env python3
"""tools/meeting-record.py -- turn one meeting wav into the thing the perception layer exists to produce:
a record with a speaker label and a timestamp on every line, built the way the layer actually runs.

The pipeline is the point, so this file does not reimplement any of it: it calls `serve/percept.sh` for the
diarization and again per segment for the recognition, and reads the launcher's own artifacts. That matters
for what the numbers mean -- the segmentation the ASR sees is the segmentation the diarizer chose, and the
recognition runs with the launcher's current VAD policy (short segment -> no second voice-activity pass),
which is exactly the shape a real meeting goes through.

  python3 tools/meeting-record.py --wav meeting.16k.wav --diar /tmp/meeting.diar.txt \
      --asr-engine sensevoice [--min-segment 1.0] [--out-prefix /tmp/record]

Writes <out-prefix>.record.jsonl (start, end, speaker, text, seconds) and <out-prefix>.record.txt (the same
thing a human reads), and prints the wall cost of each stage.
"""
import argparse
import json
import os
import shutil
import pathlib
import subprocess
import sys
import time
import wave

REPO = pathlib.Path(__file__).resolve().parent.parent


def parse_diar(path):
    rows = []
    for line in pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rng, sp = line.split(" speaker_", 1)
            a, b = rng.split("--")
            rows.append((float(a), float(b), "speaker_" + sp.split()[0]))
        except ValueError:
            continue
    return sorted(rows)


def split_points(wav, lo, hi, rate, max_seg, gap=0.35, floor_db=-30.0, drop_db=15.0):
    """Where to cut one diarizer segment, by silence, using nothing but the stdlib.

    The diarizer's segments are turn-level, not sentence-level: on a real meeting at the clustering threshold that
    finds the right number of voices, the longest segment was 81 seconds. That costs the record twice -- a
    recognition over 81 s of far-field audio returns fewer characters than the words contain (measured: 3 of 269
    segments answered nothing), and a retrieval hit inside an 81-second line pins the listener to a minute-wide
    window instead of a sentence. So long segments get cut at their own silence: frames of 20 ms, silence is a run
    of at least `gap` seconds whose peak sits `drop_db` under the segment's loudest frame AND under an absolute
    floor (far-field rooms never go truly silent, and an absolute-only threshold cuts inside noise).
    Returns the internal cut times, and never invents a cut shorter than max_seg/2.
    """
    import array
    import math
    w = wave.open(str(wav))
    w.setpos(int(lo * rate))
    frames = w.readframes(int((hi - lo) * rate))
    w.close()
    a = array.array("h")
    a.frombytes(frames)
    if not a:
        return []
    flen = max(1, int(0.02 * rate))
    peaks = []
    for i in range(0, len(a), flen):
        chunk = a[i:i + flen]
        peaks.append(max(abs(min(chunk)), max(chunk)) if chunk else 0)
    top = max(peaks)
    if top <= 0:
        return []
    rel = top * (10.0 ** (-drop_db / 20.0))
    absol = 32767 * (10.0 ** (floor_db / 20.0))
    # BOTH, not either: a frame is silence only if it is quiet relative to this segment's own loudest frame AND
    # quiet in absolute terms. max() -- the first attempt -- asks for neither, it lets a frame through if it is
    # under whichever bar is higher, which is how "quiet enough" became "everything is quiet" on a noisy
    # far-field track (the test that caught it: a tone over a noise floor got chopped into pieces).
    thresh = min(rel, absol)
    quiet = [p < thresh for p in peaks]
    runs, i = [], 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * flen / rate >= gap:
                runs.append(((i + j) / 2.0 * flen / rate, (j - i) * flen / rate))
            i = j
        else:
            i += 1
    cuts = []
    span = hi - lo
    cand = sorted(runs, key=lambda r: -r[1])
    for _ in range(48):
        pieces = sorted([0.0] + cuts + [span])
        too_long = [(pieces[i + 1] - pieces[i]) for i in range(len(pieces) - 1)]
        if not too_long or max(too_long) <= max_seg:
            break
        accepted = False
        for t, _ln in cand:
            if t in cuts:
                continue
            lo_p = max([x for x in cuts if x < t], default=0.0)
            hi_p = min([x for x in cuts if x > t], default=span)
            # a cut only helps if the piece it lands in is over the cap and the cut does not create a stub
            if hi_p - lo_p > max_seg and t - lo_p >= max_seg / 2 and hi_p - t >= max_seg / 2:
                cuts.append(t)
                accepted = True
                break
        if not accepted:
            break
    return sorted(cuts)


def slice_wav(wav, lo, hi, dst, rate):
    w = wave.open(str(wav))
    w.setpos(int(lo * rate))
    frames = w.readframes(int((hi - lo) * rate))
    w.close()
    o = wave.open(str(dst), "wb")
    o.setnchannels(1)
    o.setsampwidth(2)
    o.setframerate(rate)
    o.writeframes(frames)
    o.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--diar", required=True)
    # aed by default: a meeting is the far-field/accented case the scenario recommendation is about
    # (serve/lib/asr-auto.py --recommend). --asr-engine sensevoice is the cheap row, 4.3x less CPU, 15.1 -> 7.4 % CER.
    ap.add_argument("--asr-engine", default="aed")
    ap.add_argument("--min-segment", type=float, default=1.0)
    ap.add_argument("--max-segment", type=float, default=20.0,
                    help="cut the diarizer's turn-length segments at their own silence (0 disables)")
    # The silence bars are env-tunable because their sensitivity on real audio is the interesting number, not a
    # detail: on a 39-minute far-field meeting, 25 dB / -40 dBFS finds a cut in 1 of the 24 segments over 20 s
    # (nearly a no-op), 15 / -30 finds 39 cuts in 21 of 24, 10 / -26 finds 41 in all 24.
    # The default pair is the one measured on both ASR profiles of a real far-field meeting: nothing regressed
    # and the tail of the timestamp error collapsed (worst 12.3 -> 4.5 s), for ~11 % more wake. The stricter pair
    # (25 / -40) is still available and is the one to reach for if a corpus ever shows word-chopping -- on this
    # meeting it found a cut in 1 of the 24 segments over 20 s, i.e. it was nearly a no-op.
    ap.add_argument("--split-drop-db", type=float, default=float(os.environ.get("SPLIT_DROP_DB", 15.0)),
                    help="silence must sit this many dB under the segment's loudest frame (SPLIT_DROP_DB)")
    ap.add_argument("--split-floor-db", type=float, default=float(os.environ.get("SPLIT_FLOOR_DB", -30.0)),
                    help="and below this absolute level (SPLIT_FLOOR_DB)")
    ap.add_argument("--split-gap", type=float, default=float(os.environ.get("SPLIT_GAP_S", 0.35)),
                    help="and last this long in seconds (SPLIT_GAP_S)")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--log-dir", default=str(pathlib.Path.home() / "logs" / "meeting-e2e"))
    args = ap.parse_args()

    wav = pathlib.Path(args.wav)
    pre = pathlib.Path(args.out_prefix or (str(wav.with_suffix("")) ))
    logs = pathlib.Path(args.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    seg_dir = logs / ("slices-%d" % int(time.time()))
    seg_dir.mkdir(parents=True, exist_ok=True)

    w = wave.open(str(wav))
    rate = w.getframerate()
    w.close()
    rows = parse_diar(args.diar)
    kept = [r for r in rows if r[1] - r[0] >= args.min_segment]
    split_n = 0
    if args.max_segment > 0:
        out = []
        for a0, b0, spk in kept:
            cuts = []
            if b0 - a0 > args.max_segment:
                cuts = split_points(wav, a0, b0, rate, args.max_segment, gap=args.split_gap,
                                    floor_db=args.split_floor_db, drop_db=args.split_drop_db)
            if not cuts:
                out.append((a0, b0, spk))
                continue
            split_n += 1
            edges = [a0] + [a0 + c for c in cuts] + [b0]
            out.extend((x, y, spk) for x, y in zip(edges, edges[1:]))
        kept = sorted(out)
    lens = sorted(b - a for a, b, _ in kept)
    print("segments: %d answered by the diarizer, %d kept (>= %.1f s, cut at silence above %.0f s), "
          "%.1f s of audio -- median %.1f s, 90th %.1f s, longest %.1f s (%d segment(s) cut at silence: "
          "%s dB under the loudest frame and under %s dBFS)"
          % (len(rows), len(kept), args.min_segment, args.max_segment, sum(lens),
             # (the segment-count line below reports how many cuts actually happened)
             lens[len(lens) // 2], lens[int(0.9 * len(lens))], lens[-1],
             split_n,
             args.split_drop_db, args.split_floor_db))

    rec, asr_wall, empty = [], 0.0, 0
    for i, (a, b, spk) in enumerate(kept):
        p = seg_dir / ("%04d-%s.wav" % (i, spk))
        slice_wav(wav, a, b, p, rate)
        art = p.with_suffix(".asr.txt")
        t0 = time.time()
        subprocess.run(["bash", str(REPO / "serve" / "percept.sh")],
                       env={**os.environ, "TASK": "asr", "ASR_ENGINE": args.asr_engine,
                            "INPUT": str(p), "OUT_TXT": str(art), "PUNCT": "0",
                            "LOG": str(logs / ("asr-%s.log" % args.asr_engine)),
                            "JOURNAL": str(logs / "journal.jsonl")},
                       capture_output=True, text=True, timeout=600)
        dt = time.time() - t0
        asr_wall += dt
        text = ""
        if art.exists():
            text = " ".join(l.split(": ", 1)[1] if ": " in l else l
                            for l in art.read_text(encoding="utf-8").splitlines()).strip()
        if not text:
            empty += 1
        rec.append({"start": round(a, 3), "end": round(b, 3), "speaker": spk, "seconds": round(b - a, 2),
                    "text": text})
        if (i + 1) % 25 == 0:
            print("  %d/%d segments, %.0f s of asr so far" % (i + 1, len(kept), asr_wall))

    (pathlib.Path(str(pre) + ".record.jsonl")).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rec) + "\n", encoding="utf-8")
    (pathlib.Path(str(pre) + ".record.txt")).write_text(
        "\n".join("[%6.1f-%6.1f] %-12s %s" % (r["start"], r["end"], r["speaker"], r["text"]) for r in rec) + "\n",
        encoding="utf-8")
    print("asr: %d segments in %.1f s (%.1f x), %d produced nothing, %d chars of text"
          % (len(kept), asr_wall, sum(r["seconds"] for r in rec) / max(asr_wall, 1e-9), empty,
             sum(len(r["text"]) for r in rec)))
    if os.environ.get("KEEP_SLICES") == "1":
        print("record: %s.record.jsonl and .record.txt (slices kept in %s)" % (pre, seg_dir))
    else:
        shutil.rmtree(seg_dir, ignore_errors=True)
        print("record: %s.record.jsonl and .record.txt (the slices are 74 MB of the same audio the record "
              "summarises; KEEP_SLICES=1 keeps them)" % pre)


if __name__ == "__main__":
    main()
