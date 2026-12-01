#!/usr/bin/env python3
"""tools/meeting-corpus.py -- turn one AISHELL-4 meeting into the shape this repo's perception layer consumes,
with the ground truth kept beside it.

Why this corpus: it is the only asset on this box that can test **diarization against truth**. Everything else
this machine has is hand-made (clips concatenated by hand, or synthesized by the box's own TTS), and a diarizer
scored on a hand-made clip sequence is scored on the assumption that the sequence was built the way the model
thinks. AISHELL-4 is far-field Mandarin meeting audio recorded on a conference device, with an RTTM (who spoke
when) and a TextGrid (what was said, by whom, when).

The FLAC is decoded with libsndfile (`soundfile`, installed via `pip install --target ~/opt/pylibs soundfile`):
this box has no ffmpeg and no torchaudio, so that is the only decoder there is. Channel 0 is kept -- the
multichannel device's channels are the same room, and the layer's models want mono 16 kHz.

  PYTHONPATH=$HOME/opt/pylibs ~/venv-r9700/bin/python3 tools/meeting-corpus.py \\
      --flac ~/dl/M_R003S05C01.flac --textgrid ~/dl/M_R003S05C01.TextGrid \\
      --out ~/models/percept/corpus/aishell4/M_R003S05C01
"""
import argparse
import array
import pathlib
import re
import sys
import wave

# Imported loosely on purpose: parse_textgrid is pure stdlib and is unit-tested, so a missing decoder must fail
# in main(), where the message is about the step that needs it, not at import time.
try:
    import soundfile as sf
except ImportError:
    sf = None


def _val(line):
    """Right-hand side of `key = value`, with the quotes and trailing spaces Praat leaves around."""
    return line.split("=", 1)[1].strip().strip('"').strip() if "=" in line else line.strip().strip('"')


def parse_textgrid(path):
    """Praat TextGrid -> [(tier, start, end, text)]. The long form (`class = "IntervalTier"`, `intervals [1]:`)
    is what real corpora ship; the short form is handled too, because some exports use it. Empty-text
    intervals are gaps, not speech, and are dropped; `<sil>` inside a segment is the corpus marking a pause
    mid-utterance, and it is stripped rather than left in the reference text -- the ASR comparison is about
    characters, and no model emits that token."""
    lines = [l.strip() for l in pathlib.Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [l for l in lines if l not in ("", "=")]
    tiers, i = [], 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("class =") and "IntervalTier" in l:
            name = _val(lines[i + 1]) if i + 1 < len(lines) else "?"
            j, n = i + 2, None
            while j < len(lines) and n is None:
                if lines[j].startswith("intervals: size"):
                    n = int(_val(lines[j]))
                    break
                if lines[j].startswith("class ="):
                    break
                j += 1
            # `seen` counts the intervals read, not the ones kept: empty text is a gap, and a loop gated on
            # the kept count walks straight off the end of the tier into the next one (which is how a 6-tier
            # meeting first parsed as 2 tiers, with the tiers it swallowed showing up as 100 % overlap).
            segs, seen = [], 0
            if n is not None:
                j += 1
                while seen < n and j + 2 < len(lines):
                    if lines[j].startswith("xmin"):
                        try:
                            a, b = float(_val(lines[j])), float(_val(lines[j + 1]))
                        except ValueError:
                            break
                        t = _val(lines[j + 2]).replace("<sil>", "").strip()
                        if t:
                            segs.append((a, b, t))
                        seen += 1
                        j += 3
                    else:
                        j += 1
            tiers.append((name, segs))
            i = j
        elif l.strip('"') == "IntervalTier":           # short form (the tier marker is quoted in some exports)
            name = lines[i + 1].strip('"')
            try:
                n = int(lines[i + 4])
            except (ValueError, IndexError):
                n = 0
            j, segs, seen = i + 5, [], 0
            while seen < n and j + 2 < len(lines):
                try:
                    a, b = float(lines[j]), float(lines[j + 1])
                except ValueError:
                    break
                t = lines[j + 2].strip('"').replace("<sil>", "").strip()
                if t:
                    segs.append((a, b, t))
                seen += 1
                j += 3
            tiers.append((name, segs))
            i = j
        else:
            i += 1
    return tiers


def resample(data, rate, target=16000):
    if rate == target:
        return data
    step = rate / float(target)
    out = array.array("h", (data[min(len(data) - 1, int(k * step))] for k in range(int(len(data) / step))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flac", required=True)
    ap.add_argument("--textgrid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-seconds", type=float, default=1.2)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    args = ap.parse_args()
    if sf is None:
        sys.exit("soundfile is needed to decode the corpus audio: "
                 "pip install --target ~/opt/pylibs soundfile, then PYTHONPATH=$HOME/opt/pylibs")

    out = pathlib.Path(args.out)
    (out / "slices").mkdir(parents=True, exist_ok=True)

    data, rate = sf.read(args.flac, dtype="int16")
    ch = 1
    if getattr(data, "ndim", 1) > 1:
        ch = data.shape[1]
        data = data[:, 0]
    mono = resample(data, rate)
    wav = out / "meeting.16k.wav"
    w = wave.open(str(wav), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(mono.tobytes())
    w.close()
    dur = len(mono) / 16000.0
    print("meeting: %s  %.1f s  (source %d Hz, %d channel(s), channel 0 kept)"
          % (wav.name, dur, rate, ch))

    tiers = parse_textgrid(args.textgrid)
    speakers = [t for t, segs in tiers if segs]
    all_segs = [(tier, a, b, x) for tier, segs in tiers for (a, b, x) in segs]
    print("tiers with speech: %d (%s)" % (len(speakers), " ".join(speakers)))

    # Overlap is the honest number to print before any diarization score: pyannote-style segmentation reports
    # one speaker at a time, so every overlapped second is a frame the layer will not get right by construction.
    step = 0.01
    cnt = [0] * int(dur / step + 1)
    for t, a, b, x in all_segs:
        for k in range(int(a / step), min(len(cnt), int(b / step))):
            cnt[k] += 1
    speech = sum(1 for c in cnt if c >= 1)
    overlapped = sum(1 for c in cnt if c >= 2)
    print("reference: %d speech segments, %.1f s of speech (%.1f %% of the room), %.1f %% of that overlapped"
          % (len(all_segs), speech * step, 100.0 * speech / len(cnt), 100.0 * overlapped / max(1, speech)))

    man = []
    for i, (spk, a, b, text) in enumerate(sorted(all_segs, key=lambda r: (r[1], r[2]))):
        if not (args.min_seconds <= b - a <= args.max_seconds):
            continue
        clean = re.sub(r"\s+", "", text)
        if len(clean) < 2:
            continue
        lo, hi = int(a * 16000), min(len(mono), int(b * 16000))
        p = out / "slices" / ("%04d-%s.wav" % (i, spk))
        sw = wave.open(str(p), "wb")
        sw.setnchannels(1)
        sw.setsampwidth(2)
        sw.setframerate(16000)
        sw.writeframes(mono[lo:hi].tobytes())
        sw.close()
        man.append("%s\t%s\t%s\t%.2f" % (p, clean, spk, (hi - lo) / 16000.0))
    (out / "manifest.tsv").write_text("\n".join(man) + "\n", encoding="utf-8")
    tot = sum(float(l.split("\t")[3]) for l in man)
    print("wrote %d slices (%.1f s of speech, longest segment kept <= %.1f s) -> %s"
          % (len(man), tot, args.max_seconds, out / "manifest.tsv"))


if __name__ == "__main__":
    main()
