#!/usr/bin/env python3
"""tools/speech-sample.py -- turn a parquet-sharded speech dataset into the thing this repo's ASR bench needs:
short wav files plus a manifest of "<wav>\\t<reference text>", and a printout of what the corpus actually says
about itself (accent/dialect/length), because a measurement over a corpus nobody looked at is a guess.

KeSpeech (HF `TwinkStart/KeSpeech`, test split, one shard ~437 MB) is the corpus this box fetched: real
recordings on a mobile app, transcripts included, with accent/dialect labels -- the only axis on which the
fetched FireRedASR2 profile claims an advantage over the default profile that this machine can test at all.
Audio is decoded via libsndfile (`soundfile`, installed with pip --target ~/opt/pylibs so the engine's venv
stays untouched); no ffmpeg and no torchaudio exist on this box.

  PYTHONPATH=$HOME/opt/pylibs ~/venv-r9700/bin/python3 tools/speech-sample.py \\
      --parquet ~/dl/kespeech-test-00000.parquet --out ~/models/percept/corpus/kespeech --n 60

Writes <out>/NNN-<id>.wav and <out>/manifest.tsv (path, text, plus a label column for the record), and prints
the schema it found and the label distribution it sampled, so the bench line can say what it scored on.
"""
import argparse
import collections
import json
import pathlib
import sys
import wave

# Same rule as tools/meeting-corpus.py: a missing dependency is a main() problem with a specific message, not an
# import-time exit that makes the module untestable.
try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None
try:
    import soundfile as sf
except ImportError:
    sf = None

TEXT_KEYS = ("text", "transcription", "transcript", "sentence", "reference", "asr_text", "label")
AUDIO_KEYS = ("audio", "speech", "wav", "file", "sound")
ID_KEYS = ("id", "utt", "uid", "session_id", "speaker", "name")
LABEL_KEYS = ("accent", "dialect", "language", "lang", "category", "task", "subset", "split")


def pick(cols, keys):
    low = {c.lower(): c for c in cols}
    for k in keys:
        if k in low:
            return low[k]
    for c in cols:
        if any(k in c.lower() for k in keys):
            return c
    return None


def write_wav(path, data, rate):
    """16-bit mono PCM wav at the corpus's own rate: serve/percept.sh resamples to the 16 kHz the models want,
    and says so -- which is the honest path, because that resample is part of what a real run pays."""
    w = wave.open(str(path), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(data.tobytes())
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--min-seconds", type=float, default=1.5)
    args = ap.parse_args()
    if pq is None:
        sys.exit("pyarrow is needed to read the corpus (it is in ~/venv-r9700; run this with that interpreter)")
    if sf is None:
        sys.exit("soundfile is needed: pip install --target ~/opt/pylibs soundfile, then PYTHONPATH=$HOME/opt/pylibs")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(args.parquet)
    cols = [c for c in f.schema_arrow.names]
    print("columns:", cols)

    text_c, audio_c = pick(cols, TEXT_KEYS), pick(cols, AUDIO_KEYS)
    id_c, label_c = pick(cols, ID_KEYS), pick(cols, LABEL_KEYS)
    if not text_c or not audio_c:
        sys.exit(f"could not find text/audio columns among {cols}")
    print(f"using text={text_c} audio={audio_c} id={id_c} label={label_c}")

    by_label = collections.defaultdict(list)
    seen = 0
    for batch in f.iter_batches(batch_size=64):
        d = batch.to_pydict()
        for i in range(len(d[text_c])):
            seen += 1
            by_label[d[label_c][i] if label_c else "-"].append(
                (d[audio_c][i], d[text_c][i], str(d[id_c][i]) if id_c else str(seen)))
        if sum(len(v) for v in by_label.values()) > 4000:
            break

    # Round-robin over the labels rather than taking the first N rows: a shard is recorded by speaker in
    # blocks, so the first 60 rows would be a handful of accents and the measurement would silently be about
    # those accents.
    chosen, round_i = [], 0
    while len(chosen) < args.n:
        progressed = False
        for lab in sorted(by_label):
            rows = by_label[lab]
            if round_i < len(rows):
                chosen.append((lab, rows[round_i]))
                progressed = True
                if len(chosen) >= args.n:
                    break
        if not progressed:
            break
        round_i += 1

    manifest, used = [], collections.Counter()
    for k, (lab, (audio, text, uid)) in enumerate(chosen):
        raw = audio.get("bytes") if isinstance(audio, dict) else audio
        if not raw:
            continue
        import io
        try:
            data, rate = sf.read(io.BytesIO(raw), dtype="int16")
        except Exception as e:
            print(f"  skip {uid}: {e}")
            continue
        if getattr(data, "ndim", 1) > 1:
            data = data[:, 0]
        sec = len(data) / float(rate)
        if not (args.min_seconds <= sec <= args.max_seconds):
            continue
        p = out / ("%03d-%s.wav" % (len(used), uid.replace("/", "_")))
        write_wav(p, data, rate)
        manifest.append("%s\t%s\t%s\t%.2f" % (p, text, lab, sec))
        used[lab] += 1

    (out / "manifest.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    tot = sum(1 for _ in manifest)
    secs = sum(float(l.split("\t")[3]) for l in manifest)
    print("scanned %d rows, wrote %d utterances (%.1f s of audio) -> %s/manifest.tsv" % (seen, tot, secs, out))
    print("label mix:", json.dumps(dict(used), ensure_ascii=False))


if __name__ == "__main__":
    main()
