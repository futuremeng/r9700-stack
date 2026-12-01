#!/usr/bin/env python3
"""tests/test_asr_scorers.py -- the two scorers behind the perception-layer claims, tested with fixtures whose
truth is known by construction.

Why these have tests and the models do not: everything else in the perception layer reports numbers a human can
see (wall seconds, rt), but these two turn a corpus into a verdict -- "the expensive ASR profile is the accurate
one", "the diarizer recovers 80 % of who-spoke-when". A scorer with an off-by-one, a mapping that silently
matches nothing, or a missing artifact read as silence turns the verdict around and nothing downstream notices.
"""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave

REPO = pathlib.Path(__file__).resolve().parent.parent


FAILS = [0]


def ck(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else "  " + str(extra)[:400]))
    if not cond:
        FAILS[0] += 1


def wav_at(path, seconds, rate=16000):
    w = wave.open(str(path), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(b"\x00\x00" * int(seconds * rate))
    w.close()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


print("--- diarize-score: a fixture whose truth is known frame by frame")
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    meet = tdp / "meet.wav"
    wav_at(meet, 2.0)
    (tdp / "ref.rttm").write_text(
        "SPEAKER m 1 0.00 1.00 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER m 1 1.00 1.00 <NA> <NA> B <NA> <NA>\n"
        "SPEAKER m 1 1.50 0.50 <NA> <NA> A <NA> <NA>\n", encoding="utf-8")
    art = tdp / "hyp.diar.txt"

    art.write_text("0.000 -- 1.000 speaker_00\n1.000 -- 2.000 speaker_01\n", encoding="utf-8")
    r = run([sys.executable, "bench/diarize-score.py", str(art), str(tdp / "ref.rttm"), str(meet)])
    o = r.stdout
    ck("exact 150 frames, confused 50, nothing missed",
       "exact set 150, wrong/confused 50, missed (silence answered) 0, false speech 0" in o, o)
    ck("frame error 25.0 % (the overlapped half of one segment, where one voice per frame is not enough)",
       "frame error (miss+conf+fa)/ref = 25.0 %" in o, o)
    ck("presence-only error 0.0 % -- the ceiling is printed next to the number",
       "voice per frame) = 0.0 %" in o, o)
    ck("overlap is reported as a share of reference speech (1.0 s overlapped in 2.0 s of speech)",
       "reference speech 2 s (99.5 %, 25.0 % of it overlapped)" in o, o)
    ck("the label mapping was learned, not assumed", "speaker_00->A, speaker_01->B" in o, o)

    art.write_text("", encoding="utf-8")
    r = run([sys.executable, "bench/diarize-score.py", str(art), str(tdp / "ref.rttm"), str(meet)])
    ck("an empty answer scores 100 % frame error rather than 0",
       "frame error (miss+conf+fa)/ref = 100.0 %" in r.stdout, r.stdout)

    art.write_text("0.000 -- 1.000 speaker_00\ngarbage line\n", encoding="utf-8")
    r = run([sys.executable, "bench/diarize-score.py", str(art), str(tdp / "ref.rttm"), str(meet)])
    ck("an artifact line that does not parse is reported, not dropped silently",
       "did not parse" in r.stdout and "1 artifact line" in r.stdout, r.stdout)

    art.write_text("0.000 -- 2.000 speaker_00\n", encoding="utf-8")
    r = run([sys.executable, "bench/diarize-score.py", str(art), str(tdp / "ref.rttm"), str(meet)])
    ck("a wrong headcount is called out", "speaker count answered 1, reference is 2" in r.stdout, r.stdout)

print("--- asr-score: character error against a manifest, in manifest order")
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    (tdp / "refs.tsv").write_text(
        "/x/a.wav\t你好世界\tzh\t1.0\n/x/b.wav\t显存预算\tmandarin\t1.0\n", encoding="utf-8")
    # punctuated on purpose: the comparison is about characters, and a profile that adds punctuation must not
    # be scored as wrong for having added it
    (tdp / "sensevoice-clip1.asr.txt").write_text("0.0 -- 1.0: 你好，世界。\n", encoding="utf-8")
    (tdp / "sensevoice-clip2.asr.txt").write_text("0.0 -- 1.0: 显存预算\n", encoding="utf-8")
    (tdp / "firered-clip1.asr.txt").write_text("0.0 -- 1.0: 你好事界\n", encoding="utf-8")
    # clip2 left missing on purpose: the scorer has to say so instead of quietly scoring it as silence
    (tdp / "journal.jsonl").write_text(
        json.dumps({"task": "asr", "engine": "sensevoice", "wall_s": 1.0, "audio_s": 2.0}) + "\n" +
        json.dumps({"task": "asr", "engine": "sensevoice", "wall_s": 1.0, "audio_s": 2.0}) + "\n" +
        json.dumps({"task": "asr", "engine": "firered", "wall_s": 2.0, "audio_s": 2.0}) + "\n", encoding="utf-8")
    r = run([sys.executable, "bench/asr-score.py", str(tdp), str(tdp / "score.txt"), "sensevoice firered"])
    out = (tdp / "score.txt").read_text(encoding="utf-8")
    def row(name):
        return next((l for l in out.splitlines() if l.startswith(name)), "")
    # sensevoice: 0 errors over 8 reference characters (4 + 4), the first artifact punctuated and all
    ck("a clean profile with punctuation added still scores 0 errors over 8 characters",
       "0 / 8" in row("sensevoice") and "0.0%" in row("sensevoice"), row("sensevoice"))
    # firered: 1 substitution in clip1 plus the whole 4-character reference of the missing clip2 artifact
    ck("one substitution plus a missing artifact is 5 errors over 8 characters (62.5 %)",
       "5 / 8" in row("firered") and "62.5%" in row("firered"), row("firered"))
    ck("a missing artifact is announced, not absorbed",
       "MISSING ARTIFACTS scored as all-error" in out and "firered-clip2.asr.txt" in out, out)
    ck("per-label breakdown appears when the manifest carries labels",
       "by label" in out and "mandarin" in out, out)
    ck("wall and audio seconds come from the journal, not from the manifest (sensevoice 4.0 s audio in 2.0 s)",
       "4.0 / 2.0      (2.0x with every wake paid)" in out, out)
    ck("the per-label split keeps each label's own denominator",
       "zh                 sensevoice 0.0% (0/4)  firered 25.0% (1/4)" in out, out)

print("failures:", FAILS[0])
sys.exit(1 if FAILS[0] else 0)
