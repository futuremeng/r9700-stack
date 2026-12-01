#!/usr/bin/env python3
"""tests/test_corpus_tools.py -- the corpus readers behind the real-audio measurements.

These are tested because they decide what a measurement is *about*. The TextGrid reader already produced one
bad number on this box: empty-text intervals are gaps, and a loop gated on "segments kept" instead of "intervals
read" walked off the end of a tier and swallowed the next ones -- a 6-speaker meeting parsed as 2 speakers with
"100 % of speech overlapped", which reads like a property of the corpus and is a property of the parser.

  python3 tests/test_corpus_tools.py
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
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else "  " + str(extra)[:500]))
    if not cond:
        FAILS[0] += 1


LONG = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 20
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "A-M"
        xmin = 0
        xmax = 20
        intervals: size = 4
        intervals [1]:
            xmin = 0
            xmax = 2
            text = ""
        intervals [2]:
            xmin = 2
            xmax = 6
            text = "第一段<sil>话"
        intervals [3]:
            xmin = 6
            xmax = 12
            text = ""
        intervals [4]:
            xmin = 12
            xmax = 14
            text = "第二段"
    item [2]:
        class = "IntervalTier"
        name = "B-F"
        xmin = 0
        xmax = 20
        intervals: size = 2
        intervals [1]:
            xmin = 4
            xmax = 5
            text = "插入"
        intervals [2]:
            xmin = 16
            xmax = 19
            text = "另一句"
'''

SHORT = '''File type = "ooTextFile"
Object format = "TextGrid"

0
20
<exists>
2
1
"IntervalTier"
"A"
0
20
3
0
2
""
2
6
"甲"
6
20
""
2
"IntervalTier"
"B"
0
20
1
4
5
"乙"
'''


def py_with_audio():
    """An interpreter that can import soundfile: the corpus tools need a decoder this box has no ffmpeg for."""
    v = pathlib.Path.home() / "venv-r9700" / "bin" / "python3"
    env = {**__import__("os").environ, "PYTHONPATH": str(pathlib.Path.home() / "opt" / "pylibs")}
    for cand in (str(v), sys.executable):
        if subprocess.run([cand, "-c", "import soundfile"], env=env, capture_output=True).returncode == 0:
            return cand
    return sys.executable


def load(mod):
    import importlib.util
    spec = importlib.util.spec_from_file_location(mod.replace("-", "_"), REPO / "tools" / (mod + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


print("--- meeting-corpus.py: the TextGrid reader")
mc = load("meeting-corpus")
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    (tdp / "long.TextGrid").write_text(LONG, encoding="utf-8")
    (tdp / "short.TextGrid").write_text(SHORT, encoding="utf-8")
    tiers = mc.parse_textgrid(tdp / "long.TextGrid")
    ck("long form: both tiers found", [t for t, _ in tiers] == ["A-M", "B-F"], str(tiers))
    ck("empty-text gaps are dropped but still counted, so a tier ends where it ends",
       len(tiers[0][1]) == 2 and len(tiers[1][1]) == 2, str(tiers))
    ck("the second tier's text did not get swallowed by the first tier",
       tiers[0][1][0][2] == "第一段话" and tiers[1][1][0][2] == "插入", str(tiers))
    ck("the first tier's 2-6 s window does contain the other tier's 4-5 s speech (cross-talk)",
       tiers[0][1][0][:2] == (2.0, 6.0) and tiers[1][1][0][:2] == (4.0, 5.0), str(tiers))
    ck("<sil> inside a segment is stripped from the reference text",
       "<sil>" not in tiers[0][1][0][2], tiers[0][1][0][2])
    ck("times are floats", tiers[0][1][1] == (12.0, 14.0, "第二段"), str(tiers[0][1]))
    stiers = mc.parse_textgrid(tdp / "short.TextGrid")
    ck("short form parses too", [t for t, _ in stiers] == ["A", "B"] and len(stiers[0][1]) == 1
       and len(stiers[1][1]) == 1, str(stiers))

print("--- meeting-corpus.py: end to end on a wav the box can synthesize")
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    src = tdp / "meet.wav"
    w = wave.open(str(src), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"\x00\x00" * 20 * 16000)
    w.close()
    (tdp / "g.TextGrid").write_text(LONG, encoding="utf-8")
    env = {**__import__("os").environ, "PYTHONPATH": str(pathlib.Path.home() / "opt" / "pylibs")}
    r = subprocess.run([py_with_audio(), "tools/meeting-corpus.py", "--flac", str(src), "--textgrid",
                        str(tdp / "g.TextGrid"), "--out", str(tdp / "out")],
                       capture_output=True, text=True, cwd=REPO, timeout=180, env=env)
    man = (tdp / "out" / "manifest.tsv")
    lines = man.read_text(encoding="utf-8").splitlines() if man.exists() else []
    ck("runs on any libsndfile-decodable input (the flag is named for what the corpus ships)",
       r.returncode == 0, (r.stderr or r.stdout)[:300])
    ck("reports the corpus to itself: speakers, speech seconds, overlap share",
       "tiers with speech: 2 (A-M B-F)" in r.stdout and "% of that overlapped" in r.stdout, r.stdout)
    ck("a mono source is reported as mono, not as 0 channels",
       "1 channel(s)" in r.stdout, r.stdout.splitlines()[0])
    ck("manifest rows are wav, text, speaker, seconds", len(lines) == 3 and len(lines[0].split("\t")) == 4,
       str(lines))
    ck("every slice named in the manifest exists", all(pathlib.Path(l.split("\t")[0]).exists() for l in lines),
       str(lines))
    ck("the length window is respected", all(1.2 <= float(l.split("\t")[3]) <= 15.0 for l in lines), str(lines))
    # LONG: A-M 2-6 s holds B-F's 4-5 s speech inside it, so that slice is cross-talk; A-M 12-14 and B-F 16-19
    # are alone in their windows. B-F 4-5 is below the 1.2 s floor and is not a slice at all.
    solo_path = tdp / "out" / "manifest.solo.tsv"
    solo = solo_path.read_text(encoding="utf-8").splitlines() if solo_path.exists() else []
    ck("cross-talk is counted out loud, per slice",
       "cross-talk: 1 of 3 slices (33.3 %)" in r.stdout, r.stdout)
    ck("the clean subset is written separately, and it excludes the overlapped slice",
       len(solo) == 2 and all("第一段话" not in l for l in solo), str(solo))

print("--- speech-sample.py (needs pyarrow + soundfile; skipped when they are absent)")
venv = pathlib.Path.home() / "venv-r9700" / "bin" / "python3"
probe = subprocess.run([str(venv) if venv.exists() else sys.executable, "-c",
                        "import pyarrow, soundfile"], capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(pathlib.Path.home() / "opt" / "pylibs")})
if probe.returncode != 0:
    print("  skip  pyarrow/soundfile unavailable in this environment:", probe.stderr.strip().splitlines()[-1:])
else:
    py = str(venv) if venv.exists() else sys.executable
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        prep = subprocess.run([py, "-c", """
import io, wave, pyarrow as pa, pyarrow.parquet as pq
def wav(sec=2.0):
    b = io.BytesIO(); w = wave.open(b, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(b"\\x00\\x01" * int(sec * 16000)); w.close(); return b.getvalue()
rows = [dict(ID="u%d" % i, Text="句子 %d" % i, Dialect=["Mandarin", "Southwestern"][i % 2],
             audio={"bytes": wav(), "path": "u%d.wav" % i}) for i in range(6)]
pq.write_table(pa.Table.from_pylist(rows), "mini.parquet")
"""], cwd=tdp, capture_output=True, text=True,
            env={**__import__("os").environ, "PYTHONPATH": str(pathlib.Path.home() / "opt" / "pylibs")})
        ck("fixture parquet written", prep.returncode == 0, prep.stderr[:300])
        r = subprocess.run([py, "tools/speech-sample.py", "--parquet", str(tdp / "mini.parquet"),
                            "--out", str(tdp / "out"), "--n", "6"], capture_output=True, text=True, cwd=REPO,
                           timeout=180,
                           env={**__import__("os").environ, "PYTHONPATH": str(pathlib.Path.home() / "opt" / "pylibs")})
        man = (tdp / "out" / "manifest.tsv")
        lines = man.read_text(encoding="utf-8").splitlines() if man.exists() else []
        ck("columns are detected and reported", "using text=Text audio=audio id=ID label=Dialect" in r.stdout,
           r.stdout + r.stderr)
        ck("sampled across labels rather than down the first rows",
            '"Mandarin": 3, "Southwestern": 3' in r.stdout, r.stdout)
        ck("manifest shape matches what bench/asr-profile-compare.sh reads",
            len(lines) == 6 and len(lines[0].split("\t")) == 4, str(lines))

print("--- meeting-record.py cuts turn-length segments at their own silence")
import array
import math
import random
import wave


def tone_wav(path, secs, gaps, rate=8000, noise=0):
    a = array.array("h")
    random.seed(7)
    for i in range(int(secs * rate)):
        t = i / rate
        quiet = any(g[0] <= t < g[1] for g in gaps)
        if quiet and noise:
            a.append(random.randint(-noise, noise))
        elif quiet:
            a.append(0)
        else:
            a.append(int(12000 * math.sin(2 * math.pi * 300 * t)))
    w = wave.open(str(path), "wb")
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(a.tobytes()); w.close()


with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    import importlib.util
    spec = importlib.util.spec_from_file_location("mr", REPO / "tools" / "meeting-record.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    rate = 8000
    gaps = [(9.0, 10.0), (25.5, 26.2), (41.0, 42.5)]
    wav = tdp / "synth.wav"
    tone_wav(wav, 60.0, gaps)
    cuts = mr.split_points(wav, 0.0, 60.0, rate, 20.0)
    ck("every cut lands inside a real silence, never inside the tone",
       cuts and all(any(g[0] <= c < g[1] for g in gaps) for c in cuts), cuts)
    cuts12 = mr.split_points(wav, 0.0, 60.0, rate, 12.0)
    pieces = [0.0] + sorted(cuts12) + [60.0]
    spans = [pieces[i + 1] - pieces[i] for i in range(len(pieces) - 1)]
    ck("it uses every silence it finds when the cap demands more cuts", len(cuts12) > len(cuts), (cuts, cuts12))
    ck("and it reports honestly rather than inventing a cut: with only three silences, some pieces stay over the cap",
       max(spans) > 12.0 and len(cuts12) == 3, (cuts12, spans))
    ck("no stubs: no piece comes out under half the cap", min(spans) >= 6.0, spans)

    # enough silence that every piece CAN respect the cap without creating a stub
    dense = tdp / "dense.wav"
    dgaps = [(i * 8.0 + 6.0, i * 8.0 + 6.6) for i in range(7)]
    tone_wav(dense, 62.0, dgaps)
    cd = mr.split_points(dense, 0.0, 62.0, rate, 12.0)
    pd = [0.0] + sorted(cd) + [62.0]
    ck("with enough silence, every piece respects the cap",
       max(pd[i + 1] - pd[i] for i in range(len(pd) - 1)) <= 12.0 + 1e-6,
       ["cut %.1f" % x for x in cd] + ["piece %.1f" % (pd[i + 1] - pd[i]) for i in range(len(pd) - 1)])

    loud = tdp / "loud.wav"
    tone_wav(loud, 20.0, [])
    ck("a segment with no silence gets no cut (the tool does not chop words)",
       mr.split_points(loud, 0.0, 20.0, rate, 5.0) == [], mr.split_points(loud, 0.0, 20.0, rate, 5.0))

    # a room that never goes truly silent: the same gaps, but filled with a noise floor. Silence has to mean quiet
    # in absolute terms as well as relative to the segment's own loudest frame, or a far-field track gets chopped
    # into noise -- the first attempt asked for whichever bar was higher (max) and did exactly that.
    noisy = tdp / "noisy.wav"
    tone_wav(noisy, 60.0, gaps, noise=900)
    # a noise floor around -31 dBFS. The strict pair refuses it (the floor line sits at -40 dBFS), which is what
    # the absolute floor is for; the shipped pair accepts it, which is the trade the shipped default makes on
    # measured real audio (nothing regressed, worst-case timestamp error 12.3 s -> 4.5 s).
    strict = mr.split_points(noisy, 0.0, 60.0, rate, 12.0, drop_db=25.0, floor_db=-40.0)
    ck("the strict pair will not chop a room's noise floor into pieces",
       strict == [], strict)
    ck("silence needs both bars, so a loose relative bar alone still cannot chop it under the strict pair",
       mr.split_points(noisy, 0.0, 60.0, rate, 12.0, drop_db=8.0, floor_db=-40.0) == [],
       mr.split_points(noisy, 0.0, 60.0, rate, 12.0, drop_db=8.0, floor_db=-40.0))
    ck("the shipped pair does cut the same file (its floor line is -30 dBFS): stated, not hidden",
       len(mr.split_points(noisy, 0.0, 60.0, rate, 12.0)) >= 2,
       mr.split_points(noisy, 0.0, 60.0, rate, 12.0))

print("--- meeting-record.py reads the diarizer's artifact, not a hope")
import importlib.util
spec = importlib.util.spec_from_file_location("mr", REPO / "tools" / "meeting-record.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    art = tdp / "diar.txt"
    art.write_text("118.0688--121.1520 speaker_01\n12.0--15.5 speaker_00\n"
                   "some line that is not a segment\n60.0--61.0 speaker_02\n", encoding="utf-8")
    rows = mr.parse_diar(art)
    ck("three segments parsed, junk line skipped, sorted by start",
       [r[0] for r in rows] == [12.0, 60.0, 118.0688] and len(rows) == 3, rows)
    ck("the speaker label survives exactly as the diarizer wrote it",
       rows[2][2] == "speaker_01", rows)
    ck("a boundary under the minimum is filtered by the caller's rule, not silently by the parser",
       [r for r in rows if r[1] - r[0] >= 1.0] == [r for r in rows if r[1] - r[0] >= 1.0][:3] and
       len([r for r in rows if r[1] - r[0] >= 1.5]) == 2, rows)

print("failures:", FAILS[0])
sys.exit(1 if FAILS[0] else 0)
