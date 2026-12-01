#!/usr/bin/env python3
"""tests/test_retrieval.py -- the retrieval scorer, on fixtures whose answers are known by construction.

This is the scorer behind the layer's actual promise ("find the sentence, jump to it"), so a ranking bug here
turns into a claim that the meeting record is searchable when it is not. The fixtures check the three things the
output promises: verbatim findability is reported separately from fuzzy reach, a fuzzy match must land inside the
reference window to count, and the speaker agreement is measured through a learned mapping rather than asserted.

  python3 tests/test_retrieval.py
"""
import json
import pathlib
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
FAILS = [0]


def ck(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else "  " + str(extra)[:400]))
    if not cond:
        FAILS[0] += 1


def load():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rs", REPO / "bench" / "retrieval-score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m = load()
print("--- the similarity is a plain character-bigram Dice, and it says what it means")
ck("identical text scores 1.0", abs(m.dice("咱们的休息区要不要保留", "咱们的休息区要不要保留") - 1.0) < 1e-9)
ck("disjoint text scores 0.0", m.dice("休息区要不要保留", "完全无关的另一些字") == 0.0)
ck("punctuation does not move the score",
   abs(m.dice("那，咱们休息区保留。", "那咱们休息区保留") - 1.0) < 1e-9)
ck("containment ignores length: a probe inside a much longer line still scores near 1",
   m.containment("那咱们休息区保留", "那咱们休息区保留另外说了很多别的话长长长长长") > 0.9)
mid = m.dice("那还是要保留一下这个休息区", "那还是要保证一下这个心理虚")
ck("two substitutions in fourteen characters lands in the middle, not near 1", 0.4 < mid < 0.8, mid)

print("--- the scorer on a record whose truth is known")
with tempfile.TemporaryDirectory() as td:
    tdp = pathlib.Path(td)
    rec = [
        {"start": 0.0, "end": 6.0, "speaker": "speaker_00", "seconds": 6.0, "text": "咱们先说预算的事"},
        {"start": 10.0, "end": 16.0, "speaker": "speaker_01", "seconds": 6.0, "text": "那还是要保留一下这个休息区"},
        {"start": 20.0, "end": 26.0, "speaker": "speaker_00", "seconds": 6.0, "text": "活动三感恩会员一年的支持"},
        {"start": 30.0, "end": 36.0, "speaker": "speaker_02", "seconds": 6.0, "text": "完全无关的另一些字"},
    ]
    (tdp / "record.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rec) + "\n",
                                      encoding="utf-8")
    probes = [
        # verbatim findable, and its window is the line's own
        "那还是要保留一下这个休息区\t10.0\t16.0\tA-M",
        # recognizably the same sentence with substitutions: verbatim must fail, fuzzy must reach it
        "活动三感恩会员一年的支持\t20.0\t26.0\tB-F".replace("会员", "会圆").replace("支持", "支付"),
        # nothing like it in the record: the top-1 must be counted as a miss, not as a weak hit
        "请把这个季度的完整报表发给我\t99.0\t104.0\tC-M",
    ]
    (tdp / "probes.tsv").write_text("\n".join(probes) + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "bench/retrieval-score.py", str(tdp / "record.jsonl"),
                        str(tdp / "probes.tsv"), "--tol", "5", "--examples", "0"],
                       capture_output=True, text=True, cwd=REPO, timeout=120)
    o = r.stdout
    ck("verbatim findability is reported on its own (1 of 3 = 33.3 %)",
       "verbatim findable (the probe appears exactly in some line): 1/3 = 33.3 %" in o, o)
    ck("fuzzy reach counts only matches inside the reference window (2 of 3 = 66.7 %)",
       "fuzzy top-1 inside the reference window:                    2/3 = 66.7 %" in o, o)
    ck("a probe with nothing like it in the record scores zero in the MRR (two rank-1 hits of three probes)",
       "0 = not found): 0.667" in o, o)
    ck("the length-insensitive score is reported separately",
       "containment): top-1 in window 2/3" in o, o)
    ck("boundary error is reported when there is something to report",
       "when found, boundary error" in o, o)
    ck("speaker agreement is measured through a learned mapping",
       "the voice on the winning line is the right voice: 2/2 = 100.0 %" in o, o)

    # the diarizer merged two real speakers under one label: agreement has to fall, because one label cannot
    # be two voices and the scorer must not pretend a learned mapping covers both
    rec2 = [dict(r0) for r0 in rec]
    rec2[1]["speaker"] = "speaker_00"
    rec2[2]["speaker"] = "speaker_00"
    (tdp / "record2.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rec2) + "\n",
                                       encoding="utf-8")
    r2 = subprocess.run([sys.executable, "bench/retrieval-score.py", str(tdp / "record2.jsonl"),
                         str(tdp / "probes.tsv"), "--tol", "5", "--examples", "0"],
                        capture_output=True, text=True, cwd=REPO, timeout=120)
    ck("and it drops when the diarizer put the wrong voice on the line",
       "the right voice: 1/2 = 50.0 %" in r2.stdout, r2.stdout)

print("failures:", FAILS[0])
sys.exit(1 if FAILS[0] else 0)
