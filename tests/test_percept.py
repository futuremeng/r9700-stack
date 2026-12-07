#!/usr/bin/env python3
"""tests/test_percept.py - the CPU perception launcher: the v2.0.3 flag spellings, the budget's core
ranges, the 16 kHz the models demand, one install per task, and the journal the :8094 page is built from.

Each check exists because the thing it covers was wrong or nearly was:

  (a) serve/percept.sh built its diarize command as `--segmentation-model X --embedding-model Y
      --num-threads N`. Those are not options in the sherpa-onnx v2.0.3 spelling
      (--segmentation.pyannote-model / --embedding.model / per-stage --*-num-threads), so the FIRST real
      diarize run would have died on an unknown option and read as a broken pipeline. The spellings used
      here came from the shipped binary's own usage text, not from memory.
  (b) the diarizer refuses anything that is not 16 kHz ("Expect sample rate 16000. Given: 22050") and the
      TTS side answers at 22050, so TTS-then-diarize -- the cheapest end-to-end check there is -- would have
      stopped at step two. The launcher resamples and says how; that is checked from inside the run,
      because the launcher removes its temp file on exit and "what rate the model would have seen" is only
      knowable while the process is alive.
  (c) nothing in the perception layer keeps a model resident to be measured, so serve/percept-watch.py reads
      the run journal for every number it prints. A row missing rt or out is a page that quietly shows "-"; the
      row's shape is therefore contractual here. What changed on 2026-12-03 is only liveness: the layer now has
      a resident HTTP front (serve/percept-api.py), and the watcher probes its /health beside reading the
      journal -- that port and that probe are pinned in tests/test_sidecars.py, not here.
  (d) CORES is a budget line of serve/cpu-sidecars.md (48-63 perception, 64-79 L2; embed 16-31 and rerank
      32-47 belong to serve/embed.sh). Two servers on one range share threads and neither gets the
      throughput its card claims, so the ranges are pinned as data, not prose.
  (e) the VAD flags are only valid on the binary that owns a VAD, so "one install, one binary per task" is
      behavior, not packaging trivia -- a made-up fake binary name would test a path this box never takes.

Nothing touches a GPU, a card, a live port, or the box's real models: every run happens under a TEMPORARY
machine-local file (LOCAL_ENV=...) against a fake sherpa install in a temp dir. DRY never downloads, and
neither does this test.

Run: ./.venv/bin/python3 tests/test_percept.py     (stdlib only)
"""
import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

fail = 0


def ck(name, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print(("  ok   " + name) if cond else ("  FAIL " + name + ("" if not detail else f"  {detail}")))


# The fake runtime, installed the way the real one is: a bin/ full of per-task executables named exactly as
# the launcher's BIN_CANDIDATES name them, reached through SHERPA_HOME. It records the argv it received and
# the sample rate of the wav it was handed, and for tts it writes a real wav so rt is computable.
FAKE = """#!/bin/bash
printf '%s\\n' "$@" > "$ARGV_OUT"
out=""; audio=""
for a in "$@"; do
  case "$a" in --output-filename=*) out=${a#--output-filename=} ;; *.wav) audio=$a ;; esac
done
if [ -n "$audio" ]; then
  python3 -c 'import sys,wave; print(wave.open(sys.argv[1]).getframerate())' "$audio" >> "$RATE_OUT"
fi
if [ -n "$out" ]; then
  python3 -c 'import sys,wave; w=wave.open(sys.argv[1],"wb"); w.setnchannels(1); w.setsampwidth(2); \\
w.setframerate(22050); w.writeframes(b"\\x00\\x00"*22050); w.close()' "$out"
fi
# the plain recognizer (the VAD=0 path) answers with a metadata object; every other binary answers with lines
case "$0" in
  */sherpa-onnx-offline)
    echo '{"lang": "<|yue|>", "emotion": "<|NEUTRAL|>", "event": "<|Speech|>", "text": "第一个片段第二个片段"}'
    exit 0 ;;
esac
if [ "$vad" = 1 ] || true; then
  # the VAD path prints one timestamped line per chunk it found
  echo "0.100 -- 2.000: 第一个片段"
  echo "2.100 -- 4.000: 第二个片段"
  echo "fake result line"
fi
"""

# the punctuation binary, same install: it "adds punctuation" by marking the text it was handed, so the
# mapping under test is the launcher's (timestamps preserved, per-segment calls), not sherpa's model.
FAKE_PUNCT = """#!/bin/bash
for a in "$@"; do case "$a" in --ct-transformer=*) : ;; *.wav) : ;; *) last=$a ;; esac; done
printf '%s。\n' "$last"
"""

CANDIDATES = ("sherpa-onnx-offline-speaker-diarization", "sherpa-onnx-vad-with-offline-asr",
              "sherpa-onnx-offline", "sherpa-onnx-offline-tts")


def wav_at(path, rate, seconds=0.4):
    """A PCM16 mono wav at the given rate -- the rate is the point of most of these checks."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    md = td / "models"                       # stub model files; nothing real is stat'd or fetched
    md.mkdir()
    for f in ("segmentation-3.0.onnx", "campplus.onnx", "vocos-22khz-univ.onnx", "silero_vad.onnx"):
        (md / f).write_bytes(b"stub")
    (md / "punct-ct-transformer-zh-en-vocab272727-int8").mkdir()
    (md / "punct-ct-transformer-zh-en-vocab272727-int8" / "model.int8.onnx").write_bytes(b"stub")
    for d, files in (("sense-voice-zh-en-ja-ko-yue-int8", ("model.int8.onnx", "tokens.txt")),
                     ("fire-red-asr2-ctc-zh_en-int8", ("model.int8.onnx", "tokens.txt")),
                     ("fire-red-asr2-zh_en-int8", ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")),
                     ("matcha-icefall-zh-baker", ("model-steps-3.onnx", "tokens.txt", "lexicon.txt"))):
        (md / d).mkdir()
        for f in files:
            (md / d / f).write_bytes(b"stub")
    bindir = td / "bin"
    bindir.mkdir()
    (bindir / "sherpa-onnx-offline-punctuation").write_text(FAKE_PUNCT)
    (bindir / "sherpa-onnx-offline-punctuation").chmod(0o755)
    for name in CANDIDATES:
        f = bindir / name
        f.write_text(FAKE)
        f.chmod(0o755)

    log, journal = td / "percept.log", td / "runs.jsonl"
    args_out, rate_out = td / "argv.txt", td / "rate.txt"
    (td / "empty-native.env").write_text("# deliberately empty: the box's own file must not leak in\n")
    ENV = {
        "LOCAL_ENV": str(td / "empty-native.env"),
        "MODEL_DIR": str(md),
        "SHERPA_HOME": str(td),              # one install; each task takes its own binary from bin/
        "LOG": str(log),
        "JOURNAL": str(journal),
        "ARGV_OUT": str(args_out),
        "RATE_OUT": str(rate_out),
        "CORES": "",                         # no taskset: this runs wherever the test runs
    }

    def run(task, extra=None, env=None, dry=True):
        e = dict(os.environ)
        e.update(ENV)
        if env:
            e.update({k: str(v) for k, v in env.items()})
        e["TASK"] = task
        if dry:
            e["DRY"] = "1"
        for kv in (extra or []):
            k, _, v = kv.partition("=")
            e[k] = v
        return subprocess.run(["bash", os.path.join(ROOT, "serve", "percept.sh")],
                              capture_output=True, text=True, timeout=120, env=e)

    print("--- the DRY contract, per task")
    for task, cores in (("diarize", "48-63"), ("asr", "64-79"), ("tts", "64-79"), ("align", "64-79")):
        p = run(task)
        ck(f"DRY {task}: exits 0 with no real models and no real runtime", p.returncode == 0, p.stderr[:120])
        ck(f"DRY {task}: pins the budget's range {cores}", f"cores: {cores} " in p.stdout,
           p.stdout.replace("\n", " | ")[:200])
        ck(f"DRY {task}: prints threads and the memory floor",
           "-- threads " in p.stdout and "memory floor" in p.stdout)
        ck(f"DRY {task}: names no missing file (the stubs cover it)", "missing:" not in p.stdout, p.stdout[-200:])

    print("--- one install, one binary per task (and SHERPA_BIN still wins when both are set)")
    picked = {}
    for task in ("diarize", "asr", "tts"):
        out = run(task).stdout
        hit = [w for w in out.split() if w.startswith(str(bindir) + "/")]
        picked[task] = hit[0] if hit else ""
    ck("each task resolved its own executable from $SHERPA_HOME/bin",
       picked["diarize"].endswith("sherpa-onnx-offline-speaker-diarization")
       and picked["asr"].endswith("sherpa-onnx-vad-with-offline-asr")
       and picked["tts"].endswith("sherpa-onnx-offline-tts"), str(picked))
    forced = run("asr", env={"SHERPA_BIN": str(bindir / "sherpa-onnx-offline")}).stdout
    ck("SHERPA_BIN overrides the home resolution", "sherpa-onnx-offline " in forced,
       forced.replace("\n", " | ")[-200:])
    ck("and the VAD flags are dropped for a binary that owns no VAD",
       "--silero-vad-model=" not in forced, forced.replace("\n", " ")[-200:])

    print("--- VAD is auto: a short input is treated as already segmented, a long one is not")
    auto_short = td / "auto-short.wav"
    wav_at(auto_short, 16000, 1.0)
    short = run("asr", extra=["INPUT=" + str(auto_short)]).stdout
    ck("a short input defaults to no VAD and to the recognizer itself",
       "vad: 0 (auto" in short and "sherpa-onnx-offline " in short and "vad-with-offline-asr" not in short,
       short.replace("\n", " | "))
    ck("an input that cannot be measured stays on the VAD path (the safer of the two)",
       "vad: 1 (auto" in run("asr", extra=["INPUT=" + str(td / "absent.wav")]).stdout,
       run("asr", extra=["INPUT=" + str(td / "absent.wav")]).stdout.replace("\n", " | ")[-200:])
    long_wav = td / "long-input.wav"
    wav_at(long_wav, 16000, 31.0)
    lg = run("asr", extra=["INPUT=" + str(long_wav)]).stdout
    ck("a >30 s input defaults to the VAD path", "vad: 1 (auto" in lg and "--silero-vad-model=" in lg, lg[-260:])
    ck("and an explicit VAD=1 on a short input still wins over the auto rule",
       "vad: 1" in run("asr", env={"VAD": "1"}).stdout, run("asr", env={"VAD": "1"}).stdout[-200:])

    print("--- VAD=0: a caller that already has boundaries should not pay a second segmentation pass")
    novad = run("asr", env={"VAD": "0"}).stdout
    ck("VAD=0 picks the recognizer directly, not the VAD wrapper",
       "sherpa-onnx-offline " in novad and "vad-with-offline-asr" not in novad, novad[-240:])
    ck("and it names no VAD model", "--silero-vad-model" not in novad, novad[-240:])
    ck("the DRY line says vad: 0", "vad: 0" in novad, novad[-240:])
    v16 = td / "vad-off-input.wav"
    wav_at(v16, 16000, 1.0)
    r = run("asr", extra=["INPUT=" + str(v16), "VAD=0"], dry=False)
    art = v16.with_suffix(".asr.txt")
    body = art.read_text(encoding="utf-8") if art.exists() else ""
    ck("the metadata object is normalized into transcript text",
       body.strip() == "第一个片段第二个片段", repr(body))
    ck("no JSON reaches the artifact a caller reads", "{\"lang\"" not in body, repr(body))
    last = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()][-1]
    ck("the language tag is kept in the journal, where a wrong one is a diagnosis",
       last.get("langs") == "yue" and last.get("vad") == "0", str(last))

    print("--- the clustering knob is reachable from the launcher (defaults are not always right)")
    plain = run("diarize").stdout
    tuned = run("diarize", env={"DIAR_EXTRA": "--clustering.cluster-threshold=0.7"}).stdout
    ck("by default no clustering flag is invented for us", "--clustering." not in plain, plain[-220:])
    ck("DIAR_EXTRA appends it verbatim", "--clustering.cluster-threshold=0.7" in tuned, tuned[-220:])
    ck("and the diarize flags stay in the launcher's own order",
       tuned.index("--segmentation.pyannote-model") < tuned.index("--clustering."), tuned[-260:])

    print("--- the v2.0.3 spellings (the flag typo a real run would pay for)")
    d = run("diarize").stdout
    ck("diarize uses --segmentation.pyannote-model", "--segmentation.pyannote-model=" in d)
    ck("diarize uses --embedding.model", "--embedding.model=" in d)
    ck("diarize caps BOTH stages' threads", "--segmentation.num-threads=" in d and "--embedding.num-threads=" in d)
    ck("the old --segmentation-model spelling is gone",
       "--segmentation-model " not in d and "--embedding-model" not in d)

    # audio for the run-path checks: one file at the rate the TTS side produces, one at the rate the models want
    a22, a16 = td / "at22050.wav", td / "at16000.wav"
    wav_at(a22, 22050)
    wav_at(a16, 16000)

    print("--- three ASR profiles, one binary, one core range")
    light = run("asr").stdout
    heavy = run("asr", env={"ASR_ENGINE": "firered"}).stdout
    ck("default profile asks for the SenseVoice model", "--sense-voice-model=" in light)
    ck("ASR_ENGINE=firered asks for the FireRedASR2 CTC model, same flag slot",
       "--fire-red-asr-ctc=" in heavy and "--sense-voice-model=" not in heavy, heavy[-200:])
    ck("the accuracy profile resolves its own model dir", "fire-red-asr2-ctc-zh_en-int8/" in heavy, heavy[-200:])
    ck("both profiles keep the same pinned range",
       "cores: 64-79 " in light and "cores: 64-79 " in heavy)
    aed = run("asr", env={"ASR_ENGINE": "aed"}).stdout
    ck("the AED variant asks for encoder and decoder, not the CTC file",
       "--fire-red-asr-encoder=" in aed and "--fire-red-asr-decoder=" in aed
       and "--fire-red-asr-ctc=" not in aed, aed[-220:])
    ck("and it names both of its own files when one is missing",
       "missing:" in run("asr", env={"ASR_ENGINE": "aed", "ASR_DECODER": str(td / "gone.onnx")}).stdout,
       run("asr", env={"ASR_ENGINE": "aed", "ASR_DECODER": str(td / "gone.onnx")}).stdout[-200:])
    auto = run("asr", env={"ASR_ENGINE": "auto"}).stdout
    ck("ASR_ENGINE=auto still runs the light profile first (one wake, not two)",
       "--sense-voice-model=" in auto and "--fire-red-asr-encoder" not in auto, auto[-260:])
    ck("and it says what it would escalate into and where that rule lives",
       "engine: auto -> aed when the light profile's own language tag is outside zh/en/ja/ko "
       "(rule: serve/lib/asr-auto.py" in auto, auto[-260:])
    ck("and the plan line carries the measurement that showed auto fires on everything",
       "MEASURED: the tag is yue for all Chinese audio here" in auto, auto[-300:])
    ck("a missing escalation model is announced in the plan, not discovered mid-run",
       "escalation model NOT installed" in run("asr", env={"ASR_ENGINE": "auto", "ASR_MODEL_DIR_AED": str(td / "gone")}).stdout,
       run("asr", env={"ASR_ENGINE": "auto", "ASR_MODEL_DIR_AED": str(td / "gone")}).stdout[-260:])
    bad = run("asr", env={"ASR_ENGINE": "nonsense"})
    ck("an unknown ASR_ENGINE refuses instead of silently falling back",
       bad.returncode != 0 and "ASR_ENGINE must be" in bad.stderr, bad.stderr[:120])
    gone = run("asr", env={"ASR_ENGINE": "firered", "ASR_MODEL": str(td / "nope.onnx")}).stdout
    ck("a missing accuracy model is printed, not skipped", "missing:" in gone and "nope.onnx" in gone, gone[-200:])

    print("--- the ledger arithmetic is one file, and both pages read it")
    import importlib.util as _ilu
    spec2 = _ilu.spec_from_file_location("pstats", os.path.join(ROOT, "serve", "lib", "percept-stats.py"))
    ps = _ilu.module_from_spec(spec2)
    spec2.loader.exec_module(ps)
    now = 1_800_000_000
    rows = [
        {"ts": now - 60, "task": "asr", "rc": 0, "rt": 1.4, "audio_s": 30.0, "wall_s": 21.0,
         "engine": "auto", "engine_final": "aed", "escalated": 1, "vad": "0", "langs": "yue"},
        {"ts": now - 120, "task": "asr", "rc": 0, "rt": 5.0, "audio_s": 10.0, "wall_s": 2.0,
         "engine": "sensevoice", "engine_final": "sensevoice", "escalated": 0, "vad": "1", "langs": "zh"},
        {"ts": now - 180, "task": "asr", "rc": 1, "rt": 0.2, "audio_s": 5.0, "wall_s": 25.0,
         "engine": "sensevoice", "engine_final": "sensevoice", "escalated": 0, "vad": "0", "langs": "yue"},
        {"ts": now - 200, "task": "diarize", "rc": 0, "rt": 9.0, "audio_s": 90.0, "wall_s": 10.0},
        {"ts": now - 90000, "task": "asr", "rc": 0, "rt": 3.0},          # outside the 24 h window
        {"ts": now - 300, "task": "asr", "rc": 0, "rt": 2.0, "audio_s": 4.0, "wall_s": 2.0},  # predates the fields
    ]
    sumy = ps.summarize(rows, now)
    ck("24 h counts and failures are over the window, not the whole ledger",
       sumy["runs_total"] == 6 and sumy["runs_24h"] == 5 and sumy["fail_24h"] == 1, sumy)
    ck("per-engine is ASR only, and counts the engine that ANSWERED",
       sumy["per_engine"]["aed"]["runs"] == 1 and sumy["per_engine"]["sensevoice"]["runs"] == 2
       and "diarize" not in sumy["per_engine"], sumy["per_engine"])
    ck("an auto run is attributed to what answered it, and the escalation is counted",
       sumy["escalated_24h"] == 1, sumy)
    ck("audio and wall are summed per engine (the cost column the recommendation is stated in)",
       abs(sumy["per_engine"]["aed"]["wall_s"] - 21.0) < 1e-6
       and abs(sumy["per_engine"]["sensevoice"]["audio_s"] - 15.0) < 1e-6, sumy["per_engine"])
    ck("a row that predates the fields says unknown in the DATA and gets labelled per page",
       sumy["per_engine"].get("unknown", {}).get("runs") == 1
       and sumy["engine_field_rows_24h"] == 3,          # 4 asr rows in the window, one of them predates the fields
       sumy["per_engine"].keys())
    ck("the VAD split and the recognizer's own tags both make it to the summary",
       sumy["vad_24h"] == {"0": 2, "1": 1, "?": 1} and sumy["langs_24h"] == [("yue", 2), ("zh", 1)],
       (sumy["vad_24h"], sumy["langs_24h"]))
    line = ps.engline(sumy)
    ck("the Chinese surface labels the unknown row in Chinese, while the data key stays Latin",
       "未记录（旧行）" in line and "unknown" not in line, line[:200])
    ck("a truncated ledger line costs one row, not the ledger (the launcher appends with >>)",
       ps.read_journal(os.path.join(td, "nope.jsonl")) == [], "missing file must read as empty")
    with open(os.path.join(td, "led.jsonl"), "w", encoding="utf-8") as fh:
        fh.write('{"ts": 1, "task": "asr", "rc": 0, "rt": 1}\n{"ts": 2, "task": "asr", "rc": 0, "rt": 2, "audio')
    ck("a half-written last row is skipped, and the good rows before it survive",
       len(ps.read_journal(os.path.join(td, "led.jsonl"))) == 1, ps.read_journal(os.path.join(td, "led.jsonl")))

    print("--- what the layer needs on disk, and how to call it, are each one file")
    import importlib.util as _ilu2
    def _loadlib(name):
        sp = _ilu2.spec_from_file_location(name.replace("-", "_"), os.path.join(ROOT, "serve", "lib", name))
        mm = _ilu2.module_from_spec(sp)
        sp.loader.exec_module(mm)
        return mm
    pm = _loadlib("percept-models.py")
    real = os.path.join(ROOT, "serve", "percept.sh")
    d = pm.launcher_defaults(real)
    ck("the launcher's own defaults unfold from its source (no second table to keep current)",
       d.get("MODEL_DIR") and d.get("MEM_FLOOR") and "CORES_BY_TASK" in d, str(sorted(d))[:200])
    ck("FIRST assignment wins: ASR_MODEL_DIR is set in several case branches, and the default profile is the first",
       "sense-voice" in d["ASR_MODEL_DIR"], d["ASR_MODEL_DIR"])
    ck("cores are per task, read from the branch they belong to (a greedy regex reports the NEXT task's range)",
       d["CORES_BY_TASK"].split("·")[0].strip().startswith("diarize")
       and d["CORES_BY_TASK"].split("·")[1].strip().startswith("asr"), d["CORES_BY_TASK"])
    fake = {"MODEL_DIR": os.path.join(td, "nothing-here")}
    inv = pm.model_inventory(fake)
    ck("an empty model dir is reported as missing files, per group, with the paths it looked at",
       inv["diarize"]["missing"] == 2 and inv["asr"]["missing"] == 2
       and inv["asr-aed?"]["missing"] == 3 and os.path.join(td, "nothing-here") in inv["asr"]["files"][0][2],
       {k: v["missing"] for k, v in inv.items()})
    ck("nested model dirs unfold ($TTS_MODEL_DIR is written as $MODEL_DIR/...)",
       pm.expand("$TTS_MODEL_DIR/tokens.txt",
                 {"MODEL_DIR": "/x/models/percept", "TTS_MODEL_DIR": "$MODEL_DIR/matcha-icefall-zh-baker"})
       == "/x/models/percept/matcha-icefall-zh-baker/tokens.txt",
       pm.expand("$TTS_MODEL_DIR/tokens.txt", {"MODEL_DIR": "/x/models/percept",
                                               "TTS_MODEL_DIR": "$MODEL_DIR/matcha"}))
    pu = _loadlib("percept-usage.py")
    ids = [b[0] for b in pu.blocks()]
    # The two api- blocks come first: a reader who arrived by URL asks for the reference before the recipes.
    # Both halves are marker-carrying (about.js sweeps {{BASE}} / {{FRONT}} into the reader's own address), so
    # the rule below is about which blocks those are rather than about a prefix spelling.
    ck("the usage blocks are a fixed set of ids, because the About page's Copy buttons are wired one literal line "
       "each",
       ids == ["api-asr", "api-tts", "sh-diar", "sh-asr", "sh-aed", "sh-tts", "sh-meeting", "sh-flags",
               "http-audio", "http-litellm"], ids)
    # A shell recipe with a {{MARKER}} in it pastes as braces; a block about.js sweeps does not. The set is the
    # contract: exactly the blocks the page fills through psub().
    swept = ("api-asr", "api-tts", "http-audio", "http-litellm")
    ck("and only the blocks about.js sweeps carry markers: an unswept {{MARKER}} pastes as braces",
       all(("{{" in cmd) == (i in swept) for i, _cap, cmd in pu.blocks()),
       [i for i, cmd in ((i, c) for i, _cap, c in pu.blocks()) if ("{{" in cmd) != (i in swept)])
    meet = [c for i, _cap, c in pu.blocks() if i == "sh-meeting"][0]
    ck("the meeting block is built from the same constants the Chinese recipe sentence is",
       pu.ASR_AUTO.MEETING_DIAR_EXTRA in meet and pu.ASR_AUTO.MEETING_ASR_ENGINE in meet, meet[:160])
    ck("a group this box does not have is stated inside its own block, not hidden from it",
       "NOT on this box" in [c for i, _cap, c in pu.blocks({"asr-aed?": {"mb": 0.0, "missing": 3}})
                             if i == "sh-aed"][0],
       [c[:80] for i, _cap, c in pu.blocks({"asr-aed?": {"mb": 0.0, "missing": 3}}) if i == "sh-aed"])
    ck("and the usage text stays inside the Latin subset the web font ships (the page cannot draw CJK)",
       all(ord(ch) <= 0x00FF or ord(ch) in {0x2014, 0x201C, 0x201D, 0x2026, 0x2192, 0x2248}
           for _i, cap, cmd in pu.blocks() for ch in cap + cmd),
       sorted({ch for _i, cap, cmd in pu.blocks() for ch in cap + cmd if ord(ch) > 0x00FF})[:8])
    ck("the file table is the launcher's NEED list, not a list this test invented",
       set(pm.TASK_FILES) == {"diarize", "asr", "asr?", "asr-aed?", "tts"}
       and all(any(var in open(real, encoding="utf-8").read() for var, _d in specs)
               for specs in pm.TASK_FILES.values() for var, _d in specs),
       sorted(pm.TASK_FILES))

    print("--- the auto rule is a file with a table in it, not a hunch inside a shell script")
    import importlib.util
    spec = importlib.util.spec_from_file_location("asr_auto", os.path.join(ROOT, "serve", "lib", "asr-auto.py"))
    aa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aa)
    ck("the meeting recipe is a constant in the same one-source file, and it names the two silent flags",
       "cluster-threshold=0.9" in aa.RECIPE_MEETING and "ASR_ENGINE=aed" in aa.RECIPE_MEETING
       and "meeting-record.py" in aa.RECIPE_MEETING, aa.RECIPE_MEETING)
    rp = subprocess.run([sys.executable, os.path.join(ROOT, "serve", "lib", "asr-auto.py"), "--recipe"],
                        capture_output=True, text=True)
    ck("and a shell surface can ask for it the same way it asks for the recommendation",
       rp.returncode == 0 and rp.stdout.strip() == aa.RECIPE_MEETING, rp.stdout[:200])
    for tags, want in (("<|zh|>", ""), ("<|en|>", ""), ("<|ja|>", ""), ("<|ko|>", ""), ("<|yue|>", "aed"),
                       ("<|zh-outofdomain|>", "aed"), ("", ""), ("<|yue|>,<|zh|>", "aed")):
        ck("rule: %r -> %r" % (tags, want), aa.decide(tags) == want, aa.decide(tags))
    ck("no tags (the VAD path prints none) means no decision, so the light answer stands",
       aa.decide("") == "")
    ck("the scenario recommendation is published from the same file as the rule, so the surfaces cannot drift",
       "aed" in aa.RECOMMEND_SHORT and "sensevoice" in aa.RECOMMEND_SHORT and "aed" in aa.RECOMMEND_LONG)
    ck("and it does not sell auto: the measurement that killed it travels with the sentence",
       "退化" in aa.RECOMMEND_SHORT and "434.7" in aa.RECOMMEND_LONG and "yue" in aa.RECOMMEND_LONG,
       aa.RECOMMEND_SHORT)
    launcher = open(os.path.join(ROOT, "serve", "percept.sh"), encoding="utf-8").read()
    ck("the journal records what was asked, what actually answered, and whether it escalated, as three fields",
       '"engine": "%s", "engine_final": "%s", "escalated": %s' in launcher)

    print("--- punctuation: per segment, timestamps preserved, declinable")
    # VAD=1 pins these checks to the VAD path, whose artifacts are timestamped per segment; auto (the default)
    # now takes the no-VAD path for a short input and answers with one line for the whole file
    p = run("asr", extra=["INPUT=" + str(a16), "VAD=1"], dry=False)
    punct_art = a16.with_suffix(".asr.punct.txt")
    ck("the punctuated artifact is written beside the transcript", punct_art.exists(), p.stdout[-200:])
    body = punct_art.read_text().splitlines() if punct_art.exists() else []
    src_lines = a16.with_suffix(".asr.txt").read_text().splitlines()
    ck("the punctuated artifact mirrors the transcript line for line, timestamps kept",
       len(body) == len(src_lines) and body[0].startswith("0.100 -- 2.000: ")
       and body[1].startswith("2.100 -- 4.000: "), str(body))
    ck("segment text went through the punctuation binary",
       body[0].rstrip().endswith("。") and body[1].rstrip().endswith("。"), str(body))
    ck("a line that is not a segment is carried through, not dropped",
       body[-1] == src_lines[-1], str([body[-1], src_lines[-1]]))
    ck("the done line reports the pass (segments and ms)",
       "punct" in p.stdout and "segments in" in p.stdout, p.stdout[-220:])
    p = run("asr", extra=["INPUT=" + str(a16), "PUNCT=0", "VAD=1"], dry=False)
    ck("PUNCT=0 declines the pass", "punctuated" not in p.stdout, p.stdout[-160:])
    last = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()][-1]
    ck("the journal records the engine and the punctuation pass",
       last.get("engine") == "sensevoice" and "punct" in last and "punct_ms" in last, str(last))

    print("--- VAD is picked up when it is there, and only then (VAD=1 forces the question past the auto rule)")
    vad_on = run("asr", env={"VAD": "1"}).stdout
    ck("asr passes --silero-vad-model when VAD_MODEL exists", "--silero-vad-model=" in vad_on, vad_on[-200:])
    ck("asr caps the VAD's threads too", "--vad-num-threads=" in vad_on)
    no_vad = run("asr", env={"VAD": "1", "VAD_MODEL": str(td / "absent.onnx")}).stdout
    ck("asr omits the VAD flag when it does not", "--silero-vad-model=" not in no_vad)
    ck("asr still names the SenseVoice model and tokens",
       "--sense-voice-model=" in no_vad and "--tokens=" in no_vad)

    print("--- missing prerequisites are printed, never silent (a stub deleted)")
    (md / "campplus.onnx").unlink()
    p = run("diarize")
    ck("DRY says which file is missing", "missing:" in p.stdout and "campplus" in p.stdout, p.stdout[-200:])
    p = run("diarize", extra=["INPUT=/etc/hostname"], dry=False)
    ck("a real run refuses with the file named in the message",
       p.returncode != 0 and "campplus" in (p.stderr + p.stdout), (p.stderr or p.stdout)[:200])
    (md / "campplus.onnx").write_bytes(b"stub")

    print("--- 16 kHz: the models ask for it, the launcher gives it, and says how")
    p = run("asr", extra=["INPUT=" + str(a22), "VAD=1"], dry=False)
    body = p.stdout + p.stderr
    ck("asr resamples a 22050 input and prints the route it took", "resampled 22050 Hz -> 16000 Hz" in body,
       body.replace("\n", " | ")[:260])
    given = args_out.read_text() if args_out.exists() else ""
    handed = [w for w in given.split() if w.endswith(".wav")]
    ck("the binary was handed a converted file, not the caller's path unchanged",
       bool(handed) and handed[-1] != str(a22), given.replace("\n", " "))
    rates = rate_out.read_text().split() if rate_out.exists() else []
    ck("what that process actually saw is 16 kHz", bool(rates) and rates[-1] == "16000", str(rates))
    p = run("diarize", extra=["INPUT=" + str(a16)], dry=False)
    ck("a 16 kHz input is passed through with no resample note", "resampled" not in (p.stdout + p.stderr),
       (p.stdout + p.stderr).replace("\n", " | ")[:200])
    diar_art = a16.with_suffix(".diar.txt")
    dlines = diar_art.read_text().splitlines() if diar_art.exists() else []
    ck("the diarize artifact keeps the segment lines and drops the chatter",
       len(dlines) == 2 and not any("fake result line" in l for l in dlines), str(dlines))

    print("--- the run journal is the page's only metric source, so its shape is contractual")
    rows = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
    need = {"ts", "task", "audio_s", "wall_s", "rt", "rc", "threads", "cores", "input", "out"}
    ck("every row carries the keys :8094 renders", rows and all(need <= set(r) for r in rows),
       sorted(need - set(rows[-1])) if rows else "no rows")
    ck("wall time is not rounded to whole seconds", any("." in str(r["wall_s"]) for r in rows),
       [r["wall_s"] for r in rows])
    ck("an artifact path is recorded for every run", all(r["out"] for r in rows))

    print("--- tts: TEXT is the input, the wav is the output, and rt is the answer")
    p = run("tts", dry=False)
    ck("tts without TEXT refuses instead of synthesizing nothing", p.returncode != 0 and "TEXT=" in p.stderr,
       p.stderr[:160])
    out_wav = td / "out.wav"
    p = run("tts", extra=["TEXT=测试", "OUT=" + str(out_wav)], dry=False)
    ck("tts with TEXT runs and reports the seconds it produced",
       p.returncode == 0 and "of audio in" in p.stdout, p.stdout.replace("\n", " | ")[:200])
    ck("tts reports an rt factor (the page shows it)", "rt " in p.stdout and "nullx" not in p.stdout, p.stdout[-160:])

    print("--- the artifact is the answer, not the config dump")
    asr_art = a22.with_suffix(".asr.txt")      # ${INPUT%.*}.asr.txt, the launcher's naming
    ck("asr wrote its artifact where the launcher says", asr_art.exists(), str(asr_art))
    ck("and it contains the result line", asr_art.exists() and "fake result line" in asr_art.read_text(),
       asr_art.read_text()[:160] if asr_art.exists() else "")

    print("--- STOP patterns are the launcher's own, and they cannot hit the engine")
    src = Path(ROOT, "serve", "percept.sh").read_text()
    pats = [l.split("=", 1)[1].strip().strip("'\"") for l in src.splitlines() if l.strip().startswith("PAT=")]
    ck("every STOP pattern names sherpa (or the aligner), never a shared word",
       all(("sherpa-onnx" in p or p == "forced-align") for p in pats), str(pats))
    ck("no STOP pattern could match the running engine",
       not any(("vllm" in p.lower() or "llama-server" in p) for p in pats), str(pats))

    print("--- align is parked, visibly, not silently broken")
    p = run("align", extra=["INPUT=" + str(a16), "TEXT=x"], dry=False)
    ck("align refuses and points at the decision that is missing",
       p.returncode != 0 and "ALIGN_CMD" in p.stderr, p.stderr[:200])
    ck("DRY align shows the unset command rather than a fake one", "<ALIGN_CMD unset>" in run("align").stdout)


# -------------------------------------------------------------------------------- the ledger's own state
# The dot on the Monitor used to be lit by a rule written in the page (`fail_24h` -> red), which made a 7-hour-old
# benchmark accident and a fresh refusal the same colour. The rule now lives in the aggregation, so the Monitor and
# the layer's own page cannot disagree -- and it distinguishes newest/recent from merely-present.
print("--- the ledger answers 'how recent was the last failure', not just 'was there one'")
import importlib.util as _ilu3, time as _t3
_sp3 = _ilu3.spec_from_file_location("pstats_state", os.path.join(ROOT, "serve", "lib", "percept-stats.py"))
PS3 = _ilu3.module_from_spec(_sp3)
_sp3.loader.exec_module(PS3)
_now = 1_800_000_000


def _row(rc, age_s, task="asr", wall=1.0, audio=1.0, eng="aed", rt="auto"):
    return {"ts": _now - age_s, "task": task, "rc": rc, "wall_s": wall, "audio_s": audio,
            "rt": (None if rt is None else rt if rt != "auto" else (wall / audio if audio else None)),
            "engine_final": eng, "vad": "0"}


for name, rows, want in [
        ("newest run failed", [_row(0, 7200), _row(255, 60)], "off"),
        ("failure inside the hour", [_row(255, 300), _row(0, 60)], "off"),
        ("only old failures", [_row(255, 9 * 3600), _row(0, 60)], "warn"),
        ("nothing in 24 h", [_row(0, 48 * 3600)], "idle"),
        ("clean window", [_row(0, 600), _row(0, 300)], "live")]:
    got = PS3.summarize(rows, now=_now)
    ck(f"{name} -> state {want}", got.get("state") == want, f"{got.get('state')} / {got.get('state_why')}")
_olds = PS3.summarize([_row(255, 9 * 3600), _row(0, 60)], now=_now)
ck("and the surface gets the numbers to say it in its own language (age, newest rc, per-hour count)",
   _olds["fail_24h"] == 1 and _olds["fail_newest_age_h"] == 9.0 and _olds["last_rc"] == 0
   and _olds["fail_60m"] == 0, {k: _olds.get(k) for k in ("fail_24h", "fail_newest_age_h", "last_rc", "fail_60m")})
ck("the Chinese page's sentence is composed from those fields, not an English clause pasted next door",
   "台账状态：有旧失败" in PS3.engline(_olds) and "9.0 小时前" in PS3.engline(_olds)
   and "failure(s) in 24 h" not in PS3.engline(_olds), PS3.engline(_olds).split("<br>")[0])

_gw = PS3.summarize([_row(0, 600, wall=-1796108085939), _row(0, 300, wall=1.0), _row(0, 200, wall=1.0)],
                    now=_now)
ck("a negative wall_s is dropped from every sum and named, never averaged into a cost claim",
   _gw["wall_invalid_24h"] == 1 and _gw["per_engine"]["aed"]["wall_s"] == 2.0
   and "wall_s 不可用" in PS3.engline(_gw), _gw["per_engine"])
_gr = PS3.summarize([_row(0, 600, wall=-5, audio=5.0, rt=None), _row(0, 300, wall=2.0, audio=2.0)], now=_now)
ck("and rt is untouched by the guard: it is about wall, not about quietly hiding rows",
   _gr["rt_mean_24h"] == 1.0 and _gr["wall_invalid_24h"] == 1, _gr["rt_mean_24h"])
ck("state_of survives rows with no ts at all (a half-written row must not crash a page)",
   PS3.state_of([{"task": "asr", "rc": 0}], [_row(0, 60)], now=_now)[0] in ("live", "warn"),
   PS3.state_of([{"task": "asr", "rc": 0}], [_row(0, 60)], now=_now))

print("\nfailures:", fail)
sys.exit(1 if fail else 0)
