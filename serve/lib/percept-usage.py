#!/usr/bin/env python3
"""serve/lib/percept-usage.py -- how to call the perception layer, in one file, Latin-only.

The engine, the embedder and the reranker are all reachable over HTTP, so the About page can hand a reader a curl
and be done with it. The perception layer was a launcher only (`serve/percept.sh`: pins cores, mmaps models, refuses
when memory is under the floor, appends one row per run to a ledger), and a reader who has never run it cannot guess
`TASK=asr ASR_ENGINE=aed INPUT=clip.wav`, let alone which of the four ASR rows to ask for -- so this file spells the
commands out, with the measured cost next to each one, and every surface that shows them shows these same strings.

Since 2026-12-03 the layer also answers a URL (`serve/percept-api.py`), because a launcher is not something LiteLLM
or the OpenAI SDK can be pointed at. The two HTTP blocks below are the other half of this file's job, and they read
their model ids, their aliases and their accepted-but-ignored fields out of that module rather than typing them:
the ids in a curl block and the ids the front actually answers are one fact, and a page that re-typed them is how
a reader ends up pasting a model name that 404s.

Two rules the rest of the repo already enforces and this file follows:
  * **one source for the values.** The meeting flags come from asr-auto.py's constants, the model paths from
    percept-models.py's table -- re-typed flags in a page are flags that change in only one of the two places.
  * **Latin only.** The web assets ship a Latin font subset (tests/test_webui.py checks the glyphs), so the example
    text for TTS is a placeholder rather than a Mandarin sentence. `serve/cpu-sidecars.md` carries the real ones.

`blocks()` returns fixed ids in a fixed order because the Copy buttons are wired one literal line per id
(tests/test_webui.py is the reason): a block generated in a loop is a button the checker cannot see.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / name)
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:                                             # noqa: BLE001 -- a page degrades, it does not die
        return None


ASR_AUTO = _load("asr-auto.py")
MODELS = _load("percept-models.py")


def _load_sibling(name):
    """The front lives in serve/, one level up from this file, and is loaded for its tables only -- importing it
    starts nothing, which is what makes it safe to read from a page."""
    spec = importlib.util.spec_from_file_location("percept_front", HERE.parent / name)
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:                                             # noqa: BLE001 -- a page degrades, it does not die
        return None


FRONT = _load_sibling("percept-api.py")
ROUTES = ("/v1/audio/transcriptions", "/v1/audio/speech")

# What each file group IS, for the facts row. The MB numbers are not written here: they come from stat() through
# percept-models.py, so a re-fetched model changes the page instead of turning it into a stale claim.
LABELS = {
    # Short on purpose: a facts value gets ~477px in the two-pair grid (~70 characters at this face), and a value
    # that wraps makes the row bottoms ragged again -- the exact defect the two-pair layout exists to remove. The
    # block captions above say what each group is for; these say what is on disk.
    "diarize": "pyannote segmentation-3.0 + CAM++ embedding",
    "asr": "SenseVoice zh/en/ja/ko int8",
    "asr?": "FireRedASR2-CTC + ct-transformer punctuation",
    "asr-aed?": "FireRedASR2-AED encoder + decoder",
    "tts": "Matcha zh-baker + vocos 22 kHz vocoder",
}

CORES_NOTE = "cores: diarize 48-63, asr/tts/align 64-79 (the engine floats unpinned); models are mmap-only"


def _meeting_cmd():
    """The meeting flags come from the same constants the Chinese recipe sentence is built from."""
    extra = ASR_AUTO.MEETING_DIAR_EXTRA if ASR_AUTO else "--clustering.cluster-threshold=0.9"
    eng = ASR_AUTO.MEETING_ASR_ENGINE if ASR_AUTO else "aed"
    return extra, eng


def _ids(task):
    """The ids the front accepts for one task, read from its own table (never a list typed here)."""
    if FRONT is None:
        return []
    return [m for m, v in FRONT.MODELS.items() if v["task"] == task]


def http_facts(front=None):
    """The HTTP half of the payload: what the front answers, with what ids, and where it listens.

    `front` is the front's own loopback URL (serve/webui.sh hands it over from the port map). None means this
    process does not know it, and the blocks then show one address instead of two -- the door's -- because that
    is the only address a reader on the LAN can use anyway."""
    if FRONT is None:
        return None
    asr, tts = _ids("asr"), _ids("tts")
    return {"asr_models": asr, "tts_models": tts, "aliases": dict(FRONT.ALIASES),
            "ignored": {r: dict(v) for r, v in FRONT.IGNORED.items()},
            "tts_max_chars": FRONT.TTS_MAX_CHARS, "front": (front or "").strip() or None,
            "models_label": ", ".join(asr + tts)}


def blocks(models=None, front=None):
    """(id, caption, command-text) for the About page and anything else that needs Latin usage text.

    `models` is percept-models.model_inventory() or None. When a group is missing its block says so inside the
    block: a command that would refuse, printed without a word about it, reads as "this box is broken" instead of
    "this box does not have that capability".

    `front` is the front's own loopback URL, or None. With it the HTTP block shows the two addresses a reader
    actually has (the door and the front); without it the block shows the door only, because that is the address
    anyone on the LAN can dial and a page should not invent the other.

    **Line length is a layout number: every line is hard-wrapped at 68 characters.** Rendered in a browser at
    1400 px, this card's panes are 638 px wide, `pre.code` is 12px/1.6 monospace at a measured 7.22 px per glyph,
    so a line holds (638-28)/7.22 ~ 84 characters -- and text wrapped at 60 left ~30 % of every pane as empty
    space, which is what made the row read as untidy. The floor of the column still has to clear the wrap:
    34rem = 544px -> (544-28)/7.22 ~ 71 characters, so 68 is the largest wrap that stays safe at the narrowest
    column. `tests/test_webui.py` holds the 68 and the 34rem together; they are one claim. Commands that need
    more than one line split with a shell backslash, which the reader runs as-is.

    The two HTTP blocks carry three markers instead of addresses -- `{{BASE}}`, `{{FRONT}}`, `{{KEY}}` -- because
    an address is the reader's origin, not this file's fact, and a key is never inlined. about.js substitutes
    them; the cap counts the EXPANDED line, which is what tests/render-about.mjs measures.
    """
    models = models or {}
    extra, eng = _meeting_cmd()

    def absent(key, line):
        g = models.get(key)
        return f"\n{line}\n# (fetch that group, or this command will refuse)" if g and g.get("missing") else ""

    diar = f"""# who talked when -> <input>.diar.txt (start end speaker), 16 kHz in
# 2,341 s of meeting audio in 228 s (10.3x), cores 48-63
TASK=diarize INPUT=meeting.wav bash serve/percept.sh

# sherpa's default cluster threshold is wrong for a long far-field
# room: 6 speakers answered as 70 clusters, and 54.0 % of the speech
# frames came out wrong. At 0.9: 8 clusters, 21.3 %. Not free -- on
# a 26 s four-speaker clip 0.9 merges two of them -- so past 300 s
# the launcher prints both numbers instead of choosing.
DIAR_EXTRA="{extra}" \\
  TASK=diarize INPUT=meeting.wav bash serve/percept.sh"""

    asr = f"""# text -> <input>.asr.txt, plus <input>.asr.punct.txt when the
# punctuation model is installed
# default row = SenseVoice int8, cores 64-79; 432.3 s of real speech
# in 81 s (5.3x)
TASK=asr INPUT=clip.wav bash serve/percept.sh

# VAD is auto: 30 s or shorter is decoded as given, longer files go
# through the VAD. On meeting slices the VAD stage, not the model,
# was the wall: CER 65.4 % with 35 of 62 slices answering nothing,
# against CER 25.6 % with all 62 answering. Force it either way:
VAD=0 TASK=asr INPUT=slice.wav bash serve/percept.sh
PUNCT=0 TASK=asr INPUT=clip.wav bash serve/percept.sh"""

    aed = f"""# the row to ask for in the hard cases: FireRedASR2-AED, 1.2 GB,
# same cores. 80 real utterances across 9 accent groups: CER 7.4 %
# against sensevoice's 15.1 %, better in every group, for about
# 4.3x the CPU. Forgetting this flag on a meeting is silent.
ASR_ENGINE={eng} TASK=asr INPUT=clip.wav bash serve/percept.sh

# the other two rows, measured rather than assumed: firered (CTC)
# LOSES -- CER 15.4 % against 11.9 % on the same corpus -- and auto
# escalates on everything this box feeds it, so it pays two decodes.
ASR_ENGINE=firered TASK=asr INPUT=clip.wav bash serve/percept.sh"""
    aed += absent("asr-aed?", "# NOT on this box: the aed pair is absent, so")

    tts = f"""# zh TTS: Matcha acoustic + vocos vocoder, 22.05 kHz out, the wav
# path is printed, cores 64-79: 7.2 s of speech in 1.64 s (4.4x).
# Its end-to-end check IS synthesize-then-transcribe: one character
# wrong in 27. The example text is a placeholder: this
# page's font has no CJK glyphs; serve/cpu-sidecars.md carries real
# ones.
TASK=tts TEXT="<a Mandarin sentence>" OUT=say.wav \\
  bash serve/percept.sh"""

    meet = f"""# the measured meeting recipe, as one pipeline: diarize, cut each
# turn at its own silence, transcribe per slice, then judge it on
# what the layer promises -- a searchable record, not a publishable
# transcript. 40 probes from the corpus's own annotation:
#   82.5 % reachable within +-5 s | worst timestamp error 4.5 s
#   verbatim findability 25 %
DIAR_EXTRA="{extra}" \\
  TASK=diarize INPUT=meeting.16k.wav bash serve/percept.sh
python3 tools/meeting-record.py --wav meeting.16k.wav \\
  --diar meeting.16k.diar.txt --asr-engine {eng}
python3 bench/retrieval-score.py meeting.16k.record.jsonl \\
  probes.tsv --tol 5"""

    flags = f"""TASK=diarize|asr|tts|align    INPUT=file    TEXT=text    OUT=file
DRY=1 bash serve/percept.sh     # print the pinned plan, run nothing
ASR_ENGINE=sensevoice|firered|aed|auto    VAD=auto|0|1    PUNCT=0
DIAR_EXTRA="<any sherpa flag>"    THREADS=n    MEM_FLOOR=10 (GiB)
MODEL_DIR=$HOME/models/percept    SHERPA_HOME=<one sherpa install>
# cores: diarize 48-63, asr/tts/align 64-79 (the engine floats
# unpinned); models are mmap-only, nothing is resident between files
# TASK=align is parked and says why: sherpa's aligner is a GMM/MFA
# one whose lexicons do not cover Chinese. DRY=1 still prints the
# plan, so the flag spelling stays checkable without a runtime."""

    return [("sh-diar", "Speaker diarization — who talked when", diar),
            ("sh-asr", "ASR — the default profile, and the VAD rule", asr),
            ("sh-aed", "ASR — the profile for meeting / far-field / accented speech", aed),
            ("sh-tts", "TTS — Chinese, on CPU", tts),
            ("sh-meeting", "A whole meeting, as a searchable record", meet),
            ("sh-flags", "Knobs and guards (all of it is env, no config file)", flags)] + http_blocks(front)


def http_blocks(front=None):
    """The two HTTP blocks, or [] when this tree has no front to describe.

    Same rule as every other block here: the ids are read from serve/percept-api.py's own table, so the curl a
    reader pastes and the 404 that names the ids back to them are one fact rather than two that can disagree. The
    addresses and the key are markers about.js fills in, because an origin belongs to the reader and a key is
    never printed.
    """
    if FRONT is None:
        return []
    asr_ids, tts_ids = _ids("asr"), _ids("tts")
    if not asr_ids or not tts_ids:
        return []
    aliases = ", ".join(sorted(FRONT.ALIASES))
    audio = [
        "# The two audio endpoints, at the address this page was",
        "# served from. Only the front door (serve/gateway.sh)",
        "# routes these two paths to the layer, and on this box",
        "# the door is the only LAN socket; the front is loopback.",
        "curl {{BASE}}/audio/transcriptions \\",
        "  -F file=@clip.wav -F model=" + asr_ids[0],
        '#   -> {"text": "..."}; the VAD segment bounds cut',
        "curl {{BASE}}/audio/speech \\",
        "  -H 'Content-Type: application/json' \\",
        '  -d \'{"model": "' + tts_ids[0] + '", "input": "<a sentence>",',
        '       "voice": "any"}\' --output say.wav',
        "",
        "# response_format: json|text for ASR, wav|pcm for TTS;",
        "# verbose_json and mp3 are refused, not faked. A non-WAV",
        "# upload wants ffmpeg; without it, a 415 that says so.",
        "# What each id is, and which fields are taken and then",
        "# ignored: GET /v1/models on the front. The door's own",
        "# /v1/models is the engine's: only audio routes here.",
    ]
    if (front or "").strip():
        audio += ["", "# Past the door, straight to the front itself:",
                  "curl {{FRONT}}/v1/audio/transcriptions \\",
                  "  -F file=@clip.wav -F model=" + ("aed" if "aed" in asr_ids else asr_ids[-1])]
    litellm = [
        "# litellm.yaml -- register both, then start the proxy:",
        "#   litellm --config litellm.yaml --port 4000",
        "model_list:",
        "  - model_name: asr-zh",
        "    litellm_params:",
        "      model: openai/" + asr_ids[0],
        "      # the base ends in /v1; litellm appends the route",
        "      api_base: {{BASE}}",
        "      api_key: {{KEY}}",
        "    model_info:",
        "      mode: audio_transcription",
        "      # without this line the calls still work, but the",
        "      # proxy health-checks the deployment with a chat",
        "      # completion and the engine answers that the model",
        "      # does not exist. Measured here, litellm 1.109.1.",
        "  - model_name: tts-zh",
        "    litellm_params:",
        "      model: openai/" + tts_ids[0],
        "      api_base: {{BASE}}",
        "      api_key: {{KEY}}",
        "      # no mode: for TTS. Its docs spell none anywhere,",
        "      # and a mode the proxy does not know is a config",
        "      # that will not load: inventing one is worse here.",
    ]
    if aliases:
        litellm += ["", "# " + aliases + " are accepted aliases, so a",
                    "# vendor's page pastes; they are not listed, because",
                    "# one capability shown twice reads as two capabilities."]
    return [("http-audio", "The two audio endpoints over HTTP", "\n".join(audio)),
            ("http-litellm", "Registering both in LiteLLM", "\n".join(litellm))]


def model_rows(models=None):
    """(task label, "MB · files present/absent") for the facts list, sizes read from disk."""
    models = models or {}
    out = []
    for key, label in LABELS.items():
        g = models.get(key)
        if not g:
            continue
        # No "all present" tail: the Absent row already answers that for every group, and per-group state only
        # matters when it is NOT present.
        tail = f" \u2014 {g['missing']} file(s) missing" if g["missing"] else ""
        out.append((f"{key.rstrip('?')}{' (optional)' if key.endswith('?') else ''}",
                    f"{label} \u2014 {g['mb']:,.1f} MB{tail}"))
    return out


def summary(journal=None, models=None, defaults=None):
    """The four facts a reader of the About page needs before the commands: where the weights are, what is
    missing, which cores the layer takes, and where its runs are recorded."""
    defaults = defaults or {}
    models = models or {}
    total = sum(g["mb"] for g in models.values())
    missing = [k.rstrip("?") for k, g in models.items() if g["missing"]]
    return {"model_dir": defaults.get("MODEL_DIR") or str(Path.home() / "models/percept"),
            "model_mb_total": round(total, 1) if models else None,
            "missing": missing,
            "cores": defaults.get("CORES_BY_TASK") or defaults.get("CORES") or "",
            "journal": journal or "",
            "sherpa_home": defaults.get("SHERPA_HOME") or ""}


if __name__ == "__main__":
    d = MODELS.launcher_defaults(HERE.parent / "percept.sh") if MODELS else {}
    inv = MODELS.model_inventory(d) if MODELS else {}
    for bid, cap, cmd in blocks(inv):
        print(f"### {bid} -- {cap}\n{cmd}\n")
    for label, row in model_rows(inv):
        print(f"{label}: {row}")
    print(summary(str(HERE.parent.parent / ".r9700-state/percept-runs.jsonl"), inv, d))
