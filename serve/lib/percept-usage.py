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

    api = api_blocks(front)
    return api + [("sh-diar", "Speaker diarization — who talked when", diar),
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
        "# What may be sent and what comes back -- every parameter,",
        "# every status, the fields taken and then ignored: the API",
        "# reference on this page. Said here rather than repeated",
        "# because a second copy of a parameter table is a table that",
        "# goes stale in one of the two places. The short version is",
        "# GET /v1/models on the front: ids, what each row is, and",
        "# accepted_ignored. The door's own /v1/models is the engine's:",
        "# only audio routes come here.",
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
    # 2026-12-08, both rows are live on the 192.168.1.130:4000 proxy, and calling
    # through that proxy taught two rules a curl to the door never meets: litellm's
    # OpenAI paths send a default of their own -- a voice string on speech,
    # verbose_json on transcriptions -- and this front 400s or ignores exactly
    # those two. The pane says so, because a caller who pastes only the yaml above
    # and then calls through the proxy gets a 400 naming neither field.
    litellm += [
        "",
        "# Calling through a proxy holding these rows, two fields a",
        "# curl to the door never meets must be sent by hand --",
        "# measured on 192.168.1.130:4000, 2026-12-08:",
        "#   speech requires a voice string (any); this box has one",
        "#   speaker and ignores it, litellm refuses without it;",
        "#   transcriptions sends response_format=verbose_json by",
        "#   default and 400s here (align is parked) -- send json.",
    ]
    if aliases:
        litellm += ["", "# " + aliases + " are accepted aliases, so a",
                    "# vendor's page pastes; they are not listed, because",
                    "# one capability shown twice reads as two capabilities."]
    return [("http-audio", "The two audio endpoints over HTTP", "\n".join(audio)),
            ("http-litellm", "Registering both in LiteLLM", "\n".join(litellm))]


# ----------------------------------------------------------------------------------------- API reference
WRAP = 68                     # about.js hard-wraps every paste block at 68; a wider line wraps inside itself


def _wrap(text, width=WRAP):
    """Hard-wrap every line, preserving each line's own indent. This was a no-op until 2026-12-07: it wrapped
    only lines whose indent was non-zero and every caller passed the default, so the reference shipped at 71-82
    columns in a 68-column pane -- which is a line wrapping itself inside a flag, the exact thing the width rule
    exists to prevent. A continuation line gets its own line's indent, because a wrapped description indented to
    column 2 reads as a new item."""
    out = []
    for line in text.split("\n"):
        ind = len(line) - len(line.lstrip())
        body = line[ind:]
        if len(line) <= width:
            out.append(line)
            continue
        limit = width - ind
        rows, cur = [], ""
        for w in body.split():
            if cur and len(cur) + len(w) + 1 > limit:
                rows.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            rows.append(cur)
        out.extend(" " * ind + r for r in rows)
    return "\n".join(out)


def _line(prefix, msg, indent=None):
    """A two-column row: `prefix`, then `msg` wrapped so every continuation line starts under the text beside the
    prefix. `_wrap` cannot build one, because it rejoins whitespace -- it took the alignment out of the 200 rows
    and the X-R9K-Ignored row by turning a 68-column line it had to reflow into "  200 text/plain, when ..." with
    the rest hanging off column 2. A prefix whose length is the continuation indent is the only shape that
    survives a reflow, and that is the rule here."""
    indent = len(prefix) if indent is None else indent
    limit = max(20, WRAP - indent)
    rows, cur = [], ""
    for w in msg.split():
        if cur and len(cur) + len(w) + 1 > limit:
            rows.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        rows.append(cur)
    return prefix + rows[0] + "".join("\n" + " " * indent + r for r in rows[1:])


def _row(code, msg):
    """A status row. The first continuation column is where the description starts beside the code, which is why
    it takes no indent of its own: "  400  " already occupies those columns."""
    return _line(f"  {code}  ", msg)


def api_blocks(front=None):
    """The two endpoints as an API reference rather than as curl blocks with comments: request shape, every
    parameter with where it goes and whether it is required, the response body, and each status with what earns
    it. This is the shape a caller reads a document in, and it is what the card was missing -- the curl blocks
    answer "what do I paste", never "what may I send, and what comes back".

    Nothing here is typed twice. The ids, the aliases, the accepted-and-ignored fields and the character cap all
    come out of serve/percept-api.py's own tables (MODELS / ALIASES / IGNORED / TTS_MAX_CHARS), so a parameter
    the front stops reading and a parameter the page still documents cannot both survive: tests/test_webui.py
    diffs the documented set against the set the front actually reads."""
    if FRONT is None:
        return []
    out = []
    for route, block in (("asr", _api_asr(front)), ("tts", _api_tts())):
        if block:
            out.append(block)
    return out


def _statuses():
    """What earns each status, read out of the front's own raise sites where the text is stable enough to
    summarise. 401/404/400 are universal; 415 and the 503 family are the two that surprise people, because on a
    box like this one of them is a moment rather than a mistake."""
    return [
        ("400", "no file= part, an empty file part, a response_format that is neither json nor text, a body "
                "that is not the shape this route takes, or a Content-Length that is not a number"),
        ("401", "bad key -- only when the front was started with one; none on this box by default"),
        ("404", "model not answered on this route. The message names the ids that are, so a pasted id from a "
                "vendor's page tells you what to paste instead"),
        ("413", "the upload is larger than --max-upload-mb (512 on this box). The cap exists because a WAV is "
                "the one container this front decodes without a decoder"),
        ("415", "the upload is not a PCM16 WAV and this box has no ffmpeg to decode it. The message names the "
                "format it saw"),
        ("429", "this family already has one run in flight and the queue is full. Retry-After is set"),
        ("503", "one of three: the box is under its memory floor (Retry-After 60), there is no sherpa binary "
                "(Retry-After 300), or that model group is not on this box yet -- the message says which"),
        ("500", "the run passed its timeout and was killed. The ledger row names the log"),
        ("502", "serve/percept.sh exited non-zero for a reason this front did not recognise. The message carries "
                "its last line and the path to its log -- the launcher's own words rather than a translation"),
    ]



# Two lines per parameter, the shape a 68-column pane can actually hold: the name and where it goes on one
# line, the description indented under it and wrapped at the pane's own width. One line per parameter meant a
# 48-character header and a 20-character description -- six lines of "TASK=align is" per parameter, which reads
# as a table and says nothing. Real API docs get away with one line because their panes are wider than this one.
NAME_COL = 20         # the column a description's continuation indent aligns to minus two
DESC_INDENT = 6


def _param(name, where, req, why):
    """One parameter, two lines: "  <name padded><where>, <required>" then the description indented to
    DESC_INDENT and hard-wrapped. `[:WRAP]` truncation is what this replaces -- it used to cut "accepted and
    ignored -- SenseVoice tags the language itself" down to "-- Se", a table with its interesting half missing."""
    head = f"  {name:<{NAME_COL}}{where}, {req}"
    limit = WRAP - DESC_INDENT
    rows, cur = [], ""
    for w in why.split():
        if cur and len(cur) + len(w) + 1 > limit:
            rows.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        rows.append(cur)
    return "\n".join([head] + [" " * DESC_INDENT + r for r in rows])


def _api_asr(front=None):
    """The ASR reference. `front` decides whether the past-the-door example may be printed at all -- see below."""
    ids = _ids("asr")
    aliases = sorted(k for k, v in FRONT.ALIASES.items() if v in ids)
    ign = FRONT.IGNORED["/v1/audio/transcriptions"]
    lines = [
        "POST /v1/audio/transcriptions     one upload in, one transcript out",
        "",
        "REQUEST",
        # _line, not a literal: the literal version was 73 columns in a 68-column pane, so _wrap reflowed it and
        # took the alignment column with it -- "Content-Type multipart/form-data" reads as prose, not as a field
        _line("  Content-Type   ", "multipart/form-data   (the only shape this route takes)"),
        _line("  Auth           ", "X-API-Key, or Authorization: Bearer -- only if the front was started "
                                 "with a key"),
        "",
        "PARAMETERS",
    ]
    lines += [
        _param("file", "form/file", "required",
               "the upload. PCM16 16 kHz WAV goes straight in; another container needs ffmpeg on this box, "
               "else 415"),
        _param("model", "form/text", "required",
               " | ".join(ids) + (" -- " + ", ".join(aliases) + " is accepted as an alias and is not listed by "
                                  "/v1/models" if aliases else "")),
        _param("response_format", "form/text", "optional",
               "json (default) | text. verbose_json is a 400 and not a silent field: it wants word timestamps, "
               "and TASK=align is parked"),
    ]
    for k, why in sorted(ign.items()):
        lines.append(_param(k, "form/text", "optional", "accepted and ignored -- " + why))
    lines += [
        "",
        "RESPONSE",
        "  200  application/json; charset=utf-8",
        '       {"text": "<transcript>"}',
        _line("  200  ", "text/plain, when response_format=text: the same string with the VAD segment bounds stripped. The format changes how you read the "
              "answer, never what the answer says"),
        _line("  X-R9K-Ignored  ", "header <fields> -- every field taken and then unused. Read it: the honest failure of an ignored field is that every "
              "response looks well and an assumption quietly dies"),
        "",
        "ERRORS",
    ]
    lines += [_row(c, m) for c, m in _statuses()]
    lines += [
        "",
        "EXAMPLE",
        "  curl {{BASE}}/audio/transcriptions \\",
        "    -F file=@clip.wav -F model=" + ids[0],
    ]
    # The past-the-door pair is guarded, and it was not until 2026-12-08. about.js substitutes {{FRONT}} with
    # `(phttp && phttp.front) || ""`, so on a payload that never declared the front this printed:
    #     curl /v1/audio/transcriptions -F file=@clip.wav ...
    # -- a curl with no host, offered as an example. The sibling http block above has always guarded this exact
    # line (`if (front or "").strip():`); the API reference was written later and did not inherit the rule.
    if (front or "").strip():
        lines += ["  # the door routes /audio/* here; past the door it is",
                  "  curl {{FRONT}}/v1/audio/transcriptions \\",
                  "    -F file=@clip.wav -F model=" + ids[0]]
    return ("api-asr", "POST /v1/audio/transcriptions — reference", _wrap("\n".join(lines)))


def _api_tts():
    ids = _ids("tts")
    aliases = sorted(k for k, v in FRONT.ALIASES.items() if v in ids)
    ign = FRONT.IGNORED["/v1/audio/speech"]
    cap = getattr(FRONT, "TTS_MAX_CHARS", 4096)
    lines = [
        "POST /v1/audio/speech            one sentence in, one WAV out",
        "",
        "REQUEST",
        _line("  Content-Type   ", "application/json"),
        _line("  Auth           ", "X-API-Key, or Authorization: Bearer -- only if the front was started "
                                 "with a key"),
        "",
        "PARAMETERS",
        _param("model", "json/text", "required",
               " | ".join(ids) + (" -- " + ", ".join(aliases) + " are accepted as aliases" if aliases else "")),
        _param("input", "json/text", "required",
               "non-empty, at most " + str(cap) + " characters; a 400 says so with the count. This voice is zh, "
               "so an English sentence is legal and sounds wrong"),
        _param("response_format", "json/text", "optional",
               "wav (default). mp3 is a 400 and not a transcode: this layer has no mp3 encoder"),
    ]
    for k, why in sorted(ign.items()):
        lines.append(_param(k, "json/text", "optional", "accepted and ignored -- " + why))
    lines += [
        "",
        "RESPONSE",
        _line("  200  ", "audio/wav, 22.05 kHz mono, Content-Length set. The bytes are a file: --output it; do "
                         "not buffer it into a string"),
        _line("  X-R9K-Ignored  ", "header <fields> -- every field taken and then unused"),
        "",
        "ERRORS",
    ]
    lines += [_row(c, m) for c, m in _statuses()]
    lines += [
        "",
        "EXAMPLE",
        "  curl {{BASE}}/audio/speech \\",
        "    -H 'Content-Type: application/json' \\",
        '    -d \'{"model": "' + ids[0] + '", "input": "<a sentence>",',
        '         "voice": "any"}\' --output say.wav',
    ]
    return ("api-tts", "POST /v1/audio/speech — reference", _wrap("\n".join(lines)))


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
