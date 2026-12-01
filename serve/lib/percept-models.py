#!/usr/bin/env python3
"""serve/lib/percept-models.py -- what the perception layer needs on disk, read from its launcher, in one file.

Three surfaces want this answer: `serve/percept-watch.py` (:8094, the layer's own page), `serve/webui.py` (the
perception card and the About page's call instructions on the engine's Monitor port), and any test that wants to
ask "does this box actually have the aed pair". A second copy of the file list is a second claim about what the
launcher refuses on, and the launcher is the only thing that enforces it -- so the table lives here and both pages
read it.

`launcher_defaults()` is a parse of serve/percept.sh's own `${VAR:-default}` spellings rather than a re-typed
table, because a re-typed table is what made the page report the default ASR profile's models as missing once
already (the launcher assigns ASR_MODEL_DIR in two case branches; the first assignment is the one that wins).

Nothing here opens /proc or stats the host: the memory guard and the core-online check stay in the watcher that
owns them. This module answers one question -- which files, how big, present or not.
"""
import re
from pathlib import Path

# Per task, the files serve/percept.sh's NEED= list refuses without. A name ending in "?" is an OPTIONAL group:
# the zh accuracy profile, the punctuation model and the AED pair are flags, not required state, so a missing one
# is a capability this box does not have today -- never a broken task. AED is its own group because
# ASR_ENGINE=auto escalates into it and because the meeting recipe asks for it: a page has to be able to say
# "auto will escalate" or "auto cannot escalate", and folding it in with the punctuation model hides which part
# is absent.
TASK_FILES = {
    "diarize": (("SEG_MODEL", "segmentation-3.0.onnx"), ("SPK_MODEL", "campplus.onnx")),
    "asr": (("ASR_MODEL", "sense-voice-zh-en-ja-ko-yue-int8/model.int8.onnx"),
            ("ASR_TOKENS", "sense-voice-zh-en-ja-ko-yue-int8/tokens.txt")),
    "asr?": (("FIRERED_MODEL", "fire-red-asr2-ctc-zh_en-int8/model.int8.onnx"),
             ("FIRERED_TOKENS", "fire-red-asr2-ctc-zh_en-int8/tokens.txt"),
             ("PUNCT_MODEL", "punct-ct-transformer-zh-en-vocab272727-int8/model.int8.onnx")),
    "asr-aed?": (("ASR_ENCODER", "fire-red-asr2-zh_en-int8/encoder.int8.onnx"),
                 ("ASR_DECODER", "fire-red-asr2-zh_en-int8/decoder.int8.onnx"),
                 ("AED_TOKENS", "fire-red-asr2-zh_en-int8/tokens.txt")),
    "tts": (("TTS_ACOUSTIC", "matcha-icefall-zh-baker/model-steps-3.onnx"),
            ("TTS_VOCODER", "vocos-22khz-univ.onnx"),
            ("TTS_TOKENS", "matcha-icefall-zh-baker/tokens.txt"),
            ("TTS_LEXICON", "matcha-icefall-zh-baker/lexicon.txt")),
}

# The variables the launcher's own defaults are worth reporting. Everything else in its ${VAR:-...} set is
# either a runtime value (INPUT, OUT, SID) or an internal, and rendering those as configuration would be the
# page inventing a blank.
DEFAULT_VARS = ("TASK", "CORES", "THREADS", "MEM_FLOOR", "MODEL_DIR", "SHERPA_BIN", "SHERPA_HOME",
                "SEG_MODEL", "SPK_MODEL", "JOURNAL", "ASR_MODEL_DIR", "ASR_MODEL", "ASR_TOKENS",
                "VAD_MODEL", "TTS_MODEL_DIR", "TTS_ACOUSTIC", "TTS_VOCODER", "TTS_TOKENS",
                "TTS_LEXICON", "SID", "OUT")

TASKS_WITH_CORES = ("diarize", "asr", "tts", "align")


def expand(p, meta):
    """The launcher resolves $MODEL_DIR/$HOME in a shell at run time; a regex over its source sees the literal.
    Resolve the same variables so a caller stats the file a real run would stat."""
    if "$" not in str(p):
        return str(p)
    home = str(Path.home())
    md = str(meta.get("MODEL_DIR") or "") or str(Path.home() / "models/percept")
    out = str(p).replace("$MODEL_DIR", md.replace("$HOME", home)).replace("$HOME", home)
    # per-task model dirs (ASR_MODEL_DIR, TTS_MODEL_DIR): the launcher nests them, a reader has to unfold them
    # the same way or it stats a literal "$ASR_MODEL_DIR/..." and reports a file that exists as missing -- the
    # exact class of lie these pages exist to avoid.
    for k in sorted([k for k in meta if k.endswith("_DIR")], key=len, reverse=True):
        out = out.replace("$" + k, str(meta[k]))
    # ... and unfold once more, because those values are themselves written as "$MODEL_DIR/...".
    for k in sorted([k for k in meta if k.endswith("_DIR")], key=len, reverse=True):
        out = out.replace("$" + k, str(meta[k]))
    out = out.replace("$MODEL_DIR", md).replace("$HOME", home)
    return out if "$" not in out else out


def launcher_defaults(src):
    """serve/percept.sh's own defaults, unfolded from its source. `src` is a path.

    Two rules this parse learned the hard way:
      * FIRST assignment wins. The launcher's case block gives several tasks the SAME variable name
        (ASR_MODEL_DIR in the sensevoice branch and again in the firered one), and "last wins" made the page
        report the default profile's models as missing because it had unfolded the accuracy profile's directory.
      * CORES is per task. `DEF_CORES=` is set inside each task's case branch, so the answer is the first
        DEF_CORES after THIS task's label -- a greedy `.*` happily walks to the next task's range and reports
        that one.
    """
    text = Path(src).read_text(errors="replace")
    meta = {}
    for k, v in re.findall(r"\$\{([A-Z_]+)(?::-|\?=)([^}]*)\}", text):
        if k in meta:
            continue
        if k in DEFAULT_VARS:
            v = v.strip().strip('"')
            # THREADS defaults to the nested ${N_ONLINE:-8} form; the regex cannot finish it and the real number
            # is the online-cpu guard, so render the intent instead of the truncated text.
            if k == "THREADS" and (not v or "${" in v):
                v = "(online cpus)"
            meta[k] = v
    by_task = {}
    for task in TASKS_WITH_CORES:
        at = re.search(r"^\s+" + task + r"\)\s*$", text, re.M)
        if not at:
            continue
        nxt = re.search(r"\bDEF_CORES=(\S+)", text[at.end():])
        if nxt:
            by_task[task] = nxt.group(1)
    if by_task:
        meta["CORES_BY_TASK"] = " · ".join(f"{k} {v}" for k, v in by_task.items())
        meta.setdefault("CORES", by_task.get("diarize", "48-63"))
    return meta


def resolve(meta, var, default):
    """One file's path: the launcher's override if it names one, else MODEL_DIR + the built-in name."""
    return Path(expand(meta.get(var) or (Path(expand(meta.get("MODEL_DIR", ""), meta)) / default), meta))


def model_inventory(meta):
    """Per task: total MB, how many of its files are absent, and the per-file rows. No /proc, no host state."""
    inv = {}
    for task, specs in TASK_FILES.items():
        rows, mb, miss = [], 0.0, 0
        for var, default in specs:
            p = resolve(meta, var, default)
            try:
                sz = p.stat().st_size / 1e6
                mb += sz
                rows.append((p.name, round(sz, 1), str(p)))
            except OSError:
                miss += 1
                rows.append((p.name, None, str(p)))
        inv[task] = {"mb": round(mb, 1), "missing": miss, "files": rows}
    return inv


if __name__ == "__main__":
    import json
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent.parent / "percept.sh")
    m = launcher_defaults(src)
    print(json.dumps({"defaults": m, "models": model_inventory(m)}, indent=1, ensure_ascii=False))
