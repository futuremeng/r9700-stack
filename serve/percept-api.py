#!/usr/bin/env python3
"""serve/percept-api.py -- the perception layer's HTTP front: the two OpenAI audio endpoints, shelled to
serve/percept.sh one request at a time.

    POST /v1/audio/transcriptions   multipart: file= + model=       -> {"text": "..."}
    POST /v1/audio/speech           json: {"model","input","voice"} -> audio/wav
    GET  /v1/models                 the ids this front actually accepts
    GET  /health                    200 with the queue state (the watchers' liveness probe)

Why a façade and not a server. serve/percept.sh is the one owner of this layer's contract: the pinned core
ranges, the mmap-first model paths, the MemAvailable floor, the binary resolution, the run journal. A resident
model server would be a second copy of all of that, and a copy is what goes stale -- percept-models.py's header
says a page must not re-type the launcher's defaults, and a server that re-typed them would refuse on a
different day than the launcher does. So this file owns the wire and nothing else: it asks the launcher to run
the model, per request, exactly the way `TASK=asr INPUT=clip.wav bash serve/percept.sh` does. The layer stays
CLI-shaped underneath -- nothing is resident between requests, which is also what keeps it off the core budget
serve/sidecars.sh guards.

What that shape costs, said here rather than discovered: every request pays the wake. The models are read per
run (237 MB for the SenseVoice row, 776 MB for the firered one, 1.2 GB for the aed one), so a request is seconds
to minutes, not milliseconds -- 432.3 s of real speech is 81 s on the default row and 348 s on the aed row.
There is no streaming and no partial result: the answer is the whole transcript when the run ends. A client with
a 60-second HTTP timeout will give up on a long file and this file will still be running it; the ledger row is
written either way, so the run is still findable afterwards. serve/cpu-sidecars.md carries the measurements.

One run per task family at a time, because the launcher owns no lock and two runs of the same family share a
core range (64-79 for asr and tts, 48-63 for diarize). Every request gets its own directory under
.r9700-state/percept-api/, so two concurrent requests can never write the same artifact -- the launcher's own
artifact is derived from INPUT's name, which is why the temp names here are generated rather than taken from the
upload. When a family is busy and the queue is full the answer is 429 with a Retry-After, not a queue that grows
until someone's client times out and retries into a second minute of CPU.

The wire is OpenAI-shaped on purpose: that is the shape LiteLLM and the OpenAI SDK already speak. Two things the
real API accepts and this front cannot honour are stated instead of faked -- see IGNORED below and the
/v1/models `accepted_ignored` field, so a caller can read the answer rather than trust a page.

Knobs (all CLI flags, all defaulted in serve/percept-api.sh from the port map): --port, --bind, --launcher,
--state-dir, --journal, --key, --max-upload-mb, --max-waiting, --queue-wait-s, --run-timeout-s, --keep-s.
"""
import argparse
import email
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# One table for the ids this front accepts, because four surfaces read it: /v1/models, the About page's curl
# block, the About page's LiteLLM model_list, and the 400 that names the ids back to the caller. A model id
# typed in two files is an id that changes in one of them -- the failure percept-usage.py exists to prevent.
# The id IS the launcher's ASR_ENGINE, which is why the four rows are the four the launcher already documents;
# nothing here invents a fifth.
MODELS = {
    "sensevoice": {"task": "asr", "engine": "sensevoice",
                   "description": "SenseVoice int8: zh/en/ja/ko/yue, the default row"},
    "firered": {"task": "asr", "engine": "firered",
                "description": "FireRedASR2-CTC int8: the zh accuracy row (measured to LOSE to aed)"},
    "aed": {"task": "asr", "engine": "aed",
            "description": "FireRedASR2-AED: meeting / far-field / accented speech"},
    "auto": {"task": "asr", "engine": "auto",
             "description": "sensevoice, escalating on its own language tag (a measured no-op here)"},
    "matcha-zh": {"task": "tts",
                  "description": "Matcha zh-baker + vocos vocoder, 22.05 kHz mono wav out"},
}

# The ids the real OpenAI API uses, accepted as aliases so a config copied off a vendor's page still starts.
# Aliases are not listed by /v1/models: they exist so a paste works, and a listing that showed both would make
# one capability look like two.
ALIASES = {"whisper-1": "sensevoice", "tts-1": "matcha-zh", "tts-1-1106": "matcha-zh"}

# What the OpenAI request shape offers that this front accepts and then cannot act on. Stated in the 400-free
# path (a header) and in /v1/models rather than only in prose, because the honest failure of an ignored field is
# that everything looks fine and the caller's assumption quietly dies.
IGNORED = {
    "/v1/audio/speech": {"voice": "one speaker on this box: matcha-icefall-zh-baker, SID=0",
                         "speed": "the launcher passes no --speed to sherpa-onnx-offline-tts"},
    "/v1/audio/transcriptions": {"language": "SenseVoice tags the language itself; the row is not pinned to one",
                                 "prompt": "no decoding prompt exists in the sherpa path"},
}

# The transcript artifact carries per-segment bounds on the VAD path ("<start> - <end>: text"). OpenAI's
# response is one text, so the bounds are stripped for "text"; the timestamped form stays in the ledger's
# artifact, which is what the CLI and the meeting pipeline read.
STAMP = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:-->|->|--|-|\u2013)\s*(\d+(?:\.\d+)?)\s*:\s*(.*)$")
TTS_MAX_CHARS = 4096                      # the real API's cap; also one argv's worth of text
WAV_CONTAINERS = (".wav",)
AUDIO_CONTAINERS = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".webm")
CONFIG = {}                               # filled by main(); the handler reads it


class ApiError(Exception):
    """A refusal with an HTTP status and an OpenAI-shaped body."""

    def __init__(self, status, message, typ="invalid_request_error", param=None, headers=None):
        super().__init__(message)
        self.status, self.message, self.typ, self.param = status, message, typ, param
        self.headers = headers or {}


class Busy(Exception):
    """The family is occupied and the queue will not take another."""

    def __init__(self, family, message):
        super().__init__(message)
        self.family = family


class Slots:
    """One run per task family, a bounded number of requests waiting for it.

    The launcher has no lock: two runs of one family land on the same pinned core range and each gets about
    half the throughput its card promises, which is worse than waiting. The queue is bounded because an
    unbounded one turns a slow endpoint into many slow endpoints, and a client that has already timed out buys
    the box another minute of CPU.
    """

    def __init__(self, families, max_waiting, wait_s):
        self.sem = {f: threading.Semaphore(1) for f in families}
        self.waiting = {f: 0 for f in families}
        self.busy = {f: 0 for f in families}
        self.lock = threading.Lock()
        self.max_waiting, self.wait_s = max_waiting, wait_s

    def state(self):
        with self.lock:
            return {f: {"running": self.busy[f], "waiting": self.waiting[f]} for f in self.sem}

    def acquire(self, family):
        if self.sem[family].acquire(blocking=False):
            with self.lock:
                self.busy[family] += 1
            return
        with self.lock:
            if self.waiting[family] >= self.max_waiting:
                raise Busy(family, f"{family} is running and {self.waiting[family]} request(s) are already "
                                   f"queued for it (cap {self.max_waiting})")
            self.waiting[family] += 1
        try:
            if not self.sem[family].acquire(timeout=self.wait_s):
                raise Busy(family, f"{family} still busy after {self.wait_s} s of queue wait")
        finally:
            with self.lock:
                self.waiting[family] -= 1
        with self.lock:
            self.busy[family] += 1

    def release(self, family):
        with self.lock:
            self.busy[family] -= 1
        self.sem[family].release()


# ---------------------------------------------------------------- the launcher -------------------------------------------
def run_percept(env, timeout_s):
    """One `bash serve/percept.sh` with the given environment. (rc, stdout, stderr).

    start_new_session + killpg on timeout because the launcher's own children are the sherpa binaries: killing
    bash alone would leave a recognizer decoding on the pinned cores with nobody waiting for its artifact. The
    STOP=1 path in the launcher is deliberately NOT reachable from here -- its pkill pattern for asr
    (`sherpa-onnx-(vad-with-offline-asr|offline)`) also matches the tts and punctuation processes, so a stop
    that one request asked for would cancel other people's runs.
    """
    proc = subprocess.Popen(["bash", str(CONFIG["launcher"])], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_s if timeout_s > 0 else None)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        out, err = proc.communicate()
        raise ApiError(500, f"the run passed {timeout_s} s and was killed; see the ledger row and {env.get('LOG')}",
                       typ="server_error")


def status_from_failure(stderr_text, rc, log_path):
    """Map the launcher's refusal onto a status, by what it actually said.

    Every one of these is exit 1 in the launcher, and they are not the same problem to the caller: a missing
    model is a capability this box does not have (503, retry after the fetch), a memory refusal is a moment
    (503 with Retry-After), a bad task is the caller's own typo (400). Guessing one status for all of them is
    how "the endpoint is broken" gets reported when the box is simply out of RAM.
    """
    low = (stderr_text or "").lower()
    if "memavailable" in low and "floor" in low:
        return (503, "the box is under its memory floor, so the launcher refused to wake a model: "
                     + stderr_text.strip().splitlines()[-1], {"Retry-After": "60"})
    if "no sherpa-onnx binary found" in low:
        return (503, "no sherpa-onnx binary on this box (SHERPA_HOME/SHERPA_BIN in "
                     "~/.config/r9700-stack/native.env, or DRY=1 bash serve/percept.sh shows the plan)",
                {"Retry-After": "300"})
    if "missing " in low and "fetch targets" in low:
        return (503, "that model group is not on this box: " + stderr_text.strip().splitlines()[-1],
                {"Retry-After": "3600"})
    if "task must be" in low:
        return (400, stderr_text.strip().splitlines()[-1], {})
    tail = " | ".join((stderr_text or "").strip().splitlines()[-3:]) or "no output"
    return (502, f"serve/percept.sh exited {rc}: {tail} (log: {log_path})", {})


def prepare_audio(src, workdir):
    """Return a path the models can read, or refuse with the reason.

    16 kHz mono PCM16 is a model constraint, not a preference (the diarizer answers "Expect sample rate 16000.
    Given: 22050" and stops), and the launcher already resamples a WAV it can open. What the launcher cannot do
    is open anything that is not a WAV: its rate probe is python's wave module, which reports "unknown" for
    mp3/flac/m4a and therefore passes the file straight to a binary that expects PCM. So the non-WAV case is
    this front's job, and it needs ffmpeg; without ffmpeg the honest answer is a 415 that names the format, not
    a decode of garbage.
    """
    try:
        with wave.open(str(src)) as w:
            if w.getsampwidth() == 2:
                return src                      # PCM16 wav: the launcher resamples/downmixes it
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        dst = workdir / "input-16k.wav"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(dst)],
                           capture_output=True, text=True)
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 44:
            return dst
        raise ApiError(415, f"ffmpeg could not decode the upload as audio: {(r.stderr or '').strip()[:200]}",
                       typ="invalid_request_error", param="file")
    raise ApiError(415, "the upload is not a PCM16 WAV and this box has no ffmpeg to decode it; "
                        "send 16 kHz mono PCM16 WAV (what the models read natively)",
                   typ="invalid_request_error", param="file")


def read_body(handler, limit_bytes):
    """The request body, from Content-Length or chunked framing. Nothing is parsed here."""
    hdr = handler.headers
    if "chunked" in (hdr.get("Transfer-Encoding") or "").lower():
        chunks = []
        size = 0
        while True:
            line = handler.rfile.readline(64).strip()
            if not line:
                raise ApiError(400, "malformed chunked body", param=None)
            try:
                n = int(line.split(b";")[0], 16)
            except ValueError:
                raise ApiError(400, "malformed chunk size", param=None)
            if n == 0:
                while True:                                 # trailers until the blank line
                    t = handler.rfile.readline(4096)
                    if t in (b"\r\n", b"\n", b""):
                        break
                break
            size += n
            if size > limit_bytes:
                raise ApiError(413, f"the body exceeds the {limit_bytes // (1024 * 1024)} MiB this front takes",
                               param="file")
            chunks.append(handler.rfile.read(n))
            handler.rfile.read(2)
        return b"".join(chunks)
    try:
        n = int(hdr.get("Content-Length") or 0)
    except ValueError:
        raise ApiError(400, "Content-Length is not a number", param=None)
    if n > limit_bytes:
        raise ApiError(413, f"a {n / (1024 * 1024):.0f} MiB body exceeds the "
                            f"{limit_bytes // (1024 * 1024)} MiB this front takes; cut the file "
                            f"(the models decode in realtime, so a big upload is a long wait either way)",
                       param="file")
    return handler.rfile.read(n) if n > 0 else b""


def parse_multipart(ctype, body):
    """(fields, files) from a multipart/form-data body, through the stdlib's own MIME parser.

    Files are keyed by their PART name, which is right when there is one (`files["file"]`, what
    /v1/audio/transcriptions reads) and wrong when there are several: two `-F file=@a -F file=@b` both arrive named
    "file", and the second silently replaced the first. Found on this box 2026-12-12 through POST /api/lora/upload,
    where sending adapter_config.json and adapter_model.safetensors as two parts stored one file and then refused
    the adapter for want of a config. So a repeated part name gets a suffix (`file`, `file#2`, ...) and the first
    key is untouched -- the audio front's `files["file"]` still reads the same entry it always did.
    """
    msg = email.message_from_bytes(
        b"MIME-Version: 1.0\r\nContent-Type: " + ctype.encode("utf-8", "replace") + b"\r\n\r\n" + body)
    fields, files, seen = {}, {}, {}
    if not msg.is_multipart():
        raise ApiError(400, "this endpoint takes multipart/form-data with a file= part; the body arrived as "
                            "one part. LiteLLM and the OpenAI SDK send it correctly; a hand-rolled curl needs "
                            "-F file=@clip.wav", typ="invalid_request_error", param="file")
    for part in msg.walk():
        if part.get_content_maintype() == "multipart":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        data = part.get_payload(decode=True) or b""
        fn = part.get_filename()
        if fn is not None:
            n = seen.get(name, 0)
            seen[name] = n + 1
            files[name if n == 0 else f"{name}#{n + 1}"] = (fn, data)
        else:
            fields[name] = data.decode("utf-8", "replace").strip()
    return fields, files


def safe_ext(filename):
    """The upload's extension, or "". Only ever a lowercase suffix from the known list, because the path lands
    in the run ledger, which the launcher writes by string interpolation."""
    ext = os.path.splitext(filename or "")[1].lower()
    return ext if ext in AUDIO_CONTAINERS else ""


def new_workdir(req_id):
    d = Path(CONFIG["state_dir"]) / req_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def sweep(force=False):
    """Drop request directories older than --keep-s. The ledger outlives them: a row pointing at a swept path
    is the same kind of row a rotated log leaves, and --keep-s exists so a debugging operator can raise it."""
    now = time.time()
    if not force and now - sweep.at < CONFIG["sweep_s"]:
        return
    sweep.at = now
    root = Path(CONFIG["state_dir"])
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for p in entries:
        if not p.is_dir():
            continue
        try:
            if now - p.stat().st_mtime > CONFIG["keep_s"]:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


sweep.at = 0.0


def base_env(req_id, workdir, task):
    """The launcher's environment for one request. Everything the layer's own guards check stays in the
    launcher; this only names the paths, so the guard and the answer cannot disagree."""
    env = dict(os.environ)
    env.update(TASK=task,
               LOG=str(workdir / "percept.log"),
               JOURNAL=str(CONFIG["journal"]),
               OUT_TXT=str(workdir / "asr.txt"))
    env.pop("STOP", None)                       # the launcher's pkill pattern is wider than one run
    env.pop("DRY", None)
    return env, workdir / "asr.txt", workdir / "asr.punct.txt"


def transcribe(fields, files, req_id):
    if "file" not in files:
        raise ApiError(400, "no file= part: this endpoint transcribes an upload "
                            "(curl -F file=@clip.wav -F model=sensevoice)", param="file")
    model = (fields.get("model") or "").strip()
    engine = resolve_model(model, "/v1/audio/transcriptions")
    fmt = (fields.get("response_format") or "json").strip().lower()
    if fmt == "verbose_json":
        raise ApiError(400, "response_format=verbose_json needs per-word timestamps, and TASK=align is parked "
                            "(serve/cpu-sidecars.md: sherpa's aligner has no Chinese lexicon). Use json or text; "
                            "the segment bounds are in the run's artifact, whose path is in the ledger.",
                      param="response_format")
    if fmt not in ("json", "text"):
        raise ApiError(400, f'response_format must be "json" or "text" (got {fmt!r})', param="response_format")
    ignored = {k: v for k, v in IGNORED["/v1/audio/transcriptions"].items() if k in fields}
    fname, blob = files["file"]
    if not blob:
        raise ApiError(400, "the file= part is empty", param="file")
    workdir = new_workdir(req_id)
    src = workdir / ("upload" + safe_ext(fname))
    src.write_bytes(blob)
    with Slots.use("asr"):
        env, art, punct_art = base_env(req_id, workdir, "asr")   # OUT_TXT, so the artifact never depends
        # on the upload's name: two callers uploading the same file name must not write one artifact
        env["INPUT"] = str(prepare_audio(src, workdir))
        env["ASR_ENGINE"] = engine
        rc, out, err = run_percept(env, CONFIG["run_timeout_s"])
        if rc != 0:
            st, msg, hd = status_from_failure(err, rc, env["LOG"])
            raise ApiError(st, msg, typ="server_error" if st >= 500 else "invalid_request_error", headers=hd)
        # The punctuation pass writes a sibling artifact when the model is installed; its text is the better
        # answer for a caller that wants prose, so prefer it and never fail for its absence.
        text = ""
        for p in (punct_art, art):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
                break
            except OSError:
                continue
        if not text.strip():
            raise ApiError(500, "the run answered nothing at all: the artifact is empty "
                                f"(log: {env['LOG']}; on meeting slices this is usually the VAD stage, not the "
                                f"model -- see the VAD rule in serve/cpu-sidecars.md)", typ="server_error")
    # Both branches answer with the SAME text: the bounds are stripped for "text" as well as for the json
    # field, because switching response_format is not supposed to change what the caller reads, only how it is
    # wrapped. The timestamped form stays in the run's artifact, which is what the CLI and the ledger point at.
    body = transcript_text(text)
    if fmt == "text":
        return (200, body, "text/plain; charset=utf-8", ignored)
    return (200, json.dumps({"text": body}, ensure_ascii=False), "application/json; charset=utf-8", ignored)


def transcript_text(artifact):
    """The artifact's segment bounds stripped, joined into one text. Lines that are not timestamps pass through,
    which is what the no-VAD path (bare SenseVoice text) needs."""
    out = []
    for line in artifact.splitlines():
        m = STAMP.match(line)
        out.append(m.group(3) if m else line)
    return "\n".join(x for x in out if x.strip()).strip()


def synthesize(payload, req_id):
    model = str(payload.get("model") or "").strip()
    resolve_model(model, "/v1/audio/speech")
    text = payload.get("input")
    if isinstance(text, list):                    # the API's documented array form
        text = " ".join(str(x) for x in text)
    if not isinstance(text, str) or not text.strip():
        raise ApiError(400, 'input must be a non-empty string (this voice is zh: serve/cpu-sidecars.md '
                            'carries example sentences)', param="input")
    if len(text) > TTS_MAX_CHARS:
        raise ApiError(400, f"input is {len(text)} characters; this front caps it at {TTS_MAX_CHARS} like the "
                            f"API it stands in for (synthesis is realtime-ish, so a long input is a long wait)",
                       param="input")
    fmt = str(payload.get("response_format") or "wav").strip().lower()
    if fmt not in ("wav", "pcm"):
        raise ApiError(400, f'response_format {fmt!r} needs an encoder this layer does not have: the model '
                            f'emits a 22.05 kHz mono wav, so send wav (or say nothing, which means the same)',
                       param="response_format")
    ignored = {k: v for k, v in IGNORED["/v1/audio/speech"].items() if payload.get(k) is not None}
    workdir = new_workdir(req_id)
    with Slots.use("tts"):
        env, _art, _punct = base_env(req_id, workdir, "tts")
        env["OUT"] = str(workdir / "speech.wav")
        env.pop("OUT_TXT", None)
        env["TEXT"] = text
        rc, out, err = run_percept(env, CONFIG["run_timeout_s"])
        if rc != 0:
            st, msg, hd = status_from_failure(err, rc, env["LOG"])
            raise ApiError(st, msg, typ="server_error" if st >= 500 else "invalid_request_error", headers=hd)
        wav_path = Path(env["OUT"])
        try:
            blob = wav_path.read_bytes()
        except OSError as exc:
            raise ApiError(500, f"the run said done but left no wav at {wav_path}: {exc} (log: {env['LOG']})",
                           typ="server_error")
    if fmt == "pcm":                              # strip the header rather than re-encode anything
        try:
            with wave.open(str(wav_path)) as w:
                rate, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
                blob = w.readframes(w.getnframes())
                ctype = f"audio/L16;rate={rate};channels={ch};width={sw * 8}"
        except Exception as exc:
            raise ApiError(500, f"cannot strip the wav header: {exc}", typ="server_error")
    else:
        ctype = "audio/wav"
    return (200, blob, ctype, ignored)


def resolve_model(model, route):
    """The engine a model id selects, refusing with the ids that DO exist. Unknown ids are refused rather than
    defaulted: a front that silently ran sensevoice for a config that said firered would report accuracy the
    box never paid for."""
    if not model:
        raise ApiError(400, f'missing model=. {route} accepts {", ".join(model_ids_for(route))} '
                            f'(GET /v1/models for the list with what each row is)', param="model")
    mid = ALIASES.get(model, model)
    if mid not in MODELS or MODELS[mid]["task"] != task_for_route(route):
        aliased = [k for k, v in ALIASES.items() if v in model_ids_for(route)]
        raise ApiError(404, f'model {model!r} is not one this front answers on {route}; it accepts '
                            f'{", ".join(model_ids_for(route))}'
                            + (f" (or the aliases {', '.join(aliased)})" if aliased else "")
                            + ". In litellm_params.model write one of those names, not the public model_name.",
                      typ="invalid_request_error", param="model")
    return MODELS[mid].get("engine", mid)


def task_for_route(route):
    return "asr" if route.endswith("/transcriptions") else "tts"


def model_ids_for(route):
    task = task_for_route(route)
    return [m for m, v in MODELS.items() if v["task"] == task]


def models_payload():
    """GET /v1/models. The ignored fields ride on each entry (as `accepted_ignored`) rather than only in prose:
    a caller reading the listing should be able to learn that `voice` will do nothing without first sending a
    request and trusting the header. The route map is the single source for both halves of that."""
    return {"object": "list", "data": [
        {"id": m, "object": "model", "created": CONFIG["started"], "owned_by": "r9700-stack",
         "task": "audio/transcriptions" if v["task"] == "asr" else "audio/speech",
         "description": v["description"],
         "accepted_ignored": IGNORED["/v1/audio/transcriptions" if v["task"] == "asr"
                                   else "/v1/audio/speech"]} for m, v in MODELS.items()]}


class Handler(BaseHTTPRequestHandler):
    server_version = "r9700-percept-api/1.0"
    protocol_version = "HTTP/1.1"
    KEY = None

    def log_message(self, *a):
        pass

    # -- plumbing -----------------------------------------------------------------------------------------
    def send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_error_json(self, status, message, typ="server_error", param=None, extra=None):
        self.send(status, json.dumps({"error": {"message": message, "type": typ, "param": param,
                                                "code": None}}, ensure_ascii=False), extra=extra)

    def authorized(self):
        """--key is optional and off by default: this front binds loopback, and the door in front of it is the
        thing that keys the LAN (gateway.py: everything untabled is keyed by default). X-API-Key is what the
        other sidecars here accept; Authorization: Bearer is what an OpenAI client sends, so both work."""
        if not Handler.KEY:
            return True
        got = self.headers.get("X-API-Key") or ""
        auth = self.headers.get("Authorization") or ""
        if not got and auth.lower().startswith("bearer "):
            got = auth[7:].strip()
        return got == Handler.KEY

    def req_id(self):
        return f"{int(time.time())}-{secrets.token_hex(4)}"

    def noted(self, ignored):
        """The ignored fields ride back as a header: silence about an accepted-and-dropped field is the one
        failure mode a caller cannot see from the response body."""
        return {"X-R9K-Ignored": ",".join(sorted(ignored))} if ignored else {}

    # -- routes ------------------------------------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/monitor/health"):
            return self.send(200, json.dumps({"status": "ok", "service": "percept-api",
                                              "port": CONFIG["port"], "queue": SLOTS.state(),
                                              "journal": str(CONFIG["journal"])}))
        if not self.authorized():
            return self.send_error_json(401, "bad key", typ="authentication_error")
        if path == "/v1/models":
            return self.send(200, json.dumps(models_payload(), ensure_ascii=False))
        if path in ("/", "/v1", "/v1/audio"):
            return self.send(200, json.dumps({
                "service": "r9700-stack perception layer over HTTP",
                "endpoints": {r: {"models": model_ids_for(r),
                                  "accepted_but_ignored": IGNORED[r]} for r in IGNORED},
                "aliases": ALIASES,
                "through_the_door": "the gateway routes both paths here; its api_base ends in /v1",
                "launcher": str(CONFIG["launcher"])}, indent=1))
        self.send_error_json(404, f"no {path} here; this front serves "
                                 f"{', '.join(sorted(IGNORED))} plus /v1/models and /health")

    def do_POST(self):
        route = self.path.split("?", 1)[0].rstrip("/") or "/"
        if route not in IGNORED:
            # Exact match, like the door's own rule: /v1/audio/transcriptions-x must not be answered by this
            # front, because a 404 from the wrong server is the failure tests/test_gateway.py exists for.
            return self.send_error_json(404, f"no {self.path.split('?', 1)[0]} here; this front serves "
                                             f"{', '.join(sorted(IGNORED))}", typ="invalid_request_error")
        if not self.authorized():
            return self.send_error_json(401, "bad key", typ="authentication_error")
        req_id = self.req_id()
        try:
            limit = CONFIG["max_upload_mb"] * 1024 * 1024
            body = read_body(self, limit)
            if route.endswith("/transcriptions"):
                fields, files = parse_multipart(self.headers.get("Content-Type") or "", body)
                code, out, ctype, ignored = transcribe(fields, files, req_id)
            else:
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except ValueError as exc:
                    raise ApiError(400, f"body is not JSON: {exc}", param=None)
                if not isinstance(payload, dict):
                    raise ApiError(400, "body must be a JSON object", param=None)
                code, out, ctype, ignored = synthesize(payload, req_id)
            self.send(code, out, ctype, extra=self.noted(ignored))
        except Busy as exc:
            self.send_error_json(429, f"{exc}; this front runs one {exc.family} at a time because the "
                                      f"launcher has no lock and both runs would land on the same pinned "
                                      f"cores -- Retry-After is the queue wait, not a measurement of what "
                                      f"is left of the run in flight",
                                 typ="rate_limit_error", extra={"Retry-After": str(CONFIG["queue_wait_s"])})
        except ApiError as exc:
            self.send_error_json(exc.status, exc.message, exc.typ, exc.param, extra=exc.headers)
        except (BrokenPipeError, ConnectionResetError):
            pass                            # the client gave up on a minutes-long run: ordinary HTTP
        except Exception as exc:            # noqa: BLE001 -- one bad request must not take the serve down
            self.send_error_json(500, f"{type(exc).__name__}: {exc}", typ="server_error")


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--launcher", default=str(HERE / "percept.sh"))
    ap.add_argument("--state-dir", default=str(REPO / ".r9700-state" / "percept-api"),
                    help="one directory per request; swept after --keep-s")
    ap.add_argument("--journal", default=str(REPO / ".r9700-state" / "percept-runs.jsonl"),
                    help="the SAME ledger serve/percept.sh appends, so an API run is a ledger row like any other")
    ap.add_argument("--key", default=None, help="optional; the door keys the LAN path, this front is loopback")
    ap.add_argument("--max-upload-mb", type=int, default=512)
    ap.add_argument("--max-waiting", type=int, default=4, help="requests queued behind a run before 429")
    ap.add_argument("--queue-wait-s", type=float, default=900.0)
    ap.add_argument("--run-timeout-s", type=float, default=3600.0,
                    help="0 means no cap; a wedged recognizer then stays wedged until STOP=1")
    ap.add_argument("--keep-s", type=float, default=3600.0, help="how long a request directory survives")
    ap.add_argument("--sweep-s", type=float, default=60.0)
    a = ap.parse_args()
    Handler.KEY = a.key
    CONFIG.update(port=a.port, launcher=Path(a.launcher), state_dir=Path(a.state_dir),
                  journal=Path(a.journal), max_upload_mb=a.max_upload_mb, max_waiting=a.max_waiting,
                  queue_wait_s=a.queue_wait_s, run_timeout_s=a.run_timeout_s, keep_s=a.keep_s,
                  sweep_s=a.sweep_s, started=int(time.time()))
    Path(a.state_dir).mkdir(parents=True, exist_ok=True)
    sweep(force=True)
    Slots.SINGLE = Slots(("asr", "tts"), a.max_waiting, a.queue_wait_s)
    global SLOTS
    SLOTS = Slots.SINGLE
    if not Path(a.launcher).exists():
        print(f"percept-api: no launcher at {a.launcher} -- every request would fail; refusing to start",
              file=sys.stderr)
        return 1
    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"percept-api: http://{a.bind}:{a.port}/v1/audio/{{transcriptions,speech}}  "
          f"launcher {a.launcher}  journal {a.journal}  queue {a.max_waiting} waiting / 1 running per family")
    srv.serve_forever()
    return 0


class _SlotUse:
    """with Slots.use("asr"): -- acquire/release with the exception paths that actually happen."""

    def __init__(self, family):
        self.family = family

    def __enter__(self):
        SLOTS.acquire(self.family)
        self.held = True
        return self

    def __exit__(self, *exc):
        if getattr(self, "held", False):
            SLOTS.release(self.family)
        return False


Slots.use = staticmethod(_SlotUse)
SLOTS = None

if __name__ == "__main__":
    sys.exit(main() or 0)
