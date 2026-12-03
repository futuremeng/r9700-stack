#!/usr/bin/env python3
"""tests/test_percept_api.py -- the perception layer's HTTP front, driven by a stub launcher.

serve/percept-api.py owns the wire and nothing else: it shells one OpenAI-shaped request at a time to
serve/percept.sh and turns what the launcher says into a status. The real launcher owns this layer's
contract -- the pinned core ranges, the mmap-first model paths, the MemAvailable floor, the binary
resolution -- and this machine (macOS, no sherpa-onnx binaries) can neither run that contract nor
grade it, so the front is driven against a stub that implements the launcher's ENVIRONMENT contract:
TASK/INPUT/TEXT/OUT/OUT_TXT/LOG/JOURNAL in, artifact + one journal line + one `done:` line out. A
test that drove the real serve/percept.sh would grade the models, not the front, and would pass or
fail on every development machine for reasons the front had nothing to do with. The layer owns the
cores, the mmap and the memory floor; a test must not own those.

The second subject is the wire itself. It is OpenAI-shaped on purpose -- that is the shape LiteLLM
and the OpenAI SDK speak -- so most of what is checked here is also a check that a LiteLLM config
pasted off a vendor's page starts: the alias rows, the ids the 400/404 name back, the multipart
framing the SDK sends, and the fields this front accepts but cannot act on coming back in
X-R9K-Ignored instead of in silence.

Nothing here touches the box's real launcher, a model, a port beyond loopback, or the network: the
front boots with main() in a thread, --launcher pointed at a stub bash script under a tempdir, port
0 so the kernel hands back a free one, and one front at a time because CONFIG and SLOTS are module
globals (that is the file's own contract too: one process per boot). ffmpeg is exercised only if
this machine happens to have one; the PCM16 WAV passthrough -- what the models read natively -- is
fully tested either way.

Run: python3 tests/test_percept_api.py     (stdlib only)
"""
import contextlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MOD = os.path.join(ROOT, "serve", "percept-api.py")

fail = 0


def ck(name, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond or not detail else f"  {detail}"))


# ------------------------------------------------------------------ the stub launcher -------------------
# The contract it mirrors is serve/percept.sh as percept-api.py actually invokes it:
# `bash <launcher>` with TASK/INPUT/OUT/OUT_TXT/LOG/JOURNAL (+ASR_ENGINE for asr, TEXT/OUT for tts)
# in the environment. Switches the test flips -- and nothing else -- are STUB_FAIL, STUB_SLEEP,
# STUB_READY and STUB_PUNCT, documented in the script itself. bash + coreutils only: the RIFF bytes
# come from printf and /dev/zero, so this runs on any machine without python, ffmpeg or sherpa.
STUB = r"""#!/bin/bash
# Stub launcher for tests/test_percept_api.py. It answers the launcher contract percept-api.py
# invokes: write the artifact the front will read (${OUT_TXT:-${INPUT%.*}.asr.txt} for asr, $OUT
# for tts), append one journal line, echo one done: line, exit 0. The switches:
#   STUB_FAIL=mem|binary|model|decode   exit 1 with the real percept.sh's own refusal wording,
#                                       because the front maps statuses off those words
#   STUB_SLEEP=<seconds>              stay running after the artifact exists (the 429 queue check)
#   STUB_READY=<dir>                  mkdir it right before sleeping: the test's proof that the
#                                     run has started and the family slot is held -- polling the
#                                     artifact would race the slot acquire, this cannot
#   STUB_PUNCT=1                      also write the punct sibling the punctuation pass leaves

le16() { printf "\\$(printf '%03o' $(($1 % 256)))\\$(printf '%03o' $(($1 / 256 % 256)))"; }
le32() { printf "\\$(printf '%03o' $(($1 % 256)))\\$(printf '%03o' $(($1 / 256 % 256)))\\$(printf '%03o' $(($1 / 65536 % 256)))\\$(printf '%03o' $(($1 / 16777216 % 256)))"; }

art=""
wd=""
case "${TASK:-}" in
  asr) art="${OUT_TXT:-${INPUT%.*}.asr.txt}" ;;
  tts) art="${OUT:?stub: TASK=tts needs OUT}" ;;
  *)   echo "TASK must be diarize, asr, tts or align (got ${TASK:-})" >&2; exit 1 ;;
esac

case "${STUB_FAIL:-}" in
  mem)    echo "refused: MemAvailable 2 GiB < floor 8 GiB -- bring this up after the engine settles" >&2; exit 1 ;;
  binary) echo "no sherpa-onnx binary found (looked for: sherpa-onnx-offline) -- install it once and put it on PATH, or SHERPA_BIN=/path bash serve/percept.sh; DRY=1 shows the plan without it." >&2; exit 1 ;;
  model)  echo "missing /models/pinned/sense-voice/model.int8.onnx -- fetch targets in serve/cpu-sidecars.md (model checklist); DRY=1 shows what a real run would exec." >&2; exit 1 ;;
  decode) echo "sherpa-onnx-offline: FATAL: decoder error while decoding the input" >&2; exit 1 ;;
esac

wd="$(dirname "$art")"
if [ "$TASK" = asr ]; then
  # the VAD path's shape: one timestamped line per segment, which is exactly what the front's
  # STAMP regex exists to strip for the json answer.
  printf '0.10 --> 1.60: stub line one\n1.60 --> 3.20: stub line two\n' > "$art"
  if [ "${STUB_PUNCT:-0}" = 1 ]; then
    printf 'stub line one. stub line two.\n' > "${art%.*}.punct.txt"
  fi
else
  # a real RIFF wav -- the front reads it back with python's wave module for response_format=pcm,
  # so the header has to be right and a few zero samples are the audio.
  n=17640
  { printf 'RIFF'; le32 $((36 + n)); printf 'WAVE'
    printf 'fmt '; le32 16; le16 1; le16 1; le32 22050; le32 44100; le16 2; le16 16
    printf 'data'; le32 $n
    dd if=/dev/zero bs=$n count=1 2>/dev/null; } > "$art"
fi

# The child's own view of DRY/STOP, recorded per run: the front promises both are popped from the
# child environment, and the test runs with both SET in its own env so the promise is actually tested.
printf 'DRY=%s STOP=%s\n' "${DRY-}" "${STOP-}" > "$wd/env.txt"

if [ -n "${STUB_SLEEP:-}" ]; then
  mkdir "${STUB_READY:?stub: STUB_SLEEP needs STUB_READY}"
  sleep "$STUB_SLEEP"
fi

# The same ledger the real launcher appends -- the front passes JOURNAL, so every request that
# actually ran is one row. dir is not in the real row; here it is the evidence for the one-artifact-
# per-request claim, because the launcher derives its artifact name from INPUT and this stub's workdir
# is the fact under test.
mkdir -p "$(dirname "$JOURNAL")"
printf '{"ts": %s, "task": "%s", "dir": "%s", "engine": "%s", "input": "%s", "out": "%s", "rc": 0}\n' \
  "$(date +%s)" "$TASK" "$wd" "${ASR_ENGINE:-$TASK}" "${INPUT:-}" "${OUT:-$art}" >> "$JOURNAL"

if [ "$TASK" = tts ]; then
  echo "done: stub 0.4 s of audio -> $art"
else
  echo "done: stub transcribed 2 segments -> $art"
fi
exit 0
"""

# ------------------------------------------------------------------ wire helpers ----------------------
RAW_ARTIFACT = "0.10 --> 1.60: stub line one\n1.60 --> 3.20: stub line two\n"
STRIPPED = "stub line one\nstub line two"
PUNCTED = "stub line one. stub line two."
TTS_WAV_BYTES = 44 + 17640
TTS_PCM_BYTES = 17640


def pcm_wav_bytes(frames=4000, rate=16000):
    """PCM16 mono WAV -- what the models read natively, so no ffmpeg is on the tested path."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def multipart(fields, file_part=None, boundary="r9700bd"):
    """(body, content-type) the way the OpenAI SDK frames it: file= with a filename, fields bare."""
    body = b""
    for k, v in fields.items():
        body += ('--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n' % (boundary, k, v)).encode()
    if file_part:
        name, fname, blob = file_part
        body += ('--%s\r\nContent-Disposition: form-data; name="%s"; filename="%s"\r\n'
                 'Content-Type: application/octet-stream\r\n\r\n' % (boundary, name, fname)).encode() + blob + b"\r\n"
    body += ("--%s--\r\n" % boundary).encode()
    return body, "multipart/form-data; boundary=" + boundary


def req(port, method, path, body=None, ctype=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        h = dict(headers or {})
        if ctype:
            h["Content-Type"] = ctype
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    finally:
        conn.close()


def get(port, path, headers=None):
    return req(port, "GET", path, headers=headers)


def post(port, path, body, ctype, headers=None):
    return req(port, "POST", path, body=body, ctype=ctype, headers=headers)


def post_mp(port, fields, file_part=None, headers=None):
    body, ct = multipart(fields, file_part)
    return post(port, "/v1/audio/transcriptions", body, ct, headers)


def post_json(port, payload, headers=None):
    return post(port, "/v1/audio/speech", json.dumps(payload).encode("utf-8"), "application/json", headers)


def raw_send(port, head, body=b""):
    """One request straight off a socket with Connection: close, read to EOF. Needed where
    http.client's own framing would hide the framing under test: the 413 case must NOT drain its
    body into a blocked sendall (the front refuses by Content-Length before reading it), and the
    chunked case must arrive with no Content-Length at all."""
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    try:
        s.sendall(head + body)
        data = b""
        while True:
            d = s.recv(65536)
            if not d:
                break
            data += d
    finally:
        s.close()
    head_part, rest = data.split(b"\r\n\r\n", 1)
    lines = head_part.split(b"\r\n")
    status = int(lines[0].split(b" ")[1])
    hdrs = {}
    for l in lines[1:]:
        k, _, v = l.partition(b": ")
        hdrs[k.decode().lower()] = v.decode()
    return status, hdrs, rest


def jerr(body):
    return json.loads(body)["error"]


def journal_lines(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


class Front:
    """One boot of serve/percept-api.py in this process: main() on a daemon thread, argv pointed at
    a tempdir and port 0, and the constructed server captured so the test learns the real port and
    can end the boot. One at a time: CONFIG and SLOTS are module globals -- the file's own contract
    is one process per boot -- so a phase that needs different flags stops the front and boots a new
    one instead of running two."""

    def __init__(self, tmp, launcher, tag, extra=()):
        self.tag = tag
        self.state = tmp / ("state-" + tag)
        self.journal = tmp / ("journal-" + tag + ".jsonl")
        self.state.mkdir(parents=True)
        args = [MOD, "--port", "0", "--bind", "127.0.0.1", "--launcher", str(launcher),
                "--state-dir", str(self.state), "--journal", str(self.journal),
                "--sweep-s", "3600"] + list(extra)      # --sweep-s: only the sweep the test triggers
        self.srv, self.exc, self.rc = None, None, None
        self.out = io.StringIO()                         # the startup banner, for failure details
        real = mod.ThreadingHTTPServer

        def capture(*a, **k):
            s = real(*a, **k)
            s.daemon_threads = True
            self.srv = s
            return s

        mod.ThreadingHTTPServer = capture
        old_argv = sys.argv
        saved_streams = (sys.stdout, sys.stderr)
        sys.argv = args
        try:
            self.thread = threading.Thread(target=self._boot, daemon=True)
            self.thread.start()
            deadline = time.time() + 15
            while self.srv is None and self.exc is None and time.time() < deadline:
                time.sleep(0.01)
        finally:
            mod.ThreadingHTTPServer = real
            sys.argv = old_argv                        # parsed already: the server exists
            # _boot redirects the streams only to keep the startup banner out of the ok/FAIL list;
            # the banner prints in the moment between server construction and serve_forever, so this
            # settle + restore ends the capture there -- a with-block held through serve_forever
            # would swallow every ck() the test prints while the front is up.
            time.sleep(0.15)
            sys.stdout, sys.stderr = saved_streams
        if self.exc:
            raise self.exc
        if self.srv is None:
            raise RuntimeError("main() did not bind within 15 s: " + self.out.getvalue()[:300])
        self.port = self.srv.server_address[1]

    def _boot(self):
        try:
            with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.out):
                self.rc = mod.main()
        except BaseException as exc:                   # noqa: BLE001 -- re-raised in the test thread
            self.exc = exc

    def stop(self):
        if self.srv is not None:
            self.srv.shutdown()
            self.srv.server_close()
        self.thread.join(timeout=15)


# ------------------------------------------------------------------ module + env hygiene ------------
_spec = importlib.util.spec_from_file_location("percept_api", MOD)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

# The front forwards its own os.environ to the launcher, so the developer's shell must not leak
# launcher-contract names into every stub run.
for _k in ("TASK", "INPUT", "TEXT", "OUT", "OUT_TXT", "LOG", "JOURNAL", "ASR_ENGINE",
           "CORES", "MODEL_DIR", "SHERPA_HOME", "SHERPA_BIN",
           "STUB_FAIL", "STUB_SLEEP", "STUB_PUNCT", "STUB_READY"):
    os.environ.pop(_k, None)
# ... and STOP/DRY are the two the front promises to POP before the child runs, so they must be
# visibly set in the parent or the "child saw neither" claim would pass vacuously.
os.environ["DRY"] = "1"
os.environ["STOP"] = "1"

WAV = pcm_wav_bytes()

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    launcher = tmp / "stub-percept.sh"
    launcher.write_text(STUB)
    launcher.chmod(0o755)

    print("--- what the front says it is, before any request runs")
    front = Front(tmp, launcher, "A")
    try:
        pA = front.port
        # The watchers' liveness probe: percept-watch.py reads the journal because the layer publishes
        # no port, and /health is what tells them the front itself is up. A key there would make the
        # monitoring the first thing to break when a key is turned on, so it answers before auth.
        st, hd, body = get(pA, "/health")
        j = json.loads(body)
        ck("GET /health is 200 without a key and reports the queue state per family",
           st == 200 and j["status"] == "ok"
           and j["queue"] == {"asr": {"running": 0, "waiting": 0}, "tts": {"running": 0, "waiting": 0}},
           (st, body[:200]))
        st, hd, body = get(pA, "/")
        j = json.loads(body)
        ck("GET / states the endpoints, the aliases, and what is accepted but ignored",
           st == 200 and j["aliases"]["whisper-1"] == "sensevoice"
           and "language" in j["endpoints"]["/v1/audio/transcriptions"]["accepted_but_ignored"]
           and "voice" in j["endpoints"]["/v1/audio/speech"]["accepted_but_ignored"], body[:200])

        # One table feeds /v1/models, the About page, the LiteLLM block and the 400 that names ids
        # back; a caller comparing a pasted litellm model_list against this list must find the same
        # five rows -- and must NOT find an alias rendered as a second row for one capability.
        st, hd, body = get(pA, "/v1/models")
        j = json.loads(body)
        ids = [d["id"] for d in j["data"]]
        ck("GET /v1/models lists exactly the ids this front accepts, and nothing else",
           st == 200 and ids == ["sensevoice", "firered", "aed", "auto", "matcha-zh"], ids)
        ck("each row carries the task its route answers on",
           {d["id"]: d["task"] for d in j["data"]} ==
           {"sensevoice": "audio/transcriptions", "firered": "audio/transcriptions",
            "aed": "audio/transcriptions", "auto": "audio/transcriptions",
            "matcha-zh": "audio/speech"}, {d["id"]: d["task"] for d in j["data"]})
        ck("the aliases are not listed: whisper-1 next to sensevoice would read as two capabilities",
           not (set(ids) & {"whisper-1", "tts-1", "tts-1-1106"}), ids)

        print("--- transcriptions: the happy wire, and who gets to name the model")
        body_, ct = multipart({"model": "sensevoice"}, ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        e_ = json.loads(out) if st == 200 else {}
        ck('a PCM16 mono wav with model=sensevoice comes back {"text": ...} with the "<start> - <end>: " bounds stripped',
           st == 200 and e_.get("text") == STRIPPED and "-->" not in e_.get("text", ""), (st, out[:200]))
        last = journal_lines(front.journal)[-1] if front.journal.exists() else {}
        ck("the PCM16 wav reaches the launcher untouched: passthrough needs no ffmpeg, so a machine without one takes this path unchanged",
           os.path.basename(last.get("input", "")) == "upload.wav", last)

        body_, ct = multipart({"model": "sensevoice", "response_format": "text"}, ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        # The artifact on disk keeps the timestamped form; switching response_format is supposed to change
        # only the wrapper, not what the caller reads, so both branches run the artifact through
        # transcript_text(). This claim used to assert the opposite because the text branch returned the
        # artifact raw, which contradicted the file's own STAMP comment.
        ck("response_format=text answers text/plain with the SAME text the json field carries: bounds stripped both ways",
           st == 200 and hd.get("content-type", "").startswith("text/plain")
           and out.decode("utf-8") == STRIPPED and "-->" not in out.decode("utf-8"),
           (st, hd.get("content-type"), out[:120]))
        ck("and the timestamped form is still what the run left on disk (stripping is a response concern, not an artifact one)",
           (Path(journal_lines(front.journal)[-1]["dir"]) / "asr.txt").read_text() == RAW_ARTIFACT,
           journal_lines(front.journal)[-1])

        os.environ["STUB_PUNCT"] = "1"
        try:
            body_, ct = multipart({"model": "sensevoice"}, ("file", "clip.wav", WAV))
            st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        finally:
            os.environ.pop("STUB_PUNCT", None)
        ck("when the punctuation pass left its sibling artifact its text wins (its absence never failed the runs above)",
           st == 200 and json.loads(out).get("text") == PUNCTED, (st, out[:200]))

        body_, ct = multipart({"model": "whisper-1"}, ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        last = journal_lines(front.journal)[-1]
        ck("the alias whisper-1 runs exactly the row it aliases -- the ledger row's engine says sensevoice, not whisper",
           st == 200 and json.loads(out).get("text") == STRIPPED and last["engine"] == "sensevoice",
           (st, last))

        body_, ct = multipart({"model": "paraformer"}, ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        e_ = jerr(out)
        ck("an unknown model id is refused, not defaulted: 404 naming every id this route accepts (and its alias)",
           st == 404 and e_["type"] == "invalid_request_error" and e_["param"] == "model"
           and all(m in e_["message"] for m in ("sensevoice", "firered", "aed", "auto", "whisper-1")),
           e_["message"][:220])

        st, hd, out = post_json(pA, {"model": "sensevoice", "input": "x"})
        ck("an asr id posted to /v1/audio/speech is a 404 -- the id exists, just not for this task",
           st == 404 and "matcha-zh" in jerr(out)["message"], (st, out[:200]))

        body_, ct = multipart({}, ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        e_ = jerr(out)
        ck("a missing model= is a 400 that names the ids this route accepts, in the message and on param=model",
           st == 400 and e_["param"] == "model" and "sensevoice" in e_["message"], e_["message"][:200])

        print("--- routing is exact-match: the gateway's rule, restated here")
        # /v1/audio/transcriptions-x must 404 HERE; answered here it would be the wrong server replying
        # 200-shaped, which is the failure class tests/test_gateway.py exists for.
        ck("GET /v1/audio/transcriptions-x is a 404, not a transcriptions request with a typoed suffix",
           get(pA, "/v1/audio/transcriptions-x")[0] == 404)
        ck("GET /nope is a 404 that says what this front actually serves",
           get(pA, "/nope")[0] == 404)

        print("--- the multipart contract: what a hand-rolled curl gets for free")
        body_, ct = multipart({"model": "sensevoice"}, None)
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        ck("no file= part is a 400 pointing at the curl form, before any slot or run",
           st == 400 and jerr(out)["param"] == "file" and "no file=" in jerr(out)["message"], out[:200])
        body_, ct = multipart({"model": "sensevoice"}, ("file", "empty.wav", b""))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        ck("an empty file= part is a 400 too -- it must not reach the launcher as a zero-byte clip",
           st == 400 and jerr(out)["param"] == "file", out[:200])

        print("--- speech: the wav path, the ignored fields, and every refusal that costs no run")
        st, hd, out = post_json(pA, {"model": "matcha-zh", "input": "\u4f60\u597d", "voice": "anyone"})
        ck("speech answers with the launcher's real RIFF bytes, and X-R9K-Ignored names voice instead of dropping it silently",
           st == 200 and hd.get("content-type") == "audio/wav" and out[:4] == b"RIFF"
           and len(out) == TTS_WAV_BYTES and hd.get("x-r9k-ignored") == "voice",
           (st, hd.get("content-type"), len(out), hd.get("x-r9k-ignored")))
        st, hd, out = post_json(pA, {"model": "matcha-zh", "input": "\u4f60\u597d", "voice": "anyone",
                                     "speed": 1.5})
        ck("speed joins voice in X-R9K-Ignored: an accepted-and-dropped field the caller cannot see is the one failure mode silence hides",
           st == 200 and hd.get("x-r9k-ignored") == "speed,voice", hd.get("x-r9k-ignored"))

        for payload, why in ((({"model": "matcha-zh", "input": ""}), "empty"),
                             (({"model": "matcha-zh", "input": "   "}), "whitespace-only"),
                             (({"model": "matcha-zh"}), "absent")):
            st, hd, out = post_json(pA, payload)
            ck(f'speech refuses an input that is {why} with a 400 on param=input, before booking the slot',
               st == 400 and jerr(out)["param"] == "input", (st, out[:160]))
        st, hd, out = post_json(pA, {"model": "matcha-zh", "input": "\u5b57" * (mod.TTS_MAX_CHARS + 1)})
        ck("an input longer than TTS_MAX_CHARS is a 400 that names the cap (synthesis is realtime-ish; a long input is a long wait)",
           st == 400 and str(mod.TTS_MAX_CHARS) in jerr(out)["message"]
           and jerr(out)["param"] == "input", jerr(out)["message"][:160])
        st, hd, out = post_json(pA, {"model": "matcha-zh", "input": "hi", "response_format": "mp3"})
        ck("response_format=mp3 is a 400: the layer emits one wav and will not pretend to own an encoder",
           st == 400 and jerr(out)["param"] == "response_format", out[:200])
        st, hd, out = post_json(pA, {"model": "matcha-zh", "input": "\u4f60\u597d", "response_format": "pcm"})
        ck("response_format=pcm strips the RIFF header and says what the samples are: audio/L16 at the model's own rate",
           st == 200 and hd.get("content-type") == "audio/L16;rate=22050;channels=1;width=16"
           and len(out) == TTS_PCM_BYTES and out == b"\x00" * TTS_PCM_BYTES,
           (st, hd.get("content-type"), len(out)))

        body_, ct = multipart({"model": "sensevoice", "language": "zh", "prompt": "asr"},
                              ("file", "clip.wav", WAV))
        st, hd, out = post(pA, "/v1/audio/transcriptions", body_, ct)
        ck("language and prompt are accepted on transcriptions and named back in X-R9K-Ignored (SenseVoice tags the language itself)",
           st == 200 and hd.get("x-r9k-ignored") == "language,prompt", hd.get("x-r9k-ignored"))

        print("--- framing the SDKs use, and the guarantee behind it")
        body_, ct = multipart({"model": "sensevoice"}, ("file", "clip.wav", WAV))
        head = ("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                "Transfer-Encoding: chunked\r\nContent-Type: %s\r\n\r\n" % ct).encode()
        chunked = b""
        for i in range(0, len(body_), 4096):
            part = body_[i:i + 4096]
            chunked += ("%x\r\n" % len(part)).encode() + part + b"\r\n"
        chunked += b"0\r\n\r\n"
        st, hd, out = raw_send(pA, head, chunked)
        ck("a chunked upload with no Content-Length is read and transcribed like any other -- read_body must frame it, not guess",
           st == 200 and json.loads(out).get("text") == STRIPPED, (st, out[:160]))

        ok2 = True
        for _ in range(2):
            st, hd, out = post_mp(pA, {"model": "sensevoice"}, ("file", "same-name.wav", WAV))
            ok2 = ok2 and st == 200
        rows = journal_lines(front.journal)
        d1, d2 = rows[-2]["dir"], rows[-1]["dir"]
        ck("two uploads named the same get two artifact directories: the front generates the temp name, because the launcher derives its artifact from INPUT's name and one shared artifact is data loss",
           ok2 and d1 != d2 and (Path(d1) / "asr.txt").is_file() and (Path(d2) / "asr.txt").is_file(),
           (d1, d2))
        env_txt = (Path(d1) / "env.txt").read_text()
        ck("the child env the launcher runs in has STOP and DRY popped -- even with both exported to the front, so one caller's STOP cannot pkill another's run",
           env_txt == "DRY= STOP=\n", repr(env_txt))

        fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64
        st, hd, out = post_mp(pA, {"model": "sensevoice"}, ("file", "clip.mp3", fake_mp3))
        e_ = jerr(out)
        if shutil.which("ffmpeg"):
            ck("an upload the box's ffmpeg cannot decode ends in a 415 that names the format -- never a model decoding garbage",
               st == 415 and e_["param"] == "file" and "ffmpeg could not decode" in e_["message"],
               e_["message"][:200])
        else:
            ck("an upload on a box without ffmpeg ends in the same 415, said as this box has no ffmpeg",
               st == 415 and e_["param"] == "file" and "no ffmpeg" in e_["message"], e_["message"][:200])
            print("  note ffmpeg is not on PATH here: the transcode branch was not exercised; "
                  "the PCM16 passthrough above is the path the models read natively, and it was")

        print("--- a failing launcher comes back typed by what it said, not by a guessed 500")
        # percept.sh exits 1 for all four of these; they are not the same problem to a caller. NOTE:
        # the task brief said Retry-After for the memory case only -- the code gives every 503 branch
        # one (60/300/3600 s). TRUST THE CODE: presence is claimed for all three, value for mem.
        for switch, want in (("mem", 503), ("binary", 503), ("model", 503), ("decode", 502)):
            os.environ["STUB_FAIL"] = switch
            try:
                st, hd, out = post_mp(pA, {"model": "sensevoice"}, ("file", "clip.wav", WAV))
            finally:
                os.environ.pop("STUB_FAIL", None)
            e_ = jerr(out)
            ck(f"STUB_FAIL={switch} maps to {want} with an OpenAI-shaped error body (message/type/param/code)",
               st == want and e_["type"] == "server_error" and e_["message"].strip()
               and e_["param"] is None and e_["code"] is None, (st, e_["message"][:160]))
            if switch == "mem":
                ck("the memory-floor refusal is a moment, so it says when to come back: Retry-After 60",
                   hd.get("retry-after") == "60", hd.get("retry-after"))
            if switch in ("binary", "model"):
                ck(f"the {switch} refusal also carries a Retry-After ({hd.get('retry-after')} s)",
                   bool(hd.get("retry-after")), hd.get("retry-after"))
            if switch == "decode":
                # TRUST THE CODE: only the 503 branches carry a Retry-After; a 502 is "the launcher died
                # in a way nobody scheduled", and there is no honest time to say when it would end.
                ck("the 502 says nothing about when to come back -- it has no Retry-After to fake",
                   "retry-after" not in hd, hd.get("retry-after"))

        print("--- the ledger: one row per request that ran, refusals leave none")
        # Phase A ran exactly 8 asr stub runs (json, text, punct, whisper-1, language-ignored, chunked,
        # same-name x2) and 3 tts runs (voice, speed, pcm); every 400/404/413/415 above was refused
        # before the stub started, so the ledger is 11 rows -- a refusal that booked a run would show here.
        rows = journal_lines(front.journal)
        ck("one ledger row per successful request appended via the JOURNAL the front passes: 8 asr + 3 tts, refusals leave no row",
           len(rows) == 11 and [r["task"] for r in rows].count("asr") == 8
           and [r["task"] for r in rows].count("tts") == 3,
           (len(rows), [r["task"] for r in rows]))
    finally:
        front.stop()

    print("--- one running, one queueing: --max-waiting 0 turns the second request into a 429")
    # The launcher owns no lock and both runs of a family would land on one pinned core range, so the
    # queue is bounded -- and a client that has already timed out must not buy the box a second minute
    # of CPU by retrying into it.
    front = Front(tmp, launcher, "B", ["--max-waiting", "0", "--queue-wait-s", "9"])
    pB = front.port
    try:
        ready = tmp / "ready-B"
        box = {}

        def first():
            body_, ct = multipart({"model": "sensevoice"}, ("file", "clip.wav", WAV))
            box["r"] = post(pB, "/v1/audio/transcriptions", body_, ct)

        os.environ["STUB_SLEEP"] = "2.0"
        os.environ["STUB_READY"] = str(ready)
        t = threading.Thread(target=first, daemon=True)
        t.start()
        deadline = time.time() + 10
        while not ready.exists() and time.time() < deadline:
            time.sleep(0.02)
        # Polling the stub's ready marker (not the artifact) is what makes this deterministic: the
        # marker proves the subprocess started, so the family semaphore is provably held by request 1
        # by the time request 2 asks for it -- no sleep-guessing.
        ck("the in-flight run reached the launcher before the second request was answered",
           ready.exists(), "stub never wrote its ready marker")
        body_, ct = multipart({"model": "sensevoice"}, ("file", "clip.wav", WAV))
        st, hd, out = post(pB, "/v1/audio/transcriptions", body_, ct)
        e_ = jerr(out)
        ck("with --max-waiting 0 a second request while one runs is 429 rate_limit_error, not a queue that grows",
           st == 429 and e_["type"] == "rate_limit_error" and hd.get("retry-after") == "9.0",
           (st, hd.get("retry-after"), out[:160]))
        ck("and the 429 says the real reason: one run per family because the launcher has no lock",
           "launcher has no lock" in e_["message"], e_["message"][:220])
        t.join(timeout=30)
        ck("the refused second request did not disturb the one in flight: it still finishes 200",
           box.get("r", (None,))[0] == 200, box.get("r", ("",))[0])
    finally:
        os.environ.pop("STUB_SLEEP", None)
        os.environ.pop("STUB_READY", None)
        front.stop()

    print("--- the upload ceiling: refused at the framing layer, before anything is parsed")
    front = Front(tmp, launcher, "C", ["--max-upload-mb", "1"])
    pC = front.port
    try:
        head = ("POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                "Content-Type: multipart/form-data; boundary=b\r\nContent-Length: %d\r\n\r\n"
                % (2 * 1024 * 1024)).encode()
        st, hd, out = raw_send(pC, head, b"x" * 65536)
        e_ = jerr(out)
        ck("--max-upload-mb 1 answers a 2 MiB Content-Length with 413 naming both sizes, without reading the body",
           st == 413 and e_["param"] == "file" and "1 MiB" in e_["message"], (st, e_["message"][:200]))
    finally:
        front.stop()

    print("--- --key: optional, off by default, and both header spellings work")
    front = Front(tmp, launcher, "D", ["--key", "r9700-key"])
    pD = front.port
    try:
        # The front binds loopback and the gateway doors the LAN keyed by default; --key is the extra
        # lock. /health stays open even with one, because it is the watchers' probe, not a data path.
        ck("with --key set, /health still answers without credentials (it is the monitoring path)",
           get(pD, "/health")[0] == 200)
        st, hd, out = get(pD, "/v1/models")
        ck("without a key the data paths are a 401 authentication_error",
           st == 401 and jerr(out)["type"] == "authentication_error", out[:160])
        ck("X-API-Key -- what the other sidecars on this box accept -- opens /v1/models",
           get(pD, "/v1/models", headers={"X-API-Key": "r9700-key"})[0] == 200)
        ck("Authorization: Bearer -- what an OpenAI client sends -- opens it too",
           get(pD, "/v1/models", headers={"Authorization": "Bearer r9700-key"})[0] == 200)
        ck("a wrong key is refused exactly like none",
           get(pD, "/v1/models", headers={"X-API-Key": "not-the-key"})[0] == 401)
        st, hd, out = post_json(pD, {"model": "matcha-zh", "input": "x"}, headers={"Connection": "close"})
        ck("a POST without the key is refused before its body is read: no slot, no workdir, no run",
           st == 401, st)
        st, hd, out = post_json(pD, {"model": "matcha-zh", "input": "x"},
                                headers={"Authorization": "Bearer r9700-key"})
        ck("with the key the run happens and the wav is a wav", st == 200 and out[:4] == b"RIFF", st)
        print("  note the keyless half of this claim was asserted by phases A/B/C: every 200 there\n"
              "        arrived with no key header at all, on a front booted without --key")
    finally:
        front.stop()

    print("--- the workdir sweep: the ledger outlives the directory")
    front = Front(tmp, launcher, "E", ["--keep-s", "0"])
    pE = front.port
    try:
        st, hd, out = post_mp(pE, {"model": "sensevoice"}, ("file", "clip.wav", WAV))
        d = Path(journal_lines(front.journal)[-1]["dir"])
        ck("setup: the request ran and left its directory on disk", st == 200 and d.is_dir(), (st, str(d)))
        os.utime(d, (time.time() - 120, time.time() - 120))
        # sweep(force=True) directly, not by waiting: the background thread fires only every --sweep-s
        # (default 60 s), and the in-process module's sweep() is the very function that thread calls,
        # with the same CONFIG this front booted. force is what the startup pass itself uses.
        mod.sweep(force=True)
        ck("with --keep-s 0 a request directory past its keep window is gone after the sweep -- and the ledger row that points at it survives, which is the same kind of row a rotated log leaves",
           not d.exists() and front.journal.exists(), str(d))
    finally:
        front.stop()

    print("--- and main() will not boot on a launcher that is not there")
    # Every request through such a front would be a 502 forever; a server that answers is the worse
    # failure, so the refusal happens at startup with an explanation.
    old_argv = sys.argv
    buf = io.StringIO()
    sys.argv = [MOD, "--port", "0", "--state-dir", str(tmp / "state-F"),
                "--journal", str(tmp / "journal-F.jsonl"), "--launcher", str(tmp / "no-such-percept.sh")]
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = mod.main()
    finally:
        sys.argv = old_argv
    ck("--launcher pointing at nothing refuses to start (rc=1) rather than serve a front where every request would fail",
       rc == 1 and "refusing to start" in buf.getvalue(), (rc, buf.getvalue()[:200]))

print("\nfailures:", fail)
sys.exit(1 if fail else 0)
