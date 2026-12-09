# CPU sidecars: the perception layer on the EPYC

The plan this directory's CPU processes live by. One page, because the budget (cores, memory, ports) is
one budget and it has to be readable next to the launchers that spend it.

## The measured starting point (this box)

* 4× R9700 under the standing Flash-Next launch: 30.3–30.5 GiB of 31.86 a card at util 0.96 — ~1.35 GiB
  spare a card, so no second serve on the cards, and every sub-15 ms model belongs on the CPU
  (same reasoning that put the embedding sidecar there: notes/embed-sidecar-box-test.md).
* Engine steady state: ~11 of 192 cpus (notes/native-4xr9700.md); embedding + rerank already pinned and
  measured to cost the launch 0.0–0.2 ms ITL / 0.3 % throughput at saturation.
* Free when this was written: a few dozen cores and ~18 GiB.
* Load windows are swap-I/O bound (110.6 GiB streamed through 93.8 GiB with 38.7 GiB pinned): anything
  started during a cold start pays for it, and 2026-11-01 showed what a big anon commit does
  (notes/load-oom-svm-wedge.md). mmap-only is the rule for every sidecar here.

## The budget

| Layer | What | Resident | Cores (taskset) | Form | Default at launch |
|---|---|---:|---|---|---|
| L0 — running | Qwen3-Embedding-0.6B (`embed.sh` TASK=embed, :8090), Qwen3-Reranker (`TASK=rerank`, :8092) | ~1.5 GiB | 16–31 / 32–47 (embed.sh defaults) | llama-server, mmap, daemon | **yes** — `serve/sidecars.sh`, from every launch path via [serve/lib/after-up.sh](lib/after-up.sh) after `/health`; `SIDECARS=off` declines |
| L1 — shipped | diarize (pyannote segmentation-3.0 + CAM++) — align parked, see the runtime table | 0 resident; ~60 MB touched per file | 48–63 (percept.sh default) | CLI-shaped (sherpa-onnx offline), no daemon | its **page** yes (:8094); the layer itself runs per file, on demand |
| L2 — shipped, on demand | asr (three profiles: SenseVoice-Small int8 237 MB, FireRedASR2-CTC 776 MB, FireRedASR2-AED 1235 MB), tts (Matcha zh-baker 75 MB + vocos vocoder 54 MB, + punctuation 76 MB) | 0 resident; ~0.7 GB touched while a file is in flight | 64–79 (percept.sh) | CLI-shaped, per file, mmap only | **no — deliberately**: nothing here should hold memory between recordings, and `STATUS` reports whether it *could* run |
| L3 — the rest | ~13 GiB left as the load shock absorber (page cache / SVM margin) | — | 8–15, 64–191 mostly idle | no model; this is what the cold start spends | — |

The ports are deliberately not in that table: they come from `serve/lib/ports.sh` (DOOR 8080, ENGINE 8180 on
this box, MONITOR 8181, EMBED 8090 / EMBED_WATCH 8091, RERANK 8092 / RERANK_WATCH 8093, PERCEPT_WATCH 8094 /
PERCEPT 8095),
which every launcher reads and which refuses a box where two names want one socket. `bash serve/sidecars.sh
STATUS` prints the resolved map with the provenance of every row (typed / machine-local file / repo default).

Disk, since the layer now has optional profiles and corpora on it: `~/models/percept` is 2.6 GB, of which 1.3 GB
is the two accuracy profiles (they are mmap'd on demand and never resident together) and 189 MB is the real-audio
corpus under `~/models/percept/corpus/` (the downloaded shards stay in `~/dl`, 708 MB of them). None of it is `mlock`ed, and the L3 row above is unaffected: a page cache
that has to evict a 39-minute meeting wav costs a re-read, not a swap storm.

Core map in words: the engine floats unpinned over everything and takes ~11; embed and rerank keep the
ranges embed.sh measured (16–31, 32–47); the perception layer takes the next free range (48–63) — one
range per serve, never two serves on one range; 8–15 stay empty for the engine's burst. cpu 17/113 are
offline and fall out of every range silently (host/offline-core.cpus). `serve/sidecars.sh` is the only thing
that can see all three ranges at once, so it is where a collision gets caught — before three processes are
started on the same sixteen cores.

Ordering rule, in both directions: **up** — engine first, L0/L1 after it reaches serving, which is why the
launch paths bring the group up once they see `/health` (every GPU launcher ends in `exec vllm serve`, so no
launcher can start what comes after itself — hence an observer, not a launcher; see below). **down** —
`./stop.sh` already stops monitors → door → sidecars (embed, rerank, percept) → engine, and the percept tasks
are enumerated from serve/percept.sh the same way embed's are read out of serve/embed.sh. `STOP=1 bash
serve/sidecars.sh` is the group alone, through those same launchers' own `STOP=1`.

## Who brings the group up, and who did not

The up half had one owner and four silent gaps. `serve/sidecars.sh` implements the rule, but until 2026-12-07
the only caller in the repo was `setup.py`'s step e — so a hand launch came up with the engine and the Monitor
page and no embed/rerank/perception, while `stop.sh`'s half of the same rule was always fine. The up direction
had nobody; the down direction always did.

It cannot be an ordered call from a launcher, because `serve/native.sh` ends in `exec vllm serve`: what it
starts cannot come after itself. So the decision lives in one observer, [lib/after-up.sh](lib/after-up.sh), and
this table is what it implements:

| entry point | engine | Monitor/About pages | the group | how |
|---|---|---|---|---|
| `./setup.sh` / `setup.py` | yes | yes | **yes** | its own step e after `/health`; `--no-sidecars` declines |
| `serve/native.sh` (production; `native-flashnext.sh` is a shim for it) | yes | `WEBUI=same` in-process, else `webui.sh` | **yes** | a detached waiter polling `/health` before the `exec` |
| `serve/serve.sh` (docker 27B/Flash-Next; `27b.sh` is a recipe over it) | yes | `WEBUI=1` | **yes** | the same hook on its last line, container already up |
| `bench/relaunch.sh` | yes | per `WEBUI` | **yes**, foreground | its caller waits for a complete instance, not a loaded one |
| `bash serve/sidecars.sh` | — | — | by hand | the authority on *what* comes up, whichever path asked |

Skips are printed rather than silent, because a launch must not inherit a failure from a group nobody asked
for: `SIDECARS=off` / `NOSIDECARS=1` names the by-hand command and exits 0; `DRY=1` / `METAONLY=1` start
nothing, because a preview that occupies a port makes the next real launch find it taken; two waiters for one
label meet an atomic `mkdir` lock instead of the same sixteen cores, and a lock older than `AFTER_UP_STALE`
(900 s) is taken over, because a box that hard-reset mid-launch has no other way out. Output goes to
`$HOME/logs/sidecars-<label>.log`.

**And the other direction, for anything measured beside a launch.** The group spends core ranges 16–47 and
pinned RAM right beside the engine, so "the sidecars were up" is part of the conditions a tok/s number was
taken under — the same reasoning that makes `probe32.sh` gate its power sampling on `gpu_busy_percent` instead
of sampling around the wave. `bench/quant_ab.sh` therefore runs `serve/sidecars.sh STATUS` **before** it takes
a single number, files the result with the arm as `sidecars-status.txt`, and records `residents` / `processes`
/ `names` / `requested` in that arm's `index.json`. The counting is [lib/sidecar-count.awk](lib/sidecar-count.awk),
one program shared by the receipt and `STATUS`, so neither can invent a second meaning for "up". A zero-resident
receipt prints which comparisons survive and which do not; `SIDECARS=off` writes a file too, because running
without the group is a condition worth recording and not a gap.

**The same hook renders the two pages, into the same file.** A launch is the only moment a page render can be
answered honestly -- the pages are up, the engine is answering, and the payload `tests/render-pages.sh` reads is
*that* launch's -- and before 2026-12-07 it ran by hand or when someone answered `setup.py`'s prompt, so the one
moment worth checking owed nothing. It is a tail and not a gate: node may not be installed (the renderer prints
its own SKIP and exits 0), and a launch that dies because its own monitor will not render is a launch that teaches
people to skip the monitor. `AFTER_UP_PAGES=0` declines it, naming the by-hand command; a preview renders nothing,
because nothing came up; `SIDECARS=off` still renders, because no group is not no engine. The verdict lands in
`$HOME/logs/sidecars-<label>.log` beside the group's own bring-up, so one `tail` answers both questions.

**The same hook takes the drafter's yield figure, into the same file.** A launch is also the only moment an
acceptance number can be attributed to a configuration -- and `bench/spec_yield.py` is what takes it, two `/metrics`
snapshots around one greedy request, printing `accepted/round` and `MAL` because DFlash2's published AL and LoopMax's
tau are the latter and equating the two meters has already cost this repo once. [notes/reaching-16.md](../notes/
reaching-16.md) owns why the unit is accepted tokens per verification round rather than tok/s, and the tool owns what
the engine says about its own block width; this page owns only *when* it runs. `AFTER_UP_SPECYIELD=0` declines it,
naming the by-hand command; a preview measures nothing; `SIDECARS=off` still measures, because no group is not no
engine; and a launch whose engine is still warming up prints that it did not answer rather than failing.

`tests/test_sidecars.py` holds this table: checks 26–33 pin the hook into all four entry points and the lock,
41–47 pin the render tail, its knob, and the three skips that are printed instead of silent, 55–58 pin the yield
tail the same way, and 34–36 pin the counter's arithmetic and the snapshot's place in the receipt.

## Guards

* `serve/sidecars.sh` starts nothing until the engine answers `/health` (`SIDECARS_WAIT`, then a refusal) —
  the ordering rule, enforced rather than documented — and it refuses the whole group below `MEM_FLOOR`.
* A missing prerequisite is a **printed skip**, never a silent one: no llama.cpp build, no GGUF (unless
  `SIDECARS_FETCH=1` says this file may pull 0.64 GB), no sherpa ONNX pair. The row names the command that
  fixes it, and `.r9700-state/sidecars.json` keeps the skipped names where the page can show them.
* `percept.sh` refuses to run below MEM_FLOOR (default 10 GiB MemAvailable) — the answer under memory
  pressure is "later", not "swap".
* No `--mlock` anywhere; weights by mmap/page cache only; KV/scratch anon sized deliberately (embed.sh's
  header carries the Committed_AS arithmetic).
* ONNX-based sidecars cap their intra-op threads (kokoro-js upstream #361 measured 1.9× aggregate
  throughput lost to default pools sized to all 192 cpus). sherpa binaries take --num-threads, which
  percept.sh sets to the ONLINE cpus in the pinned range, same arithmetic as embed.sh's -t.

## Acceptance protocol (Phase 1)

Executed as a step list with failure branches: `notes/cpu-phase1-checklist.md`. The four numbers it must
produce are restated here so this page stays the single source of truth for the budget: the sidecar must
cost the standing launch ±1 % aggregate, pswpout ≈ 0 while serving, MemAvailable ≥ 12 GiB steady, and a
cold start no slower than the recorded baseline.

1. `bash bench/probe32.sh` on the standing launch, before and after the first diarize run — aggregate
   within ±1 % — the pair is recorded in the checklist's results block.
2. During a diarize soak: pswpout delta ≈ 0 while serving (serving is allowed; the load window is not —
   see the ordering rule).
3. MemAvailable in steady state ≥ 12 GiB with L1 resident (that is also the threshold Phase 3's daemon
   uses to unload L2).
4. Cold-start time unchanged against the recorded baseline — the 13 GiB L3 buffer exists to protect it,
   so a cold start that got slower means L3 got spent and this page is stale.

## Monitor (:8094)

Phase 2's observer, pulled forward and now part of the default group: `serve/sidecars.sh` starts
`serve/percept-watch.sh` (:8094) beside the two 0.6B watchers, because its inventory card is what makes a
missing binary or a missing ONNX pair visible instead of a silent hole — the layer is CLI-shaped, so the page
reports the guards instead of polling a port. It reads the run journal (`serve/percept-watch.py`;
journal-driven because there is no resident port to poll). It renders the journal's rt/rc ledger, the live
inventory the launcher's guards check (binary, the two model files, online cpus in the pinned range,
MemAvailable vs MEM_FLOOR), and the host-memory card this page's acceptance is stated in. Observe only, like
embed-watch; `bash stop.sh --embedding` stops it. Its inventory unfolds the launcher's own defaults rather than
repeating them, because a duplicated list is a list that goes stale — and that cost one bug already: the launcher
assigns `ASR_MODEL_DIR` in two case branches, and unfolding the *last* assignment made the page report the default
profile's models as missing. First assignment wins now, and a profile's extra files render as optional. The door's card list (`SIDECAR_STATE`) is built from the
port map now, so the `/diarize` card is there without an env edit: `/v1/embeddings=...:8091/state.json`,
`/v1/rerank=...:8093/state.json`, `/diarize=...:8094/state.json`.

**What the ledger cards carry since the recommendations went in** (2026-12-01, asked for as "are there real-time
metrics for these runs?" — the answer was *yes, but only here, and they are all `rt`*). The layer is on demand, so
a "real-time" panel for it is a panel over the ledger, not over a port:

```
24 h per engine:   sensevoice 18 (rt 2.6x, 131 s audio / 19 s wall, 3 fails) - firered 1 - not recorded 4
auto escalated:    0 in 24 h        VAD actually taken: decoded directly 2 / through VAD 0   tags: yue x2
```

Those three lines exist because three measured facts were otherwise invisible while they were being acted on:
**which profile answered** (7-25 CER points per accent group between them), **how often `ASR_ENGINE=auto` paid for
a second decode** (measured to fire on everything this box feeds it, so the counter is a cost readout and a high
number is the bug, not the feature), and **which way the VAD rule went** (40 CER points on meeting slices). A row
that predates the fields renders as `未记录（旧行）` rather than `?`.

The arithmetic lives in `serve/lib/percept-stats.py` and **both pages read it from there**: this one, and the card
the Monitor on the engine's port (`:8181`) now carries — it rides `GET /api/status`, the payload the page already
polls, and keeps answering when the engine is unreachable, because the CPU layer does not depend on the GPU one.
A second aggregation of one ledger would have been two claims about the same runs; the shared module also made the
truncation case explicit, since the launcher appends with `>>` and a half-written last line is expected, not
exceptional (the reader skips it and keeps the rows before it). The card links to this page for inventory and
guards, with the URL built from the port map (`PERCEPT_PAGE`) rather than guessed.

**How to call the layer, on the About page** (`:8181/about`). The engine, the embedder and the reranker are all
reachable over HTTP, so About hands the reader a curl. The perception layer has no port, so until now the page had
nothing to say about the models this box actually has — and the commands are not guessable (`TASK=asr ASR_ENGINE=aed
INPUT=clip.wav`), least of all which of the four ASR rows to ask for. Six copy-paste blocks now sit under the curl
blocks: diarize (with the clustering flag), asr default (with the VAD rule and `PUNCT=0`), the hard-cases row (`aed`,
and the two measured losers next to it), TTS, the meeting recipe end to end, and one block of knobs. They come from
`serve/lib/percept-usage.py`; the file table that knows which weights are present is `serve/lib/percept-models.py`.
Both are read by three surfaces — the layer's own page, the About page, and the Monitor's card — because a table
typed twice is two claims about what `serve/percept.sh` refuses on. Two checks keep the direction honest:
`tests/render-about.mjs` rejects the rendered page if the knobs block names a variable the launcher does not read,
and `tests/test_webui.py` fails if the page types a command of its own or if any of those runtime strings needs a
glyph the Latin font subset lacks (the TTS example is a placeholder for exactly that reason).

One rule that surfaced while wiring the card and was caught by `tests/test_webui.py`: the Monitor's web assets are
**Latin-only** — the body font ships a Latin subset, so a CJK string in `serve/web/monitor.js` or `monitor.html`
draws a missing-glyph box. The ledger's own page (this one) is Chinese and uses system fonts, so the shared module
keeps the *data* language-neutral (`"unknown"`) and each surface labels it in its own language. That is the same
rule the recipe line follows: one source (`asr-auto.py --recipe`), rendered per surface.

## HTTP front (:8095)

The layer was CLI-only: `TASK=asr INPUT=clip.wav bash serve/percept.sh`. That is the right shape for a layer that
should hold nothing between files, and the wrong shape for a client that speaks a URL -- LiteLLM, the OpenAI SDK,
and anything else with a base URL cannot run a shell command. `serve/percept-api.py` (`PERCEPT` :8095 in the port
map, started by `serve/percept-api.sh`, which mirrors `serve/percept-watch.sh`) is the wire in front of it: a
stdlib `ThreadingHTTPServer` bound to loopback, owning the request and nothing else, shelling each request to the
launcher the way an operator does (`TASK=asr|tts` with `INPUT` / `TEXT` / `OUT` / `OUT_TXT` / `LOG` / `JOURNAL`).
It is the one resident piece of this layer: `serve/sidecars.sh` takes it as part of `auto`, and `stop.sh` stops it.

**How a caller reads it.** Two surfaces, one truth. `GET /v1/models` on the front answers with the ids, what each
row is, and `accepted_ignored` — the fields a request may carry and the front will take and then do nothing with,
which is the failure a caller cannot see from a 200. On the About page, the same tables generate an API reference
per endpoint (`serve/lib/percept-usage.py` reads `MODELS` / `ALIASES` / `IGNORED` / `TTS_MAX_CHARS` out of
`serve/percept-api.py` rather than typing them): request shape, every parameter with where it goes and whether it
is required, the response body, and each of 400 / 401 / 404 / 413 / 415 / 429 / 500 / 502 / 503 with what earns
it. `tests/test_percept_api_doc.py` holds three sets equal so the document cannot outlive the code — no phantom
parameter (every documented field is one the front reads, ignored ones included), no phantom status (every
documented code is raised, and none raised is missing), no phantom model id.

**Why a façade and not a model server.** `serve/percept.sh` is the single owner of this layer's contract: the pinned
core ranges, the mmap-first model paths, the `MemAvailable` floor, binary resolution, the run journal. A resident
model server would be a second copy of all of that, and a copy is what goes stale -- the same rule
`serve/lib/percept-models.py` states about the pages, and a serve that re-typed those defaults would refuse on a
different day than the launcher does. So this file owns the wire: it asks the launcher to run the model, per
request, and the guards that decide whether a run may happen at all stay where they are enforced. The layer stays
CLI-shaped underneath, which is also what keeps it off the core budget this page guards.

| Route | Request | Returns |
|---|---|---|
| `POST /v1/audio/transcriptions` | multipart: `file=` + `model=` | `{"text": "..."}` (`response_format=text` returns the same text unwrapped -- the segment bounds are cut in both shapes) |
| `POST /v1/audio/speech` | json: `{"model","input","voice",...}` | `audio/wav` -- 22.05 kHz mono (`response_format=pcm` returns the samples with no header) |
| `GET /v1/models` | -- | the ids this front accepts, each with its task and a description |
| `GET /` | -- | the whole shape in one answer: the ids per route, the `accepted_but_ignored` fields per route, the aliases, and which launcher it shells to |
| `GET /health` | -- | 200 with the queue state; the watchers' liveness probe |

The door routes both audio paths here (`serve/gateway.py` / `.sh`), by **exact** path and not by a `/v1/audio/`
prefix: a client that typos `/v1/audio/transcriptions-x` reaches the engine's 404, which at least names a server
that exists. The front itself binds loopback, and this box's LiteLLM hosts are other machines on the LAN, so the
address a caller is given is always the door's.

**The ids.** `sensevoice`, `firered`, `aed`, `auto` on `/v1/audio/transcriptions` and `matcha-zh` on
`/v1/audio/speech`; the id is the launcher's `ASR_ENGINE`, so the four rows are the four the launcher already
documents and nothing here invents a fifth. `whisper-1`, `tts-1` and `tts-1-1106` are accepted as aliases so a
config copied off a vendor's page starts, and are deliberately **not** listed by `/v1/models` -- a listing that
showed both would make one capability look like two. An unknown id is a 400/404 that names the ids that do exist,
because a front that silently ran `sensevoice` for a config that said `aed` would report accuracy this box never
paid for.

**What every request pays.** Nothing is resident between requests, so every request pays the model wake: 237 MB
read for the SenseVoice row, 776 MB for the firered row, 1.2 GB for the aed one. 432.3 s of real speech is 81 s on
the sensevoice row (5.3× realtime) and 348 s on the aed row; TTS is the cheap one, 7.2 s of speech in 1.64 s
(4.4×), out of the model as a 22.05 kHz mono wav. So a request here is seconds to minutes, not milliseconds, and
the timeout a caller sets has to be sized against the audio, not against a chat request.

**No streaming, and no partial result.** The answer is the whole transcript when the run ends. A client with a
60-second HTTP timeout will give up on a long file while the run keeps going -- and the run still writes its
ledger row, so the work is findable afterwards in `.r9700-state/percept-runs.jsonl` even though the socket is gone.

**One run per family, and the 429.** One `asr` run and one `tts` run at a time (asr and tts share cores 64-79; diarize
owns 48-63), because the launcher owns no lock and two runs of one family land on the same pinned range and each
gets about half the throughput its card promises -- worse than waiting. Waiting is bounded: a busy family queues a
limited number of requests, and past that the answer is 429 with a `Retry-After` rather than a queue that grows
until somebody's timed-out client retries and buys the box another minute of CPU. Every request gets its own
directory under `.r9700-state/percept-api/`, so two callers uploading the same file name never write one artifact.

**Fields it accepts and cannot honour.** The OpenAI API offers these; this front takes them, does nothing with
them, and says so -- in the `X-R9K-Ignored` header on the response and in the root answer's `accepted_but_ignored`,
because the honest failure of an ignored field is that everything looks fine while the caller's assumption quietly
dies.

| Route | Field | Why it is a no-op here |
|---|---|---|
| `/v1/audio/speech` | `voice` | one speaker on this box: `matcha-icefall-zh-baker`, SID=0 |
| `/v1/audio/speech` | `speed` | the launcher passes no `--speed` to `sherpa-onnx-offline-tts` |
| `/v1/audio/transcriptions` | `language` | SenseVoice tags the language itself; the row is not pinned to one |
| `/v1/audio/transcriptions` | `prompt` | no decoding prompt exists in the sherpa path |

**`response_format`, and what the upload may be.** ASR takes `json` and `text`, and both answer with the same text:
the `"<start> - <end>: "` bounds the VAD path puts in each artifact line are stripped for `text` exactly as they are
for the json field, because switching `response_format` is supposed to change the wrapper and not what the caller
reads. The timestamped form stays in the run's artifact, whose path is in the ledger. `verbose_json` is refused,
because per-word timestamps need `TASK=align`, which is parked (sherpa's own aligner is GMM/MFA and its lexicons do
not cover Chinese). TTS takes `wav` and `pcm`; `mp3`/`aac` are refused, because the model emits a 22.05 kHz mono wav
and this layer owns no encoder. On the way in, a PCM16 mono WAV goes to the launcher untouched (it resamples and
downmixes what its own `wave` probe can open); anything else is ffmpeg'd to 16 kHz mono here, because the launcher's
rate probe reports "unknown" for mp3/flac/m4a and would hand such a file straight to a binary expecting PCM. The
ffmpeg half is this front's own dependency, not the launcher's (which falls back to a stdlib resampler): on a box
without ffmpeg -- which is what the KeSpeech note above records for this one -- a non-WAV upload gets a 415 that
names the format, not a decode of garbage.

**Registering it in LiteLLM.** The shape is what LiteLLM's own docs spell (checked 2026-12-03). The names and
addresses below are not the docs' -- they are the registration that is actually live: made 2026-12-08 on the
proxy at **192.168.1.130:4000**, two rows called `asr-zh` and `tts-zh`, both pointed at this box's door.

```yaml
model_list:
  - model_name: asr-zh                        # ASR: the default row
    litellm_params:
      model: openai/sensevoice                # an id the front accepts, NOT the public model_name
      api_base: http://192.168.1.120:8080/v1  # the door; must end in /v1 for the OpenAI-SDK path
      api_key: none
    model_info:
      mode: audio_transcription               # this is what registers an audio-transcription deployment

  - model_name: tts-zh                        # TTS
    litellm_params:
      model: openai/matcha-zh                 # tts-1-1106 is an alias and works; the live row carries matcha-zh
      api_base: http://192.168.1.120:8080/v1
      api_key: none
```

The address in both rows is the door's, never the front's: `serve/percept-api.py` binds loopback, and the only
LAN-facing socket on this box is `serve/gateway.py`. On this box that door is **:8080** -- the port map above and
`serve/gateway.sh` both land there, and a box runs a door at all only if its machine-local file declares
`GATEWAY_PORT` (the map gives `DOOR` no repo default on purpose). `serve/gateway.py`'s own 18080 is a fallback for
a box that declares nothing, so dial the port `GATEWAY_PORT` says, which is what the About page does: it prints the
origin it was served from rather than a number this file typed.

The `mode` line is not decoration, and it is the one line a copied config loses. What this repo measured on
litellm 1.109.1 (the 2026-11-15 embedding work in `CHANGELOG.md`, verified against the engine behind this same
door): without `model_info.mode` the calls still work, but the proxy health-checks the deployment with a chat
completion, and the engine answers that the model does not exist. The audio front has the same shape of answer for
the same probe -- it serves two audio paths and 404s everything else -- so an ASR deployment registered without
`mode: audio_transcription` reads as broken in the proxy while it is serving. LiteLLM's docs spell **no** `mode:`
for text-to-speech anywhere, so the TTS row carries only `model` / `api_base` / `api_key`, and this page does not
invent one.

**Two rules for calling through that proxy** (measured 2026-12-08 on 192.168.1.130:4000, after those rows were
live; a curl straight to the door needs neither): litellm's audio paths send a default of their own, and this
front 400s or ignores exactly two of them, so a caller has to spell:

- `speech` requires a `voice` **string** -- litellm refuses the request before the door sees it (`'voice' is
  required to be passed as a string for OpenAI TTS`). This box has one speaker and ignores whatever arrives.
- `transcriptions` sends `response_format=verbose_json` by default, and 400s here -- verbose_json wants
  per-word timestamps and TASK=align is parked. Send `response_format=json` (or `text`).

```bash
# from the LAN, through the door
curl -s http://<box>:8080/v1/audio/transcriptions \
     -F file=@clip.wav -F model=sensevoice                      # -> {"text": "..."}

curl -s http://<box>:8080/v1/audio/speech \
     -H 'Content-Type: application/json' \
     -d '{"model":"matcha-zh","input":"开放时间早上九点至下午五点。"}' \
     --output speech.wav                                        # -> 22.05 kHz mono wav

# on the box itself, straight to the front (it is loopback; the door is the LAN path)
curl -s http://127.0.0.1:8095/v1/models
```

```bash
# through the proxy holding the rows above (the key is that proxy's, not this box's)
curl -s http://192.168.1.130:4000/v1/audio/speech \
     -H 'Authorization: Bearer <proxy key>' -H 'Content-Type: application/json' \
     -d '{"model":"tts-zh","input":"开放时间早上九点至下午五点。","voice":"any"}' \
     --output say.wav                                        # -> 22.05 kHz mono wav

curl -s http://192.168.1.130:4000/v1/audio/transcriptions \
     -H 'Authorization: Bearer <proxy key>' \
     -F file=@say.wav -F model=asr-zh -F response_format=json  # -> {"text": "..."}
```

A hand-rolled curl needs `-F file=@clip.wav` -- the endpoint takes `multipart/form-data` with a `file=` part, which
is what LiteLLM and the SDK send. And the sizes to expect: 7.2 s of speech came back in 1.64 s, so TTS is the one
family that feels interactive; ASR on anything longer than a sentence is a run, not a request.

## Runtime pinning status (honest column)

| Task | Status | Pin this |
|---|---|---|
| embed / rerank | shipped (`serve/embed.sh`) | — |
| diarize | **shipped, measured, and the shipped clustering default is wrong for long audio** (`TASK=diarize`) | sherpa-onnx v2.0.3 shared install, `SHERPA_HOME` in the machine-local file; segmentation-3.0 + CAM++ under `~/models/percept/` (checklist below). Flags are the v2.0.3 spellings — `--segmentation.pyannote-model`, `--embedding.model`, per-stage `--*-num-threads`; the older `--segmentation-model` form parses as an unknown option and a diarize run then reads as a broken pipeline rather than a typo |
| asr | **shipped and measured; the VAD stage is auto now** (`TASK=asr`) | SenseVoice-Small **int8** through that same binary (`--sense-voice-model` + silero VAD). Chosen over a GGUF runtime on purpose: sherpa-onnx is already required for diarization, so the ASR path adds no second runtime, and the same executable already speaks FireRedASR2 and Qwen3-ASR if the zh accuracy bar moves. `ASR_ENGINE=firered` is that second profile (FireRedASR2-CTC int8, fetched) — measured below, and on clean Mandarin it did **not** earn its cost; it stays for dialect and noisy audio, which nothing on this box can currently measure. `PUNCT_MODEL` adds the punctuation SenseVoice does not emit; `PUNCT=0` declines it. `ASR_ENGINE=aed` is the third profile and the one that wins on real audio — see "Real audio" below |
| tts | **shipped and measured** (`TASK=tts`) | Matcha zh-baker + vocos vocoder. Chosen over Kokoro on measured cost (the RTF note below). It carries a license caveat the model's own README states — the data-baker corpus is **non-commercial** — which is fine for this box and not fine for shipping a product voice |
| align | **parked, on purpose** | Three things decided it: sherpa's own `--fa` aligner is GMM/MFA whose lexicons do not cover Chinese; Qwen3-ForcedAligner-0.6B has no CPU runtime here and running it through the venv would be a large anon commit, which is the 2026-11-01 red line; and it pairs with whichever ASR is chosen, so deciding it before the accuracy bar is set would be a guess. `ALIGN_CMD` is what a decision looks like |

**Matcha over Kokoro, in numbers.** sherpa's own RTF table (Raspberry Pi 4, 4 threads — weak ARM cores, not this EPYC): `matcha-icefall-zh-baker` **0.391** against `kokoro-multi-lang-v1_0` **3.191**, at 75 MB against 350 MB. An L2 that holds nothing between files pays that gap on every wake, and the load window on this box is the swap-I/O one. What this box actually does is in "measured on this box" below — the Pi numbers are a floor, not a claim.

## Measured on this box (2026-12-01, first run)

Standing launch running throughout; 16 threads pinned per task; wall includes model load.

| Task | Content | wall | rt |
|---|---|---:|---:|
| tts | 27-char zh sentence → 7.21 s of audio | 1.64 s | **4.40×** |
| asr | that same 7.21 s clip | 1.10 s | 6.6× |
| asr | 26.15 s of four concatenated speakers (en/zh/ja/ko) | 1.77 s | **14.8×** |
| diarize | the same 26.15 s, four real speakers | 1.94 s | 13.5× |

The end-to-end check is the part worth keeping: TTS synthesized "语音识别、说话人分离和强制对齐…", ASR read it back as "语音识别说话人分离合强制对齐…" — one character wrong in 27, punctuation absent (SenseVoice emits no punctuation; that needs sherpa's punctuation model). Diarization answered four segments for four speakers, correctly.

Against the acceptance protocol above, with `bench/soak-percept.sh` holding diarize+asr+tts busy for the whole probe (78 rounds) and `bench/probe32.sh` as the wave:

| Wave | baseline | under L2 load | delta |
|---|---:|---:|---:|
| @32 ×300 | 1735.1 avg | 1721.7 avg | −0.8 % |
| @32 ×1200 | 1829.6 avg | 1819.7 avg | −0.5 % |
| @16 ×300 | 1185.8 avg | 1172.9 avg | −1.1 % — inside the row's own spread (1122…1220 baseline-to-load), so state it as "not resolved at @16", not as a cost |

`pswpout` moved 0 pages across the whole loaded probe, and MemAvailable bottomed at 30 GiB with three sherpa processes plus the two 0.6B llama-servers at 3.3 GiB combined RSS. So: the group is affordable, the ±1 % line is met at @32 and unprovable at @16.

### The two ASR profiles, measured against each other (`bench/asr-profile-compare.sh`)

Three sentences synthesized by the box's own TTS (so the reference text is known — there is no corpus here whose
transcript it knows), resampled once to 16 kHz, both profiles reading the same bytes, CER ignoring punctuation:

| Profile | clip1 | clip2 | clip3 | aggregate | rt |
|---|---:|---:|---:|---:|---:|
| `sensevoice` (default, 237 MB) | 2.9 % | 2.6 % | 7.3 % | **4.4 %** | 6.3–7.7× |
| `firered` (FireRedASR2-CTC int8, 776 MB) | 0.0 % | 10.3 % | 9.8 % | 7.0 % | 2.6–2.9× |

So the accuracy profile is worse on everything this box can actually measure: 2.4× the wake cost (776 MB against
237 MB, and this layer holds nothing between files) for 1.6 points of *extra* character error on 114 characters of
clean read Mandarin. Its documented strengths are dialect coverage (普通话 + 20 多种方言) and real-world audio —
neither of which exists on this machine, so no measurement here licenses swapping the default. Stated the other
way: the fetch is paid for and stays available as a flag, and this file will not claim "FireRedASR2 is the stronger
zh model" on the strength of 114 synthetic characters. If the zh bar ever moves, the row to try is the **AED**
variant (`asr-models/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26.tar.bz2`, 838 MB), not the CTC one measured here.

Punctuation costs one model load per segment — the segment boundary *is* the subtitle cue boundary, so one pass over
the joined text would punctuate across a speaker change: measured **264 ms per segment** (1057 ms on top of a 2.83 s
transcription of the 26 s four-speaker file). "开放时间早上九点至下午五点" came back "开放时间，早上九点至下午五点。".
A 40-segment recording pays ~10 s that way, which is what `PUNCT=0` is for.

## Real audio (2026-12-01): the measurements that changed the conclusions

Everything above this line was measured on audio this box made itself. That stopped being good enough the day
the ASR profiles disagreed with each other, so two corpora with reference text came in — `tools/speech-sample.py`
(parquet-sharded datasets → wav + manifest) and `tools/meeting-corpus.py` (a meeting + its RTTM + its TextGrid):

* **AISHELL-4** (HF `AISHELL/AISHELL-4`, **apache-2.0**), one mid-size meeting `M_R003S05C01`: 270.6 MB FLAC
  (8 channels, far-field conference device) → 74.9 MB mono 16 kHz wav, **2341 s, 6 speakers, 553 reference
  segments, 89.5 % of the room contains speech, 7.2 % of that is overlapped**.
* **KeSpeech** (HF mirror `TwinkStart/KeSpeech`; the mirror **declares no license**, so treat the download as
  local-measurement-only and check the upstream terms before shipping anything derived from it): one 437.5 MB
  test shard → **80 utterances, 432.3 s, 1166 reference characters, sampled round-robin over 9 accent/dialect
  groups** (Beijing, Ji-Lu, Jiang-Huai, Jiao-Liao, Lan-Yin, Mandarin, Northeastern, Southwestern, Zhongyuan).
  This box has no ffmpeg and no torchaudio, so decoding is libsndfile via
  `pip install --target ~/opt/pylibs soundfile` — a separate directory, because the engine's venv stays untouched.

### ASR: the accuracy profile wins on real audio, and the CTC row is the one that loses

`MANIFEST=… bash bench/asr-profile-compare.sh`, all three profiles reading the same bytes:

Measured through the VAD stage, which is what the layer did at the time:

| profile | CER (real, 1166 chars) | wall for 432.3 s of audio | rt |
|---|---:|---:|---:|
| `sensevoice` (default, 233 MB) | 19.3 % | 84.8 s | 5.1× |
| `firered` (CTC int8, 742 MiB) | 15.4 % | 187.3 s | 2.3× |
| `aed` (AED int8, encoder 817 MB + decoder 417 MB) | **11.9 %** | 340.2 s | 1.3× |

Re-measured after the VAD finding below (short inputs decode directly — see "Far-field meetings"), same 80
utterances: **`aed` 7.4 %, `sensevoice` 15.1 %, answered 80/80 both**. The stage change is worth about four points
on clean mobile speech and forty on far-field meeting speech, which is why it is the default and not a knob people
have to discover. (`firered` was not re-run under the new default; it is the row nobody recommends.)

The per-accent split is the whole story, and it is exactly where the heavy models claim their advantage
(CER per group, sensevoice / firered / aed):

| accent group | ref chars | sensevoice | firered | aed |
|---|---:|---:|---:|---:|
| Mandarin (clean read) | 135 | **2.2 %** | 5.2 % | 1.5 % |
| Southwestern | 118 | 44.9 % | **30.5 %** | 31.4 % |
| Jiang-Huai | 130 | 36.2 % | 17.7 % | **11.5 %** |
| Lan-Yin | 154 | 39.6 % | 39.6 % | **33.8 %** |
| Jiao-Liao | 126 | 15.1 % | 13.5 % | **9.5 %** |
| Zhongyuan | 121 | 9.9 % | 7.4 % | **4.1 %** |
| Northeastern | 122 | 9.0 % | 6.6 % | **4.1 %** |
| Ji-Lu | 135 | 7.4 % | 6.7 % | **0.7 %** |
| Beijing | 125 | **7.2 %** | **7.2 %** | 8.0 % |

(sensevoice/firered/aed columns above are the VAD-path run; under the current default the same groups read
sensevoice 3.0 / 1.6 / 6.6-34.4 and aed 1.5 / 2.4 / 0.0-26.6 — the ordering story is unchanged, the levels improve.)

So the earlier sentence in this file — "the accuracy profile does not earn its cost" — was right about the **CTC**
row and wrong about the family. On clean short audio the light model is fine (2.2 % on the Mandarin group, and it
is 4× cheaper than the AED row on everything). On accented, spontaneous mobile-app speech the AED row buys 7.4
points of CER for 4× the CPU. `ASR_ENGINE=aed` is that decision; nothing was swapped by default, because the audio
this layer has been asked about so far is clean and short, and the cost of the wrong default is paid on every file.

The synthetic mode is kept, with its variance stated: re-running it with all three profiles over the same three
sentences gave sensevoice 7.0 % where the previous run gave 4.4 % — **the box's own TTS is generative, so the
clips are not identical between runs**, and a 114-character sample moves by whole percentage points on its own.
That is a reason to treat the corpus numbers as primary and the synthetic ones as a smoke test.

### Which ASR profile to ask for (the recommendation, and the auto rule that did not survive)

`serve/lib/asr-auto.py --recommend` is the single source for what STATUS, the Monitor page and this file say,
because a copied sentence is how three surfaces become three claims. The recommendation is by scenario, not by
default, and it is the measured rows:

| job | profile | what it measured to cost, and to be |
|---|---|---|
| clean / near-field speech, short files | `sensevoice` (the default) | 15.1 % CER on 80 real mobile utterances, 5.3× realtime |
| meeting, far-field, accented or dialect speech | **`aed`** | 7.4 % CER on the same audio (every accent group better or equal: Jiang-Huai 7.7 vs 22.3 %, Southwestern 8.5 vs 36.4 %, Ji-Lu 0.0 vs 6.7 %); in the 39-minute meeting it reaches 80.0 % of probes against 77.5 % and 90.6 % right-voice against 83.9 %; 4.3× the CPU |
| `firered` (CTC) | — | the row that loses twice: 15.4 % on real audio with 2.3× rt, and no better than the light profile on synthetic. Fetched, measured, not recommended |

**`ASR_ENGINE=auto` exists, is measured, and is not recommended as a default.** It runs the light profile first and
escalates on the tag the recognizer itself emits -- the only signal available before paying for a second decode. The
signal turned out to be constant: **80/80 real KeSpeech utterances (nine accent groups, clean read Mandarin included)
and 2/2 clean synthetic Mandarin clips came back tagged `yue`.** So the rule fires on everything:

| profile | CER | wall for 432.3 s of real audio |
|---|---:|---:|
| `sensevoice` | 15.1 % | 81.0 s |
| `aed` | 7.4 % | 347.9 s |
| `auto` | 7.4 % (identical per accent group -- everything escalated) | **434.7 s** |

`auto` therefore pays both decodes for the accuracy it would have gotten by simply asking for `aed`. It stays
implemented, because the mechanism is where a signal that actually discriminates would plug in, and because the tag it
prints on stderr (`note: engine escalates sensevoice -> aed (the light profile's own tag: yue)`) is a useful
diagnostic -- on the meeting corpus it flagged exactly the far-field speaker whose Mandarin decoded at 4 %. What it is
not is a saving, and the plan line, the journal (`engine`, `engine_final`, `escalated`) and the recommendation string
all say so, so that nobody re-sells it in six months.

The recipe all four measured findings point at, in one block (also what `serve/sidecars.sh STATUS` prints and what
`bench/meeting-e2e.sh` now defaults to):

```bash
# a meeting, or anything far-field / accented: the light profile's two silent failures are both measured above
DIAR_EXTRA="--clustering.cluster-threshold=0.9" TASK=diarize INPUT=meeting.16k.wav bash serve/percept.sh
bash tools/meeting-record.py --wav meeting.16k.wav --diar meeting.16k.diar.txt --asr-engine aed
# clean, near-field, short files: the default is the right one, and it is 4.3x cheaper
TASK=asr INPUT=clip.wav bash serve/percept.sh
```

Forgetting the two flags is silent: 0.5 answers 70 clusters for 6 speakers, and the light profile returns nothing at
all for part of a meeting's slices. That is why they are printed on the STATUS line rather than left in a README.

### Far-field meetings: the wall was the VAD, not the model

One meeting, sliced by its own ground-truth turn boundaries (`tools/meeting-corpus.py`) and scored with
`MANIFEST=… bash bench/asr-profile-compare.sh`. 62 slices, 351.7 s of speech, cross-talk excluded:

| front end | stage | `sensevoice` CER | answered | `aed` CER | answered |
|---|---|---:|---:|---:|---:|
| mic 0 | VAD on (what the layer used to do) | 65.4 % | 35/62 | 60.4 % | 36/62 |
| mic 0 | **VAD off** | **25.6 %** | 62/62 | **13.6 %** | 62/62 |
| mean of all 8 mics | VAD on | 86.2 % | 23/62 | 84.1 % | 23/62 |

Read the middle row against the top one: **the recognizer hears far-field meeting speech fine; the voice-activity
stage was throwing it away.** Nearly half the slices came back as nothing at all, and the rest were scored against a
transcript the caller never got. Four-tenths of a CER, for a stage that costs nothing.

That is why `VAD` defaults to `auto` now: an input under 30 s is treated as already segmented — which is exactly what
diarization hands back — and decoded directly; longer inputs keep the VAD, because nobody decodes a 39-minute file as
one segment; an input that cannot be measured keeps the VAD, the safer of the two. The choice is printed on every run
(`vad: 0 (auto: <=30 s means already segmented)`) and recorded in the journal, because the gap between the two settings
is bigger than the gap between the models.

What the corpus says about itself, before any model gets blamed:

* **41.4 % of turn windows contain another speaker** (174 of 420), even though only 7.2 % of frames are multi-speaker —
  a TextGrid turn *contains* shorter interjections. An ASR scored on those slices is being asked to transcribe one
  voice out of two, so the tool writes the cross-talk-free subset (`manifest.solo.tsv`) separately and the table above
  uses it.
* Per speaker the spread is enormous: 17-21 % for one woman, 93-97 % for one man. Neither level (mean |sample|
  0.54-0.93 % of full scale for every speaker) nor disfluency density (0-4.2 % filler characters) explains it. The
  cheapest thing that did explain something is the model's own tag: SenseVoice marks that speaker `<|yue|>` —
  Cantonese — and then decodes his Mandarin at 4 % error. Tags are kept in the journal (`langs`) for this reason.
* Averaging the conference device's 8 mics — the cheap version of a beamformer — makes it **much worse** (86 % CER,
  and the VAD answers for even fewer slices): unaligned delays cancel the speech. A real beamformer is a different
  layer; this one is not it.

The honest shape of "searchable meeting record" on this box, then: diarization needs a clustering threshold (next
section), and ASR on meeting audio is a search aid at 13.6 % (aed) or 25.6 % (sensevoice) character error once the VAD
stops eating the audio — not a publishable transcript, and no CPU profile in this family changes that.

### The layer run as one pipeline on a 39-minute meeting, judged on search (`bench/meeting-e2e.sh`)

Everything above is per-stage. The claim the layer actually makes is a whole-pipeline one: **you remember
something was said in a meeting, you type part of it, you get the timestamp and the voice.** So run the pipeline
the way a caller would — diarize the meeting, cut its segments, recognize each one, index the result — and score
the result with 40 probes taken from the corpus's own annotation (never from the transcript being scored):

| profile | verbatim findable | found within ±5 s | ±2 s | MRR | right voice | ASR wall for the meeting |
|---|---:|---:|---:|---:|---:|---:|
| `sensevoice` (default) | 3/40 = 7.5 % | **31/40 = 77.5 %** | 28/40 = 70.0 % | 0.823 | 26/31 = 83.9 % | 355 s (6.6×) |
| `aed` | 8/40 = 20.0 % | **32/40 = 80.0 %** | — | 0.853 | 29/32 = 90.6 % | 1542 s (1.5×) |

Diarization of the same meeting takes 228 s (10.3×), so the default profile turns a 39-minute meeting into a
speaker-attributed, searchable record in **about 10 minutes of one pinned core range**, and the accuracy profile
in about 30. `pswpout` did not move during the whole run, and the record is 269 lines / ~8000 characters.

What the numbers say, in order of surprise:

* **Ctrl-F is not the interface.** The exact sentence appears verbatim in the record 7.5 % of the time (20 % with
  `aed`). Fuzzy, length-aware matching finds it 77.5 % of the time. Anyone building a UI on top of this must search
  by similarity; a browser find bar would fail on nine of ten things a person would look for.
* **The ranking is roughly right, and the scores are not.** Median best-match score 0.28 (Dice) while the winning
  line is the right line. Dice punishes length, and the diarizer's segments are not sentences — one 81-second
  segment contains a 10-character probe plus everything else said in it. `bench/retrieval-score.py` therefore prints
  a length-insensitive containment score beside it (median 0.60 for `sensevoice`, 0.80 for `aed`) — containment reads
  better as a confidence and ranks slightly worse (70.0 % vs 77.5 %), which is why both are shown and neither is
  called the answer.
* **The misses are short segments, not long ones.** Winning lines under 8 s: 17/25 found. 8-30 s: 11/11. Over 30 s:
  4/4 — and that last row is partly an artifact of a window-based metric (a long line overlaps almost any nearby
  window), which is why ±2 s is printed next to ±5 s. Where the diarizer cuts a 2-3 second fragment of far-field
  speech, the recognizer has nothing to work with.
* **`aed` buys 2.5 points of reach, 4 points of right-voice, and doubles verbatim findability — for 4.3× the CPU.**
  On the pipeline the accuracy profile is much closer to breaking even than the per-sentence comparison suggested,
  because search tolerates wrong characters and rewards fewer empty lines (`aed` produced no empty lines; the
  default produced 3).
* Nothing about this makes the record publishable: 7845 characters of `sensevoice` text at ~26 % character error is
  a way to *find* what was said, not to quote it.

### Segment granularity: the cuts needed looser bars to fire on far-field audio, and both profiles then measured the same trade

The diarizer's segments are turns, not sentences — at `cluster-threshold=0.9` the longest was **81 seconds** and 15 of
270 record lines were over 30 s. That costs the record twice: one recognition over 81 s of far-field audio answered
nothing (3 of 269 segments), and a retrieval hit inside an 81-second line pins a listener to a minute-wide window
instead of a sentence. `tools/meeting-record.py` therefore cuts long segments at their own silence (20 ms frames;
silence must be ≥ 0.35 s, at least *N* dB under the segment's loudest frame **and** under an absolute floor; no cut may
create a stub shorter than half the cap). Same meeting, same diarization, same 40 probes, both profiles:

| profile / cut policy | lines | longest line | reach ±5 s | reach ±2 s | MRR ±2 s | boundary error (median / worst) | verbatim | ASR wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sensevoice`, no cuts | 269 | 81.0 s | 77.5 % | 70.0 % | 0.761 | 0.4 / 8.5 s | 7.5 % | 354.7 s |
| `sensevoice`, strict bars (25 dB / −40 dBFS) | 270 | 81.0 s | 77.5 % | — | — | 0.5 / 8.5 s | 7.5 % | 321.6 s |
| `sensevoice`, shipped bars (15 / −30) | 308 | 25.2 s | **80.0 %** | **72.5 %** | **0.779** | **0.2 / 4.5 s** | 7.5 % | 354.3 s |
| `aed`, no cuts | 269 | 81.0 s | 80.0 % | 75.0 % | 0.808 | 0.4 / 12.3 s | 20.0 % | 1542.3 s |
| `aed`, strict bars | 270 | 81.0 s | 82.5 % | 77.5 % | 0.820 | 0.3 / 12.3 s | 22.5 % | 1550.8 s |
| `aed`, shipped bars | 308 | 25.2 s | **82.5 %** | **77.5 %** | **0.826** | **0.3 / 4.5 s** | **25.0 %** | 1728.7 s |

Three readings, in the order the evidence supports them:

* **The strict bars are nearly a no-op on far-field audio.** They find **1 cut in the 24 segments over 20 s** — a
  39-minute meeting does not go quiet. The ±1-probe differences in the strict rows are therefore inside the noise of a
  40-probe sample and are reported as unresolved, not as gain.
* **What the cuts change is not the headline reach but the tail.** For `aed` the reach is identical at both tolerances
  (82.5 % / 77.5 %) whether segments are 81 s or 25 s long, while the **worst** timestamp error collapses from 12.3 s
  to 4.5 s — which follows mechanically from the longest line, and is the number that decides whether "jump to it" is
  usable. For `sensevoice` the strict-tolerance reach does move (70.0 → 72.5 %) along with the same tail effect
  (8.5 → 4.5 s).
* **Nothing measured worse, and one thing got better for free:** verbatim findability on `aed` went 20.0 → 25.0 %, the
  opposite of what cutting words would do, and 11 % more text came out of the same audio. Cost: +11 % wake
  (308 decodes instead of 269) — 1728.7 s instead of 1542.3 s for a 39-minute meeting.

So the shipped pair is now 15 dB / −30 dBFS, and the strict pair is one flag away
(`--split-drop-db 25 --split-floor-db -40`, or `SPLIT_DROP_DB` / `SPLIT_FLOOR_DB`) — reach for it if a corpus ever shows
word-chopping, because that is what it refuses. Sensitivity is measured rather than guessed: on this meeting
25/−40 finds 1 cut in 24 segments, 20/−34 finds 15 cuts in 10, 15/−30 finds 39 cuts in 21, 10/−26 finds 41 in all 24.
One meeting is still one meeting; the claim this file makes is that both profiles measured the same direction and
neither regressed, not that the effect generalises.

### Diarization: the shipped clustering default is wrong for long recordings

Same meeting, `bash bench/diarize-real.sh`. Reference: 209,470 frames of speech (10 ms grid). The only thing
changed between rows is `DIAR_EXTRA`:

| clustering | clusters answered (6 real) | frame error | presence-only error | wall |
|---|---:|---:|---:|---:|
| default (`cluster-threshold=0.5`) | **70** | 54.0 % | 50.6 % | 224 s |
| `cluster-threshold=0.7` | 23 | 25.5 % | 14.6 % | 225 s |
| `cluster-threshold=0.9` | 8 | **21.3 %** | **1.8 %** | 196 s |
| `num-clusters=6` | 6 | 30.6 % | 1.4 % | 236 s |

Three things this says, none of them comfortable:

* The default **invents 70 speakers for 6** and misses half the speech frames on a 39-minute far-field file, yet
  the same default on a 300 s excerpt of the *same room* answers 8 clusters with 20.9 % frame error. The failure
  grows with the length of the file, which is what clustering drift looks like — so a diarize run on a long
  recording is not "the same thing, slower", it is a different failure mode.
* Getting the headcount right is not the goal: `num-clusters=6` answers 6, and scores *worse* (30.6 %) than 0.9
  answering 8, because forcing K merges across speakers to fill the count.
* 0.9 is not free. The 26-second control file with four hand-picked voices stays correct at 0.5 and 0.7 and
  **merges two of the four at 0.9**. So there is no default that is right on both, and the launcher therefore
  prints the numbers instead of choosing: a long recording with no `DIAR_EXTRA` gets a `note:` naming the
  threshold, the two measured outcomes, and this file.

`presence-only` is printed beside `frame error` on purpose: the layer reports one speaker per frame, so on a file
with 7.2 % overlap the speaker-set metric has a floor above zero and quoting it alone would blame the model for
the interface.

Two measurement hazards this session actually paid for, now guarded against:

* **Never edit a script a running harness execs once per item.** Bash reads the file at exec time, so a half-written
  launcher answered `syntax error near unexpected token ;;'` for one slice of a comparison, and editing
  `bench/asr-profile-compare.sh` *while it was running* killed that bench before its scorer ever ran (the numbers in
  the table above were re-run after that). The bench now records the launcher's mtime at both ends and appends a
  WARNING naming the risk when it moved.
* **A CER alone hides the failure it is mostly made of.** `bench/asr-score.py` prints `answered n/m` and the CER over
  answered slices separately: an unanswered slice is a detection failure, not a mis-transcription, and folding the two
  together is how a 42 %-silence problem read as a bad model for most of an afternoon.

## Model checklist (fetch targets for the perception layer)

Verified through the mirror 2026-11-27 (exact curl commands in notes/cpu-phase1-checklist.md §3):

* pyannote **segmentation-3.0**, sherpa export → `~/models/percept/segmentation-3.0.onnx`
  (`csukuangfj/sherpa-onnx-pyannote-segmentation-3-0`, ungated, 6.1 MB).
* **CAM++** speaker embedding, sherpa export → `~/models/percept/campplus.onnx`
  (`csukuangfj/speaker-embedding-models`, file `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`, 27 MB).
  A zh-cn model on a zh-heavy corpus is the point; for predominantly-English corpora pick the
  `_en_voxceleb` sibling in the same repo and say so in the record.
* sherpa-onnx **one install, one binary per task**: `sherpa-onnx-v2.0.3-linux-x64-shared.tar.bz2` (29.9 MB)
  unpacked to `~/opt/sherpa-onnx`, `SHERPA_HOME=/home/jiulu/opt/sherpa-onnx` in the machine-local file. Each
  task takes its own executable from `$SHERPA_HOME/bin`; `SHERPA_BIN` stays the single-binary escape hatch,
  and the launcher puts `$SHERPA_HOME/lib` on `LD_LIBRARY_PATH` itself, because a shared build that cannot
  resolve libonnxruntime looks like a broken model. DRY (`DRY=1 TASK=<t> bash serve/percept.sh`) prints the
  pinned command and every missing file, and starts and downloads nothing — same DRY contract as here.
* L2, fetched 2026-12-01 at a measured 0.68 MiB/s through the proxy (304 MB ≈ 8 min):
  `asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2` (165.8 MB) →
  `~/models/percept/sense-voice-zh-en-ja-ko-yue-int8/`, `asr-models/silero_vad.onnx` (0.6 MB),
  `tts-models/matcha-icefall-zh-baker.tar.bz2` (75.5 MB) — and the gotcha the docs warn about that a
  directory listing does not: **Matcha needs its vocoder downloaded separately**,
  `vocoder-models/vocos-22khz-univ.onnx` (53.9 MB) → `~/models/percept/vocos-22khz-univ.onnx`.
  Unpacked: 237 MB (ASR) + 88 MB + 54 MB, all mmap, none mlocked.
* L2 accuracy + punctuation, fetched 2026-12-01 (585 MB ≈ 15 min at the same measured proxy speed):
  `asr-models/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2` (520.5 MB → 776 MB unpacked
  `model.int8.onnx`) → `~/models/percept/fire-red-asr2-ctc-zh_en-int8/`, and
  `punctuation-models/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2`
  (64.7 MB → 76 MB) → `~/models/percept/punct-ct-transformer-zh-en-vocab272727-int8/`. Both are optional:
  the page lists them as an optional profile, so a box without them shows a missing *capability*, never a
  broken task.
* L2 AED profile, fetched 2026-12-01 (838.6 MB ≈ 21 min):
  `asr-models/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26.tar.bz2` →
  `~/models/percept/fire-red-asr2-zh_en-int8/` (`encoder.int8.onnx` 817 MB + `decoder.int8.onnx` 417 MB —
  two files, two flags `--fire-red-asr-encoder`/`--fire-red-asr-decoder`, same binary and same cores as the other
  profiles). This is the row that wins on real audio; see "Real audio". The proxy dropped this connection twice at these sizes — `curl -C -` with retries is what
  finished it, and a fetch script that cannot resume will not.
* `TASK=asr` and `TASK=diarize` resample any input to 16 kHz themselves (the diarizer answers "Expect
  sample rate 16000. Given: 22050" and stops) — ffmpeg when the box has it, else a stdlib linear
  interpolation, and the run prints which one it used.

## Explicitly not on the CPU

* A second 27B-class LLM: the cards carry Qwen3.8-27B at ~200 TPS single-stream in the pod's own
  catalogue; the CPU path tops out near 20 TPS for the same weights — 10× slower and 7 GiB, only ever
  worth it as a card-down fallback, which the 52-model catalogue already covers by switching launches.
* Image generation on the CPU: the cards do 512² in ~2 s; the CPU path is 20–40 s for comparable quality
  (estimates, no EPYC numbers found upstream). Never worth the 5 GiB while cards are up.
* Video generation on the CPU: minutes-per-second-of-video territory; don't.
