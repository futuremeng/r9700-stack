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
| L0 — running | Qwen3-Embedding-0.6B (`embed.sh` TASK=embed, :8090), Qwen3-Reranker (`TASK=rerank`, :8092) | ~1.5 GiB | 16–31 / 32–47 (embed.sh defaults) | llama-server, mmap, daemon | **yes** — `serve/sidecars.sh`, run by setup.py after `/health` |
| L1 — shipped | diarize (pyannote segmentation-3.0 + CAM++) — align parked, see the runtime table | 0 resident; ~60 MB touched per file | 48–63 (percept.sh default) | CLI-shaped (sherpa-onnx offline), no daemon | its **page** yes (:8094); the layer itself runs per file, on demand |
| L2 — shipped, on demand | asr (SenseVoice-Small int8, 237 MB unpacked), tts (Matcha zh-baker 75 MB + vocos vocoder 54 MB) | 0 resident; ~0.7 GB touched while a file is in flight | 64–79 (percept.sh) | CLI-shaped, per file, mmap only | **no — deliberately**: nothing here should hold memory between recordings, and `STATUS` reports whether it *could* run |
| L3 — the rest | ~13 GiB left as the load shock absorber (page cache / SVM margin) | — | 8–15, 64–191 mostly idle | no model; this is what the cold start spends | — |

The ports are deliberately not in that table: they come from `serve/lib/ports.sh` (DOOR 8080, ENGINE 8180 on
this box, MONITOR 8181, EMBED 8090 / EMBED_WATCH 8091, RERANK 8092 / RERANK_WATCH 8093, PERCEPT_WATCH 8094),
which every launcher reads and which refuses a box where two names want one socket. `bash serve/sidecars.sh
STATUS` prints the resolved map with the provenance of every row (typed / machine-local file / repo default).

Core map in words: the engine floats unpinned over everything and takes ~11; embed and rerank keep the
ranges embed.sh measured (16–31, 32–47); the perception layer takes the next free range (48–63) — one
range per serve, never two serves on one range; 8–15 stay empty for the engine's burst. cpu 17/113 are
offline and fall out of every range silently (host/offline-core.cpus). `serve/sidecars.sh` is the only thing
that can see all three ranges at once, so it is where a collision gets caught — before three processes are
started on the same sixteen cores.

Ordering rule, in both directions: **up** — engine first, L0/L1 after it reaches serving, which is why
`setup.py` calls `serve/sidecars.sh` once it sees `/health` (every GPU launcher ends in `exec vllm serve`, so
no launcher can start what comes after itself; `--no-sidecars` declines). **down** — `./stop.sh` already stops
monitors → door → sidecars (embed, rerank, percept) → engine, and the percept tasks are enumerated from
serve/percept.sh the same way embed's are read out of serve/embed.sh. `STOP=1 bash serve/sidecars.sh` is the
group alone, through those same launchers' own `STOP=1`.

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

## Runtime pinning status (honest column)

| Task | Status | Pin this |
|---|---|---|
| embed / rerank | shipped (`serve/embed.sh`) | — |
| diarize | **shipped and measured 2026-12-01** (`TASK=diarize`) | sherpa-onnx v2.0.3 shared install, `SHERPA_HOME` in the machine-local file; segmentation-3.0 + CAM++ under `~/models/percept/` (checklist below). Flags are the v2.0.3 spellings — `--segmentation.pyannote-model`, `--embedding.model`, per-stage `--*-num-threads`; the older `--segmentation-model` form parses as an unknown option and a diarize run then reads as a broken pipeline rather than a typo |
| asr | **shipped and measured** (`TASK=asr`) | SenseVoice-Small **int8** through that same binary (`--sense-voice-model` + silero VAD). Chosen over a GGUF runtime on purpose: sherpa-onnx is already required for diarization, so the ASR path adds no second runtime, and the same executable already speaks FireRedASR2 and Qwen3-ASR if the zh accuracy bar moves. `ASR_ENGINE=firered` is that second profile (FireRedASR2-CTC int8, fetched) — measured below, and on clean Mandarin it did **not** earn its cost; it stays for dialect and noisy audio, which nothing on this box can currently measure. `PUNCT_MODEL` adds the punctuation SenseVoice does not emit; `PUNCT=0` declines it |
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
  broken task. The proxy dropped this connection twice at these sizes — `curl -C -` with retries is what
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
