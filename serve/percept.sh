#!/bin/bash
# serve/percept.sh - the CPU perception sidecars (Phase 1 of the cpu-sidecar plan, serve/cpu-sidecars.md):
# speaker diarization (pyannote segmentation-3.0 + CAM++ embedding) and the forced aligner. mmap-first,
# taskset-pinned, no GPU, no PyTorch at run time.
#
# Why this shape (the reasoning lives in serve/cpu-sidecars.md; the short version):
# * The cards carry the generation models and have ~1.35 GiB spare a card at util 0.96, so the sub-15 ms
#   perception models belong on the EPYC, not on a launch reload. Measured on this box: a saturated 0.6B
#   sidecar moved the running launch's ITL by 0.0-0.2 ms and its throughput by 0.3 %
#   (notes/embed-sidecar-box-test.md) -- the same headroom this file spends.
# * CORES: embed.sh owns 16-31 (embed) and 32-47 (rerank), so this file defaults to 48-63 -- one range per
#   serve, because two servers on one range share threads and neither gets the throughput its card says
#   (embed.sh's own note, and the ONNX-thread thrash measured in kokoro-js #361 upstream: default pools
#   size to every core on the box; pin or cap intra-op threads, do not do neither).
# * The 2026-11-01 red line applies here too: no --mlock anywhere, no big anon commits, and the script
#   refuses below MEM_FLOOR GiB of MemAvailable so a bring-up can never compete with the engine's
#   checkpoint stream (that window is swap-I/O bound, notes/native-4xr9700.md C-sections).
#
#   TASK=diarize INPUT=meeting.wav bash serve/percept.sh       # who spoke when (segments go to $LOG)
#   TASK=asr     INPUT=meeting.wav bash serve/percept.sh       # what was said ($LOG and $INPUT.asr.txt)
#   TASK=tts     TEXT="..."        bash serve/percept.sh       # text -> wav, the wav's path is printed
#   TASK=align INPUT=clip.wav TEXT=... bash serve/percept.sh    # word/char timestamps (runtime: pending, DRY shows the plan)
#   STOP=1 bash serve/percept.sh                                # kill any in-flight percept run
#   DRY=1  bash serve/percept.sh TASK=diarize                   # print the pinned command, run nothing
#
# The three live tasks answer three different questions, and none of them answers another's: diarize gives
# the timeline plus speaker labels and no text; asr gives the text and no speaker (only per-VAD-chunk
# bounds); align -- once a runtime is chosen -- gives per-word timestamps against a text you already have.
# A searchable meeting record is all three. That is also why align stays parked rather than quietly wired:
# sherpa's own --fa aligner is GMM/MFA with lexicons that do not cover Chinese.
#
# Knobs: TASK (diarize | asr | tts | align), INPUT (audio file), TEXT, MODEL_DIR, SHERPA_BIN,
#        SEG_MODEL, SPK_MODEL, ASR_MODEL_DIR/ASR_MODEL/ASR_TOKENS/VAD_MODEL,
#        TTS_MODEL_DIR/TTS_ACOUSTIC/TTS_VOCODER/TTS_TOKENS/TTS_LEXICON/SID/OUT,
#        ASR_ENGINE (sensevoice | firered | aed), PUNCT_MODEL, PUNCT (0 skips the punctuation pass),
#        SHERPA_HOME (a sherpa-onnx install; each task takes its binary from $SHERPA_HOME/bin), CORES
#        (taskset range: 48-63 diarize, 64-79 asr/tts/align -- the ranges serve/cpu-sidecars.md budgets),
#        THREADS, MEM_FLOOR (GiB, default 10), LOG.

SELF_DIR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
. "$SELF_DIR/lib/localenv.sh"
TASK=${TASK:-diarize}
MODEL_DIR=${MODEL_DIR:-$HOME/models/percept}
INPUT=${INPUT:-}
TEXT=${TEXT:-}

cpus_in() {                                # same range parser as embed.sh: keep the two files honest
  local r lo hi
  for r in $(printf '%s' "$1" | tr ',' ' '); do
    case "$r" in *-*) lo=${r%%-*}; hi=${r##*-};; *) lo=$r; hi=$r;; esac
    seq "$lo" "$hi" 2>/dev/null
  done
}

case "$TASK" in
  diarize)
    # catalog #25 (pyannote segmentation-3.0) and #26 (CAM++) in one binary: sherpa-onnx's diarization path
    # is segmentation + speaker-embedding + clustering, which is what those two rows are. The flags are the
    # v2.0.3 spellings (segmentation.pyannote-model / embedding.model / per-stage num-threads) -- verified
    # against the shipped binary's own usage, because the older --segmentation-model form parses as an
    # unknown option and a diarize run then reads as a broken pipeline instead of a typo.
    SEG_MODEL=${SEG_MODEL:-$MODEL_DIR/segmentation-3.0.onnx}
    SPK_MODEL=${SPK_MODEL:-$MODEL_DIR/campplus.onnx}
    BIN_CANDIDATES=(sherpa-onnx-offline-speaker-diarization)
    PAT='sherpa-onnx-offline-speaker-diarization'
    RUNTIME=pinned
    DEF_CORES=48-63
    NEEDS16=1
    ;;
  asr)
    # Three profiles plus an auto rule, one binary, same core range. `sensevoice` (default) is the light one: NAR, 中英日韩粤,
    # 237 MB unpacked, measured 14.8x on a four-speaker 26 s file. `ASR_ENGINE=firered` is the zh accuracy
    # profile -- FireRedASR2-CTC int8, 普通话 plus 20 多种方言, 520 MB compressed -- which stays a flag
    # rather than a second resident serve because a layer that holds nothing between files pays the wake
    # cost, and the wake cost is the difference between them. Long files go through silero VAD either way:
    # one process decodes each speech chunk instead of the whole file as one segment.
    ASR_ENGINE=${ASR_ENGINE:-sensevoice}
    case "$ASR_ENGINE" in
      sensevoice) ASR_MODEL_DIR=${ASR_MODEL_DIR:-$MODEL_DIR/sense-voice-zh-en-ja-ko-yue-int8}
                  ASR_MODEL=${ASR_MODEL:-$ASR_MODEL_DIR/model.int8.onnx}
                  ASR_FILES=("$ASR_MODEL"); ASR_MODEL_ARGS=(--sense-voice-model="$ASR_MODEL") ;;
      firered)    ASR_MODEL_DIR=${ASR_MODEL_DIR:-$MODEL_DIR/fire-red-asr2-ctc-zh_en-int8}
                  ASR_MODEL=${ASR_MODEL:-$ASR_MODEL_DIR/model.int8.onnx}
                  ASR_FILES=("$ASR_MODEL"); ASR_MODEL_ARGS=(--fire-red-asr-ctc="$ASR_MODEL") ;;
      aed)        # The AED sibling of the same model family -- the row the upstream docs call the accurate one.
                  # Two files, two flags, same binary, same cores; fetched to settle whether the CTC row's loss
                  # was "FireRedASR2 is not better here" or "the CTC decode is".
                  ASR_MODEL_DIR=${ASR_MODEL_DIR:-$MODEL_DIR/fire-red-asr2-zh_en-int8}
                  ASR_ENCODER=${ASR_ENCODER:-$ASR_MODEL_DIR/encoder.int8.onnx}
                  ASR_DECODER=${ASR_DECODER:-$ASR_MODEL_DIR/decoder.int8.onnx}
                  ASR_FILES=("$ASR_ENCODER" "$ASR_DECODER")
                  ASR_MODEL_ARGS=(--fire-red-asr-encoder="$ASR_ENCODER" --fire-red-asr-decoder="$ASR_DECODER") ;;
      auto)    # MEASURED TO DEGENERATE, kept anyway -- see the note printed below and serve/lib/asr-auto.py.
               # The light profile runs first and prints what it thinks it heard; if its OWN language tag is
               # something it was not measured on, the same audio goes through the accuracy profile. The rule
               # lives in serve/lib/asr-auto.py so it can be tested, and the trigger is the tag rather than a
               # guess about the audio. Measured on this box the tag is constant (`yue`) for Chinese audio, so the
               # rule fires on everything and auto costs BOTH decodes: 434.7 s vs 347.9 s for ASR_ENGINE=aed and
               # 81.0 s for the light profile, same 432.3 s of real audio, same 7.4 % CER as aed. Use it as a
               # diagnostic (the printed tag is informative, the saving is not); a caller that knows the scenario
               # sets ASR_ENGINE itself.
               ASR_ENGINE2=aed
               ASR_MODEL_DIR=${ASR_MODEL_DIR:-$MODEL_DIR/sense-voice-zh-en-ja-ko-yue-int8}
               ASR_MODEL=${ASR_MODEL:-$ASR_MODEL_DIR/model.int8.onnx}
               ASR_FILES=("$ASR_MODEL"); ASR_MODEL_ARGS=(--sense-voice-model="$ASR_MODEL")
               ESC_MODEL_DIR=${ASR_MODEL_DIR_AED:-$MODEL_DIR/fire-red-asr2-zh_en-int8}
               ESC_ENCODER=${ASR_ENCODER:-$ESC_MODEL_DIR/encoder.int8.onnx}
               ESC_DECODER=${ASR_DECODER:-$ESC_MODEL_DIR/decoder.int8.onnx}
               ESC_TOKENS=${ASR_TOKENS_AED:-$ESC_MODEL_DIR/tokens.txt}
               ESC_ARGS=(--fire-red-asr-encoder="$ESC_ENCODER" --fire-red-asr-decoder="$ESC_DECODER") ;;
      *) echo "ASR_ENGINE must be sensevoice, firered, aed or auto (got $ASR_ENGINE)" >&2; exit 1 ;;
    esac
    ASR_TOKENS=${ASR_TOKENS:-$ASR_MODEL_DIR/tokens.txt}
    VAD_MODEL=${VAD_MODEL:-$MODEL_DIR/silero_vad.onnx}
    # SenseVoice emits no punctuation at all -- a transcript of a real meeting comes back as one long run of
    # clauses, which is useless for the thing diarization+ASR is for (find the sentence, jump to it). The CT
    # transformer adds 64 MB int8 and one extra pass per segment; PUNCT=0 declines it.
    PUNCT_MODEL=${PUNCT_MODEL:-$MODEL_DIR/punct-ct-transformer-zh-en-vocab272727-int8/model.int8.onnx}
    PUNCT=${PUNCT:-1}
    # VAD=0 skips the voice-activity stage and decodes the file as given. That is not a micro-optimisation:
    # scored against a real meeting's own turn boundaries, the VAD answered nothing for 42 % of the slices the
    # recognizer does produce text for (serve/cpu-sidecars.md, "far-field meetings"), so a caller that already
    # knows the boundaries -- which is exactly what diarization hands back -- should not pay a second
    # segmentation pass that disagrees with the first.
    # auto, and the auto rule is measured rather than assumed: against a real far-field meeting's own turn
    # boundaries, silero VAD answered nothing for 42 % of the slices the recognizer decodes fine, and the same
    # slices scored 65.4 % CER through the VAD against 25.6 % without it (aed: 60.4 % -> 13.6 %). A short input
    # is therefore treated as already-segmented -- which is what diarization hands back -- and a long one still
    # gets the VAD, because nobody decodes a 39-minute file as one segment.
    VAD=${VAD:-auto}
    VAD_AUTO=0
    if [ "$VAD" = auto ]; then
      VAD_AUTO=1
      if python3 -c "
import sys, wave
try:
    w = wave.open(sys.argv[1]); sys.exit(0 if w.getnframes() / float(w.getframerate()) <= 30 else 1)
except Exception:
    sys.exit(1)
" "$INPUT" 2>/dev/null; then VAD=0; else VAD=1; fi
    fi
    if [ "$VAD" = 0 ]; then
      BIN_CANDIDATES=(sherpa-onnx-offline)
    else
      BIN_CANDIDATES=(sherpa-onnx-vad-with-offline-asr sherpa-onnx-offline)
    fi
    PAT='sherpa-onnx-(vad-with-offline-asr|offline)'
    RUNTIME=pinned
    DEF_CORES=64-79
    NEEDS16=1
    ;;
  tts)
    # Matcha zh (data-baker): 75 MB acoustic model + 54 MB vocos vocoder. It is the DEFAULT voice rather
    # than Kokoro because of a measured 8x CPU gap on the sherpa RTF table (matcha-zh 0.39 vs kokoro
    # multi-lang 3.19 on a Raspberry Pi 4 at 4 threads) -- and an L2 that unloads when idle pays that gap
    # on every wake. License note the model's own README carries: the baker dataset is NON-COMMERCIAL.
    TTS_MODEL_DIR=${TTS_MODEL_DIR:-$MODEL_DIR/matcha-icefall-zh-baker}
    TTS_ACOUSTIC=${TTS_ACOUSTIC:-$TTS_MODEL_DIR/model-steps-3.onnx}
    TTS_VOCODER=${TTS_VOCODER:-$MODEL_DIR/vocos-22khz-univ.onnx}
    TTS_TOKENS=${TTS_TOKENS:-$TTS_MODEL_DIR/tokens.txt}
    TTS_LEXICON=${TTS_LEXICON:-$TTS_MODEL_DIR/lexicon.txt}
    SID=${SID:-0}
    OUT=${OUT:-$HOME/tts-out/$(date +%Y%m%d-%H%M%S).wav}
    BIN_CANDIDATES=(sherpa-onnx-offline-tts)
    PAT='sherpa-onnx-offline-tts'
    RUNTIME=pinned
    DEF_CORES=64-79
    NEEDS16=0
    ;;
  align)
    # Qwen3-ForcedAligner: no CPU runtime is pinned in this repo yet -- the options are an ONNX export on
    # sherpa-onnx (its alignment support first) or the model's own package served in the venv. DRY shows
    # the intended shape; a real run refuses until ALIGN_CMD says what the runtime is. Running it in the
    # venv would be a big anon commit, not an mmap, which is the 2026-11-01 red line this file exists to
    # respect -- so parked is a decision, not a gap.
    BIN_CANDIDATES=()
    PAT='forced-align'
    RUNTIME=pending
    DEF_CORES=64-79
    NEEDS16=1
    ;;
  *) echo "TASK must be diarize, asr, tts or align (got $TASK)" >&2; exit 1 ;;
esac

CORES=${CORES:-$DEF_CORES}
NEEDS16=${NEEDS16:-0}
ONLINE_LIST=$(cpus_in "$(cat /sys/devices/system/cpu/online 2>/dev/null || seq 0 $(( $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8) - 1 )))")
N_ONLINE=$(cpus_in "$CORES" | grep -Fx -f <(printf '%s\n' "$ONLINE_LIST") 2>/dev/null | wc -l | tr -d ' ')
# a range with nothing online in it -- or a box where the online-list trick finds nothing -- still has to
# answer a thread count: the pinned range's own size is the only safe upper bound there (llama.cpp's
# spinning workers -- see embed.sh's -t measurement). ${N_ONLINE:-8} alone is not the guard: 0 is set.
[ "$N_ONLINE" -lt 1 ] 2>/dev/null && N_ONLINE=$(cpus_in "$CORES" | wc -l | tr -d ' ')
THREADS=${THREADS:-${N_ONLINE:-8}}
MEM_FLOOR=${MEM_FLOOR:-10}
LOG=${LOG:-$HOME/logs/percept-$TASK.log}; mkdir -p "$(dirname "$LOG")"

if [ "${STOP:-0}" = 1 ]; then
  if pkill -f "$PAT"; then echo "stopped the in-flight $TASK run(s)"; else echo "no $TASK run in flight"; fi
  exit 0
fi

# MemAvailable guard: below the floor the answer is "later", not "swap". The floor is a knob because this
# file is also what Phase 3's threshold daemon calls to stop pulling sidecars up under pressure.
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
avail_gb=$(( ${avail_kb:-0} / 1024 / 1024 ))
if [ "${DRY:-0}" != 1 ] && [ -n "$avail_kb" ] && [ "$avail_gb" -lt "$MEM_FLOOR" ]; then
  echo "refused: MemAvailable ${avail_gb} GiB < floor ${MEM_FLOOR} GiB -- bring this up after the engine settles" \
    "(that window is the swap-I/O one: notes/native-4xr9700.md)" >&2
  exit 1
fi

BIN=${SHERPA_BIN:-}
# One runtime, many binaries: the tarball is 40 executables deep in bin/, so the machine-local file points
# at SHERPA_HOME and each task picks its own binary from there. SHERPA_BIN stays as the single-binary
# escape hatch (and wins when both are set), and a bare PATH lookup is the last resort.
SEARCH=(); [ -n "${SHERPA_HOME:-}" ] && SEARCH+=("$SHERPA_HOME/bin")
if [ -z "$BIN" ]; then
  for b in "${BIN_CANDIDATES[@]}"; do
    found=""
    for d in "${SEARCH[@]}"; do [ -x "$d/$b" ] && found="$d/$b" && break; done
    [ -z "$found" ] && found=$(command -v "$b" 2>/dev/null)
    [ -n "$found" ] && { BIN=$found; break; }
  done
fi
# The shared build carries libonnxruntime.so next to bin/. A binary found by name alone would then die on
# an unresolved library and the failure would read like a broken model, so resolve the sibling lib dir once.
if [ -n "$BIN" ]; then
  SHERPA_ROOT=$(dirname "$(dirname "$(realpath "$BIN")")")
  [ -d "$SHERPA_ROOT/lib" ] && export LD_LIBRARY_PATH="$SHERPA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# What each task refuses without (NEED) and the argv it runs (ARGS) -- one case block, so the DRY print,
# the real run, and the "what is missing" message cannot drift into three different stories.
NEED=(); ARGS=()
case "$TASK" in
  diarize)
    NEED=("$SEG_MODEL" "$SPK_MODEL")
    ARGS=(--segmentation.pyannote-model="$SEG_MODEL" --embedding.model="$SPK_MODEL"
          --segmentation.num-threads="$THREADS" --embedding.num-threads="$THREADS")
    # DIAR_EXTRA carries the clustering knobs, and they are not cosmetic: on a 39-minute far-field meeting the
    # shipped defaults answered 70 clusters for 6 real speakers (bench/diarize-real.sh), so the tuning question
    # has to be answerable from the launcher rather than by editing it. Word-split on purpose -- flags and
    # values are simple tokens here.
    if [ -n "${DIAR_EXTRA:-}" ]; then
      for a in $DIAR_EXTRA; do ARGS+=("$a"); done
    fi
    EXT=diar ;;
  asr)
    NEED=("${ASR_FILES[@]}" "$ASR_TOKENS")
    ARGS=("${ASR_MODEL_ARGS[@]}" --tokens="$ASR_TOKENS" --num-threads="$THREADS")
    # A real recording is longer than one utterance, so silero VAD cuts it into speech chunks first and the
    # same process decodes each. Without the VAD file the direct path still answers for short clips, and
    # the DRY line says which of the two binaries is in play.
    if [ "$VAD" != 0 ] && [ -f "$VAD_MODEL" ] && printf '%s' "$BIN" | grep -q 'vad-with-offline-asr'; then
      ARGS=(--silero-vad-model="$VAD_MODEL" --vad-num-threads="$THREADS" "${ARGS[@]}")
    fi
    EXT=asr ;;
  tts)
    NEED=("$TTS_ACOUSTIC" "$TTS_VOCODER" "$TTS_TOKENS" "$TTS_LEXICON")
    ARGS=(--matcha-acoustic-model="$TTS_ACOUSTIC" --matcha-vocoder="$TTS_VOCODER"
          --matcha-tokens="$TTS_TOKENS" --matcha-lexicon="$TTS_LEXICON"
          --num-threads="$THREADS" --sid="$SID" --output-filename="$OUT")
    EXT=tts ;;
esac

if [ "${DRY:-0}" = 1 ]; then
  echo "task: $TASK (runtime: $RUNTIME)"
  echo "cores: $CORES (${N_ONLINE} online) -- threads $THREADS; memory floor ${MEM_FLOOR} GiB (now ${avail_gb} GiB)"
  case "$TASK" in
    align) echo "would run: taskset -c $CORES ${ALIGN_CMD:-<ALIGN_CMD unset>} --audio \${INPUT} --text \${TEXT}" ;;
    tts)   echo "would run: taskset -c $CORES ${BIN:-sherpa-onnx-offline-tts} ${ARGS[*]} \"\${TEXT}\"" ;;
    # the fallback names the binary the resolution prefers: a hardcoded one here once printed
    # sherpa-onnx-vad-with-offline-asr for a VAD=0 run, which is a lie about what a run would exec
    asr)   echo "would run: taskset -c $CORES ${BIN:-${BIN_CANDIDATES[0]:-<sherpa binary>}} ${ARGS[*]} \"\${INPUT}\""
           echo "  engine: $ASR_ENGINE$([ -n "${ASR_ENGINE2:-}" ] && echo " -> $ASR_ENGINE2 when the light profile's own language tag is outside zh/en/ja/ko (rule: serve/lib/asr-auto.py; MEASURED: the tag is yue for all Chinese audio here, so this fires on everything and costs both decodes)$([ -f "${ESC_ENCODER:-}" ] || echo " -- escalation model NOT installed")"); vad: $VAD$([ "$VAD_AUTO" = 1 ] && echo " (auto: <=30 s means already segmented)"); punctuation: $([ -f "$PUNCT_MODEL" ] && echo "on ($PUNCT_MODEL)" || echo "off (no model -- SenseVoice emits none)")" ;;
    *)     echo "would run: taskset -c $CORES ${BIN:-<sherpa binary>} ${ARGS[*]} \${INPUT}" ;;
  esac
  for f in "${NEED[@]}"; do [ -f "$f" ] || echo "  missing: $f -- the fetch targets are in serve/cpu-sidecars.md"; done
  exit 0
fi

if [ "$RUNTIME" = pending ]; then
  echo "TASK=$TASK has no pinned CPU runtime yet -- options in serve/cpu-sidecars.md; set ALIGN_CMD when one is chosen." >&2
  exit 1
fi
[ -z "$BIN" ] && { echo "no sherpa-onnx binary found (looked for: ${BIN_CANDIDATES[*]:-none}) -- install it once and put it on PATH, or SHERPA_BIN=/path bash serve/percept.sh; DRY=1 shows the plan without it." >&2; exit 1; }
for f in "${NEED[@]}"; do
  [ -f "$f" ] || { echo "missing $f -- fetch targets in serve/cpu-sidecars.md (model checklist); DRY=1 shows what a real run would exec." >&2; exit 1; }
done
if [ "$TASK" = tts ]; then
  [ -n "$TEXT" ] || { echo "TEXT=\"...\" is required for TASK=tts" >&2; exit 1; }
  mkdir -p "$(dirname "$OUT")" || { echo "cannot create $(dirname "$OUT")" >&2; exit 1; }
else
  [ -n "$INPUT" ] || { echo "INPUT=<audio.wav> is required for TASK=$TASK (16k mono PCM16 preferred; anything else is resampled below)" >&2; exit 1; }
  [ -f "$INPUT" ] || { echo "INPUT not a file: $INPUT" >&2; exit 1; }
fi

# 16 kHz mono is a model constraint, not a preference: the diarizer answers "Expect sample rate 16000.
# Given: 22050" and stops. ffmpeg if this box has it; otherwise stdlib wave + linear interpolation, which
# is adequate for a diarization/ASR front end (mild aliasing, no anti-alias filter) and says so out loud
# rather than pretending the conversion was free.
wav_rate() {
  python3 - "$1" <<'PY' 2>/dev/null
import sys, wave
try:
    print(wave.open(sys.argv[1]).getframerate())
except Exception:
    print("unknown")
PY
}
# Turn the recognizer's stdout into transcript lines: JSON metadata objects (the no-VAD SenseVoice path)
# collapse to their text field, everything else passes through untouched.
_asr_normalize() {
  python3 - "$1" <<'PY' 2>/dev/null
import json, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    if not line:
        continue
    try:
        d = json.loads(line)
        if isinstance(d, dict) and "text" in d:
            print(d["text"].strip())
            continue
    except ValueError:
        pass
    print(line)
PY
}

# The language tags SenseVoice emits, collected for the journal.
_asr_tags() {
  python3 - "$1" <<'PY' 2>/dev/null
import json, sys
out = []
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try:
        d = json.loads(line)
    except ValueError:
        continue
    if isinstance(d, dict) and d.get("lang"):
        out.append(str(d["lang"]).strip("<|>"))
print(",".join(sorted(set(out))))
PY
}

wav_len() {
  python3 - "$1" <<'PY' 2>/dev/null
import sys, wave
try:
    w = wave.open(sys.argv[1]); print(round(w.getnframes() / w.getframerate(), 2))
except Exception:
    print("null")
PY
}
SRC=$INPUT
if [ "$TASK" != tts ] && [ "$NEEDS16" = 1 ]; then
  rate=$(wav_rate "$INPUT")
  if [ -n "$rate" ] && [ "$rate" != 16000 ] && [ "$rate" != "unknown" ]; then
    SRC=$(dirname "$LOG")/percept-16k-$$.wav; CONV=""
    if command -v ffmpeg >/dev/null 2>&1; then
      ffmpeg -v error -y -i "$INPUT" -ar 16000 -ac 1 "$SRC" >/dev/null 2>&1 && CONV=ffmpeg
    else
      CONV=$(python3 - "$INPUT" "$SRC" <<'PY' 2>/dev/null
import sys, wave
src, dst = sys.argv[1], sys.argv[2]
w = wave.open(src); n, ch, sw, rate = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
frames = w.readframes(n); w.close()
if sw != 2: print(""); raise SystemExit                 # PCM16 only; anything else is ffmpeg's job
import array
a = array.array("h"); a.frombytes(frames)
if ch > 1: a = a[::ch]                                   # downmix by taking a channel (mono is the norm here)
step = rate / 16000.0
out = array.array("h", (a[min(len(a) - 1, int(i * step))] for i in range(int(len(a) / step))))
o = wave.open(dst, "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(out.tobytes()); o.close()
print("linear")
PY
)
    fi
    [ -s "$SRC" ] || { echo "resample ${rate} Hz -> 16000 Hz failed (ffmpeg absent, stdlib path returned nothing)" >&2; exit 1; }
    echo "note: resampled ${rate} Hz -> 16000 Hz mono via $CONV (the diarization model needs 16 kHz)"
    trap 'rm -f "$SRC"' EXIT
  fi
fi

# A measured hint, printed because the alternative is a silent garbage timeline. On a 39-minute far-field meeting
# (AISHELL-4, 6 speakers) the shipped clustering default answered 70 clusters for 6 speakers and missed half the
# speech frames; --clustering.cluster-threshold=0.9 answered 8 clusters and found 98.2 % of the speech frames
# (bench/diarize-real.sh prints both). 0.9 is not free -- it merges two of the four voices in the short control
# file -- so the launcher points at the numbers instead of choosing for the caller.
if [ "$TASK" = diarize ] && [ -z "${DIAR_EXTRA:-}" ]; then
  _d=$(wav_len "$SRC")
  if [ "$_d" != null ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > 300 else 1)" "$_d" 2>/dev/null; then
    echo "note: ${_d}s recording and no DIAR_EXTRA given -- sherpa's default --clustering.cluster-threshold=0.5 over-clusters long recordings (measured: 70 clusters for 6 speakers, 54 % frame error, 50.6 % of speech frames missed; at 0.9: 8 clusters, 21.3 %, 1.8 %). Both numbers and the trade-off are in serve/cpu-sidecars.md" >&2
  fi
fi

echo "launch: taskset -c $CORES $(basename "$BIN") [${#ARGS[@]} flags] $([ "$TASK" = tts ] && echo "\"${TEXT:0:40}...\"" || echo "$SRC")  (log: $LOG)"
PINNED=(); [ -n "$CORES" ] && command -v taskset >/dev/null 2>&1 && PINNED=(taskset -c "$CORES")
[ "${#PINNED[@]}" = 0 ] && echo "note: no taskset here (dev box?); running unpinned -- pinning is part of the acceptance on the real box"

# the run journal: the perception layer is CLI-shaped, so the Monitor has no port to poll -- it reads
# this ledger instead (serve/percept-watch.py). One line per run, the audio's length and the wall time
# are what make the RT factor the acceptance row asks for, and the journal lives where launch.json
# lives so STOP/clean contracts stay in one directory.
JOURNAL=${JOURNAL:-$(cd "$(dirname "$0")/.." && pwd)/.r9700-state/percept-runs.jsonl}
# The audio's length is measured where it exists: for asr/diarize that is the input, for tts the OUTPUT
# (the wav does not exist yet when the run starts). wall is in milliseconds -- an RT for a 7-second clip
# rounded to whole seconds reads as noise on the page, and the acceptance row is stated in RT.
[ "$TASK" = tts ] || audio_in=$(wav_len "$SRC")
t0=$(date +%s%3N)
if [ "$TASK" = tts ]; then
  "${PINNED[@]}" "$BIN" "${ARGS[@]}" "$TEXT" >>"$LOG" 2>&1; rc=$?; ART=$OUT
else
  # stdout is the answer (one result per VAD segment); stderr is sherpa's config dump. They go to
  # different places so the artifact a caller reads is only the answer, and the log still has the config
  # a "why did it decode like that" question needs.
  raw=$(dirname "$LOG")/percept-out-$$.txt
  "${PINNED[@]}" "$BIN" "${ARGS[@]}" "$SRC" >"$raw" 2>>"$LOG"; rc=$?
  ART="${OUT_TXT:-${INPUT%.*}.$EXT.txt}"
  langs=""
  [ "$TASK" = asr ] && langs=$(_asr_tags "$raw")
  # diarize answers on stdout AND prints its config there (the asr binary sends that to stderr), so the
  # artifact keeps the segment lines only; the log keeps everything, config included.
  case "$TASK" in
    diarize) body=$(grep -E '^[0-9]+([.][0-9]+)? -- ' "$raw" || true) ;;
    asr)     # SenseVoice prints a metadata object in the no-VAD path -- {"lang": "<|yue|>", "text": "..."} --
             # and a caller that asked for a transcript must not be handed the metadata, nor should a scorer
             # score it as if it were the words. The language tag survives, in the journal, because a wrong tag
             # is a diagnosis: the far-field speaker that transcribes at 4 % was tagged Cantonese.
             body=$(_asr_normalize "$raw") ;;
    *)       body=$(cat "$raw") ;;
  esac
  { printf '%s\n' "$body" > "$ART"; } 2>/dev/null || { ART="$(dirname "$LOG")/$(basename "${INPUT%.*}").$EXT.txt"; printf '%s\n' "$body" > "$ART"; }
  cat "$raw" >>"$LOG"; rm -f "$raw"
  # ASR_ENGINE=auto: escalate on the recognizer's own admission. The tag is the only free signal available before
  # paying for a second decode, and it is a real signal -- on real accented audio the light profile holds up on
  # standard Mandarin and falls apart elsewhere, which is exactly the split its own tags draw. No tags (the VAD
  # path prints none) means no decision, and the light result stands.
  if [ "$TASK" = asr ] && [ -n "${ASR_ENGINE2:-}" ]; then
    esc=$(python3 "$SELF_DIR/lib/asr-auto.py" "$langs" 2>/dev/null)
    if [ -n "$esc" ] && [ -f "$ESC_ENCODER" ] && [ -f "$ESC_DECODER" ]; then
      esc_raw=$(dirname "$LOG")/percept-esc-$$.txt
      esc_args=("${ESC_ARGS[@]}" --tokens="$ESC_TOKENS" --num-threads="$THREADS")
      [ "$VAD" = 1 ] && esc_args=(--silero-vad-model="$VAD_MODEL" --vad-num-threads="$THREADS" "${esc_args[@]}")
      echo "note: engine escalates $ASR_ENGINE -> $esc (the light profile's own tag: ${langs:-none})" >&2
      "${PINNED[@]}" "$BIN" "${esc_args[@]}" "$SRC" >"$esc_raw" 2>>"$LOG"; rc=$?
      body=$(_asr_normalize "$esc_raw")
      { printf '%s\n' "$body" > "$ART"; } 2>/dev/null || { ART="$(dirname "$LOG")/$(basename "${INPUT%.*}").$EXT.txt"; printf '%s\n' "$body" > "$ART"; }
      cat "$esc_raw" >>"$LOG"; rm -f "$esc_raw"
      ASR_ENGINE_FINAL=$esc; ESCALATED=1
      echo "note: auto is a measured no-op for saving on this runtime (the light profile tags Chinese audio yue" >&2
      echo "      without exception, so auto pays both decodes) -- the tag is a diagnostic, not a discount" >&2
      langs2=$(_asr_tags "$esc_raw")
      [ -n "$langs2" ] && langs="$langs,$langs2"
    elif [ -n "$esc" ]; then
      echo "note: would escalate to $esc (tag ${langs:-none}) but $ESC_ENCODER is not installed -- the light profile's answer stands (fetch targets: serve/cpu-sidecars.md)" >&2
    fi
  fi
  # The punctuation pass runs per segment, because the segment boundary IS the subtitle cue boundary: one
  # pass over the joined text would punctuate across a speaker change. Each call reloads the model, which is
  # the price of that correctness -- measured, and printed in the done line so a 40-segment recording can be
  # read as "use PUNCT=0 and punctuate the joined text yourself" instead of a mystery stall.
  if [ "$TASK" = asr ] && [ "$PUNCT" != 0 ] && [ -f "$PUNCT_MODEL" ]; then
    PBIN=""
    for d in "${SEARCH[@]}"; do [ -x "$d/sherpa-onnx-offline-punctuation" ] && PBIN="$d/sherpa-onnx-offline-punctuation" && break; done
    [ -z "$PBIN" ] && PBIN=$(command -v sherpa-onnx-offline-punctuation 2>/dev/null)
    if [ -n "$PBIN" ]; then
      PUNCT_ART="${ART%.txt}.punct.txt"; t1=$(date +%s%3N); np=0
      while IFS= read -r line; do
        head=${line%%: *}; text=${line#*: }
        if [ "$head" = "$line" ] || [ -z "$text" ]; then printf '%s\n' "$line"; continue; fi
        np=$(( np + 1 ))
        outp=$("${PINNED[@]}" "$PBIN" --ct-transformer="$PUNCT_MODEL" --num-threads="$THREADS" "$text" 2>>"$LOG" | tr '\n' ' ')
        outp=${outp%" "}                       # tr leaves the last newline as a trailing space
        printf '%s: %s\n' "$head" "${outp:-$text}"
      done < "$ART" > "$PUNCT_ART"
      pun_ms=$(( $(date +%s%3N) - t1 ))
    else
      echo "note: PUNCT_MODEL is present but no sherpa-onnx-offline-punctuation binary was found -- the transcript stays unpunctuated" >&2
    fi
  fi
fi
wall_ms=$(( $(date +%s%3N) - t0 ))
wall=$(awk -v m="$wall_ms" 'BEGIN { printf "%.2f", m / 1000 }')
[ "$TASK" = tts ] && audio_s=$(wav_len "$ART") || audio_s=${audio_in:-null}
rt=$(awk -v a="${audio_s}" -v w="$wall" 'BEGIN { if (a != "null" && w+0 > 0) printf "%.2f", a / w; else print "null" }')
mkdir -p "$(dirname "$JOURNAL")" 2>/dev/null
printf '{"ts": %s, "task": "%s", "audio_s": %s, "wall_s": %s, "rt": %s, "rc": %s, "threads": %s, "cores": "%s", "input": "%s", "out": "%s", "engine": "%s", "engine_final": "%s", "escalated": %s, "punct": "%s", "punct_ms": %s, "punct_segments": %s, "diar_extra": "%s", "vad": "%s", "langs": "%s"}\n' \
  "$(date +%s)" "$TASK" "${audio_s:-null}" "$wall" "$rt" "$rc" "$THREADS" "$CORES" "$INPUT" "$ART" \
  "${ASR_ENGINE:-$TASK}" "${ASR_ENGINE_FINAL:-${ASR_ENGINE:-$TASK}}" "${ESCALATED:-0}" \
  "${PUNCT_ART:-}" "${pun_ms:-0}" "${np:-0}" "${DIAR_EXTRA:-}" "${VAD:-1}" "${langs:-}" >>"$JOURNAL" 2>/dev/null
if [ "$rc" = 0 ]; then
  case "$TASK" in
    tts)     echo "done: ${audio_s:-?} s of audio in ${wall}s (rt ${rt}x) -> $ART" ;;
    diarize) echo "done: diarized ${audio_s:-?} s in ${wall}s (threads $THREADS on cores $CORES) -> $ART, log $LOG" ;;
    asr)     echo "done: transcribed ${audio_s:-?} s in ${wall}s (threads $THREADS on cores $CORES, engine ${ASR_ENGINE}${ASR_ENGINE_FINAL:+ -> $ASR_ENGINE_FINAL}) -> $ART${PUNCT_ART:+, punctuated $PUNCT_ART ($np segments in ${pun_ms} ms)}, log $LOG" ;;
  esac
else
  echo "rc=$rc, see $LOG" >&2; tail -5 "$LOG" >&2; exit "$rc"
fi
