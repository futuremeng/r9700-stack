#!/bin/bash
# One arm of the 4-bit headroom A/B, end to end: pre-flight, then the four measurements, then a receipt set that
# can be diffed against the other arm's. Written for a short window on a box that keeps serving: everything that
# can be checked without a GPU is checked first, and everything that can be compared later is written to disk
# with the arm's own env recorded beside it.
#
#   usage: MODEL_DIR=$HOME/models/<pack> bash bench/quant_ab.sh [label]
#          DRY=1 bash bench/quant_ab.sh base          # print the plan, touch nothing
#          LAUNCH=1 ...                               # bring the serve up yourself (relaunch.sh), else it must be up
#          QUALITY=1 ...                              # add MODE=answers to the greedy pass
#          COMPARE=bench/results/<other>/wb-c1.json   # diff weight_bytes against the other arm
#          LW_COMPARE=bench/results/<other>/longwave.json  # same, for the long-wave cell (dense owes base's)
#          GSM8K=1 LONGWAVE=1 ARMS=base,dense          # the opt-in extras, and a pre-flight arm list override
#
# What it runs, and why each one:
#   bench/depth_curve.py        decode tok/s by prompt depth -- the number the competitive review is missing at
#                               128k/256k, and the one place a 4-bit dense change shows up if it shows up at all
#   bench/probe32.sh            the standing @16/@32 aggregate + power envelope, gated on gpu_busy_percent
#   bench/greedy_stability.py   character-for-character stability, and with QUALITY=1 the 14-question answer gate
#   bench/weight_bytes.py       per-kernel weight bytes and bandwidth at --conc 1 and --conc 16. Both, because
#                               the arithmetic says they are bound differently: 13% of the box at one stream and
#                               ~100% at sixteen. One arm of one of them proves nothing.
#
# Opt-in extras, both of which belong to the same arm and neither of which fits in a short window by accident:
#   GSM8K=1     bench/gsm8k_prod.py 200 8 -- the answer-level gate neither 4-bit arm has yet. It downloads the
#               dataset from raw.githubusercontent, which is not reachable from every network, so point
#               GSM8K_LOCAL at a cached copy and the first run caches it there for the next one.
#   LONGWAVE=1  bench/longwave.py 8x131072,4x260864 -- the full-window aggregate cell, which is the empty cell
#               in every published table on both sides (notes/r9700-4card-competitive-review.md).
#
# Receipts land in bench/results/quant-ab-<label>-<ts>/ with an index.json carrying the arm's env, so a number
# quoted in a note can be traced back to the build and the launch that produced it.
set -uo pipefail
HERE=$(dirname "$(realpath "$0")")
ROOT=$(dirname "$HERE")
cd "$ROOT" || exit 1

LABEL=${1:-$( [ "${R9K_DENSE_MXFP4:-}" != "" ] && echo dense || echo base )}
PY=${PY:-python3}
[ -x "$HOME/venv-r9700/bin/python3" ] && PY=${PY_OVERRIDE:-$HOME/venv-r9700/bin/python3}
BASE=${BASE:-http://127.0.0.1:8180}
MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8-MXFP4}
DEPTH=${DEPTH:-8192,32768,65536,131072}
WAVES=${WAVES:-1}
DRY=${DRY:-0}; LAUNCH=${LAUNCH:-0}; QUALITY=${QUALITY:-0}; GSM8K=${GSM8K:-0}; LONGWAVE=${LONGWAVE:-0}
GSM8K_LOCAL=${GSM8K_LOCAL:-$HOME/cache/gsm8k-test.jsonl}
# The deep preset is 260864, not the window's own 262144, and the difference is arithmetic rather than taste:
# longwave must hold the prompt AND the reply AND a margin, so the largest depth that fits is
# WINDOW - MAXOUT - HEADROOM = 262144 - 256 - 1024 = 260864. Asking for 4x262144 is refused before a single request
# is sent (longwave.py's pre-flight), which is loud -- but it was the DEFAULT here until 2026-12-11, so a plain
# `LONGWAVE=1` on this window died at the gate instead of measuring, and 4x262144 does not even match the receipt
# it owes a diff against (longwave-256k.json's only preset is 4x260864, and "4x262144" != "4x260864" as strings).
# Re-derive it if MAXLEN, LW_MAXOUT or LW_HEADROOM moves; tests/test_quant_ab.py holds the arithmetic.
LW_PRESETS=${LW_PRESETS:-8x131072,4x260864}
# The dense arm's long-wave receipt owes a diff against the base arm's, printed rather than transcribed: two
# terminals' worth of numbers copied into a note is a delta nobody can re-derive. Same presets, same MAXOUT.
LW_COMPARE=${LW_COMPARE:-}
TS=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$HERE/results/quant-ab-$LABEL-$TS}
PROF_DIR=${PROF_DIR:-/tmp/quant_ab_prof}
READY_SECS=${READY_SECS:-900}

# the arm's own fingerprint: what was converted, what the head and KV are running, which build produced this
ARM_ENV="R9K_DENSE_MXFP4=${R9K_DENSE_MXFP4:-<unset>} R9K_FP8_MOE_TO_MXFP4=${R9K_FP8_MOE_TO_MXFP4:-<unset>} \
R9K_TARGET_LMHEAD=${R9K_TARGET_LMHEAD:-<unset>} R9K_QSA_KVF8=${R9K_QSA_KVF8:-<unset>} \
R9K_QSA_KVF4=${R9K_QSA_KVF4:-<unset>} R9K_MTP_MLP=${R9K_MTP_MLP:-<unset>} \
CTX=${CTX:-<unset>} NSEQ=${NSEQ:-<unset>} EAGER=${EAGER:-<unset>}"

say () { printf '\n=== %s\n' "$*"; }

run () {   # run <log-name> <command...>
  local name=$1; shift
  say "$name  ::  $*"
  if [ "$DRY" = "1" ]; then echo "  (DRY: not run)"; return 0; fi
  mkdir -p "$OUT"
  # shellcheck disable=SC2086
  "$@" >"$OUT/$name.log" 2>&1
  local rc=$?
  tail -12 "$OUT/$name.log"
  echo "  -> $OUT/$name.log (exit $rc)"
  return $rc
}

# which arms the pre-flight must believe in. The base arm is the one place R9K_DENSE_MXFP4 being unset is a
# requirement rather than an omission, so the arm list follows the environment instead of being hardcoded.
if [ -n "${ARMS:-}" ]; then :                                   # ARMS=base,dense overrides; for a dry rehearsal
elif [ -n "${R9K_DENSE_MXFP4:-}" ] && [ "${R9K_DENSE_MXFP4}" != "0" ]; then ARMS=base,dense
else ARMS=base
fi
case "$LABEL" in *dense*) [ -z "${R9K_DENSE_MXFP4:-}" ] && echo "  NOTE: labelled '$LABEL' but R9K_DENSE_MXFP4 is"
  echo "        unset -- either the launch that is supposed to be measured did not carry it, or this is the"
  echo "        base arm and the label is wrong. The pre-flight only believes in: $ARMS" ;; esac

say "quant A/B arm '$LABEL'"
echo "  base      $BASE"
echo "  model     $MODEL_DIR"
echo "  python    $PY"
echo "  receipts  $OUT"
echo "  arm env   $ARM_ENV"
echo "  pre-flight arms $ARMS"

# ----------------------------------------------------------------------------------------------- pre-flight
# PREFLIGHT=0 is for the case this script did not have until 2026-12-08: the serve is ALREADY up and only the
# measurements are being taken. The gate's own words are "fix the BAD lines before spending a boot", and its BAD
# lines are about what a launch needs -- host RAM for the load-time conversion above all. Measured that night:
# MemAvailable had fallen to 18.1 GiB under four 16.5 GiB workers plus the sidecar group, so a measurement-only run
# against a healthy engine was refused by a gate about a boot nobody was taking.
say "pre-flight (no GPU: pack, cache, host RAM, TP shapes, env drift)"
if [ "${PREFLIGHT:-1}" = 0 ]; then
  echo "  PREFLIGHT=0: skipped by request. Valid when the serve is already up and no launch follows -- the gate"
  echo "  exists to avoid spending a boot on one that would fail, and its host_ram line is about load-time"
  echo "  conversion. It does NOT check that this engine carries the arm's env: confirm that from the launch log"
  echo "  (grep 'dense linears to 4 bit') or the receipt will be labelled with a build it did not run."
elif [ "$DRY" = "1" ]; then
  echo "  (DRY: pre-flight not run)"
else
  "$PY" tools/quant_preflight.py --model "$MODEL_DIR" --arms "$ARMS" | tee "$OUT.preflight.txt"
  rc=${PIPESTATUS[0]}
  if [ "$rc" != "0" ]; then
    echo "PRE-FLIGHT REFUSED (exit $rc). Fix the BAD lines above before spending a boot: a launch that was"
    echo "going to fail anyway is the most expensive kind of failure."
    exit "$rc"
  fi
fi

# ------------------------------------------------------------------------------------------------ serve up
if [ "$LAUNCH" = "1" ] && [ "$DRY" != "1" ]; then
  say "launching via bench/relaunch.sh (the sanctioned way: gate, then launch, then fingerprints)"
  PROBE32=1 bash bench/relaunch.sh "quant-$LABEL" || { echo "relaunch failed"; exit 1; }
fi
if [ "$DRY" != "1" ]; then
  say "waiting for $BASE/v1/models (up to ${READY_SECS}s)"
  for _ in $(seq "$READY_SECS"); do
    curl -sf "$BASE/v1/models" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -sf "$BASE/v1/models" >/dev/null || { echo "serve is not answering; set BASE or LAUNCH=1"; exit 1; }
  "$PY" bench/warmup.py "$BASE" >/dev/null 2>&1 || echo "  (warmup did not run clean; first numbers may be cold)"
fi

# ------------------------------------------------- what else was running while we measured
# The CPU sidecar group spends core ranges and pinned RAM beside the engine (serve/cpu-sidecars.md), so "the
# sidecars were up" is part of the conditions a tok/s number was taken under -- the same reason probe32.sh gates
# its power sampling on gpu_busy_percent instead of sampling around the wave. It used to be a thing an operator
# remembered. Now it is a file: a receipt that cannot say what shared the box is a number without a witness.
SC_RES="0 0"; SC_NAMES=""                       # what index.json reports when no snapshot was taken
if [ "$DRY" = "1" ]; then
  say "sidecar snapshot  ::  bash serve/sidecars.sh STATUS -> $OUT/sidecars-status.txt  (DRY: not taken)"
elif [ "${SIDECARS:-auto}" = off ] || [ "${NOSIDECARS:-0}" = 1 ]; then
  say "sidecar snapshot  ::  skipped: SIDECARS=off by request -- running without the group is a condition worth"
  echo "                     recording too, not a gap"
  mkdir -p "$OUT"; echo "SIDECARS=off: no group was brought up for arm '$LABEL'" >"$OUT/sidecars-status.txt"
  echo "sid 0 0" >/dev/null                     # SC_RES/SC_NAMES stay at their zero init: nothing was up by request
else
  say "sidecar snapshot  ::  what is up beside the engine, before a single token is measured"
  mkdir -p "$OUT"
  bash serve/sidecars.sh STATUS >"$OUT/sidecars-status.txt" 2>&1 \
    || echo "  (STATUS exited nonzero; the file above is still the record)"
  # One awk program, so the receipt and `STATUS` cannot drift about what "up" means: it reads STATUS's own
  # "N instance(s)" rows and answers residents, processes and names -- serve/lib/sidecar-count.awk.
  read -r SC_RES SC_PROC SC_NAMES <<<"$(awk -f "$ROOT/serve/lib/sidecar-count.awk" "$OUT/sidecars-status.txt" 2>/dev/null || echo "0 0")"
  SC_RES=${SC_RES:-0}; SC_PROC=${SC_PROC:-0}
  echo "  residents up: $SC_RES resident(s), $SC_PROC process(es): ${SC_NAMES:-none}"
  if [ "$SC_RES" = 0 ]; then
    echo "  WARNING: no resident sidecar reported. The A/B is still valid against another arm taken the same way,"
    echo "  but a comparison against a number recorded while the group WAS up is not the same box."
    echo "  Bring it up: bash serve/sidecars.sh   (log: \$HOME/logs/sidecars-<label>.log)"
  fi
fi

# ----------------------------------------------------------------------------------------- measurements
run depth_curve "$PY" bench/depth_curve.py "$BASE" "$DEPTH" "${MAXOUT:-128}"
run probe32 env PROBE_OUT="$OUT/probe32.txt" bash bench/probe32.sh
run greedy "$PY" bench/greedy_stability.py "$BASE" "${N:-16}" "${GDEPTHS:-1,8,64,192}"
if [ "$QUALITY" = "1" ]; then
  # `env` is not optional here: run() execs its arguments, so without it the assignments below are commands and
  # the whole step dies with "MODE=answers: command not found" (exit 127) -- which is how QUALITY=1 behaved until
  # 2026-12-08, on a run whose receipt directory then carried an empty quality.log.
  run quality env MODE=answers REPS="${REPS:-6}" EFFORT="${EFFORT:-low}" \
    "$PY" bench/greedy_stability.py "$BASE" 14 "${GDEPTHS:-1,8,64,192}"
fi
if [ "$GSM8K" = "1" ]; then
  # 200 questions, 8 in flight, the answer gate rather than the stability gate: a 4-bit change is a numeric
  # change, and MODE=answers only proves this build agrees with itself
  run gsm8k env PROD_BASE="$BASE" GSM8K_LOCAL="$GSM8K_LOCAL" \
    "$PY" bench/gsm8k_prod.py "${GSM8K_N:-200}" "${GSM8K_CONC:-8}"
fi
# both concurrency points: 1 stream is dispatch-bound (~13% of the box by config arithmetic), 16 is bandwidth-bound
# (~100%), and an arm judged on only one of them gets the verdict backwards
# WB_DEPTH is in TOKENS the engine will accept, not words: filler() writes ~2.55 tokens a word (measured on
# this pack's tokenizer -- 100k words = 254,960 tokens), and the default used to be 131072 WORDS = ~334k
# tokens, which the 262,144 window refuses with a 400 before a single kernel runs. 100000 words = ~255k
# tokens leaves headroom for max_tokens and the [wN] suffix under a 256k serve; lower it for a shorter window.
run weight_bytes-c1 env WB_OUT="$OUT/wb-c1.json" "$PY" bench/weight_bytes.py "$BASE" \
  --depth "${WB_DEPTH:-100000}" --conc 1 --maxout "${MAXOUT:-128}"
run weight_bytes-c16 env WB_OUT="$OUT/wb-c16.json" "$PY" bench/weight_bytes.py "$BASE" \
  --depth "${WB_DEPTH:-100000}" --conc "${PROBE_NSEQ:-16}" --maxout "${MAXOUT:-128}" \
  ${COMPARE:+--compare "$COMPARE"}
if [ "$LONGWAVE" = "1" ]; then
  # the first wave is a warm-up unless LW_W1=1, so this costs one extra wave of wall time and is worth it
  run longwave env LW_OUT="$OUT/longwave.json" "$PY" bench/longwave.py "$BASE" \
    "$LW_PRESETS" "${LW_MAXOUT:-256}" "${LW_WAVES:-3}" \
    ${LW_COMPARE:+--compare "$LW_COMPARE"}
fi

# ------------------------------------------------------------------------------------------------ receipt
# The generator runs in DRY too, into a temp file it prints and removes: a receipt format that is only ever
# exercised when measurements succeed is a format nobody has seen fail, and the arm it belongs to is the one you
# are trying not to lose. "Touch nothing" in DRY means nothing on this box -- a removed tempfile is not a change.
if [ "$DRY" = "1" ]; then IDX=$(mktemp "${TMPDIR:-/tmp}/r9k-index.XXXXXX"); else IDX="$OUT/index.json"; mkdir -p "$OUT"; fi
if [ "$DRY" = "1" ] || [ "$DRY" != "1" ]; then
  [ "$DRY" = 1 ] && say "index (DRY: the file a real run would write, then removed)" || say "index"
  {
    echo "{"
    echo "  \"label\": \"$LABEL\","
    echo "  \"ts\": \"$TS\","
    echo "  \"base\": \"$BASE\","
    echo "  \"model_dir\": \"$MODEL_DIR\","
    echo "  \"arm_env\": \"$ARM_ENV\","
    # what the pre-flight was asked to believe in for this arm -- and a comment inside the echo is not a comment
    echo "  \"arms\": \"$ARMS\","
    echo "  \"plugin_version\": \"$("$PY" -c 'import r9700_vllm; print(r9700_vllm.__version__)' 2>/dev/null || echo unknown)\","
    echo "  \"git\": \"$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)\","
    # what shared the box while these numbers were taken. A receipt that cannot say is a number without a witness.
    echo "  \"sidecars\": {\"status_file\": \"sidecars-status.txt\", \"requested\": \"${SIDECARS:-auto}\","
    echo "                \"residents\": ${SC_RES%% *}, \"processes\": ${SC_RES##* }, \"names\": \"${SC_NAMES:-}\"},"
    echo "  \"files\": ["
    first=1
    for f in "$OUT"/*; do
      [ -f "$f" ] || continue
      [ $first = 1 ] && first=0 || echo ","
      printf '    {"name": "%s", "bytes": %s}' "$(basename "$f")" "$(wc -c <"$f" | tr -d ' ')"
    done
    echo ""
    echo "  ]"
    echo "}"
  } > "$IDX"
  if [ "$DRY" = "1" ]; then echo "--- what index.json would contain ---"; cat "$IDX"; rm -f "$IDX"; fi
  # a receipt that cannot be attributed to a build is a number without an owner
  if [ "$DRY" != "1" ] && [ -f "$OUT/wb-c1.json" ]; then
    "$PY" - "$OUT/wb-c1.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"\nweight bytes/pass: {r.get('weight_gib_per_pass')} GiB, dense share "
      f"{r.get('model', {}).get('dense_share', 0):.1%}, dense_4bit={r.get('dense_4bit')}")
rows = r.get("rows", {})
for fam in ("dense_linear", "moe_grouped"):
    v = rows.get(fam, {})
    if v:
        print(f"  {fam:14s} {v.get('ms_per_pass')} ms/pass  {v.get('gb_per_s')} GB/s  {v.get('pct_of_box')}% of box")
PY
  fi
  [ "$DRY" != "1" ] && echo "receipts: $OUT (index.json)"
fi
say "done: arm '$LABEL'"