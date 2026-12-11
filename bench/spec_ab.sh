#!/bin/bash
# One arm of the drafter A/B: a launch carrying one speculative configuration, measured in the unit that decides
# whether a wider block pays on this box, with a witness for what shared it. Same shape as bench/quant_ab.sh --
# pre-flight, the measurements, a receipt whose index.json can be diffed against another arm's -- and for the same
# reason: a number quoted in a note has to be traceable to the build and the launch that produced it.
#
#   usage: bash bench/spec_ab.sh [label]                       # label defaults to the arm the env describes
#          DRY=1 bash bench/spec_ab.sh dflash7                 # print the plan, touch nothing
#          LAUNCH=1 ...                                        # bring the serve up yourself (relaunch.sh), else it must be up
#          COMPARE=bench/results/spec-ab-mtp2-<ts>/index.json  # print the delta against another arm, not transcribed
#          DEPTH=1 PROBE=1                                     # tok/s beside the yield figure (opt-in, costs wall time)
#          PREONLY=1                                           # pre-flight and a receipt, no launch and no serving:
#                               "did the pack pass?" is worth asking before any of that
#          DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=7 EAGER=1
#
# The target checkpoint is MODEL_DIR, defaulting to this box's MODEL from serve/lib/localenv.sh (then the repo's).
# It is checked in pre-flight and handed to the launch as MODEL when LAUNCH=1, so the receipt names what booted.
#
# WHAT THE ARMS ARE (notes/reaching-16.md):
#   mtp2     the production drafter. Baseline, and the only arm that is not a boot of something new.
#   dflash7  DFlash2's own block: 1 anchor + 7 proposals = 8 rows. Never booted on this box before 2026-12-09.
#   dflash5  the same pack one proposal narrower, because PixelML measured N=5 as the fastest arm even though
#            N=7 accepts more per step (serve/native.sh ~803). If that holds here, it holds because verification
#            costs more than the extra tokens earn -- which is the entire argument against widening to 16.
#
# WHY THE FIRST DFASH ARM IS EAGER: native.sh's own note -- the HyperConnection aux capture appends to a Python
# dict inside the compiled region, which dynamo may graph-break or reorder. This script REFUSES a graphs-on dflash
# arm labelled "first" instead of trusting the operator to remember: S1/S2 is the boot that has to survive first.
#
# WHAT IT MEASURES: bench/spec_yield.py, whose two columns are accepted/round and MAL. MAL is the meter DFlash2's
# published AL and LoopMax's tau are in; accepted/round is another meter and the receipt keeps them apart because
# equating the two has already cost this repo once.
set -uo pipefail
HERE=$(dirname "$(realpath "$0")")
ROOT=$(dirname "$HERE")
cd "$ROOT" || exit 1

PY=${PY:-python3}
[ -x "$HOME/venv-r9700/bin/python3" ] && PY=${PY_OVERRIDE:-$HOME/venv-r9700/bin/python3}
BASE=${BASE:-http://127.0.0.1:8180}

# ---- where the target checkpoint comes from, and who said so
#
# This script was the one launcher in the repo that did NOT source serve/lib/localenv.sh, and it showed as a
# hardcoded default belonging to ANOTHER box: `MODEL_DIR=${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8-MXFP4}`.
# Measured 2026-12-10 on the 4-card box (192.168.1.120), which serves .../Qwen4-35B-A3B-FP8-Abliterated-shim and
# has no FP8-MXFP4 directory at all:
#
#     $ PREONLY=1 bash bench/spec_ab.sh mtp2
#       target    /home/jiulu/models/Qwen4-35B-A3B-FP8-MXFP4      <- does not exist here
#       pre-flight (no GPU: pack, block width, eager requirement, one drafter at a time)
#         clean: nothing above needs fixing before a boot          <- and it said so
#
# Two defects in that one screen. The target was never checked for existence, so the cheapest question -- "is there
# anything to boot" -- went unasked while the expensive ones were asked. And with LAUNCH=1 the path was not handed
# to the launch either: relaunch.sh's env line names no MODEL and native.sh resolves its own from the box file, so
# a receipt could record one checkpoint while the boot used another -- which is exactly what this script's own
# header promises against ("a number quoted in a note has to be traceable to the build and the launch that produced
# it"). Both are fixed below: localenv fills MODEL as a default, the pre-flight checks the directory, and LAUNCH=1
# exports MODEL="$MODEL_DIR" so the receipt names what booted.
#
# Provenance is recorded because "which checkpoint" is only half the claim; "who chose it" is the other half, and
# serve/lib/ports.sh already prints that per name for ports.
_md_typed=0; [ -n "${MODEL_DIR:-}" ] && _md_typed=1
_model_typed=0; [ -n "${MODEL:-}" ] && _model_typed=1
_mtp_typed=0; [ -n "${MTP:-}" ] && _mtp_typed=1
. "$ROOT/serve/lib/localenv.sh"
MODEL_DIR=${MODEL_DIR:-${MODEL:-$HOME/models/Qwen4-35B-A3B-FP8-MXFP4}}
if [ "$_md_typed" = 1 ]; then MODEL_SRC="typed as MODEL_DIR"
elif [ "$_model_typed" = 1 ]; then MODEL_SRC="typed as MODEL"
elif [ -n "${MODEL:-}" ] && grep -qE '^[[:space:]]*(export[[:space:]]+)?MODEL=' \
       "${LOCAL_ENV:-$HOME/.config/r9700-stack/native.env}" 2>/dev/null; then
  MODEL_SRC="this box's env file (${LOCAL_ENV:-native.env})"
else MODEL_SRC="repo default"; fi
# MTP gets the same treatment, and it is not decoration: native.sh's own guard (serve/native.sh ~810) refuses a
# launch carrying DFLASH *and* a non-empty MTP, so on a box whose env file says MTP=2 -- this one does, line 118 --
# the dflash arm is refused by native.sh at boot unless MTP=0 is passed explicitly. Before localenv was sourced,
# spec_ab saw MTP unset, said "clean", and spent the gate to find that out.
# native.sh's own spelling of "no drafter", mirrored (serve/native.sh ~809: `case "${MTP,,}" in 0|off|none) MTP= ;;
# esac`). Without it, `MTP=0 bash bench/spec_ab.sh dflash7` -- the fix this very script prints one screen lower --
# was refused as two drafters. The raw value is kept for display: "MTP=0 (typed)" and "MTP unset" are different
# facts about a run, even though both mean no MTP drafter.
_mtp_raw=${MTP:-}
case "${_mtp_raw,,}" in 0|off|none) MTP= ;; esac
if [ "$_mtp_typed" = 1 ]; then MTP_SRC="typed"
elif grep -qE '^[[:space:]]*(export[[:space:]]+)?MTP=' \
       "${LOCAL_ENV:-$HOME/.config/r9700-stack/native.env}" 2>/dev/null; then
  MTP_SRC="this box's env file"
else MTP_SRC="native.sh's default"; fi
DFLASH=${DFLASH:-}
DRY=${DRY:-0}; LAUNCH=${LAUNCH:-0}; DEPTH=${DEPTH:-0}; PROBE=${PROBE:-0}; COMPARE=${COMPARE:-}
DEPTH_POINTS=${DEPTH_POINTS:-8192,32768,131072}
READY_SECS=${READY_SECS:-900}
TS=$(date +%Y%m%d-%H%M%S)

# ---- which arm is this, from the environment rather than from a label somebody typed
if [ -n "$DFLASH" ]; then ARM=dflash
elif [ -n "${MTP:-}" ] && [ "${MTP}" != "2" ]; then ARM=mtp$MTP
else ARM=mtp2
fi
# DFLASH_N is the pack's block minus one; native.sh's default follows the pack, and so does this. Arithmetic
# expansion of a shell condition would die here, so the default is a condition and not an expression.
if [ -z "${DFLASH_N:-}" ]; then
  if [ -n "$DFLASH" ]; then DFLASH_N=7; else DFLASH_N=2; fi
fi
LABEL=${1:-$ARM}
OUT=${OUT:-$HERE/results/spec-ab-$LABEL-$TS}

ARM_ENV="MTP=${_mtp_raw:-<unset>}[${MTP_SRC}] DFLASH=${DFLASH:-<unset>} DFLASH_N=$DFLASH_N \
EAGER=${EAGER:-<unset>} SPEC_EXTRA=${SPEC_EXTRA:-<unset>} CTX=${CTX:-<unset>} NSEQ=${NSEQ:-<unset>}"

say () { printf '\n=== %s\n' "$*"; }
run () {   # run <log-name> <command...>
  local name=$1; shift
  say "$name  ::  $*"
  if [ "$DRY" = "1" ]; then echo "  (DRY: not run)"; return 0; fi
  mkdir -p "$OUT"
  # shellcheck disable=SC2086
  "$@" >"$OUT/$name.log" 2>&1
  local rc=$?
  tail -14 "$OUT/$name.log"
  echo "  -> $OUT/$name.log (exit $rc)"
  return $rc
}

say "drafter A/B arm '$LABEL'"
echo "  base      $BASE"
echo "  target    $MODEL_DIR"
# No apostrophe inside that default: a ' inside ${var:-word} opens a quoted section for the expansion itself,
# and the parser then runs out of file looking for its close. "the native MTP head" says the same thing.
echo "  drafter   ${DFLASH:-<none: the native MTP head>} (width: $DFLASH_N proposal(s) per step)"
echo "  python    $PY"
echo "  receipts  $OUT"
echo "  arm env   $ARM_ENV"
# A label the environment does not back is a receipt labelled with a drafter it did not run -- the same trap
# bench/quant_ab.sh guards against for its 4-bit arm, and worth the same guard here because the label is the only
# thing a later reader has to go on.
case "$LABEL" in
  *dflash*) [ -z "$DFLASH" ] && { echo "  NOTE: labelled '$LABEL' but DFLASH is unset -- either the launch that is"
    echo "        supposed to be measured did not carry the pack, or this is the MTP arm and the label is wrong."; } ;;
  *mtp*)    [ -n "$DFLASH" ] && { echo "  NOTE: labelled '$LABEL' but DFLASH is set to $DFLASH -- the engine that"
    echo "        answers is running the DFlash2 pack, not the native head, unless MTP=0 was passed too."; } ;;
esac

# ----------------------------------------------------------------------------------------------- pre-flight
# Everything here is checkable without a GPU, which is the whole reason a short window stays short.
say "pre-flight (no GPU: pack, block width, eager requirement, one drafter at a time)"
if [ "${PREFLIGHT:-1}" = 0 ]; then
  echo "  PREFLIGHT=0: skipped by request. Valid when the serve is ALREADY up and no launch follows."
elif [ "$DRY" = "1" ]; then
  echo "  (DRY: pre-flight not run)"
else
  bad=0
  if [ -n "$DFLASH" ]; then
    [ -f "$DFLASH/config.json" ] || { echo "  BAD  $DFLASH has no config.json -- point DFLASH at a drafter directory:"
      echo "       DFLASH=\$HOME/models/Qwen4-35B-A3B-Dflash2   (RadixArk/Qwen4-35B-A3B-Dflash2, one BF16 file)"; bad=1; }
    [ -f "$DFLASH/model.safetensors" ] || { echo "  BAD  $DFLASH carries no model.safetensors -- a partial download"; bad=1; }
    # The pack says its own width. Reading it is the difference between measuring a block and guessing one.
    w=$("$PY" - "$DFLASH/config.json" <<'PY' 2>/dev/null || echo ""
import json, sys
cfg = json.load(open(sys.argv[1]))
for k in ("block_size", "dflash_block_size", "num_block_tokens", "spec_block_size"):
    if isinstance(cfg.get(k), int):
        print(k, cfg[k]); break
else:
    print("")
PY
)
    if [ -n "$w" ]; then
      echo "  pack   $w  => DFLASH_N should be $(( ${w##* } - 1 )); this arm runs $DFLASH_N"
      [ "$DFLASH_N" = "$(( ${w##* } - 1 ))" ] || \
        echo "  NOTE   deliberately off the pack's width: that is a legitimate arm (PixelML's N=5), not a mistake"
    else
      echo "  pack   no width key found in config.json -- DFLASH_N=$DFLASH_N follows native.sh's default."
      echo "         Not a failure: the pack simply does not name its block that way. Check with"
      echo "         python3 -c \"import json;print(json.load(open('$DFLASH/config.json')).keys())\""
    fi
  fi
  # The target is a directory this box can boot. Checked because it was not checked: the pre-flight asked about
  # packs, widths and graph modes -- everything that costs a boot to get wrong EXCEPT whether there is anything to
  # load -- and printed "clean" over a path that did not exist on this box.
  if [ -d "$MODEL_DIR" ]; then
    echo "  target $MODEL_DIR  ($MODEL_SRC)"
    [ -f "$MODEL_DIR/config.json" ] || { echo "  BAD  $MODEL_DIR has no config.json -- MODEL_DIR is a directory that"
      echo "       is not a checkpoint. Fix: MODEL_DIR=\$HOME/models/<the pack> bash bench/spec_ab.sh $LABEL"; bad=1; }
    ls "$MODEL_DIR"/*.safetensors >/dev/null 2>&1 || { echo "  BAD  $MODEL_DIR carries no *.safetensors -- a partial"
      echo "       download, or a directory holding only configs"; bad=1; }
  else
    echo "  BAD  the target is not a directory: $MODEL_DIR  ($MODEL_SRC)"
    echo "       ls -d \$HOME/models/Qwen4-35B-A3B-* to see what this box has. Fix:"
    echo "         MODEL_DIR=\$(ls -d \$HOME/models/Qwen4-35B-A3B-* | head -1) bash bench/spec_ab.sh $LABEL"
    bad=1
  fi
  if [ -n "$DFLASH" ] && [ -n "${MTP:-}" ]; then
    echo "  BAD  two drafters: DFLASH and MTP=$MTP ($MTP_SRC). native.sh refuses this too -- one drafter at a time"
    echo "       (serve/native.sh ~810), so the boot would have died here after the gate had already run."
    if [ "$_mtp_typed" = 1 ]; then
      echo "       Fix: MTP=0 bash bench/spec_ab.sh $LABEL   (you typed it, so clear it)"
    else
      echo "       Fix: MTP=0 bash bench/spec_ab.sh $LABEL   -- MTP came from the box's env file, and a default is"
      echo "       not a drafter anybody chose for this arm; native.sh reads it the same way, so clearing it here"
      echo "       is what makes the launch agree with the receipt."
    fi
    bad=1
  fi
  if [ -n "$DFLASH" ] && [ "${EAGER:-0}" != "1" ]; then
    echo "  BAD  DFLASH without EAGER=1: the aux capture appends to a Python dict inside the compiled region and"
    echo "       dynamo may graph-break or reorder it. The first arm has to survive under graphs OFF; a graphs arm"
    echo "       is the SECOND one and its result means nothing until the first passed."
    echo "       Fix: EAGER=1 bash bench/spec_ab.sh $LABEL"
    bad=1
  fi
  [ "$bad" = 0 ] && echo "  clean: nothing above needs fixing before a boot"
  [ "$bad" != 0 ] && { echo "PRE-FLIGHT REFUSED (the BAD lines above). A launch that was going to fail anyway is"; \
    echo "the most expensive kind of failure -- and this one costs a boot to find out."; exit 2; }
fi

# ------------------------------------------------------------------------------------------------ serve up
# PREONLY=1 stops here on purpose: it answers "will this arm boot" without spending the boot, which is the same
# question the pre-flight asks and the cheapest place to be wrong about it.
if [ "${PREONLY:-0}" = "1" ] && [ "$DRY" != "1" ]; then
  say "serve up  ::  skipped: PREONLY=1 -- the pack passed pre-flight and nothing was launched or measured"
elif [ "$LAUNCH" = "1" ] && [ "$DRY" != "1" ]; then
  say "launching via bench/relaunch.sh (the sanctioned way: gate, then launch, then fingerprints)"
  # MODEL is exported so the boot uses the checkpoint this receipt names. relaunch.sh's env line sets no MODEL and
  # native.sh resolves its own from the box file; without this the two could disagree silently, which is a receipt
  # you cannot re-derive rather than a wrong number.
  LAUNCH_LABEL="spec-$LABEL" PROBE32=1 MODEL="$MODEL_DIR" bash bench/relaunch.sh "spec-$LABEL" \
    || { echo "relaunch failed; its log is above"; exit 1; }
fi
if [ "$DRY" != "1" ] && [ "${PREONLY:-0}" != "1" ]; then
  say "waiting for $BASE/v1/models (up to ${READY_SECS}s)"
  for _ in $(seq "$READY_SECS"); do curl -sf "$BASE/v1/models" >/dev/null 2>&1 && break; sleep 1; done
  curl -sf "$BASE/v1/models" >/dev/null || { echo "serve is not answering; set BASE or LAUNCH=1"; exit 1; }
fi

# ------------------------------------------------- what else was running while we measured
# A yield figure taken while the CPU sidecar group is up and one taken while it is not are not the same box, for
# the reason serve/cpu-sidecars.md gives. It used to be something an operator remembered; it is a file now, and it
# is counted through the same awk program `STATUS` prints from, so neither can invent a second meaning of "up".
SC_RES="0 0"; SC_NAMES=""
if [ "$DRY" = "1" ] || [ "${PREONLY:-0}" = "1" ]; then
  say "sidecar snapshot  ::  bash serve/sidecars.sh STATUS -> $OUT/sidecars-status.txt  (DRY: not taken)"
elif [ "${SIDECARS:-auto}" = off ] || [ "${NOSIDECARS:-0}" = 1 ]; then
  say "sidecar snapshot  ::  skipped: SIDECARS=off by request -- running without the group is a condition worth"
  echo "                     recording too, not a gap"
  mkdir -p "$OUT"; echo "SIDECARS=off: no group was brought up for arm '$LABEL'" >"$OUT/sidecars-status.txt"
else
  say "sidecar snapshot  ::  what is up beside the engine, before a single token is measured"
  mkdir -p "$OUT"
  bash serve/sidecars.sh STATUS >"$OUT/sidecars-status.txt" 2>&1 \
    || echo "  (STATUS exited nonzero; the file above is still the record)"
  read -r SC_RES SC_PROC SC_NAMES <<<"$(awk -f "$ROOT/serve/lib/sidecar-count.awk" "$OUT/sidecars-status.txt" 2>/dev/null || echo "0 0")"
  SC_RES=${SC_RES:-0}; SC_PROC=${SC_PROC:-0}
  echo "  residents up: $SC_RES resident(s), $SC_PROC process(es): ${SC_NAMES:-none}"
  [ "$SC_RES" = 0 ] && echo "  WARNING: no resident sidecar reported. Valid against another arm taken the same way,"
  echo "  but not against a number recorded while the group WAS up."
fi

# ----------------------------------------------------------------------------------------- measurements
# The yield figure is not optional: it is the arm. Everything else is context and costs wall time.
# The model argument is left empty on purpose: spec_yield.py discovers it from /v1/models, and a receipt that
# names a model nobody asked for is worse than one that asks the engine.
if [ "${PREONLY:-0}" != "1" ]; then
run spec-yield "$PY" bench/spec_yield.py "$BASE" "" "${SY_TOKENS:-200}" --out "$OUT/spec-yield.json"
if [ "$DEPTH" = "1" ]; then
  run depth_curve "$PY" bench/depth_curve.py "$BASE" "$DEPTH_POINTS" "${MAXOUT:-128}"
fi
if [ "$PROBE" = "1" ]; then
  run probe32 env PROBE_OUT="$OUT/probe32.txt" bash bench/probe32.sh
fi
fi   # end of PREONLY != 1

# ------------------------------------------------------------------------------------------------ the delta
# A delta printed by two terminals is a delta copied by hand, and a copied delta is where a comparison goes wrong
# silently. Same rule as longwave.py --compare: pair on identity, and when the identity differs say so out loud.
if [ -n "$COMPARE" ] && [ -f "$COMPARE" ]; then
  say "delta  ::  $OUT  against  $COMPARE"
  "$PY" - "$COMPARE" "$OUT/spec-yield.json" <<'PY' || echo "  (no delta: see the reason above)"
import json, sys
def rows(p):
    with open(p) as f:
        r = json.load(f)
    return r, (r.get("rows") or {})
old, orows = rows(sys.argv[1])
try:
    new, nrows = rows(sys.argv[2])
except OSError as e:
    print(f"  SKIP  this arm has no spec-yield receipt ({e.__class__.__name__}).")
    sys.exit(0)
print(f"  old arm: {old.get('label', '?')}  width {old.get('engine_reported_width')}  git {old.get('git', '?')}")
print(f"  new arm: {new.get('label', '?')}  width {new.get('engine_reported_width')}  git {new.get('git', '?')}")
if old.get("engine_reported_width") and new.get("engine_reported_width") and \
   old["engine_reported_width"] != new["engine_reported_width"]:
    print(f"  NOTE  the engine reported a different block width ({old['engine_reported_width']} vs "
          f"{new['engine_reported_width']}). These are two different drafters: compare them as arms of a search,")
    print("        not as the same box before and after a change.")
for name in sorted(set(orows) | set(nrows)):
    a, b = orows.get(name, {}), nrows.get(name, {})
    if not a.get("rounds") or not b.get("rounds"):
        print(f"  {name:6s} SKIP  one side counted no verification round; a zero is not a 1.0 and there is no delta.")
        continue
    ma, mb = a.get("mal"), b.get("mal")
    aa, ab = a.get("accepted_per_round"), b.get("accepted_per_round")
    d = (mb - ma) if (ma is not None and mb is not None) else float("nan")
    print(f"  {name:6s} MAL {ma:.3f} -> {mb:.3f}  ({d:+.3f}, {100*d/ma:+.1f}%)   "
          f"accepted/round {aa:.3f} -> {ab:.3f}   width {a.get('draft_tokens_per_round')} -> {b.get('draft_tokens_per_round')}")
    ta, tb = a.get("tokens"), b.get("tokens")
    if ta and tb:
        print(f"         {ta} vs {tb} completion tokens: comparable only if both prompts ran to a natural stop")
print("  compare MAL against MAL. If one of these arms is quoted as tok/s somewhere, that came from a different tool")
print("  and needs its own receipt -- this file does not carry throughput.")
PY
fi

# ------------------------------------------------------------------------------------------------ receipt
# The generator runs in DRY too, into a tempfile it prints and removes: a receipt format only exercised when
# measurements succeed is a format nobody has seen fail, and DRY means nothing on this box, not nothing anywhere.
if [ "$DRY" = "1" ]; then IDX=$(mktemp "${TMPDIR:-/tmp}/r9k-spec-index.XXXXXX"); else IDX="$OUT/index.json"; mkdir -p "$OUT"; fi
say "index"
{
  echo "{"
  echo "  \"label\": \"$LABEL\","
  echo "  \"arm\": \"$ARM\","
  echo "  \"ts\": \"$TS\","
  echo "  \"base\": \"$BASE\","
  echo "  \"model_dir\": \"$MODEL_DIR\","
  echo "  \"model_dir_source\": \"$MODEL_SRC\","
  echo "  \"drafter\": \"${DFLASH:-mtp}\","
  echo "  \"draft_tokens_per_step\": $DFLASH_N,"
  echo "  \"arm_env\": \"$ARM_ENV\","
  echo "  \"plugin_version\": \"$("$PY" -c 'import r9700_vllm; print(r9700_vllm.__version__)' 2>/dev/null || echo unknown)\","
  echo "  \"git\": \"$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)\","
  echo "  \"sidecars\": {\"status_file\": \"sidecars-status.txt\", \"requested\": \"${SIDECARS:-auto}\","
  echo "                \"residents\": ${SC_RES%% *}, \"names\": \"${SC_NAMES:-}\"},"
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
} >"$IDX"
if [ "$DRY" = "1" ]; then echo "--- what index.json would contain ---"; cat "$IDX"; rm -f "$IDX"; \
  echo "DRY: nothing on this box was written."; else echo "receipts: $OUT (index.json)"; fi

# What to do with a number, said here rather than left to whoever reads it: the note it belongs in owns the
# comparison, and the note names its receipt path instead of restating it.
say "next"
echo "  write it into notes/reaching-16.md: rung 1's question is whether DFLASH's MAL beats MTP=2's 2.21 on this"
echo "  box, and whether PixelML's N=5 optimum holds on gfx1201. Put the receipt path beside each number."
echo "  then the rung that costs a code change: rung 3, a layer-prefix shallow stage (notes/reaching-16.md 4)."