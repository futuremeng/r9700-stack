#!/bin/bash
# bench/lora_window.sh -- the LoRA window, end to end: production down, one card up with --enable-lora, the gates
# that decide whether the mechanism works, production back, and a receipt that can be diffed against the next run.
#
#   usage: bash bench/lora_window.sh [label]                 # label defaults to "lora"
#          DRY=1 bash bench/lora_window.sh                   # the whole plan; pre-flight runs, nothing is touched
#          STOP_ACK=1 ...                                     # REQUIRED to stop production (see "the clock" below)
#          ADAPTER=<dir|zip|tar.gz>                           # checked in pre-flight, boot-mounted as LORA_MODULES
#                                                               (LORA_MOUNT=0 checks it and mounts nothing)
#          LORA_FLAG=0                                        # the SAME arm without --enable-lora: the contrast
#                                                               idle_cost is measured against, not against TP4
#          LORA_NAME=<n> LORA_PATH=<p>                         # what the adapter gates POST, apart from the mount
#          KEEP=1                                             # leave the test engine up at the end (no restore)
#          TP=2 GPUS=0,1 PORT=8182 CTX=32k SERVED_NAME=Qwen4-35B-A3B
#          PROBE=1                                            # bench/probe32.sh too: the IDLE COST of --enable-lora
#          LORAS=2 LORARANK=64 LORACPU=2 LORASHARD=0 READY_SECS=900
#          THRASH_N=6 MIX_N=6                                # how many concurrent rows the thrash and mixed batches fire
#          MAXTIME=120                                       # seconds one fan-out request may take (--max-time)
#                                                               (both need more than one book; one book SKIPs them)
#
# SEVERAL ADAPTERS, ONE LAUNCH. LORA_MODULES is a comma-separated name=path list, and serve/native.sh turns it into
# one --lora-modules flag (vllm/entrypoints/launchers/cli_args.py's own parser; a 3-name list into a 2-slot launch
# prints its note). The caps are three different numbers, not one: --max-loras is how many adapters can be RESIDENT,
# --max-cpu-loras how many the host keeps, --max-lora-rank the ceiling each is padded to, and each adapter is charged
# its OWN rank, not the ceiling -- measured at TP4 against production's 7.85 GiB baseline: (1,32) = 4.22 GiB, (2,64) =
# 16.86 GiB, ratio 4.00 = (2*64)/(1*32). vllm/config/lora.py:121-126 raises when max_cpu_loras < max_loras, so
# LORACPU defaults to LORAS and never below them; above them it costs the reloads. Reload ladder, TP4, two books,
# production down, 2026-12-13 (tools/reload_ladder.sh, notes/lora-injection.md §13): LORACPU=4 grew Shmem +195MB,
# +288MB, +5MB per unload/load/hit cycle and died on the THIRD (reload 500, VllmWorker-1 gone); LORACPU=2 ran 36
# steps with Shmem flat at 77595MB and PASSed 6 cycles on each book. The boot's 77.5GB is the same at both.
#
# Requests name an adapter as model=<lora_name>, and a request that names the base gets the base: the scheduler
# admits at most max_loras DISTINCT adapters per step and SKIPS a request that would exceed it
# (vllm/v1/core/sched/scheduler.py:897, :941-950), so a mixed batch -- some requests on a book, some on nothing -- is
# legal, and it is the shape a per-book serving line actually has. The gates below prove both halves: the adapters are
# loaded one by one, the served name is answered with, and the negative gate still 404s on base:name.
#
# THE ARM GETS ITS OWN RECIPE FILE, which is the trap that cost the 08:01 window. With WEBUI=off native.sh's recipe
# block never runs, so the arm wrote NOTHING and `recipe` read "no $META"; with WEBUI=1 it would have been worse --
# WPORT=$(r9k_port MONITOR) is this box's Monitor port, so the arm would have OVERWRITTEN production's own record,
# and the file it would have overwritten names a different model (Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ, measured today).
# So the arm boots WEBUI=same: WPORT=PORT, META=$HOME/r9700-web-meta-$PORT.json, no second port, no collision, and the
# arm carries the /api/status that `check` asks -- an arm with WEBUI=off has no door behind it, and `check` says so
# (NA) instead of reporting the door's 404 as a failed recipe.
#
# THE NAME IT POSTS IS PRINTED AND CHECKED, twice. Measured 2026-12-12: bench/probe32.sh under the 08:01 window posted
# the literal `<path>` -- a help-text placeholder that reached a command line -- 208 times (32*3 + 32*2 + 16*3, exactly
# the eight waves), the engine answering "The model `<path>` does not exist. Valid aliases: Qwen4-35B-A3B." every time,
# and `POST /v1/load_lora_adapter` appearing ZERO times, so not one request the window sent reached the engine. The
# only gate that noticed was the one that counts. bench/served_model.py is now the single implementation: resolve()
# checks MODEL against /v1/models for every bench, `--want` asserts one name from the shell, and this window asks the
# same question of $SERVED_NAME in the pre-flight (before the clock) and of every adapter after the load.
#
# THE ARM HOLDS CARDS, so the restore releases it first. Measured 2026-12-12: the arm sat on GPUs 0,1 for 2h45m after
# its gates finished, and the restore then reported "/health 000" and "recipe-check rc=2" without naming a card, a pid
# or a port -- 000 is a symptom, not a receipt. Production came back by hand (stop.sh, `kill 2495706`, setsid setup.sh
# --launch native, tmux r9700-native at 08:47:43). The release step reads `rocm-smi --showpids`, which names PID,
# process, GPU(s) and VRAM per process, prints what it found, kills it, and says whether the cards came free. Inside
# this window every KFD process is the arm's: production's engine is stopped and the CPU sidecars hold no card.
#
# WHAT THIS WINDOW IS FOR (notes/lora-injection.md §6). Production is Qwen4-35B-A3B TP4 256k at UTIL 0.96 on all
# four cards, measured 2026-12-12: each card holds 34,208,743,424 B total and 34.1 GB used -- 99.7% -- so there is
# no room for a second engine beside it and the downtime clock has to start at the production kill. TWO CARDS, not
# one: this header used to claim one card was enough, from "the pack's resident weights are 19.40 GB", and the first
# real boot of this window answered -- torch.OutOfMemoryError at expert-weight creation, with 31.53 GiB already
# allocated by PyTorch on a 31.86 GiB card. Production's own workers read "Model loading took 7.85 GiB" per rank at
# TP4, and the experts shard across TP, so the weights total ~31.4 GiB: the pack's ON-DISK bytes are not its
# resident bytes. See TP=${TP:-2} below for the arithmetic and the traceback. That boot is NOT the production shape
# -- native.sh's own TP!=4 defaults are NSEQ=16, NBT=4096, UTIL=0.94 -- so no throughput number taken here is a
# production number, and the receipt READS both shapes off the two launches' own records rather than quoting them.
#
# THE CLOCK. `bash stop.sh --engine --yes` takes the engine, its Monitor page and its tmux session down and leaves
# the door and the CPU sidecars standing: the door fronting a stopped engine is honest (its /health is the engine's
# own) and the sidecars hold no GPU. It is `stop.sh` at the REPO ROOT -- notes/lora-injection.md §6 step 1 used to
# say `serve/stop.sh`, which does not exist -- and it is run as `bash stop.sh` because the file is mode 644 on this
# box (measured 2026-12-12: `./stop.sh --engine --yes` answered "Permission denied"). Nothing is stopped without
# STOP_ACK=1, for the same reason native.sh refuses to launch while five vLLM processes hold the cards: the
# expensive half of this script is the one that has to be asked for.
#
# THE RESTORE IS `setup.sh --launch native`, NOT bench/relaunch.sh -- and the reason was measured the hard way
# 2026-12-12. relaunch.sh exports eight knobs for its own arm (R9K_LOAD_PROF, R9K_PRESTAGE_MTP, R9K_LOAD_STACKS,
# R9K_LOAD_COPIES, R9K_PLE_PIN_LATE, R9K_MOE_BATCH_H2D, R9K_PRESTAGE_AHEAD, R9K_CACHE_WINDOW) and then runs
# serve/lib/after-up.sh IN THAT ENVIRONMENT, so the CPU sidecars inherit the launch's knobs too. tools/
# recipe-check.py compares the live process's environ against the launch record, and the record's line carries none
# of the eight -- so a relaunch-shaped production reads as ten deviations (eight from the arm, two more being the
# Monitor's own R9K_FLEET/R9K_GATE_URL, which serve/webui.sh always exports). setup.sh --launch native is the path
# that reproduces the recorded line: it recomputes the MM_*/PREFIX_CACHE set from the box, starts the launch in a
# tmux session (the liveness probe the next run asks) and does the /health wait, the context check and the gateway
# bring-up itself. After it, `tools/recipe-check.py http://127.0.0.1:8180` reads rc=0.
#
# WHAT THE GATES ARE. Four from §6, three added, each recorded PASS/FAIL rather than eyeballed:
#   health      /health answers                                     the engine is up, not merely started
#   models      /v1/models names the served model, and the adapter when it was boot-mounted
#   recipe      the launch's own meta file agrees about --enable-lora and the three caps. Read off the file the
#               launch wrote ($HOME/r9700-web-meta-<port>.json), not off this script's plan: a plan is what was
#               meant and the file is what happened.
#   load        POST /v1/load_lora_adapter -> 200 PLAIN TEXT (not JSON), in seconds
#   answer      {"model": "<adapter>"} answers -- the convention the eval harness depends on
#   scoped      {"model": "<base>:<adapter>"} MUST 404. The negative gate is the one that proves the scoping, and
#               a window without it has proved only that something answered.
#   unload      POST /v1/unload_lora_adapter -> 200
#   check       tools/recipe-check.py on this serve, rc=0
#   idle_cost   (PROBE=1) bench/probe32.sh against THIS engine -- the price of leaving --enable-lora on when no
#               adapter is in use, which is the only number that decides "permanently on" versus "per window"
#   restore     production back: /health, recipe-check, and TP4 / max-len 262144 / nseq 32 read off the live launch
#
# THE PRE-FLIGHT RUNS EVEN IN DRY, because "does this adapter pass?" is worth answering before the clock starts:
# tools/lora_check.py is the endpoint's own rule set (serve/lib/lora-store.py), so an adapter that fails here fails
# the upload too, and neither costs a boot.
#
# Exit: 0 every gate passed, 1 the test engine never answered, 2 production was stopped without STOP_ACK, 4 a gate
# failed. The receipt is written in every case, including DRY (into a temp file that is printed and removed, the
# way bench/quant_ab.sh does it), because a receipt format only ever exercised live is a format nobody tested.
set -uo pipefail
HERE=$(dirname "$(realpath "$0")")
ROOT=$(dirname "$HERE")
cd "$ROOT" || exit 1

# The box's own defaults, sourced the way every launcher sources them (serve/lib/localenv.sh: the environment wins,
# the file fills the gaps). Without it this script's receipt records `"r9k_env": {}` while the arm it booted ran with
# R9K_FP8_MOE_TO_MXFP4=1 -- the file's facts belong to the child processes, and to the record of what they were.
#
# PORT is dropped, and it had to be: native.env states PORT=8180 (ENGINE) and localenv.sh exports what it supplies,
# so after the source `PORT=${PORT:-8182}` read production's engine port and the window printed "port 8180" -- an
# arm meant to sit BESIDE production, launched onto production's own socket. Measured 2026-12-12, DRY, before and
# after this line. This is what LOCAL_ENV_DROP is for: a launcher that owns its own port says so.
LOCAL_ENV_DROP=${LOCAL_ENV_DROP:+$LOCAL_ENV_DROP }PORT
export LOCAL_ENV_DROP
. "$ROOT/serve/lib/localenv.sh"
_LORA_DROP_IN=${LOCAL_ENV_DROP:-}
LOCAL_ENV_DROP=${_LORA_DROP_IN% PORT}                       # the caller's own list, not this window's addition
export LOCAL_ENV_DROP
# The arm's knobs are the window's business, not the restore's -- see the note beside BOOT_ENV, where the scrub is
# built, because the scrub is built FROM BOOT_ENV and cannot be built before it.

PY=${PY:-python3}
LABEL=${1:-lora}
TS=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$HERE/results/lora-window-$LABEL-$TS}
LOG=$HOME/logs/lora-window-$LABEL-$TS.log
DRY=${DRY:-0}
STOP_ACK=${STOP_ACK:-0}
KEEP=${KEEP:-0}
PROBE=${PROBE:-0}
ADAPTER=${ADAPTER:-}
LORA_MODULES=${LORA_MODULES:-}
# LORA_FLAG=0 boots the SAME arm without --enable-lora. Without a contrast arm, idle_cost's only comparison is
# production's TP4 receipt, and the difference it measures is TP, not the flag: probe32 on a TP1 serve reads roughly
# a quarter of TP4's aggregate whatever the flag costs. The contrast arm's line gate asserts the four flags are
# ABSENT, so it fails rather than quietly reporting the same arm twice.
LORA_FLAG=${LORA_FLAG:-1}
# LORA_MOUNT=0 pre-flights ADAPTER but boots without --lora-modules, so the boot proves --enable-lora alone and the
# adapter's arrival is hot-mount's doing. Mounting it at boot as well puts any failure of the model's own lora
# support IN FRONT OF the hot-mount evidence: a boot that dies proves less than a serve that loads one on demand.
LORA_MOUNT=${LORA_MOUNT:-1}
# What the adapter gates POST, set independently of the boot mount (LORA_MODULES is both, when it is set).
LORA_NAME=${LORA_NAME:-}
LORA_PATH=${LORA_PATH:-}
# TP=2, GPUS=0,1 -- NOT one card. Production's own workers read "Model loading took 7.85 GiB memory" at TP4
# (~/logs/setup-032004.log, 2026-12-12 03:22:30, all four ranks), and the experts shard across TP, so the weights
# total 4 x 7.85 = 31.4 GiB against a card of 31.86 GiB and a budget of 0.94 x 31.86 = 29.95 GiB. TP1 was tried
# first and died in expert-weight creation, not in KV: "torch.OutOfMemoryError: ... Tried to allocate 512.00 MiB.
# GPU 0 has a total capacity of 31.86 GiB of which 64.00 MiB is free. Of the allocated memory 31.53 GiB is
# allocated by PyTorch" at vllm/models/qwen4_exp/amd/model.py:237 -> fused_moe/routed_experts.py:207 ->
# quantization/fp8.py:565. An earlier estimate that one card fits, from the pack's on-disk size, was the wrong
# basis: on-disk bytes are not resident bytes.
TP=${TP:-2}
GPUS=${GPUS:-0,1}
# 8182, not 8181: this box's MONITOR is 8181 (native.env's WEBUI_PORT), and native.sh's port map REFUSES a launch
# whose engine port belongs to something else -- measured 2026-12-12, `PORT=8181 ... DRY=1` printed "the port map
# says no" and no launch line, while 8182 and 8190 both print one.
PORT=${PORT:-8182}
CTX=${CTX:-32k}
SERVED_NAME=${SERVED_NAME:-Qwen4-35B-A3B}
LORAS=${LORAS:-2}
LORARANK=${LORARANK:-64}
LORACPU=${LORACPU:-2}          # >= LORAS or vllm/config/lora.py:122 raises "max_cpu_loras (2) must be >= max_loras (4)"
#                                # above LORAS it creeps the host: ladder LORACPU=4 died on the 3rd reload, =2 flat
LORASHARD=${LORASHARD:-0}      # --fully-sharded-loras: the rank divides across TP, so the LoRA bytes divide too
# The arm's own pages, hence its own recipe file. WEBUI=off wrote nothing; WEBUI=1 would write the Monitor's file.
ARM_WEBUI=${ARM_WEBUI:-same}
# The adapters this launch pins, parsed once here so the gates, the receipt and the pre-flight all read the same list.
# LORA_MODULES=name=path[,name=path...] -- the same shape serve/native.sh takes, so a launch line and this window
# cannot disagree about what was pinned.
LM_NAMES=(); LM_PATHS=()
parse_lm() {                      # LORA_MODULES -> LM_NAMES/LM_PATHS. Called twice: here, and again after the
                                  # pre-flight, which may append the mount itself (LORA_MOUNT=1 with ADAPTER= set).
  LM_NAMES=(); LM_PATHS=()
  local _lm _e
  [ -n "$LORA_MODULES" ] || return 0
  IFS=, read -r -a _lm <<< "$LORA_MODULES"
  local _n _p
  for _e in "${_lm[@]}"; do
    [ -n "$_e" ] || continue
    case "$_e" in
      *=*) LM_NAMES+=("${_e%%=*}"); LM_PATHS+=("${_e#*=}") ;;      # name=path
      *)   LM_PATHS+=("${_e%/}")                            # a bare path is read as a book named after its
           LM_NAMES+=("$(basename "${_e%/}")")                # directory, rather than one whose name IS a path
    esac
    # The separator is a COMMA, and a space is not one. Measured 2026-12-12 16:28 (window q4lora4s2):
    # LORA_MODULES="book_a=/p/a book_b=/p/b" is ONE entry whose path is "/p/a book_b=/p/b", so serve/native.sh's own
    # comma-split hands vLLM a directory that does not exist, the pre-flight says "no such path", and ten minutes go
    # by before anyone reads the separator. Named here, where the mistake can be made.
    case "${LM_PATHS[-1]:-}" in
      *\ *) echo "lora_window: WARNING entry '${_e}' has a SPACE in its path ('${LM_PATHS[-1]}'): \$LORA_MODULES's separator is a comma, not a space, so this is read as ONE book" >&2 ;;
    esac
  done
}
parse_lm
pick_adapter() {                  # which adapters the gates address: the mount list, with LORA_NAME/LORA_PATH
                                  # replacing its FIRST entry (the pair lets the gates aim at an adapter that was
                                  # not mounted), and a directory under ~/models/lora as a last resort. One call site
                                  # in the pre-flight, so the receipt's adapter_gates_were_for is the plan even when
                                  # DRY never reaches the gates.
  PATH_IN=${LORA_NAME:-${LM_NAMES[0]:-}}
  ADAPTER_PATH=${LORA_PATH:-${LM_PATHS[0]:-${ADAPTER:-}}}      # the mount list first: $ADAPTER is the SINGLE-book
                                                                 # spelling of the same thing, and the boot line reads
                                                                 # LORA_MODULES, so the gates must address that
  [ -n "$ADAPTER_PATH" ] ||                                      # ...and only then the last resort, a directory under
  ADAPTER_PATH=$("$PY" -c "
import json,glob,os
cands=[p for p in glob.glob(os.path.expanduser('~/models/lora/*')) if os.path.islink(p) or os.path.isdir(p)]
print(cands[0] if cands else '')" 2>/dev/null)
  PATH_IN=${PATH_IN:-$(basename "$ADAPTER_PATH")}
  if [ "${#LM_NAMES[@]}" -gt 0 ]; then
    LM_NAMES[0]=$PATH_IN; LM_PATHS[0]=$ADAPTER_PATH
  elif [ -n "$ADAPTER_PATH" ]; then                                # an EMPTY entry is no book: it made the pre-flight
    LM_NAMES=("$PATH_IN"); LM_PATHS=("$ADAPTER_PATH")              # report "a check failed on <nothing>" instead of
  fi                                                                # SKIP, and pinned "label=" into the boot line
  PATH_IN_SEEN="${LM_NAMES[*]}"
}
parse_lm
pick_adapter                                    # so the pre-flight below, which runs in DRY too, checks the books
                                                # this window will actually mount -- see its own note
if [ "${#LM_NAMES[@]}" -gt 0 ] && [ "${#LM_NAMES[@]}" -gt "$LORAS" ]; then
  echo "  note        LORA_MODULES pins ${#LM_NAMES[@]} adapters into --max-loras $LORAS slots: the last ones need an"
  echo "              eviction before they are resident. That is the design (model=<lora_name> reaches all of them);"
  echo "              the 'adapters' gate says which of them are on the cards."
fi
READY_SECS=${READY_SECS:-900}
# Which engine the pre-flight asks for the served pack's root. The LIVE production engine, because the question
# "do these target modules exist in the pack?" has to be answered before the clock starts, and the engine is the
# thing that names the model it serves. Without it the pack check reports NOT CHECKED -- measured 2026-12-12, a DRY
# run with LOCAL_ENV=/dev/null got exactly that warn line.
CHECK_ENGINE=${CHECK_ENGINE:-http://127.0.0.1:8180}
BASE=http://127.0.0.1:$PORT
META=$HOME/r9700-web-meta-$PORT.json
PROD_META=${PROD_META:-$HOME/r9700-web-meta-8180.json}    # production's own record, read for the receipt's witness
                                                           # line. It survives the stop: the record is a file.
PATH_IN_SEEN=${LORA_NAME:-}                                 # what the adapter gates were aimed at, for the receipt
PROMPT='Say the first word of every Qwen Bloop in one line.'

say() { printf '  %-14s %s\n' "$1" "${2:-}"; }
# One TSV row for the receipt, one aligned line for the operator. `return 0` at the end is not decoration: the
# counter test above it is the last command, so a PASS row -- whose test fails -- returned 1, and the caller's
# `[ -n ... ] && gate ... || gate ...` then ran its FAIL branch as well. Measured: one line recorded both
# "PASS 955 bytes" and "FAIL no launch line".
gate() { printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >>"$GATES";
         printf '  %-12s %-4s %s\n' "$1" "$2" "${3:-}" >&2;
         [ "$2" = FAIL ] && BAD=$((BAD + 1)); return 0; }
GATES=$(mktemp "${TMPDIR:-/tmp}/lora-gates.XXXXXX"); BAD=0
T_START=$(date +%s); T_DOWN=""; T_UP=0; T_END=""; BOOT_WHY=""

if [ "$DRY" = 1 ]; then IDX=$(mktemp "${TMPDIR:-/tmp}/lora-index.XXXXXX"); else IDX="$OUT/index.json"; mkdir -p "$OUT"; fi
GATES_FILE=$GATES                                        # the receipt is generated from this file, not from memory

echo "lora window '$LABEL'  --  $SERVED_NAME, TP=$TP on GPU $GPUS, port $PORT, CTX=$CTX"
echo "  receipts  $OUT"
echo "  boot log  $LOG"
# The header must name the books the gates will address. It used to read the scalar $ADAPTER alone, so a window
# pinned in LORA_MODULES printed "adapter (none: ...)" directly above a pre-flight that listed [book_a] and passed --
# the same file disagreeing with itself, measured 2026-12-12 in q4lora4s.
if [ -n "$ADAPTER" ]; then
  echo "  adapter   $ADAPTER"
elif [ -n "$LORA_MODULES" ]; then
  echo "  adapter   $LORA_MODULES   (name=path in \$LORA_MODULES, checked below; the gates address these, not \$ADAPTER)"
else
  echo "  adapter   (none: the mechanism runs on whatever is in \$LORA_DIR)"
fi
[ "$STOP_ACK" = 1 ] || echo "  NOTE      STOP_ACK=1 is required to stop production; without it this is pre-flight only."

# ------------------------------------------------------------------------------------------ pre-flight (runs in DRY)
say "pre-flight"
# EVERY book this window will mount is checked, not only the first. The rank/target-module contract is per adapter,
# and this gate used to read the scalar $ADAPTER: a window that pinned its books in LORA_MODULES checked none of them
# and reported "SKIP no ADAPTER=: nothing to check, and LORA_MODULES stays empty", which was false beside its own
# receipt line "adapter_gates_were_for: book_a book_b" (measured on the two-book DRY, 2026-12-12-110152).
if [ "${#LM_NAMES[@]}" -gt 0 ]; then
for i in "${!LM_NAMES[@]}"; do
  tag=""; [ "$i" != 0 ] && tag=":${LM_NAMES[$i]}"                  # first book keeps the bare name, the rest are
                                                                    # suffixed, as the gates' rows are
  "$PY" tools/lora_check.py "${LM_PATHS[$i]}" --engine "$CHECK_ENGINE" >"$OUT.lora-check$tag.txt" 2>&1; rc=$?
  sed "s/^/    [${LM_NAMES[$i]}] /" "$OUT.lora-check$tag.txt"
  case $rc in
    0) gate "lora_check$tag" PASS "tools/lora_check.py rc=0 on ${LM_NAMES[$i]}: ${LM_PATHS[$i]}" ;;
    1) gate "lora_check$tag" FAIL "a check failed on ${LM_NAMES[$i]}: booting it would fail late, on the rank or the target modules" ;;
    *) gate "lora_check$tag" FAIL "could not run (rc=$rc) on ${LM_NAMES[$i]}: no such path, no pack, or an unparseable config" ;;
  esac
  [ "$DRY" = 1 ] || cp "$OUT.lora-check$tag.txt" "$OUT/lora-check$tag.txt"
done
else
  gate lora_check SKIP "no adapter named (ADAPTER=, LORA_PATH=, LORA_MODULES= empty, and nothing under ~/models/lora): hot-mount route only"
fi
[ "$LORA_MOUNT" = 1 ] && [ -n "$ADAPTER" ] && { [ -n "$LORA_MODULES" ] || LORA_MODULES="$LABEL=$ADAPTER"; }
parse_lm                                        # the pre-flight may have appended the mount; re-read the same shape
pick_adapter                                    # ...and settle the name/path the gates will address
true

# The name this window will post, printed and checked BEFORE the clock starts, because nothing used to print it and
# the run that did not was green until the counting gate refused to report a number. One implementation, two callers:
# bench/served_model.py's resolve() checks MODEL against /v1/models for every bench; --want asks the same question of
# the name this window carries. In DRY, or with production down, the question is unanswered rather than failed -- the
# refusal waits for STOP_ACK=1, when the alternative is spending the window.
model_out=$("$PY" bench/served_model.py --url "$CHECK_ENGINE" --want "$SERVED_NAME" 2>&1); model_rc=$?
say "model" "model=$SERVED_NAME -- $(printf '%s' "$model_out" | tr '\n' ';')"
if [ "$model_rc" != 0 ]; then
  gate model FAIL "model=$SERVED_NAME is not an id on $CHECK_ENGINE -- $(printf '%s' "$model_out" | tr '\n' ' ')"
  if [ "$STOP_ACK" = 1 ] && [ "$DRY" != 1 ]; then
    echo "  REFUSED: every request this window sends names one model, and the engine it is about to boot was not asked"
    echo "           what it serves. Set SERVED_NAME=<id> (or CHECK_ENGINE=<a serve that is up>)."
    exit 4
  fi
else
  gate model PASS "model=$SERVED_NAME, and $CHECK_ENGINE advertises it"
fi

# The line this window would boot, byte for byte, next to the line production is running. Both are the launcher's
# own output -- LORA=1 measured 2026-12-12 adds exactly six tokens (+65 bytes on this box's 1000-byte line).
LORA=$LORA_FLAG TP=$TP GPUS=$GPUS PORT=$PORT CTX=$CTX SERVED_NAME=$SERVED_NAME LORAS=$LORAS LORARANK=$LORARANK \
  LORACPU=$LORACPU WEBUI=off DRY=1 FORCE=1 NAME="lora-$LABEL" \
  bash serve/native.sh >"$OUT.line.txt" 2>&1
LORA_LINE=$(grep -m1 '^launch: ' "$OUT.line.txt" | sed 's/^launch: //')
FLAGS="--enable-lora --max-loras --max-lora-rank --max-cpu-loras"
[ "$LORASHARD" = 1 ] && FLAGS="$FLAGS --fully-sharded-loras"
MISSING=""
for f in $FLAGS; do
  printf '%s' "$LORA_LINE" | grep -q -- "$f" || MISSING="$MISSING $f"
done
if [ -z "$LORA_LINE" ]; then
  gate line FAIL "no launch line in $OUT.line.txt"
elif [ "$LORA_FLAG" = 0 ]; then
  # The contrast arm's claim is the absence. "PASS, four flags present" here would be the arm measured twice.
  PRESENT=""
  for f in $FLAGS; do
    printf '%s' "$LORA_LINE" | grep -q -- "$f" && PRESENT="$PRESENT $f"
done
  if [ -z "$PRESENT" ]; then
    gate line PASS "contrast arm: ${#LORA_LINE} bytes, none of the flags:$FLAGS"
  else
    gate line FAIL "the contrast arm carries them anyway:$PRESENT"
  fi
elif [ -n "$MISSING" ]; then
  gate line FAIL "missing from the boot line:$MISSING"
else
  gate line PASS "${#LORA_LINE} bytes, all present:$FLAGS"
fi
[ "$DRY" = 1 ] || cp "$OUT.line.txt" "$OUT/line.txt"

# ------------------------------------------------------------------------------------ the clock, if it is asked for
if [ "$DRY" = 1 ]; then
  say "stop" "bash stop.sh --engine --yes  (DRY: not run -- the engine, its page and its tmux session; the door and the CPU sidecars stand)"
elif [ "$STOP_ACK" != 1 ]; then
  echo "  REFUSED: production is up and STOP_ACK is not 1. Coming back up costs the four minutes of loading the"
  echo "           launch log is full of, so the stop is asked for rather than assumed."
  echo "           STOP_ACK=1 bash bench/lora_window.sh $LABEL"
  exit 2
else
  say "stop" "bash stop.sh --engine --yes"
  bash stop.sh --engine --yes >"$OUT.stop.txt" 2>&1 || echo "    (stop.sh exited nonzero; the file above is the record)"
  T_DOWN=$(date +%s)
  say "down at" "$(date -d @$T_DOWN '+%H:%M:%S') after $((T_DOWN - T_START)) s of pre-flight"
fi

# ------------------------------------------------------------------------------------------------------ the boot
BOOT_ENV=(GPUS=$GPUS TP=$TP PORT=$PORT CTX=$CTX SERVED_NAME=$SERVED_NAME WEBUI=$ARM_WEBUI NAME="lora-$LABEL"
         LORA=$LORA_FLAG LORAS=$LORAS LORARANK=$LORARANK LORACPU=$LORACPU LORASHARD=$LORASHARD)
[ -n "$LORA_MODULES" ] && BOOT_ENV+=(LORA_MODULES=$LORA_MODULES)

# The arm's knobs are the window's business, not the restore's. Measured 2026-12-12, three times, in three windows:
#   (a) the exported LOCAL_ENV_DROP went with `bash setup.sh --launch native`, so the restore dropped PORT too, the
#       file's 8180 never arrived, native.sh fell back to its repo default 8080 -- THE DOOR'S PORT -- and production
#       came up as "OSError: [Errno 98] Address already in use" behind a running gateway;
#   (b) the same leak in the other direction: R9K_FP8_MOE_TO_MXFP4=0, set to give the arm its LoRA-capable MoE,
#       would have been handed to production, whose record says 1. That is the ten-deviations shape again
#       (bench/relaunch.sh, see the header), arriving through the window's own environment;
#   (c) window q4lora4s, 2026-12-12: the scrub named nine knobs by hand and the family had since grown. META is the
#       one that cost production its Monitor. serve/lib/localenv.sh sources native.env under `set -a` and exports what
#       it supplies, and native.env:83 names META -- so META was ALREADY exported when this window reassigned it, and
#       a reassignment keeps the export attribute. setup.py's launcher_env() harvests every ${NAME} it finds in
#       serve/native.sh and passes those to `tmux new-session -e`, so META=...8182.json landed in the tmux server's
#       own environment; arm_watch() spawns setup.py --watch with env=dict(os.environ, ...) and the Monitor sidecar
#       inherits it, and serve/webui.sh's `[ -n "$META" ] && ARGS+=(--meta "$META")` takes it VERBATIM. Production came
#       up healthy and its door then described the arm: meta.maxlen 32768, lora.enable_lora true, boot_modules
#       [book_a]. tools/recipe-check.py saw it (rc=1, two measured knobs differ); this window's own restore_check did
#       not, because it asks the ENGINE's page, which was right. Hence the family rather than a hand-list -- the boot
#       line's own names, plus the ones serve/native.sh derives from them -- and the tmux server's copies cleared the
#       same way, one -u per call (`tmux set-environment -gu META -gu X` is "too many arguments").
# So the restore runs with the arm's knobs unset and the file's facts back in charge. The window keeps its own copy
# for the receipt, which reads os.environ at the end and needs the very names the restore declines.
RESTORE_UNSET=$(env | sed -nE 's/^(R9K_[A-Z0-9_]+)=.*/-u \1/p' | tr '\n' ' ')
RESTORE_UNSET="$RESTORE_UNSET -u LOCAL_ENV_DROP -u PORT -u LORA -u LORAS -u LORARANK -u LORACPU -u LORA_MODULES"
RESTORE_NAMES=$(printf '%s\n' "${BOOT_ENV[@]}" | sed -E 's/=.*//' | sort -u)
for n in META WEBUI_META WEBUI_PORT JOURNAL_ATTACH R9700_WEBUI_JOURNAL; do RESTORE_NAMES="$RESTORE_NAMES $n"; done
RESTORE_NAMES=$(printf '%s' "$RESTORE_NAMES" | tr ' ' '\n' | sort -u)
for n in $RESTORE_NAMES; do RESTORE_UNSET="$RESTORE_UNSET -u $n"; done
if [ "$DRY" = 1 ]; then
  say "boot" "${BOOT_ENV[*]} bash serve/native.sh"
elif [ "$STOP_ACK" != 1 ]; then
  :                                                        # pre-flight only; nothing booted
else
  say "boot" "${BOOT_ENV[*]} setsid bash serve/native.sh"
  env "${BOOT_ENV[@]}" setsid bash serve/native.sh >"$LOG" 2>&1 &
  PID=$!
  # The deadline is in SECONDS, because the knob is called READY_SECS: `seq "$READY_SECS"` with a 5 s sleep was 900
  # ITERATIONS, i.e. 75 minutes of polling an engine that had already died. Measured 2026-12-12: the boot OOMed in
  # expert-weight creation at 04:40:43 and the window was still polling at 05:5x. And it has to notice the death:
  # native.sh ends in `exec vllm serve`, so $! is the API server, and its exit is the boot failing rather than
  # taking time.
  DEADLINE=$(( $(date +%s) + READY_SECS ))
  while [ "$(date +%s)" -lt "$DEADLINE" ]; do
    curl -sf "$BASE/v1/models" >/dev/null 2>&1 && break
    kill -0 "$PID" 2>/dev/null || break
    sleep 5
  done
  if curl -sf "$BASE/v1/models" >/dev/null 2>&1; then
    T_UP=$(date +%s); say "up at" "$(date -d @$T_UP '+%H:%M:%S'), $((T_UP - T_DOWN)) s after the kill"
  else
    BOOT_WHY="the ${READY_SECS}s deadline passed with the launcher still alive (pid $PID)"
    kill -0 "$PID" 2>/dev/null || BOOT_WHY="the launcher exited (pid $PID) before the serve ever answered"
    say "boot" "NOT UP: $BOOT_WHY -- see $LOG"
    grep -m3 -E "OutOfMemoryError|Error|ERROR .*\[(core|model_runner)" "$LOG" | tail -3 | sed 's/^/    /'
    T_UP=0
  fi
fi

# ---------------------------------------------------------------------------------------------------------- gates
# code_of <url> <out-file> [curl args...] -- and the reason travels with the code. `-s` together with `2>/dev/null`
# turned "curl never got there" into "000", and four gates read 000 with an engine answering 200 beside them:
# measured 2026-12-12, the same code_of() against production's own :8180 by hand returned 000 too, so the shape was
# the function, not the arm. curl's stderr now lands in "$2.err" and the file is kept beside the body.
#
# The ORDER is the contract, and five call sites broke it with a leading `-X POST`. curl then read `-o POST`, took
# the out-file as a SECOND url, met the trailing `-X` with "curl: option -X: requires parameter", wrote nothing, and
# `|| echo 000` presented that as a plausible-looking code. Measured 2026-12-12, window q4lora4s: load, answer, scoped
# and unload all read "000 (no stderr)" while health and models read 200 on the same base, no .err travelled into the
# receipt, and the reason landed in ./POST.err in the repo root. A mis-ordered call is now NAMED, not swallowed.
# One rule, not a list. The receipt directory is "$OUT" and every gate writes "$OUT.<name>" BESIDE it, so the
# collection used to be a hand-written list of eight gate names plus a glob for the .err files -- and window
# q4lora4t6's directory (2026-12-12) held those eight bodies, six empty .err files, and NOT ONE of the numbers:
# no cold pair, no .fan.rows, no .mix.rows, no thrash/mix bodies, and not one per-book body (load:book_b and its
# family), all of which sat one level up under the same prefix. The list is gone; the glob is the receipt.
collect_receipt() {                        # $1 = the OUT prefix; the directory "$1" is the receipt
  local out=${1:-} f
  [ -d "$out" ] || return 0
  for f in "$out".*; do [ -f "$f" ] && mv -f "$f" "$out/${f#"$out".}"; done
  return 0
}
code_of() {
  case "${2:-}" in
    http://*|https://*)
      # BOTH lines to stderr: a gate reads its code off stdout, so a guard that printed its complaint to stdout handed
      # the prose back as the code -- which is the very mistake the guard exists to catch.
      echo "code_of: the second argument ('$2') is a URL, not an out-file -- the url and the out-file come first, curl's own options after them (measured: a leading '-X POST' made four gates read 000)" >&2 ;;
    *)
      # EXACTLY three digits, however curl behaved. `|| echo 000` here printed a SECOND "000" beside the one curl's
      # own -w prints when nothing answered, and window q4lora4t4's receipt read "mix-base=000000" for six dead
      # requests: a six-digit code is not a code, and it is the kind of number a reader skims past.
      local c
      c=$(curl -s -o "$2" -w '%{http_code}' "${@:3}" "$1" 2>"$2.err")
      c=$(printf '%s' "$c" | grep -E '^[0-9]{3}$' | tail -1)
      printf '%s\n' "${c:-000}" ;;
  esac
}

# MARK:verdicts-begin
# The two verdicts that need a body read, as functions, so tests/test_lora_window.py can CALL them rather than grep
# for the words they print. Measured 2026-12-12, window q4lora4t2:
#
#   load     FAIL book_a <- .../q4m32_shim: 400 {"error":{"message":"The lora adapter 'book_a' has already been
#            loaded. If you want to load the adapter in place, set 'load_inplace' to True."}}
#   answer   FAIL model=book_a, 200, said: none
#
# Both were true and both were the wrong question. The first: the book was BOOT-mounted by --lora-modules, so the
# POST's second copy arrives at a resident adapter and the engine says so in plain words -- residency, which is what
# the gate claims, answered. The second: the request DID reach the model (200, chatcmpl-884559bf4494be4d, model
# "book_a") and the model had spent its 16 tokens on the reasoning channel -- content null, finish_reason "length",
# reasoning 168 chars -- and the gate read `content` alone and called it "none". Say which channel spoke, and why.
#
lora_load_verdict() {                      # $1=code $2=body-file $3=stderr-file $4=name $5=path $6=seconds
  local code=${1:-} bf=${2:-} ef=${3:-} nm=${4:-} pa=${5:-} secs=${6:-?} body
  body=$(head -c 140 "$bf" 2>/dev/null | tr '\n\t' '  ')
  if [ "$code" = 200 ]; then
    printf 'PASS\t%s <- %s in %s s, plain text: %s\n' "$nm" "$pa" "$secs" "$body"
  elif [ "$code" = 400 ] && grep -qi 'already been loaded' "$bf" 2>/dev/null; then
    printf 'PASS\t%s was already resident when the POST arrived, in the engine\047s own words: %s -- this gate\047s claim is residency, and $LORA_MODULES mounted it at boot\n' "$nm" "$body"
  else
    local err
    err=$(head -c 160 "$ef" 2>/dev/null | tr '\n\t' '  ')
    printf 'FAIL\t%s <- %s: %s %s -- %s\n' "$nm" "$pa" "$code" "$body" "${err:-(no stderr)}"
  fi
}

answer_verdict() {                         # $1=code $2=body-file $3=name
  local code=${1:-} bf=${2:-} nm=${3:-} chan why said
  # channel FIRST and the quote LAST: IFS=<tab> read strips a LEADING tab as whitespace, so a quote in the first
  # column would be swallowed exactly when it is empty -- and empty is the case worth reporting. Measured 2026-12-12
  # against a missing body: "said: nothing -- " instead of "said: none -- no answer to read: ...".
  IFS=$'\t' read -r chan why said <<< "$("$PY" -c '
import json, sys
p, nm = sys.argv[1], sys.argv[2]
try:
    ch = json.load(open(p))["choices"][0]
    m = ch.get("message") or {}
    c = (m.get("content") or "").strip()
    r = (m.get("reasoning") or "").strip()
    quote = (c or r)[:70].replace("\n", " ").replace("\t", " ")
    chan = "content" if c else ("reasoning" if r else "neither")
    why = "content=%s, reasoning=%d chars, finish_reason=%s" % (
        "%d chars" % len(c) if c else "null", len(r), ch.get("finish_reason"))
except Exception as e:
    quote, chan, why = "", "nothing", "no answer to read: %s" % e
print(chan + "\t" + why + "\t" + quote)
' "$bf" "$nm" 2>/dev/null)"
  if [ "$code" = 200 ] && [ -n "$said" ]; then
    printf 'PASS\tmodel=%s, 200, said on %s: %s -- %s\n' "$nm" "$chan" "$said" "$why"
  else
    printf 'FAIL\tmodel=%s, %s, said: %s -- %s\n' "$nm" "$code" "${said:-none}" "$why"
  fi
}
cold_verdict() {                          # $1=code $2=cold-ms $3=warm-ms $4=name $5=reload-code
  local code=${1:-} cold=${2:-?} warm=${3:-?} nm=${4:-} rc=${5:-?}
  # A cold hit is a book that LEFT the device and came back: the weight is in the host pool (max_cpu_loras), so the
  # first request pays a host->device copy and the second does not. Measured, not assumed: this window reports the
  # pair, because the boot-mounted books' first hit is not cold and a gate that called it cold would be quoting a
  # number nothing paid for.
  if [ "$code" = 200 ]; then
    printf 'PASS\t%s cold hit %sms, warm %sms (delta %sms), reload %s -- the copy is real and the second hit skips it\n' \
      "$nm" "$cold" "$warm" "$((warm - cold))" "$rc"
  else
    # "It never answered" is a claim about the DOOR, and it is only true of 000. A 500 is an answer -- the engine
    # spoke, and said EngineDeadError -- so window q4lora4t4's book_b row, which was really "a worker was OOM-killed
    # mid-reload", has to say 500 rather than join the six-digit zeros.
    case "$code" in
      ""|000) printf 'FAIL\t%s cold hit after reload: %s (reload %s, %sms) -- nothing answered; is the arm still up?\n' \
              "$nm" "${code:-000}" "$rc" "$cold" ;;
      *)      printf 'FAIL\t%s cold hit after reload: %s (reload %s, %sms) -- the arm answered, and not with 200\n' \
              "$nm" "$code" "$rc" "$cold" ;;
    esac
  fi
}

fan_verdict() {                            # $1=rows-file $2=book-label-patterns (space-separated regexes) $3=base-label-patterns
  local f=${1:-} books=${2:-} base=${3:-?}
  # Rows are "label<TAB>code<TAB>ms", written by fire_one. The claim is not "fast": it is that a batch holding
  # SEVERAL adapters at once is answered, and what the spread cost. vllm/v1/core/sched/scheduler.py:897,941-950
  # admits at most max_loras DISTINCT adapters per step and SKIPS a request that would exceed it, so a batch wider
  # than the ceiling is legal -- the receipt has to say how wide it was and whether anything was lost.
  # Both halves are matched the same way, against the LABEL: the rows are labelled "thrash-book_a-3" and
  # "mix-base", so an exact match on the model name finds nothing and quietly reports "base rows mean 0ms (n=0)".
  [ -s "$f" ] || { printf 'FAIL\tno rows in %s -- the fan-out never ran\n' "$f"; return; }
  local n ok bsum bn wsum wn slow slowlab bh wh
  n=$(wc -l < "$f"); ok=$(awk -F'\t' '$2==200' "$f" | wc -l)
  IFS=$'\t' read -r bsum bn <<< "$(awk -F'\t' -v b="$books" 'BEGIN{n=split(b,w," ")} {for(i=1;i<=n;i++) if ($1 ~ w[i]) {s+=$3; c++}} END{printf "%d\t%d", s+0, c+0}' "$f")"
  IFS=$'\t' read -r wsum wn <<< "$(awk -F'\t' -v b="$base" 'BEGIN{n=split(b,w," ")} {for(i=1;i<=n;i++) if ($1 ~ w[i]) {s+=$3; c++}} END{printf "%d\t%d", s+0, c+0}' "$f")"
  IFS=$'\t' read -r slow slowlab <<< "$(awk -F'\t' 'BEGIN{m=-1} $3>m{m=$3; l=$1} END{printf "%d\t%s", m, l}' "$f")"
  # An EMPTY HALF IS NAMED, not averaged. `bsum/bn ? : 0` printed "base rows mean 0ms (n=0)" for the thrash batch,
  # whose six rows are all books -- a mean of a set with nothing in it, next to a PASS (measured window q4lora4t6,
  # 2026-12-12: "book rows mean 19461ms (n=6), base rows mean 0ms (n=0)"). Zero is a measurement; the absence of
  # rows matching a pattern is a gap, and a gap says which pattern found nothing.
  bh=$([ "$bn" != 0 ] && printf 'mean %sms (n=%s)' "$((bsum / bn))" "$bn" || printf 'no row matched [%s] of the %s' "$books" "$n")
  wh=$([ "$wn" != 0 ] && printf 'mean %sms (n=%s)' "$((wsum / wn))" "$wn" || printf 'no row matched [%s] of the %s' "$base" "$n")
  if [ "$ok" = "$n" ]; then
    printf 'PASS\t%s requests, %s answered; book rows %s, base rows %s; slowest %sms (%s)\n' \
      "$n" "$ok" "$bh" "$wh" "$slow" "$slowlab"
  else
    printf 'FAIL\t%s requests, only %s answered: %s -- a batch wider than --max-loras lost requests it should have run\n' \
      "$n" "$ok" "$(awk -F'\t' '$2!=200{printf "%s=%s ", $1, $2}' "$f")"
  fi
}

fire_one() {                               # $1=label $2=base-url $3=code-cmd $4=rows-file $5=out-prefix $6=json-body
  local lab=$1 url=$2 pre=$3 f=$4 op=$5 body=$6 t0 t1 code
  t0=$(date +%s%3N)
  # --max-time: a row with no deadline can hold the wait() in the fan block as long as a slow one does, and the
  # gate reads the wait. ${MAXTIME:-120} seconds, named in the header's knobs.
  code=$("$pre" "$url/v1/chat/completions" "$op.out.$lab" --max-time "${MAXTIME:-120}" -X POST -H 'Content-Type: application/json' -d "$body")
  t1=$(date +%s%3N)
  printf '%s\t%s\t%s\n' "$lab" "$code" "$((t1 - t0))" >> "$f"
}
# MARK:verdicts-end
# arm_holders <gpu-list> -> "pid process gpuN vram_bytes" per line, from 'rocm-smi --showpids'; empty when nothing
# holds a card, and the literal __no_tool__ when the box has no rocm-smi to ask. Measured column order (this box,
# production up, 2026-12-12): PID, PROCESS NAME, GPU(s), VRAM USED, SDMA USED, CU OCCUPANCY, tab-separated, so a row
# is $1..$4 and the header line's $1 is "PID" (not digits, hence skipped). A row may carry a list in $3, and rows
# with zero VRAM are the engine and its helpers -- they are the arm's too, and they are killed too.
arm_holders() {
  command -v rocm-smi >/dev/null 2>&1 || { echo "__no_tool__"; return; }
  timeout 15 rocm-smi --showpids 2>/dev/null | awk -v want=",${1:-}," '
    $1 ~ /^[0-9]+$/ && NF >= 4 {
      if (want == ",,") { print $1, $2, "gpu" $3, $4; next }
      n = split($3, g, ",")
      for (j = 1; j <= n; j++) if (index(want, "," g[j] ",") > 0) { print $1, $2, "gpu" g[j], $4; break }
    }'
}
# The order is the story the receipt tells: the engine is alive, it names the books, the launch wrote them down,
# the books are RESIDENT (asked before anything unloads them), then each book is POSTed, answered, scoped and
# unloaded. Measured 2026-12-12, window q4lora4t2: `adapters` sat after `unload` and reported "0 of 2 resident",
# which was true of the moment it was asked and false of the claim a reader takes from it.
GATE_LIST="health models recipe adapters load answer scoped thrash mixed unload cold check idle_cost"

if [ "$DRY" = 1 ]; then
  for g in $GATE_LIST; do gate "$g" SKIP "DRY: '$g' runs against the boot printed above"; done
  gate release SKIP "DRY: nothing was booted, so no card needed releasing"
  gate pages SKIP "DRY: nothing was restored, so no Monitor was left holding a recipe file"
elif [ "$STOP_ACK" != 1 ]; then
  for g in $GATE_LIST; do gate "$g" SKIP "pre-flight only: production was not stopped, so nothing was booted"; done
  gate release SKIP "pre-flight only: the arm was never booted"
  gate pages SKIP "pre-flight only: production was never stopped, so nothing was left for it to describe"
elif [ "$T_UP" = 0 ]; then
  for g in $GATE_LIST; do gate "$g" FAIL "${BOOT_WHY:-the engine never answered} on :$PORT ($LOG)"; done
  gate release SKIP "the arm never answered, so there is nothing of its left to release ($LOG)"
  gate pages SKIP "the arm never answered, and production was never restored: nothing of the Monitor's to read"
else
  code=$(code_of "$BASE/health" "$OUT.health")
  [ "$code" = 200 ] && gate health PASS "/health $code" || gate health FAIL "/health $code"

  code=$(code_of "$BASE/v1/models" "$OUT.models")
  ids=$("$PY" -c "import json,sys;print(','.join(m.get('id','') for m in json.load(open('$OUT.models')).get('data',[])))" 2>/dev/null)
  if [ "$code" = 200 ] && printf '%s' "$ids" | grep -q "$SERVED_NAME"; then
    gate models PASS "200, ids: $ids"
  else
    gate models FAIL "$code, ids: ${ids:-none}"
  fi

  # The recipe the LAUNCH wrote, not the plan this script printed.
  if [ -f "$META" ]; then
    lora_block=$("$PY" -c "import json;print(json.dumps(json.load(open('$META')).get('lora')))" 2>/dev/null)
    gate recipe PASS "lora block: ${lora_block:-none}"
  else
    gate recipe FAIL "no $META -- the launch wrote no recipe file, so nothing can say what booted"
  fi

  # Which adapters the gates address was settled in the pre-flight (pick_adapter), so a DRY receipt already names
  # them; PATH_IN_SEEN is what the gates were really aimed at, not what was planned.
  if [ "$LORA_FLAG" = 0 ]; then
    gate load SKIP "contrast arm (LORA_FLAG=0): nothing is asked to load, and the line was proved flagless"
    gate answer SKIP "contrast arm: the prompt below runs against the base serve, not an adapter"
    gate scoped SKIP "contrast arm: nothing was loaded, so nothing can be scoped"
    gate unload SKIP "contrast arm: nothing was loaded"
    gate adapters SKIP "contrast arm: no adapters were mounted, so none can be resident"
    gate thrash SKIP "contrast arm: nothing was mounted, so nothing competes for a slot"
    gate mixed SKIP "contrast arm: nothing was mounted, so the batch is base all the way down"
    gate cold SKIP "contrast arm: nothing was mounted, so nothing can be cold"
  else
    # Resident, asked of the engine, BEFORE the unloads below: the names the boot line mounted are what the serve
    # carries at this moment. Two different claims -- "the POST answered" and "a request naming this book now works"
    # -- and the second one is only true while nothing has unloaded it.
    res_ok=0; res_list=""
    for nm in "${LM_NAMES[@]}"; do
      "$PY" bench/served_model.py --url "$BASE" --want "$nm" >/dev/null 2>&1 && res_list="$res_list $nm" || res_list="$res_list !($nm)"
    done
    for nm in "${LM_NAMES[@]}"; do printf '%s' "$res_list" | grep -q " $nm" && res_ok=$((res_ok + 1)); done
    [ "$res_ok" = "${#LM_NAMES[@]}" ] \
      && gate adapters PASS "${#LM_NAMES[@]} of ${#LM_NAMES[@]} named on $BASE/v1/models:$res_list" \
      || gate adapters FAIL "${res_ok} of ${#LM_NAMES[@]} resident:$res_list (see bench/served_model.py --want)"

    # One adapter per row, one implementation for all of them: the first keeps the bare gate names, the rest are
    # suffixed, so a receipt with three books reads as three books rather than as one book three times.
    for i in "${!LM_NAMES[@]}"; do
      nm=${LM_NAMES[$i]}; pa=${LM_PATHS[$i]}
      tag=""; [ "$i" != 0 ] && tag=":$nm"
      t0=$(date +%s)
      code=$(code_of "$BASE/v1/load_lora_adapter" "$OUT.load$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"lora_name\": \"$nm\", \"lora_path\": \"$pa\"}")
      t1=$(date +%s)
      IFS=$'\t' read -r st det <<< "$(lora_load_verdict "$code" "$OUT.load$tag" "$OUT.load$tag.err" "$nm" "$pa" "$((t1 - t0))")"
      gate "load$tag" "$st" "$det"

      code=$(code_of "$BASE/v1/chat/completions" "$OUT.answer$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"model\": \"$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 16}")
      IFS=$'\t' read -r st det <<< "$(answer_verdict "$code" "$OUT.answer$tag" "$nm")"
      gate "answer$tag" "$st" "$det"

      code=$(code_of "$BASE/v1/chat/completions" "$OUT.scoped$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME:$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}")
      [ "$code" = 404 ] && gate "scoped$tag" PASS "base:$nm -> 404, as the eval harness needs" \
        || gate "scoped$tag" FAIL "base:$nm -> $code (it must be 404: an adapter reachable as base:name is not scoped)"
    done

    # WIDER THAN THE CEILING. --max-loras is how many DISTINCT adapters one step admits, and the scheduler SKIPS a
    # request that would exceed it (vllm/v1/core/sched/scheduler.py:897,941-950) -- so the interesting batch is one
    # wider than the ceiling, fired at once, and the question is whether anything was lost rather than how fast it was.
    # MARK:fan-begin
    if [ "${#LM_NAMES[@]}" -gt 1 ]; then
      # FAN_PIDS, not a bare `wait`. This window has one long-lived child of its own -- the arm it launched
      # (`env "${BOOT_ENV[@]}" setsid bash serve/native.sh &`, kept for the death check) -- and a bare wait() waits
      # for ALL children. Measured 2026-12-12, window q4lora4t5: every thrash curl had finished, .fan.rows held its
      # rows at 21:04, and the window sat in do_wait until it was killed at 21:45 with production down and the mixed
      # batch never fired. So the fan's own pids are collected, and --max-time bounds each row besides.
      FAN_PIDS=""
      FAN=$OUT.fan; : > "$FAN.rows"
      k=0
      while [ "$k" -lt "${THRASH_N:-6}" ]; do
        nm=${LM_NAMES[$((k % ${#LM_NAMES[@]}))]}
        fire_one "thrash-$nm-$k" "$BASE" code_of "$FAN.rows" "$OUT.thrash" \
          "{\"model\": \"$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}" &
        FAN_PIDS="$FAN_PIDS $!"
        k=$((k + 1))
      done
      wait $FAN_PIDS
      IFS=$'\t' read -r st det <<< "$(fan_verdict "$FAN.rows" "$(printf '%s ' "${LM_NAMES[@]}")" "$SERVED_NAME")"
      gate thrash "$st" "$det -- ${THRASH_N:-6} concurrent rows over ${LORAS:-2} resident slots, one row per request"

      # MIXED, THE SHAPE A SERVING LINE ACTUALLY HAS: half the batch on books, half on the base, at the same moment.
      FAN_PIDS=""                                                  # reset: the second batch waits on its own pids
      FAN=$OUT.mix; : > "$FAN.rows"
      k=0
      while [ "$k" -lt "${MIX_N:-6}" ]; do
        if [ $((k % 2)) -eq 0 ]; then
          nm=${LM_NAMES[$(( (k / 2) % ${#LM_NAMES[@]} ))]}
          fire_one "mix-$nm" "$BASE" code_of "$FAN.rows" "$OUT.mix" \
            "{\"model\": \"$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}" &
          FAN_PIDS="$FAN_PIDS $!"
        else
          fire_one "mix-base" "$BASE" code_of "$FAN.rows" "$OUT.mix" \
            "{\"model\": \"$SERVED_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}" &
          FAN_PIDS="$FAN_PIDS $!"
        fi
        k=$((k + 1))
      done
      wait $FAN_PIDS
      IFS=$'\t' read -r st det <<< "$(fan_verdict "$FAN.rows" "$(printf '%s ' "${LM_NAMES[@]}")" "mix-base")"
      gate mixed "$st" "$det -- ${MIX_N:-6} rows, half on books and half on the base, fired together"
    else
      gate thrash SKIP "one book cannot thrash anything: ${LORAS:-2} slots and one adapter"
      gate mixed SKIP "one book and the base is the pair the `answer` gate already measured"
    fi
    # MARK:fan-end

    # THE DESTRUCTIVE HALF, last: unload and then the cold hit, which is a reload. It goes after the fan-outs
    # because a reload is what killed this arm -- window q4lora4t4, 2026-12-12: book_a's cold pair measured
    # 211ms cold / 122ms warm, then book_b's reload put the host at meminfoShmem=76G avail=0G (the witness, the second
    # highest reading of any TP4 boot) and VllmWorker-1 died at 20:30:18 with exit code -9, so thrash and mixed read
    # six requests, none answered. A gate order that asks the wide batch AFTER the reload spends the measurement on
    # the arm's corpse; the order is now the order the receipts read in.
    for i in "${!LM_NAMES[@]}"; do
      nm=${LM_NAMES[$i]}; pa=${LM_PATHS[$i]}
      tag=""; [ "$i" != 0 ] && tag=":$nm"

      code=$(code_of "$BASE/v1/unload_lora_adapter" "$OUT.unload$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"lora_name\": \"$nm\"}")
      [ "$code" = 200 ] && gate "unload$tag" PASS "$nm: 200 $(head -c 80 "$OUT.unload$tag" 2>/dev/null | tr '\n' ' ')" \
        || gate "unload$tag" FAIL "$nm: $code"

      # THE COLD HIT, asked after the unload above: the book has left the device, the host pool still holds it, so
      # this reload + first request is the copy the scheduler pays, and the second request is the same request
      # without it. Asking the FIRST hit of a boot-mounted book would be asking about a book that never left.
      code=$(code_of "$BASE/v1/load_lora_adapter" "$OUT.cold$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"lora_name\": \"$nm\", \"lora_path\": \"$pa\"}")
      rcode=$code
      c0=$(date +%s%3N)
      code=$(code_of "$BASE/v1/chat/completions" "$OUT.coldhit$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"model\": \"$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}")
      c1=$(date +%s%3N)
      code=$(code_of "$BASE/v1/chat/completions" "$OUT.warmhit$tag" -X POST -H 'Content-Type: application/json' \
             -d "{\"model\": \"$nm\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 8}")
      c2=$(date +%s%3N)
      IFS=$'\t' read -r st det <<< "$(cold_verdict "$code" "$((c1 - c0))" "$((c2 - c1))" "$nm" "$rcode")"
      gate "cold$tag" "$st" "$det"
    done
  fi

  # The arm's own door, if it has one. tools/recipe-check.py asks <url>/api/status, which is the Monitor's endpoint:
  # an arm booted WEBUI=off answers 404 there and the gate reported that as "no status ... rc=2", reading a missing
  # page as a wrong recipe. NA is the honest third state.
  #
  # rc=1 is NOT a failure of the arm. recipe-check asks "is this the PRODUCTION recipe?", and an arm that booted with
  # --enable-lora is meant to answer no. Measured 2026-12-12, window q4lora4s: seven flags and two knobs differed, and
  # every one of them was a knob this window set (--enable-lora, --fully-sharded-loras, --lora-modules,
  # --max-cpu-loras, --max-lora-rank, --max-loras, --max-model-len). The gate counted them instead of reading the last
  # line -- which happened to be the exposure note, "the engine on :8180 no answer", a sentence about PRODUCTION that
  # was down for the window, and it travelled into the receipt as the reason. A deviation nobody set is the FAIL.
  code=$(code_of "$BASE/api/status" "$OUT.status")
  rcc=0; "$PY" tools/recipe-check.py "$BASE" >"$OUT.rc" 2>&1 || rcc=$?
  # MARK:check-begin
  own_keys=" --enable-lora --fully-sharded-loras --lora-modules --max-cpu-loras --max-lora-rank --max-loras \
            --max-model-len max_model_len enable_lora fully_sharded boot_modules port gpus tp maxlen served_name \
            model served-model-name exposure env "     # a trailing space too: the match is *" $k ", not *" $k"
  # A deviation is a line recipe-check prints WITH the marker ", the live " (tools/recipe-check.py:522,529,536), and
  # the key's SHAPE is not the test: the exposure note underneath is "  WARN: 0.0.0.0:8080 is on a LAN address ...".
  # Measured 2026-12-12, window q4lora4t2: the shape-based read took WARN for a knob nobody set, and the gate FAILed
  # on a sentence about the door. Filters on the marker, then on the knobs.
  if [ "$code" != 200 ]; then
    gate check NA "$code from $BASE/api/status -- this arm has no pages behind it (WEBUI=$ARM_WEBUI), so there is no recipe for it to deviate from"
  elif [ "$rcc" = 0 ]; then
    gate check PASS "tools/recipe-check.py rc=0 on the arm's own /api/status (WEBUI=$ARM_WEBUI)"
  else
    nown=0; foreign=0; fkeys=""
    while read -r line; do
      k=${line#"  "}; k=${k%%:*}; nown=$((nown + 1))
      case "$own_keys" in *" $k "*) : ;; *) foreign=$((foreign + 1)); fkeys="$fkeys $k";; esac
    done < <(grep -E '^  [A-Za-z0-9_.:-]+: .*the live ' "$OUT.rc" 2>/dev/null)
    if [ "$foreign" = 0 ] && [ "$nown" -gt 0 ]; then
      gate check PASS "rc=$rcc: $nown deviation(s), every one a knob this window set (or a fact about the production it stopped) -- the arm is not production's recipe, which is the point ($OUT.rc)"
    else
      gate check FAIL "rc=$rcc: $foreign deviation(s) that are NOT this window's knobs:$fkeys ($nown read, $OUT.rc)"
    fi
  fi
  # MARK:check-end

  if [ "$LORA_FLAG" = 0 ]; then
    code=$(code_of "$BASE/v1/chat/completions" "$OUT.answer" -X POST -H 'Content-Type: application/json' \
           -d "{\"model\": \"$SERVED_NAME\", \"messages\": [{\"role\": \"user\", \"content\": \"$PROMPT\"}], \"max_tokens\": 16}")
    [ "$code" = 200 ] && gate answer PASS "the contrast arm answers on $SERVED_NAME: $code" \
      || gate answer FAIL "the contrast arm's own serve answered $code"
  fi

  if [ "$PROBE" = 1 ]; then
    say "idle_cost" "bench/probe32.sh against THIS arm on :$PORT, not against the door"
    # R9K_URL is what bench/bench.py reads (it was hardcoded to the door, which during this window fronts a stopped
    # engine). And the receipt is counted, not trusted: probe32.sh's own waves swallow a failure -- `cat "$OUT"` is
    # its last command, so a probe that reached no model at all still exits 0, and `gate idle_cost PASS` would then
    # report a measurement of nothing. Eight waves are what the script runs: 3x@32x300, 2x@32x1200, 3x@16x300.
    R9K_URL="$BASE" PROBE_OUT="$OUT.probe32.txt" bash bench/probe32.sh >/dev/null 2>&1
    waves=$(grep -c 'agg .* tok/s' "$OUT.probe32.txt" 2>/dev/null || true); waves=${waves:-0}
    if [ "$waves" -ge 8 ]; then
      gate idle_cost PASS "$waves waves on :$PORT; best $(awk '/agg/{for(i=1;i<=NF;i++)if($i=="agg")print $(i+1)}' "$OUT.probe32.txt" | sort -g | tail -1) tok/s aggregate"
    else
      gate idle_cost FAIL "$waves of 8 waves produced a number ($OUT.probe32.txt) -- the probe never reached this arm"
    fi
  else
    gate idle_cost SKIP "PROBE=0; the price of --enable-lora when idle is unmeasured"
  fi
  collect_receipt "$OUT"
fi

# ---------------------------------------------------------------------------------------------------- the restore
if [ "$DRY" = 1 ]; then
  say "restore" "eval env \$RESTORE_UNSET bash setup.sh --launch native  (the recorded path, in the box's own environment: it recomputes the MM_*/PREFIX_CACHE set, starts the launch in tmux, waits for /health and brings the door up)"
elif [ "$KEEP" = 1 ]; then
  say "restore" "KEEP=1: the test engine stays on :$PORT and production stays down"
elif [ "$STOP_ACK" = 1 ]; then
  # RELEASE THE ARM BEFORE THE RESTORE, and name what was found. Production cannot come up on cards the arm still
  # holds, and "000" / "rc=2" is a symptom rather than a receipt: the 08:01 window said neither which card, which pid
  # nor which port, and production came back by hand (kill 2495706, setsid setup.sh, tmux at 08:47:43).
  holders=$(arm_holders "$GPUS")
  if [ "$holders" = "__no_tool__" ]; then
    gate release SKIP "no rocm-smi on this box: the holders of gpu$GPUS are unknown, so the group kill below is all there is"
  elif [ -z "$holders" ]; then
    gate release PASS "no KFD process named by 'rocm-smi --showpids' on gpu$GPUS -- the arm died or never booted"
  else
    say "release" "gpu$GPUS is held by: $(printf '%s' "$holders" | tr '\n' ';')"
    [ -n "${PID:-}" ] && kill -TERM -- "-$PID" 2>/dev/null      # setsid made the launcher its own group leader
    for p in $(printf '%s' "$holders" | awk '{print $1}'); do kill "$p" 2>/dev/null; done
    for _ in $(seq 12); do [ -z "$(arm_holders "$GPUS")" ] && break; sleep 5; done
    left=$(arm_holders "$GPUS")
    if [ -n "$left" ]; then
      say "release" "still holding after TERM: $(printf '%s' "$left" | tr '\n' ';') -- KILL"
      for p in $(printf '%s' "$left" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
      for _ in $(seq 6); do [ -z "$(arm_holders "$GPUS")" ] && break; sleep 5; done
      left=$(arm_holders "$GPUS")
    fi
    [ -z "$left" ] && gate release PASS "gpu$GPUS free (were: $(printf '%s' "$holders" | tr '\n' ';'))" \
      || gate release FAIL "gpu$GPUS still held by $(printf '%s' "$left" | tr '\n' ';') after TERM and KILL"
  fi
  say "restore" "eval env \$RESTORE_UNSET bash setup.sh --launch native (the arm's R9K_*/LORA_*/PORT/LORA_*/META unset, and the tmux server's copies of them cleared, so the file's facts answer -- the arm's must not travel)"
  for n in $RESTORE_NAMES; do
    tmux set-environment -gu "$n" >/dev/null 2>&1        # the SERVER's copy: one -u per call, `-gu A -gu B` errors
    tmux set-environment -u "$n" >/dev/null 2>&1
  done
  eval env $RESTORE_UNSET bash setup.sh --launch native >"$OUT.restore.txt" 2>&1 || echo "    (setup.sh exited nonzero; the file above is the record)"
  for _ in $(seq 180); do curl -sf http://127.0.0.1:8180/v1/models >/dev/null 2>&1 && break; sleep 5; done
  code=$(curl -s -o "$OUT.rhealth" -w '%{http_code}' http://127.0.0.1:8180/health)
  [ "$code" = 200 ] && gate restore PASS "/health $code" || gate restore FAIL "/health $code (gpu$GPUS holders: $(printf '%s' "$(arm_holders "$GPUS")" | tr '\n' ';'))"
  if "$PY" tools/recipe-check.py "http://127.0.0.1:8180" >/dev/null 2>&1; then
    gate restore_check PASS "recipe-check rc=0 on the restored production (the engine's own port: through the door the payload is the Monitor's, whose two exports read as deviations)"
  else
    gate restore_check FAIL "recipe-check rc=$?"
  fi

  # MARK:pages-begin
  # (tests/test_lora_window.py TheMonitorGate runs this block against a stubbed Monitor, so the marker's own line
  # stays bare: the test splits after the marker and the rest of the line is then NOT a comment.)
  # What the RESTORED MONITOR reads, named off the process that reads it. restore_check asks the ENGINE's page, which
  # can be exactly right while the page a client actually sees describes the arm -- measured 2026-12-12, window
  # q4lora4s: production came up healthy, its engine said maxlen 262144 with no LoRA, and the Monitor behind the door
  # said maxlen 32768, enable_lora true, boot_modules [book_a], because serve/webui.sh takes `-n "$META" &&
  # ARGS+=(--meta "$META")` verbatim and META travelled through the tmux server's environment. This gate reads the
  # argv, so it names the FILE rather than a symptom, and it says which launch that file would describe.
  MON_PORT=${MON_PORT:-$( { . "$ROOT/serve/lib/ports.sh"; r9k_port MONITOR; } 2>/dev/null)}
  MON_PORT=${MON_PORT:-8181}
  mpid=$(pgrep -f "webui[.]py --port $MON_PORT" 2>/dev/null | head -1)
  if [ -z "$mpid" ]; then
    gate pages NA "no Monitor sidecar on :$MON_PORT to read -- nothing claims production's recipe either way"
  else
    mfile=$("$PY" -c "import sys;a=open('/proc/$mpid/cmdline','rb').read().decode('utf-8','replace').split('\0');
print(a[a.index('--meta')+1] if '--meta' in a and a.index('--meta')+1<len(a) else '')" 2>/dev/null)
    if [ "$mfile" = "$PROD_META" ]; then
      gate pages PASS "the Monitor on :$MON_PORT (pid $mpid) reads $mfile -- production's own recipe file"
    else
      gate pages FAIL "the Monitor on :$MON_PORT (pid $mpid) reads '${mfile:-<no --meta>}', not $PROD_META -- its door would describe whatever that file records"
    fi
    pcode=$(code_of "http://127.0.0.1:$MON_PORT/api/status" "$OUT.pages")
    pmaxlen=$("$PY" -c "import json;print((json.load(open('$OUT.pages')).get('meta') or {}).get('maxlen',''))" 2>/dev/null)
    wmaxlen=$("$PY" -c "import json;d=json.load(open('$PROD_META'));print(d.get('maxlen',''))" 2>/dev/null)
    if [ "$pcode" = 200 ] && [ -n "$wmaxlen" ] && [ "$pmaxlen" = "$wmaxlen" ]; then
      gate pages_body PASS "$MON_PORT says maxlen=$pmaxlen, and $PROD_META's own record says the same"
    elif [ "$pcode" != 200 ]; then
      gate pages_body NA "$pcode from http://127.0.0.1:$MON_PORT/api/status -- the payload could not be read, so the claim rests on the argv alone"
    else
      gate pages_body FAIL "$MON_PORT says maxlen='${pmaxlen:-none}', $PROD_META says '$wmaxlen' -- the page and its own recipe file disagree"
    fi
  fi
  # MARK:pages-end
  T_END=$(date +%s)
  say "clock" "production down $((T_END - T_DOWN)) s (pre-flight $((T_DOWN - T_START)) s + window $((T_END - T_DOWN)) s)"
else
  say "restore" "nothing was stopped, so nothing is restored"
fi

# ---------------------------------------------------------------------------------------------------- the receipt
"$PY" - "$IDX" "$GATES_FILE" "$LABEL" "$TS" "$OUT" "$LOG" "$META" "$T_START" "${T_DOWN:-}" "${T_UP:-0}" \
       "${T_END:-}" "$PORT" "$TP" "$GPUS" "$CTX" "$SERVED_NAME" "$ADAPTER" "$LORA_MODULES" "$PROBE" "$KEEP" "$DRY" \
       "$LORA_FLAG" "$LORA_MOUNT" "$PATH_IN_SEEN" "$PROD_META" "$META" \
       "$LORAS" "$LORARANK" "$LORACPU" "$LORASHARD" <<'PY'
import json, os, sys, time
(idx, gates, label, ts, out, log, meta, t0, tdown, tup, tend,
 port, tp, gpus, ctx, served, adapter, modules, probe, keep, dry, lora_flag, lora_mount, adapter_seen,
 prod_meta, arm_meta, lorasi, lorarank, loracpu, lorashard) = sys.argv[1:]
def shape(path):
    """The launch's own record: gpus/tp/maxlen/nseq/nbt, or the fact that there is no record."""
    try:
        d = json.load(open(os.path.expanduser(path)))
    except Exception as e:
        return "UNREADABLE (%s: %s)" % (path, type(e).__name__)
    return "TP%s gpus=%s max-len %s nseq %s nbt %s" % (d.get("tp"), d.get("gpus"), d.get("maxlen"),
                                                       d.get("nseq"), d.get("nbt"))

rows = []
for line in open(gates):
    n, s, d = (line.rstrip("\n").split("\t") + ["", "", ""])[:3]
    rows.append({"gate": n, "status": s, "detail": d})
bad = [r for r in rows if r["status"] == "FAIL"]
na = [r for r in rows if r["status"] == "NA"]# The book budget, as three numbers rather than one: slots on the card, ranks each, host slots. The rank is charged
# per adapter (measured: (1,32) = 4.22 GiB against production's 7.85 GiB baseline, (2,64) = 16.86, ratio 4.00), and
# vllm/config/lora.py:121-126 refuses a host pool below the card slots -- both facts a reader needs to read the
# receipt's gates against the shape that produced them.
lora = {"slots": int(lorasi), "rank": int(lorarank), "cpu_slots": int(loracpu),
          "fully_sharded": lorashard == "1",
          "units": int(lorasi) * int(lorarank),
          "refuses_if": "max_cpu_loras < max_loras (vllm/config/lora.py:121-126)"}
rec = {
 "label": label, "at": int(time.time()), "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "lora-window",
 "knobs": {"port": int(port), "tp": int(tp), "gpus": gpus, "ctx": ctx, "served_name": served,
           "adapter": adapter or None, "lora_modules": modules or None, "probe": probe == "1",
           "keep": keep == "1", "dry": dry == "1", "stop_ack_required": True,
           "lora_flag": lora_flag == "1", "lora_mount": lora_mount == "1", "adapter_gates_were_for": adapter_seen,
           "lora": lora},
 "clock": {"pre_flight_s": (int(tdown) - int(t0)) if tdown else None,
           "boot_s": (int(tup) - int(tdown)) if (tup != "0" and tdown) else None,
           "down_total_s": (int(tend) - int(tdown)) if (tend and tdown) else None},
 # Every R9K_* the window saw, because two receipts whose MoE quantisation differs would otherwise read as the
 # same experiment: R9K_FP8_MOE_TO_MXFP4=1 installs R9700Mxfp4Experts, which does not carry LoRAExpertsMixin, and
 # the wheel's modular_kernel.py:591 fails closed on it ("kernel does not support LoRA") -- measured 2026-12-12.
 "r9k_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("R9K_")},
 "gates": rows, "failed": len(bad), "passed": len([r for r in rows if r["status"] == "PASS"]),
 # What is actually in the receipt directory, counted rather than asserted: a gate can PASS and its body can be
 # missing, and this is the count that tells the two apart.
 "receipt_files": (sorted(os.listdir(out)) if os.path.isdir(out) else []),
 "skipped": len([r for r in rows if r["status"] == "SKIP"]), "not_applicable": len(na),
 "not_applicable_which": [r["gate"] for r in na],
 "witness": {"boot_log": log, "meta": meta, "dir": out,
             # Both shapes are READ, from the records the two launches wrote, because a number typed into this file
             # is a number nobody rechecked: the first draft hardcoded "nseq 32 ... nseq 8" and the arm actually
             # booted --max-num-seqs 16. What the launcher wrote is what ran.
             "production_shape": shape(prod_meta), "arm_shape": shape(arm_meta),
             "not_comparable": "any throughput taken on the arm is this arm's: fewer ranks, a shorter context, a "
                               "smaller batch budget than production. Only the two arms of THIS window share a shape."},
}
if dry == "1":
    print("--- what index.json would contain ---")
    print(json.dumps(rec, indent=2))
else:
    os.makedirs(out, exist_ok=True)
    with open(idx, "w") as f:
        json.dump(rec, f, indent=2)
print(f"  receipt       {idx}" if dry == "1" else f"  receipts      {out} (index.json)")
PY
[ "$DRY" = 1 ] && { rm -f "$IDX"; echo; echo "DRY: nothing was touched. STOP_ACK=1 to run it for real."; exit 0; }
echo
if [ "$BAD" != 0 ]; then
  echo "  $BAD gate(s) FAILED. The receipt says which; the boot log is $LOG."
  exit 4
fi
echo "  every gate passed."