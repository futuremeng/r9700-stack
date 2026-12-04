#!/bin/bash
# Byte-parity gate for knobs that CLAIM not to move the numbers.
#
# WHAT THIS PROVES: on this box, on N fixed greedy probes at concurrency 1, a candidate arm emits the SAME BYTES
# as the reference arm. That is pass/fail, not a p-value. It exists for the knobs whose own text says "operands
# bit-identical" (R9K_FP8_QA, R9K_HC_FP8_DECODE and friends -- see the round-3 trio in
# notes/tested-and-rejected.md for what happened when that claim was only checked statistically: the paired eval
# saw 31.5% identical output and a ~0.5-point cost that the accuracy column hid), so the claim is checked by a
# machine instead of by the changelog's honesty. Statistics on top of the scatter eval.py's header cites (six
# gsm8k runs, 95.6-97.4%, the stack not being reproducible at conc > 1) blur a change that flips one token in
# three hundred; this does not, at conc 1 -- where eval.py selftest says the floor should read 100%.
#
# WHAT THIS DOES NOT PROVE, in order of how often people assume it:
#   * losslessness IN GENERAL. N probes x MAXTOK is a sensitivity BUDGET, not a proof. A knob that perturbs
#     only long chain-of-thought passes here and fails `EVAL_THINK=1 bench/eval.py run/compare` -- the round-3
#     trio is exactly that shape. Byte equality on short greedy probes is the WEAKEST evidence of safety
#     (eval.py's ask() docstring says the same thing about short answers); the two tools gate different things.
#   * spec-vs-eager equality. The drafted and the target path legitimately differ where a row count changes a
#     kernel choice -- the drafter runs one row per request, so conc 8 is M=8 in the router's row arithmetic
#     (CHANGELOG, 2026-11-08, "the device names a kernel"). Both arms here run the SAME spec config; this
#     compares across arms, never across paths.
#   * anything at conc > 1. Batch composition changes GEMM shapes and reduction order, which is the scatter
#     eval.py selftest quantifies; run that for the floor, this for the gate.
#   * knobs with a KNOWN numeric delta do not belong behind this gate at all -- it would only re-discover what
#     the ledger already says. Check notes/tested-and-rejected.md before adding a row here.
#
# usage: bench/parity.sh "base:" "qa_off:R9K_FP8_QA=0" "hc_off:R9K_HC_FP8_DECODE=0"
#   Each config is "label:VAR=val VAR=val" -- env passed to the launcher, exactly like bench/ab.sh. Labels
#   must be unique: every verdict is keyed by (label, rep) in the jsonl, and a repeated label would quietly
#   compare the wrong rows. The FIRST config is the reference and is run TWICE, on two fresh launches: if the
#   stack does not reproduce ITSELF,
#   every arm-vs-reference verdict below is noise, so the script says so and stops (exit 2). That control
#   follows eval.py selftest and the control-arm rule the radiance branch's tierident.sh writes down: a run
#   that cannot repeat itself invalidates every comparison downstream, in that order.
#
# knobs:
#   PARITY_LAUNCH=<script>   launcher restarted per arm (default: serve/serve.sh)
#   NATIVE=1                 the launcher has no docker container: readiness skips the container liveness check.
#                            For the native box set PARITY_GATE='bash bench/gate.sh' -- the STOP plus the memory
#                            gate; notes/load-oom-svm-wedge.md is why that gate is not cosmetic.
#   PARITY_GATE=<cmd>        run before every launch. On the native box this is bench/gate.sh: it performs the
#                            verified STOP itself, then the memory gate (that is where "after the stop" comes
#                            from). The docker launcher stops its own container inside the launch and needs no gate.
#   PARITY_MODEL=<name>      model name to post. Unset, the serve is ASKED -- bench/served_model.py's rule: no
#                            bench names a model in its own source. (The launcher's MODEL= knob is a checkpoint
#                            PATH and is deliberately stripped from the lookup.)
#   WAIT_ITERS=120           x 10 s of patience for /v1/models
#   ASK_TIMEOUT=300          seconds before one completion request is given up on; a wedged serve must not
#                            hang the gate forever (notes/load-oom-svm-wedge.md is the shape of that wedge)
#   MAXTOK=256               completion budget per probe; raising it multiplies sensitivity and cost together
#
# Output: bench/results/parity-<stamp>.jsonl, the completion texts under the same stem and the raw responses
# beside them, so a mismatch diffs in place instead of being re-run. Exit: 0 identical everywhere / 1 a
# difference / 2 the control arm did not reproduce / 3 a launch, readiness or request failure (a dead server
# is never scored as a wrong answer -- eval.py check(), 2026-09-22).
HERE=$(dirname "$(realpath "$0")")
LAUNCH=${PARITY_LAUNCH:-$HERE/../serve/serve.sh}
BASE=${BASE:-http://localhost:8080}
MAXTOK=${MAXTOK:-256}
CFGS=("$@"); [ ${#CFGS[@]} -ge 1 ] || { sed -n '/^# usage:/,/^# knobs:/p' "$0"; exit 1; }
case "$MAXTOK" in ''|*[!0-9]*) echo "MAXTOK must be a plain number, got: $MAXTOK" >&2; exit 1;; esac
seen=""
for c in "${CFGS[@]}"; do l=${c%%:*}
  [ -n "$l" ] || { echo "config '$c' has an empty label" >&2; exit 1; }
  case " $seen " in *" $l "*) echo "duplicate label '$l': the verdicts are keyed by it -- every arm must have its own" >&2; exit 1;; esac
  seen="$seen $l"
done
STAMP=$(date +%Y%m%d-%H%M%S)
OUTDIR="$HERE/results/parity-$STAMP"; OUT="$OUTDIR.jsonl"; mkdir -p "$OUTDIR"; : > "$OUT"
RC=0

# Six fixed probes, one per shape a lossy knob hides behind: code, verbatim-ish edit, JSON, prose, JP, math.
# Same idea as the radiance branch's five-case SHA set. The nonce line is the run's tag: identical across
# arms and reps (the arms must receive the SAME prompts), unique per invocation, so no probe can hit a
# prefix left by a previous invocation's server.
PROMPTS=(
"PARITY-$STAMP code
Write a Python function parse_isos(lines) that yields datetime objects for every ISO-8601 timestamp in the input lines, tolerating a trailing Z and millisecond precision."
"PARITY-$STAMP refactor
Rewrite this function to avoid the repeated linear scan, keeping the behaviour identical:
def dedup(xs):
    out = []
    for x in xs:
        if x not in out:
            out.append(x)
    return out"
"PARITY-$STAMP json
Return the same JSON object with the keys sorted alphabetically and every string value trimmed of leading/trailing spaces, nothing else changed:
{\"b\": \" hi \", \"a\": [1, 2, {\"d\": \" x \"}], \"c\": {\"e\": \"   \"}}"
"PARITY-$STAMP prose
Write a short paragraph explaining why quantizing a large language model's weights usually costs less accuracy than people expect, for a reader who knows linear algebra but nothing about inference."
"PARITY-$STAMP jp
日本語で、大きい言語モデルの重みを量子化すると精度が思ったより落ちない理由を、数値に弱い比喩を使って3文で説明してください。"
"PARITY-$STAMP math
A train leaves city A at 9:15 going 84 km/h. A second train leaves city B, 240 km away, at 10:00 going 96 km/h toward city A. Give the final numeric answer: at what clock time, in HH:MM, do they pass each other? Give the final numeric answer."
)
NAMES=(code refactor json prose jp math)

wait_ready() {  # like bench/ab.sh, minus the assumption that the container is called vllmstock
  local cname="${NAME:-vllmstock}"
  for _ in $(seq 1 "${WAIT_ITERS:-120}"); do
    curl -sf -m 5 "$BASE/v1/models" >/dev/null && return 0
    if [ "${NATIVE:-0}" != 1 ] && ! docker ps --format '{{.Names}}' | grep -q "^${cname}$"; then
      docker logs "$cname" 2>&1 | tail -20; return 1
    fi
    sleep 10
  done; return 1
}

ask() { # ask <out-file> <prompt>; leaves the completion bytes in <out-file>, fails if the request did not land
  local body
  body=$(jq -n --arg m "$MODEL" --arg c "$2" --argjson maxtok "$MAXTOK" \
          '{model:$m, messages:[{role:"user",content:$c}], max_tokens:$maxtok,
            temperature:0.0, top_p:1.0, seed:12345, chat_template_kwargs:{enable_thinking:false}}') || return 1
  # Statuses checked stage by stage, never through a pipe: curl|jq returns JQ's status, and jq on empty stdin
  # prints nothing and exits 0 -- so a refused connection or a wrong-model 404 would come back as an EMPTY
  # completion whose sha256 is the same constant in every arm, and the gate would print PASS on a dead server.
  # eval.py check() refuses to score exactly that case; so does this. The raw response is kept beside the text
  # for post-mortems: its finish_reason tells an empty-but-live reply from a dead serve.
  curl -sf -m "${ASK_TIMEOUT:-300}" -H 'Content-Type: application/json' -d "$body" \
    "$BASE/v1/chat/completions" -o "$1.response.json" || return 1
  jq -j '.choices[0].message.content // empty' "$1.response.json" > "$1" || return 1
  # A T=0 greedy probe answering with zero bytes is not a completion to hash; it is a failure that would
  # otherwise byte-match across arms.
  [ -s "$1" ]
}

run_probes() { # run_probes <label> <rep> <envs>; appends shas to the jsonl, texts to the results dir
  local label=$1 rep=$2 envs=$3 i out sum
  for i in "${!PROMPTS[@]}"; do
    out="$OUTDIR/$label-r$rep-${NAMES[$i]}.txt"
    ask "$out" "${PROMPTS[$i]}" || { echo "REQUEST FAILED ($label rep $rep ${NAMES[$i]}): the serve was not" \
      "answering; that is not a wrong answer. Fix the run and repeat (eval.py check, 2026-09-22)." >&2; return 3; }
    sum=$(sha256sum "$out" | cut -c1-16)
    # Built with jq, not by hand: a stray quote in a label must not be able to poison the file the verdicts
    # are later read from. envs records what this arm was -- the jsonl alone should be able to say so
    # (eval.py's meta.env, 2026-09-22).
    jq -cn --arg runid "$STAMP" --arg arm "$label" --argjson rep "$rep" --arg case_ "${NAMES[$i]}" \
       --arg sha "$sum" --argjson bytes "$(( $(wc -c < "$out") ))" --arg envs "$envs" \
       '{runid:$runid, arm:$arm, rep:$rep, case:$case_, sha:$sha, bytes:$bytes, envs:$envs}' >> "$OUT" || return 3
    printf '  %-10s %s\n' "${NAMES[$i]}" "$sum"
  done
}

arm() { # arm <label> <envs> <rep>; full stop-gate-launch-probe cycle for one pass
  local label=$1 envs=$2 rep=$3
  echo "=== arm $label (rep $rep)  ($envs)"
  if [ -n "${PARITY_GATE:-}" ]; then $PARITY_GATE || { echo "gate refused to bless the relaunch"; return 3; }; fi
  env $envs bash "$LAUNCH" >/dev/null || { echo "launch failed: $label"; return 3; }
  wait_ready || { echo "$label: server never became ready"; return 3; }
  MODEL=${PARITY_MODEL:-$(env -u MODEL PARITY_HERE="$HERE" PARITY_BASE="$BASE" python3 -c \
    "import os, sys; sys.path.insert(0, os.environ['PARITY_HERE']); import served_model;
     print(served_model.resolve(os.environ['PARITY_BASE']))")} || return 3
  echo "  arm=$label rep=$rep model=$MODEL maxtok=$MAXTOK"
  run_probes "$label" "$rep" "$envs"
}

reference="${CFGS[0]}"; ref_label=${reference%%:*}; ref_envs=${reference#*:}
declare -a SHA1 SHA2
run() { # run <label> <envs> <rep> -> sets LAST to that run's sha column (jsonl order), arm_rc to its exit
  arm "$1" "$2" "$3"; arm_rc=$?
  local shas
  shas=$(jq -r --arg a "$1" --argjson r "$3" 'select(.arm == $a and .rep == $r) | .sha' "$OUT")
  if [ $? != 0 ]; then
    echo "the results jsonl will not read back (jq missing, or a line unparseable): $OUT" >&2
    arm_rc=3; LAST=(); return
  fi
  LAST=()
  [ -n "$shas" ] && while IFS= read -r line; do LAST+=("$line"); done <<<"$shas"
  # An arm that recorded the wrong number of shas has never been compared, and comparing it anyway -- empty
  # matches empty at every index -- is how this file would print a PASS it did not earn.
  if [ "${#LAST[@]}" != "${#NAMES[@]}" ]; then
    echo "$1 rep $3 recorded ${#LAST[@]} shas for ${#NAMES[@]} probes -- refusing to compare" >&2
    arm_rc=3; return
  fi
}

# The control: the reference arm twice, two fresh launches. Its shas are also arm 1 of the comparison.
for rep in 1 2; do
  declare -a LAST=(); run "$ref_label" "$ref_envs" "$rep"; [ "$arm_rc" = 0 ] || exit "$arm_rc"
  if [ "$rep" = 1 ]; then SHA1=("${LAST[@]}"); else SHA2=("${LAST[@]}"); fi
done
for i in "${!NAMES[@]}"; do
  [ "${SHA1[$i]}" = "${SHA2[$i]}" ] || {
    echo "CONTROL FAILED: $ref_label does not reproduce itself: probe $((i + 1))/${#NAMES[@]} differs -- ${NAMES[$i]}:
  rep1 ${SHA1[$i]} vs rep2 ${SHA2[$i]}. At conc 1 with a pinned seed that is the stack, not the
  sampling. bench/eval.py selftest quantifies the floor; until it reads 100% at conc 1, NO arm-vs-reference
  byte verdict from this script means anything. Find the source of the run-to-run drift first (dynamic
  batching state, a stale tuned.json, undervolt beyond the reproducible edge -- see README and the rig notes)." >&2
    exit 2; }
done
echo "control: $ref_label is byte-reproducible at conc 1 -- a difference of ANY size is now detectable."
[ ${#CFGS[@]} -gt 1 ] || echo "NO CANDIDATE ARMS: this run checked reproducibility only and gated nothing."

for c in "${CFGS[@]:1}"; do
  label=${c%%:*}; envs=${c#*:}
  declare -a LAST=(); run "$label" "$envs" 1; [ "$arm_rc" = 0 ] || exit "$arm_rc"
  bad=0
  for i in "${!NAMES[@]}"; do
    if [ "${LAST[$i]}" != "${SHA1[$i]}" ]; then
      bad=$((bad + 1))
      echo "DIFF ${NAMES[$i]}: $ref_label ${SHA1[$i]} vs $label ${LAST[$i]} -- diff $OUTDIR/$ref_label-r1-${NAMES[$i]}.txt $OUTDIR/$label-r1-${NAMES[$i]}.txt"
      # Where it first diverges matters: divergence inside the first sentences is state contamination, not a
      # near-tie (the radiance branch's ident.sh rule: a short common prefix is the defect, a tie is allowed
      # only late). A tie that survives the whole probe is the last thing this gate can mistake for a bug.
      # cmp prints the offset to STDERR, so capture it there; no match means the prefix runs to EOF.
      d=$(cmp "$OUTDIR/$ref_label-r1-${NAMES[$i]}.txt" "$OUTDIR/$label-r1-${NAMES[$i]}.txt" 2>&1 \
        | grep -o 'byte [0-9]*' | head -1)
      echo "     first difference: ${d:-byte beyond the shorter file (one is a prefix of the other)}"
    fi
  done
  if [ "$bad" = 0 ]; then echo "PASS: $label is byte-identical to $ref_label on ${#NAMES[@]}/${#NAMES[@]} probes."
  else echo "FAIL: $label differs on $bad/${#NAMES[@]} probes from $ref_label."; RC=1; fi
done

echo "results: $OUT (texts in $OUTDIR/)"
exit $RC
