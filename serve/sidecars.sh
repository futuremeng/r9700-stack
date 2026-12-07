#!/bin/bash
# serve/sidecars.sh -- the CPU sidecar group: one command to bring it up, one to take it down, one to ask
# what is up. It is the DEFAULT, and it is the authority on WHAT comes up: every launch path calls it through
# serve/lib/after-up.sh, which is the place that decides WHETHER a given launch owes it. That indirection was
# added 2026-12-07 because the header used to claim "a hand-started launch gets the same line printed at the end
# of its own output" and no launcher printed anything -- setup.py's step e was the only caller, so a launch by
# serve/native.sh came up with the engine and the Monitor page and no embed/rerank/perception.
#
#   bash serve/sidecars.sh                 # bring the group up (embed, rerank, their pages, the perception page
#                                          # and the perception layer's HTTP front)
#   bash serve/sidecars.sh STATUS          # the map, the guards, and what is actually running
#   STOP=1 bash serve/sidecars.sh          # the group down, through each launcher's own STOP=1
#   DRY=1  bash serve/sidecars.sh          # the plan with every guard evaluated; start nothing, fetch nothing
#
# Knobs:
#   SIDECARS=auto | off | <comma list>     the group. auto = embed,rerank,embed-watch,rerank-watch,
#                                          percept-watch,percept-api plus monitor when the door's PAGES names
#                                          the MONITOR port. Names:
#                                          embed rerank embed-watch rerank-watch percept-watch percept-api monitor
#   SIDECARS_FETCH=0                       a missing GGUF is a SKIP with the exact fetch line, not a 640 MB
#                                          download started by something nobody asked for (embed.sh itself
#                                          still fetches when YOU run it; this file is the unattended path)
#   MEM_FLOOR=10                           GiB of MemAvailable required, same arithmetic as serve/percept.sh
#   SIDECARS_WAIT=240                      s to wait for the engine's /health before refusing
#   SIDECARS_CORES="16-31,32-47,48-63"     override; the default ranges are read out of the launchers
#   CORES=... / EMBED_PORT=... etc.        the launchers' own knobs, which they still honour per component
#   LOCAL_ENV=path                         the machine-local file (serve/lib/localenv.sh)
#
# Why this file exists (three reasons, each one something this box actually did):
#
# (1) ORDER. serve/cpu-sidecars.md states the rule in both directions -- up: engine first, the CPU serves
#     after it reaches serving; down: monitors, door, sidecars, engine. A launcher cannot implement the up
#     half by itself: serve/native.sh ends in `exec vllm serve`, so nothing it starts can come
#     after the engine is up. That is why setup.py calls this file (it is the thing that waits for /health),
#     and why the hand-started path prints one line telling you to call it.
# (2) BUDGET. The group spends cores and RAM in ranges chosen so that no two serves share one (16-31 embed,
#     32-47 reranker, 48-63 perception, 8-15 kept empty for the engine's burst). Those numbers live in the
#     launchers; THIS file is the only place that can see all three at once, so it is the only place a
#     collision can be caught before three processes are started on the same sixteen cores.
# (3) AN HONEST SKIP. A component that cannot run because its weights are not on the box says so, with the
#     command that fixes it, and keeps a red row in .r9700-state/sidecars.json where the Monitor page can
#     show it too -- a default that silently does nothing is worse than no default. The same rule covers the
#     L2 tasks (asr/tts/diarize), which are deliberately NOT in the group: they hold nothing between files,
#     so STATUS reports them as on demand with what each one stats and how fast it last ran.
#
# What it does NOT do: no kill patterns of its own (every stop goes through the launcher that owns the
# pattern), no port literals (serve/lib/ports.sh owns those), no GPU process of any kind, no download unless
# SIDECARS_FETCH=1 says so, and nothing resident of its own -- it exits when the bring-up is done.

cd "$(dirname "$0")/.." || exit 1
. serve/lib/localenv.sh
. serve/lib/ports.sh
STATUS=0
case "${1:-}" in
  STATUS|status) STATUS=1 ;;
  "") ;;
  *) echo "serve/sidecars.sh: '$1' is not 'STATUS' (or nothing; STOP=1 / DRY=1 are flags)" >&2; exit 2 ;;
esac

PY=${PYTHON:-$HOME/r9700-stack/.venv/bin/python}
[ -x "$PY" ] || PY=$(command -v python3)
STATE=${STATE_DIR:-$(pwd)/.r9700-state}; mkdir -p "$STATE"
REC=$STATE/sidecars.json
MEM_FLOOR=${MEM_FLOOR:-10}
SIDECARS_WAIT=${SIDECARS_WAIT:-240}
SIDECARS_FETCH=${SIDECARS_FETCH:-0}
ENGINE_URL=http://127.0.0.1:$(r9k_port ENGINE)

# ---- the plan ------------------------------------------------------- what "the group" means by default
_resolve_group() {
  local g=$SIDECARS
  if [ -z "$g" ] || [ "$g" = auto ]; then
    g=embed,rerank,embed-watch,rerank-watch,percept-watch,percept-api
    # The standalone Monitor page is only part of the group when something points the door at it. With
    # WEBUI=same the pages live inside the serve; a PAGES of http://127.0.0.1:8181 is a promise that the
    # page OUTLIVES the engine (native.env's reason for it, notes/launch-methodology.md §5), and a promise
    # nothing starts is the /monitor 502 that serve/gateway.sh then warns about.
    case "${PAGES:-}" in *":$(r9k_port MONITOR)"*) g="$g,monitor" ;; esac
  fi
  printf '%s' "$g" | tr ',' ' ' | tr -s ' '
}
GROUP=$(_resolve_group)
[ "$SIDECARS" = off ] && GROUP=""
# STATUS is a question, not a command: asking what is up must not restart the watchers. webui.sh kills its
# own pattern before starting (that is how a page gets restarted), and a watcher that finds the port taken
# prints "up: pid N" for the process that was already there -- the rc=0 congratulation embed.sh recorded on
# 2026-11-15. So STATUS answers with the plan (DRY) and then the counts.
[ "$STATUS" = 1 ] && DRY=1

say() { echo "  $*"; }
line() { printf '  %-14s %-7s %-10s %s\n' "$1" "$2" "$3" "$4"; }

echo "CPU sidecar group -- $(pwd)"
echo "ports (serve/lib/ports.sh):"
r9k_ports | sed 's/^/  /'
if ! r9k_port_check >/dev/null; then
  echo "  REFUSED: the port map has a collision; nothing below was started." >&2
  r9k_port_check | sed 's/^/    /' >&2
  exit 1
fi

# ---- guard 1: the engine, because the ordering rule says so ------------------
engine_up() { [ "$(curl -s -o /dev/null -w '%{http_code}' "$ENGINE_URL/health" 2>/dev/null)" = 200 ]; }
engine_note="not up"
if engine_up; then
  engine_note="up on $ENGINE_URL"
elif [ "$STATUS" = 1 ] || [ "${DRY:-0}" = 1 ]; then
  engine_note="not answering $ENGINE_URL/health"
else
  say "waiting for the engine on $ENGINE_URL (SIDECARS_WAIT=$SIDECARS_WAIT s) -- serve/cpu-sidecars.md's"
  say "ordering rule is engine first: a sidecar pulled up during the load window pays for the swap I/O of"
  say "the checkpoint stream (notes/load-oom-svm-wedge.md), and the page would report nothing worth reading."
  for i in $(seq 1 "$SIDECARS_WAIT"); do engine_up && break; sleep 1; done
  engine_up && engine_note="up on $ENGINE_URL (after ${i}s)" \
            || { echo "  REFUSED: the engine never answered /health in ${SIDECARS_WAIT}s; nothing was started." >&2; exit 1; }
fi
say "engine: $engine_note"

# ---- guard 2: memory, same floor as the perception launcher ------------------
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
avail_gb=$(( ${avail_kb:-0} / 1024 / 1024 ))
mem_ok=1
[ "$avail_gb" -lt "$MEM_FLOOR" ] && mem_ok=0
say "memory: ${avail_gb} GiB MemAvailable (floor ${MEM_FLOOR} GiB) -- $([ $mem_ok = 1 ] && echo ok || echo 'REFUSING to start more under pressure: the answer under memory pressure is later, not swap')"

# ---- guard 3: cores, read out of the launchers so this file owns no copy ------
# Two serves on one range share threads and neither gets the throughput its card says (embed.sh's own note;
# upstream kokoro-js #361 measured 1.9x lost to default thread pools sized to every core on the box).
_range_of() {          # the cores the launcher says it would use, from its own DRY line
  # env -u MODEL -u PORT: this file sourced the machine-local file, so the 27B checkpoint and the engine's
  # port are in THIS environment, and a child would read them as typed-by-caller. The sidecar launcher owns
  # its own weights and its own port; hand it neither.
  case "$1" in
    embed)        DRY=1 env -u MODEL -u PORT TASK=embed  bash serve/embed.sh 2>/dev/null | sed -n 's/.*taskset -c \([^ ]*\).*/\1/p' | head -1 ;;
    rerank)       DRY=1 env -u MODEL -u PORT TASK=rerank bash serve/embed.sh 2>/dev/null | sed -n 's/.*taskset -c \([^ ]*\).*/\1/p' | head -1 ;;
    diarize)      DRY=1 TASK=diarize bash serve/percept.sh 2>/dev/null | sed -n 's/.*cores: \([^ ]*\).*/\1/p' | head -1 ;;
  esac
}
_cpus() { local r lo hi; for r in $(printf '%s' "$1" | tr ',' ' '); do
  case "$r" in *-*) lo=${r%%-*}; hi=${r##*-};; *) lo=$r; hi=$r;; esac; seq "$lo" "$hi" 2>/dev/null; done; }
core_pairs() {
  local a b x y bad=0
  for a in embed rerank; do for b in embed rerank diarize; do
    [ "$a" = "$b" ] && continue
    x=$(_range_of "$a"); y=$(_range_of "$b")
    [ -n "$x" ] && [ -n "$y" ] || continue
    if comm -12 <(_cpus "$x" | sort) <(_cpus "$y" | sort) | grep -q .; then
      echo "collision: $a ($x) and $b ($y) share cores"
      bad=1
    fi
  done; done
  [ "$bad" = 0 ]
}
core_msg=$(core_pairs) || core_bad=1
say "cores: embed $(_range_of embed), rerank $(_range_of rerank), perception $(_range_of diarize), L2 asr/tts $(_range_of asr)$([ -n "${core_bad:-}" ] && echo ' -- COLLISION')"; \
  [ -n "${core_bad:-}" ] && echo "$core_msg" | sed 's/^/    /'

# ---- the components ------------------------------------------------------------
# Each row: what it is, the launcher that owns it, its port from the map, and why it would be skipped.
skip_reason() {
  case "$1" in
    embed|rerank)
      [ "$mem_ok" = 1 ] || { echo "MemAvailable ${avail_gb} GiB < floor ${MEM_FLOOR}"; return; }
      [ -n "${LLAMA_SERVER:-}" ] || { echo "no llama-server built: ./setup.sh --embedding"; return; }
      local g; g=$(DRY=1 env -u MODEL -u PORT TASK="$1" bash serve/embed.sh 2>/dev/null | sed -n 's/.* -m \([^ ]*\).*/\1/p' | head -1)
      if [ "$SIDECARS_FETCH" != 1 ] && [ -n "$g" ] && [ ! -f "$g" ]; then
        echo "no GGUF at $g -- run serve/embed.sh once (it fetches), or SIDECARS_FETCH=1 to let this do it"
      fi ;;
    diarize)
      local m=${MODEL_DIR:-$HOME/models/percept}
      [ -f "$m/segmentation-3.0.onnx" ] && [ -f "$m/campplus.onnx" ] \
        || echo "no sherpa ONNX pair in $m -- the two curl lines are in serve/cpu-sidecars.md" ;;
  esac
}

started=""; skipped=""; ok=1
row() { started="$started$1 "; line "$1" "$2" "$3" "$4"; }
no()  { skipped="$skipped$1 "; line "$1" "$2" "-" "skip: $3"; }
# The pattern that means "this component is already up". Read off the launcher's own PAT= line where it has
# one (serve/embed.sh, serve/embed-watch.sh, serve/percept-watch.sh, serve/webui.sh), so the answer and the
# stopper's answer come from the same place. Re-launching an already-up component is not idempotent here:
# webui.sh restarts the page (its windows start over from empty) and a watcher would print "up" for the
# neighbour that owns the port. So: report it and move on.
up_pid() { [ "$(count "$1")" != 0 ]; }
# counted the way stop.sh counts (pgrep -c is GNU; and "no match" prints 0 AND exits 1, so `|| echo 0` on top
# of it is two lines of output pretending to be one number)
count() { local n; n=$(pgrep -cf "$1" 2>/dev/null); [ -n "$n" ] || n=$(pgrep -f "$1" 2>/dev/null | wc -l | tr -d ' ')
  echo "${n:-0}"; }
pat_of() { grep -m1 '^PAT=' "$1" | sed 's/^[^"]*"//; s/"$//'; }

for c in $GROUP; do
  case "$c" in
    embed)   p=$(r9k_port EMBED)
             if up_pid "llama-server.*--port $p( |\$)"; then row "$c" ":$p" "$(_range_of embed)" "already up"; continue; fi
             why=$(skip_reason embed)
             if [ -n "$why" ]; then no "$c" ":$p" "$why"; ok=0; continue; fi
             if [ "${DRY:-0}" = 1 ]; then row "$c" ":$p" "$(_range_of embed)" "would start (llama-server, mmap, --embedding)"; continue; fi
             if out=$(env -u MODEL -u PORT TASK=embed bash serve/embed.sh 2>&1); then
               row "$c" ":$p" "$(_range_of embed)" "$(printf '%s' "$out" | grep -m1 ' up: pid ' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "$(_range_of embed)" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    rerank)  p=$(r9k_port RERANK)
             if up_pid "llama-server.*--port $p( |\$)"; then row "$c" ":$p" "$(_range_of rerank)" "already up"; continue; fi
             why=$(skip_reason rerank)
             if [ -n "$why" ]; then no "$c" ":$p" "$why"; ok=0; continue; fi
             if [ "${DRY:-0}" = 1 ]; then row "$c" ":$p" "32-47" "would start (llama-server, mmap, --rerank)"; continue; fi
             if out=$(env -u MODEL -u PORT TASK=rerank CTX=${RERANK_CTX:-4096} bash serve/embed.sh 2>&1); then
               row "$c" ":$p" "$(_range_of rerank)" "$(printf '%s' "$out" | grep -m1 ' up: pid ' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "$(_range_of rerank)" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    embed-watch)   p=$(r9k_port EMBED_WATCH)
             if up_pid "embed-watch.py --port $p"; then row "$c" ":$p" "-" "already up (over $(r9k_port EMBED))"; continue; fi
             if [ "${DRY:-0}" = 1 ]; then row "$c" ":$p" "-" "would start (page over $(r9k_port EMBED))"; continue; fi
             if out=$(WATCH_OF=embed bash serve/embed-watch.sh 2>&1); then
               row "$c" ":$p" "-" "$(printf '%s' "$out" | grep -m1 'monitor up:' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "-" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    rerank-watch)  p=$(r9k_port RERANK_WATCH)
             if up_pid "embed-watch.py --port $p"; then row "$c" ":$p" "-" "already up (over $(r9k_port RERANK))"; continue; fi
             if [ "${DRY:-0}" = 1 ]; then row "$c" ":$p" "-" "would start (page over $(r9k_port RERANK))"; continue; fi
             if out=$(WATCH_OF=rerank bash serve/embed-watch.sh 2>&1); then
               row "$c" ":$p" "-" "$(printf '%s' "$out" | grep -m1 'monitor up:' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "-" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    percept-watch) p=$(r9k_port PERCEPT_WATCH)
             if up_pid "percept-watch.py --port $p"; then row "$c" ":$p" "-" "already up (journal-driven)"; continue; fi
             # The page is part of the group even when the layer cannot run yet: its inventory card is the
             # thing that shows WHY (binary, the two ONNX files, the core range, MemAvailable vs the floor).
             if [ "${DRY:-0}" = 1 ]; then
               why=$(skip_reason diarize)
               row "$c" ":$p" "-" "would start (journal-driven)$([ -n "$why" ] && echo " -- the layer it reports: $why")"
               continue
             fi
             if out=$(PERCEPT_WATCH_PORT=$p bash serve/percept-watch.sh 2>&1); then
               row "$c" ":$p" "-" "$(printf '%s' "$out" | grep -m1 'monitor up:' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "-" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    percept-api) p=$(r9k_port PERCEPT)
             if up_pid "percept-api.py --port $p"; then row "$c" ":$p" "-" "already up (HTTP front for serve/percept.sh)"; continue; fi
             # The one resident piece of a layer that is otherwise CLI-shaped, and it is in the group because a
             # URL-speaking client (LiteLLM, the OpenAI SDK) has no other way to reach it. It owns no model and no
             # cores -- a request shells to serve/percept.sh, which is where the guards live -- so the group can
             # bring it up even on a box whose weights are not fetched yet: it answers /health and /v1/models, and
             # refuses per request with what is missing. That is the honest state; no row would be the lie.
             if [ "${DRY:-0}" = 1 ]; then
               why=$(skip_reason diarize)
               row "$c" ":$p" "-" "would start (HTTP front: POST /v1/audio/transcriptions, POST /v1/audio/speech)$([ -n "$why" ] && echo " -- the layer behind it: $why")"
               continue
             fi
             if out=$(PERCEPT_PORT=$p bash serve/percept-api.sh 2>&1); then
               row "$c" ":$p" "-" "$(printf '%s' "$out" | grep -m1 'HTTP front up:' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "-" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    monitor) p=$(r9k_port MONITOR)
             if up_pid "webui.py --port $p"; then row "$c" ":$p" "-" "already up (the door serves /monitor through it)"; continue; fi
             if [ "${DRY:-0}" = 1 ]; then row "$c" ":$p" "-" "would start (the page the door serves: PAGES=${PAGES:-unset})"; continue; fi
             if out=$(PORT=$(r9k_port ENGINE) WEBUI_PORT=$p bash serve/webui.sh 2>&1); then
               row "$c" ":$p" "-" "$(printf '%s' "$out" | grep -m1 'monitor:' || printf '%s' "$out" | tail -1)"
             else row "$c" ":$p" "-" "FAILED: $(printf '%s' "$out" | tail -1)"; ok=0; fi ;;
    *) echo "  unknown component: $c (SIDECARS takes: embed rerank embed-watch rerank-watch percept-watch percept-api monitor)" >&2; ok=0 ;;
  esac
done

# The perception layer itself is never a resident row: it is CLI-shaped (serve/percept.sh runs a sherpa binary
# per file), so the honest line says how to ask for it and what is missing. Its HTTP front IS resident, and it is
# the row above; diarize and align are still CLI-only, so this line stays even on a box with the front up.
if [ "$STATUS" = 1 ] || [ "${DRY:-0}" = 1 ]; then
  why=$(skip_reason diarize)
  line diarize "-" "$(_range_of diarize)" "$([ -n "$why" ] && echo "$why" || echo 'ready: TASK=diarize INPUT=file bash serve/percept.sh')"
fi

# ---- STOP: the group down, each launcher's own pattern doing the killing -------
if [ "${STOP:-0}" = 1 ]; then
  say "stopping the group through the launchers that own their patterns"
  for c in $GROUP; do case "$c" in
    embed)        env STOP=1 TASK=embed  bash serve/embed.sh ;;
    rerank)       env STOP=1 TASK=rerank bash serve/embed.sh ;;
    embed-watch)  env STOP=1 WATCH_OF=embed bash serve/embed-watch.sh ;;
    rerank-watch) env STOP=1 WATCH_OF=rerank bash serve/embed-watch.sh ;;
    percept-watch) env STOP=1 PERCEPT_WATCH_PORT=$(r9k_port PERCEPT_WATCH) bash serve/percept-watch.sh ;;
    percept-api) env STOP=1 PERCEPT_PORT=$(r9k_port PERCEPT) bash serve/percept-api.sh ;;
    monitor)      env STOP=1 WEBUI_PORT=$(r9k_port MONITOR) bash serve/webui.sh ;;
  esac; done
  printf '{"at": %s, "map": "%s", "stopped": "%s"}\n' "$(date +%s)" \
    "$(r9k_ports | awk '{printf "%s=%s ", $1, $2}')" "$GROUP" > "$REC"
  exit 0
fi

# ---- STATUS: what is up right now, counted the way stop.sh counts -------------
if [ "$STATUS" = 1 ]; then
  echo "  running:"
  line embed   ":$(r9k_port EMBED)"  "$(_range_of embed)"   "$(count "llama-server.*--port $(r9k_port EMBED)") instance(s)"
  line rerank  ":$(r9k_port RERANK)" "$(_range_of rerank)"  "$(count "llama-server.*--port $(r9k_port RERANK)") instance(s)"
  for w in "embed-watch:embed-watch.py --port $(r9k_port EMBED_WATCH)" \
           "rerank-watch:embed-watch.py --port $(r9k_port RERANK_WATCH)" \
           "percept-watch:percept-watch.py --port $(r9k_port PERCEPT_WATCH)" \
           "percept-api:percept-api.py --port $(r9k_port PERCEPT)" \
           "monitor:webui.py --port $(r9k_port MONITOR)"; do
    n=${w%%:*}; pat=${w#*:}
    line "$n" ":${pat##* }" "-" "$(count "$pat") instance(s)"
  done
  # ... and the one piece of that layer that IS resident: the HTTP front, which owns a port and no model. It is
  # here rather than only in the list above because "is ASR up?" has two honest answers on this box -- the front
  # answers /health whatever the weights do, and a run only works when serve/percept.sh's own guards pass.
  echo "  resident front: serve/percept-api.py on :$(r9k_port PERCEPT) -- POST /v1/audio/transcriptions, POST /v1/audio/speech (the door routes both)"
  # The L2 tasks are on demand: nothing is resident between runs, so "is it up?" is the wrong question --
  # the right one is "could it run, on which cores, and how fast did it last go". Their models are mmap'd
  # per run and the budget row in serve/cpu-sidecars.md is paid only while a file is being processed, so
  # they are deliberately NOT in the launch group -- and a STATUS answer that hides them would make the
  # perception layer look unimplemented when it is simply idle.
  echo "  on demand (serve/percept.sh, per file; nothing resident between runs):"
  jr=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)/.r9700-state/percept-runs.jsonl
  for t in diarize asr tts; do
    dry=$(DRY=1 TASK="$t" bash serve/percept.sh 2>/dev/null)
    cores=$(printf '%s' "$dry" | sed -n 's/.*cores: \([^ ]*\).*/\1/p' | head -1)
    miss=$(printf '%s\n' "$dry" | grep -c '^  missing:' || true)
    note=""
    if [ "$t" = asr ]; then
      # The zh accuracy profile is a flag, not a second resident serve, so the honest STATUS line says
      # whether it COULD run, not whether something is running.
      # which of the optional profiles this box could actually run
      for prof in firered aed; do
        if DRY=1 ASR_ENGINE=$prof TASK=asr bash serve/percept.sh 2>/dev/null | grep -q '^  missing:'; then
          note="$note${note:+, }$prof 未取"
        else
          note="$note${note:+, }$prof 就绪"
        fi
      done
      if DRY=1 TASK=asr bash serve/percept.sh 2>/dev/null | grep -q "punctuation: on"; then
        note="$note；标点 pass 开"
      else
        note="$note；标点 pass 缺模型（SenseVoice 不吐标点）"
      fi
      # one source for the scenario recommendation (serve/lib/asr-auto.py): STATUS, the Monitor page and the
      # docs have to say the same measured thing, and a copied sentence is how they become three claims
      note="$note · $(python3 serve/lib/asr-auto.py --recommend 2>/dev/null)"
      # and the two flags a real meeting needs, printed here because both were measured and both are silent
      # if you forget them: the light clustering threshold over-clusters long far-field recordings (70 clusters
      # for 6 speakers), and the light ASR profile answers nothing for part of the meeting's slices.
      note="$note · $(python3 serve/lib/asr-auto.py --recipe 2>/dev/null)"
    fi
    rt=$(python3 - "$jr" "$t" <<'PY' 2>/dev/null
import json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except OSError:
    rows = []
ok = [r for r in rows if r.get("task") == sys.argv[2] and r.get("rc") == 0 and r.get("rt")]
print(f"{ok[-1]['rt']}x over {len(ok)} run(s)" if ok else "never run here")
PY
)
    line "$t" "-" "${cores:-?}" "$([ "$miss" = 0 ] && echo "models present" || echo "$miss model(s) missing -- cpu-sidecars.md has the fetch list"); last $rt${note:+ | $note}"
  done
  # "dry": the STATUS path plans with DRY=1, so the names below are what the guards ALLOW, not what this
  # command started -- a reader of the record must be able to tell those two apart.
  printf '{"at": %s, "map": "%s", "group": "%s", "started": "%s", "skipped": "%s", "dry": "1"}\n' \
    "$(date +%s)" "$(r9k_ports | awk '{printf "%s=%s ", $1, $2}')" "$GROUP" "$started" "$skipped" > "$REC"
  exit 0
fi

printf '{"at": %s, "map": "%s", "group": "%s", "started": "%s", "skipped": "%s", "dry": "%s"}\n' \
  "$(date +%s)" "$(r9k_ports | awk '{printf "%s=%s ", $1, $2}')" "$GROUP" "$started" "$skipped" "${DRY:-0}" > "$REC"
echo "  record: $REC"
[ -n "$skipped" ] && echo "  not started: $skipped"
[ "$ok" = 1 ] || { echo "  the group came up incomplete -- the lines above say why, per component" >&2; exit 1; }
