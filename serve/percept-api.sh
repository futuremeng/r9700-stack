#!/bin/bash
# serve/percept-api.sh -- start (or stop) the perception layer's HTTP front: serve/percept-api.py on its own port.
#
# This is the one resident piece of the perception layer, and it is resident for one reason: LiteLLM, the OpenAI
# SDK and every other client that speaks a URL cannot run `TASK=asr INPUT=clip.wav bash serve/percept.sh`. It
# owns no model, no cores and no state between requests -- each request shells to serve/percept.sh, so the
# guards that decide whether a run may happen at all (core ranges, the mmap-first paths, the MemAvailable floor,
# the run journal) stay in the one file that enforces them. The layer underneath is still CLI-shaped; this is
# the wire in front of it.
#
#   bash serve/percept-api.sh                  # the endpoints on :8095
#   STOP=1 bash serve/percept-api.sh           # stop it (an in-flight run is the launcher's own business)
#   DRY=1  bash serve/percept-api.sh           # print what would start, start nothing
#   FORE=1 bash serve/percept-api.sh           # foreground
# Knobs: PERCEPT_PORT (the front's port, from the map: PERCEPT :8095; see serve/lib/ports.sh), PERCEPT_API_BIND
#        (loopback default, same chain as the watchers), JOURNAL, STATE_DIR, KEY, MAX_WAITING, RUN_TIMEOUT_S,
#        KEEP_S, LOG. The model knobs (SHERPA_HOME, MODEL_DIR, MEM_FLOOR, ...) are serve/percept.sh's own and it
#        reads them from the machine-local file at run time -- this file passes none of them, so it cannot make
#        a second claim about what the layer loads.
# The machine-local file FIRST: it stays a DEFAULT -- what the caller exported wins (serve/lib/localenv.sh).
# NOTE on the variable name below: this script must NOT put its own port in `PORT`. In this repo's map `PORT`
# IS the engine's knob (serve/lib/ports.sh: ENGINE) -- serve/webui.sh may assign it because the port it asks for
# IS the engine's, but a front that did would make every later r9k_port ENGINE read THIS process's socket, which
# is how a collision check ends up congratulating itself: the front on 8395 would report the engine at 8395 and
# refuse a clean box, and the engine on 8395 would report nothing.
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/localenv.sh"
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/ports.sh"
APORT=$(r9k_port PERCEPT)
r9k_port_check >/dev/null || r9k_port_refuse "serve/percept-api.sh"
DIR=$(dirname "$(realpath "$0")")
REPO=$(cd "$DIR/.." && pwd)
BIND=${PERCEPT_API_BIND:-${WATCH_BIND:-127.0.0.1}}
LOG=${PERCEPT_API_LOG:-$HOME/logs/percept-api-$APORT.log}; mkdir -p "$(dirname "$LOG")"
STATE_DIR=${STATE_DIR:-$REPO/.r9700-state/percept-api}
JOURNAL=${JOURNAL:-$REPO/.r9700-state/percept-runs.jsonl}
PAT="percept-api.py --port $APORT"

if [ "${STOP:-0}" = 1 ]; then
  pkill -f "$PAT" && echo "stopped the perception HTTP front on $APORT" || echo "nothing running on $APORT"
  exit 0
fi

ARGS=(--port "$APORT" --bind "$BIND" --launcher "$DIR/percept.sh" --state-dir "$STATE_DIR" --journal "$JOURNAL")
[ -n "$KEY" ]           && ARGS+=(--key "$KEY")
[ -n "$MAX_WAITING" ]   && ARGS+=(--max-waiting "$MAX_WAITING")
[ -n "$QUEUE_WAIT_S" ]  && ARGS+=(--queue-wait-s "$QUEUE_WAIT_S")
[ -n "$RUN_TIMEOUT_S" ] && ARGS+=(--run-timeout-s "$RUN_TIMEOUT_S")
[ -n "$KEEP_S" ]        && ARGS+=(--keep-s "$KEEP_S")

if [ "${DRY:-0}" = 1 ]; then echo "launch: python3 $DIR/percept-api.py ${ARGS[*]}  (log: $LOG)"; exit 0; fi

# One process per port, said out loud, and AFTER the DRY preview: a second instance would die in the bind while
# its health loop congratulated the first one (the rc=0 lie serve/embed.sh recorded on 2026-11-15, and the reason
# every launcher in this directory now checks before it launches anything).
ALREADY=$(pgrep -f "$PAT" 2>/dev/null | head -1)
if [ -n "$ALREADY" ]; then
  echo "already running on :$APORT (pid $ALREADY) -- not starting a second one that cannot bind the port"
  echo "  restart it with: STOP=1 bash serve/percept-api.sh && bash serve/percept-api.sh"
  exit 0
fi

echo "launch: python3 $DIR/percept-api.py ${ARGS[*]}  (log: $LOG)"
[ "${FORE:-0}" = 1 ] && exec python3 "$DIR/percept-api.py" "${ARGS[@]}"
nohup python3 "$DIR/percept-api.py" "${ARGS[@]}" >>"$LOG" 2>&1 &
PID=$!
for i in $(seq 1 10); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$APORT/health" 2>/dev/null) || true
  [ "$code" = 200 ] && break
  kill -0 $PID 2>/dev/null || { echo "died during startup, see $LOG" >&2; tail -5 "$LOG" >&2; exit 1; }
  sleep 1
done
[ "$code" = 200 ] || { echo "not healthy after 10 s, see $LOG" >&2; exit 1; }
echo "perception HTTP front up: pid $PID on http://$BIND:$APORT/"
echo "  POST /v1/audio/transcriptions (multipart file= + model=) and POST /v1/audio/speech (json model + input)"
echo "  the ids and what each one is: curl http://$BIND:$APORT/v1/models  ·  STOP=1 to stop"
