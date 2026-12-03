#!/bin/bash
# serve/webui.sh - start (or stop) the Monitor/About sidecar for a running serve/ launch.
#
# It is a separate host process: it never runs inside the container and, in the default mode, it never
# touches the inference path. Its whole footprint is GET /health, /v1/models and /metrics every
# POLL_S seconds, plus reads of the amdgpu sysfs. Requests appear in the Monitor only when traffic is
# routed through it, which is what WEBUI_MODE=proxy says yes to -- one extra TCP hop, on purpose.
#
#   bash serve/webui.sh                      # watch the serve on PORT (8080) from PORT+1 (8081)
#   PORT=8100 bash serve/webui.sh            # a second launch on 8100 -> monitor on 8101
#   WEBUI_MODE=proxy bash serve/webui.sh     # also relay /v1/* so the request list fills up
#   META=~/launch.json bash serve/webui.sh   # show that recipe on the About page
#   DRY=1 bash serve/webui.sh              # print what would start, start nothing, stop nothing
#   STOP=1 bash serve/webui.sh               # stop the sidecar for this port
# Knobs: PORT (the vLLM port), WEBUI_PORT, UPSTREAM (full URL, wins over both), WEBUI_MODE=observe|proxy,
#        WEBUI_BIND (default 127.0.0.1: the API carries the engine's config and the request records, so
#        the sidecar binds loopback like every URL it prints; 0.0.0.0 answers on every interface),
#        R9K_WEB_BIND (the same choice one level down, read by webui.py as its --bind default; the machine-local
#        env file below normally holds it), LOCAL_ENV (path to that file, default
#        ~/.config/r9700-stack/native.env -- the same file serve/native-flashnext.sh reads),
#        POLL_S, KEEP, GPUS (sysfs root), SMI=1 (fill the sysfs gaps from rocm-smi: it opens /dev/kfd, so
#        leave it off while measuring; SMI="<command>" overrides the default invocation),
#        VERSION (string to show as the engine version), FORE=1 (no nohup).
# What the caller typed for PORT, captured BEFORE the file gets a vote: the note below is about a typed
# value, and once the file has been sourced the two are indistinguishable. No `${NAME:-}` braces here on
# purpose -- tests/test_setup.py refuses any `${NAME:-default}` above the sourcing, and a capture spelled
# with braces looks exactly like the mistake that check exists to catch.
PORT_INLINE=$PORT
# The machine-local file, sourced so that what the CALLER exported still wins: see the header of
# serve/lib/localenv.sh -- it is also why this line sits above the port defaults below.
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/localenv.sh"   # sourced so a typed value still wins
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/ports.sh"
# Both ports from the map: ENGINE is the serve being watched (its knob is PORT), MONITOR is this page (its knob
# is WEBUI_PORT, and its repo default is ENGINE+1 -- the same rule every usage line here has promised).
r9k_port_check >/dev/null || r9k_port_refuse "serve/webui.sh"
PORT=$(r9k_port ENGINE)
WPORT=$(r9k_port MONITOR)
# A typed PORT with the page port left declared by the machine-local file is how a second launch's Monitor ends
# up watching one box's engine from another box's page port. Say it instead of doing it quietly.
if [ -n "${PORT_INLINE:-}" ] && [ "$WPORT" != "$((PORT + 1))" ]; then
  echo "  note: PORT=$PORT typed, but the page port is MONITOR=$WPORT (${R9K_LOCAL_ENV_FILE:-native.env} declares
        WEBUI_PORT). Want $((PORT + 1))? WEBUI_PORT=$((PORT + 1)) bash serve/webui.sh" >&2
fi
# The perception layer's own page, from the same map (never a guessed URL: a Monitor that sends people to a port
# nothing is on is worse than one with no link). The Monitor card carries the ledger summary and links here for
# inventory and guards.
PWP=$(r9k_port PERCEPT_WATCH)
export PERCEPT_PAGE=${PERCEPT_PAGE:-http://127.0.0.1:$PWP/monitor}
# The same layer's HTTP front, from the same map. The About page needs it because "how do I call ASR?" now has two
# honest answers -- the door's /v1/audio/* route for anything on the LAN, and this loopback address for anything
# on the box -- and a page that printed neither would leave the reader to guess which port the front is on.
PAP=$(r9k_port PERCEPT)
export PERCEPT_API_URL=${PERCEPT_API_URL:-http://127.0.0.1:$PAP}
# The CPU serves this page should be able to talk about, and the door that fronts them -- both from the SAME map the
# door builds its own SIDECAR_STATE from (r9k_sidecar_state in serve/lib/ports.sh), so the Monitor cannot disagree
# with the launcher about which socket is whose. Before this, a Monitor on this port polled /api/sidecars and
# /api/gate, took a 404 from each on every tick, and hid the whole "CPU serves" band on the box where those serves
# are running. Unset here means "this port has nothing to say", and the routes stay unanswered rather than answering
# an empty list.
export R9K_FLEET=${R9K_FLEET:-$(r9k_sidecar_state)}
export R9K_GATE_URL=${R9K_GATE_URL:-http://127.0.0.1:$(r9k_port DOOR)/api/gate}
UP=${UPSTREAM:-http://127.0.0.1:$PORT}
DIR=$(dirname "$(realpath "$0")")
LOG=${WEBUI_LOG:-$HOME/r9700-webui-$WPORT.log}
PAT="webui.py --port $WPORT"

if [ "${STOP:-0}" = 1 ]; then
  pkill -f "$PAT" && echo "stopped the sidecar on $WPORT" || echo "nothing running on $WPORT"
  exit 0
fi

ARGS=(--port "$WPORT" --upstream "$UP")
# Always explicit: the sidecar's bind address is then readable in the process's own command line instead of
# inferred from which env happened to be set. The chain is the flag, then the machine-local file, then the repo
# default -- and the repo default is loopback, which is also what every URL this script prints promises.
BIND=${WEBUI_BIND:-${R9K_WEB_BIND:-127.0.0.1}}
ARGS+=(--bind "$BIND")
[ -n "$WEBUI_KEY" ]  && ARGS+=(--key "$WEBUI_KEY")
[ -n "$META" ]       && ARGS+=(--meta "$META")
[ -n "$VERSION" ]    && ARGS+=(--version "$VERSION")
[ "${WEBUI_MODE:-observe}" = proxy ] && ARGS+=(--proxy)
[ -n "$POLL_S" ]     && ARGS+=(--poll "$POLL_S")
[ -n "$KEEP" ]       && ARGS+=(--keep "$KEEP")
[ -n "$GPUS" ]       && ARGS+=(--gpus "$GPUS")
[ -n "$SMI" ]        && ARGS+=(--smi "$SMI")
[ -n "$JOURNAL" ]    && ARGS+=(--journal "$JOURNAL")
[ -n "$JOURNAL_ATTACH" ] && ARGS+=(--journal-attach "$JOURNAL_ATTACH")

if [ "${DRY:-0}" = 1 ]; then
  # A preview must not touch state -- the rule serve/native-flashnext.sh learned the hard way. Without this branch
  # a preview would run the pkill below and take down the very sidecar it was only printing, and its 1 m / 15 m /
  # 1 h windows would start over from empty.
  echo "sidecar: python3 $DIR/webui.py ${ARGS[*]}   (DRY: nothing started, nothing stopped)"
  exit 0
fi

pkill -f "$PAT" 2>/dev/null
if [ "${FORE:-0}" = 1 ]; then exec python3 "$DIR/webui.py" "${ARGS[@]}"; fi
nohup python3 "$DIR/webui.py" "${ARGS[@]}" >> "$LOG" 2>&1 &
sleep 1
if pgrep -f "$PAT" > /dev/null; then
  echo "monitor: http://127.0.0.1:$WPORT/monitor   about: http://127.0.0.1:$WPORT/about"
  echo "upstream $UP · mode ${WEBUI_MODE:-observe} · bind $BIND · log $LOG · stop: STOP=1 bash serve/webui.sh"
else
  echo "the sidecar died; last lines of $LOG:" >&2
  tail -5 "$LOG" >&2
  exit 1
fi
