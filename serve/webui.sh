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
#        ~/.config/r9700-stack/native.env -- the same file serve/native.sh reads),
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

# MARK:harvest-begin
# THE ENGINE'S OWN ENV, harvested from the live process -- because a sidecar restarted BY HAND arrives with the
# restart shell's env, not with the engine's, and tools/recipe-check.py compares the page's own namespace
# (ENV_NS = ^(R9K_|R9700_)) against it. Measured 2026-12-13 01:57: after `STOP=1` + a manual
# `META=~/r9700-web-meta-8180.json UPSTREAM=...:8180 bash serve/webui.sh` the ports were all 200 and the Monitor
# was truthful, and recipe-check still returned rc=1 with "21 environment knob(s) differ -- these change which
# kernel runs": every one of them said `engine=None meta=<the tree's own value>`, i.e. the page had nothing to
# compare and the tool called it a mismatch. Same box, same engine, same meta file; only the restart's env differed.
#
# The pid is chosen by CARRYING THE RECIPE, not by being the oldest: `vllm serve`'s own environment holds all 25
# R9K_/R9700_ names on this box, while `VLLM::EngineCore` and `VLLM::Worker_TPn` each hold 6. So "the oldest vLLM
# process" is six names short, and a harvest of six is what the tool then reports as twenty differences. ENGINE_PID
# overrides the search (tests name their fake engine); WEBUI_HARVEST=0 skips the whole block, notes included --
# the header's "to say nothing" is a promise the first cut of this block broke.
HARVEST_PID=; HARVESTED=0; HARVEST_NAMES=
if [ "${WEBUI_HARVEST:-1}" != 0 ]; then
  HARVEST_PID=${ENGINE_PID:-}
  if [ -z "$HARVEST_PID" ]; then
    BEST=-1
    for p in $(pgrep -f 'vll[m] serve|VLLM[::]' 2>/dev/null || true); do
      n=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -cE '^(R9K_|R9700_)' || true)
      if [ "${n:-0}" -gt "$BEST" ]; then BEST=${n:-0}; HARVEST_PID=$p; fi
    done
    [ "$BEST" -gt 0 ] || HARVEST_PID=
  fi
  if [ -n "$HARVEST_PID" ] && [ -r "/proc/$HARVEST_PID/environ" ]; then
    while IFS= read -r -d '' kv; do
      case "$kv" in
        R9K_*|R9700_*)
          k=${kv%%=*}
          [ -n "${!k:-}" ] && continue        # a typed value, or the machine-local file, wins over the engine's
          export "$kv"
          HARVESTED=$((HARVESTED + 1))
          HARVEST_NAMES="${HARVEST_NAMES}${HARVEST_NAMES:+ }$k"
          ;;
      esac
    done < "/proc/$HARVEST_PID/environ"
  fi
  if [ "$HARVESTED" -gt 0 ]; then
    echo "  note: harvested $HARVESTED R9K_/R9700_ knob(s) from engine pid $HARVEST_PID, so this Monitor answers for"
    echo "        the engine's own recipe:$HARVEST_NAMES"
  elif [ -n "$HARVEST_PID" ] && [ ! -r "/proc/$HARVEST_PID/environ" ]; then
    echo "  note: engine pid $HARVEST_PID has no readable /proc/$HARVEST_PID/environ -- nothing was harvested, and a"
    echo "        sidecar restarted by hand keeps the restart shell's env for tools/recipe-check.py to read"
  elif [ -n "$HARVEST_PID" ]; then
    echo "  note: engine pid $HARVEST_PID carried no R9K_/R9700_ name this Monitor was missing"
  else
    echo "  note: no vllm process found to harvest an env from (WEBUI_HARVEST=0 to say nothing) -- a Monitor restarted"
    echo "        by hand keeps the restart shell's env, and tools/recipe-check.py will read that as a mismatch"
  fi
fi
# MARK:harvest-end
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
  # A preview must not touch state -- the rule serve/native.sh learned the hard way. Without this branch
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
