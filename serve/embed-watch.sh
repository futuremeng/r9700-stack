#!/bin/bash
# serve/embed-watch.sh - start (or stop) the embedding sidecar's Monitor: serve/embed-watch.py on WPORT.
# Observe only, like webui.sh's default mode: it GETs :8090/health and :8090/metrics every POLL_S and reads
# /proc -- nothing is written, nothing sits in the inference path. The page's first card is the memory
# pressure the GGUF's mmap must not add (notes/load-oom-svm-wedge.md); the second is llama.cpp's own
# /metrics deltas; the third is embed.sh's recipe, read from its ${VAR:=default} lines.
#
#   bash serve/embed-watch.sh                  # watch the embedder (:8090) from :8091
#   WATCH_OF=rerank bash serve/embed-watch.sh  # watch the reranker (:8092) from :8093
#   STOP=1 bash serve/embed-watch.sh           # stop it
#   DRY=1  bash serve/embed-watch.sh           # print what would start, start nothing
#   FORE=1 bash serve/embed-watch.sh           # foreground
# Knobs: WATCH_OF=embed|rerank (WHICH serve this page observes; the default is embed), WATCH_BIND (loopback
#        default, same chain as webui.sh: flag > LOCAL_ENV's EMBED_WATCH_BIND > repo default), POLL_S, KEY,
#        LOCAL_ENV, LOG, and the two map knobs EMBED_WATCH_PORT (this page) / EMBED_PORT (the serve) if you
#        need to move a row -- but see the note under WATCH_OF: naming the reranker's port here moves the
#        embedder's row, which is exactly the kind of thing serve/lib/ports.sh now refuses.
# The machine-local file FIRST: it is where this box says where things live, and it stays a DEFAULT --
# what the caller exported wins over it (serve/lib/localenv.sh, and the same order setup.py reads).
# Sourcing it below a `${NAME:-default}` line makes the script's own default an override: gateway.sh's
# GATEWAY_PORT and embed.sh's LLAMA_SERVER were both frozen before the file ever got a vote.
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/localenv.sh"
. "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/lib/ports.sh"
# One watcher per SERVE, named by which serve it watches rather than by a port typed at the call: the old
# recipe (`EMBED_PORT=8092 WATCH_PORT=8093 bash serve/embed-watch.sh`) moved the EMBED row onto the reranker's
# port and the map rightly calls that a collision. WATCH_OF=rerank says what the recipe meant and keeps every
# row where the door, the launcher and the Monitor all expect it.
WATCH_OF=${WATCH_OF:-embed}
case "$WATCH_OF" in
  embed)  SERVE_PORT=$(r9k_port EMBED);  WPORT=$(r9k_port EMBED_WATCH) ;;
  rerank) SERVE_PORT=$(r9k_port RERANK); WPORT=$(r9k_port RERANK_WATCH) ;;
  *) echo "serve/embed-watch.sh: WATCH_OF takes embed or rerank (got $WATCH_OF)" >&2; exit 1 ;;
esac
r9k_port_check >/dev/null || r9k_port_refuse "serve/embed-watch.sh WATCH_OF=$WATCH_OF"
LOCAL_ENV=${LOCAL_ENV:-$HOME/.config/r9700-stack/native.env}
BIND=${WATCH_BIND:-${EMBED_WATCH_BIND:-127.0.0.1}}
LOG=${WATCH_LOG:-$HOME/logs/embed-watch-$WPORT.log}; mkdir -p "$(dirname "$LOG")"
DIR=$(dirname "$(realpath "$0")")
PAT="embed-watch.py --port $WPORT"

if [ "${STOP:-0}" = 1 ]; then
  pkill -f "$PAT" && echo "stopped the embedding monitor on $WPORT" || echo "nothing running on $WPORT"
  exit 0
fi

ARGS=(--port "$WPORT" --bind "$BIND" --embed "http://127.0.0.1:$SERVE_PORT")
[ -n "$POLL_S" ] && ARGS+=(--poll "$POLL_S")
[ -n "$KEY" ]    && ARGS+=(--key "$KEY")
ARGS+=(--launcher "$DIR/embed.sh")

if [ "${DRY:-0}" = 1 ]; then echo "launch: python3 $DIR/embed-watch.py ${ARGS[*]}  (log: $LOG)"; exit 0; fi

# one page per port, said out loud, and AFTER the DRY preview: a second instance dies in the bind while the
# health loop below sees the FIRST one answering /health and prints "up: pid <dead>" -- the rc=0
# congratulation serve/embed.sh recorded on 2026-11-15, and the reason serve/sidecars.sh checks before it
# launches anything.
ALREADY=$(pgrep -f "$PAT" 2>/dev/null | head -1)
if [ -n "$ALREADY" ]; then
  echo "already running on :$WPORT (pid $ALREADY) -- not starting a second one that cannot bind the port"
  echo "  restart it with: STOP=1 bash serve/embed-watch.sh && bash serve/embed-watch.sh"
  exit 0
fi

echo "launch: python3 $DIR/embed-watch.py ${ARGS[*]}  (log: $LOG)"
[ "${FORE:-0}" = 1 ] && exec python3 "$DIR/embed-watch.py" "${ARGS[@]}"
nohup python3 "$DIR/embed-watch.py" "${ARGS[@]}" >>"$LOG" 2>&1 &
PID=$!
for i in $(seq 1 10); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$WPORT/health" 2>/dev/null) || true
  [ "$code" = 200 ] && break
  kill -0 $PID 2>/dev/null || { echo "died during startup, see $LOG" >&2; tail -5 "$LOG" >&2; exit 1; }
  sleep 1
done
[ "$code" = 200 ] || { echo "not healthy after 10 s, see $LOG" >&2; exit 1; }
echo "embedding monitor up: pid $PID on http://$BIND:$WPORT/  (observing :$SERVE_PORT; STOP=1 to stop)"
