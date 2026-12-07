#!/bin/bash
# serve/lib/after-up.sh -- the one place that decides whether a launch owes the CPU sidecar group, and brings
# the group up when it does.
#
# WHY THIS FILE EXISTS. serve/cpu-sidecars.md states the ordering rule in both directions: up, engine first and
# the CPU serves after it reaches serving; down, monitors, door, sidecars, engine. serve/sidecars.sh implements
# the up half -- it is the thing that waits for /health -- but nothing was calling it except setup.py's step e.
# Every hand-started path ended somewhere else:
#
#   serve/native.sh          ends in `exec vllm serve`, so nothing it starts can come after the engine
#   serve/serve.sh           ends after the Monitor page; the container is already up
#   bench/relaunch.sh        waits for the load line, prints fingerprints, runs probe32 -- and stops there
#   stop.sh                  takes the group down (the down half was never the problem)
#
# So a launch by native.sh came up with the engine, the Monitor page, and NO embed/rerank/perception, while
# sidecars.sh's own header claimed "a hand-started launch gets the same line printed at the end of its own
# output". That claim was stale for four launchers. This file is what makes it true, and the check in
# tests/test_sidecars.py is what keeps it true: every entry point names this file.
#
#   usage: bash serve/lib/after-up.sh [label]
#          AFTER_UP_FOREGROUND=1 ...   run the group in this shell instead of detaching (relaunch.sh wants this:
#                                      it is already past /health and its caller is waiting)
#          AFTER_UP_MODE=detach        the default: a detached waiter that polls /health itself
#
# Knobs (all inherited by serve/sidecars.sh, which stays the authority on WHAT comes up):
#   SIDECARS=off | NOSIDECARS=1   no group. This file says so on one line and exits 0 -- a launch must not
#                                 inherit a failure from a sidecar nobody asked for.
#   DRY=1 / METAONLY=1            no group. A preview writes nothing, and a preview that occupies a port makes
#                                 the next real launch find it taken (the 2026-11-04 lesson, native.sh).
#   AFTER_UP_DELAY=3              s before the detached waiter starts looking; sidecars.sh waits for /health on
#                                 its own with SIDECARS_WAIT (default 240 s), so this is only about not racing
#                                 the engine's own startup for CPU while the checkpoint is still loading
#   AFTER_UP_LOG=path             where the group's output goes (default $HOME/logs/sidecars-<label>.log)
#   AFTER_UP_LOCKDIR=path         where the one-waiter-per-box lock lives
#
# THE LOCK. Four ranks, one box, and a launcher that can be run twice by hand: two waiters both answering
# /health would each start the group and the second would fight the first for the same core ranges. The lock is
# a mkdir, which is atomic on every filesystem this repo runs on and needs no daemon to clean up after itself;
# a stale lock older than AFTER_UP_STALE (default 900 s) is taken over rather than honoured, because a box that
# hard-reset mid-launch has no other way out.
set -uo pipefail

HERE=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)
ROOT=$(dirname "$(dirname "$HERE")")
LABEL=${1:-${AFTER_UP_LABEL:-launch}}
LOG=${AFTER_UP_LOG:-$HOME/logs/sidecars-$LABEL.log}
LOCKDIR=${AFTER_UP_LOCKDIR:-$HOME/.r9700-after-up}
STALE=${AFTER_UP_STALE:-900}
mkdir -p "$(dirname "$LOG")" 2>/dev/null

say() { printf '  after-up: %s\n' "$*"; }

# ---- should this launch bring the group up at all?
if [ "${DRY:-0}" = 1 ] || [ "${METAONLY:-0}" = 1 ]; then
  say "skipped: a preview (${DRY:+DRY}${METAONLY:+METAONLY}) starts nothing -- see serve/sidecars.sh DRY=1 for the plan"
  exit 0
fi
if [ "${SIDECARS:-auto}" = off ] || [ "${NOSIDECARS:-0}" = 1 ]; then
  say "skipped: ${NOSIDECARS:+NOSIDECARS=1}${NOSIDECARS:-}SIDECARS=${SIDECARS:-off}. By hand: bash serve/sidecars.sh"
  exit 0
fi
if [ ! -f "$ROOT/serve/sidecars.sh" ]; then
  say "skipped: no serve/sidecars.sh under $ROOT (a partial checkout); by hand: bash serve/sidecars.sh"
  exit 0
fi

# ---- the lock
LOCK="$LOCKDIR/$LABEL.lock"
mkdir -p "$LOCKDIR" 2>/dev/null
if ! mkdir "$LOCK" 2>/dev/null; then
  age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || stat -f %m "$LOCK" 2>/dev/null || echo 0) ))
  if [ "$age" -lt "$STALE" ]; then
    say "already running for '$LABEL' (lock $LOCK, ${age}s old); its log is $LOG"
    exit 0
  fi
  rmdir "$LOCK" 2>/dev/null && mkdir "$LOCK" 2>/dev/null \
    && say "took over a stale lock (${age}s > ${STALE}s)"
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

{
  echo "== after-up '$LABEL' at $(date -u +%FT%TZ) from ${BASH_SOURCE[0]}"
  echo "== engine: http://127.0.0.1:${PORT:-8180}   group: ${SIDECARS:-auto}"
} >>"$LOG"

# ---- run it
if [ "${AFTER_UP_FOREGROUND:-0}" = 1 ]; then
  bash "$ROOT/serve/sidecars.sh" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  say "group bring-up finished (exit $rc), log $LOG"
  exit "$rc"
fi

# Detached: the launcher may exec (native.sh) or return (serve.sh) the moment this runs, so the waiter has to
# outlive its parent. setsid where it exists, nohup + disown where it does not.
(
  sleep "${AFTER_UP_DELAY:-3}"
  echo "-- waiting for the engine's /health, then bringing up: ${SIDECARS:-auto}"
  bash "$ROOT/serve/sidecars.sh"
  rc=$?
  echo "-- sidecars.sh exited $rc at $(date -u +%FT%TZ)"
  [ "$rc" != 0 ] && echo "-- the group is not fully up; STATUS: bash serve/sidecars.sh STATUS  (fix: $LOG)"
  rmdir "$LOCK" 2>/dev/null
) >>"$LOG" 2>&1 &
waiter=$!
disown "$waiter" 2>/dev/null || true

say "the CPU sidecar group comes up after /health, detached (pid $waiter), log $LOG"
say "  what is in the group:  bash serve/sidecars.sh STATUS      what actually came up: tail -40 $LOG"
exit 0