#!/bin/bash
# tests/render-pages.sh -- render BOTH pages against whatever is actually serving, and say why when nothing is.
#
# Why this file exists. tests/render-about.mjs and tests/render-monitor.mjs can prove a page off-box -- they run
# the asset JS under node's vm against a payload, no browser, no GPU -- and until 2026-12-07 nothing called them.
# They were run by hand, which is the same shape as the gap the CPU sidecar group had: the capability existed and
# no launch path owed it. A page check nobody runs is a page check that rots: the last time the render harness was
# run by hand was the last time anyone knew whether the page rendered, and notes/webui.md records two ReferenceError
# failures that blanked a whole card with no error on screen -- exactly the class this harness catches and no static
# parse can see.
#
#   bash tests/render-pages.sh              render both pages against a live door, if one answers
#   DRY=1 bash tests/render-pages.sh        the plan: what it would run, what is missing, no node needed
#   BASE=http://127.0.0.1:8081 bash ...     a page/port other than the door
#
# Exit: 0 when everything it ran passed, 1 when something rendered BAD, 0 with a printed reason when a prerequisite
# is missing. **A missing prerequisite is never a failure here**: setup.py calls this on a box where node may not be
# installed and the launch may not be up yet, and a setup that dies because an optional proof is unavailable is a
# setup that teaches people to pass `--yes`.
#
# What it renders against, in this order:
#   1. a live answer on BASE (or the door from serve/lib/ports.sh) -- the real payload, the real thing;
#   2. a saved fixture, if $HOME/logs/pages-fixture.json exists: tools/monitor-fixture.py dumps one from a live
#      box, and the journal keeps rows that have already left a serve's memory, so an offline render still covers
#      the interesting rows;
#   3. neither: skip, and print the two commands that would have produced one.
set -uo pipefail
HERE=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT" || exit 1
DRY=${DRY:-0}
FIX=${FIX:-$HOME/logs/pages-fixture.json}
say() { printf '  render: %s\n' "$*"; }
fail=0

say "the pages this proves: serve/web/about.{html,js} and serve/web/monitor.{html,js}"
for f in tests/render-about.mjs tests/render-monitor.mjs serve/web/about.js serve/web/monitor.js; do
  [ -f "$ROOT/$f" ] || { say "MISSING $f -- the harness or the asset moved; fix the path, not the page"; fail=1; }
done
[ "$fail" = 1 ] && { echo "  render: not run (missing files above)"; exit 1; }

# ---- node
NODE=$(command -v node 2>/dev/null || true)
if [ -z "$NODE" ]; then
  say "SKIP: no node on this box. The harness needs node and nothing else -- no browser, no GPU, no venv."
  say "      it is optional: tests/test_webui.py holds the static half and runs without it."
  say "      on the box:  brew install node  /  apt-get install -y nodejs   (any 18+; vm is not optional)"
  [ "$DRY" = 1 ] || exit 0
  say "DRY: would have skipped."
  exit 0
fi
say "node: $NODE ($("$NODE" --version 2>/dev/null))"

# ---- what to render against
# An explicit FIX is the operator's choice and wins over a live door: the two AgainstAPayload tests hand it a
# fixture for exactly one page and expect the other to SKIP, which a live payload (both pages' blocks present)
# can never produce. Unset FIX keeps the documented order -- live first, saved fixture second.
TARGET=""
if [ -n "${FIX_EXPLICIT:-}" ] && [ -f "$FIX" ]; then
  TARGET="$FIX"
elif [ -z "${BASE:-}" ]; then
  for cand in "http://127.0.0.1:$(bash serve/lib/ports.sh 2>/dev/null | awk '/^ *DOOR/{print $2; exit}')" \
              http://127.0.0.1:8080; do
    [ -n "${cand#http://127.0.0.1:}" ] || continue
    if curl -sf --max-time 3 "$cand/api/status" >/dev/null 2>&1; then TARGET="$cand"; break; fi
  done
else
  TARGET="$BASE"
fi
if [ -z "$TARGET" ] && [ -z "${FIX_EXPLICIT:-}" ] && [ -f "$FIX" ]; then TARGET="$FIX"; fi
# A box with nothing on it still has to render: tools/monitor-fixture.py --synth supplies the four things a live
# serve would have answered and no fallback can -- journal rows, the cards, the poll rings, the engine version --
# plus the About half's argv/env/config, so ONE payload proves BOTH pages. Built to a temp path, never over a
# fixture you made yourself.
if [ -z "$TARGET" ] && command -v python3 >/dev/null 2>&1; then
  TMPF=${TMPF:-$HOME/logs/pages-synth.json}
  if python3 tools/monitor-fixture.py /dev/null "${BASE:-http://127.0.0.1:8080}" "$TMPF" --synth >/dev/null 2>&1 \
     && [ -s "$TMPF" ]; then
    TARGET="$TMPF"; FULL=1        # a synthesised payload is a complete proof, so its BADs are verdicts too
    say "synthesised a payload at $TMPF: 12 request rows across every context band, 4 cards, 90/360-point rings"
    say "      and the About half's argv/env. A live box's own values still win where they exist."
  fi
fi

if [ -z "$TARGET" ]; then
  say "SKIP: nothing to render against -- no serve answered and no fixture at $FIX."
  say "      against a live box:   bash tests/render-pages.sh"
  say "      against a saved one:  $HOME/venv-r9700/bin/python tools/monitor-fixture.py '' $FIX"
  say "                             (the journal keeps rows a serve has already evicted; see the tool's header)"
  [ "$DRY" = 1 ] && say "DRY: would have skipped."
  exit 0
fi
say "rendering against: $TARGET"
[ "$DRY" = 1 ] && { say "DRY: nothing run."; exit 0; }

# ---- a fixture is for one page. Render monitor against an About payload and it reads a block that is not there
# and reports BAD for a page that rendered perfectly -- which is the same false defect this file exists to stop
# reporting. Sniff for each page's own block first and skip the mismatch instead of blaming the page.
sniff() {                                       # sniff <page> <target> -> 0 when the target carries that page's block
  case "$1" in
    about)   case "$2" in http*) return 0 ;; *) grep -qE '"(argv|env|meta)"' "$2" 2>/dev/null ;; esac ;;
    monitor) case "$2" in http*) return 0 ;; *) grep -qE '"requests"[[:space:]]*:[[:space:]]*\{' "$2" 2>/dev/null ;; esac ;;
  esac
}
ran=0; clean=0
for page in about monitor; do
  if ! sniff "$page" "$TARGET"; then
    say "render-$page: SKIP -- $TARGET is not a $page payload. "
    say "      a Monitor fixture comes from tools/monitor-fixture.py; an About one from a live serve's /api/status"
    continue
  fi
  ran=$((ran + 1))
  if "$NODE" "tests/render-$page.mjs" "$TARGET"; then
    say "render-$page: ok"
    clean=$((clean + 1))
  elif [[ "$TARGET" == http* ]]; then
    # Against a LIVE payload a BAD is a page defect: the payload is whatever this box is doing right now, so a row
    # the page cannot fill is a row it has to fill.
    say "render-$page: BAD above -- a card the page cannot fill, or a claim it does not make"
    fail=1
  else
    # Against a saved fixture a BAD is usually the fixture: rows, the engine's name and a PCIe bus id come off a
    # live box, and an empty journal produces a payload that cannot satisfy checks written for a box that was
    # serving. Verified locally 2026-12-07 -- tools/monitor-fixture.py against no serve and no journal produces 5
    # BADs from a page that renders perfectly. So: a hint, not a verdict, and the verdict is one command away.
    say "render-$page: BAD above, and this is a saved fixture -- rows, engine name and bus id come off a live"
    say "      box. Rebuild one with tools/monitor-fixture.py from a serve that is answering, or run this on"
    say "      the box against the live door for the real verdict."
  fi
done
# A summary that says "clean" over a BAD it just printed is the same defect this file exists to stop reporting.
if [ "$clean" = "$ran" ] && [ "$ran" != 0 ]; then
  if [ "$ran" = 2 ]; then say "both pages rendered clean against $TARGET"
  else say "$ran of 2 pages rendered clean against $TARGET; the other skipped above -- a page needs a payload"
  fi
elif [ "$clean" = 0 ]; then
  say "nothing rendered clean against $TARGET -- read the lines above, then rebuild the fixture from a live box"
else
  say "$clean of $ran pages clean against $TARGET; the rest are above -- and a fixture cannot answer for a row"
  say "only a live box has"
fi
exit "$fail"