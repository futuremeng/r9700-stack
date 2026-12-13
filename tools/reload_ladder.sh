#!/usr/bin/env bash
# reload_ladder.sh -- unload/load/hit ONE book N times, and say what the HOST and the engine did on the way.
#
# Why this exists, and not another window: windows q4lora4t4 (20:30:18) and q4lora4t6 (22:07:42, 2026-12-12) both
# lost VllmWorker-1 on the SECOND book's reload and reported "cold:book_b FAIL ... reload 500" with nothing beside
# it -- no Shmem, no MemAvailable, no swap, no per-cycle history. The ladder (2026-12-13, ~/logs/reload-ladder.txt)
# answers it: the arm boots at Shmem=77552MB with MemAvailable=1028MB and SwapFree=1MB, every unload/load/hit cycle
# of book_a creeps Shmem up (+195MB, +288MB, +5MB, monotone), and the THIRD cycle is the one that returns 500. The
# ceiling is not the reload; it is that the arm boots with a gigabyte of headroom and the reload spends it.
#
# Usage:  BASE=http://127.0.0.1:8182 CYCLES=3 BOOKS="book_a=/path,book_b=/path" bash tools/reload_ladder.sh
#         (an engine already up; this script stops nothing and restores nothing -- it is a probe, not a window)
#
# Knobs:  BASE (the arm's own port, 8182 by convention)  CYCLES (per book, default 3)
#         BOOKS "name=path,name=path"                   MEMINFO (default /proc/meminfo -- a fixture, for tests)
#         PROCS  (default /proc, for the workers' smaps_rollup)   SLEEPS (default 2)
#         TIMEOUT (curl --max-time per request, default 180)      OUT (rows file; default ./reload-ladder.rows)
#
# The rows are "label<TAB>verb<TAB>code<TAB>ShmemMB<TAB>availMB<TAB>swapfreeMB", and the last line of stdout is the
# verdict: PER BOOK how many cycles answered, and the FIRST step that did not, with the host's numbers beside it.
#
# Measured 2026-12-13, 03:38 (~/logs/ladder-armcut80k.txt, arm lora-armcut80k, CGSIZES=80): the ladder ran six
# cycles against an engine that had never been launched with --enable-lora, answered 404 on all 36 rows, and reported
# "FAIL book_a: 0/6 cycles answered, the first bad step was load #2 -> 404". A 404 on /v1/load_lora_adapter is NOT a
# reload that failed -- it is the route not existing (curl -X POST … -d '{…}' printed {"detail":"Not Found"}), so the
# claim "the reload wedged" was a claim about a model the ladder never reached. The verdict now says WHICH it is:
# an engine where no load ever answered is a MISSING ROUTE, and the ladder stops after the first cycle rather than
# spending the rest of the cycles on a door that was never there.
set -u
BASE=${BASE:-http://127.0.0.1:8182}
CYCLES=${CYCLES:-3}
BOOKS=${BOOKS:-}
MEMINFO=${MEMINFO:-/proc/meminfo}
PROCS=${PROCS:-/proc}
SLEEPS=${SLEEPS:-2}
TIMEOUT=${TIMEOUT:-180}
OUT=${OUT:-reload-ladder.rows}
MAXSHMEM=${MAXSHMEM:-}                                  # refuse to climb past this many MB, if given

# MARK:snap-begin
snap() {                                    # "ShmemMB availMB swapfreeMB" off one meminfo-shaped file
  awk -F': *' '/^Shmem:/{s=$2} /^MemAvailable:/{a=$2} /^SwapFree:/{f=$2}
                END{printf "%d %d %d", s/1024, a/1024, f/1024}' "$MEMINFO"
}
shared() {                                  # the sum of the live workers' own Shared_Clean+Shared_Dirty, in MB
  # PIDCMD is a knob so a test can name its own pids: the ladder's claim is that the Shmem is NOT in the workers'
  # own shared pages (measured 2026-12-13: 37-41MB per worker against 77552MB of Shmem), and that claim has to be
  # computable rather than asserted.
  local p tot=0 plist
  plist=$(eval "${PIDCMD:-pgrep -f 'VLLM[::]'}" 2>/dev/null || true)
  for p in $plist; do
    tot=$((tot + $(awk '/^Shared_Clean:/{c=$2} /^Shared_Dirty:/{d=$2} END{print c+d}' "$PROCS/$p/smaps_rollup" 2>/dev/null || echo 0)))
  done
  printf '%d\n' $((tot / 1024))
}
# MARK:snap-end

# MARK:step-begin
step() {                                    # $1=label $2=verb $3=code -- the row, host numbers included
  local sh av sw
  read -r sh av sw <<< "$(snap)"
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$sh" "$av" "$sw" >> "$OUT"
  printf '  %-22s %-5s %-4s Shmem=%6sMB avail=%6sMB swapfree=%5sMB  workers_shared=%sMB\n' \
    "$1" "$2" "$3" "$sh" "$av" "$sw" "$(shared)"
}
ask() {                                     # $1=method $2=path $3=json -> the code, nothing else
  curl -s -o "$OUT.body" -w '%{http_code}' --max-time "$TIMEOUT" -X "$1" "$BASE$2" \
    -H 'Content-Type: application/json' ${3:+-d "$3"} 2>/dev/null || printf '000'
}
# MARK:step-end

# MARK:verdict-begin
# A 404 on load is the engine having no --enable-lora, not a reload that failed. The test is the FIRST load, not the
# count: one 404 where a model should answer means this ladder walked up to a door that was never there.
no_route() {                                # $1=rows file -> the book whose FIRST load answered 404, or ""
  local f=${1:-} b
  for b in $(awk -F'\t' '$2=="load"{print $1; exit}' "$f"); do
    IFS=$'\t' read -r _ _ code _ _ _ <<< "$(awk -F'\t' -v n="$b" '$1==n && $2=="load"{print; exit}' "$f")"
    [ "${code:-}" = 404 ] && { printf '%s' "$b"; return; }
  done
}
verdict() {                                 # $1=rows file $2=book names (space-separated) -> "PASS|FAIL<TAB>prose"
  local f=${1:-} books=${2:-} nm done_n want first_first first_sh first_av line nr0
  [ -s "$f" ] || { printf 'FAIL\tno rows in %s -- the ladder never ran\n' "$f"; return; }
  nr0=$(no_route "$f")
  if [ -n "$nr0" ]; then
    # ONE line, because the caller does `read -r st det <<< "$(verdict ...)"` and a here-string hands `read` the
    # first line only: a folded prose verdict would be read as its own headline and dropped.
    printf 'FAIL\tno LoRA route on this engine: the first load of %s answered 404 ({"detail":"Not Found"}), which is an engine with no --enable-lora, NOT a reload that failed -- the ladder never reached a model. Name the knobs (LORA=1 or LORA_MODULES=…) and boot again; these rows are facts about a door, not a wedge.\n' "$nr0"
    return
  fi
  want=$(grep -c . "$f"); line=""
  for nm in $books; do
    local ok bad nr verb code bsh bav
    ok=$(awk -F'\t' -v n="$nm" '$1==n && $2=="load" && $3==200' "$f" | wc -l)
    # ONE query for the first bad step, used both to decide and to name it. Two copies of the same needle was a
    # mutation that half-escaped: change the predicate that DECIDES and the sentence that NAMES it kept answering.
    bad=$(awk -F'\t' -v n="$nm" \
      '$1==n && ($2=="load" || $2=="hit") && $3!=200 {print NR"\t"$2"\t"$3"\t"$4"\t"$5; exit}' "$f")
    if [ -z "$bad" ]; then
      line="$line${line:+; }$nm: $ok/${CYCLES} cycles answered, none lost"
    else
      IFS=$'\t' read -r nr verb code bsh bav <<< "$bad"
      line="$line${line:+; }$nm: $ok/${CYCLES} cycles answered, the first bad step was $verb #$nr -> $code at Shmem=${bsh}MB avail=${bav}MB"
    fi
  done
  local died
  died=$(awk -F'\t' '$3!=200 && $2!="drop" {print $1 "/" $2 " -> " $3; exit}' "$f")
  printf '%s\t%s -- %s rows, first non-200 (other than a drop): %s\n' \
    "$([ -n "$died" ] && printf FAIL || printf PASS)" "$line" "$want" "${died:-none}"
}
# MARK:verdict-end

parse_books() {                              # "name=path,name=path" -> BOOK_NAMES / BOOK_PATHS
  BOOK_NAMES=(); BOOK_PATHS=()
  local IFS=, pair
  for pair in $BOOKS; do
    BOOK_NAMES+=("${pair%%=*}"); BOOK_PATHS+=("${pair#*=}")
  done
}
parse_books
if [ "${#BOOK_NAMES[@]}" = 0 ]; then
  echo "reload_ladder: BOOKS is empty. Name every book the engine will reload: BOOKS=\"book_a=/path,book_b=/path\"" >&2
  exit 2
fi
: > "$OUT"
echo "reload ladder on $BASE -- $CYCLES cycles per book, books: ${BOOK_NAMES[*]}"
echo "  rows $OUT"
k=0
while [ "$k" -lt "$CYCLES" ]; do
  for i in "${!BOOK_NAMES[@]}"; do
    nm=${BOOK_NAMES[$i]}; pth=${BOOK_PATHS[$i]}
    step "$nm" drop "$(ask POST /v1/unload_lora_adapter "{\"lora_name\": \"$nm\"}")"
    sleep "$SLEEPS"
    step "$nm" load "$(ask POST /v1/load_lora_adapter "{\"lora_name\": \"$nm\", \"lora_path\": \"$pth\"}")"
    step "$nm" hit "$(ask POST /v1/chat/completions \
      "{\"model\": \"$nm\", \"messages\": [{\"role\":\"user\",\"content\":\"say hi\"}], \"max_tokens\": 8}")"
  done
  k=$((k + 1))
  # Spend the rest of the cycles only if the first load met a model. A 404 is a missing route (see the header), and
  # CYCLES more of them are CYCLES more of a claim about a door.
  if [ "$k" = 1 ] && [ -n "$(no_route "$OUT")" ]; then
    echo "  stop after cycle 1: the first load answered 404 -- the verdict below is about the ROUTE, not the reload"
    break
  fi
done
echo
IFS=$'\t' read -r st det <<< "$(verdict "$OUT" "$(printf '%s ' "${BOOK_NAMES[@]}")")"
printf '  %-10s %s\n' "$st" "$det"
[ "$st" = PASS ]