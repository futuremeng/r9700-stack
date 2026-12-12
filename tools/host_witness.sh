#!/usr/bin/env bash
# host_witness.sh -- the HOST, sampled beside a window, because the last arm died on the host and the gate that
# reported it named a device.
#
#     tools/host_witness.sh [OUT]            # OUT: file, or stdout when empty
#     EVERY=10 N=0 tools/host_witness.sh ~/logs/hostmem-q4lora4s.txt
#
# Measured 2026-12-12, window q4lora4r1-074828 (TP4, one adapter at r=32, NOT sharded): "Worker proc VllmWorker-2
# died unexpectedly (exit code: -9)" during "Capturing decode CUDA graphs (FULL)", and the witness read
# shared=75 GiB of a 93 GiB box. -9 is the OOM killer, and nothing the window printed said so: the four gates that
# counted their rows said FAILED, the boot said NOT UP, and "000" travelled all the way into the receipt. The card
# had room -- the same arm logged "Available KV cache memory: 13.72 GiB" a minute earlier -- so the witness of the
# thing that was actually scarce was never taken, twice, in the same run.
#
# The field names are the ones ~/logs/hostmem-q4lora4.txt and ~/logs/hostmem2-q4lora4tp2.txt already use
# (meminfoShmem / avail / shmfile / memfd / rss_all), so this run's lines sit beside those two's. used/free/swap/
# epoch are added, because "shared" alone cannot say whether the box was full: production at rest reads
# shared=54-57 GiB with the engine up, and a number that large is normal here, not a symptom.
#
# Everything comes off ONE file where meminfo has it, rather than off `free`'s rounded output, so a line and a grep
# of the same moment agree.
set -uo pipefail

MEMINFO=${MEMINFO:-/proc/meminfo}
SHM=${SHM:-/dev/shm}
EVERY=${EVERY:-10}         # seconds between lines
N=${N:-0}                  # samples; 0 = until killed (the operator or the window stops it)
OUT=${1:-}

gib() { awk -v n="$1:" '$1==n{printf "%d", $2/1048576}' "$MEMINFO"; }

memfd_count() { find /proc/[0-9]*/fd -lname 'memfd:*' 2>/dev/null | wc -l; }

rss_all() { ps -eo rss= 2>/dev/null | awk '{s+=$1} END{printf "%d", s/1048576}'; }

shm_mb() { du -sm "$SHM" 2>/dev/null | awk '{print $1}'; }

# "used" in FREE'S convention, and the difference matters on this box: util-linux counts Shmem as USED, while
# total-free-Cached-Buffers does not (and /proc/meminfo's Cached already includes Shmem, so subtracting it puts the
# very bytes under suspicion back into "reclaimable"). Measured 2026-12-12 on the same second: total 93, free 1,
# Cached 74.9, Shmem 54.6 -> free says used=71, the other formula says used=18. The sharded arm's question is whether
# shared grows, so used has to mean what a reader checking `free` beside this line means.
kb() { awk -v n="$1:" '$1==n{print int($2)}' "$MEMINFO"; }
# Converted ONCE at the end: subtracting field-by-field in GiB truncated five terms and read used=72 where free's own
# line said 71, which is the sort of difference a reader then has to go and explain.
used_of() { echo $(( $(kb MemTotal) - $(kb MemFree) - $(kb Cached) - $(kb Buffers) - $(kb SReclaimable) + $(kb Shmem) )) | awk '{printf "%d", $1/1048576}'; }

sample() {
  local now shmem avail total free_ used sw
  now=$(date +%s)
  shmem=$(gib Shmem)
  avail=$(gib MemAvailable)
  total=$(gib MemTotal)
  free_=$(gib MemFree)
  sw=$(( $(gib SwapTotal) - $(gib SwapFree) ))
  used=$(used_of)
  printf '%s meminfoShmem=%sG avail=%sG shmfile=%sM memfd=%s rss_all=%sG used=%sG free=%sG swap=%sG epoch=%s\n' \
    "$(date +%H:%M:%S)" "$shmem" "$avail" "$(shm_mb)" "$(memfd_count)" "$(rss_all)" \
    "$used" "$free_" "$sw" "$now"
}

[ -r "$MEMINFO" ] || { echo "host_witness: no readable $MEMINFO (MEMINFO= names one)" >&2; exit 4; }

emit() { if [ -n "$OUT" ]; then printf '%s\n' "$1" >> "$OUT"; else printf '%s\n' "$1"; fi; }   # a bare `>> ""` is a
                                                                                               # "No such file" per line

emit "# $(date '+%F %T')  meminfo=$MEMINFO shm=$SHM every=${EVERY}s n=${N} (n=0: until killed)"
emit "# baseline while production ran, same file: meminfoShmem=54-57G avail=21G; the -9 kill's witness read 75G"

i=0
while :; do
  emit "$(sample)"
  i=$(( i + 1 ))
  [ "$N" -gt 0 ] && [ "$i" -ge "$N" ] && break
  sleep "$EVERY"
done