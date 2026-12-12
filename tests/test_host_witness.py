#!/usr/bin/env python3
"""tools/host_witness.sh's own checks -- host-safe: it reads /proc, runs nothing, and the one loop it starts is
bounded by N.

Why this tool exists: window q4lora4r1-20261212-074828 (TP4, one r=32 adapter, unsharded) died with "Worker proc
VllmWorker-2 died unexpectedly (exit code: -9)" during "Capturing decode CUDA graphs (FULL)" while the witness read
shared=75 GiB of a 93 GiB box. -9 is the OOM killer; the card had room ("Available KV cache memory: 13.72 GiB" a
minute earlier); and nothing the window printed said which of the two was short. The gate that counted its rows said
FAILED and the receipt carried "000" -- the symptom, twice, in one run.

What is guarded here, and why each check is non-vacuous:
  * the FIELD NAMES, which are the ones ~/logs/hostmem-q4lora4.txt and hostmem2-q4lora4tp2.txt already use, so this
    run's lines sit beside those two's rather than beside a new convention nobody can diff against;
  * "used" in FREE'S convention -- util-linux counts Shmem as used, and /proc/meminfo's Cached already includes
    Shmem, so total-free-Cached-Buffers silently returns the bytes under suspicion to "reclaimable" (measured on the
    same second: free says 71, that formula says 18). The recomputation below is the test's own, in kB, not a
    transcription of what the tool printed;
  * the two bugs of the first draft, each of which cost a run: `>> "$OUT"` with OUT empty ("No such file" per line),
    and `echo ... | emit` feeding a `$1` function over stdin (unbound variable, twice per line).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/host_witness.sh"
SRC = TOOL.read_text()
fails = 0


def ck(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name + (f"  [{extra}]" if not cond and extra else ""))
    if not cond:
        fails += 1


def run(env=None, args=None, timeout=60):
    e = dict(os.environ)
    e.pop("MEMINFO", None); e.pop("SHM", None); e.pop("OUT", None)
    e.update(env or {})
    try:
        return subprocess.run(["bash", str(TOL)] + (args or []), capture_output=True, text=True, timeout=timeout,
                              env=e)
    except subprocess.TimeoutExpired as ex:      # a HUNG tool is not a green one, and a bare TimeoutExpired in a
        dec = lambda b: b.decode() if isinstance(b, bytes) else (b or "")   # traceback names no check, so the timeout
        class R:                                 # becomes rc=124 and a line that says which run hung. The decode is
            pass                                 # not decoration: subprocess.run hands back BYTES from
            pass                                 # TimeoutExpired even under text=True, and `l.startswith("#")` on
        r = R()                                  # bytes died with a TypeError that took the whole suite down.
        r.returncode, r.stderr = 124, "TIMEOUT after %ss: %s" % (timeout, " ".join(map(str, ["bash", str(TOL)] + (args or []))))
        r.stdout = dec(ex.stdout)
        return r


TOL = TOOL
NAMED_TIMEOUT = "TIMEOUT after"

MEM = """MemTotal:        97768340 kB
MemFree:           2082096 kB
MemAvailable:    22682772 kB
Buffers:           1048576 kB
Cached:          78643200 kB
SReclaimable:      1048576 kB
SwapTotal:        7340032 kB
SwapFree:         2097152 kB
Shmem:           57499196 kB
"""
FAKE = Path("/tmp/r9k-host-witness.meminfo")
FAKE.write_text(MEM)
K = lambda name: int(re.search(rf"^{name}:\s*(\d+) kB", MEM, re.M).group(1))     # noqa: E731  -- the test's own
r = run({"MEMINFO": str(FAKE), "SHM": "/dev/shm", "EVERY": "1", "N": "2"})
lines = [l for l in r.stdout.splitlines() if not l.startswith("#")]
ck("the file exists, is a script, and two bounded samples came back at rc=0",
   TOOL.exists() and r.returncode == 0 and len(lines) == 2, f"rc={r.returncode} lines={len(lines)}")

FIELDS = ["meminfoShmem=", " avail=", " shmfile=", " memfd=", " rss_all=", " used=", " free=", " swap=", " epoch="]
ck("the line carries the field names the two existing witness files use, in that order, plus what a `free` reader "
   "wants beside them",
   bool(lines) and all(f in lines[0] for f in FIELDS)
   and [lines[0].index(f) for f in FIELDS] == sorted(lines[0].index(f) for f in FIELDS), lines[0][:120])
old = (Path.home() / "logs/hostmem2-q4lora4tp2.txt")
ck("...and the names really are the old files' (so a diff between this run and that one is a diff)",
   old.exists() and all(f in old.read_text().splitlines()[0] for f in FIELDS[:5]), str(old))

want_used = (K("MemTotal") - K("MemFree") - K("Cached") - K("Buffers") - K("SReclaimable") + K("Shmem")) // 1048576
want_shmem, want_avail, want_free = K("Shmem") // 1048576, K("MemAvailable") // 1048576, K("MemFree") // 1048576
want_swap = (K("SwapTotal") - K("SwapFree")) // 1048576
got = dict((k, int(v)) for k, v in re.findall(r"(meminfoShmem|avail|used|free|swap)=(\d+)G", lines[0]))
ck("every number is recomputed off the meminfo this test wrote, not transcribed from the tool",
   got == {"meminfoShmem": want_shmem, "avail": want_avail, "used": want_used, "free": want_free, "swap": want_swap},
   f"{got} vs shmem={want_shmem} avail={want_avail} used={want_used} free={want_free} swap={want_swap}")
ck("and `used` is FREE'S convention: Shmem counts as used, so a box full of shared memory reads full",
   want_used > 2 * want_free and f"used={want_used}G" in lines[0] and "used=0G" not in lines[0],
   f"used={want_used} free={want_free} -- subtracting Shmem here would have reported a full box as empty")

ck("no 'No such file' and no 'unbound variable' on either path (file OUT, or stdout)",
   "No such file" not in r.stderr and "unbound" not in r.stderr, r.stderr[:160])
o = Path("/tmp/r9k-host-witness.out")
o.unlink(missing_ok=True)
r2 = run({"MEMINFO": str(FAKE), "SHM": "/dev/shm", "EVERY": "1", "N": "2"}, [str(o)])
ck("OUT is honoured, header included, so a witness travels with its own knobs",
   r2.stdout == "" and o.exists() and " meminfo=" in o.read_text() and "n=2 " in o.read_text()
   and len([l for l in o.read_text().splitlines() if re.match(r"\d\d:\d\d:\d\d ", l)]) == 2,
       r2.stderr[:160] or (o.read_text()[:160] if o.exists() else "no file"))
r3 = run({"MEMINFO": "/tmp/r9k-host-witness-nope", "EVERY": "1", "N": "1"})
ck("an unreadable meminfo is rc=4 naming the file, rather than a line of zeros",
   r3.returncode == 4 and "no readable" in r3.stderr and "meminfoShmem" not in r3.stdout,
   f"rc={r3.returncode} {r3.stderr[:90]}")
ck("N bounds the loop in the loop, not in the caller's patience",
   re.search(r'(?m)^i=0\nwhile', SRC) is not None and re.search(r'\$i" -ge "\$N"', SRC) is not None
   and '[ "$N" -ge' not in SRC,
   SRC[:0] or "the guard moved")
ck("the header says what was sampled, so a line can be told from another box's",
   "# " in r.stdout.splitlines()[0] and "meminfo=/tmp/r9k-host-witness.meminfo" in r.stdout, r.stdout[:90])

print(("PASS" if fails == 0 else f"FAIL ({fails})") + f" ({fails} failing)")
sys.exit(1 if fails else 0)