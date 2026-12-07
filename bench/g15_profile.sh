#!/bin/bash
# G15: Profile one decode step under rocprofv3 to get kernel-level time distribution.
# Stops any existing serve, restarts under profiler, runs probes, analyzes.
#
# usage: bash bench/g15_profile.sh
# Output: ~/g15-prof/report.txt with per-family and per-kernel breakdown
# Time: ~6 min (stop + boot + probe + flush + analyze)

set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

P=$HOME/g15-prof
rm -rf "$P"
mkdir -p "$P"

echo "=== G15 Step Profile ==="
echo "Output dir: $P"
echo ""

# --- Stop any existing serve ---
echo "[0/5] Stopping any existing serve..."
pkill -f "vllm serve.*Qwen4" 2>/dev/null || true
sleep 3
# Make sure ports are free
if curl -sf localhost:8180/health >/dev/null 2>&1; then
    echo "      WARNING: port 8180 still responding, force killing..."
    pkill -9 -f "vllm serve" 2>/dev/null || true
    sleep 5
fi
echo "      Done."

# --- Launch serve under rocprofv3 ---
echo ""
echo "[1/5] Launching serve under rocprofv3..."
export PATH="/opt/rocm/bin:$PATH"

rocprofv3 \
    --output-directory "$P/rp" \
    --output-format csv \
    --kernel-trace true \
    --memory-copy-trace true \
    -- \
    bash serve/native.sh > "$P/serve.log" 2>&1 &
ROC_PID=$!

# Wait for healthy
echo "      Waiting for serve to become healthy (up to 6 min)..."
HEALTHY=false
for i in $(seq 1 72); do   # up to 6 min
    sleep 5
    if curl -sf localhost:8180/health >/dev/null 2>&1; then
        HEALTHY=true
        echo "      Healthy after ~$((i*5))s"
        break
    fi
    if ! kill -0 $ROC_PID 2>/dev/null; then
        echo "ERROR: serve process died. Last 30 lines of log:"
        tail -30 "$P/serve.log"
        exit 1
    fi
done

if [ "$HEALTHY" != true ]; then
    echo "ERROR: timeout waiting for serve health"
    tail -20 "$P/serve.log"
    kill $ROC_PID 2>/dev/null || true
    exit 1
fi

# Give graphs a moment to finish capturing if still in progress
sleep 5

# --- Run profiled probes with timestamp markers ---
echo ""
echo "[2/5] Running profiled probes..."

~/venv-r9700/bin/python3 - <<'PYEOF'
import json, time, urllib.request, os, random

BASE = "http://localhost:8180"
P = os.path.expanduser("~/g15-prof")

def stamp():
    return {"mono": time.clock_gettime_ns(time.CLOCK_MONOTONIC),
            "boot": time.clock_gettime_ns(time.CLOCK_BOOTTIME)}

def ask(prompt, max_tokens=64):
    body = json.dumps({"model": "Qwen4-35B-A3B", "prompt": prompt,
                       "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(BASE + "/v1/completions", data=body,
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    dt = time.time() - t0
    u = r["usage"]
    print(f"      prompt={u['prompt_tokens']:,} out={u['completion_tokens']} wall={dt:.2f}s")
    return u

# Warmup (ensures graphs are warm, not profiled meaningfully)
print("      Warmup...")
ask("Say hi.", 8)
time.sleep(2)

W = {}

# Probe 1: ~100K depth single-stream decode
print("      Probe 1: ~100K depth decode (64 tokens)...")
words = "stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow".split()
rnd = random.Random(int(time.time()))
filler = " ".join("{} {} {}".format(*rnd.sample(words, 3)) for _ in range(35000))
prompt_100k = filler + "\n\nWhat is 17*23? Answer with the number only."

W["decode_100k"] = [stamp()]
u = ask(prompt_100k, 64)
W["decode_100k"].append(stamp())
W["decode_100k_tokens"] = u["completion_tokens"]

# Probe 2: Short prompt (isolates engine overhead from depth effects)
print("      Probe 2: short prompt decode (64 tokens)...")
time.sleep(2)
W["decode_short"] = [stamp()]
u = ask("Write a detailed paragraph about the history of computing.", 64)
W["decode_short"].append(stamp())
W["decode_short_tokens"] = u["completion_tokens"]

json.dump(W, open(f"{P}/windows.json", "w"), indent=2)
print(f"      Windows saved to {P}/windows.json")
PYEOF

# --- Stop serve and flush traces ---
echo ""
echo "[3/5] Stopping serve (rocprofv3 flushing traces)..."
# Send SIGINT to the vllm process inside, so rocprofv3 can finalize
pkill -INT -f "bin/vllm serve" 2>/dev/null || pkill -INT -f "vllm serve" 2>/dev/null || true

# Wait for rocprofv3 to finish flushing (up to 3 min)
for i in $(seq 1 90); do
    sleep 2
    kill -0 $ROC_PID 2>/dev/null || break
done

if kill -0 $ROC_PID 2>/dev/null; then
    echo "      WARNING: rocprofv3 still running after 3 min, sending SIGTERM"
    kill $ROC_PID 2>/dev/null || true
    sleep 10
fi

echo "      Traces flushed."

# --- Check traces exist ---
echo ""
echo "[4/5] Checking traces..."
TRACE_COUNT=$(find "$P/rp" -name "*kernel_trace*" -o -name "*.csv" 2>/dev/null | wc -l)
echo "      Found $TRACE_COUNT trace files in $P/rp/"

if [ "$TRACE_COUNT" -eq 0 ]; then
    echo "ERROR: No traces generated."
    echo "Serve log tail:"
    tail -20 "$P/serve.log"
    echo ""
    echo "rp directory contents:"
    find "$P/rp" -type f 2>/dev/null | head -20 || echo "(empty or missing)"
    
    # Try alternative: maybe rocprofv3 wrote elsewhere
    echo ""
    echo "Looking for traces in common locations..."
    find /tmp -name "*kernel_trace*" -newer "$P/windows.json" 2>/dev/null | head -5
    find . -name "*kernel_trace*" -newer "$P/windows.json" 2>/dev/null | head -5
    exit 1
fi

# --- Analyze ---
echo ""
echo "[5/5] Analyzing traces..."

~/venv-r9700/bin/python3 profiling/analyze-prof.py "$P" > "$P/report.txt" 2>&1
echo ""
echo "=== REPORT ==="
cat "$P/report.txt"
echo ""
echo "Done. Full report: $P/report.txt"