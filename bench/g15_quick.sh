#!/bin/bash
# G15 quick baseline: decode tok/s at 100K/200K/500K, single stream.
# Two modes:
#   1. Rate only (default): uses depth_curve.py protocol, ~3 min total
#   2. With kernel breakdown: PROFILE=1 triggers /start_profile around each probe
#
# usage:
#   bash bench/g15_quick.sh                    # rate at 100k,200k,500k
#   DEPTHS=100k,200k bash bench/g15_quick.sh   # custom depths
#   PROFILE=1 bash bench/g15_quick.sh          # with torch profiler traces
#
# Prerequisites: serve is running (serve/native.sh), port 8180 reachable.

set -euo pipefail
cd "$(dirname "$0")/.."

BASE=${BASE:-http://127.0.0.1:8180}
DEPTHS=${DEPTHS:-"100k,200k,500k"}
MAXOUT=${MAXOUT:-64}
PROFILE=${PROFILE:-0}
PY=~/venv-r9700/bin/python3

echo "=== G15 Quick Baseline ==="
echo "  serve: $BASE"
echo "  depths: $DEPTHS"
echo "  max_tokens: $MAXOUT"
echo "  profile: $PROFILE"
echo ""

# Use depth_curve.py for the rate measurement (it already handles prefix-cache busting, streaming, etc.)
# It takes DEPTHS as comma-separated token counts and MAXOUT as third arg.
# Convert "100k,200k,500k" to "100000,200000,500000"
DEPTH_TOKENS=$(echo "$DEPTHS" | tr ',' '\n' | sed 's/\([0-9]*\)[kK]/\1000/' | paste -sd,)

if [ "$PROFILE" = "1" ]; then
    # Profile mode: wrap each depth with start/stop_profile
    PROF_DIR=/tmp/g15_prof_$(date +%H%M%S)
    mkdir -p "$PROF_DIR"
    
    IFS=',' read -ra DEPTH_ARR <<< "$DEPTH_TOKENS"
    for d in "${DEPTH_ARR[@]}"; do
        depth_label="${d}tok"
        echo "--- Profiling at $depth_label ---"
        
        # Start profiler (vLLM writes to VLLM_TORCH_PROFILER_DIR or the dir we pass)
        curl -sf "$BASE/start_profile" -X POST \
            -H "Content-Type: application/json" \
            -d "{\"output_dir\": \"$PROF_DIR/$depth_label\"}" >/dev/null 2>&1 || {
                echo "  WARNING: start_profile failed, falling back to rate-only"
        }
        
        # Run the actual probe via depth_curve.py (single depth)
        $PY bench/depth_curve.py "$BASE" "$d" "$MAXOUT" 2>&1 | tail -3
        
        # Stop profiler
        sleep 0.5
        curl -sf "$BASE/stop_profile" -X POST >/dev/null 2>&1 || true
        sleep 2
        
        # Summarize if trace exists
        TRACE_DIR="$PROF_DIR/$depth_label"
        if ls "$TRACE_DIR"/*.json >/dev/null 2>&1; then
            echo "  Kernel breakdown:"
            $PY profiling/torchprof-summary.py "$TRACE_DIR" 1 2>/dev/null | head -25 || true
        fi
        echo ""
    done
    
    echo "Traces saved in: $PROF_DIR"
else
    # Rate-only mode: just run depth_curve.py with all depths at once
    echo "--- Running depth_curve.py (rate measurement) ---"
    echo ""
    $PY bench/depth_curve.py "$BASE" "$DEPTH_TOKENS" "$MAXOUT"
fi

echo ""
echo "=== Done ==="