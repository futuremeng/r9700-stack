#!/bin/bash
# G15 kernel-level breakdown: profile a few decode steps at specific context depths.
# Uses vLLM's built-in /start_profile and /stop_profile endpoints (torch profiler).
# Then summarizes with profiling/torchprof-summary.py to get per-kernel-family time split.
#
# usage: bash bench/g15_kernel_breakdown.sh [DEPTHS="100k,200k,500k"] [MAXOUT=32]
#
# Prerequisites:
#   - The serve is already running (serve/native.sh with Qwen4-35B-A3B)
#   - VLLM_TORCH_PROFILER_DIR must be set in the environment when launching vLLM, OR
#     we use the /start_profile API if available.
#
# This script does NOT restart the serve -- it profiles a live one.

set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

BASE=${BASE:-http://127.0.0.1:8180}
DEPTHS_RAW=${1:-"100k,200k,500k"}
MAXOUT=${2:-32}
PY=~/venv-r9700/bin/python3
PROF_DIR=${PROF_DIR:-/tmp/g15_prof}

mkdir -p "$PROF_DIR"

echo "=== G15 Kernel Breakdown ==="
echo "Base: $BASE"
echo "Depths: $DEPTHS_RAW"
echo "Max output tokens per probe: $MAXOUT"
echo "Profile dir: $PROF_DIR"
echo ""

# Check if the serve supports profiling endpoints
check_profile_support() {
    # vLLM 0.32+ has /start_profile and /stop_profile on the API server
    local code
    code=$(curl -sf -o /dev/null -w "%{http_code}" "$BASE/start_profile" -X POST \
        -H "Content-Type: application/json" -d '{"output_dir": "'"$PROF_DIR"'"}' 2>/dev/null || echo "000")
    if [ "$code" = "200" ] || [ "$code" = "500" ]; then
        # 500 might mean it started but had an issue; try to stop
        curl -sf "$BASE/stop_profile" -X POST >/dev/null 2>&1 || true
        return 0
    fi
    return 1
}

# Generate filler text for a given depth (in tokens)
gen_filler() {
    local triples=$1
    $PY -c "
import random, time, sys
words = 'stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow'.split()
rnd = random.Random(int(time.time()*1000) + $triples)
print(' '.join('{} {} {}'.format(*rnd.sample(words, 3)) for _ in range($triples)))
"
}

# Send a streaming request and measure decode rate
probe_decode() {
    local prompt_file=$1
    local label=$2
    local prof_tag=$3
    
    $PY -c "
import json, time, sys, urllib.request

BASE = '$BASE'
prompt = open('$prompt_file').read().strip() + '\n\nIn one short sentence, what should I keep in mind about the weather today?'
body = {
    'model': 'default',  # will be resolved by server
    'prompt': prompt,
    'temperature': 0,
    'max_tokens': $MAXOUT,
    'stream': True,
    'stream_options': {'include_usage': True},
}

# Try to get model name first
try:
    r = urllib.request.urlopen(BASE + '/v1/models', timeout=5)
    models = json.loads(r.read())['data']
    if models: body['model'] = models[0]['id']
except: pass

req = urllib.request.Request(BASE + '/v1/completions',
    data=json.dumps(body).encode(), headers={'content-type': 'application/json'})

t0 = time.time()
first_t = None
token_ts = []
usage = {}

with urllib.request.urlopen(req, timeout=1800) as resp:
    for line in resp:
        if not line.startswith(b'data: '): continue
        chunk = line[6:].strip()
        if chunk == b'[DONE]': break
        d = json.loads(chunk)
        if d.get('usage'): usage = d['usage']
        ch = (d.get('choices') or [{}])[0]
        piece = ch.get('text') or ''
        now = time.time()
        if piece:
            if first_t is None: first_t = now
            else: token_ts.append(now)

total = time.time() - t0
ttft = (first_t - t0) if first_t else total
n_dec = usage.get('completion_tokens', 1) - 1
dec_dur = total - ttft
tok_s = n_dec / dec_dur if dec_dur > 0 and n_dec > 0 else float('nan')

# ITL from gaps (skip first 3 as warmup)
gaps_ms = [(b-a)*1000 for a,b in zip(token_ts[2:], token_ts[3:])] if len(token_ts) >= 5 else []
med_itl = sorted(gaps_ms)[len(gaps_ms)//2] if gaps_ms else float('nan')

print(f'  {label}: prompt={usage.get(\"prompt_tokens\",0):,} tok, '
      f'TTFT={ttft:.2f}s, decode={tok_s:.1f} tok/s, '
      f'median_ITL={med_itl:.1f}ms, out={n_dec} tok')

# Save for summary
import os
results = []
rp = '/tmp/g15_results.json'
if os.path.exists(rp): results = json.load(open(rp))
results.append({'label': '$label', 'ptok': usage.get('prompt_tokens',0),
                'ttft_s': round(ttft,2), 'decode_tok_s': round(tok_s,1),
                'median_itl_ms': round(med_itl,1) if med_itl==med_itl else None})
json.dump(results, open(rp,'w'), indent=2)
" 2>&1
}

# Parse depths
IFS=',' read -ra DEPTH_ARRAY <<< "$DEPTHS_RAW"

echo "--- Checking profile endpoint support ---"
if check_profile_support; then
    HAS_PROFILE=true
    echo "vLLM profiler endpoints available."
else
    HAS_PROFILE=false
    echo "WARNING: /start_profile not available. Will measure decode rate only (no kernel breakdown)."
fi
echo ""

RESULTS_FILE="/tmp/g15_results.json"
echo '[]' > "$RESULTS_FILE"

for depth_str in "${DEPTH_ARRAY[@]}"; do
    # Parse "100k" -> 100000 tokens, estimate triples (3 tok/triple)
    depth_num=$(echo "$depth_str" | sed 's/[kK]$//')
    if echo "$depth_str" | grep -qi 'k$'; then
        depth_tokens=$(( ${depth_num%.*} * 1000 ))
    else
        depth_tokens=$depth_num
    fi
    triples=$(( depth_tokens / 3 ))
    
    echo "=== Depth: $depth_str (~${depth_tokens} tokens, ~${triples} word-triples) ==="
    
    # Generate filler to a temp file
    FILLER_FILE="/tmp/g15_filler_${depth_str}.txt"
    gen_filler "$triples" > "$FILLER_FILE"
    
    label="decode_at_${depth_str}"
    
    if [ "$HAS_PROFILE" = true ]; then
        # Start profiler, run request, stop profiler
        echo "  Starting profiler..."
        curl -sf "$BASE/start_profile" -X POST \
            -H "Content-Type: application/json" \
            -d "{\"output_dir\": \"$PROF_DIR/$depth_str\"}" >/dev/null 2>&1 || true
        
        probe_decode "$FILLER_FILE" "$label" "$depth_str"
        
        echo "  Stopping profiler..."
        sleep 1
        curl -sf "$BASE/stop_profile" -X POST >/dev/null 2>&1 || true
        sleep 2
        
        # Check if trace was captured
        TRACE=$(find "$PROF_DIR/$depth_str" -name "*.json" 2>/dev/null | head -1)
        if [ -n "$TRACE" ]; then
            echo "  Trace: $TRACE"
            echo "  --- Kernel breakdown (top 15) ---"
            $PY profiling/torchprof-summary.py "$PROF_DIR/$depth_str" 1 2>/dev/null | head -20 || \
                echo "  (torchprof-summary failed -- trace may be incomplete)"
        else
            echo "  No trace captured for this depth."
        fi
    else
        probe_decode "$FILLER_FILE" "$label" ""
    fi
    
    echo ""
    rm -f "$FILLER_FILE"
done

# Final summary
echo "======================================================================"
echo "G15 BASELINE SUMMARY"
echo "======================================================================"
$PY -c "
import json
results = json.load(open('$RESULTS_FILE'))
print(f\"{'depth':>8} {'prompt_tok':>12} {'TTFT s':>8} {'decode tok/s':>13} {'ITL ms':>8}\")
print('-' * 60)
for r in results:
    ds = f\"{r['decode_tok_s']:.1f}\" if r.get('decode_tok_s') else 'n/a'
    itl = f\"{r['median_itl_ms']:.1f}\" if r.get('median_itl_ms') else 'n/a'
    print(f\"{r['label']:>8} {r['ptok']:>12,} {r['ttft_s']:>8.2f} {ds:>13} {itl:>8}\")
" 2>/dev/null || cat "$RESULTS_FILE"

echo ""
echo "Done. Results in $RESULTS_FILE and traces in $PROF_DIR/"