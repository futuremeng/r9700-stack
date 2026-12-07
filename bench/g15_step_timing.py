#!/usr/bin/env python3
"""G15 step timing via streaming ITL analysis + vLLM metrics.

Instead of kernel-level profiling (rocprofv3 incompatible with TP4 multiprocess),
this measures what we CAN measure from outside:
  1. Per-token inter-token latency at different depths -> isolates depth-dependent vs fixed cost
  2. vLLM /metrics counters before/after -> tokens generated, prompt processed
  3. Power draw during decode -> correlates with GPU utilization

From these we can infer the step time breakdown without needing rocprofv3.

usage: g15_step_timing.py [BASE=http://127.0.0.1:8180]
"""
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")

def get_model():
    try:
        r = urllib.request.urlopen(BASE + "/v1/models", timeout=5)
        return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return "Qwen4-35B-A3B"

MODEL = get_model()

def get_metrics():
    """Read vLLM prometheus metrics."""
    try:
        r = urllib.request.urlopen(BASE + "/metrics", timeout=5)
        text = r.read().decode()
        m = {}
        for line in text.split("\n"):
            if line.startswith("vllm:") and not line.startswith("#"):
                # Parse simple counters
                parts = line.split("{")
                if len(parts) == 2:
                    name = parts[0].strip()
                    rest = parts[1]
                    val_str = rest.rsplit("}", 1)[-1].strip()
                    try:
                        m[name] = float(val_str)
                    except ValueError:
                        pass
                else:
                    name = line.split(" ")[0].strip()
                    val_str = line.split(" ")[-1].strip()
                    try:
                        m[name] = float(val_str)
                    except ValueError:
                        pass
        return m
    except Exception:
        return {}

def get_power():
    """Read GPU power from rocm-smi."""
    import subprocess
    try:
        out = subprocess.check_output(["rocm-smi", "--showpower"], timeout=5, text=True)
        watts = []
        for line in out.split("\n"):
            if "Package Power" in line:
                w = line.split(":")[-1].strip().replace("W", "").strip()
                try:
                    watts.append(float(w))
                except ValueError:
                    pass
        return watts
    except Exception:
        return []

WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor "
         "ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow").split()

def filler(triples):
    rnd = random.Random(os.getpid() * 100003 + triples + int(time.time() * 1000))
    return " ".join("{} {} {}".format(*rnd.sample(WORDS, 3)) for _ in range(triples))

def stream_request(prompt, max_tokens=64):
    """Streaming request, returns per-token timestamps."""
    body = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    
    token_times = []
    first_token_t = None
    t0 = time.time()
    usage = {}
    
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            chunk = line[6:].strip()
            if chunk == b"[DONE]":
                break
            d = json.loads(chunk)
            if d.get("usage"):
                usage = d["usage"]
            ch = (d.get("choices") or [{}])[0]
            piece = ch.get("text") or ""
            now = time.time()
            if piece:
                if first_token_t is None:
                    first_token_t = now
                token_times.append(now)
    
    total = time.time() - t0
    ttft = (first_token_t - t0) if first_token_t else total
    
    # Compute inter-token gaps (skip first 3 as warmup/scheduling)
    gaps_ms = []
    if len(token_times) >= 5:
        for a, b in zip(token_times[2:], token_times[3:]):
            gaps_ms.append((b - a) * 1000)
    
    return {
        "ttft": ttft,
        "total": total,
        "ptok": usage.get("prompt_tokens", 0),
        "ctok": usage.get("completion_tokens", 0),
        "gaps_ms": gaps_ms,
        "median_itl": statistics.median(gaps_ms) if gaps_ms else float("nan"),
        "p90_itl": sorted(gaps_ms)[int(0.9 * len(gaps_ms))] if len(gaps_ms) >= 10 else float("nan"),
    }

def main():
    print(f"=== G15 Step Timing Analysis ===")
    print(f"Base: {BASE}  Model: {MODEL}")
    print()
    
    # Warmup
    print("Warming up...")
    stream_request("Say hi.", 8)
    time.sleep(2)
    
    # Measure power at idle
    idle_power = get_power()
    print(f"Idle power: {idle_power}")
    print()
    
    results = []
    
    # Test at multiple depths to separate depth-dependent vs fixed cost
    depths = [
        ("short", 0),       # ~10 tokens prompt
        ("10K", 3500),      # ~10K tokens
        ("50K", 17000),     # ~50K tokens  
        ("100K", 35000),    # ~100K tokens
        ("200K", 70000),    # ~200K tokens
    ]
    
    for label, triples in depths:
        if triples > 0:
            prompt = filler(triples) + "\n\nWhat is 17*23? Answer with the number only."
        else:
            prompt = "Write a detailed paragraph about the history of computing."
        
        print(f"--- {label} ---")
        m_before = get_metrics()
        power_during = []
        
        # Start power sampling in background
        stop_power = threading.Event()
        def sample_power():
            while not stop_power.is_set():
                p = get_power()
                if p:
                    power_during.append(statistics.mean(p))
                time.sleep(0.5)
        
        t = threading.Thread(target=sample_power, daemon=True)
        t.start()
        
        r = stream_request(prompt, 64)
        stop_power.set()
        t.join(timeout=2)
        
        m_after = get_metrics()
        
        # Compute deltas
        gen_delta = m_after.get("vllm:generation_tokens_total", 0) - m_before.get("vllm:generation_tokens_total", 0)
        
        avg_power = statistics.mean(power_during) if power_during else float("nan")
        
        print(f"  prompt_tok={r['ptok']:,}  out_tok={r['ctok']}  TTFT={r['ttft']:.2f}s")
        print(f"  median_ITL={r['median_itl']:.1f}ms  p90_ITL={r['p90_itl']:.1f}ms")
        if r["gaps_ms"]:
            print(f"  ITL range: [{min(r['gaps_ms']):.1f}, {max(r['gaps_ms']):.1f}] ms  n={len(r['gaps_ms'])}")
        print(f"  decode_tok_s={((r['ctok']-1)/(r['total']-r['ttft'])) if r['total']>r['ttft'] and r['ctok']>1 else float('nan'):.1f}")
        print(f"  avg_power={avg_power:.0f}W/card (during decode)")
        print()
        
        results.append({
            "label": label,
            "ptok": r["ptok"],
            "ctok": r["ctok"],
            "ttft_s": round(r["ttft"], 2),
            "median_itl_ms": round(r["median_itl"], 1) if r["median_itl"] == r["median_itl"] else None,
            "p90_itl_ms": round(r["p90_itl"], 1) if r["p90_itl"] == r["p90_itl"] else None,
            "avg_power_w": round(avg_power) if avg_power == avg_power else None,
        })
        
        time.sleep(2)
    
    # Summary analysis
    print("=" * 70)
    print("ANALYSIS")
    print("=" * 70)
    print()
    
    if len(results) >= 3:
        short_itl = results[0].get("median_itl_ms")
        deep_itls = [r["median_itl_ms"] for r in results[2:] if r.get("median_itl_ms")]
        
        if short_itl and deep_itls:
            avg_deep = statistics.mean(deep_itls)
            depth_penalty = avg_deep - short_itl
            
            print(f"Short prompt ITL:     {short_itl:.1f} ms  (baseline step time)")
            print(f"Deep context ITL:     {avg_deep:.1f} ms  (average of 50K-200K)")
            print(f"Depth penalty:        {depth_penalty:.1f} ms  ({100*depth_penalty/short_itl:.0f}% overhead)")
            print()
            
            # The short ITL is the FIXED cost per step (engine + kernels at batch=1)
            # If this is ~10ms, then:
            fixed_ms = short_itl
            print(f"Fixed step cost:      {fixed_ms:.1f} ms/step")
            print(f"  -> Theoretical max (if all fixed): {1000/fixed_ms:.0f} tok/s")
            print()
            
            # Compare with Radiance baseline
            rad_step = 1000 / 157.8
            print(f"Radiance baseline:    {rad_step:.2f} ms/step (157 tok/s, TP=2)")
            print(f"Our fixed cost:       {fixed_ms:.1f} ms/step")
            print(f"Gap to Radiance:      {fixed_ms/rad_step:.1f}x")
            print()
            
            # Power analysis
            powers = [r["avg_power_w"] for r in results if r.get("avg_power_w")]
            if powers:
                avg_p = statistics.mean(powers)
                idle_p = statistics.mean(idle_power) if idle_power else 0
                decode_p = avg_p - idle_p
                print(f"Power during decode: {avg_p:.0f} W/card (idle ~{idle_p:.0f}W)")
                print(f"Decode overhead:     {decode_p:.0f} W/card above idle")
    
    # Save results
    out_path = os.environ.get("G15_OUT", "/tmp/g15_timing.json")
    with open(out_path, "w") as f:
        json.dump({"base": BASE, "model": MODEL, "results": results}, f, indent=2)
    print(f"\nSaved to {out_path}")

if __name__ == "__main__":
    main()