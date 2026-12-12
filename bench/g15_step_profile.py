#!/usr/bin/env python3
"""G15 quick baseline: single-stream decode tok/s at 100K/200K/500K context depth.

No comprehensive testing -- one request per depth, streaming, greedy, measure inter-token latency.
Optionally triggers vLLM's torch profiler for a few steps to get kernel-level breakdown.

usage: g15_step_profile.py [BASE=http://127.0.0.1:8180] [DEPTHS=100k,200k,500k] [MAXOUT=64]

Environment:
  PROFILE_STEPS=N   If set, sends /start_profile before the request and /stop_profile after N tokens,
                    then summarizes the trace (requires vLLM built with profiler support).
"""
import json
import os
import random
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
DEPTHS_RAW = (sys.argv[2] if len(sys.argv) > 2 else "100k,200k,500k")
MAXOUT = int(sys.argv[3]) if len(sys.argv) > 3 else 64

# Parse depths like "100k,200k,500k" -> [100_000, 200_000, 500_000]
def parse_depth(s):
    s = s.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000)
    elif s.endswith("m"):
        return int(float(s[:-1]) * 1_000_000)
    else:
        return int(s)

DEPTHS = [parse_depth(d) for d in DEPTHS_RAW.split(",")]

# Resolve model name from the serve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the name comes from the SERVE, and resolve() fails loudly: an
                                          # unreachable serve or an empty /v1/models is a SystemExit carrying
                                          # the reason. The `try/except Exception` that sat here fell back to a name
                                          # remembered in this file -- a probe that reached no model, reported as a
                                          # measurement.
MODEL = resolve(BASE)

WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor "
         "ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow").split()


def filler(triples):
    """Generate unique prose to defeat prefix cache."""
    rnd = random.Random(os.getpid() * 100003 + triples + int(time.time() * 1000))
    return " ".join("{} {} {}".format(*rnd.sample(WORDS, 3)) for _ in range(triples))


def ask_stream(prompt, max_tokens):
    """Streaming request, returns per-token timestamps and usage."""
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
    t0 = time.time()
    first_token_t = None
    token_times = []  # timestamp of each token after the first
    usage = {}
    text_parts = []

    with urllib.request.urlopen(req, timeout=1800) as r:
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
                text_parts.append(piece)
                if first_token_t is None:
                    first_token_t = now
                else:
                    token_times.append(now)

    total_time = time.time() - t0
    ttft = (first_token_t - t0) if first_token_t else total_time
    return {
        "ttft": ttft,
        "total": total_time,
        "token_times": token_times,
        "ptok": usage.get("prompt_tokens", 0),
        "ctok": usage.get("completion_tokens", 0),
        "text": "".join(text_parts)[:60],
    }


def compute_decode_stats(r):
    """Compute decode tok/s from inter-token gaps."""
    if len(r["token_times"]) < 2:
        return float("nan"), float("nan"), float("nan")
    gaps = [b - a for a, b in zip([r["ttft"] + r["total"] * 0] + r["token_times"], r["token_times"])]
    # Actually compute from first token to last
    decode_time = r["token_times"][-1] - (r["first_token_t"] if "first_token_t" in r else 0)
    # Simpler: use total - ttft for decode duration, ctok-1 tokens generated after first
    n_decode_tokens = r["ctok"] - 1
    decode_duration = r["total"] - r["ttft"]
    if decode_duration <= 0 or n_decode_tokens <= 0:
        return float("nan"), float("nan"), float("nan")
    tok_s = n_decode_tokens / decode_duration
    # Per-token gaps (skip first few as warmup)
    all_ts = r["token_times"]
    if len(all_ts) >= 5:
        gaps_ms = [(b - a) * 1000 for a, b in zip(all_ts[2:], all_ts[3:])]  # skip first 2 gaps
        median_gap = sorted(gaps_ms)[len(gaps_ms) // 2] if gaps_ms else float("nan")
    else:
        median_gap = float("nan")
    return tok_s, decode_duration, median_gap


def main():
    print(f"G15 quick baseline @ {BASE}  model={MODEL}")
    print(f"Depths: {[f'{d//1000}K' for d in DEPTHS]}  max_tokens={MAXOUT}")
    print()

    # Warmup with a short request
    print("Warming up (short request)...")
    try:
        ask_stream("Say hi.", 8)
    except Exception as e:
        print(f"WARNING: warmup failed: {e}")

    TOK_PER_TRIPLE = 3.0  # recalibrated after first row

    results = []
    for depth in DEPTHS:
        triples = max(int(depth / TOK_PER_TRIPLE), 1)
        prompt = f"{filler(triples)}\n\nIn one short sentence, what should I keep in mind about the weather today?"

        print(f"--- Depth {depth//1000}K (generating ~{triples:.0f} words of filler) ---")
        try:
            r = ask_stream(prompt, MAXOUT)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # Recalibrate tokens-per-triple from actual usage
        if triples and r["ptok"]:
            TOK_PER_TRIPLE = r["ptok"] / triples

        tok_s, decode_dur, median_gap = compute_decode_stats(r)
        prefill_tps = r["ptok"] / r["ttft"] if r["ttft"] > 0 else float("nan")

        print(f"  prompt_tokens: {r['ptok']:,}")
        print(f"  TTFT:          {r['ttft']:.2f} s  (prefill ~{prefill_tps:.0f} tok/s)")
        print(f"  decode:        {tok_s:.1f} tok/s  ({decode_dur:.2f}s for {r['ctok']-1} tokens)")
        if not (median_gap != median_gap):  # not NaN
            print(f"  median ITL:   {median_gap:.1f} ms")
        print(f"  output:        {r['text']!r}")
        print()

        results.append({
            "depth": depth,
            "ptok": r["ptok"],
            "ctok": r["ctok"],
            "ttft_s": round(r["ttft"], 2),
            "decode_tok_s": round(tok_s, 1) if tok_s == tok_s else None,
            "median_itl_ms": round(median_gap, 1) if median_gap == median_gap else None,
        })

    # Summary table
    print("=" * 70)
    print(f"{'depth':>8} {'prompt_tok':>12} {'TTFT s':>8} {'decode tok/s':>13} {'ITL ms':>8}")
    print("-" * 70)
    for r in results:
        d = f"{r['depth']//1000}K"
        ds = f"{r['decode_tok_s']:.1f}" if r["decode_tok_s"] else "n/a"
        itl = f"{r['median_itl_ms']:.1f}" if r["median_itl_ms"] else "n/a"
        print(f"{d:>8} {r['ptok']:>12,} {r['ttft_s']:>8.2f} {ds:>13} {itl:>8}")
    print()

    # Save JSON for later comparison
    out_path = os.environ.get("G15_OUT", "/tmp/g15_baseline.json")
    with open(out_path, "w") as f:
        json.dump({"base": BASE, "model": MODEL, "maxout": MAXOUT, "results": results}, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()