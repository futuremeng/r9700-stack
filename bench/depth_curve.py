#!/usr/bin/env python3
"""Depth curve: TTFT and decode rate against context depth, on our serve, in someone else's protocol.

usage: depth_curve.py [BASE=http://127.0.0.1:8180] [DEPTHS=0,8192,32768,65536,131072] [MAXOUT=128]

Protocol taken from boxwrench/qwen4-35b-a3b-wrench (results/speed.md, scripts/depth-curve.py), which ran this same
checkpoint on ONE R9700 under llama.cpp Vulkan (Q4_K_M). Deliberately the same shape so the columns can sit next to
each other: streaming request, filler unique per probe so the prefix cache cannot flatter the number, greedy, 128
generated tokens, one pass per depth.

Where the protocols differ, and it matters before anyone quotes a ratio:

  * They ran `--reasoning-effort low` at the server and their table is labelled "reasoning off"; we cannot claim
    the same until our own `off` is verified. It is NOT (measured 2026-12-04): `chat_template_kwargs
    {"reasoning_effort":"off"}` still emitted a 51-token reasoning span and empty content, while `low` costs 3 and
    `high` 11 on a one-line arithmetic ask. So pass EFFORT=low to get closest to their regime, and the
    reasoning_tokens column is printed on every row so nobody compares a thinking run to a non-thinking one.
  * They are one card at 4-bit with the 14.1 GB n-gram table read lazily from disk; we are four cards at fp8 with
    the 19.08 GiB table pinned in host RAM. Per-card division is arithmetic, not a measurement.

Output columns: prompt tokens, cold TTFT, prefill tok/s (prompt_tokens / TTFT -- an upper bound, since TTFT
includes queue and scheduling), decode tok/s measured between first and last token.
"""
import json
import os
import random
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
DEPTHS = [int(d) for d in (sys.argv[2] if len(sys.argv) > 2 else "0,8192,32768,65536,131072").split(",")]
MAXOUT = int(sys.argv[3]) if len(sys.argv) > 3 else 128
EFFORT = os.environ.get("EFFORT", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve  # noqa: E402

MODEL = resolve(BASE)
WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor "
         "ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow").split()


def filler(triples):
    """Roughly `triples` shuffled word triples of prose that no previous request has seen (fresh seed per call),
    so the prefix cache cannot flatter the number. The count of TRIPLES is what the caller asks for; the token
    count is measured afterwards from usage.prompt_tokens and used to calibrate the next depth -- guessing
    tokens from words is how this script originally ran its 131072 depth at half the requested size."""
    rnd = random.Random(os.getpid() * 100003 + triples + int(time.time() * 1000))
    return " ".join("{} {} {}".format(*rnd.sample(WORDS, 3)) for _ in range(triples))


def ask(prompt, max_tokens):
    body = {"model": MODEL, "prompt": prompt, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            # without this the final SSE chunk carries no usage, and every prompt_token/decode column below
            # would read zero -- which is exactly the bug the first version of this script shipped.
            "stream_options": {"include_usage": True}}
    if EFFORT:
        body["chat_template_kwargs"] = {"reasoning_effort": EFFORT}
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    first = None
    usage = {}
    text = []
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
            if piece and first is None:
                first = time.time()
            text.append(piece)
    return {"ttft": (first - t0) if first else time.time() - t0, "total": time.time() - t0,
            "ptok": usage.get("prompt_tokens", 0), "ctok": usage.get("completion_tokens", 0),
            "rtok": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "text": "".join(text)[:48]}


print(f"depth curve @ {BASE}  model={MODEL}  max_tokens={MAXOUT}  effort={EFFORT or '(unset)'}")
print(f"{'prompt tok':>11} {'TTFT s':>8} {'prefill tok/s':>14} {'decode tok/s':>13} {'out tok':>8} {'reason':>7}  first text")
TOK_PER_TRIPLE = 3.0          # recalibrated from measured usage after every row
for depth in DEPTHS:
    triples = max(int(depth / TOK_PER_TRIPLE), 0)
    p = f"{filler(triples)}\n\nIn one short sentence, what should I keep in mind about the weather today?"
    r = ask(p, MAXOUT)
    dec = (r["ctok"] - 1) / max(r["total"] - r["ttft"], 1e-6) if r["ctok"] > 1 else float("nan")
    pre = r["ptok"] / r["ttft"] if r["ttft"] else float("nan")
    print(f"{r['ptok']:>11} {r['ttft']:>8.2f} {pre:>14.0f} {dec:>13.1f} {r['ctok']:>8} "
          f"{str(r['rtok']):>7}  {r['text'][:40]!r}", flush=True)
    if triples and r["ptok"]:
        TOK_PER_TRIPLE = r["ptok"] / triples
