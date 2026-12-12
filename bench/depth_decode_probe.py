"""bench/depth_decode_probe.py -- clean decode tok/s at extreme depth, via prefix-cache warm rerun.

depth_curve.py's streaming decode column inflated to an impossible 2,213 tok/s at ~1M (hard cap with MTP=2 is
~3 tokens / ~9.5 ms ~= 319). This probe sends the SAME fixed-filler prompt twice: run 1 is cold (measures TTFT),
run 2 hits the prefix cache, so its wall time minus a tiny prefill remainder is pure decode -- rate = MAXOUT / wall.

usage: DEPTH=950000 MAXOUT=64 python3 bench/depth_decode_probe.py [BASE]
"""
import json
import os
import random
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
DEPTH = int(os.environ.get("DEPTH", "950000"))
MAXOUT = int(os.environ.get("MAXOUT", "64"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the name comes from the SERVE, and resolve() fails loudly: an
                                          # unreachable serve or an empty /v1/models is a SystemExit carrying
                                          # the reason. The `try/except Exception` that sat here fell back to a name
                                          # remembered in this file -- a probe that reached no model, reported as a
                                          # measurement.
SERVED = resolve(BASE)

random.seed(20261206)  # fixed filler: run 2 must reproduce run 1's tokens exactly for a cache hit
WORDS = "the quick brown fox jumps over lazy dog while computing engines measure depth in tokens per second".split()
filler = " ".join(random.choice(WORDS) for _ in range(DEPTH))
prompt = (f"{filler}\n\nThe weather is cold and foggy with heavy rain expected all week. "
          f"Summarize the first sentence of this text in one line.")
payload = {"model": SERVED, "max_tokens": MAXOUT, "temperature": 0,
           "messages": [{"role": "user", "content": prompt}]}

for run in (1, 2):
    body = json.dumps(payload).encode()
    t0 = time.time()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        j = json.load(r)
    wall = time.time() - t0
    u = j.get("usage", {})
    ct = u.get("completion_tokens")
    print(f"run{run}: prompt={u.get('prompt_tokens')} completion={ct} wall={wall:.1f}s "
          f"-> {ct / wall if wall else 0:.1f} tok/s end-to-end"
          + ("   (cold: includes prefill)" if run == 1 else "   (warm prefix cache: ~pure decode)"))
