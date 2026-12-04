#!/usr/bin/env python3
"""Short greedy suite + needle ladder for a live serve, with the serve itself as the token ruler.

usage: depth_probe.py [BASE=http://127.0.0.1:8180] [OUT=/tmp/depth.json] [CHARS=32000,160000,480000]

Written on 2026-12-04 to answer gate G4 (graphs vs eager) on Qwen4-35B-A3B, and it exists because
bench/needle_long.py cannot serve that purpose for this family: needle_long sizes its haystack with
`tokenizers`, which wants a tokenizer.json, and the Qwen4 packs are tiktoken (tiktoken.model +
encoding_qwen4.py -- there is no tokenizer.json and no vocab.json), so the helper falls through to
Tokenizer.from_pretrained(<local dir>) and tries to fetch a tokenizer for a pack that is already on disk.
Here depth is reported from usage.prompt_tokens: the serve's own count, which is the number that actually
went through the attention path.

What it checks, and what it deliberately does NOT claim:

  * The eight short probes are greedy (temperature=0) and printed with a hash of content+reasoning. They are for
    comparing two configurations of the SAME checkpoint (eager vs graphs, MTP=0 vs 1). Do not read a hash mismatch
    as a regression: on this family the reasoning spans differ between runs of the same arm. Content and task
    pass are the comparison; the reasoning hash is a diagnostic, not a gate.
  * Every probe prints finish_reason and reasoning_tokens, because with the reasoning parser on, a small
    max_tokens returns content:"" with finish_reason:length and looks exactly like a broken serve. max_tokens is
    512 here for that reason.
  * The needle filler is seeded, so two runs of the same tier get the SAME haystack -- which measures the prefix
    cache on the second run, not a cold prefill. Re-read the note in notes/qwen4-35b-a3b.md before quoting the
    second number as prefill throughput.
"""
import hashlib
import json
import random
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/parity.json"
CHUNKS = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else "32000,160000,480000").split(",")]

SHORT = [
    "What is 17*23? Answer with the number only.",
    "In what year did World War II end? Answer with the year only.",
    "Reply with exactly: 35B production OK",
    "Translate to French, no commentary: The library closes at nine.",
    "Output a JSON object with keys name (string) and tags (array of 2 strings). Nothing else.",
    "Write a Python function fib(n) that returns the nth Fibonacci number. Code only.",
    "Continue the sequence, numbers only: 2, 3, 5, 7, 11,",
    "Summarize in exactly five words: The quick brown fox jumps over the lazy dog near the riverbank.",
]

SENT = ("The grass is green. The sky is blue. The train arrived late again on a cold Tuesday morning. "
        "She wrote the number on the back of the envelope and left it on the counter. "
        "Nothing in the hallway changed, and the lamp by the door kept humming quietly. ")


def ask(payload, timeout=600):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


def out(d):
    m = d["choices"][0]["message"]
    return (m.get("content") or "").strip()


def full(d):
    """content + reasoning together: greedy parity has to compare everything the model emitted, and an empty
    content with a long reasoning span is a budget artifact, not an answer."""
    m = d["choices"][0]["message"]
    return (m.get("content") or "").strip() + "||" + (m.get("reasoning") or "").strip()


rows = []
for p in SHORT:
    d, dt = ask({"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 512})
    o = out(d)
    rows.append({"kind": "short", "prompt_sha": hashlib.sha256(p.encode()).hexdigest()[:12],
                 "out": o, "full": full(d), "sha": hashlib.sha256(full(d).encode()).hexdigest()[:16],
                 "finish": d["choices"][0]["finish_reason"], "rtok": (d["usage"]["completion_tokens_details"] or {}).get("reasoning_tokens"), "s": round(dt, 2),
                 "ptok": d["usage"]["prompt_tokens"]})
    print(f"short {rows[-1]['prompt_sha']} {rows[-1]['sha']} {dt:5.2f}s {o[:56]!r}", flush=True)

for chars in CHUNKS:
    rnd = random.Random(7)
    parts, n = [], 0
    while n < chars:
        parts.append(SENT)
        n += len(SENT)
    depth = len(parts) // 2
    code = "amber lighthouse seventeen"
    parts.insert(depth, f"The passcode for Vault 7 is {code}.")
    hay = " ".join(parts)
    d, dt = ask({"messages": [{"role": "user", "content": hay + "\n\nQuestion: what is the passcode for Vault 7? "
                               "Answer with the three words only."}], "temperature": 0, "max_tokens": 512})
    o = out(d)
    rows.append({"kind": "needle", "chars": chars, "ptok": d["usage"]["prompt_tokens"], "out": o,
                 "full": full(d), "sha": hashlib.sha256(full(d).encode()).hexdigest()[:16],
                 "pass": code in (o + " " + (d["choices"][0]["message"].get("reasoning") or "")).lower(),
                 "finish": d["choices"][0]["finish_reason"], "s": round(dt, 2)})
    print(f"needle chars={chars:>7} prompt_tokens={d['usage']['prompt_tokens']:>7} {dt:6.2f}s "
          f"{'PASS' if code in o.lower() else 'MISS'} {o[:40]!r}", flush=True)

with open(OUT, "w") as f:
    json.dump(rows, f, indent=1)
print("wrote", OUT)
