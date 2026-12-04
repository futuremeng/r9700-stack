#!/usr/bin/env python3
"""Where does greedy divergence start: prefill, or the decode path?

usage: greedy_stability.py [BASE=http://127.0.0.1:8180] [N=16] [DEPTHS=1,8,64,192]

bench/ple_history_gate.py found the fact (13/48 greedy answers move between two identical sequential runs of the
same probe set, with the server state and the prefix cache unchanged). This narrows WHERE, and it does so with the
metric vllm#62675 used, so the two are comparable: the max |delta| of the first token's logprob across repeats.

Why logprobs: comparing text conflates two very different failures.

  * If the first token's logprob moves, the FORWARD PASS itself is not repeatable -- the numerics of prefill or of
    a replay differ run to run. Everything downstream is then just cascade, and no text-level gate can ever be
    stable on this box.
  * If the first-token logprob is bit-identical but the streams diverge deeper in, the forward pass is repeatable
    and the divergence is born in the decode path (spec-decode accept/verify, MoE top-k at a near-tie, an index
    selection that flips) -- which is a smaller, findable class of bug.

So: warm the cache (the prefix-cache state is held constant on purpose -- it is a confound the first version of
the history gate fell for), then for each depth send every prompt twice and report

  maxlogp   the largest first-token logprob delta over the probes at that depth
  tok0      how many probes disagree on the very first generated token
  firstdiff the median index of the first differing generated token across probes that differ (None if identical)
  repeat    the REPEAT=1 mode instead prints, per probe, the DISTINCT first-token logprobs over REPS calls --
            a small set of discrete values means the engine is flipping between different execution paths
            (eager piece vs graph piece, a different padded piece shape), a continuous spread means a
            nondeterministic reduction (atomics / reorderable accumulation). Those two need different fixes.

Note the field names: this engine's /v1/completions returns ``logprobs.token_logprobs`` and a
``logprobs.top_logprobs`` DICT per position (not the OpenAI-style ``content`` list this script originally
assumed -- the first version read None everywhere and reported a clean bill of health it had not measured). It
also carries ``routed_experts``, which is null unless the serve was booted with
``--enable-return-routed-experts``; when it is present, the expert ids per token are compared as well, because
a flipping MoE top-k is the prime suspect for gate G11 and this is the only way to see it from the API.

Reading it: `maxlogp=0, tok0=0, firstdiff=None` at depth 1 and `firstdiff=k` at depth 64 means prefill is exact
and the decode path diverges around token k. `maxlogp>0` at depth 1 means the forward pass itself is not
repeatable, and text-level parity gates should be dropped for this family/config until that is explained.
"""
import json
import os
import random
import statistics
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
DEPTHS = [int(d) for d in (sys.argv[3] if len(sys.argv) > 3 else "1,8,64,192").split(",")]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve  # noqa: E402

MODEL = resolve(BASE)
WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember")
TOPICS = ["river", "bridge", "glacier", "orchard", "harbor", "kiln", "observatory", "apiary", "quarry",
          "windmill", "lighthouse", "greenhouse", "foundry", "sawmill", "pasture", "vineyard"]
FILLER = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "


def haystack(i):
    """Unique to probe i, identical on every run of probe i (same seed): the prefix cache holds the same thing
    for both repeats, so cache state is not the variable being measured."""
    w = random.Random(1000 + i).sample(WORDS, 14)
    lines = ["{} {} {}".format(w[j % len(w)], w[(j + 5) % len(w)], w[(j + 9) % len(w)]) for j in range(1200)]
    return " ".join(lines) + FILLER


def ask(prompt, max_tokens, timeout=300):
    body = json.dumps({"model": MODEL, "prompt": prompt, "temperature": 0, "max_tokens": max_tokens,
                       "logprobs": 1, "seed": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/completions", data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    ch = d["choices"][0]
    lg = ch.get("logprobs") or {}
    toks = lg.get("token_logprobs") or []            # this engine: parallel arrays, not OpenAI's content list
    tops = lg.get("top_logprobs") or []
    first = toks[0] if toks else None
    top1 = None
    if tops and isinstance(tops[0], dict) and toks:
        top1 = max(tops[0], key=lambda k: tops[0][k])
    return {"tokens": toks, "top1": top1, "text": ch.get("text") or "", "first_lp": first,
            "experts": ch.get("routed_experts"), "ptok": d["usage"]["prompt_tokens"]}


def run(ps, depth):
    return [ask(p, depth) for p in ps]


REPEAT = os.environ.get("REPEAT") == "1"
REPS = int(os.environ.get("REPS", "8"))
prompts = [f"{haystack(i)}\n\nIn one short sentence, what is characteristic about a {TOPICS[i % len(TOPICS)]}?"
           for i in range(N)]
t0 = time.time()
run(prompts, 1)
print(f"warmup (prefix cache) {time.time()-t0:6.1f}s   N={N} probes, depths={DEPTHS}")

# MODE=lengths asks the different question: is instability a function of prompt length (a chunked-prefill or
# cache-block threshold) or of the content at all? Measured 2026-12-04 on the 256k graphs serve: the same filler
# repeated 0/2/8/32/64/128/256 times (13, 61, 205, 781, 1,549, 3,085, 6,157 prompt tokens) came back bit-identical
# at every length except 3,085 (2 distinct values, 0.075 nats), and a 16-probe sweep found 3/16 unstable with no
# relation to ptok % 64/128/256. So: content-dependent, intermittent, NOT a length threshold -- which is why the
# arms that matter are engine paths (graphs / MTP / prefix cache), not window sizes.
if os.environ.get("MODE") == "lengths":
    lens = [int(x) for x in os.environ.get("LENGTHS", "0,2,8,32,64,128,256").split(",")]
    reps = int(os.environ.get("REPS", "6"))
    for mult in lens:
        p = (FILLER * mult) + "\n\nIn one short sentence, what is characteristic about a river?"
        ask(p, 1)
        vals, ptok = [], None
        for _ in range(reps):
            r = ask(p, 1)
            vals.append(round(r["first_lp"], 6))
            ptok = r["ptok"]
        print(f"filler x{mult:<4} ptok={ptok:>6} distinct={len(set(vals))}/{reps} "
              f"spread={max(vals)-min(vals):.5f}", flush=True)
    sys.exit(0)

if REPEAT:
    for i, p in enumerate(prompts):
        ask(p, 1)                                     # warm this probe
        vals, experts = [], []
        for _ in range(REPS):
            r = ask(p, 1)
            vals.append(round(r["first_lp"], 6))
            experts.append(json.dumps(r["experts"]) if r["experts"] is not None else None)
        distinct = sorted(set(vals))
        eset = set(experts)
        print(f"probe {i}: {REPS}x first-token logprob -> {len(distinct)} distinct {distinct[:6]}")
        if experts[0] is None:
            print("         routed_experts: null -- boot with --enable-return-routed-experts to see the MoE "
                  "routing, which is the prime suspect for G11")
        else:
            print(f"         routed_experts: {len(eset)} distinct expert sets across {REPS} repeats")
    sys.exit(0)

for depth in DEPTHS:
    a = run(prompts, depth)
    b = run(prompts, depth)
    deltas = [abs(x["first_lp"] - y["first_lp"]) for x, y in zip(a, b)
              if x["first_lp"] is not None and y["first_lp"] is not None]
    tok0 = sum(1 for x, y in zip(a, b) if x["top1"][:1] != y["top1"][:1])
    diffs = []
    for x, y in zip(a, b):
        if x["tokens"] == y["tokens"]:
            continue
        k = next((i for i, (p, q) in enumerate(zip(x["top1"] or [], y["top1"] or [])) if p != q),
                 min(len(x["top1"] or []), len(y["top1"] or [])))
        diffs.append(k)
    print(f"depth {depth:>4}: maxlogp={max(deltas) if deltas else float('nan'):.6f}  tok0 differ {tok0}/{N}  "
          f"streams differ {len(diffs)}/{N}  median first-differing token "
          f"{statistics.median(diffs) if diffs else None}")

print("\nRead: maxlogp>0 at depth 1 = the forward pass is not repeatable (drop text-parity gates until that is\n"
      "explained). maxlogp=0 with streams diverging deeper = the decode path is where it starts (MTP accept, MoE\n"
      "top-k, index selection) -- and the arms to boot are MTP=0 and --enforce-eager.")
