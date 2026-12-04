#!/usr/bin/env python3
"""PLE n-gram history gate: does an answer depend on what the server served BEFORE it?

usage: ple_history_gate.py [BASE=http://127.0.0.1:8180] [N=48] [BURST=16] [MAXOUT=64]

Upstream vllm#62675 ("[ROCm] Pad Qwen4Exp PLE n-gram inputs for piecewise CUDA graph replays", merged
2026-11-08) fixed a correctness bug with a nasty shape: under PIECEWISE CUDA graph replay the search keeps the
request count the piece was captured with, but Qwen4ExpModelState refreshed only the live batch's rows of
`query_start_loc` and `ngram_context`, so a replay read a STALE TAIL -- the n-gram hashed the wrong tokens and
"the answer depended on what the server had served before". The PR reports 77/300 greedy short prompts changing
their answer after a 16-way burst before the fix, 0/300 after, with bit-identical replays (max first-token
logprob delta 0.0000 vs 0.72).

Why this gate exists and runs on THIS box: two of our notes claim the fix is "missing from the pinned wheel"
(notes/bug-causal-conv1d-oob.md, notes/qwen4-35b-a3b.md) and the launcher has leaned on that claim to keep
CTX=1m eager. The installed wheel says otherwise -- vllm/models/qwen4_exp/amd/model_state.py sizes and refreshes
both buffers to `input_batch.num_reqs_after_padding`, which is the post-fix form. Since production now runs
graphs ON with an ACTIVE PLE table (`ple_layer_ids: [2]`) -- exactly the shape the bug needs -- the claim gets
settled by measurement rather than by reading notes.

Protocol, taken from the PR's reproducer and deliberately kept its shape:
  1. N greedy prompts, recorded.              (baseline)
  2. the same N again, immediately.           (control: same server state, must be identical)
  3. BURST concurrent unrelated prompts.      (this is what accumulates the server state)
  4. the same N again.                        (THE measurement: how many answers moved?)

The comparison is on CONTENT only, and the content comparison ignores runs whose content came back empty: with a
reasoning parser on, a short max_tokens buys nothing but reasoning, and an empty-content pair differing in its
reasoning text is not an answer change. (Measured the first time this gate ran: 27/48 "changed" in the control
were almost entirely reasoning-text differences under MAXOUT=64 -- the answers had not moved. Reasoning spans on
this family+config are NOT reproducible run to run; that is its own finding, recorded in notes/qwen4-35b-a3b.md,
and it is why this gate must not compare reasoning.)

A pass is step 2 and step 4 both at 0 answer changes. A nonzero step 2 means the serve is not greedy-stable for
another reason (batching-dependent kernels, spec decode ordering) and this gate cannot attribute step 4 -- say so
and go look, do not report step 4 as the PLE bug.
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 48
BURST = int(sys.argv[3]) if len(sys.argv) > 3 else 16
MAXOUT = int(sys.argv[4]) if len(sys.argv) > 4 else 128

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve  # noqa: E402

MODEL = resolve(BASE)

TOPICS = ["river", "bridge", "glacier", "orchard", "harbor", "kiln", "observatory", "apiary", "quarry",
          "windmill", "lighthouse", "greenhouse", "foundry", "sawmill", "pasture", "vineyard", "canyon",
          "steppe", "lagoon", "meadow", "volcano", "tundra", "estuary", "orchard", "citadel", "arsenal",
          "depot", "granary", "millpond", "switchyard", "brickyard", "saltflat", "peatbog", "pinewood",
          "shale bank", "reef", "dune", "marsh", "basalt column", "alpine meadow", "ochre cliff",
          "birch grove", "tidal flat", "karst spring", "copper vein", "flood plain", "snow field", "cove"]
BURST_TOPICS = ["train", "satellite", "beehive", "loom", "anvil", "turbine", "conveyor", "tunnel",
                "aqueduct", "dry dock", "power line", "sewing machine", "printing press", "refinery",
                "cold storage", "radio mast"]

T = ('The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ', 400)
WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember")


def ask(prompt, timeout=180):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": MAXOUT}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        m = d["choices"][0]["message"]
        return ((m.get("content") or "").strip(), (m.get("reasoning") or "").strip())
    except Exception as e:                      # a hard failure is not a "changed answer"
        return ("ERROR:" + str(e)[:70], "")


def hay_for(i):
    """A haystack unique to probe i, and STABLE across runs of the same i.

    The first version of this gate reused one filler for all N probes and got a control of 14/48 changed answers.
    That number is not the PLE bug: with a shared filler, run 2 is a prefix-cache hit where run 1 was a miss, so
    "the same server state" was not the same state at all -- attention ran through a different path and the
    batching differed. Unique-per-probe, stable-across-runs filler is what makes step 2 a control (both runs are
    cache-warm after the warmup pass) and step 4 a measurement of SERVER HISTORY, which is what #62675 is about.
    """
    import random
    w = random.Random(1000 + i).sample(WORDS, 14)
    lines = ["{} {} {}".format(w[j % len(w)], w[(j + 5) % len(w)], w[(j + 9) % len(w)])
             for j in range(T[1] * 4)]          # ~24k chars, the depth the first version used
    return " ".join(lines) + T[0]


def prompts(kind):
    src = TOPICS if kind == "probe" else BURST_TOPICS
    out = []
    for i in range(N if kind == "probe" else BURST):
        t = src[i % len(src)]
        out.append(f"{hay_for(i)}\n\nIn one short sentence, what is characteristic about a {t}?")
    return out


def answer(pair):
    """What counts as the same answer: content, and only when there IS content."""
    return pair[0].strip()


def diff(ai, bi):
    """Indices whose ANSWER moved. Empty-vs-empty is skipped (budget artifact); empty-vs-text counts, because
    that is the model spending its tokens differently, which a caller should see."""
    out = []
    for i in range(len(ai)):
        x, y = answer(ai[i]), answer(bi[i])
        if x == y or (not x and not y):
            continue
        out.append(i)
    return out


def run(ps, workers=1):
    if workers == 1:
        return [ask(p) for p in ps]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(ask, ps))


probe = prompts("probe")
t0 = time.time()
run(probe)                       # warmup: every probe is now in the prefix cache, so runs below share that state
print(f"0 warmup            {time.time()-t0:6.1f}s")
t0 = time.time()
a = run(probe)
print(f"1 baseline          {time.time()-t0:6.1f}s")
t0 = time.time()
b = run(probe)
changed_control = diff(a, b)
print(f"2 control (same state) {time.time()-t0:6.1f}s  changed {len(changed_control)}/{N}")

t0 = time.time()
burst = run(prompts("burst"), workers=BURST)
errs = sum(1 for x in burst if x[0].startswith("ERROR:"))
print(f"3 burst x{BURST}      {time.time()-t0:6.1f}s  errors {errs}")

t0 = time.time()
c = run(probe)
changed_after = diff(a, c)
print(f"4 after burst       {time.time()-t0:6.1f}s  changed {len(changed_after)}/{N}")

for i in changed_after[:4]:
    print(f"   probe {i}: {a[i][0][:60]!r} -> {c[i][0][:60]!r}")

print()
if changed_control:
    print(f"INCONCLUSIVE: the control run already moved {len(changed_control)}/{N} answers -- the serve is not "
          "greedy-stable for a reason this gate cannot attribute. Look there first.")
    sys.exit(2)
if changed_after:
    print(f"FAIL: {len(changed_after)}/{N} answers changed after a {BURST}-way burst -- that is the PLE "
          "piecewise-replay shape (vllm#62675). With graphs this is the config to avoid until it is explained.")
    sys.exit(1)
print(f"PASS: 0/{N} changed after the burst -- the padded-buffer form is live in this build, at this depth, "
      "with graphs ON and the PLE table ACTIVE.")
