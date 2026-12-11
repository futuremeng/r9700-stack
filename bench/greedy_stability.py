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
import re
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

# MODE=answers is the EFFECT-level question, and it exists because a reading of this gate was over-claimed on
# 2026-12-04: a first-token logprob spread says the NUMERICS moved, it does not say the ANSWER moved, and an answer
# that moves between two equally correct completions is a curiosity, not a defect. The operator's question and the
# launch decision are both about the reply, so this mode asks each of a set of CHECKABLE questions REPS times
# greedily and reports, per probe:
#   agree     how often the most common extracted answer appears ("ask twice, same reply?")
#   correct   how many repeats land on the right answer ("is the reply usable?")
#   class     benign  = every repeat correct, only the wording/thinking moved
#             defect  = at least one repeat wrong -- the only class that should cost throughput
# plus the summary counts. The logprob modes above are the scalpel for WHY; this is the verdict on WHETHER it
# matters. Both should be reported; neither alone decides. (This is also the right instrument to re-argue the
# MTP=0 default: it was set on "13/48 answers move", which says nothing about whether they move to something worse.)
if os.environ.get("MODE") == "answers":
    reps = int(os.environ.get("REPS", "6"))
    EFFORT = os.environ.get("EFFORT", "low")
    # Chat, not raw completions -- that is what a client actually sees. Measured the difference on 2026-12-04: the
    # raw /v1/completions continuation of "There are 17 apples and I eat 3..." buries a reasoning span inside the
    # reply, and taking the last number out of it reported 6/14 questions WRONG on a serve that answers 14, 27 and
    # 28 correctly through /v1/chat/completions (reasoning split by the qwen3 parser). A gate that grades the
    # plumbing instead of the answer is worse than no gate.
    def askc(q):
        body = {"model": MODEL, "messages": [{"role": "user", "content": q}], "temperature": 0,
                "max_tokens": int(os.environ.get("MAXOUT", "400"))}
        if EFFORT != "":
            body["chat_template_kwargs"] = {"reasoning_effort": EFFORT}
        req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        d = json.loads(urllib.request.urlopen(req, timeout=600).read())
        ch = d["choices"][0]["message"]
        return ((ch.get("content") or "").strip(),
                (d["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"))
    # (question, kind, expectation). Kinds: num (last number in the reply), word (last of the listed words).
    PROBES = [
        ("What is 17*23? Answer with the number only.", "num", "391"),
        ("What is 144/12 + 19? Answer with the number only.", "num", "31"),
        ("A book costs 12.40. I buy 7 with no tax. Total? Number only.", "num", "86.8"),
        ("There are 17 apples and I eat 3. How many are left? Number only.", "num", "14"),
        ("Which is larger, 3^4 or 4^3? Answer with the expression only.", "word", "3^4|4^3"),
        ("Is this grammatical: 'The cats are sleeping.' Answer yes or no.", "word", "yes|no"),
        ("f(x) = 3x. What is f(9)? Number only.", "num", "27"),
        ("How many days are in February 2026? Number only.", "num", "28"),
        ("If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies? yes or no",
         "word", "yes|no"),
        ("Convert 5 km to meters. Number only.", "num", "5000"),
        ("Round 3.14159 to three decimals. Number only.", "num", "3.142"),
        ("What is 23 percent of 200? Number only.", "num", "46"),
        (f"{haystack(1)}\n\nThe secret number is 4731. What is the secret number? Number only.", "num", "4731"),
        ("Three items cost 4.99 each. Total? Number only.", "num", "14.97"),
    ]

    def extract(text, kind, expect):
        """The answer a reply gives: the last number for `num`, the LAST-occurring listed word for `word`.

        Word matching is on WORD BOUNDARIES, and it was not until 2026-12-11. It used to be `text.rfind(word)`,
        a bare substring search -- and probe 8 ("If all Bloops are Razzies ... are all Bloops definitely
        Lazzies? yes or no", correct answer YES) came back as moved-and-wrong with answers ['no','yes']:

            probe  8: agree=10/12 correct=2/12 DEFECT answers=['no', 'yes'] expect=yes|no reasoning~62

        Eight raw replies, printed to settle it: the model answered **yes** in all eight (the word "yes" sits at
        index 2 every time), and `rfind("no")` matched inside **"not"** -- this family's yes/no answers routinely
        end with a caveat like "(Note: the reverse doesn't hold: not all Lazzies are Bloops)". So the probe was
        reporting whether the reply happened to contain the letters n-o inside another word, and grading that as a
        defect. Measured on the live serve at MTP=2, REPS=12: 5 of 8 replies contained "not", 3 did not, and the
        split followed exactly.

        This is the same failure the file's own header warns about -- "a gate that grades the plumbing instead of
        the answer is worse than no gate" -- one level down: the grader was reading plumbing (substring positions)
        where it meant to read an answer. Lookarounds rather than \b because two of the listed words start or end
        in a non-word character (`3^4`, `4^3`).

        EARLIEST occurrence wins, and getting there took three measurements because two of them were mine:
          1. boundaries fixed but `max(hits)` kept -> probe 8 still read agree=6/12 DEFECT. Twelve raw replies
             printed: all twelve opened "**Yes.**" at index 2, and most also carried a standalone `no` LATER inside
             the caveat ("the converse fails: not all Lazzies are Bloops"). The last-occurrence rule read the
             caveat as the verdict.
          2. first positions but still `max(hits)` -> STILL wrong, and this is the part worth writing down:
             `max` over `(pos, word)` tuples compares position FIRST, so switching pos[-1] to pos[0] changed which
             occurrence was compared without changing WHICH WORD won. yes@2 vs no@300 still selected "no".
             Reproduced three times (agree=7/12 correct=5/12) while 36 hand-run samples of the same question all
             extracted "yes" -- the disagreement between my replication and the tool is what found it, because I had
             written `y < n` by hand instead of reusing max().
        So: earliest occurrence, smallest position. This family leads with its verdict; the residual risk is a reply
        that echoes the question before answering (`3^4|4^3`), which is why `answers=[...]` prints per probe rather
        than only in the summary -- an extraction that guesses wrong should be visible beside the number it made.
        """
        if kind == "num":
            nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
            if not nums:
                return None
            return nums[-1].replace(",", "")
        low = text.lower()
        hits = []
        for w in expect.split("|"):
            w = w.strip().lower()
            if not w:
                continue
            pos = [m.start() for m in re.finditer(rf"(?<!\w){re.escape(w)}(?!\w)", low)]
            if pos:
                hits.append((pos[0], w))
        # min, not max: the tuple's first element is a position and max() would compare it -- see the docstring.
        return min(hits)[1] if hits else None

    def ok(got, expect):
        if got is None:
            return False
        want = expect.split("|")[0] if "|" in expect else expect
        if re.fullmatch(r"-?[\d.]+", want):
            try:
                return abs(float(got) - float(want)) <= 1e-6 * max(1.0, abs(float(want)))
            except ValueError:
                return False
        return got.lower() == want.lower()

    agree_sum = flips_benign = flips_defect = identical_replies = 0
    for i, (q, kind, expect) in enumerate(PROBES):
        got, raw, rts = [], [], None
        for _ in range(reps):
            txt, rt = askc(q)
            got.append(extract(txt, kind, expect))
            raw.append(txt)
            rts = rt
        vals = [str(g) for g in got]
        top = max(set(vals), key=vals.count)
        agree = vals.count(top) / reps
        ncorrect = sum(1 for g in got if ok(g, expect))
        moved = len(set(raw)) > 1
        cls = "steady" if not moved else ("benign" if ncorrect == reps else "DEFECT")
        agree_sum += agree
        if moved and ncorrect == reps:
            flips_benign += 1
        if moved and ncorrect < reps:
            flips_defect += 1
        if not moved:
            identical_replies += 1
        print(f"probe {i:>2}: agree={vals.count(top)}/{reps} correct={ncorrect}/{reps} {cls:<6} "
              f"answers={sorted(set(vals))[:4]} expect={expect} reasoning~{rts}", flush=True)
    n = len(PROBES)
    print(f"SUMMARY answers: mean agreement {agree_sum/n:.2f}   replies identical {identical_replies}/{n}   "
          f"moved-but-still-correct {flips_benign}   moved-and-wrong {flips_defect}   effort={EFFORT or 'server default'}")
    print("        (moved-and-wrong is the number that should cost throughput; the others are diagnostics)")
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
