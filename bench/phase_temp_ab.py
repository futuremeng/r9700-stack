#!/usr/bin/env python3
"""bench/phase_temp_ab.py -- three-arm A/B of phase-aware sampling on AIME 2024 (N=30).

SmallTide's claim (docs/qwen4-benchmarks.md): T=0.9 inside the think block + T=0.6 for the answer
cut length stalls 33->26 at a fixed 16K budget and every newly-completed question was correct.
This tests the mechanism on OUR stack before any gateway/engine plumbing gets built:

  flat1.0 : T=1.0, top_p=0.95, top_k=20   (the checkpoint's generation_config = what our
                                            production serves clients that pass no temperature)
  flat0.7 : T=0.7, same top_p/top_k       (the "cool everything" compromise -- one flag away)
  phase   : two-pass approximation of SmallTide's native mid-stream switch:
              pass1  T=0.9  stop at the think-end tag -> the thinking span
                     (stall = hits its cap without ever emitting that tag)
              pass2  prompt + thinking + tag, at T=0.6, prefix-cache warm -> the answer
            budgets split THINK_CAP / (CAP-THINK_CAP) so the TOTAL cap equals the flat arms'.

NOTE: the think tags are built with chr() below -- literal tag strings in this file's source get
eaten by some layer of the tooling pipeline (observed 2026-12-06: a write containing them injected
tool-call markup into the middle of the file). Do not "simplify" TAG_END back to a literal.

Prompts are rendered client-side from the checkpoint's chat_template.jinja (the generation loss-mask
markers carry no output text and are stripped) so pass 2 is a token-exact continuation of pass 1 and
lands on the prefix cache. Every arm uses the same per-problem seed for pairing.

Metrics: accuracy (integer extraction; AIME answers are 0..999), finish reason, completion tokens,
stall = finish=length or a repetition cycle in the tail. Raw outputs land in /tmp/phase_temp_ab.json.

usage: python3 bench/phase_temp_ab.py [BASE=http://127.0.0.1:8180]  (CONC=10 CAP=16384 ARMS=flat1.0,flat0.7,phase)
"""
import concurrent.futures as cf
import json
import os
import re
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8180").rstrip("/")
CONC = int(os.environ.get("CONC", "10"))
CAP = int(os.environ.get("CAP", "16384"))
THINK_CAP = int(os.environ.get("THINK_CAP", str(CAP - 4096)))
ARMS = os.environ.get("ARMS", "flat1.0,flat0.7,phase").split(",")
SEED_BASE = int(os.environ.get("SEED_BASE", "1000"))

# think-end tag, assembled so no literal tag string appears in this source (see NOTE above)
TAG_END = chr(60) + chr(47) + "think" + chr(62)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve          # the name comes from the SERVE, and resolve() fails loudly: an
                                          # unreachable serve or an empty /v1/models is a SystemExit carrying
                                          # the reason. The `try/except Exception` that sat here fell back to a name
                                          # remembered in this file -- a probe that reached no model, reported as a
                                          # measurement.
SERVED = resolve(BASE)

TEMPLATE = "/home/jiulu/models/Qwen4-35B-A3B-FP8-Abliterated/tokenizer-compat/chat_template.jinja"


def render_prompt(problem):
    from jinja2 import Environment
    src = open(TEMPLATE).read()
    src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    tpl = Environment().from_string(src)
    return tpl.render(messages=[{"role": "user", "content": problem}],
                      add_generation_prompt=True, tools=None)


def ask(prompt, temperature, max_tokens, stop=None, seed=0, timeout=2400):
    body = {"model": SERVED, "prompt": prompt, "temperature": temperature,
            "top_p": 0.95, "top_k": 20, "max_tokens": max_tokens, "seed": seed}
    if stop:
        body["stop"] = stop
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.load(r)
    return j, time.time() - t0


def has_repetition(text, window=48, reps=3):
    tail = text[-6000:]
    seen = {}
    for i in range(0, max(len(tail) - window, 1), 16):
        s = tail[i:i + window]
        if len(s) == window and s.strip():
            seen[s] = seen.get(s, 0) + 1
            if seen[s] >= reps:
                return True
    return False


def extract_answer(text):
    """AIME answers are integers 0..999.

    POSITION-based: the match appearing LAST in the text wins across all patterns. Run 1 of this
    experiment scored by pattern priority and was wrong on phase#60 -- the model hypothesized
    "answer is 252" mid-reasoning and then concluded with \\boxed{204} (the gold answer); a
    priority-ordered extractor read the hypothesis. The final boxed/last-stated answer is the
    convention; position resolves it.
    """
    tail = text[-3000:]
    best = None  # (start_pos, value, how)
    for pat, how in ((r"[Aa]nswer\s*(?:is|:)\s*\**\s*(\d{1,3})\b", "stated"),
                     (r"\\boxed\{\s*(\d{1,3})\s*\}", "boxed")):
        for m in re.finditer(pat, tail):
            if best is None or m.start() > best[0]:
                best = (m.start(), int(m.group(1)), how)
    if best:
        return best[1], best[2]
    ints = re.findall(r"(?<![\d.])(\d{1,3})(?![\d.])", tail)
    if ints:
        return int(ints[-1]), "last-int"
    return None, "none"


def run_one(item):
    idx, problem, answer = item
    prompt = render_prompt(problem)
    seed = SEED_BASE + idx
    rec = {"idx": idx, "gold": answer}

    def flat(temp):
        j, wall = ask(prompt, temp, CAP, seed=seed)
        ch = j["choices"][0]
        text = ch.get("text") or ""
        got, how = extract_answer(text)
        return {"temp": temp, "finish": ch.get("finish_reason"),
                "ctok": (j.get("usage") or {}).get("completion_tokens"),
                "wall_s": round(wall, 1), "got": got, "how": how,
                "correct": got == answer,
                "stalled": ch.get("finish_reason") == "length" or has_repetition(text),
                "text_tail": text[-1500:]}

    def phase():
        j1, w1 = ask(prompt, 0.9, THINK_CAP, stop=[TAG_END], seed=seed)
        ch1 = j1["choices"][0]
        gen1 = ch1.get("text") or ""
        think_done = TAG_END in (j1.get("choices")[0].get("stop_reason") or "") or \
                     (ch1.get("finish_reason") == "stop" and len(gen1) > 0 and not gen1.endswith(TAG_END))
        # vLLM puts the matched stop string in finish details; be liberal: if pass1 ended on 'length'
        # it never reached the tag. Otherwise treat as done unless the text is empty.
        think_done = ch1.get("finish_reason") != "length" and len(gen1.strip()) > 0
        cont = prompt + gen1 + ("" if gen1.endswith(TAG_END) else TAG_END)
        j2, w2 = ask(cont, 0.6, CAP - THINK_CAP, seed=seed + 7)
        ch2 = j2["choices"][0]
        text = gen1 + (ch2.get("text") or "")
        got, how = extract_answer(text)
        return {"finish": ch2.get("finish_reason"),
                "ctok": ((j1.get("usage") or {}).get("completion_tokens", 0)
                         + (j2.get("usage") or {}).get("completion_tokens", 0)),
                "wall_s": round(w1 + w2, 1), "got": got, "how": how,
                "correct": got == answer, "think_done": think_done,
                "pass2_wall_s": round(w2, 1),
                "stalled": (not think_done) or ch2.get("finish_reason") == "length" or has_repetition(text),
                "text_tail": text[-1500:]}

    for arm in ARMS:
        try:
            rec[arm] = flat(1.0) if arm == "flat1.0" else (flat(0.7) if arm == "flat0.7" else phase())
        except Exception as e:
            rec[arm] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return rec


def main():
    import pyarrow.parquet as pq
    rows = pq.read_table("/tmp/aime2024.parquet").to_pylist()
    items = [(r["id"], r["problem"], int(r["answer"])) for r in rows]
    print(f"{len(items)} AIME-2024 problems, cap={CAP} (think {THINK_CAP}), conc={CONC}, "
          f"seed_base={SEED_BASE}, arms={','.join(ARMS)}", flush=True)

    results = []
    t_start = time.time()
    with cf.ThreadPoolExecutor(max_workers=CONC) as ex:
        for n, rec in enumerate(ex.map(run_one, items), 1):
            results.append(rec)
            marks = " ".join(
                f"{a}:{'ERR' if 'error' in rec.get(a, {}) else ('Y' if rec[a].get('correct') else 'n')}"
                for a in ARMS)
            print(f"  [{n:2d}/30] {marks}  ({time.time()-t_start:.0f}s)", flush=True)

    json.dump(results, open("/tmp/phase_temp_ab.json", "w"))
    print(f"\n=== summary (wall {time.time()-t_start:.0f}s) ===")
    for arm in ARMS:
        rs = [r[arm] for r in results if arm in r and "error" not in r[arm]]
        errs = sum(1 for r in results if "error" in r.get(arm, {}))
        if not rs:
            print(f"{arm}: all {errs} errored"); continue
        acc = sum(r["correct"] for r in rs) / len(rs) * 100
        answered = [r for r in rs if r["finish"] != "length" and not (arm == "phase" and not r.get("think_done", True))]
        stalls = sum(1 for r in rs if r["stalled"])
        ctok = sum(r["ctok"] or 0 for r in rs) / len(rs)
        acc_ans = sum(r["correct"] for r in answered) / len(answered) * 100 if answered else float("nan")
        extra = ""
        if arm == "phase":
            p2 = [r["pass2_wall_s"] for r in rs if "pass2_wall_s" in r]
            extra = f", pass2 warm wall avg {sum(p2)/len(p2):.1f}s"
        print(f"{arm:8s}: acc {acc:5.1f}% ({sum(r['correct'] for r in rs)}/{len(rs)})  "
              f"acc-on-answered {acc_ans:5.1f}%  stalls {stalls}  avg ctok {ctok:6.0f}{extra}"
              + (f"  [{errs} errors]" if errs else ""))


if __name__ == "__main__":
    main()
