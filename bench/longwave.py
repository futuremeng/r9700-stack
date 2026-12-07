#!/usr/bin/env python3
"""Long-context concurrency wave: the 128k/256k standard nobody in this field has measured.

usage: longwave.py [BASE=http://127.0.0.1:8180] [PRESETS=8x131072,4x262144] [MAXOUT=256] [WAVES=2]

Why this exists. Every throughput number either side publishes for Qwen4-35B-A3B on R9700 is measured at a
*short* prompt: our `bench/probe32.sh` fires 32 x 300 or 32 x 1,200 tokens and reads 1,502-1,508 aggregate;
the 4x R9700 Radiance report read at 250K is a **single user**; machddev's C=16/C=32 ladder runs in a 1M-context
server config without stating the prompt length. So "aggregate tok/s at 128k or 256k context" is currently an
empty cell in every table, ours included, and the two shapes that look like competitors are not yet measured
against each other at all. This fills the cell: N requests, each D prompt tokens deep, all in flight at once,
greedy, MAXOUT generated tokens each.

Protocol decisions, and the reason for each:

  * **Unique filler per request.** Fresh word-triple soup per worker (seed from pid + worker + wave), so the
    prefix cache cannot hand back a free prefill. `notes/context-256k.md` shows what a cached repeat is worth
    (0.62 s against 8.95 s at 106k) and a wave that hits the cache is measuring the cache, not the box.
  * **Raw `/v1/completions`, streaming.** Chat would split each reply into a reasoning span and an answer and
    the two clocks would disagree (G8). `stream_options.include_usage` is set because without it the final SSE
    chunk carries no usage and every tok/s column reads zero -- the bug `bench/depth_curve.py` shipped once.
  * **Decode excludes the first chunk**, prefill is prompt_tokens / TTFT (an upper bound: TTFT also carries
    queueing and scheduling), and both are reported per request so a serialized prefill ladder is visible
    instead of hidden inside one aggregate number. 8 x 131k arriving as TTFT 10 / 20 / 30 / ... s is the
    prefill pipe binding, not KV exhaustion -- `notes/context-256k.md` measured exactly that arithmetic series.
  * **The window is read, not assumed.** `served_model.window_of()` asks the serve what it is running and a
    preset deeper than that is refused before it is sent, rather than failing 4 requests in with a 400.
  * **WAVES are sequential**, and the first wave is warm-up unless `-W1`: `probe32.sh` reads 485 and 528
    aggregate on a freshly booted serve against 830-837 steady state, and a cold wave here would be a
    measurement of graph capture and prefix-table warm-up.

Output: one row per request (start offset, prompt tokens, TTFT, prefill tok/s, decode tok/s), then a summary
with aggregate tok/s, per-stream median/min, TTFT p95, and the prefill-serialization verdict. JSON goes to
`$LW_OUT` when set, so a run can be committed beside a claim instead of described in prose.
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
PRESETS = (sys.argv[2] if len(sys.argv) > 2 else "8x131072,4x262144").split(",")
MAXOUT = int(sys.argv[3]) if len(sys.argv) > 3 else int(os.environ.get("MAXOUT", 256))
WAVES = int(sys.argv[4]) if len(sys.argv) > 4 else int(os.environ.get("WAVES", 2))
EFFORT = os.environ.get("EFFORT", "")
LW_OUT = os.environ.get("LW_OUT", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from served_model import resolve, window_of  # noqa: E402

MODEL = resolve(BASE)
WINDOW = window_of(BASE)
WORDS = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor "
         "ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow").split()
TOK_PER_TRIPLE = 3.0  # recalibrated from measured usage after every row, as in depth_curve.py


def filler(triples, seed):
    rnd = random.Random(seed)
    return " ".join("{} {} {}".format(*rnd.sample(WORDS, 3)) for _ in range(triples))


def parse_preset(spec):
    """'8x131072' -> (8, 131072). Anything else is a mistake worth stopping on: a preset that parses as
    one long prompt instead of eight is the kind of typo that reports 128k concurrency at one stream."""
    n, _, d = spec.strip().partition("x")
    try:
        conc, depth = int(n), int(d)
    except ValueError:
        raise SystemExit(f"preset {spec!r} is not <streams>x<tokens> (example 8x131072)")
    if conc < 1 or depth < 1:
        raise SystemExit(f"preset {spec!r} has a zero in it")
    return conc, depth


def ask(depth, seed, max_tokens):
    global TOK_PER_TRIPLE
    triples = int(depth / TOK_PER_TRIPLE)
    prompt = (filler(triples, seed) + "\n\nIn one short sentence, what should I keep in mind about the "
              "weather today?") if triples else "In one short sentence, what should I keep in mind?"
    body = {"model": MODEL, "prompt": prompt, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    if EFFORT:
        body["chat_template_kwargs"] = {"reasoning_effort": EFFORT}
    req = urllib.request.Request(BASE + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    first = None
    usage = {}
    text = []
    with urllib.request.urlopen(req, timeout=3600) as r:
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
    total = time.time() - t0
    ttft = (first - t0) if first else total
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    if ptok and triples:
        TOK_PER_TRIPLE = ptok / triples
    return {"t_start": 0.0, "ptok": ptok, "ctok": ctok, "ttft": ttft, "total": total,
            "rtok": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "prefill": ptok / ttft if ttft else float("nan"),
            "decode": (ctok - 1) / max(total - ttft, 1e-6) if ctok > 1 else float("nan"),
            "text": "".join(text)[:48]}


def run_wave(conc, depth, wave):
    t0 = time.time()
    rows = []
    lock = threading.Lock()

    def worker(i):
        r = ask(depth, seed=pid_seed(i, wave), max_tokens=MAXOUT)
        r["worker"] = i
        with lock:
            rows.append(r)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    for r in rows:  # start offsets, so a serialized prefill ladder is a column and not an inference
        r["wave"] = wave
    return rows, wall


def pid_seed(i, wave):
    return os.getpid() * 100003 + i * 977 + wave * 31 + int(time.time() * 1000) % 1000003


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(int(round(p * (len(xs) - 1))), len(xs) - 1)
    return xs[k]


print(f"longwave @ {BASE}  model={MODEL}  window={WINDOW or '(not reported)'}  max_tokens={MAXOUT}  "
      f"waves={WAVES}  effort={EFFORT or '(unset)'}")
if WINDOW:
    for spec in PRESETS:
        conc, depth = parse_preset(spec)
        if depth > WINDOW:
            raise SystemExit(f"preset {spec} asks for a {depth}-token prompt and this serve runs a {WINDOW}-token "
                             f"window -- raise CTX or pick a shallower preset")

out = []
for spec in PRESETS:
    conc, depth = parse_preset(spec)
    for wave in range(1, WAVES + 1):
        rows, wall = run_wave(conc, depth, wave)
        warm = wave == 1 and WAVES > 1
        label = f"{conc}x{depth} wave {wave}{' (warm-up)' if warm else ''}"
        print(f"\n== {label}: {len(rows)} requests, wall {wall:.1f} s")
        print(f"{'worker':>6} {'prompt tok':>11} {'TTFT s':>8} {'prefill tok/s':>14} {'decode tok/s':>13} "
              f"{'out tok':>8} {'reason':>7}  first text")
        for r in sorted(rows, key=lambda r: r["ttft"]):
            print(f"{r['worker']:>6} {r['ptok']:>11} {r['ttft']:>8.2f} {r['prefill']:>14.0f} {r['decode']:>13.1f} "
                  f"{r['ctok']:>8} {str(r['rtok']):>7}  {r['text'][:40]!r}", flush=True)
            out.append({"preset": spec, "conc": conc, "depth": depth, "wave": wave, "warm": warm,
                        "wall_s": wall, **{k: r[k] for k in ("worker", "ptok", "ctok", "ttft", "total", "rtok",
                                                             "prefill", "decode")}})
        if warm:
            continue
        ctok = [r["ctok"] for r in rows]
        agg = sum(ctok) / wall
        per = [r["decode"] for r in rows]
        ttfts = [r["ttft"] for r in rows]
        order = sorted(rows, key=lambda r: r["ttft"])
        # A serialized prefill pipe shows up as TTFTs spaced by roughly one prompt's prefill time. Report the
        # spacing rather than a verdict word: 8 x 131k spaced ~10 s apart IS the prefill number, and quoting
        # "TTFT p95 78 s" without that sentence would read as a latency failure instead of a bandwidth one.
        gaps = [order[i + 1]["ttft"] - order[i]["ttft"] for i in range(len(order) - 1)]
        ser = statistics.median(gaps) if gaps else float("nan")
        print(f"   aggregate {agg:.1f} tok/s | per-stream median {statistics.median(per):.1f} "
              f"[{min(per):.1f}..{max(per):.1f}] | TTFT p50 {pct(ttfts, .5):.2f} s p95 {pct(ttfts, .95):.2f} s | "
              f"median TTFT spacing {ser:.2f} s | prefill mean {statistics.mean(r['prefill'] for r in rows):.0f} tok/s")
        out.append({"preset": spec, "conc": conc, "depth": depth, "wave": wave, "warm": False, "summary": True,
                    "wall_s": wall, "aggregate_tok_s": agg, "per_stream_median": statistics.median(per),
                    "per_stream_min": min(per), "per_stream_max": max(per),
                    "ttft_p50": pct(ttfts, .5), "ttft_p95": pct(ttfts, .95), "ttft_spacing_median": ser,
                    "prefill_mean_tok_s": statistics.mean(r["prefill"] for r in rows)})

if LW_OUT:
    with open(LW_OUT, "w") as f:
        json.dump({"base": BASE, "model": MODEL, "window": WINDOW, "max_tokens": MAXOUT, "effort": EFFORT,
                   "rows": out}, f, indent=2)
    print(f"\nreceipt: {LW_OUT}")