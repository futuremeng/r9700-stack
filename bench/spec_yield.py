#!/usr/bin/env python3
"""spec_yield.py [BASE] [MODEL] [TOKENS] -- what one engine step buys, in the unit this box is judged in.

usage
    python3 bench/spec_yield.py                                   # http://127.0.0.1:8180, model from /v1/models
    python3 bench/spec_yield.py http://127.0.0.1:8180 Qwen4-35B-A3B 200
    python3 bench/spec_yield.py --dry                              # print the plan, touch nothing
    python3 bench/spec_yield.py --out bench/results/spec-yield-<ts>.json

Why this file exists (notes/reaching-16.md rung 0). Every number this repo publishes about its drafter is tok/s, and
the one unit that decides whether a wider block pays on a box whose decode step is bound by CUDA-graph node count
(~2.3 us/node, ~400 nodes, 0.90 ms replay floor) is ACCEPTED TOKENS PER VERIFICATION ROUND. Nobody has published that
for our own stack, so every comparison we have made is tok/s against somebody else's tok/s taken on other hardware.
Two external numbers do exist in that unit and are printed beside the measurement so it arrives with somewhere to
stand: DFlash2's AL for THIS model (RadixArk/Qwen4-35B-A3B-Dflash2 card, pooled 4.354 at T=1.0 / 4.664 greedy, 40,960
context on a GB300 TP1, 2,430 calls) and LoopMax's tau (13.04 / 14.82 / 21.17 per graph launch, H200).

THE METER, and why there are two columns. vLLM 0.33.0's own docstring (vllm/v1/spec_decode/metrics.py) defines the
mean acceptance length as 1 + accepted/drafts, "conventionally including bonus tokens", while bench/ds41/spectune.py
and bench/ds41/drafter_selftest.py have always printed exactly that. A drafter's published AL/tau is output tokens per
verification step, which is the same meter. So:

    accepted/round   raw acceptance, no bonus        <- what an earlier note here recorded as 2.21
    MAL              1 + accepted/rounds             <- comparable to DFlash2's AL and LoopMax's tau

Whether 2.21 included the bonus was never established when it was written down. The two columns exist so the next
measurement cannot repeat that ambiguity. Do not compare one column against the other's published number.

Skips are printed, never silent, and each one says what it needs:
  * no server            -> the two commands that would produce one
  * server, no drafter   -> no MAL is printed at all, because a drafter that never ran reports nothing, and 1.0 read
                            off an empty window would look like a healthy measurement of a broken drafter
  * a workload with no rounds -> named, with its own counters

The engine also tells on itself: the number of spec_decode_num_accepted_tokens_per_pos labels IS num_speculative_tokens,
so the printed drafter width is the engine's own report, not this script's assumption.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

# Same two prompts as bench/ds41/drafter_selftest.py, same greedy/thinking-off shape, so a prose AL measured here and
# an acceptance rate measured there are the same measurement.
PROSE = "Write a 500-word essay about the history of lighthouses. Use varied vocabulary and no repetition."
CODE = ("Write a complete Python module implementing an LRU cache class with get/put, type hints and a docstring, "
        "plus three unit tests.")

COUNTERS = {
    "drafts": "vllm:spec_decode_num_drafts",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens",
    "accepted": "vllm:spec_decode_num_accepted_tokens",
}
PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
# Rung 0's comparators. Config and hardware are part of each number; a comparator without its config is a rumour.
COMPARATORS = [
    ("ours, 4x R9700, MTP=2", "2.21 per step", "notes/qwen4-35b-a3b.md, engine counters; bonus inclusion never "
                                                 "established -- read it off the column printed above, not from here"),
    ("DFlash2 block 8, SAME model", "AL 4.354 @ T=1.0 / 4.664 greedy",
     "RadixArk/Qwen4-35B-A3B-Dflash2 card: 40,960 ctx, GB300 TP1, NVFP4 target, block verification, 2,430 calls"),
    ("LoopMax, per graph launch", "tau 13.04 / 14.82 / 21.17",
     "arXiv 2612.11533 on one H200, looped targets (Ouro 1.4B / Ouro 2.6B / Huginn 3.5B) -- not our model family"),
    ("no drafter, this box", "1.0 by construction", "MTP=0 arm; a yield figure without this row is not a measurement"),
]


def metrics(base: str, timeout: int = 30) -> dict:
    """Deltas-free snapshot of the spec-decode counters. Position labels are kept as [k] suffixes, as spectune does."""
    txt = urllib.request.urlopen(base + "/metrics", timeout=timeout).read().decode()
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#") or "_created" in line:
            continue
        m = re.match(r'(vllm:[a-z_]+?)(?:_total)?(\{[^}]*\})?\s+([0-9.e+-]+)$', line)
        if not m:
            continue
        name, lab, v = m.group(1), m.group(2) or "", float(m.group(3))
        if not (name in COUNTERS.values() or name.startswith(PER_POS)):
            continue
        pos = re.search(r'position="(\d+)"', lab)
        key = name + (f"[{pos.group(1)}]" if pos else "")
        out[key] = out.get(key, 0.0) + v
    return out


def delta(a: dict, b: dict) -> dict:
    return {k: b.get(k, 0.0) - a.get(k, 0.0) for k in set(a) | set(b)}


def yield_of(d: dict) -> dict:
    """One measurement, in both columns, plus what the engine says about itself. No rounding to hide a zero."""
    rounds = d.get(COUNTERS["drafts"], 0.0)
    draft_tokens = d.get(COUNTERS["draft_tokens"], 0.0)
    accepted = d.get(COUNTERS["accepted"], 0.0)
    positions = sorted(int(k.split("[")[1][:-1]) for k in d if k.startswith(PER_POS))
    per_pos = {}
    if rounds > 0:
        for k in sorted((k for k in d if k.startswith(PER_POS)),
                        key=lambda k: int(k.split("[")[1][:-1])):
            per_pos[k] = round(d[k] / rounds, 3)
    out = {"rounds": int(rounds),
           "draft_tokens_per_round": round(draft_tokens / rounds, 3) if rounds else None,
           "accepted_per_round": round(accepted / rounds, 3) if rounds else None,
           "mal": round(1 + accepted / rounds, 3) if rounds else None,
           "per_pos": per_pos,
           "engine_reported_width": len(positions) or None}
    return out


def ask(base: str, model: str, prompt: str, tokens: int, timeout: int = 1800) -> int:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "temperature": 0.0, "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int((json.loads(r.read()).get("usage") or {}).get("completion_tokens") or 0)


def discover(base: str) -> str:
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        ids = [m.get("id") for m in (json.loads(r.read()).get("data") or [])]
    if not ids:
        raise SystemExit(f"spec_yield: {base}/v1/models lists nothing; pass MODEL explicitly")
    return ids[0]


def report(name: str, y: dict, tokens: int) -> None:
    if not y["rounds"]:
        print(f"  {name:6s} SKIP  {tokens} tokens came back and the engine counted no verification round for them."
              f"\n          Either no drafter ran or this workload stopped before any decode step. A round count of "
              f"zero is not a yield of 1.0.", flush=True)
        return
    pp = " ".join(f"{v:.2f}" for v in y["per_pos"].values()) or "-"
    print(f"  {name:6s} {tokens:6d} tok  {y['rounds']:6d} rounds  width {y['draft_tokens_per_round']:.2f}"
          f"  accepted/round {y['accepted_per_round']:.3f}  MAL {y['mal']:.3f}  per-pos {pp}", flush=True)


def rows_width(rows: dict) -> int:
    """Fallback for a receipt whose engine reported no per-position counters: draft_tokens/rounds, if it reported rounds."""
    for y in rows.values():
        if y.get("draft_tokens_per_round"):
            return int(y["draft_tokens_per_round"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url", nargs="?", default=os.environ.get("BASE", "http://127.0.0.1:8180"))
    ap.add_argument("model", nargs="?", default="")
    ap.add_argument("tokens", nargs="?", type=int, default=int(os.environ.get("SY_TOKENS", "200")))
    ap.add_argument("--workloads", default=os.environ.get("SY_WORKLOADS", "prose,code"))
    ap.add_argument("--out", default=os.environ.get("SY_OUT", ""))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    wl = [w for w in a.workloads.split(",") if w]

    if a.dry:
        print(f"spec_yield DRY: base {base}, model {a.model or '(from /v1/models)'}, {a.tokens} tokens each, "
              f"workloads {wl}")
        print("  it differs two /metrics snapshots around each greedy request and prints both columns:")
        print("    accepted/round  no bonus          MAL  1 + accepted/rounds, comparable to DFlash2 AL and LoopMax tau")
        print("  by hand: python3 bench/spec_yield.py --out bench/results/spec-yield-<ts>.json")
        return 0

    try:
        base_model = a.model or discover(base)
        m0 = metrics(base)
    except (urllib.error.URLError, OSError, SystemExit) as e:
        print(f"spec_yield: {base} did not answer ({type(e).__name__}: {e}).")
        print("  what would produce one:  bash serve/native.sh    then  tail -40 $HOME/logs/sidecars-launch.log")
        return 2

    width = len([k for k in m0 if k.startswith(PER_POS)])
    if width == 0 and COUNTERS["drafts"] not in m0:
        print(f"spec_yield: {base} is up but reports no spec-decode counters at all -- this engine has no drafter.")
        print("  nothing is printed as a yield: an empty window read as 1.0 would look like a measurement.")
        print("  to get one:  MTP=2 bash serve/native.sh    or    DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 bash serve/native.sh")
        return 4

    print(f"spec_yield @ {base}  model={base_model}  {a.tokens} tokens, greedy, thinking off")
    # The self-report is printed from EVERY snapshot, not the first one: an engine that has served nothing yet emits
    # no per-position counters, and reading width off a cold /metrics would report 0 for a drafter that works.
    seen = [dict(m0)]
    rows, failed = {}, 0
    for name in wl:
        prompt = PROSE if name == "prose" else CODE if name == "code" else None
        if prompt is None:
            print(f"  {name:6s} SKIP  unknown workload; known: prose, code")
            continue
        try:
            before = metrics(base)
            tok = ask(base, base_model, prompt, a.tokens)
            after = metrics(base)
            seen.append(after)
            y = yield_of(delta(before, after))
        except Exception as e:                                    # noqa: BLE001 - one workload's death is not the run's
            print(f"  {name:6s} FAIL  {type(e).__name__}: {e}")
            failed += 1
            continue
        report(name, y, tok)
        rows[name] = {**y, "tokens": tok}

    width = len({k for s in seen for k in s if k.startswith(PER_POS)})
    print(f"  the engine reports {width} accepted-per-position counters => num_speculative_tokens={width}"
          if width else "  no accepted-per-position counter ever appeared: this drafter proposes no fixed block")

    print("\nwhere the number stands (config and hardware included; a comparator without its config is a rumour):")
    for who, value, src in COMPARATORS:
        print(f"  {who:32s} {value:34s} {src}")
    print("  compare the MAL column against AL and tau. Compare accepted/round against nothing else:")
    print("  llama.cpp's 'mean accepted length' and vLLM's MAL are different meters and have been equated once already.")

    if a.out:
        width = width or rows_width(rows)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"base": base, "model": base_model, "tokens": a.tokens, "workloads": wl,
                       "engine_reported_width": width, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "rows": rows, "failed": failed,
                       "comparators": [{"who": w, "value": v, "source": s} for w, v, s in COMPARATORS]}, f, indent=2)
        print(f"\nreceipt: {a.out}")
    if failed:
        print(f"spec_yield: {failed} workload(s) failed; the receipt lists only the rows that worked")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())