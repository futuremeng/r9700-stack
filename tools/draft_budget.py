#!/usr/bin/env python3
"""draft_budget.py -- what rung 5 costs on THIS box, and what it buys. usage: [tools in tools/]

    python3 tools/draft_budget.py                    # the arithmetic, with the number it is missing named
    python3 tools/draft_budget.py --prefill 8000     # a measured target prefill throughput, in tokens/s
    python3 tools/draft_budget.py --dry              # print what would be computed and from what

Rung 5 of notes/reaching-16.md is "a 16-wide drafter, trained", and the question asked on 2026-12-09 was whether it is
a window or a soak. The answer is arithmetic, and the arithmetic has exactly one number in it that nobody has measured
here -- the target's prefill throughput at training sequence length -- so everything else is printed and that one is
named with the command that produces it.

WHAT THE PRESETS SAY (SpecForge, fetched 2026-12-09, main):
  * DFlash's own reference preset for Qwen3-8B is `block_size: 16` -- 5 draft layers, 4096 hidden, target taps
    [1, 9, 17, 25, 33], `num_anchors: 512`. So 16 is not an exotic ask for this family; it is its default.
  * RadixArk's pack for OUR model ships 8 (anchor + 7 proposals), taps [19, 23, 27, 31, 35], 395,158,784 BF16 params.
  * Its training recipe is 10,000 steps, batch 4 per GPU, 8 GPUs per node, sequence 3072, 6 epochs over ShareGPT, and
    it runs DISAGGREGATED -- the target is served while the drafter trains -- so the trainer's memory is the drafter's,
    not the target's.
  * A DMTP release note in the same repo mentions a step-7000 export passing artifact checks: ~7,000 steps is a
    known-good size for this family, which is 0.7x of the recipe above.

WHAT IT DEPENDS ON, which is rung 4: a 16-wide drafter only pays if rounds chain, and
  chaining needs the shallow stage from r9700_vllm/spec/prefix_stage.py. A 16-wide block with depth 1 is 16 tokens per
  STEP -- which is what rung 4 reaches at 8-wide depth 2, so rung 5 buys a wider block and not a different ceiling.

WHAT GROWS AND WHAT DOES NOT: block width is a field in the preset and a property of the objective's mask slots, not a
layer count or a parameter count. A 16-wide Qwen4 drafter is the same ~395M-parameter network; what changes is that
each training example carries 16 mask slots and each served verification is 16 rows. So rung 5 costs a training run,
not a bigger model -- and rung 4's ceiling moves from 2 x 8 to 2 x 16 without a single new line of scheduler.
"""
from __future__ import annotations

import argparse
import json
import sys

# SpecForge, main, 2026-12-09. Provenance is part of a constant: a recipe without its source is a rumour.
DFLASH_PRESET = {
    "source": "sgl-project/SpecForge specforge/config/draft/presets/qwen3-8b-dflash.yaml (2026-12-09)",
    "block_size": 16, "draft_layers": 5, "hidden": 4096, "num_anchors": 512,
}
DFLASH_RECIPE = {
    "source": "sgl-project/SpecForge examples/configs/offline/colocated/qwen3-8b-dflash.yaml (2026-12-09)",
    "max_steps": 10000, "batch_per_gpu": 4, "gpus": 8, "max_length": 3072, "epochs": 6,
    "known_good_steps": 7000,       # a DMTP export at step 7000 is described as having passed artifact checks
}
OUR_PACK = {
    "source": "RadixArk/Qwen4-35B-A3B-Dflash2 card (2026-12-07)",
    "block_size": 8, "draft_layers": 5, "hidden": 2048, "params": 395_158_784, "dtype_bytes": 2,
    "taps": [19, 23, 27, 31, 35], "draft_kv_bytes_per_token": 5120,
}
BOX = {"cards": 4, "gib_per_card": 32}


def memory_gib(params: int, dtype_bytes: int = 2, optim: bool = True) -> dict:
    """Weights, optimizer states and a margin for activations. Adam is fp32 master + two moments, so 12 B/param
    when optimiser states are counted, which is the number that decides whether a drafter fits beside a target."""
    w = params * dtype_bytes / 2**30
    o = params * 12 / 2**30 if optim else 0.0
    return {"weights_gib": round(w, 3), "optimizer_gib": round(o, 3),
            "resident_gib": round(w + o, 3), "with_activation_margin_gib": round((w + o) * 1.25 + 0.5, 3)}


def tokens(steps: int, batch_per_gpu: int, gpus: int, seq: int) -> int:
    """Target tokens a run consumes: every sequence it trains on is a target forward."""
    return steps * batch_per_gpu * gpus * seq


def wall_hours(target_tokens: int, tok_per_s: float) -> float:
    return target_tokens / tok_per_s / 3600.0


def ceiling(width: int, depth: int) -> int:
    """Rung 4's ceiling: tokens a round could commit if every block were fully accepted."""
    return width * depth


def plan(prefill: float | None = None, steps: int | None = None, gpus: int | None = None) -> dict:
    r, p = DFLASH_RECIPE, OUR_PACK
    steps = steps or r["max_steps"]
    gpus = gpus or BOX["cards"]
    mem = memory_gib(p["params"], p["dtype_bytes"])
    seq = r["max_length"]
    tok = tokens(steps, r["batch_per_gpu"], gpus, seq)
    out = {"recipe": r["source"], "preset": DFLASH_PRESET["source"], "pack": p["source"],
           "steps": steps, "gpus": gpus, "batch_per_gpu": r["batch_per_gpu"], "seq": seq,
           "drafter": mem,
           "per_card_headroom_gib": round(BOX["gib_per_card"] - mem["with_activation_margin_gib"], 2),
           "target_tokens": tok,
           "what_grows": "block width is a preset field and a property of the objective's mask slots, not a layer or "
                         "parameter count: a 16-wide Qwen4 drafter is the same ~395M-parameter network",
           "ceiling": {"now": ceiling(p["block_size"], 2), "rung5": ceiling(16, 2),
                       "rung5_max": ceiling(16, 4)},
           "disaggregated": "the trainer's memory is the drafter's and not the target's: SpecForge runs DFlash with "
                            "the target served and the drafter trained apart, so 4 x 32 GiB is not the constraint "
                            "the target is"}
    if prefill:
        out["wall_hours"] = round(wall_hours(tok, prefill), 1)
        out["prefill"] = prefill
    else:
        out["missing"] = ("the target's prefill throughput at 3072 tokens on 4 cards. Everything else here is "
                          "arithmetic; this one is a measurement, and a wall time quoted without it would be a guess "
                          "with two decimal places.")
        out["measure_it_with"] = "python3 bench/prefill.py 2000 8000      # tokens/s, no prefix-cache hits"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefill", type=float, help="measured target prefill tok/s at training sequence length")
    ap.add_argument("--steps", type=int, help="override the recipe's step count (7000 is a known-good size)")
    ap.add_argument("--gpus", type=int, default=BOX["cards"])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        print(f"draft_budget DRY: recipe {DFLASH_RECIPE['source']}")
        print(f"  preset {DFLASH_PRESET['source']}")
        print(f"  pack   {OUR_PACK['source']}")
        print("  it computes: drafter memory (weights + fp32 Adam states + a 1.25x activation margin), target tokens"
              " consumed, wall hours if a prefill throughput is given, and rung 4's ceiling before and after.")
        print("  what it is missing is one measurement, and here is the command that produces it:")
        print("    python3 bench/prefill.py 2000 8000      # target prefill tok/s, no prefix-cache hits")
        print("  by hand: python3 tools/draft_budget.py --prefill <tok/s> --steps 7000")
        return 0
    p = plan(a.prefill, a.steps, a.gpus)
    print("draft budget -- what rung 5 costs")
    print(f"  recipe       {p['steps']} steps x {p['batch_per_gpu']}/GPU x {p['gpus']} GPUs x {p['seq']} tokens"
          f"   ({p['recipe']})")
    d = p["drafter"]
    print(f"  drafter      {OUR_PACK['params']:,} params: {d['weights_gib']} GiB weights + {d['optimizer_gib']} GiB "
          f"fp32 Adam states = {d['resident_gib']} GiB resident, {d['with_activation_margin_gib']} GiB with margin")
    print(f"  headroom     {p['per_card_headroom_gib']} GiB on each {BOX['gib_per_card']} GiB card -- and "
          f"{p['disaggregated']}")
    print(f"  target work  {p['target_tokens']:,} tokens of target forward")
    print(f"  what grows   {p['what_grows']}")
    c = p["ceiling"]
    print(f"  rung 4 ceiling  now {c['now']} tokens/round (2 x 8)  ->  {c['rung5']} at 16-wide depth 2, "
          f"{c['rung5_max']} at depth 4 -- with no new scheduler line")
    if "wall_hours" in p:
        print(f"  wall time      {p['wall_hours']} h at {p['prefill']:,.0f} tok/s of target prefill")
    else:
        print(f"  missing        {p['missing']}")
        print(f"                 {p['measure_it_with']}")
    print(f"  a shorter run   {DFLASH_RECIPE['known_good_steps']} steps is a size this family has exported and "
          f"checked before; the arithmetic above takes --steps {DFLASH_RECIPE['known_good_steps']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())