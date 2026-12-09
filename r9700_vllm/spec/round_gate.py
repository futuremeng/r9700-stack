"""The block-and-extend gate rung 4 of notes/reaching-16.md needs -- and it is policy, not kernels.

LoopMax reaches 13-21 accepted tokens per graph launch without a 16-wide drafter because a ROUND is more than a block
(`loopmax/sglang/runtime/rounds.py`):

* a round is a front graph -- the drafter and the shallow stage on one 16-row block per lane, plus the verdict on every
  block -- then **up to `depth - 1` extend steps**, taken "when at least half of the lanes have MIN_MATCH or more
  matched drafts in their last block", then one full-depth pass over every block, and
* `LOOPMAX_BLOCKS` defaults to 2 with `MAX_DEPTH` 4, so 16-64 tokens per round; `=1` "turns hierarchical verification
  off entirely", for a single request too.
* between graphs the host reads one integer: how many lanes are at the gate.

That gate is a rule about counts, and a rule about counts can be written and checked without a GPU -- which is the
whole reason this file exists ahead of the window instead of inside it. Three decisions it owns:

1. **What one round is worth on THIS box**, from the width the engine reported and the MAL rung 1 measured, rather
   than from LoopMax's table. `plan()` gives the ceiling and `target()` the expectation, so rung 4's boot has a number
   to arrive at and a reason if it does not: 8-wide x depth 2 is 16 tokens per round, which is the 16 this whole
   question was about, and 4 x 8 is 32.
2. **When a lane may be given another block.** The gate is per round and across lanes, not per request: half the lanes
   at half a block is LoopMax's rule, and at one lane it degenerates to that lane having half a block -- which is the
   single-request path their `=1` case turns off. Both cases are named here rather than left to fall out of a
   comparison.
3. **What may be committed.** A round that extends has drafted tokens the full pass may reject, so a block's KV rows
   are provisional until `finish`; committing on the front's verdict is the silent failure mode this repo has met
   before, where the numbers look plausible and the text is wrong.

WHAT IT DOES NOT OWN: the shallow stage the extend steps verify with. That is prefix_stage's cut, and rung 4 is not
affordable without it -- `plan()` says so out loud when the stage is refused rather than computing a ceiling nobody can
reach.
"""
from __future__ import annotations

import json
import math
import os

# LoopMax's own bounds, kept because the point of this file is to be comparable with it and not to reinvent it.
MAX_DEPTH = 4
DEFAULT_DEPTH = 2


def min_match(block_width: int) -> int:
    """Half a block, rounded up. LoopMax's MIN_MATCH is 'at least half of the lanes have ... matched drafts'."""
    return max(1, math.ceil(block_width / 2)) if block_width else 0


def depth(knob: str = "R9K_ROUND_BLOCKS") -> int:
    """Blocks one verification may cover. 1 means no extension, which is a condition and not an absence."""
    raw = os.environ.get(knob)
    if raw is None:
        return DEFAULT_DEPTH
    try:
        d = int(raw)
    except ValueError:
        return DEFAULT_DEPTH
    return max(1, min(MAX_DEPTH, d))


def gate(block_width: int, per_lane_matches, lanes: int | None = None, d: int | None = None) -> dict:
    """May another block be drafted this round? One decision, with its counts and its reason.

    per_lane_matches: how many matched drafts each RUNNING lane holds in its last block -- one integer a lane. This
    counts LANES at the gate and not tokens, which is LoopMax's rule ("at least half of the lanes have MIN_MATCH or
    more matched drafts"); counting tokens instead would let one lane carrying a full block drag a round of eight
    through, and the round would then be drafted from a boundary half of it had not earned.
    """
    d = depth() if d is None else d
    per = list(per_lane_matches or [])
    lanes = lanes if lanes is not None else len(per)
    if not block_width:
        return {"extend": False, "blocks": 1, "reason": "no drafter reported a block width: nothing to extend"}
    if d <= 1:
        return {"extend": False, "blocks": 1, "depth": 1,
                "reason": "hierarchical verification is off (R9K_ROUND_BLOCKS=1): one block per round, which is what "
                          "MTP does today and is a legitimate arm to measure against"}
    mm = min_match(block_width)
    need = math.ceil(max(1, lanes) / 2)
    if lanes <= 0:
        return {"extend": False, "blocks": 1, "reason": "no lanes running: there is nothing to gate"}
    at = sum(1 for m in per if m >= mm)
    if at < need:
        return {"extend": False, "blocks": 1, "lanes": lanes, "at_gate": at, "need": need, "min_match": mm,
                "reason": f"{at} of {lanes} lane(s) hold {mm}+ matched drafts and {need} are needed: another block "
                          f"would be drafted from a boundary the round has not earned"}
    return {"extend": True, "blocks": d, "lanes": lanes, "at_gate": at, "need": need, "min_match": mm,
            "reason": f"{at} of {lanes} lane(s) are at the gate ({mm}+ of {block_width}); up to {d} blocks may chain "
                      f"in this round"}


def commit_rule() -> str:
    """What is provisional. A round's later blocks are drafted from a boundary the finish has not confirmed yet."""
    return ("a block's KV rows are provisional until the round's full-depth finish: an extend step drafts from the "
            "shallow boundary and the tokens it proposes may still be rejected, so the front's verdict commits at most "
            "the first block and the rest are appended only if the finish accepts them. Writing provisional rows into "
            "the caches the next step reads is the failure that looks plausible and is wrong.")


def plan(width: int | None, mal: float | None = None, d: int | None = None, stage_cut=None) -> dict:
    """What one round is worth here, and what it costs to find out.

    width: the engine's own reported num_speculative_tokens (spec_yield.py prints it). mal: accepted tokens per round,
    the meter DFlash2's AL and LoopMax's tau are in. Neither invented: a plan built on a published number from another
    box says so.
    """
    d = depth() if d is None else d
    p = {"depth": d, "max_depth": MAX_DEPTH, "min_match": min_match(width or 0),
         "block_width": width, "mal": mal, "shallow_cut": stage_cut}
    if not width:
        p["refused"] = True
        p["reason"] = "no block width: the engine has not reported a drafter, so there is no round to plan"
        return p
    if stage_cut is None:
        p["refused"] = True
        p["reason"] = ("no shallow stage: rung 4 verifies its extend steps with a prefix pass, and prefix_stage "
                       "refused a cut. Rung 3 first -- a ceiling nobody can reach is not a target")
        return p
    p["ceiling"] = d * width                       # tokens a round could commit if every block is fully accepted
    p["expectation"] = round(d * mal, 2) if mal else None
    p["comparator"] = ("LoopMax: 16-64 per round at width 16 and depth 2-4, tau 13.04/14.82/21.17, on one H200 for "
                       "looped targets" if width >= 16 else
                       "LoopMax's rounds are 16-wide; ours are narrower, so its tau is a ceiling and not a target")
    if mal:
        # The comparator is a claim, so it has to be evaluated and not asserted: 9.33 does not clear 13.04 and a
        # sentence that said it did would be the kind of number this repo has had to take back before.
        tau = 13.04
        clears = p["expectation"] >= tau
        nxt = min(MAX_DEPTH, d + 1)
        p["what_beats"] = round(p["ceiling"] / 2, 2)
        p["honest"] = (
            f"a round worth {p['expectation']} at this box's own MAL of {mal} clears LoopMax's tau of {tau} at depth "
            f"{d}: a rung-4 result, and it belongs beside a receipt path" if clears else
            f"a round worth {p['expectation']} at this box's own MAL of {mal} stays under LoopMax's tau of {tau}, "
            f"which is what depth {d} x a {width}-wide block predicts. The next depth is {nxt} and its ceiling would "
            f"be {nxt} x {width} = {nxt * width} -- measure one of the two and say which, not both")
    else:
        p["honest"] = ("no MAL for this drafter: run bench/spec_yield.py first. A ceiling without an expectation is "
                       "an upper bound nobody is aiming at")
    return p


def from_receipt(path: str) -> dict:
    """Rung 4's plan reads rung 1's receipt, because the arm's own number beats a published one from another box."""
    with open(path) as f:
        rec = json.load(f)
    rows = rec.get("rows") or {}
    widths = {r.get("engine_reported_width") for r in rows.values() if r.get("engine_reported_width")}
    mals = [r.get("mal") for r in rows.values() if r.get("mal")]
    return {"width": max(widths) if widths else None,
            "mal": round(sum(mals) / len(mals), 3) if mals else None,
            "label": rec.get("label", "?"), "git": rec.get("git", "?")}


def main() -> int:
    """`python3 -m r9700_vllm.spec.round_gate` -- the plan rung 4's boot starts from."""
    from . import prefix_stage
    width = os.environ.get("R9K_BLOCK_WIDTH")
    width = int(width) if width and width.isdigit() else None
    mal = os.environ.get("R9K_MAL")
    mal = float(mal) if mal else None
    receipt = os.environ.get("R9K_RECEIPT", "")
    if receipt:
        try:
            r = from_receipt(receipt)
            width = width or r["width"]
            mal = mal if mal is not None else r["mal"]
            print(f"  receipt      {receipt}  (arm {r['label']}, git {r['git']})")
        except OSError as e:
            print(f"  receipt      SKIP  {receipt} could not be read ({e.__class__.__name__}); falling back to env")
    cut = prefix_stage.choose(40).get("cut")
    p = plan(width, mal, stage_cut=cut)
    print("round gate -- what rung 4 would boot")
    if p.get("refused"):
        print(f"  REFUSED  {p['reason']}")
        return 2
    print(f"  depth        {p['depth']} blocks per verification (max {p['max_depth']}; R9K_ROUND_BLOCKS=1 is off)")
    print(f"  gate         a lane is at the gate with {p['min_match']}+ of {p['block_width']} matched drafts")
    print(f"  ceiling      {p['ceiling']} tokens per round if every block is fully accepted")
    print(f"  expectation  {p['expectation']} at this box's MAL of {p['mal']}" if p["expectation"]
          else "  expectation  --")
    print(f"  shallow      cut at layer {p['shallow_cut']} ({prefix_stage.choose(40)['source']})")
    print(f"  comparator   {p['comparator']}")
    print(f"  honest       {p['honest']}")
    print(f"  commit       {commit_rule()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())