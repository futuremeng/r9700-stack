"""The shallow verification stage rung 3 of notes/reaching-16.md needs, and it is not a new layer count.

LoopMax's verifier is cheap because its target is looped: "shallower" means fewer loops of the same stack, and
`loopmax/sglang/runtime/target.py` refuses anything else --

    if not hasattr(self.model, "run_stage") or not self.model.shallow_steps:
        raise ValueError("LoopMax requires a looped target with a shallow verification depth")

Qwen4-35B-A3B is 40 layers -- 10 `full_attention` at interval 4 and 30 `linear_attention` -- with no repeated stack,
so there is no `shallow_steps` to have. Its shallow stage has to be **a prefix of the stack**: run layers 0..k, read
the hidden state at k's output, and let that decide the block.

WHAT THIS FILE DECIDES, all of it checkable without a GPU and therefore checked before the window opens
(notes/reaching-16.md 6, rung 3):

1. **Which k.** Not a free parameter: the engine ALREADY stops at a set of layer ids to emit the hidden states its
   drafter is trained on -- [19, 23, 27, 31, 35] for the DFlash2 pack, [0, 10, 20, 30, 39] for the DMTP draft
   (r9700_vllm/spec/dflash_target.py, spec/dmtp_draft.py). A boundary the engine already captures needs no new
   plumbing through the AMD model; a boundary it does not capture needs a second capture path, which is the expensive
   half of this rung. So `choose()` prefers a captured boundary, says which one it took and why, and only then falls
   back to a free choice.

2. **What is legal, and what is merely clean.** Every layer boundary up to n-1 is a legal cut -- a prefix has to
   leave the full pass something to run -- and the packs' own taps land there (DFlash2's [19, 23, 27, 31, 35] are NOT
   attention boundaries: 19 % 4 == 3 is a `linear_attention` layer, and capturing a hidden state does not require an
   attention layer to have finished). What IS worth preferring is a cut that follows a `full_attention` layer, because
   QSA's indexer bookkeeping is then complete. And the one rule that is not a preference: a shallow pass that writes
   KV or recurrent state the full pass will still read corrupts the very block it judges, and does it silently -- a
   corrupted block still emits tokens, they are just the wrong ones. Isolation is on by default
   (R9K_SHALLOW_ISOLATE=1) and `=0` is a measurement switch, not a production one.

3. **What counts as agreement**, so rung 3's answer is a number and not an impression. `agreement()` is the fraction
   of blocks whose shallow verdict would have committed the same tokens as the full pass; `accepted_prefix()` is how
   many tokens a verdict and a full pass have in common before the first disagreement; `usable()` applies a threshold
   and returns a verdict WITH its reason, because "the prefix pass keeps 71% of the verdict" without a threshold is a
   measurement nobody can act on.

WHAT IT DOES NOT DECIDE: whether a prefix pass is *fast* enough to be worth verifying with. That needs the box, and
the node-count argument says why it might not be: a 40-layer verification is ~400 graph nodes at 2.1-2.4 us each, and
a 20-layer prefix is not half the cost of a step -- the replay floor is per graph, not per layer
(notes/g15-findings.md). Rung 3 measures agreement first; the speed question is rung 4's.

Torch is imported lazily inside the stage itself, so this module and its tests run on a laptop.
"""
from __future__ import annotations

import os

FULL = "full_attention"
LINEAR = "linear_attention"

# The boundaries the engine already emits hidden states at. Order is preference, and it is preference because a
# captured boundary needs no second capture path through qwen4_exp/amd -- which is the expensive half of this rung.
CAPTURED = {
    "dflash2": [19, 23, 27, 31, 35],     # RadixArk/Qwen4-35B-A3B-Dflash2's dflash_config.target_layer_ids
    "dmtp": [0, 10, 20, 30, 39],         # Piggy12/Qwen4-35B-A3B-dmtp's target_layer_ids
}
# The threshold a verdict has to clear to be worth a block. Not tuned: it is the honest minimum, that a shallow
# verdict agreeing on less than this commits fewer tokens than the extra verification costs. Rung 3's first job is to
# measure against it and say so, not to move it to a comfortable number.
MIN_USABLE = 0.60


def layer_types(n_layers: int = 40, interval: int = 4) -> list:
    """Qwen4-35B-A3B's own pattern, as text_config spells it: a full_attention layer every `interval`."""
    return [FULL if i % interval == 0 else LINEAR for i in range(n_layers)]


def legal_cuts(n_layers: int, types=None, interval: int = 4) -> list:
    """Every layer boundary a prefix may end at: 0..n-1, since a prefix has to leave the full pass work to do.

    A cut after layer k means layers 0..k ran. All of them are legal -- DFlash2's own taps are on linear_attention
    layers and capture a hidden state fine. What differs is whether QSA's indexer bookkeeping is complete there, and
    `clean_cuts()` is that subset; it is a preference and not a fence, which is why a captured tap on a
    `linear_attention` layer is honoured rather than corrected.
    """
    n = n_layers if n_layers else len(types or [])
    return list(range(max(0, n - 1)))


def clean_cuts(n_layers: int, types=None, interval: int = 4) -> list:
    """The legal cuts that follow a `full_attention` layer: the ones where QSA bookkeeping is complete."""
    types = types or layer_types(n_layers, interval)
    legal = set(legal_cuts(n_layers, types, interval))
    return [k for k in range(len(types)) if types[k] == FULL and k in legal]


def choose(n_layers: int = 40, drafter: str = "dflash2", types=None, interval: int = 4,
           want: int | None = None) -> dict:
    """Pick the boundary, and SAY WHICH KIND IT TOOK. A cut nobody can trace is a cut nobody can re-derive."""
    types = types or layer_types(n_layers, interval)
    if n_layers < 4:
        return {"cut": None, "source": "refused", "reason": f"{n_layers} layers cannot host a prefix stage"}
    captured = CAPTURED.get(drafter, [])
    free = set(legal_cuts(n_layers, types, interval))
    clean = set(clean_cuts(n_layers, types, interval))
    if want is not None:
        if want not in free:
            return {"cut": None, "source": "refused", "want": want,
                    "reason": f"layer {want} is not a legal cut: a prefix has to leave the full pass a layer to run, "
                              f"so the last one here is {max(free) if free else 0}"}
        return {"cut": want, "source": "requested", "want": want,
                "reason": f"R9K_SHALLOW_CUT asked for {want}; it is legal"
                          + ("" if want in captured else " but the engine does not already capture there")}
    for k in captured:
        if k in free:
            return {"cut": k, "source": drafter, "reason":
                    f"layer {k} is a boundary {drafter} already emits a hidden state at: no second capture path "
                    f"through the AMD model, which is the expensive half of rung 3"
                    + ("" if k in clean else f" -- and {k} is a {LINEAR} layer, so QSA bookkeeping is not complete "
                                             f"there; clean cuts are {sorted(clean)[:4]}")}
    out_of_range = [k for k in captured if k >= n_layers]
    if out_of_range and len(out_of_range) == len(captured):
        return {"cut": None, "source": "refused", "reason":
                f"every captured boundary {captured} is past layer {n_layers - 1}: this model is too small to host "
                f"{drafter}'s stage. Pass R9K_SHALLOW_CUT=<k> to choose one by hand"}
    lo = min(free)
    return {"cut": lo, "source": "first-legal", "reason":
            f"no captured boundary is legal; the earliest legal cut is {lo} and it is the cheapest shallow pass "
            f"this model can host"}


def accepted_prefix(shallow: list, full: list) -> int:
    """How many tokens a shallow verdict and the full pass commit in common before the first disagreement.

    The quantity a block drafter is judged by: a verdict that agrees for 8 of 8 is a free verification, one that
    agrees for 2 of 8 costs the full pass it was meant to avoid.
    """
    n = 0
    for a, b in zip(shallow, full):
        if a != b:
            break
        n += 1
    return n


def agreement(shallow_verdicts, full_verdicts) -> dict:
    """Fraction of blocks whose shallow verdict would have committed the same tokens as the full pass.

    Per-block, not per-token: a block that loses one token still commits seven, and a verdict that "agrees" only when
    it is exactly right would under-report a stage that is merely cheaper.
    """
    if not full_verdicts:
        return {"blocks": 0, "identical": 0, "agreement": None, "mean_prefix": None,
                "reason": "no full-depth verdicts to compare against: nothing was measured"}
    identical = sum(1 for s, f in zip(shallow_verdicts, full_verdicts) if list(s) == list(f))
    n = min(len(shallow_verdicts), len(full_verdicts))
    prefixes = [accepted_prefix(s, f) for s, f in zip(shallow_verdicts, full_verdicts)]
    return {"blocks": n, "identical": identical, "agreement": round(identical / n, 3),
            "mean_prefix": round(sum(prefixes) / n, 3) if prefixes else None,
            "max_prefix": max(prefixes) if prefixes else 0}


def usable(result: dict, threshold: float = MIN_USABLE) -> dict:
    """A verdict WITH its reason: "keeps 71% of the verdict" is not actionable without the bar it was held to."""
    a = result.get("agreement")
    if a is None:
        return {"usable": None, "reason": "nothing measured: no comparison was possible"}
    keep = a >= threshold
    return {"usable": keep, "agreement": a, "threshold": threshold,
            "reason": (f"a prefix pass keeping {a:.0%} of the full-depth verdict clears {threshold:.0%}"
                       if keep else
                       f"a prefix pass keeping {a:.0%} of the full-depth verdict is under {threshold:.0%}: it would "
                       f"commit fewer tokens than the verification it exists to avoid. Rung 4 is not affordable on "
                       f"this stage; say so in the note rather than raising the threshold to fit")}


def env() -> dict:
    """The knobs, and what each one does to the choice. Read, never guessed."""
    want = os.environ.get("R9K_SHALLOW_CUT")
    return {"cut": int(want) if want and want.isdigit() else None,
            "drafter": os.environ.get("R9K_SHALLOW_DRAFTER", "dflash2"),
            "threshold": float(os.environ.get("R9K_SHALLOW_MIN", MIN_USABLE)),
            # A shallow pass that writes KV or recurrent state the full pass will still read corrupts the block it
            # was meant to judge. Off means "trust the stage to be read-only", which is a thing to be able to turn
            # off for a measurement and on for production -- and never the other way round by accident.
            "isolate": os.environ.get("R9K_SHALLOW_ISOLATE", "1") != "0"}


def isolation_rule() -> str:
    """What a shallow pass may touch. Written down because the failure mode is silent: a corrupted block still
    produces tokens, they are just the wrong ones, and the acceptance figure would look plausible."""
    return ("a prefix pass reads the KV blocks and the GDN state for its rows and writes NEITHER, so the full-depth "
            "pass afterwards sees exactly the caches it would have seen without the stage. A shallow pass that "
            "writes still produces tokens -- they are just the wrong ones, and the acceptance figure looks "
            "plausible, which is why the rule is written down. R9K_SHALLOW_ISOLATE=0 lets it write: a measurement "
            "switch and not a production one.")


def stage_plan(n_layers: int = 40, drafter: str = "dflash2", types=None, interval: int = 4) -> dict:
    """Everything rung 3's boot needs to be a plan instead of an experiment: cut, why, isolation, threshold."""
    k = env()
    choice = choose(n_layers, drafter=drafter, types=types, interval=interval, want=k["cut"])
    plan = {"n_layers": n_layers, "interval": interval, "cut": choice.get("cut"), "source": choice.get("source"),
            "reason": choice.get("reason"), "legal_cuts": len(legal_cuts(n_layers, types, interval)),
            "clean_cuts": clean_cuts(n_layers, types, interval),
            "isolate": k["isolate"], "threshold": k["threshold"],
            "captured_boundaries": CAPTURED.get(drafter, [])}
    if plan["cut"] is None:
        plan["refused"] = True
    else:
        plan["shallow_share"] = round((plan["cut"] + 1) / n_layers, 3)
        plan["replay_floor_note"] = ("the 0.90 ms graph-replay floor is per GRAPH and not per layer, so a prefix "
                                     "pass is not proportionally cheaper: measure agreement first (notes/g15-findings.md)")
    return plan

def main() -> int:
    """The command rung 3's boot starts from, so the window opens on a plan and not on a comment.

        python3 -m r9700_vllm.spec.prefix_stage          # or: python3 r9700_vllm/spec/prefix_stage.py
    """
    import json
    plan = stage_plan()
    print("prefix stage -- what rung 3 would boot")
    print(f"  cut          {plan['cut']}  ({plan['source']}: {plan['reason']})")
    if plan.get("refused"):
        print("  REFUSED: no boundary available. Pass R9K_SHALLOW_CUT=<k> and re-run.")
        return 2
    print(f"  share        {plan['shallow_share']:.0%} of the stack runs as the shallow pass; "
          f"{plan['legal_cuts']} legal cuts, {len(plan['clean_cuts'])} of them clean")
    print(f"  isolation    {'on' if plan['isolate'] else 'OFF (measurement switch)'} -- {isolation_rule()}")
    print(f"  bar          agreement {plan['threshold']:.0%}, and a pass under it means rung 4 is not affordable")
    print(f"  replay       {plan['replay_floor_note']}")
    print(f"  plan         {json.dumps(plan)}")
    print()
    print("what the boot has to produce, and in this order:")
    print("  1. agreement: draft from the full-depth pass, verify a block with the prefix pass, and compare per")
    print("     block. usable() above is the judge; a figure without it is an impression.")
    print("  2. cost: accepted tokens per graph launch against the same block verified in full. bench/spec_yield.py")
    print("     already prints that unit; a prefix pass that wins on agreement and loses on cost is rung 4's answer")
    print("     being NO, which is worth writing down beside a receipt path rather than leaving unsaid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
