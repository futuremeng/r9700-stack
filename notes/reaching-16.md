# Reaching 16: width is the wrong lever, extension is the right one

Question put 2026-12-09 after [loopmax-drafter.md](loopmax-drafter.md): our ceiling is 2.21 accepted tokens per engine
step at `MTP=2`, LoopMax reports 13-21 per graph launch — **how do we get to 16?**

Everything below is sourced: LoopMax's own runtime, vLLM 0.33.0's `spec_decode` directory, the DFlash2 drafter's model
card, our own `serve/native.sh`, and two measurements this repo already recorded. No GPU, no boot.

## 0. Where we are, with receipts

| | accepted per step | source |
|---|---|---|
| production, `MTP=2` (2 drafts + bonus) | **2.21** | engine counters on this box |
| per-launch dispatch floor | 0.90 ms at ~400 nodes; 2.1-2.4 us/node stable 50-800 | [g15-findings.md](g15-findings.md) |
| eager control | 66 ms/step, 1,990 launches/step with the sampler | [decode-nodes.md](decode-nodes.md) |

So per accepted token we pay ~0.41 ms of pure dispatch. That is the number a wider block has to beat.

**Rung 0 is [bench/spec_yield.py](../bench/spec_yield.py)** — two `/metrics` snapshots around one greedy request, and
it prints **two columns on purpose**: `accepted/round` with no bonus, and `MAL = 1 + accepted/rounds`, which is vLLM
0.33.0's own definition of mean acceptance length (`spec_decode/metrics.py`) and therefore the meter DFlash2's AL and
LoopMax's τ are published in. Whether the 2.21 above included the bonus was never established when it was written
down; the two columns exist so the next measurement cannot repeat that ambiguity. The engine is also allowed to tell
on itself: the count of `spec_decode_num_accepted_tokens_per_pos` labels *is* `num_speculative_tokens`, so the width
printed is its report and not this tool's assumption.

## 1. Widening 8 to 16 is the wrong lever — and someone measured the optimum

[serve/native.sh](../serve/native.sh) line ~803 carries it, from PixelML, about this exact drafter:

> `DFLASH_N` is the pack's block minus one: it ships block_size 8 = 1 anchor + 7 proposals. PixelML's own measurement
> is that **N=5 is the fastest even though N=7 accepts more per step**, so the default follows the pack and the cheaper
> arm is one flag away: `DFLASH_N=5`.

**Acceptance keeps rising past the point where tokens/s do.** A block's marginal token costs a wider drafter forward
and a wider verification forward, so a 16-wide block is past the optimum this drafter family has already been shown to
have. Going to 16 by widening the block is spending the currency we are short of.

## 2. The 8-wide rung exists, is downloadable for our model, and is wired here but never booted

`RadixArk/Qwen4-35B-A3B-Dflash2` — 208 likes, 69.5k downloads, Apache-2.0, modified 2026-12-07, one BF16 safetensors:

* `DFlash2DraftModel`, 5 causal GQA layers, 395,158,784 params over 81 BF16 tensors
* hidden 2,048, 16 query heads / 2 KV heads, sliding window 2,048, draft KV 5,120 B/token at BF16
* **verification width 8 = anchor + 7 proposals**; selector rank 256, top-k 16; aux target layers `[19, 23, 27, 31, 35]`
* needs the target for embedding, head, tokenizer, chat template

Its published acceptance length (`AL` = output tokens / verification steps), 40,960-token serving context, **TP1 on a
GB300**, NVFP4 target, `--speculative-use-block-verification`, concurrency 64, SpecForge `9d585d67`:

| dataset | calls | AL @ T=1.0 | AL greedy |
|---|---:|---:|---:|
| GSM8K | 1,319 | 5.535 | 5.800 |
| MATH-500 | 500 | 5.017 | 5.385 |
| AIME 2026 | 30 | 3.982 | 4.329 |
| HumanEval | 164 | 4.519 | 4.933 |
| MBPP | 257 | 4.521 | 4.817 |
| MT-Bench | 160 turns | 2.785 | 3.008 |
| **pooled** | 2,430 | **4.354** | **4.664** |

**Pooled AL 4.35-4.66 against our 2.21.** And the arm is already here — [serve/native.sh](../serve/native.sh):

```bash
DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=7 bash serve/native.sh   # 5 for PixelML's fast arm
```

with two caveats the file states from its own history: `TRITON_ATTN` is forced because the default backend dies at KV
layout negotiation (target QSA declares `BLNHC/BLHNC`, ROCM_ATTN declares `LHBNC/LBHNC`), and **the first arm must be
`EAGER=1`** because the aux capture appends to a Python dict inside the compiled region. The comment says plainly:
*"Nothing here has been BOOTED yet -- the first boot is G22 S2."*

**So rung one is a download and one flag, not a project** — and the window around it is
[bench/spec_ab.sh](../bench/spec_ab.sh), which refuses a missing pack, two drafters at once, and a first arm run
with graphs on before any of it costs a boot, then prints `MAL 2.19 -> 4.66` against a saved baseline receipt instead
of leaving two terminals to copy a delta by hand.

## 3. 16 comes from extension, not width — and that is LoopMax's actual mechanism

From `loopmax/sglang/runtime/rounds.py`, the real code, not the abstract:

* `BLOCK_WIDTH = 16` rows per lane per block; `MIN_MATCH` = half the block
* a round = **front** graph (drafter + shallow stage + verdict for every block), then **up to `depth - 1` extend**
  steps while at least half the lanes have `MIN_MATCH` or more matched drafts, then **finish** (one full-depth stage
  over every block)
* `LOOPMAX_BLOCKS` defaults to **2**, `MAX_DEPTH = 4` — so 16-64 tokens per round, and `=1` turns hierarchical
  verification off entirely
* captured per lane count (`LANES = (1, 2, 4, 8, 12, 16)`) and per prompt-slab size; "the host reads one integer
  between two graphs: how many lanes are at the gate"

**This is the shape that reaches 16 without a 16-wide drafter: 8-16 proposals per block, chained two to four times,
with a cheap verification between and one full-depth pass at the end.** Our 2.21 is one block per step by
construction; LoopMax's 13-21 is several blocks per *round*.

## 4. The one thing we would have to invent

`loopmax/sglang/runtime/target.py`, verbatim:

```python
if not hasattr(self.model, "run_stage") or not self.model.shallow_steps:
    raise ValueError("LoopMax requires a looped target with a shallow verification depth")
```

On a looped model "shallow" is free: fewer loops of the same stack. **Qwen4-35B-A3B has no such notion** — 40 layers,
10 `full_attention` + 30 GDN at interval 4, no repeated stack. Its shallow stage would have to be **invented as a
layer-prefix pass**, and it has to coexist with three things this repo has already fought:

1. the QSA attention layout pair (`BLNHC`/`BLHNC`) — the reason `TRITON_ATTN` is forced above
2. the HyperConnection aux capture at the layer entry, which the DFlash2 drafter is trained against (`[19, 23, 27, 31, 35]`)
3. graph capture after KV-pool sizing, on a box where node count is the bound

**Unknown, and the only real question**: does a prefix pass keep enough of the full-depth verdict to be a usable
checker? One boot answers it.

**The shape is [r9700_vllm/spec/prefix_stage.py](../r9700_vllm/spec/prefix_stage.py)**, written before the window
opens because a decision that can be checked on a laptop should not be checked on a box. Three of its decisions are
the ones a boot would otherwise get wrong:

* **Which layer to cut at is not a free parameter.** The engine already stops at a set of layer ids to emit the
  hidden states its drafter is trained on — `[19, 23, 27, 31, 35]` for the DFlash2 pack, `[0, 10, 20, 30, 39]` for
  DMTP. A boundary it already captures needs no second capture path through `qwen4_exp/amd`, and that capture path is
  the expensive half of this rung. So `choose()` takes a captured boundary first and **says which kind it took**.
* **The packs' taps are not attention boundaries**, and that is fine: 19 % 4 == 3 is a `linear_attention` layer and
  capturing a hidden state does not require an attention layer to have finished. What is worth preferring is a cut
  that follows a `full_attention` layer, because QSA's indexer bookkeeping is complete there — a preference the module
  states and prints, not a fence it enforces.
* **A shallow pass that writes corrupts the block it judges, silently.** A corrupted block still emits tokens; they
  are just the wrong ones and the acceptance figure looks plausible. So isolation is the default
  (`R9K_SHALLOW_ISOLATE=1`) and `=0` is labelled a measurement switch rather than a production one.

And the agreement figure has a bar attached before anyone measures against it — `MIN_USABLE = 0.60`, marked "Not
tuned" in the source, with the failure verdict saying that rung 4 would not be affordable rather than inviting the
threshold to be raised to fit. The speed question is deliberately left out: a 20-layer prefix is not half a step,
because the 0.90 ms replay floor is per graph and not per layer.

## 5. The kernels and the engine are not the wall

Two findings that make this cheaper than [loopmax-drafter.md](loopmax-drafter.md) assumed:

* **LoopMax's runtime is Python + Triton.** One `.cu` file in the whole repo (`solo_window.cu`), and the gate logic
  itself is a 10-line Triton kernel. `pyproject.toml` pins `triton>=3.7,<4`. Our plugin already ships Triton speculators.
* **vLLM 0.33.0 already has all three hooks** in `vllm/v1/spec_decode/`:
  1. `num_speculative_tokens` **sizes the block** — the base proposer ends in `draft_token_ids.view(-1, self.num_speculative_tokens)`
  2. **`parallel_drafting`** — "Parallel drafting (e.g. DFlash) samples num_speculative_tokens rows" in one drafter forward
  3. **`custom_class_proposer.py`** — `speculative_config.model = "module.MyProposer"`, instantiated and returned to the
     runner directly, needing only a `propose()` method
  Same directory ships `dflash.py`, `eagle.py`, `gemma4.py`, `step3p5.py`, `fly.py`, `ngram_proposer*.py`.

**So a 16-token proposal is expressible in vLLM without engine surgery** — the wall is the drafter and the verifier, not
the interface. And if a wider drafter ever has to be trained, [SpecForge](https://github.com/sgl-project/SpecForge) —
the harness DFlash2's own card cites — supports DFlash, DMTP, P-EAGLE, DSpine with public configs, and has released
drafts for other Qwen sizes.

## 6. The ladder, cheapest rung first

| rung | what | gives | cost |
|---|---|---|---|
| 0 | [bench/spec_yield.py](../bench/spec_yield.py): two `/metrics` snapshots around a greedy request, printing accepted/round **and** MAL | our baseline in the unit DFlash2 and LoopMax publish | **no boot** |
| 1 | [bench/spec_ab.sh](../bench/spec_ab.sh) `dflash7` then `dflash5`, both `EAGER=1` | our box's AL at width 8; whether PixelML's optimum holds on gfx1201 | two boots, one flag each |
| 2 | same, `EAGER=0` | whether DFlash2 can run under graphs at all | one boot |
| 3 | [r9700_vllm/spec/prefix_stage.py](../r9700_vllm/spec/prefix_stage.py): a layer-prefix shallow stage, written and tested off-box; measure prefix verdict against full-depth at equal width | whether extension is affordable | one boot, `python3 -m r9700_vllm.spec.prefix_stage` prints the plan it boots |
| 4 | [r9700_vllm/spec/round_gate.py](../r9700_vllm/spec/round_gate.py): chain 2-4 blocks per round (`LOOPMAX_BLOCKS` semantics), gate written and tested off-box | **8 x 2 = 16 tokens per round**; 4 x 8 = 32 | port of `rounds.py`, `python3 -m r9700_vllm.spec.round_gate` prints the plan it boots |
| 5 | a 16-wide drafter, trained — priced by [tools/draft_budget.py](../tools/draft_budget.py): 395M params is 5.2 GiB resident with fp32 Adam, 25 GiB free per 32 GiB card, 491.5M target tokens at 4 GPUs, 17.1 h at 8,000 tok/s prefill (11.9 h at the 7,000-step size) | 16 tokens per STEP, 32-64 per round at depth 2-4 | a soak, not a window, and it depends on rung 4 |

**Expectations, so this is not oversold**: it moves single-stream (node-bound, 13.3% of bandwidth) the most and
mid-concurrency less — and it does **nothing** for the 4x256k cell at 3.2 tok/s, which is prefill serialisation and not
dispatch at all ([quant-ab-window.md](quant-ab-window.md) §4).

## 6b. What rung 5 actually costs, and what it buys

[tools/draft_budget.py](../tools/draft_budget.py) prices it, because "is a 16-wide drafter a window or a soak" is a
question about constants plus one measurement, and answering it inside a window that cannot be undone is how a weekend
goes.

* **16 is this family's default, not our ask.** DFlash's own reference preset for Qwen3-8B is `block_size: 16`, 5 draft
  layers, `num_anchors: 512`. Our pack is the *narrower* one at 8. So rung 5 is not exotic; it is the reference
  configuration with our taps.
* **The drafter fits.** 395,158,784 params = 0.736 GiB of BF16 weights plus 4.416 GiB of fp32 Adam states — 5.2 GiB
  resident, 6.9 with an activation margin, on a 32 GiB card. And SpecForge runs DFlash **disaggregated**: the target is
  served while the drafter trains, so the trainer's memory is the drafter's and not the 35B's. 4× R9700 is not the
  constraint the target is.
* **The cost is target forwards.** 10,000 steps × 4 per GPU × 4 GPUs × 3072 tokens = 491.5M tokens of target forward.
  At 8,000 tok/s that is 17.1 h; at the 7,000-step size this family has exported and checked before, 11.9 h. **At
  4,000 tok/s it doubles.** So: a soak, not a window — and the honest answer has one measurement in it that nobody has
  taken here, our own prefill throughput at 3072 tokens, which the tool names along with
  `bench/prefill.py 2000 8000` rather than guessing to two decimal places.
* **What width does and does not buy.** Block width is a preset field and a property of the objective's mask slots, not
  a layer or parameter count: a 16-wide Qwen4 drafter is the *same* ~395M network. And 16-wide at depth 1 is 16 tokens
  per **step** — which is what rung 4 already reaches at 8-wide **depth 2**. **So rung 5 buys a wider block, not a
  different ceiling; it depends on rung 4 succeeding rather than replacing it.**

## 7. The rung-1 window, and what it prints

[bench/spec_ab.sh](../bench/spec_ab.sh) is the window; it is shaped like [quant_ab.sh](../bench/quant_ab.sh) for the
reason quant_ab is: everything checkable without a GPU is checked first, and everything comparable later is written to
disk with the arm's own environment beside it.

```bash
cd ~/r9700-stack && git pull
# 1  is the pack there?  (the only prerequisite a boot cannot tell you about for free)
ls ~/models/Qwen4-35B-A3B-Dflash2/config.json      # or: DRY=1 bash bench/spec_ab.sh dflash7  -> pre-flight

# 2  arm 1: DFlash2's own block, graphs OFF because the aux capture graph-breaks
DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=7 EAGER=1 \
  bash bench/spec_ab.sh dflash7 LAUNCH=1 COMPARE=<mtp2 receipt index.json>

# 3  arm 2: one proposal narrower, because PixelML measured N=5 as the faster arm
DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=5 EAGER=1 \
  bash bench/spec_ab.sh dflash5 LAUNCH=1 COMPARE=<dflash7 receipt index.json>

# 4  what else was running, both pages, and this arm's yield -- one file
tail -40 ~/logs/sidecars-launch.log
```

What it refuses before spending a boot, and each refusal names its fix: a pack with no `config.json` or no
`model.safetensors` (with the repository name to fetch), two drafters at once, and a first arm under graphs. What it
prints instead of guessing: the pack's own block width read out of its `config.json`, or — when the pack names its
block some other way — that no width key was found and `DFLASH_N` is following native.sh's default, which is a note
and not a failure. And a label the environment does not back (`dflash7` with `DFLASH` unset) is a NOTE beside the
receipt rather than a receipt labelled with a drafter it did not run.

`COMPARE=` prints the delta instead of leaving two terminals to copy it: `MAL 2.19 -> 4.66 (+112.8%)` with the width on
both sides, and when the engine reports different widths it says **these are two different drafters, not the same box
before and after a change**. A side that counted no round is a named SKIP, because a zero is not a 1.0.

`PREONLY=1` answers "will this arm boot?" without the boot. `DRY=1` rehearses the whole script including the
`index.json` it would write, then removes the tempfile — DRY means nothing on this box, not nothing anywhere.
