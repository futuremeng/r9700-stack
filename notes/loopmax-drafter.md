# LoopMax: a drafter built for a shape we do not have, and a unit our MTP head is not measured in

`github.com/haiquanlu/LoopMax` — "Aggressive Speculative Decoding for Looped Transformers", arXiv 2612.11533
(published 2026-12-07), Lu / Chen / Wang, National University of Singapore. Apache-2.0, 43 stars, created 2026-12-04,
last pushed 2026-12-08: four days old and moving. 82 files, 70 of them under `loopmax/`.

Checked 2026-12-09 from the repo tree, both READMEs, the arXiv record and `pyproject.toml`. No GPU, no clone, no
training run — this is a reading, and everything below says which part.

## 1. What it is

A speculative decoder for **looped transformers**: models that apply one shared stack of blocks several times per
token, so they are small and slow to decode. Three targets, all looped: Ouro-1.4B and Ouro-2.6B (ByteDance, 1 shallow
/ 4 loops), Huginn-3.5B (8 / 32 loops).

Two ideas, both aimed at the mismatch that shortens an accepted prefix:

- **The target drafts for itself.** The drafter reuses the target's *frozen weights* and its **final-loop prefix KV
  cache**, and trains **only its own attention projections** — 0.1 cross-entropy + 0.9 probability L1 — on replies its
  own target regenerated. It proposes a **16-token block in one shallow parallel pass**.
- **Verification is speculative too.** A shallow pass of the target checks the block and lets the drafter *extend* it,
  so one full-depth pass verifies several blocks at once. Single-request serving runs the whole window as **one CUDA
  graph launch**, growing the window while at least 8 of 16 tokens agree.

Measured on one NVIDIA H200, greedy, τ = mean accepted length:

| target | LoopMax | DFlash | LoopSpec | τ |
|---|---|---|---|---|
| Ouro-1.4B | 8.86× | 4.53× | 3.45× | 13.04 |
| Ouro-2.6B | 9.36× | 4.57× | 3.38× | 14.82 |
| Huginn-3.5B | 11.47× | 6.92× | 3.69× | 21.17 |

Serving is a **SGLang 0.5.23 plugin** registered through `sglang.srt.plugins`: "no SGLang file is modified". Training
is written for 8 GPUs at global batch 64, with a documented 4-GPU path
(`--nproc-per-node=4 --gradient-accumulation-steps 16`).

## 2. Why it is relevant here anyway

**a) It is the same engineering claim we built the article on.** "Registers into the engine's own extension point and
modifies no engine file." Ours is vLLM's (`r9700_vllm` loads through `vllm.general_plugins`); theirs is SGLang's. Both
sides are Apache-2.0, so nothing about a port is a license problem — the same conclusion
[dmtp-port.md](dmtp-port.md) reached for a foreign drafter.

**b) The unit it is measured in is a unit our drafter has never been measured in.** Our ceiling is `num_speculative_tokens=2`
plus one bonus: 2.21 accepted tokens per engine step, and every accepted token costs a graph replay of a step whose
node count we already know is the bound (~2.3 µs per node, several hundred nodes, ~400 from one HyperConnection chain,
with single-stream decode at 13.3% of the box's bandwidth). LoopMax's per-graph-launch yield is 13–21 accepted tokens.

| drafter | proposals per pass | accepted per pass | one graph per |
|---|---|---|---|
| our MTP head (production) | 2 drafts | **2.21 tokens** | one engine step |
| `spec/dmtp_draft.py` | 7 in a block `[A, T1, MASK x 6]` | not published here | one verify pass |
| `spec/dflash_target.py` (DFlash2, Flash-Next) | block | see that module | one verify pass |
| LoopMax | 16, grown while ≥8 agree | **13–21 tokens** | **one verification window** |

**Accepted tokens per graph launch** is the number that matters on a box bound by node count, and nobody in this repo
has published it for our own stack. That gap is ours to close, and LoopMax is the yardstick that makes it visible.

**c) If the looped Flash-Next adapter ever lands here, this is the first thing to port.**
[looped-qwen38-flash-next.md](looped-qwen38-flash-next.md) concluded that the recurrent-depth adapter spends the one
resource we are short of (decode compute), drops MTP — the feature paying for half our decode throughput — and its
measured win lives in long-thinking/short-output shapes we are not. A looped model plus a drafter that reuses the
target's own weights at shallow depth is precisely the answer to that note's objection.

## 3. Why it does not help today

**a) Wrong model family.** LoopMax's targets *are* looped. Qwen4-35B-A3B is not: 40 layers, 10 `full_attention` and 30
GDN at interval 4, no shared stack applied repeatedly — so there is no final-loop prefix KV cache for a drafter to
reuse, and our drafter is the checkpoint's own MTP layer, not a trained projection set. The technique's central
mechanism has nothing to attach to on this pack.

**b) No drafter for our model, and training is a window, not a knob.** The Hub collection carries Ouro and Huginn
drafters only. Ours would mean regenerating replies on 4× R9700 (32 GB each) against a 8-GPU/global-64 recipe, then
training attention projections against a frozen target that must stay resident. That is a bench window, not an env var.

**c) SGLang only.** Zero matches for `vllm` across all 82 files. `--speculative-algorithm LOOPMAX` is an SGLang
algorithm; expressing rounds/drafter/verification as a vLLM spec-decode algorithm is a real port with precedent
([dmtp-port.md](dmtp-port.md), [spec/dmtp_draft.py](../r9700_vllm/spec/dmtp_draft.py)), not a flag.

**d) No AMD anywhere.** Zero matches for `rocm|amd|hip|gfx` in the root README and the SGLang README. One `.cu` file
(`loopmax/sglang/runtime/solo_window.cu`), and `triton>=3.7,<4` pinned for `x86_64` Linux only. On gfx1201 that kernel
needs a HIP/Triton port — the same gap [looped-qwen38-flash-next.md](looped-qwen38-flash-next.md) found on the other
project: ROCm path coded, no measured result, H200 numbers only.

## 4. Verdict, and the cheapest next step

**Not a drop-in, and not a drop-in candidate this quarter.** Record it for two reasons: the **accepted tokens per graph
launch** yardstick (2.21 against 13–21, on hardware neither of us shares), and as the first port if the looped adapter
becomes real.

Cheapest next step costs no GPU and no training: read `loopmax/sglang/runtime/rounds.py` (25 KB), `drafter.py` (5 KB)
and `target.py` (15 KB) and answer one question — **can the block-and-extend protocol be expressed through vLLM's own
speculative-decoding interface without a new kernel?** If yes, it becomes a candidate arm beside the opt-in flags this
repo already ships (`R9K_DENSE_MXFP4`, `R9K_FP8_MOE_TO_MXFP4`), and the first measurement to take on this box is the
one LoopMax makes cheap to compare: accepted tokens per graph launch, on our MTP head, next to `spec/dmtp_draft.py`.

Either way the actionable item here is not LoopMax — it is that **our own drafter has no per-launch yield figure in
this repo**, while every comparison we make quotes tok/s. `bench/` can produce it from the counters the receipt already
carries (`spec_decode_num_accepted_tokens_total / vllm:iteration_tokens_total`) without a new boot.