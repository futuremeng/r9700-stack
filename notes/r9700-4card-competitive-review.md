# 4x R9700 + Qwen4-35B-A3B: is this stack the fastest shape? (web review, 2026-12-07)

**The question asked:** on four Radeon AI PRO R9700 with Qwen4-35B-A3B, are we the fastest published shape for
single-stream and for concurrency, judged on a 128k or 256k context standard?

**The answer, short:** we are first tier and **not first**. Single-stream at 250K, a 4-card Radiance 2.6 shape
published yesterday reads **216 tok/s** against our best measured long-context number of **97.2 tok/s** (the
MTP=0 depth curve) and our production short-prompt **~200 tok/s**. Concurrency we lead, but only because nobody
else publishes it: our 1,502-1,508 aggregate is measured at 300-1,200-token prompts, and theirs at 8 users is
1,304. Prefill we lead. **And the standard itself -- aggregate throughput at a full 128k/256k prompt -- is an
empty cell in every table on both sides**, which is the actionable part: `bench/longwave.py` (new) fills it.

**Revised 2026-12-10:** §3 gains `radeonrun`'s first 2-card MTP-head on/off rows (vLLM nightly and SGLang RDNA4,
real prompts); §4's jayleaton row moves from the pre-rc3o numbers to **rc3o @ `ccaa9fcb`** (audit in
[tensorfold-rc3o-qwen4-35b-a3b.md](tensorfold-rc3o-qwen4-35b-a3b.md)); the Brilliance source entry moves to 0.4.3
with the same finding -- Qwen4-35B-A3B still has no 4-card profile there.

Every number below names its source, its card count and its prompt length. Per-card division is arithmetic, not
a measurement, and appears only where it makes a gap legible.

## 1. What we measured, and at what depth

| | measured | prompt depth of that number | source |
|---|---:|---|---|
| single-stream decode, production (TP4, graphs, MTP=2, MXFP4 experts, 256k) | **~200 tok/s** | short | `notes/g15-findings.md`, 2026-12-07 status update; step 9.5-10.2 ms |
| single-stream decode, `bench/depth_curve.py` | **97.2 tok/s**, TTFT 10.68 s, prefill 12,268 tok/s | 131K | `notes/qwen4-35b-a3b.md` -- **MTP=0 arm**, so the depth column and the production number above are not the same build |
| @16 aggregate | 1,385-1,434 (MTP=2) / 1,502 (MTP=1 + MXFP4) | 300-1,200 tokens | k-sweep in `notes/g15-findings.md`; `README.md` |
| @32 aggregate | 1,508 tok/s (69.4 a stream) | 1,200-token waves | `README.md` |
| prefill ladder | 12.3k @131K, 13.9k @9.3K, 14.5k @32.8K | -- | `bench/depth_curve.py` |

The shape of our own gap is already diagnosed in this repo and the review does not change it: a step is
**node-dispatch bound** (~2.3 us/node x hundreds of nodes, `notes/g15-findings.md`), and `probe32.sh` pays its
prefills 4.7 chunk-steps per wave while real traffic at p50 52k prompt pays 6-7 per arrival (`notes/context-256k.md`).
Anything that compares us to a shape measured at 512-token prompts inherits that asymmetry.

## 2. The four-card head-to-head -- one competitor, published 2026-12-06

`llamaperf.com/report/b25c8800-bc43-4cff-8acb-066fbcba8167`, sourced from r/LocalLLaMA thread `1yeky7k`
("Qwen 4 35B/A3B benchmarks 4x R9700 up to 1M"):

* **Radiance 2.6.0**, IQ8R-RTN pack (58 GB), **i8 KV**, **TP4**, **DFlash2 drafter at 7 tokens**, 19 GiB
  n-gram table pinned in host RAM, 128 GB system RAM.

| | them (4x R9700, Radiance 2.6) | us (4x R9700, stock vLLM + `r9700_vllm`) |
|---|---:|---:|
| single-stream decode @250K | **216 tok/s** | 97.2 @131K measured (MTP=0); ~200 short-prompt production |
| single-stream, short replies | 224-227 tok/s | ~200 tok/s |
| 8 users | **163 a stream = 1,304 aggregate** | 1,385-1,434 @16, 1,502-1,508 @32 (short prompts) |
| 8 users prefill | 10,881 tok/s | 12,268 @131K |
| 512K single user | 457 tok/s (spreadsheet QA -- a different prompt, not comparable) | never booted at 1M on this family |
| 1M, no drafter | 45 tok/s | n/a |

Read the two rows that matter honestly. **Single-stream long context: they are ~10-15% ahead of our production
number and 2.2x ahead of our only measured depth number.** Their drafter is 7 tokens deep against our MTP=2, and
a native engine does not pay vLLM's glue-node tax at decode widths -- both are the levers this repo has already
ranked (`notes/g15-findings.md`: HC chain fusion ~0.7-0.9 ms/step; DFlash2 blocked by the vllm allowlist and
G22's 1.21 accepted/step). **Concurrency: we lead on aggregate, but the comparison is not clean** -- theirs is 8
users in an unspecified prompt regime, ours is 16-32 users at 300-1,200 tokens. That is why `bench/longwave.py`
exists: until both sides are read at 8x131k and 4x262144, "we lead concurrency" is a claim about two different
experiments.

## 3. Two cards, same model -- the per-card wall

| setup | cards | quant / engine | drafter | single-stream @128-256K | concurrency | prefill |
|---|---:|---|---|---:|---|---:|
| `machddev/radiance-r9700-qwen4` | 2, TP2 | IQ8R-opt, Radiance 2.5.0, BF16 KV, 96 GB RAM | MTP-3 (`--fast`) / DFlash2 | **199.2 @128K, 182.7 @256K**; DFlash2 154.1 / 142.5; no-spec 143.9 / 132.7 | C16 999.5, C32 1,259.4, C64 1,268.0, C128 1,263.9 (1M config, `max-num-seqs 32`, prompt length unstated) | 13.6K @128K, 12.1K @256K |
| `magiccodingman/vllm-radiance` | 2, TP2 | official `Qwen/Qwen4-35B-A3B-FP8`, FP8 KV, vLLM 0.33 | DFlash2 K3 (packaged) | 182-183 @2K, 177-183 @32K, **171-176 @65K** (MTP3: 93-94 / 92 / 88-89) | BetterBench 8K: c1 139.7, c2 151.3, c4 291.2, c8 299.9 aggregate | 4.0-4.5K at 1.5-5.2K prompts |
| SGLang RDNA4 (`mattbucci` build) | 2 | FP8 | none | 63.97 @512 prompt | c16 336.2, c32 364.7 | 7,094 @512 |
| `radeonrun` 2026-12-10, vLLM nightly (`chat512` real prompts) | 2 | official FP8 | MTP head | 76.4 @512 prompt (code 92.0) | c4 200.9, c16 491.2 | -- |
| `radeonrun` 2026-12-10, same arm, **MTP head off** | 2 | official FP8 | none | 49.1 @512 prompt | c4 250.2, c16 400.8 | -- |
| `radeonrun` 2026-12-10, SGLang RDNA4 build, MTP on / off | 2 | official FP8 | MTP head | 82.0 on / 66.2 off @512 prompt | on: c16 277.6, c32 370.6; off: c16 477.2, c32 469.6 | -- |
| **us** | **4, TP4** | FP8 weights, **MXFP4 experts**, FP8 KV, stock vLLM 0.33 | MTP=2 | 97.2 @131K (MTP=0); ~200 short | 1,385-1,508 @16-32 (short prompts) | 12,268 @131K |

Two things a per-card reading makes obvious and a headline reading hides:

* `magiccodingman` runs **our engine on their cards** and reaches 171-176 tok/s single-stream at 65K on **two**
  cards with a 3-token drafter. Our four cards read 97.2 at 131K on the MTP=0 arm. The engine is not the whole
  story -- drafter depth and depth-side attention cost are.
* `machddev` holds **1M** on two cards at 107-143 tok/s and takes 19 GiB of n-gram table plus a 40 GiB BF16 KV
  mirror into 96 GB of DDR5. We pin 19.08 GiB and have never booted 1M on this family; our host RAM is the
  tightest resource this box has printed (75.5 GiB used with graphs ON, 18.3 avail).
* **The MTP price-out under load is not TensorFold's quirk.** radeonrun's 2026-12-10 rows put vLLM c4 at 200.9 tok/s
  with the MTP head against **250.2 without it** -- the same shape rc3o's "from about four streams up the server
  prices drafting and mostly runs plain" documents on another engine. Our MTP=2 4-card config has to pass that
  gate at its own concurrency widths: a draft costs a verification step, and at c4+ plain decode out-earns it.

## 4. One card -- where per-card efficiency actually lives

| setup | quant | single-stream | concurrency | long context |
|---|---|---:|---|---|
| Radiance 2.6 upstream, 1x R9700 (`docs/QWEN4-35B.md`) | IQ4R-V4 4-bit | **138 (k=0) -> 215 (k=2)** tok/s | -- | 64K served |
| Radiance, 1x R9700 (`radeon-arena/radeonrun`, 512-token prompts) | IQ4R-V4, no spec | 108.4 | c4 301.8, **c16 579.8, c32 709.0** | -- |
| `jayleaton/qwen4-35b-a3b-tensorfold` **rc3o @ `ccaa9fcb`, 2026-12-10** (audit: [tensorfold-rc3o-qwen4-35b-a3b.md](tensorfold-rc3o-qwen4-35b-a3b.md)) | EXL3 4.36 bpw + DFlash2; INT8-4bpw arm at -80 mV / 1340 MHz tuned | **434.0 code / 690.1 edit** (INT8 arm: 505.45 code) | C32 922.7 plain / 682.0 distinct; c16 686.6 drafted | **400K prompt: 7,036 prefill, 285.6-289.2 decode** |
| `Spizzerp/qwen4-35b-a3b-r9700-radiance` | patched Radiance | 365-625 by domain; 411 behind a 29K context | 1/2/4 convs 391 / 610 / 794 | 105K prompt in 11.4 s |
| `anpao47/qwen4-35b-a3b-r9700-opt` (Vulkan) | UD-Q4_K_XL + MTP | 183-200 peak | -- | 32K/49K: 135-141 |
| `boxwrench` llama.cpp Vulkan | Q4_K_M | 75.5 @0 tok, 63.8 @122K | -- | 26.9 GB VRAM at 100K |
| stock vLLM TP4, Qwen3.6-35B-A3B BF16 (`radeonrun`, sibling model) | BF16 | 96.9 | c16 561.2, c32 826.8 | -- |
| llama.cpp Q8_0 **4 cards** (`radeonrun`) | Q8_0 | 50.8 | c16 156.6, c32 176.0 | -- |

**One 4-bit card decodes this model as fast as our four cards do**, and one card holds 189.8 tok/s behind a
400K prompt. That is not a knock on the work in this repo -- it is the weight-width question our own G15 ledger
already names as opportunity #1 (their IQ4 moves ~4.25 bits where we move 8 on routed experts, and we have
already taken the first slice of it with MXFP4, +5% single / +17% @c16). It also says the 4-card llama.cpp row
is the cautionary tale: **tensor-parallel over llama.cpp is a capacity shape, not a speed shape** (50.8 tok/s
single-stream on four cards), so "we run on four cards" is not by itself an advantage.

## 5. Where the protocols differ, and it decides who wins a comparison

| axis | us | 4-card Radiance report | machddev | magiccodingman | `radeonrun` arena |
|---|---|---|---|---|---|
| prompt length at the quoted number | 300-1,200 tok | 1 (250K context) | unstated for C-ladder | 1.5-5.2K (BetterBench) | 512-588 tok |
| generation cap | 300-1,200 out | unstated | 192 (TG192) | 128 out | 128 out (`tg`) |
| prefix cache | on by default | pinned n-gram table in RAM | zero prefix cache, stated | off for capacity lab | distinct prefixes |
| timing window | whole request, client clock | unstated | gen tok/s | completion-only | `completion-requests-only` |
| power | native box, **uncapped ~299 W a card** | unstated | unstated | unstated | unstated (runner box) |
| KV dtype | fp8 e4m3 | **i8** | BF16 | fp8 | bf16 / i8 per row |
| weights | FP8 + MXFP4 experts | IQ8R-RTN (8-bit rotated) | IQ8R-opt | official FP8 | IQ4R / IQ8R / Q8_0 per row |
| drafter | MTP=2 (native, 1 MTP layer reused) | **DFlash2 K7** | MTP-3 / DFlash2 | DFlash2 K3 / K7 | none |
| engine | stock vLLM 0.33 + plugin, no fork | Radiance 2.6 native | Radiance 2.5 native | vLLM 0.33 + Radiance kernels | vLLM / SGLang / llama.cpp / Strata |

Our edge on this axis is structural and worth stating: **no fork, no patched vLLM, no vendored binaries**, so
vLLM and ROCm update underneath us. Their edge is that a native engine owns the draft path and the decode
dispatch, which is exactly where our 2.3 us/node floor bites. Both claims survive the table; neither wins it.

## 6. Verdict

1. **Fastest published 4-card shape for single-stream at 128k/256k: no.** 216 tok/s @250K against our ~200
   short / 97.2 measured at depth. Gap sources, ranked by what we can act on: drafter depth (K7 vs MTP=2),
   then depth-side QSA/attention cost (+1.9 ms ITL measured 50-200K), then glue-node dispatch.
2. **Fastest published 4-card shape for concurrency: yes on the numbers we have** (1,502-1,508 @16-32 against
   1,304 at 8 users), **unproven on the 128k/256k standard**, because neither side measures there.
3. **Fastest prefill on four cards: yes** (12.3k @131K, 13.9-14.5k mid-window, against 11.5k @250K and 10.9k at
   8 users).
4. **Per-card efficiency: no.** One 4-bit R9700 matches our four cards single-stream and beats them per card at
   c16/c32. The lever is expert width plus node count, and this repo already has both in its opportunity list.
5. **The empty cell is ours to take.** Nobody publishes aggregate throughput at a full 128k/256k prompt. Whoever
   publishes it first owns the standard this question is argued on.

## 7. Actions, in the order the review supports them

1. **Run `bench/longwave.py` on the production shape** (`CTX=256k`, graphs, MTP=2, MXFP4 experts):
   `LW_OUT=~/logs/longwave-prod-mtp2.json python3 bench/longwave.py http://127.0.0.1:8180 8x131072,4x262144 256 3`,
   then the MTP=0 and eager arms one boot each. This is the receipt the README's Speed table is missing and the
   number no competitor has. Expected reading, from `notes/context-256k.md`: 8x131k arrives as a serialized TTFT
   ladder spaced by one prefill, so the headline is prefill-bound, and the honest summary prints both aggregate
   and per-stream.
2. **Drafter depth is the single-stream gap.** Port DFlash2-class depth (their K7, our blocker is the vllm
   allowlist + aux-capture correctness, G22 measured 1.21 accepted/step on our AMD capture). A 7-token drafter
   against our MTP=2 is the cleanest explanation for 216 vs 200 at comparable depth.
3. **Fuse the HC combine-and-mix chain at decode widths** (~400 -> ~80 nodes, 0.7-0.9 ms/step, `notes/g15-findings.md`
   attack vector #1). This is the per-card lever, and it is engine-side, so it survives whichever drafter wins.
4. **Expert width, second slice.** MXFP4 is already adopted; the remaining step is what `vllm#66130` (FlyDSL
   MXFP4 linear for gfx1200/1201) and AITER's fused_moe MXFP4 work would give the dense linears -- our own G15
   decomposition puts dense fp8 GEMMs at 14-35% bandwidth efficiency and ~1.33 ms/step.
5. **Submit our own run to `radeon-arena/radeonrun` and llamaperf.** The arena has Qwen4-35B-A3B on 1, 2 and 4
   cards for llama.cpp, SGLang, Radiance and Strata -- and **no vLLM four-card row for this model at all**. We are
   the missing cell there too, and their harness is a fixed protocol (512-token distinct-prefix prompts, 128 out,
   completion-only window) that costs us one launch to enter.

## 8. Sources

* llamaperf 4x R9700 report: `https://llamaperf.com/report/b25c8800-bc43-4cff-8acb-066fbcba8167` (GPU page
  `https://llamaperf.com/gpu/radeon-ai-pro-r9700-32gb`, 114 reports on that card); source thread
  `https://old.reddit.com/r/LocalLLaMA/comments/1yeky7k/`
* `https://github.com/machddev/radiance-r9700-qwen4` (README headline table, hardware setup section)
* `https://github.com/magiccodingman/vllm-radiance` -- `README.md`, `docs/maintenance/QWEN4_DECODE_PERFORMANCE.md`,
  `docs/maintenance/QWEN4_QUALIFICATION.md`
* `https://codeberg.org/StillDeadcode/radiance` -- `docs/QWEN4-35B.md` (1-card k-sweep), `docs/TP3.md`,
  `docs/MULTI-GPU.md` via `SlyBase/vllm-sly-radiance`
* `https://github.com/radeon-arena/radeonrun` -- `results/r9700/*.json`:
  `qwen4-35b-a3b-iq4r-v4-radiance-r9700`, `qwen4-35b-a3b-fp8-sglang-rdna4-r9700-2gpu`,
  `qwen4-35b-a3b-q8-0-llamacpp-r9700-4gpu`, `qwen3.6-35b-a3b-bf16-vllm-r9700-tp4`; bundle `d1888837` (2026-12-10)
  adds the 2-card MTP on/off arms: `qwen4-35b-a3b-fp8-mtp-vllm-chat512-r9700-2gpu`,
  `qwen4-35b-a3b-fp8-vllm-chat512-r9700-2gpu`, `qwen4-35b-a3b-fp8-mtp-sglang-rdna4-chat512-r9700-2gpu`,
  `qwen4-35b-a3b-fp8-sglang-rdna4-chat512-r9700-2gpu`
* `https://github.com/jayleaton/qwen4-35b-a3b-tensorfold` (`r9700/` recipe; rc3o @ `ccaa9fcb`, 2026-12-10, audited
  in [tensorfold-rc3o-qwen4-35b-a3b.md](tensorfold-rc3o-qwen4-35b-a3b.md)),
  `https://github.com/Spizzerp/qwen4-35b-a3b-r9700-radiance`,
  `https://github.com/anpao47/qwen4-35b-a3b-r9700-opt`,
  `https://github.com/boxwrench/qwen4-35b-a3b-wrench`
* `https://github.com/adamczhang/Brilliance` (0.4.3, 2026-12-10, Radiance 2.8 rebase; their speed cards are
  4x R9700-based by convention, but Qwen4-35B-A3B still ships only at 1 card -- davetha IQ4R-V4 + DFlash2 -- and
  2 cards -- gostar77 IQ6R + MTP; the 0.4.1 row below is retained history: 187 tok/s single-stream with DFlash2,
  1,311 total at 32 streams on **one** card, 238 tok/s with the MTP head -- worth a look when a 4-card profile for
  this model appears). Caveat on that row: the profile is
  labelled 1 card against a 39.85 GiB container, which does not fit 32 GB, so either experts stream from host RAM
  or the label is wrong -- read `docs/QWEN4-35B.md` before quoting 1,311
* Our own receipts: `notes/g15-findings.md`, `notes/qwen4-35b-a3b.md`, `notes/context-256k.md`,
  `bench/depth_curve.py`, `bench/probe32.sh`, `README.md`

**Search method, so this is repeatable:** GitHub repo and code search on `R9700` x `qwen4-35b-a3b` / `gfx1201` /
`4card|tp4` (472 repos mention the model, 7 are R9700-specific -- every one of them 1 or 2 cards until the
llamaperf 4x report), llamaperf GPU and engine pages, codeberg `StillDeadcode/radiance` docs, `hn.algolia.com`
(no R9700 serving threads as of this date). No engine forum or mailing list was searched; a Radiance or AITER
release note could carry a number this review missed.