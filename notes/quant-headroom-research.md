# 4-bit headroom on Qwen4-35B-A3B: what is designed, what is wired, what is never tried (2026-12-07)

**The question asked:** we publish 4-bit for the routed experts and 16-bit for everything else in the trunk. Is
that a decision, or an unfinished job? And before the box is touched for the A/B, what can already be settled
from here?

**The answer, short:** three of the four non-4-bit parts are **implementation gaps, not design**. The dense
trunk is bf16 because the checkpoint ships it that way and our interception points are gated on fp8; the
converter, the kernel and the disk cache for 4-bit dense all exist and are used elsewhere in this repo. KV at
4 bit is **measured but blocked** on a reader kernel, and outside evidence says that block is the whole point:
without a sparse 4-bit reader, quantised KV costs ~40% of deep-window decode. The PLE table already has a
sub-8-bit path in tree (`ple/int6.py`, 130 B/row), written for a different checkpoint's row shape.

The arithmetic that sets the order comes from the shipped `config.json`, not from a benchmark, and it is the
reason to run the dense A/B **at concurrency rather than at single stream**:

| per decode step, box-wide across TP4 | GiB | note |
|---|---:|---|
| routed experts, 4 bit (40 x 8 x 3 x 2048 x 512 x 0.5 B) | 0.47 | already adopted |
| **dense trunk, bf16** (shared expert, full-attn qkv/o, GDN in/out proj, HC, router) | **2.81** | 1.510 B params at 16 bit |
| lm_head, 4 bit | 0.24 | `R9K_TARGET_LMHEAD=mxfp4` |
| **total** | **3.53** | dense is **79.6%** of it |

* **single stream**: 200 tok/s at 2.21 accepted tokens/step is ~90 steps/s -> 0.34 TB/s = **13% of the 2.56 TB/s**
  the four cards can move. The step is node-bound here (`notes/g15-findings.md`), so 4-bit dense cannot deliver
  4x; its ceiling is the 1.33 ms/step the dense GEMMs already own, ~14% of a step.
* **concurrency**: 1,502 tok/s aggregate is ~680 steps/s -> 2.58 TB/s = **101% of aggregate**. At that width the
  box is bandwidth-bound and dense is 80% of the bytes. 4-bit dense takes the same step to 1.07 TB/s = 42%.
  That is the only place this lever has room to move a published number.

## 1. Our algorithm, confirmed from the code

| what | how | where |
|---|---|---|
| 4-bit values | OCP e2m1, thresholds `{0.25,0.75,1.25,1.75,2.5,3.5,5.0}`, saturating at 6 | `quant/nvfp4.py:47`, `models/lm_heads.py::_MID` |
| scales | **e8m0, one power of two per 32 values** (MXFP4); two 16-groups share it | same docstring |
| rounding | two-candidate exponent search: `e=ceil(log2(amax/6))` vs `e-1`, per group by squared error | `quantize_mxfp4_search(candidates=(0,-1))` |
| activations | per-row fp8 e4m3 -> **W4A8**, not W4A4; NVFP4's `input_global_scale` dropped | `quant/nvfp4.py` |
| kernels | `r9k_moe_mxfp4a8` / `_f` (e2m1 unpacked into fp8 WMMA), `r9k_silu_mul_quant_fp8`; dense: `R9700Mxfp4LinearKernel` reuses the grouped GEMM with an identity routing table | `linear/mxfp4.py` |
| cost of the format | relative weight error ~**1.55x** NVFP4's own; GLM-5.3-Flash: GSM8K 96 vs 97, draft acceptance 78.3% vs 78.0% | `quant/nvfp4.py` |
| conversion cache | `quant/convertcache.py`, keyed on checkpoint fingerprint + layer + shapes + TP rank | `serve/native.sh:242` |
| KV | main pool fp8 e4m3 with per-layer descales; **side caches (indexer raw/compressed keys) stay bf16** | `compat/qsa_kvfp8.py` |
| nvfp4 KV contract | uint8 dst, per-16 amax -> e4m3, e2m1 RTNE, `evens \| odds<<4` | `compat/qsa_kvf4.py` |
| PLE table | fp8 e4m3, host-pinned, 19.08 GiB (4.77 GiB/rank), 10,000,384 rows of which 160 are padding | `notes/qwen4-35b-a3b.md:61` |

## 2. Per-part verdict

| part | today | verdict | evidence |
|---|---|---|---|
| routed experts | MXFP4 | **done** | `R9K_FP8_MOE_TO_MXFP4=1`; +5% single-stream, +17% at c16; 14 questions x 6 greedy runs character-identical |
| MTP MLP/experts | MXFP4 | done | default `R9K_MTP_MLP=mxfp4` |
| lm_head + draft head | MXFP4 | done | `serve/native.sh:238` |
| HC mixers | fp8 | done | `hc.py`, bf16 copies freed |
| **dense trunk** | **bf16** | **gap, not design** | `notes/g15-findings.md` 2026-12-07: safetensors header shows `in_proj_qkv.weight = torch.bfloat16`; `weight_block_size:[128,128]` in `hf_quant_config.json` applies to experts only, so `R9K_FP8_LINEAR_ROWWISE` installs and never fires |
| QSA KV -> nvfp4 | fp8 | **measured, blocked** | G18: pool 2,509,549 -> 3,742,105 (+49.1%) on dummy weights; P3 writer port + P4 reader `r9k_qsa_attn_f4` outstanding; launcher refuses real weights |
| indexer side cache, GDN state | bf16 / fp32 | untried, small | 11 M params; `compat/qsa_kvf4.py` notes the 1.491x ceiling exists because these do not shrink |
| PLE table | fp8, 19.08 GiB host | **path exists, wrong shape** | `ple/int6.py`: fused int6 rows at 130 B/row, pinned host, libr9k gather+dequant -- but written for a row dim of 160 with `weight_packed` u8 [rows,120] + 5 f16 scales, i.e. another checkpoint's packing |

## 3. What is already in tree for 4-bit dense

* `quant/ct.py:417` `R9kMx4UnquantMethod` -- a bf16 linear served from MXFP4, gated by `R9K_BF16_TO_MXFP4=<regex>`.
  **It is in production use**: `serve/27b.sh:14` sets `R9K_BF16_TO_MXFP4=in_proj_ba` so the GDN in_proj pair merges
  with the MXFP4 `in_proj_qkvz`.
* `quant/nvfp4.py:95` `mxfp4_linearize(layer, W)` takes bf16/fp32 weights directly.
* `linear/mxfp4.py` `R9700Mxfp4LinearKernel` -- stock vLLM on gfx12 falls back to `EmulationMxfp4LinearKernel`,
  which dequantises the whole weight to bf16 on every call (Flash-Next's shared experts hit that 48x per step).
* Why Qwen4 never reaches it: the pack's `hf_quant_config.json` declares `quant_method: "fp8"`, so vLLM resolves
  stock `Fp8Config` and our compressed-tensors config is never consulted -- the same reason the MoE needed
  `compat/fp8_moe_mxfp4.py` to monkey-patch `process_weights_after_loading`.

## 4. Outside evidence, by direction

**dense.** `satellitedown/qwengine` serves this exact model on a single RTX 5090 and quantises dense
**BF16 -> FP8-E4M3 row-scaled at startup, 2.20 GiB**, with a `--dense bf16` validation mode; experts are NVFP4;
KV is `k8v8`; PLE is 19.07 GiB fp8, VRAM-resident on 48 GB+ cards. `kyuz0/amd-r9700-vllm-toolboxes` runs
**2x R9700** at TP2 with `Qwen3.8-27B MXFP4` on the **W4A8 path with fp8 activations** and fp8 KV (`RADIANCE.md`),
and its GGZ14 channel converts 27B dense to MXFP4 offline. Upstream `vllm#66130` is a FlyDSL MXFP4 linear backend
for gfx1200/1201 (needs FlyDSL >= 0.4.0; we ship 0.3.4.1). So: 4-bit dense on this model family exists on NVIDIA,
and 4-bit dense on RDNA4 exists for the sibling model -- nobody has published it for Qwen4-35B-A3B on 4x R9700.

**KV.** `sudoingX/qwen4-35b-mtp` (24 GB card, same model, llama.cpp) measured the cliff and named its cause:

| 130,816 deep, no MTP | tok/s | why |
|---|---:|---|
| f16 cache | 98.2 | sparse path: reads only the ~2,048 selected keys |
| q8_0 cache | 59.7 | quantised cache falls back to a dense kernel that reads every cached token |
| q4_0 cache | 58.3 | same speed as q8_0; only capacity differs |
| q4_0 + MTP n2 | 109.6 | MTP's 3-token verify uses a different kernel and recovers most of it |

That is the prediction for our P4: **+49.1% pool without a sparse 4-bit reader means trading 40% of deep-window
decode for capacity.** `stew675/llama-cpp-rdna-boosts` paid the same tuition on RDNA: its `optional/mixed-kv`
block instantiates typed flash-attention tiles for a q8_0 K with q4_0/q5_1 V, after a build defect left ten
undefined `flash_attn_ext_tile_case` symbols because the tile translation units were named outside the
instantiation glob and only head 256 was covered; the fix was one TU per dtype pair carrying all 12 head sizes,
gated 12/12. Upstream main's AMD QSA now carries Octave 3-4 bit KV at 196/216/248 B per K+V token against our
288 B, and the merged Triton nvfp4 writer (`qwen4_exp/nvidia/ops/qsa_nvfp4.py`, from `#71659`) matches our G18
contract bit for bit -- so P3 is a port, not a design.

**PLE.** Sizes across engines, from 20.48e9 elements:

| engine | table | implied width | where it lives |
|---|---:|---|---|
| us, fp8 e4m3 | 19.08 GiB | 8 bit (+160 pad rows) | host-pinned, `cpu_offload=True` default |
| `satellitedown/qwengine` | 19.07 GiB | 8 bit | VRAM when >= 21.1 GiB free, else mmap + prewarm |
| llama.cpp (`sudoingX`) | 10,987 MiB | ~4.5 bit/element | system RAM, "reads a few rows per token, so they cost no speed" |
| Strata | ~11.5 GB | ~4.5 bit/element (IQ4_NL) | system RAM |

llama.cpp does **not** requantise the table: `src/models/qwen4exp.cpp` creates `per_layer_token_embd` with
`TENSOR_READ_LAZY` and `conversion/qwen4exp.py` keeps the checkpoint's own bytes (`np.uint8` + a separate F32
scale when the shards are fp8). Its 1M window runs on `--n-cpu-moe 16` with 6.5 GiB of experts plus the 11 GiB
table in system RAM. For us the prize is not speed but the constraint: 19.08 -> ~10.2 GiB at 8 bit or ~10.9 GiB
at MXFP4 packing frees 8-9 GiB of the 18.3 GiB available, which is what killed `TP=2 DP=2` once
(`ENGRAM_THP=1` asked for 38.15 GiB against 23.45 available; `tools/plebudget-check.py` refuses it before the
GPUs). MXFP4 packing of the same table is 0.53125 B/element -- 0.5 for e2m1 plus 1/32 for the group's e8m0 --
so 19.08 GiB becomes 10.14 GiB and **8.94 GiB comes back**, which is most of what that OOM was missing.

## 5. Prepared for the box, before any GPU time is spent

* `r9700_vllm/dense.py` (new): the post-load pass. Gate `R9K_DENSE_MXFP4=<regex>`, `1` = the default pattern
  (`self_attn.{qkv,o}_proj`, `linear_attn.{in,out}_proj`, `mlp.shared_expert.{gate,up,down}_proj`). Off unless
  set, so production is untouched. Uses `quantize_mxfp4_search` + `convertcache` + `R9700Mxfp4LinearKernel`;
  skips any layer already carrying `_r9k_mx` / `_r9k_fp8_rowwise`; skips shapes that are not rows%16 x cols%32;
  `R9K_DENSE_MXFP4_MTP=1` extends it to the MTP replica. Wired from `models/qwen4_exp.py::_load_target`, after
  the load so it sees each rank's TP slice.
* `tests/test_dense_mxfp4.py` (new, CPU-only): which names the pass may take, what it must refuse (head,
  embedding, router, vision, already-converted, MTP without the flag), TP-shape guards, and a packing
  round-trip bounded by the group's amax.
* `tools/quant_preflight.py` (new, no GPU, no torch required): reads the pack's `config.json`, checks weights
  size, convert-cache writability, host RAM vs the PLE table, TP shape divisibility, and whether an arm's env
  contradicts production. Prints the traffic table above and the boot order.
* `bench/weight_bytes.py` (new): the measurement both halves of the claim need, in one window against a live
  serve. It brackets a decode with vLLM's `/start_profile` + `/stop_profile`, files every GPU kernel into the
  families this repo can name (moe_grouped, dense_linear, qsa_attn, gdn, hyperconn, ple_gather, quant, comm,
  other), infers how many passes the trace holds from once-per-layer call counts -- a step is 1 target pass plus
  k draft passes under MTP, so per-pass is a unit that exists without knowing acceptance -- and prints ms/pass,
  calls/pass, the config-derived bytes that family must read, and the GB/s that implies against 4 x 640 GB/s.
  It ends with a verdict line: above 70% of the box the bytes explain the step, below it the step is
  dispatch/node-bound. `WB_OUT=` writes a receipt and `--compare other.json` prints the per-family delta between
  arms. `--dry` runs the whole byte model and classifier with no server and no GPU, which is what
  `tests/test_weight_bytes.py` (19 checks, stdlib only) exercises here: MXFP4 at 0.53125 B/weight, the grouped
  MoE name winning over the dense pattern that also contains `mxfp4`, `in_proj` being `[8192, 2048]`, 4-bit
  dense halving the pass rather than quartering it (experts and head are already 4 bit), a stray kernel family
  tripping the pass-inference spread warning, and the sign of the inter-token spacing (the first cut zipped its
  slices backwards and reported -6 ms).
  The byte model this run produced, from the shipped config: **3.406 GiB of weights a pass today with the dense
  trunk at 78.0% of it, 1.497 GiB with the trunk at 4 bit** -- a 2.27x reduction, not 4x, which is the ceiling
  this lever can have.

* `bench/quant_ab.sh` (new): one arm, one command. Pre-flights first and refuses to spend a boot on a plan the
  box contradicts, then runs depth_curve, probe32, greedy_stability and `weight_bytes.py` at both `--conc 1` and
  `--conc 16`, and writes every log plus a receipt set under `bench/results/quant-ab-<label>-<ts>/` with an
  `index.json` that carries the arm's env, the plugin version and the commit -- a number quoted in a note has to
  be traceable to the build that produced it. `DRY=1` rehearses the whole thing without touching anything;
  `QUALITY=1`, `GSM8K=1` and `LONGWAVE=1` add the answer gate, the 200-question gate and the full-window cell.
  Two dependencies it defuses: `gsm8k_prod.py` used to download its dataset from raw.githubusercontent on every
  run and now caches to `$GSM8K_LOCAL` (`~/cache/gsm8k-test.jsonl`, 749 KB, verified), and `probe32.sh` used to
  `cd` into one hardcoded checkout and now falls back to its own location when that path is absent -- a wrapper
  running it from another root should not report a false failure.

## 6. Boot plan (minimise the window)

Production keeps serving; each arm is one boot, and the first one to fail does not cost the rest. `bench/quant_ab.sh
<label>` is the wrapper for rows 1, 2 and 4; it will not start until `tools/quant_preflight.py` says the box agrees.

| # | arm | what it answers | runs |
|---|---|---|---|
| 0 | `quant_preflight.py --model <pack>` | nothing on this box contradicts the plan | seconds, no GPU |
| 1 | base (production as today) | the control, on today's build | `bench/depth_curve.py`, `bench/probe32.sh`, `bench/greedy_stability.py` |
| 2 | `R9K_DENSE_MXFP4=1` | does 4-bit dense move concurrency at all; how much of the 1.33 ms/step is bytes | same four + `MODE=answers`, then `weight_bytes.py --compare` |
| 3 | base, GSM8K-200 | the gate neither 4-bit arm has yet | ~20 min |
| 4 | dense arm, `bench/longwave.py` | the 128k/256k full-window cell | one boot each |

Deferred, with reasons: KV 4-bit until P4 lands (else 40% of deep decode); PLE sub-8-bit until someone decides
whether to re-pack Qwen4's 2048-wide rows into the int6 layout or write a second gather kernel; FlyDSL 0.4.0 for
`vllm#66130` is an install change, not a code change, and can ride along with any boot.

## 7. Sources

* `Qwen/Qwen4-35B-A3B` `config.json` at rev `849378c8` (reached through `hf-mirror.com`; huggingface.co itself is
  unreachable from this network).
* `satellitedown/qwengine`, `sudoingX/qwen4-35b-mtp`, `stew675/llama-cpp-rdna-boosts`,
  `kyuz0/amd-r9700-vllm-toolboxes`, `ggml-org/llama.cpp` (`src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`),
  `Niko1221/Strata`.
* In tree: `notes/g15-findings.md` (G15/G18), `notes/qwen4-35b-a3b.md` (G2/G14/G18), `notes/r9700-4card-competitive-review.md`.
* Unverified: the 640 GB/s per-card bandwidth figure is a spec-sheet value; the ~4.5 bit/element widths for
  llama.cpp and Strata are back-solved from reported sizes, not read from a tensor header; qwengine's 1,144 tok/s
  is a `coding-turn1` + DFlash2 measurement and is not comparable to our production shape.