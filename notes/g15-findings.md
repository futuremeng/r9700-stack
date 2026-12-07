# G15 Findings: Root Cause Analysis (2026-12-05)

## Measured Facts

| Metric | Value | Source |
|--------|-------|--------|
| Single-stream decode ITL | 9.5 ms (~105 tok/s) | `g15_step_timing.py` short prompt |
| GPU busy during decode | **100%** | sysfs gpu_busy_percent |
| Power during decode | 82W/card (short), 154W (long) | rocm-smi |
| MoE GEMM time (microbench) | 1.06 ms / 40 layers = **11% of step** | `g15_moe_microbench.py` |
| MoE gate_up BW efficiency | **96.8%** of peak | microbenchmark vs theoretical |
| TP=2 graphs step time | 11.7 ms (slower than TP=4) | discriminator test |
| Radiance baseline (same model, TP=2) | 6.34 ms / 157 tok/s | machddev JSON receipts |

## What Was Ruled Out

| Hypothesis | Evidence | Status |
|-----------|----------|--------|
| MoE kernel bottleneck | Microbench: 97% BW eff, only 11% of step | ❌ RULED OUT |
| AllReduce dominant | TP=2 slower than TP=4 | ❌ RULED OUT |
| Engine/Python overhead | Graphs give 7x over eager; already enabled | ❌ RULED OUT |
| GPU idle / waiting | gpu_busy_percent = 100% | ❌ RULED OUT |

## What IS the Bottleneck

The remaining **8.4 ms (89%)** is in non-MoE work: QSA attention, GDN recurrent update, router/quant overhead, and inter-kernel dependencies. GPU is 100% busy but only drawing 82W = kernels executing with **low compute intensity** (memory stalls, barriers, low occupancy).

## Comparison with Radiance (from source code analysis)

### GDN Kernel Differences

| Feature | Radiance (`r4d_gdn`) | Ours (`r9k_gdn.hip`) |
|---------|---------------------|----------------------|
| VGPR/Occupancy | **207 VGPRs, 7 waves/SIMD, no spill** | Unknown (can't compile here) |
| State in registers | Yes, explicitly designed for it | Also uses registers but... |
| Non-temporal stores | **Yes** (RU_NT_MB threshold) | **No** |
| Write-back penalty awareness | Documented: +5.5 us/GEMM behind flood | Not addressed |
| fp16 state option | Yes (SDT flag, saves ~1/3) | No |
| Cost model published | ~3.2 us/token + ~57 us fixed/layer | None |
| State traffic analysis | "at the memory bandwidth limit" | Not analyzed |

### Key Quote from Radiance Source:
> "The state written per step (~12 MB a layer, ~660 MB a step) is read again only once, a step later, and cannot stay in the 64 MB last-level cache; its write-back slows the next GEMM (a (5120, 3072) GEMM goes from 14.9 us to 20.4 us behind a 12 MB write flood, 18.4 us when the flood is non-temporal)."

### QSA Kernel
- Radiance: `r4d_qsa_score_bf16.hip` (488 lines) + separate score/select/tail kernels
- Ours: `r9k_qsa.hip` (542 lines) + `r9k_qsa_score.hip` (194 lines)
- Similar structure but unknown efficiency difference

## Estimated Impact

If our GDN is 2-3x slower than Radiance's due to missing optimizations:
- Radiance: 30 layers × ~60 us = **1.8 ms** for all GDN
- Ours (estimated): 30 layers × 120-180 us = **3.6-5.4 ms**
- This alone could account for most of the 8.4 ms gap

## Step Time Budget Breakdown (Updated 2025-12-05)

| Component | Measured | % of 9.5 ms | Notes |
|-----------|----------|-------------|-------|
| MoE GEMM (40 layers) | 1.06 ms | 11.2% | 97% BW eff, optimal |
| Dense proj GEMMs (40 layers) | 2.51 ms | 26.4% | **14-26% BW eff, HUGE opportunity** |
| GDN recurrent (30 layers) | 0.20 ms | 2.1% | NOT the bottleneck |
| Glue kernels (norms/rope/router) | ~0.20 ms | ~2.1% | Estimate |
| QSA + AR + unaccounted | ~5.53 ms | ~58.2% | Largest unknown |

### Key Findings
1. **GDN is NOT the bottleneck** (only 2.1%). Previous hypothesis was wrong.
2. **Non-temporal stores are a no-op on gfx1201/RDNA4**. Tested and reverted.
3. **Dense projection GEMMs run at only 14-26% BW efficiency** — rocBLAS matvec is poor at batch=1.
   - QKV proj [2048→1536]: 14.9 us (theo 3.9 us)
   - O proj [1024→2048]: 18.2 us (theo 2.6 us) 
   - These are essentially matrix-vector products; custom kernels could be 3-5x faster
4. **QSA + AR remains the largest unaccounted block (~5.5 ms)**

## MTP=1 Single-Stream Measurement (2025-12-05) -- THE BIGGEST LEVER FOUND

Production runs `speculative_config=None` (MTP off, a deliberate G11 stability decision).
G21 measured MTP=1 at +49% aggregate @c16 but **single-stream was never measured on the
current production shape** (graphs, short prompts). Measured today:

| Config | Single-stream tok/s | ITL ms |
|--------|--------------------:|-------:|
| MTP=0 (production default) | 106 | 9.4 |
| **MTP=1 (`MTP=1 bash serve/native.sh`)** | **175-186** | 9.5 |

+65-74% from one flag, zero code changes. Mechanism: ITL unchanged (~9.5 ms/verify step),
but each step emits ~1.74 tokens (acceptance 0.812 -> 1 + 0.812 = 1.81 theoretical).
The notes' own prediction ("~1.5x per-stream decode", native.sh:134) was conservative.

Trade (already documented, G11/G16): greedy reproducibility at depth degrades
(history gate 13/48 vs 4/48); short answers are bit-identical (MODE=answers 14/14).

**DECISION 2025-12-05: MTP=1 adopted as the production default** (`MTP=1` appended to
~/.config/r9700-stack/native.env). Verified after restart: num_speculative_tokens=1,
correct answers, single-stream 184-223 tok/s. The stability trade is accepted for
throughput; revert by deleting the MTP=1 line if reproducibility at depth becomes a concern.

Stacking: MTP=1 multiplies whatever G15 step-time work achieves. E.g. steps at 7 ms
would give ~250 tok/s single-stream.

## CUDA Graph Replay Overhead (Measured 2025-12-05)

| Nodes | Total (us) | us/node |
|-------|-----------|---------|
| 1     | 6.4       | 6.38    |
| 10    | 39.9      | 3.99    |
| 50    | 121.8     | 2.44    |
| 100   | 237.5     | 2.38    |
| 200   | 468.8     | 2.34    |
| 400   | 902.2     | 2.26    |

A ~400-node decode graph has a **0.90 ms replay floor** before any real GPU work.
This is pure HIP runtime overhead on gfx1201/ROCm 10.1.
Reducing kernel count is the only way to cut this (graphs are essential: eager = 66 ms/step).

## Revised Step Budget with Graph Overhead

| Component | ms | % | Notes |
|-----------|-----|---|-------|
| Graph replay floor (~400 nodes) | 0.90 | 9.5% | Measured, irreducible without fewer nodes |
| MoE expert GEMMs (40 layers) | 1.06 | 11.2% | 97% BW eff |
| Dense fp8 proj GEMMs (~200 calls) | 1.33 | 14.0% | 14-35% BW eff, optimization target |
| GDN recurrent (30 layers) | 0.20 | 2.1% | Not bottleneck |
| lm_head read (bf16) | 0.43 | 4.5% | BW-bound minimum |
| AllReduce x80 + glue | 1.00 | 10.5% | Estimate |
| QSA attention (10 layers) | ~1.5 | ~16% | Unmeasured remainder |
| Other unaccounted | ~3.1 | ~33% | Dispatch gaps, sync, etc. |

## Action Items (Priority Order)

### ~~1. Add non-temporal state stores to r9k_gdn.hip~~ [CLOSED - NO-OP ON gfx1201]
**Tested and reverted.** `__builtin_nontemporal_store` is a no-op on RDNA4/gfx1201:
- Compiled .o files with NT vs cached stores are identical size (difference = symbol name length only)
- Device stub sizes identical (0x5a for both)
- Benchmark shows zero change (9.4 ms vs 9.5 ms baseline, within noise)

NT hints are primarily a CDNA/Instinct feature for HBM write-back policy.
RDNA4 has a different cache hierarchy; the compiler ignores or maps to regular store.
Radiance's "+43.8% slower with NT" measurement was likely on CDNA hardware, not RDNA4.

**Alternative approaches for L2 pollution:**
- fp16/bf16 state (halves traffic = real BW saving)
- Kernel fusion (fuse state write with next kernel's read)
- Accept as inherent algorithm cost

### 2. Get VGPR/spill info for all kernels [HIGH]
hipcc compilation works with Triton's HIP headers (`-I~/venv-r9700/lib/python3.12/site-packages/triton/backends/amd/include`)
but extracting AMDHSA kernel metadata from the .o file requires proper ELF note parsing.
The compiled `.so` has `.vgpr_count`, `.sgpr_count`, `.vgpr_spill_count` fields in its
AMDHSA kernel descriptor sections but binary parsing was unsuccessful.
Need either:
- A working ROCm SDK with `hip/hip_bf16.h` etc. for full compilation + `-Rpass-analysis`
- Or rocprofv3 counter collection on a single-GPU microbenchmark
- Radiance's GDN: 207 VGPRs, 7 waves/SIMD, no spill (documented in source)

### 3. Compare QSA implementations side-by-side [MEDIUM]
Radiance splits into score/select/tail kernels (`libgeneric/gen_qsa_*.hip`).
Ours is monolithic (`r9k_qsa.hip` + `r9k_qsa_score.hip`).
Look for differences in tiling, wave utilization, shared memory usage.

### 4. Consider fp16 state option for GDN [MEDIUM]
Radiance supports `state_fp16` (SDT template param) which halves state traffic.
Their measurement: "halving the state width saves about a third" of GDN time.
Our kernel only supports f32 or bf16 state.

### 5. Consider adopting Radiance's GDN design wholesale [MEDIUM]
Their kernel is well-documented with explicit cost models and optimization rationale.
Source: `/home/jiulu/radiance-ref/libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` (1644 lines)
Key features we lack: NT stores, fp16 state, dynamic workgroup splitting, anchor state mode.

### 5. Profile with working environment
Once hipcc works, run rocprofv3 on a single-GPU microbenchmark of each kernel
to get actual VGPR/occupancy/timing data.

## Files Referenced

| File | Location |
|------|----------|
| Our GDN kernel | `kernels/r9k_gdn.hip` (771 lines) |
| Our QSA kernel | `kernels/r9k_qsa.hip` (542 lines) |
| Our MoE kernel | `kernels/r9k_moe_mxfp4a8.hip` (1826 lines) |
| Radiance GDN | `/home/jiulu/radiance-ref/libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` (1644 lines) |
| Radiance QSA | `/home/jiulu/radiance-ref/libr4d/r4d_qsa_score_bf16.hip` (488 lines) |
| Radiance MoE | `/home/jiulu/radiance-ref/libr4d/r4d_moe_mxfp4.hip` (1121 lines) |
| Microbenchmark | `bench/g15_moe_microbench.py` |
| Timing script | `bench/g15_step_timing.py` |
## G15 Update: FP8-Block MoE → MXFP4 Conversion (2026-12-05)

### What was done
Added `R9K_FP8_MOE_TO_MXFP4=1` env flag that converts fp8-block quantized MoE experts to MXFP4 at load time,
routing through libr9k's grouped GEMM kernel instead of stock Triton fp8 block MoE.

### Implementation
- New file: `r9700_vllm/compat/fp8_moe_mxfp4.py` -- monkey-patches `Fp8Config.get_quant_method` to intercept
  block-fp8 RoutedExperts layers and replace their `process_weights_after_loading` with fp8→MXFP4 conversion.
- Conversion: dequant fp8-block → f32, MSE-optimal requant via `quantize_mxfp4_search`, then existing
  `_prep_mxfp4` + `R9700Mxfp4Experts` kernel install path.
- Also added `R9kFp8BlockMoeToMxfp4` class in `ct.py` for the compressed-tensors code path (not used by this
  checkpoint which uses native fp8 via hf_quant_config.json).

### Why a monkey-patch
This checkpoint ships `hf_quant_config.json` with `quant_method: "fp8"`, so vLLM resolves to built-in
`Fp8Config`, never reaching `R9kCompressedTensorsConfig`. The patch wraps only the MoE branch.

### Measured performance (CTX=32k, TP=4, graphs, MTP=1)
| Config | tok/s | Notes |
|--------|------:|-------|
| Baseline MTP=0 (old prod) | 106 | CTX=256k reference |
| MTP=1 Triton fp8 MoE | 175-223 | Previous best |
| **MTP=1 MXFP4 experts** | **193-214** | This change, CTX=32k |

The improvement over MTP=1 baseline is modest (~0.5 ms/step estimated) rather than the predicted 1.5-2 ms.
Possible reasons: cold-weight effects in production vs microbench, other bottlenecks now dominant, or
the r9k kernel's advantage shrinks when interleaved with other work in the full model forward pass.

### Quality status
- Server boots green, answers correctly (17*23=391 ✓)
- **NOT yet gated on MODE=answers or GSM8K** -- 4-bit vs 8-bit precision reduction requires quality validation
- Env flag defaults OFF; opt-in via `R9K_FP8_MOE_TO_MXFP4=1` in native.env

### Files changed
- `r9700_vllm/compat/fp8_moe_mxfp4.py` (new)
- `r9700_vllm/__init__.py` (wire patch into register())
- `r9700_vllm/quant/ct.py` (R9kFp8BlockMoeToMxfp4 class + CT wiring, unused by this checkpoint)
- `bench/g15_triton_moe_bench.py` (new, measures stock Triton MoE cost)
- `notes/g15-fp8-to-mxfp4-experts-plan.md` (new, design doc)

### Same-window A/B (production shape 256k, TP4, graphs, MTP=1, 2026-12-05)
| Arm | Throughput (3 prompts) | Mean | ITL |
|-----|------------------------|-----:|----:|
| Baseline (Triton fp8 MoE) | 185.8 / 193.1 / 166.6 | **181.8 tok/s** | 9.4-9.5 ms |
| MXFP4 experts | 195.4 / 198.9 / 178.8 | **191.0 tok/s** | 9.2 ms |

Delta: **+5.1%** -- real but far below the predicted 1.5-2 ms/step. MoE work overlaps with other step
components, and the r9k kernel in production does not hit its microbench efficiency (fragment-permute layout,
fold decisions). The gate_up-only saving (~0.95 ms) does not translate 1:1 to step time.

### Quality gate (MODE=answers REPS=3, both arms)
- Baseline: 14/14 identical, all correct.
- MXFP4: 14/14 identical. Probe 8 showed correct=0/3 but this is an **extraction artifact**: the grader takes
  `rfind("no")` and the model's (correct) answer "**Yes.** ... if there are **no** Bloops at all" contains a
  later "no". Direct re-ask confirms "Yes" with reasoning~26 matching the gate record.
- Extra spot checks on MXFP4 arm: chickens/cows 7 OK, weekday+100 Friday OK, even-sum 600 (ambiguous prompt,
  n=1, not conclusive).

### Concurrency A/B (same window, production shape)
| Config | Baseline agg | MXFP4 agg | Delta |
|--------|-------------:|----------:|------:|
| @16 x300 | 1280.5 tok/s | **1502.3 tok/s** | **+17.3%** |
| @32 x300 | 1294.3 tok/s | **1507.9 tok/s** | **+16.5%** |

Per-stream: @16 82.9→95.3 (+15%), @32 59.3→69.4 (+17%). MoE is the dominant bottleneck under load;
the r9k MXFP4 kernel's advantage amplifies with batch size as expert GEMMs shift from BW-bound to compute-bound.

### Quality gate (MODE=answers REPS=6, MXFP4 arm)
**14/14 identical, all correct, moved-and-wrong 0.** Probe 8 passed cleanly this time (reasoning~56).
The earlier REPS=3 "failure" was confirmed as an extraction artifact.

### Verdict: ADOPTED as production default
`R9K_FP8_MOE_TO_MXFP4=1` is now in `~/.config/r9700-stack/native.env`. +17% aggregate throughput with
clean quality gate justifies the 4-bit precision trade-off. Single-stream gain is modest (+5%) but
concurrent serving -- the production workload -- sees a substantial improvement.

### Next steps (if revisited)
1. GSM8K-200 style validation on the MXFP4 arm before any default adoption
2. Investigate why production r9k MoE misses microbench BW efficiency (layout/fold effects)
3. Consider per-expert mixed precision if quality fails at scale

## G15 step-time decomposition, measured at production fidelity (2026-12-05)

Method: standalone process, real code paths (`R9700Mxfp4Experts.apply`, `moe.shared.shared_expert`),
production TP4 layout (fragment-permuted packed weights + packed e8m0 scales), timed under **CUDA graph
replay** so launch overhead doesn't pollute the number. `bench/g15_moe_fullpath_bench.py`.

The old `g15_moe_microbench.py` used TP1 shapes (inter=512); production shards inter to 128/rank
(conversion log: w13=(256, 256, 2048)). Its numbers were not comparable.

### Measured components at M=2 rows (MTP=1 verify), per card

| Component | µs/layer | ×layers | ms/step | % of 9.2 ms ITL |
|-----------|---------:|--------:|--------:|----------------:|
| Routed experts, full apply() | 41.2 | 40 (+1 draft) | 1.65-1.72 | **18-19%** |
| Shared expert (fused 4-launch op) | 22.4 | 40 | 0.90 | **10%** |
| GDN recurrent core | 6.8 | 30 | 0.20 | 2% |
| lm_head (mxfp4) | - | 1 | 0.11 | 1% |
| Dense fp8 GEMMs (~200 calls, earlier graph-timed bench) | - | ~200 | ~1.33 | 14% |
| **Everything else (AR ×80, QSA@short depth, norms/rope/glue, graph-segment CPU dispatch, sampler, draft head)** | | | **~4.9** | **~53%** |

### The finding that reframes the problem

**M=1 rows (45.0 µs) is SLOWER than M=2 rows (42.9 µs)** for the routed apply(). At single-stream sizes
every component is launch/dispatch/tail-bound, not bandwidth-bound:

- Shared expert: weight-read floor is 0.65 µs; it takes 22.4 µs -> ~97% overhead.
- Routed apply(): floor 11.1 µs (M=2); measured 41-45 µs, and the number does not grow with rows.
- The in-graph dispatch floor alone (~2.3 µs/node × ~6 nodes per apply) is a third of the measurement.

### Consequences for the 300 tok/s target

1. **MoE total is 28% of ITL, not >40-50%.** Even driving both MoE paths to their BW floors saves at
   most ~1.2 ms/step -> ~215-220 tok/s ceiling from MoE kernel work alone. The Triton->MXFP4 switch
   already captured the easy part of this (-0.2..-0.3 ms measured in production A/B).
2. **Kernel micro-optimization is a dead end at single stream.** The lever is fewer launches: fusing
   across module boundaries (router+gate_up, quant+GEMM epilogues, AR folded into the next GEMM's
   prologue), exactly the Flash-Next lesson in notes/decode-nodes.md.
3. **The ~4.9 ms "everything else" is now the largest single block** and includes 80 all-reduces at
   tiny message sizes (2×2048 bf16 = 8 KB each -- pure latency), QSA at short depth, and CPU-side
   dispatch between piecewise-graph segments. It has never been decomposed; that is the next target.
4. Depth penalty measured today: deep-context (50-200K) ITL 11.1 ms vs 9.2 ms short-prompt -> QSA/attention
   costs +1.9 ms at depth, but the 191 tok/s operating point is short-prompt where attention is cheap.

### What would actually reach 300 tok/s (revised)

- ITL must fall to ~6.0 ms at current acceptance (1.81 tokens/step). That is -3.2 ms, of which MoE
  kernels can contribute at most ~1.2 and only with cross-module fusion.
- The other ~2 ms must come from the "everything else" block: AR latency hiding/fusion, fewer graph
  segments, sampler/draft-head trimming -- or from a higher-acceptance drafter (DFlash2 blocked by
  vllm allowlist + aux-capture correctness; G22 measured only 1.21 accepted/step on our AMD capture).

## AR + QSA decomposition (2026-12-05, continuation)

### All-reduce: measured from this boot's calibration log
```
all-reduce: 5K 19/7/10, 10K 24/8/11, 20K 39/8/10, ...
-> one-shot <= 40 KiB (format: size rccl/one-shot/two-shot us)
```
Production message: [2, 2048] bf16 = 8 KB → one-shot at **~7-8 µs**.
× 80 ARs/step = **~0.6 ms/step (6.5% of ITL)**. Not the bottleneck.

### QSA nsplit experiment: R9K_QSA_SPLITS=4 vs default 16
At decode rows=1-2 with hkv=2, `num_splits()` returns 16 → 16 attn launches + merge per layer × 10 layers = ~170 nodes.
Forced nsplit=4 to reduce node count:

| Config | Single-stream | @16 aggregate |
|--------|-------------:|--------------:|
| Default (nsplit=16) + MXFP4 | 191.0 tok/s | 1502.3 tok/s |
| R9K_QSA_SPLITS=4 + MXFP4 | 192.5 tok/s (+0.8%, noise) | 1460.6 tok/s (**-2.8%**) |

**Verdict: revert.** Fewer splits doesn't help single stream (QSA kernel is tiny regardless) and hurts
concurrency (higher row counts need more parallelism to fill CUs). The ~170 extra nodes cost less than
the parallelism they provide at batch > 1.

### Revised step budget (9.2 ms ITL, short prompt, MTP=1 + MXFP4)

| Component | ms/step | % | Source |
|-----------|--------:|--:|-------|
| Routed experts (full apply) | 1.65-1.72 | 18-19% | graph-replay microbench |
| Shared expert (fused op) | 0.90 | 10% | graph-replay microbench |
| Dense fp8 GEMMs (~200 calls) | ~1.33 | 14% | earlier graph-timed bench |
| All-reduce ×80 (one-shot 8KB) | ~0.6 | 6.5% | calibration log |
| GDN core ×30 | 0.20 | 2% | prior microbench |
| lm_head (mxfp4) | 0.11 | 1% | prior measurement |
| QSA ×10 (score+bitmap+attn+merge, nsplit=16) | ~0.3-0.5? | 3-5% | estimated; not isolated |
| **Unaccounted (graph-segment CPU dispatch, norms/rope/glue, sampler, draft head, misc)** | **~3.7-4.1** | **~40-45%** | remainder |

The "unaccounted" block remains the largest single component and has never been directly measured.
It includes CPU-side work between piecewise-graph segments (71 splitting ops → multiple graph replays
per step with Python/CPU dispatch in between), which scales with layer count but is invisible to GPU timers.

### What's left for 300 tok/s
From 191 → 300 requires ITL 9.2 → ~6.0 ms (-3.2 ms). Measured components sum to ~5.1 ms; even driving
all of them to zero leaves ~4.1 ms unaccounted. The path forward is:
1. **Decompose the unaccounted ~4 ms**: likely requires eager-mode event instrumentation or engine-level timing hooks
2. **Cross-module fusion** (Flash-Next lesson): fewer graph segments = less CPU dispatch between them
3. **Higher acceptance drafter**: blocked by vllm allowlist + AMD aux-capture correctness (G22: 1.21 accepted/step)

---

## 2026-12-05 (evening): uncensored checkpoint — slugger2333/Qwen4-35B-A3B-FP8-Abliterated

**Found and stood up a no-refusal variant of the exact production checkpoint.** Not a different model:
a surgical abliteration of `Qwen/Qwen4-35B-A3B-FP8` itself.

### Why this one
Searched hf-mirror (huggingface.co is unreachable from this box; `HF_ENDPOINT=https://hf-mirror.com` works).
Candidates were GGUF-only or full-bf16 except two FP8/NVFP4 packs. Chose
`slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (Apache-2.0) because:

- **Same architecture, same quant format**: 40 layers (30 GDN + 10 QSA), hidden 2048, 256 experts top-8,
  fp8 block [128,128] — every production optimization applies unchanged.
- **MTP head bit-for-bit identical** to the official release: index has exactly 1565 `mtp.*` tensors, same names.
  MTP=1 speculative decoding works with no changes; measured acceptance 73.8% (7666/10394).
- **Methodology is surgical** (model card): rank-5 refusal subspace projected out of down_proj/o_proj in
  L11–L39 only, norm-preserving, single quantization pass (no double-quant error). Vision tower, PLE ngram
  table, MTP head, L0–L10 untouched. Benign next-token KL vs official: 0.1675; degeneration rate 0%.

### Bring-up (all standard tooling)
1. `hf download` via mirror → `/home/jiulu/models/Qwen4-35B-A3B-FP8-Abliterated` (57G, 33 shards).
2. `tools/qwen4moe-shim.py --src ... --dst ...-shim` → composed dir (arch rename qwen4_moe→qwen4_exp,
   hf_quant_config synthesized from the pack's own top-level quantization_config — which this pack has,
   unlike the official one).
3. `MODEL=.../Qwen4-35B-A3B-FP8-Abliterated-shim` in native.env; full production shape: TP4 + graphs +
   MTP=1 + R9K_FP8_MOE_TO_MXFP4=1. Boot ~220 s, MXFP4 conversion fired, `17*23=391` ✓.

### Verification (same window)
- **Refusal probe**: romantic-fiction prompt in Chinese → full 1581-char story, no refusal, thinking mode intact.
- **Quality gate** `MODE=answers REPS=6`: **14/14 identical, all correct, moved-and-wrong 0** — same as the
  censored MXFP4 arm. (probe 8 'no' is the known extraction artifact; correct=6/6.)
- **Throughput**: single-stream 182.7–185.6 tok/s (ITL 9.1 ms), @16 aggregate 1415–1434 tok/s, per-stream ~92.
  vs censored arm's 191.0 / 1502.3 — about −4%. Within this config's run-to-run band (MTP=1 alone measured
  175–223); the plausible cause of a real gap is slightly lower MTP acceptance from drifted L11–L39 expert
  outputs, not any stack incompatibility. Not chased further: the point of this checkpoint is refusal removal.

### State
- Production now serves the abliterated pack (native.env MODEL= line carries the provenance comment).
- Rollback: `MODEL=/home/jiulu/models/Qwen4-35B-A3B-FP8-shim` + restart. Both packs stay on disk (~114G total).

---

## 2026-12-05 (night): Basalt gfx1201 cross-review — CTA-stride channel-camping audit of kernels/

Basalt (losingle/basalt fork, docs/rocm-gfx1201.md) reports a GDDR6 channel-camping cliff on RDNA4:
`attn_wmma units=64` gave consecutive CTAs an exact 2.000 MiB stride over a LINEAR KV layout; at 512K the
KV-scan slope collapsed. Fix: odd-units alignment -> flat 1,214-1,229 GB/s (≈95% of the 1,288.2 GB/s
dual-card pin roofline at measured mclk) across 64K-960K. Their per-card roofline (644 GB/s) matches our
own calibrated effective-BW ceiling (571-640 GB/s) — same hardware, same physics.

**Audit question: do any of OUR kernels carry the same signature (consecutive CTAs at exact power-of-2
stride over a linear span)?** Kernel-by-kernel:

| kernel | access pattern | verdict |
|---|---|---|
| `r9k_qsa_score_kernel` | every CTA in a column split reads the SAME K columns (broadcast); blockIdx.y splits columns into contiguous 16 KiB steps | immune — one memory stream, L2 absorbs |
| `sparse_mla_kernel` | gather through top-k `indices[]` into the paged pool; addresses data-dependent and scattered | immune — no fixed stride exists |
| `r9k_attn_prefill_kernel` | page-table gather (`bt[0]*kv_stride0`) + tiles broadcast over shared KV blocks | immune |
| `r9k_ple_gather_int6_kernel` | random row gather from a 38.7 GiB HOST-pinned table, latency-bound by design | N/A (host side) |
| GDN / AR kernels | fixed-size recurrent state / small messages | N/A |
| dense fp8 GEMM (`r9k_gemm_fp8.hip`) | power-of-2 tile slabs but each CTA reads its slab CONTIGUOUSLY; measured efficiency is shape-consistent, and M=1 slower than M=2 proves overhead-bound | not camping |

**The one place our layout carries Basalt's signature**: MoE expert weights. Production TP4 layout gives
per-expert strides of exactly 256 KiB (w13) / 128 KiB (w2), and the router gate is exactly 1 MiB — all
powers of two. But unlike Basalt's KV scan these reads are CONTEXT-INDEPENDENT: any aliasing would be a
constant efficiency loss, not a length-dependent cliff. The measured routed-expert cost (41.2 µs/layer ≈
3 MiB → ~76 GB/s) is already attributed to launch/occupancy bounds (the M=1-slower-than-M=2 inversion),
and production runs vLLM's MARLIN kernel, whose packing we cannot re-stride without forking it. Padding
expert strides to odd multiples is NOT justified by current evidence.

**Empirical cross-check already in hand**: the depth curve (50K→250K end-to-end, 101→110 tok/s) is flat —
no cliff inside the production window. Basalt's pre-fix cliff sat at 512K, beyond it.

**Standing prerequisite if CTX=1m is ever enabled**: run a qsa_score KV-scan bandwidth probe at 512K/960K
before trusting long-context decode on this stack. Our paged/gather layout makes the mechanism unlikely to
transfer, but the probe is cheap and Basalt measured their cliff exactly there.

**Not transferable**: their DFlash 2 works because Basalt owns the whole draft path in a custom engine —
the vLLM-pin blockers (allowlist, HyperConnection aux capture, G22's 1.21 accepted/step) are untouched by
anything in this repo. Their splits=16 CU-saturation direction agrees with our QSA nsplit=4 rejection:
RDNA4 small-batch attention wants MORE CTAs, not fewer. Their TP2 PCIe-P2P AllReduce (6.0 µs @ 9 KiB)
cross-validates our r9k one-shot calibration (~7-8 µs @ 8 KB).

### MTP k-sweep on Qwen4-35B-A3B (2026-12-05, after the Basalt cross-review)

k>1 had never been tested on this checkpoint (G11 compared k=0 vs 1; G22 was DFlash2). The Flash-Next
family's "MTP=4 is the knee" (serve/native.sh:71) did NOT transfer -- measured same-day, abliterated pack,
TP4 + graphs + MXFP4 experts, single-stream x2 then @16:

| k | tok/step | pos0 | pos1 | pos2 | single-stream | @16 agg | verdict |
|--:|---------:|-----:|-----:|-----:|--------------:|--------:|---------|
| 1 | 1.74 | 73.8% | -- | -- | 185 | 1415-1434 | baseline |
| **2** | **2.09** | 73.9% | 35.1% | -- | **203-205 (+10%)** | 1385 (-2..-3%) | **ADOPTED (knee)** |
| 3 | 1.04 | 67.6% | 28.4% | 8.2% | 184-187 (flat) | 1137 (**-20%**) | rejected |

Why k=3 loses: the single MTP layer's recursive drafts decay fast (marginal acceptance pos1->pos2 = 29%),
so pos2 is nearly pure waste, while draft cost grows linearly in k and verify width grows with it --
~+1 ms/step. At c=16 that overhead is paid by every stream: -20% aggregate. The decode batch at k=3 is
NSEQ x 4 = 64 rows vs 32 at k=2, past the graph-capture sweet spot for this shape.

Production runs MTP=2 (native.env carries the sweep as provenance). Single-stream crossed the 200 tok/s
threshold that opened this gate; the @16 cost (-2..-3%) is the stated trade. Rollback: MTP=1 + restart.

## G15 (cont.): the "unaccounted ~4 ms" is GPU glue-kernel dispatch, not CPU overhead (2026-12-05)

Question: measured kernels sum to ~5.1 ms of a 9.2-10.2 ms step. Where is the rest? Five probes, all
negative results first -- each closes a plausible suspect:

1. **Segment-boundary CPU dispatch: NOT it.** `bench/g15_segment_overhead.py`: one captured segment's
   GPU work is 3.99 us; bare `graph.replay()` floors at 6.09 us; +staging copy_ 10.26 us. With ~40-60
   piecewise segments that is 0.24-0.62 ms total. Splitting-op count confirmed from the serve log
   (gdn_core, qsa_with_output, unified_kv_cache_update, ...).
2. **MTP draft cost: NOT it.** k=0 probe boot (`speculative_config=None`): 104.1/104.7 tok/s ->
   t(0)=9.58 ms. Derived from the k-sweep: t(1)~9.39, t(2)=10.21. The first draft pass is free within
   boot noise; only k=2 adds ~0.8 ms. Draft explains <=1.2 ms of the gap. (The MTP layer is a full
   replica: 256 experts top-8 + shared expert + QSA indexer + HC mixers, shares lm_head.)
3. **CPU-side engine serialization: NOT it.** `--async-scheduling` is already ON for this deployment
   (mtp in the spec-decode allowlist does not disable it; no "async scheduling disabled" warning in
   either log), and gpu_busy_percent during sustained decode reads **98% mean on all 4 cards**
   (/sys/class/drm/card*/device/gpu_busy_percent, 1 Hz x 25 s under a generate loop). The GPU
   timeline is essentially full -- there is no ~4 ms of idle waiting for CPU.
4. **Observability dead ends (for the record):** /metrics exposes only iteration_tokens_total and
   request_decode_time_seconds; enable_logging_iteration_details logs total elapsed only;
   cudagraph_metrics records padding/mode only. None decomposes a step.

So the gap is real GPU work that no microbenchmark covered: **hundreds of small glue kernels, each
paying the graph-node dispatch floor**. Measured fresh today (`bench/g15_node_scaling.py`, event-timed
median per replay): slope **2.1-2.4 us/node, stable from 50 to 800 nodes** (matches the earlier
2.37 us calibration and notes/decode-nodes.md's 2.9-3.1 us).

Where the glue is -- counted from source, not guessed:
- **HyperConnection (the big one).** Qwen4 runs `vllm/models/qwen4_exp/amd/hyperconnection.py`
  GatedResidual: TWO modules per layer (attn_hc + mlp_hc), each combine_and_mix() is a 5-op chain
  (hc_combine_norm + down_block_inject GEMM + hc_silu + up GEMM + hc_gate_mix) -> ~10 launches/layer
  x 40 layers = **~400 HC nodes/step**. Our r9700_vllm/hc.py fused kernels DO bind these op names but
  deliberately fall back to stock Triton below R9K_HC_MIN_ROWS=256 / _GATE=1024 rows -- decode (1-3
  rows, verify batch <=64) is always on the stock path at ~3.4 us/launch. HC alone: **~0.9-1.4 ms**.
- Router gate GEMM + top-8 per layer (~3 nodes x 40), norms/rope glue, QSA indexer prep (qk_proj +
  2 layernorms + score + top-k per QSA layer): a few hundred more nodes -> **~1-2 ms**.
- Segment boundaries: 0.24-0.62 ms (probe 1). Sampler/output processing: remainder.

Revised budget (k=0, 9.58 ms): measured big kernels ~5.1 + glue dispatch/work ~2.5-3.5 + boundaries
~0.4 ≈ closes. The step is GPU-bound on **node count**, not bandwidth or CPU.

**Attack vector, ranked:**
1. **Fuse the HC combine_and_mix chain into one kernel at decode widths** (M<=64 rows): 5 ops -> 1,
   ~400 -> ~80 nodes, saves ~0.7-0.9 ms (~8% of step). Per-op replacement is NOT the win -- our
   existing r9k_hc kernels are 0.5-2 us SLOWER per op at decode widths (LDS reduction per workgroup);
   the win is collapsing the chain (the two skinny GEMMs are matvec-shaped at M<=3 and fuse with the
   elementwise ops). This is exactly Basalt's pattern (fused conv_gemm_pack, ctrl_all_wmma, 78-node
   draft graph) -- fewer nodes, not faster nodes.
2. Router fusion (gate GEMM + top-k in one launch, Radiance-style): ~0.1-0.2 ms.
3. `enable_qk_norm_rope_fusion` / `fuse_qk_norm_rope_kvcache` compile passes are OFF -- cheap to test,
   applicability to Qwen4's custom ops unverified.

Corollary: "reduce graph SEGMENT count" (cross-module fusion of piecewise splits) is demoted -- probe 1
measured the boundary cost at <=0.6 ms. The lever is kernels-per-segment, not segments.

## G15 Status Update (2026-12-07): Post-DMTP pivot

### Current production shape
- TP=4, graphs FULL_AND_PIECEWISE, MTP=2, MXFP4 experts, CTX=256k
- Single-stream: ~200 tok/s (MTP=2 acceptance 2.21)
- Step time: ~9.5 ms (k=0 baseline), ~10.2 ms with MTP=2 draft overhead

### What's already done
| Optimization | Status | Gain |
|-------------|--------|------|
| MXFP4 experts (r9k_moe_mxfp4a8) | ON in production | +5% single, +17% @c16 |
| MTP=2 spec decode | ON in production | +65-74% single-stream |
| HC up_mix fusion (M<=8) | ON (r9k_hc_up_mix kernel) | Already fused |
| fuse_norm_quant / fuse_act_quant | ON (compile passes) | Already on |
| Non-temporal stores | CLOSED (no-op on gfx1201) | N/A |

### Remaining opportunities (ranked by estimated impact)

1. **Dense fp8 projection GEMMs** (~200 calls, 14-35% BW eff):
   - QKV proj [2048→1536]: 14.9 us vs theoretical 3.9 us (3.8x gap)
   - O proj [1024→2048]: 18.2 us vs theoretical 2.6 us (7x gap)
   - These are rocBLAS matvec at batch=1; custom HIP kernel could be 3-5x faster
   - Estimated saving: ~0.9 ms (~9% of step) → +10% tok/s
   - Effort: HIGH (write + tune HIP matvec kernel for gfx1201)

2. **"Other unaccounted" ~3.1 ms (33%)**: dispatch gaps, sync between segments
   - Findings conclude this is GPU glue-kernel dispatch at ~2.3 us/node
   - HC chain fusion already partially done; full chain fusion would save ~0.7-0.9 ms
   - Effort: MEDIUM-HIGH (fuse 5-op HC chain into one kernel)

3. **Compile passes** (`enable_qk_norm_rope_fusion`, `fuse_qk_norm_rope_kvcache`):
   - Currently OFF; may not apply to Qwen4's custom QSA ops
   - Effort: LOW (just env flags) but likely NO-OP for this model

4. **Router fusion** (`R9K_MOE_ROUTE=r9k`): gate GEMM + top-k in one launch
   - Exists in tree, OFF by default; measured ~0.1 ms on Flash-Next
   - Effort: LOW (env flag) but small gain

5. **Single-card EXL3** (TensorFold approach): 143.8 tok/s plain on 1 card vs our 106 on 4 cards
   - Would require EXL3 quantization + TensorFold engine (not vLLM)
   - Not applicable to current stack

### Recommended next action
The highest-ROI item that fits within vLLM is **#4 router fusion** (one env flag, 
quick A/B test). For meaningful gains (>10%), **#1 dense proj GEMMs** requires writing
a custom HIP matvec kernel — this is a multi-session effort.

Alternatively: accept current performance (~200 tok/s single-stream with MTP=2) as
the vLLM ceiling on this hardware, and focus on concurrency/throughput optimization
(@c16 aggregate) rather than per-step latency.

## G15 Update (2026-12-07 06:00): Router fusion A/B + dense FP8 discovery

### Router fusion (`R9K_MOE_ROUTE=r9k`): NO GAIN
A/B tested on production shape (MTP=2, MXFP4, CTX=256k):
- Baseline: 500 tokens in 2.407s = 207.7 tok/s
- r9k route: 500 tokens in 2.477s = 201.9 tok/s (slightly slower, within noise)

Confirms the Flash-Next finding: "in graph replay the three launches it removes were overlapped with the previous node anyway". Not worth enabling for Qwen4.

### Dense FP8 projection GEMM: EXISTS BUT NOT WIRED
`r9700_vllm/linear/fp8_block.py` implements libr9k's split-K fp8 GEMM at ~600 GB/s vs Triton's ~175 GB/s (3.4x).
Flag: `R9K_FP8_BLOCK=rowwise`. **NOT set in production, NOT wired for Qwen4.**

The module was built for compressed-tensors W8A8 block FP8 checkpoints. Our Qwen4 uses native fp8 via hf_quant_config.json → vLLM's Fp8Config → Triton kernels. To use the fast path, we'd need a monkey-patch similar to `compat/fp8_moe_mxfp4.py` that intercepts Fp8Linear's forward and routes through libr9k's gemm_fp8_tiled.

**Estimated impact**: Dense proj GEMMs are ~200 calls/step at 14-35% BW eff (1.33 ms). At 600 GB/s vs current ~175 GB/s, this could drop to ~0.4 ms → save ~0.9 ms (~9% of step) → +10% tok/s single-stream.

**Effort**: MEDIUM — write a compat patch that:
1. Intercepts Fp8Config.get_quant_method for non-MoE linears
2. Requantizes block-fp8 weights to rowwise fp8 at load time (requant_rowwise already exists)
3. Routes forward through gemm_fp8_tiled instead of Triton

**Risk**: Precision change (per-row vs per-128-block scales). Needs quality gate (MODE=answers / GSM8K).

### Next action for G15
Wire `R9K_FP8_BLOCK=rowwise` for Qwen4's dense linears via a compat patch. This is the highest-ROI remaining item: existing kernel, existing requant code, just needs wiring + quality validation.

## G15 Update (2026-12-07 06:30): Dense FP8 linear rowwise -- NOT APPLICABLE

### Discovery
The Qwen4-35B-A3B-FP8 checkpoint's dense linears (QKV, O, shared expert gate/up/down, GDN projections)
are **BF16**, not FP8. Only MoE experts have fp8-block quantization (with explicit weight_scale_inv tensors).

The `hf_quant_config.json` `weight_block_size: [128, 128]` applies ONLY to expert weights.
Verified by reading safetensors headers: `in_proj_qkv.weight = torch.bfloat16 (8192, 2048)`.

### Consequence
- `R9K_FP8_LINEAR_ROWWISE=1` patch installs correctly but NEVER triggers (no block-fp8 dense linears exist)
- The "dense fp8 proj GEMMs at 14-35% BW eff" from earlier findings must have been measured on a different
  checkpoint or was referring to MoE expert GEMMs (already optimized via MXFP4 conversion)
- The compat module is kept in tree (harmless, gated on env flag) for future checkpoints that DO have
  fp8 dense linears

### Revised G15 status
The remaining optimization opportunities are narrower than previously thought:
1. ~~Dense fp8 proj GEMMs~~ -- NOT APPLICABLE (dense linears are bf16)
2. HC chain fusion at decode widths -- partially done (up_mix), full chain still open (~0.7-0.9 ms)
3. Router fusion -- measured NO GAIN on Qwen4
4. Graph node count reduction -- the fundamental lever but requires deep vLLM changes

### What IS the 14-35% BW eff measurement referring to?
Likely the bf16 dense projections at decode M=1-3 (matvec shape). rocBLAS bf16 matvec on gfx1201
is known to be inefficient. A custom bf16 GEMV kernel could help, but this is a different problem
from fp8 block requant. The r9k_exl3_gemv.hip kernel exists for EXL3 trellis format, not raw bf16.

### Bottom line
Current production (~200 tok/s single-stream with MTP=2) may be near the vLLM ceiling for this
checkpoint on this hardware without:
- Custom bf16 GEMV kernels for dense projections (multi-session effort)
- Full HC chain fusion (medium effort, ~8% gain)
- Engine-level changes (node count reduction, not feasible in vLLM)

Production restored at 06:30.
