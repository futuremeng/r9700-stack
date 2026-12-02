# upstream watch: which vLLM changes would actually move this box, and the one that turned out to be a non-event

Checked 2026-12-02 against `vllm-project/vllm` on GitHub (API, unauthenticated: the core endpoints answered,
the search endpoint rate-limited once mid-pass -- the counts below that came from search are labelled). Our pin
is **0.32.0** (native wheel, `~/venv-r9700`); the newest release is **v0.34.0 (2026-11-16)**, which this box has
not evaluated (`notes/vllm-0.33.md` covers 0.33: two independent evaluations, "level, so not adopted").

**Labels** (same convention as [upstream-0.29-rocm10.md](upstream-0.29-rocm10.md)): **Verified** = read in the
source tree, or measured on this box. **Reported** = the number is in a PR body, measured on the same GPU family
but not on our model, not on our TP4 + 262k + MTP + plugin configuration. **Expected** = inferred, not run.

---

## 1. The question that started it: does #71131's MXFP4 padding cost us anything?

PR **#71131** `[ROCm][RDNA][MoE] Skip the 2880 -> 3072 MXFP4 padding for the Triton MoE on RDNA` (open 2026-12-01)
complains that on ROCm `mxfp4_round_up_hidden_size_and_intermediate_size` aligns the model's `hidden_size` and
`moe_intermediate_size` up to 256 -- the CDNA4 (gfx950) MX-scale swizzle's alignment -- for backends that never
needed it. For gpt-oss that is 2880 -> 3072: about **7 %** of both MoE GEMMs spent on zero padding, plus 1.25 GiB.

Our geometry makes the *mechanism* worse than theirs, which is why it was worth checking rather than assuming:

| | hidden | moe_intermediate | shared_expert_intermediate |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next (`config.json`, `text_config`) | 2560 | **640** | **640** |
| the 256 rule | 2560 (no change) | **768 (+20 %)** | 768 (+20 %) |

**Answer: we pay nothing, and that is verified twice.**

1. **Call chain (Verified, `~/venv-r9700/.../vllm`, 0.32.0).** `r9700_vllm/quant/ct.py:69`
   `R9kMxfp4MoEMethod(CompressedTensorsW4A4Mxfp4MoEMethod)` -- we swap the *experts class*
   (`R9700Mxfp4Experts`, ct.py:75) and repack in place, but we do **not** override `maybe_roundup_sizes`, so the
   inherited one runs. Its parent sets `self.mxfp4_backend = Mxfp4MoeBackend.MARLIN`
   (`compressed_tensors_moe/compressed_tensors_moe_w4a4_mxfp4.py:56`) and the MARLIN branch of
   `fused_moe/oracle/mxfp4.py:844-850` aligns intermediate to **128** and hidden to 256:
   `round_up(640, 128) = 640`, `round_up(2560, 256) = 2560`. The 256-on-both behaviour the PR objects to lives in
   `oracle/mxfp4.py:859-884`, the `elif current_platform.is_rocm():` branch -- reachable through the ROCm-native
   MoE backends (AITER / TRITON_UNFUSED), which we never select.
2. **The checkpoint itself (Verified).** Scanned all 25 shards of `~/models/Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ`:
   **2226 tensors, 0 with a 768 dimension.** The MoE tensors carry the model's own geometry --
   `mlp.gate_up_proj_packed (512, 1280, 1280)`, `mlp.gate_up_proj_scale (512, 1280, 80)`,
   `mlp.down_proj_packed (512, 2560, 320)`, `mlp.down_proj_scale (512, 2560, 20)`,
   `mlp.shared_expert.weight_packed (640, 1280)`.

**Why it stays on the list anyway: it is a guardrail, not a saving.** If we ever let `moe_backend` /
`VLLM_ROCM_USE_AITER` pick a ROCm-native MXFP4 MoE backend for this checkpoint (the AITER-on-RDNA4 experiments
#71101 / #71103 / #52869 are pushing upstream toward), the 256 rule would apply to us *before* #71131 lands:

| what | today | with the 256 rule |
|---|---:|---:|
| expert + shared-expert weight bytes (48 layers) | 59.88 GB | **71.86 GB (+11.98 GB, +3.0 GB a rank at TP4)** |
| MoE GEMM work (the 640 dim on both sides of the pair) | 2.65 ms a step | **+20 % = +0.53 ms a step** |
| share of the decode step (16.4 ms, `notes/decode-step.md:12-23`) | 16.2 % of kernel time | **+3.2 % of the step (+4.6 % of kernel time)** |

So: **#71131 = 0 % today, ~3.2 % of decode plus ~12 GB if we ever switch MoE backends.** The second number is the
reason to keep watching it, and it is also a warning to write into any future AITER trial: on this model, a stock
RDNA MoE path is 20 % worse *before* anyone tunes a kernel.

---

## 2. The denominator for every future comparison (our own numbers, not theirs)

`notes/decode-step.md:10-23` (v0.3.0 graph profile, `~/tprof-v030-decode`, `~/dec-attr-v030-all.txt`; TP4,
MTP-3, 210 W, the test box): **1,766 kernels in a step, 11.4 ms of kernel time, 16.4 ms step.**

| ms/step | launches | implementation |
|---:|---:|---|
| 3.48 | 194 | hyper-connection bf16 GEMMs -- ours (`r9k_router_gemm`, `r9k_hc_up_mix`) |
| 2.65 | 192 | routed MoE gate_up + down -- ours (`r9k_moe_mxfp4a8`), near HBM bandwidth for the experts touched |
| 1.90 | 192 | dense fp8 block linears -- ours (`r9k_quant_group128_fp8`, `r9k_gemm_fp8_block`) |
| 1.25 | 98 | 4-rank two-shot all-reduce -- ours (12.8 us each; `disable_custom_all_reduce=True` in the engine config) |
| 1.40 | 384 | MoE glue (topk 0.43, align+sort 0.30, quant 0.12, silu+quant 0.14, sum 0.19, copy+add 0.22) |
| 0.82 | 192 | shared expert (4 launches a layer, aux stream) |
| 0.75 | 72 | GDN spec-verify core + conv update |
| 0.29 | 95 | `hc_combine_norm` (stock Triton) |

Attention does not appear in the top families of a 262k single-stream decode step. MoE, FP8 GEMM, all-reduce and
attention are all private implementations. Those two facts are why most upstream kernel PRs convert to about
nothing here, and they are the first thing to re-check after any engine upgrade.

---

## 3. What to re-check when each of these merges

| PR | state 2026-12-02 | their claim (Reported) | ours (Verified where marked) | verdict |
|---|---|---|---|---|
| **#61848** `[ROCm][Distributed] custom all-reduce on RDNA4 over PCIe P2P` (umarkovi-amd, opened 2026-10-15) | open, updated 12-01 | TPOT -14.9 % (70B-FP8 TP8 c=1), -8.1 % (30B TP4), -4.0 % (14B TP2), **vs RCCL** | our AR family is 1.25 ms a step (7.6 % of the step); we are not on RCCL: `kernels/r9k_ar.hip` / `r9k_ar_wht.hip`, and `notes/independence.md:35-36` measured 2-rank exact 118.6 vs 99.3 tok/s (+19.4 %), compressed prefill 4418 vs 3344 (+32 %) | **already banked**; the value of the PR is the two correctness pieces (page-aligned uncached IPC buffers; an optional release/acquire start barrier for zero-copy over non-coherent PCIe -- same root cause as #57059 on MI100), not the speed |
| **#71102** `[ROCm][RDNA4] decouple RDNA4 GDN decode from CDNA fused_reshape_causal_conv1d` | open, opened 12-01 | kernel 0.1069 -> 0.0307 ms (3.48x), E2E -16.1 % -> +1.29 %, Qwen3.5-9B on R9700 | our whole GDN family (core + conv update) is 0.75 ms a step = 4.6 % of the step; `notes/kernel-inventory.md:23` records that **MTP batches take the Triton path anyway**, so this is the path we are on | worth 1-2 % at most, possibly 0. Note the -16.1 % is *undoing a regression*, not a gain on a tuned path |
| **#71103** `[ROCm][RDNA4] per-tensor FP8 AITER Triton + shape/M hybrid dispatch` | open, opened 12-01 | 581.61 -> 596.12 tok/s (+2.49 %), Online-FP8 Qwen3.5-9B | we run `VLLM_ROCM_USE_AITER=0` (`serve/native-flashnext.sh:180`); the dense fp8 linears are our two kernels (1.90 ms) | 0 unless AITER is switched on; #71101 shows RDNA4 AITER still needs guards |
| **#71104** `[ROCm][RDNA4] skip wvSplitK on small Infinity-Cache-resident matrices` | open, opened 12-01 | `F.linear` 25.7 us vs `wvSplitK` 56.9 us (2.2x) for <=32 MiB bf16 weights, i.e. inside the 64 MiB Infinity Cache | not our call path (`rocm_unquantized_gemm_impl`), but it names a roofline for our largest family (bf16 hc GEMMs, 3.48 ms, 194 launches) | a tuning target, not a patch to take |
| **#67445** `[ROCm][RDNA] ROCM_RDNA_ATTN: gfx1150..gfx1153 + RDNA4 tables` (17 comments) | open since 2026-11-13 | gfx1201 decode 1.81x vs TRITON_ATTN, 77 % of roofline; prefill 68 % | our attention is private and already ahead of TRITON_ATTN (`notes/kernel-inventory.md:22`); attention is not in the decode top families | a yardstick for where headroom would be *if* attention ever became the wall |
| **#71131** MXFP4 padding | open, opened 12-01 | 7 % of both MoE GEMMs, 1.25 GiB (gpt-oss) | **0 for us** (section 1) | guardrail: 20 % and 12 GB if we ever take a RDNA stock MoE path |
| **#69878** `[ROCm][Qwen4Exp] load the AttnFP8-PLEFP8 checkpoint with MTP` | open | -- | our equivalent is `R9K_QSA_KVF8=1`, measured on this box 2026-11-03 with two paired fresh instances (`notes/kv-fp8-qsa.md`): pool 540,202 -> 1,021,931 tokens, 262,144-token concurrency 2.06x -> 3.90x, GSM8K no-think 800 @8 95.6 -> 96.0 %, HumanEval 96.95 -> 98.17 % (McNemar b=2 c=0 p=0.50), needle intact cold and warm to 250,078-token prompts, prefill flat to +-0.5 % to 77,811 tokens; price 1.5-4 % of aggregate decode and MTP acceptance 2.61 -> 2.55 | already ours; when upstream lands it, delete the plugin reader (`r9700_vllm/...qsa_kvfp8.py`) rather than keeping two |
| **#59958** (in 0.34.0) `--engram-config '{"disk_offload": true}'` | released 11-16 | 27 GiB less on DGX Spark | we already pin the PLE/Engram table per rank and load it late: `r9700 hostmem: (80000384, 130) torch.uint8 ... 9.69 GiB ... registering LATER (R9K_PLE_PIN_LATE=1)` and `PLE int6 table 80000384 rows x 130 B = 9.7 GiB pinned host (UVA) per rank` (engine log `~/logs/vllm-restart-1522.log:139-146`), 38.8 GiB of the box's 93 GiB | 0 new gain; upstream turns our practice into a flag |
| **#56492** (0.34.0) KV sized from memory actually free after graph capture | released | -- | at 8 x 30k our pool used **11.7 %** and the wall was the prefill pipe (`notes/context-256k.md`: a 3.3 s step per 30k prefill at 9,097 tok/s) | capacity, not throughput, for the workloads this box actually runs |
| **#63231 / #67344** (0.34.0) default `--block-size` 16 -> 64; #67344 prefers 16-token KV blocks | released / merged | -- | our fp8-QSA recipe's note records an attention block size of **880 instead of 448** with the pool going 540,202 -> 1,021,931 tokens (`serve/native-flashnext.sh:255-266`) | must be re-measured on any 0.34 evaluation, or the note becomes a false claim |
| **#63761 / #62111** (0.34.0) long-context int32 overflow; multi-layer MTP | released | -- | we serve prompts to 250,078 tokens and have never seen the fault | insurance, not speed |
| **#60418** (0.34.0) TRITON_ATTN default on RDNA3/4 | released | -- | not our path (private attention) | changes the default, so it changes what the *drafter's* attention resolves to -- check in the 0.34 trial |
| **#65619** (0.34.0) shared QSA top-k buffer | released | -- | topk in our glue is 0.43 ms a step; our QSA is private | upper bound 2.6 % of the step, ours may already be better |
| **#69266 / #70211** QSA FP8 MFMA / Triton QSA indexer tuning | open | -- | both target `gfx942` / `gfx950` (CDNA) only | nothing for `gfx1201`: QSA on RDNA4 remains unmaintained upstream, i.e. ours |
| **#52905 / #52611 / #69373** causal-conv correctness family | open | -- | `notes/bug-causal-conv1d-oob.md` is our fault in stock Triton's prefill conv (faulted at KV 99.8 %, and the box stayed dead 1 h 48 m) | none of the three is our fault; re-run our repro against #69373's per-layer kernel selection before believing any of them covers it |

Also watched: **#71026** (open, 2026-12-01) `[Bug]: Qwen3.8-27B (qwen3_5, hybrid GDN) greedy decode emits
constant repeated garbage` -- same model family, upstream, open.

---

## 4. The size of the prize, stated as arithmetic

Summing the transferable items above gives **0-2 % of the decode step**, one unresolved item worth **3.2 % plus
~12 GB** (and today it is resolved at zero: section 1), and a set of correctness/insurance items whose value is
not in tok/s.

Beside that, what our own kernel work has already moved on this box (`notes/decode-step.md:82,196`): step
**16.42 -> 15.01 ms (-8.6 %)**, single-stream **199 -> 217 tok/s (+9 %)**, then **15.0 -> 14.4 ms** and
**219 -> 225-228 tok/s**. The remaining gap to the competing engine's 12.1 ms step is 2.3-2.9 ms, and
`notes/decode-step.md:110` names the two things that hold it: the all-reduce (98 x 12.8 us) and the ~1,700-kernel
serial chain. Neither is something an upstream PR hands us.

## 5. Standing rule for this file

A number taken from a PR body is labelled **Reported** and is not comparable to ours unless it is (a) on
`gfx1201`, (b) on this model or a note says why the geometry matches, and (c) at our protocol (TP4, 262k, MTP=2,
plugin kernels, our `probe32` / `bench.py` shapes). Converting someone else's percentage into ours means
multiplying it by the family's share of *our* step -- the table in section 2 is the denominator, and it has to be
re-measured after any engine upgrade rather than reused.

## 6. Release audits are executable now: `tools/vllm-compat-probe.py`

Section 2's denominator needs re-measuring after an upgrade; the question *before* that is whether our plugin still
attaches at all. Until 2026-12-02 that was answered by hand-reading a commit diff (`notes/vllm-0.33.md`). It is now
a command, run twice -- once under the pin we ship, once under the release under test -- with the cards hidden so
the answer costs nothing and touches nothing:

    ~/venv-r9700/bin/python3 tools/vllm-compat-probe.py --apply --jobs 3
    ~/venv-034/bin/python3    tools/vllm-compat-probe.py --apply --jobs 3

The 0.34.0+rocm100 pass and what it found (one patch whose target no longer exists, one missing new hard
dependency, 98/98 other requirements already satisfied, and the actual cost sitting in the ROCm-10 Python stack
rather than in our code): **`notes/upstream-0.34-audit.md`**.
