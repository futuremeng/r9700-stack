# Qwen4-35B-A3B bring-up ledger (2026-12-04)

Goal: serve `Qwen/Qwen4-35B-A3B` on this 4x R9700 box, on the pinned engine (native venv vllm 0.32.0+rocm723,
image v0.33.0), engine upgrade deferred. Phase 1 route: **4 cards, FP8 pack, TP4, composed checkpoint dir**.

## The route decision, and what killed the alternative

The first plan was 2 cards Flash-Next + 2 cards Qwen4Moe. It is dead, and the number that killed it is this box's:

* 2-card Flash-Next was measured collapsing 62 -> 9.5 tok/s (notes/native-4xr9700.md), and the repo's own 2-card
  Flash-Next recipe needs ~135 GiB of host memory against this box's **93.8 GiB**. A second engine on cards 2/3
  would have to pin its own PLE table host-side on top of that; the arithmetic (below) does not reach zero, it
  goes past the machine.
* Cards 0 and 1 sit on **different** PCIe switches (00:01.1 vs 00:03.1), so even the TP2 families never shared a
  switch on this box; nothing about the two-engine picture was free.

What survives of the planning is what Phase 1 does instead: one engine, four cards, the FP8 pack, and a bridge
at the checkpoint-dir level rather than an engine upgrade.

## Model facts (verified against the published configs, 2026-12-04)

Source: the HF model cards and `config.json` of the main package, the RadixArk NVFP4 package and the FP8 package.

| Field | Value |
|---|---|
| `architectures` | `["Qwen4MoeForConditionalGeneration"]` |
| `model_type` | `qwen4_moe` (and `qwen4_moe_text` / `qwen4_moe_vision` one level down -- the rewrite has to reach every nesting level, and `tools/qwen4moe-shim.py` does) |
| config field names | `indexer_compress_ratio` (not `compress_ratio`), `ngram_vocab_size_base` + `make_ngram_vocab_size_divisible_by` (there is no `ngram_vocab_size`), `indexer_n_heads: 4` (the 16 in the QSA row is `num_attention_heads`, not the indexer's) |
| tokenizer / processor | **carry `auto_map`** even though `config.json` does not: `tokenizer_config.json` → `tokenization_qwen4.Qwen4Tokenizer`, `processor_config.json`/`preprocessor_config.json` → `processing_qwen4.Qwen4VLProcessor`. The pack also ships `tokenizer-compat/` (`tokenizer.json`/`vocab.json`/`merges.txt` + a `tokenizer_config.json` with `tokenizer_class: TokenizersBackend` and no `auto_map`) -- the no-remote-code fallback. "Neither pack carries an auto_map, so no remote code is needed" is true of the MODEL config only |
| hidden / layers | 2048 / 40 (3x GDN + 1x QSA period) |
| QSA | head_dim **256**, 16 Q / 2 KV heads -- NOT an unknown: the sibling pack this box serves every day declares `head_dim: 256` (24 Q / 2 KV) and `r9700_vllm/attn/qsa.py` asserts `hd == 256`. The 128 that appears elsewhere in this file is GDN's head size |
| GDN | 32 V / 16 QK heads, head 128 -> TP must divide 16: 1, 2, 4, 8 |
| MoE | 256 routed experts, top-8 + 1 shared, inter 512 |
| PLE | **active**: `ple_layer_ids: [2]`, n-gram table 10M x 2048, `ngram_size: 3` |
| MTP | 1 layer |
| vision | 1152-dim tower, `deepstack_visual_indexes: []` -- no deepstack |
| context | 1,048,576 (`max_position_embeddings`) |

**This is the Qwen4Exp architecture tree, renamed at publication.** The evidence is module-level, not vibes: the
published packages' state-dict names (`attn_hyper_connection.{block_inject_weight,input_mix_weight_down,up}`,
`hyper_connection_mixer.input_mix_weight_{down,up}`, `ple.{conv1d,key_proj,value_proj,ple_embedding.ngram_embedding}`,
`self_attn.indexer.index_qk_proj`, `mlp.experts/gate/shared_expert`, `mtp.*`) match word for word what the
plugin's `r9700_vllm/models/qwen4_exp.py` tree binds, and the config fields it reads (`ple_layer_ids`, `ngram_size`,
`compress_ratio`, `hc_count`, `indexer_n_heads`) are the same names. Neither package ships an `auto_map`, so no
remote code is needed -- which is what makes the dir-level bridge possible at all.

## Packages

| Pack | quant | PLE n-gram | Notes |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | `fp8`, block [128, 128] | **in `modules_to_convert` -> fp8** | ~57 GiB. dense/hc/attn/vision/mtp in `not_convert`. Scale names `*.weight_scale_inv` -- the plugin's compat already renames these |
| RadixArk NVFP4 | modelopt MIXED_PRECISION | FP8 (`config_groups.group_1` points at the embedding) | experts NVFP4 group 16; the rest unquantized. Stock modelopt against an fp8 *embedding* target is unverified |
| GGUF / MLX / W8A8-amd | -- | -- | side roads, not this stack |

**FP8 is the Phase 1 pack.** Both quantized packs keep the PLE table fp8, so the PLE-fp8 loading path (gate G2)
is shared work either way; NVFP4 stays the later variant if the KV pool needs the room.

## 4-card arithmetic (marked by source)

* Weights 57 GiB / 4 = **14.3 GiB resident a card** -- fits with ~16 GiB a card left for KV+activations at util 0.96. (Arithmetic.)
* PLE fp8: **19.08 GiB total, host-pinned** (TP-sharded: **4.77 GiB a rank**). Measured, not estimated: the shards carry 128 x `shard_N.weight` of `[1,250,028 x 128]` in `F8_E4M3` (+ one BF16 `weight_scale` scalar) = 20,480,458,752 elements at 1 B. The shipped row count is **10,000,224**; vLLM pads by `make_ngram_vocab_size_divisible_by=512` to **10,000,384**, i.e. 160 rows the checkpoint does not have -- which is what the `padding_size` argument is for, and worth watching at load. (The 20.5 GiB this line carried was arithmetic on a rounded 10M; both readings were under it.)
* Host memory, the formula this box measured on Flash-Next (`38.7 PLE-int6 + TP x OFFLOAD_GB + TP x 4.3 + page cache`,
  notes/native-4xr9700.md): swapping the PLE term for the fp8 one gives **20.5 + 4 x OFFLOAD_GB + 17.2 + cache ~= 38 GiB
  at OFFLOAD_GB=0** against 93.8. The swap is arithmetic; the 4 x 4.3 term riding unchanged onto this checkpoint is UNMEASURED.
* KV: fp8 KV cache ~= **10.2 KB/token (ESTIMATE -- verify against the boot log's pool line)** -> a 1M-token single
  request ~= 10.5 GiB. The 256k-profile pool lands around 5-6M tokens (ESTIMATE; the boot log decides).
* 1M is one request at a time: NSEQ=1, graphs off, images off (the encoder-cache budget follows the window -- on
  the sibling checkpoint a 1,046,529-token budget killed a worker at init). "The pool is bigger at 1M" is a 256k
  effect (sizing bounded by NBT), not a 1m one. **Corrected 2026-12-04:** the reason this file carried for the
  graphs guard -- "the PLE piecewise-replay fix vllm#62675 is NOT in the pinned wheel" -- is **false**. The
  installed wheel has it: `vllm/models/qwen4_exp/amd/model_state.py` sizes and refreshes `ngram_context` and
  `ple_query_start_loc` to `input_batch.num_reqs_after_padding`, the post-fix form (merged upstream 2026-11-08,
  and `bench/ple_history_gate.py` finds no history dependence at runtime). Graphs at 1m is therefore an unmeasured
  experiment, not a blocked one; the guard stays only because nobody has booted it.

## Engine gates, in the order to fail them

The bridge: `tools/qwen4moe-shim.py` composes a checkpoint dir of relative symlinks whose `config.json` is
rewritten to name the STOCK architecture (`Qwen4Moe* -> Qwen4Exp*`, `model_type: qwen4_moe -> qwen4_exp`) and
writes `.r9700-qwen4moe.json` as the provenance sidecar the launcher detects the family from -- because the
compose step rewrites exactly the strings a config grep would look for. This is the checkpoint-compat-layer
trick the EXL3 route already uses (`serve/ds41-exl3.sh` composes its dir the same way); the engine stays 0.32.

| Gate | What decides it | If it fails |
|---|---|---|
| G1 arch wiring | **PASSED 2026-12-04.** `--load-format dummy` boot of the composed dir reached the KV-profile line and served `/v1/models` -> `['Qwen4-35B-A3B']`, one name, no alias. `Model loading took 11.4 GiB / 34.4 s` a worker; `Available KV cache memory: 16.97 GiB` -> `GPU KV cache size: 1,982,099 tokens`, 60.49x at 32k. The plugin attached through the stock class names exactly as planned (`models:Qwen4ExpForConditionalGeneration,Qwen4ExpForCausalLM,Qwen4ExpMTP,...`) | -- |
| G2 PLE fp8 loader | **PASSED 2026-12-04 (third boot).** (a) The embedding: `Initialized AMD PLE embedding ...ngram_embedding: quantization_method=Qwen4ExpPLEFp8EmbeddingMethod, weight_dtype=torch.float8_e4m3fn, weight_device=cpu, pinned=True` on all four ranks, under `EngramConfig(cpu_offload=True)` (vLLM's own default, no flag passed); the int6 hook stood aside as designed. (b) The MoE took two tries to stop being our fault: first the plugin's unconditional scale rename, then the *other* half of the same mistake -- re-quating the MTP experts to MXFP4 handed a stock-Fp8 draft MoE parameters it does not have (`mtp.layers.40.mlp.experts has no parameter 'w2_weight_packed'`). Both are per-checkpoint predicates now (`r9700_vllm/utils/scales.py`), and the clean boot says: `Model loading took 11.43 GiB / 43.2 s` a worker, `Available KV cache memory: 16.82 GiB` -> `GPU KV cache size: 1,965,351 tokens` | -- |
| G3 QSA head_dim | effectively already passed by production: the sibling checkpoint this box serves is `head_dim 256` and the kernel asserts 256, so the number is not new. Still to check on THIS checkpoint: the 16 Q / 2 KV split (sibling: 24 / 2) and `indexer_n_heads 4` | `R9K_QSA=stock` and keep the plugin for the rest |
| G4 PLE piecewise-replay padding / graphs vs eager | **MEASURED 2026-12-04 at 256k: graphs win, and the PLE shape did not bite there.** Both arms booted: eager `GPU KV cache size: 2,700,483 tokens`, graphs `2,428,333` (graph pool 1.56 GiB a card, actual vs 1.79 estimated). Same `bench/probe32.sh` wave: **@16 graphs 1,243-1,251 tok/s aggregate / 80.3-81.2 a stream; @16 eager 329-330 / 21.4 -- 3.8x.** @32 with NSEQ=16 (so queued) 1,259-1,261. Graphs boot slower: load 41.6 -> 55.0 s; wall 09:35:22->09:38:28 eager vs 09:45:0x->09:49:27 graphs. Host goes 56 -> 75.5 GiB used with graphs (per-rank RSS 16.7 GiB x 4, and the PLE pinned table is mapped in every rank so RSS double-counts; the unique delta is ~19 GiB) -- the tightest this box has read, 18.3 avail. `ple_layer_ids: [2]` is ACTIVE here (unlike the sibling's `None`), i.e. exactly the shape vllm#62675 covers -- and the wheel HAS that fix, which `bench/ple_history_gate.py` confirms at runtime (no history dependence). Retrieval at 106,094 tokens came back correct under graphs; that is not proof for 1m | family default is now `CTX=256k` with graphs ON; `CTX=1m` keeps `EAGER=1` (never booted at that depth -- NOT because of a missing patch) |
| G11 greedy reproducibility | **PARTLY FIXED by turning the drafter off; residual open.** With MTP=1: 13/48 answers move between identical sequential runs, `max_tokens=1` repeats spread first-token logprobs by up to **0.43 nats**, and at depth 192 **14/16 streams differ with median first-differing token = 2** -- the first draft/verify step. Boot **MTP=0**: `maxlogp=0.000000` at every depth, **0/16** streams differ at depth 64, **2/16** at 192, history gate **13/48 -> 4/48**. Not a length effect (identical at 13/61/205/781/1,549/6,157 tokens; only 3,085 moved; no relation to `ptok % 64/128/256`). The residual is MoE routing: with `ROUTED=1`, one probe repeated 6x returned **two distinct expert routings** (shape `(tokens, 40 layers, top-8)`) and exactly **two** first-token logprob values, while the other five probes were 1/1 on both -- **top-k flipping at near-ties** | residual: does the flip come from exact ties (unstable tie-break) or from router logits that are themselves not repeatable? Needs `ROUTED=1` capture at N>=16 probes and a look at whether the two routings differ in one slot only |
| G13 `reasoning_effort` semantics | **MEASURED 2026-12-04 on production.** Per-request `chat_template_kwargs {"reasoning_effort": ...}` IS honored through the `tokenizer-compat/` template: `low` = 3 reasoning tokens on a one-line arithmetic ask, `high` = 11, `xhigh` runs to the output cap; anything else is rejected with "Supported efforts are xhigh, high, low and off". But **`off` is not off**: 3/3 probes with `effort=off` came back with **empty `content`** and a reasoning span of 3 / 48 / 51 tokens, `finish_reason: stop` | front ends should send `low`, not `off`, until explained. Root cause unknown: template emitting an empty answer section, or the `qwen3` reasoning parser swallowing the answer as thinking. Needs a boot without `--reasoning-parser` to separate them |
| G14 KV bytes per token vs TP degree | **MEASURED from our own boots, and cross-checked against someone else's.** 16.19 GiB a rank / 2,903,905 pool tokens = **5,986 B/token/rank** (MTP=0 graphs; 6,690 with MTP=1). Theory for the 10 QSA layers at fp8: 10 x 2 KV heads x 256 x (K+V) = **10,240 B/token** with no duplication. Two KV heads across 4 ranks can put at most 1 head (5,120 B) on a rank, and we read 5,986 -> **KV is stored twice across the four ranks** (duplication factor 2; the ~0.9 KB remainder is GDN/recurrent state). sincoice's 2xR9700 TP=2 run lands the same arithmetic from the other side: 1,050,624 tokens x 10,240 B = **10.02 GiB** over 2 cards = 5.01 GiB a card, plus ~18.5 GiB a card of fp8 trunk+MTP = **23.5 against their reported 24.18 GiB a card** -- inside 0.7 GiB, which is what a drafter's rows, activations and graph pools would plausibly eat (their engine, not measured by us). The first draft of this row said 10.75 GiB because it mixed GB and GiB; `tests/test_plebudget.py` pins the arithmetic now | TP=2 removes the duplication. **WIRED 2026-12-04: `TP=2 DP=2`** (`DP` env -> `--data-parallel-size`; the local DP size defaults to the global one in 0.32.0, so no second flag). Should lift the pool from 2.90M to ~5.0M tokens with two independent schedulers, at the cost of streaming 18.5 instead of 9.25 GiB of experts per card per token -- and `--max-num-seqs` is PER engine, so DP=2 with NSEQ=16 is 32 slots box-wide. **What can kill this boot is host RAM, not VRAM**: the pinned n-gram table is 19.07 GiB and DP replicates it per replica unless shared; the engine shares one copy per node by default (`/dev/shm` has 47 GiB so 19.07 fits), but `ENGRAM_THP=1` cancels that sharing and the boot then wants **38.15 GiB against 23.45 available** -- `tools/plebudget-check.py` refuses that before the GPUs are taken. UNMEASURED -- needs a window. **UPDATE, same day: tried with graphs and it died -- OOM-killed during graph capture (see
"The TP2 x DP2 arm, tried and killed"). The arm is not dead, but graphs+DP is: retry `EAGER=1 ENGRAM_EADP=1 TP=2 DP=2`, and the
pre-flight now judges the per-rank pinned total rather than the shared promise |
| G15 MoE step cost on gfx1201 | **OPEN -- we have no local number.** sincoice rewrote a gfx1201 block-FP8 [128,128] MoE core for this exact quant scheme: **63.51 ms -> 12.50 ms a step (5.08x)**; davetha's engine reports 21.1 -> 4.2 ms on a different model. Ours: `probe32.sh @16` = 830 tok/s aggregate with 3B active parameters is about **5 TFLOP/s of useful work across four cards** -- a lot of headroom, but unquantified | measure our own grouped-GEMM / fused-MoE step cost before chasing anyone else's kernels |
| G21 speculative depth (MTP=2 vs MTP=1) | **MEASURED CLOSED 2026-12-04: depth 2 buys 0%.** Three arms one window, same shape/probe: @16 aggregate 1,238-1,262 (MTP=1) vs 1,228-1,247 (MTP=2) vs 835-841 (MTP=0); power 201 vs 217 vs 178 W; pool 2,428,333 vs 2,383,309 vs 2,902,889. Mechanism from the engine's own counters: accepted/draft 0.812 at depth 1, 1.242 at depth 2 with **position-0 80.7% / position-1 43.5%** (conditional 53.9%) -- the reused MTP block is ~half as good on its second pass, exactly as `speculative.py:1381` warns | depth 2 is not worth another boot. If long-context speculative work is wanted, the external evidence says change the drafter (Radiance's u2 head + exact top-8 rerank; DFlash2's 8-token block diffusion), not the depth |
| G20 AITER on RDNA4 (`AITER=1`) | **MEASURED CLOSED 2026-12-04: 0%.** Paired same-day boots, production shape: @16 835-846 vs 835-841 agg, @32 unchanged, power median 178 W both, KV pool and graph pool unchanged, `MODE=answers` identical (14/14, moved-and-wrong 0), depth curve prefill -1..-4% / decode in noise. Nothing visible attached: registration line byte-identical (md5 `430fb68b`), AR still PYNCCL + our `r9k_ar`/`ar4`, `[aiter] import` lines present in both boots. Consistent with our plugin owning this model's hot paths -- unproven until G15 | default stays off. Re-run when RDNA4 AITER kernels land (aiter#9015, #7558) or a pin brings the newer `amd-aiter` line |
| G19 GDN recurrent-state dtype | **CLOSED 2026-12-04 -- and our premise was wrong: this family already runs f32.** CPU-side probe on the pinned wheel: `Qwen4Exp*.get_mamba_state_dtype_from_config` returns `['torch.bfloat16', 'torch.float32']` with `mamba_ssm_cache_dtype="auto"`, and the same with `float32` passed -- so conv state is bf16, recurrent state **f32 by default**, and `--mamba-ssm-cache-dtype float32` is a no-op here (boots byte-identical: pool 2,902,889 and `Padding mamba page size by 0.76%`). The bf16 claim came from reading the generic `_mamba_state_dtype` calculator in the 0.34 audit, which is not the calculator this family uses. Measured anyway (three boots): MTP=0 history gate 3/48 vs 4/48, effect gate identical, @16 834-846 vs 835-841, power 181 vs 178 W; MTP=1 history gate 12/48 vs 13/48 | Nothing to change: this is **parity** with Radiance's `state-cache-dtype: f32`, not a gap. The G11/MTP drift is not a state-dtype problem -- the leading suspect stays MoE top-k near-ties (`ROUTED=1` returned two distinct routings for one probe), and G15 is the route |
| G22 a drafter that is **not** MTP (DFlash2) | **CLOSED, verdict: NOT a production candidate on this pin (2026-12-05).** S1 read the diffs (no window) -> S1b/S1c built the plugin halves -> S2 dummy boot (green) -> S3 real load (accepted 4.80 a verify step, throughput flat on eager) -> S5 graphs at the production shape (green, and -21% pool / 4-6% slower / 12-48 depth drift). Our pin already ships the drafter (`DFlash2DraftModel` -> `qwen3_dflash2`; `v1/worker/gpu/spec_decode/dflash2/speculator.py`, Triton) and production already runs the V2 runner + that speculator framework, so the wall is one allowlist: `model_executor/models/config.py:951` raises `NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers`. Behind it sits target-side HyperConnection aux-state capture (vllm#66787); the blocker map is vllm#56088 and the patches are public (vllm#56295, PixelML's 3 diffs + 8 KB overlay). Published DFlash2 acceptance on this family: **2.59-2.75 accepted tokens per verify step** vs our MTP=1 **0.812** | S1 read the diffs against this wheel (no window) -> S2 dummy boot with the drafter to find the next blocker -> S3 accepted-tokens-per-verify-step at c1/c16 -> S4 throughput plus the drift gates. `tests/test_dflash2_support.py` pins S0 and fails on purpose when upstream merges the fix |
| G18 NVFP4 KV on RDNA4 (the build) | **P1+P2 DONE 2026-12-04.** Contract `r9700_vllm/utils/nvfp4.py` + `tests/test_nvfp4_kv.py` (19/19); patch `r9700_vllm/compat/qsa_kvf4.py` + `tests/test_qsa_kvf4.py` (11/11, CPU-only) + a launcher guard that refuses `KVDTYPE=nvfp4` before the GPUs are taken. **Measured on the box (dummy weights, TP4/32k/eager/util 0.96): pool 2,509,549 (fp8) -> 3,742,105 (nvfp4) = +49.1%**, i.e. 7,620 -> 5,110 B/token/rank; the format accounts for 2,240 of the 2,510 observed and the remainder is left unexplained. **Both predictions falsified**: the attention block is 1056 for *both* dtypes (the 448/896/1792 page-doubling model was Flash-Next's), and the gain is 1.491x rather than 1.60x/1.78x because the GDN state and the bf16 indexer caches do not shrink. Engine init completed with the real shapes (15.86 s), all four ranks logged the patch | P3 writer in `amd/ops/qsa_prepare.py:_to_dst_dtype` (uint8 dst, per-16 amax -> e4m3, e2m1 RTNE, `evens | (odds << 4)`); P4 reader `r9k_qsa_attn_f4` in `kernels/r9k_qsa.hip`; P5 the bf16/fp8/nvfp4 effect ladder. Real weights are refused until then (`R9K_KVF4_FORCE=1` is the escape). Extrapolated production pool ~4.33M tokens -- an extrapolation, to be re-measured with real weights | **Addendum 2026-12-05 (changes the shape of the work): upstream merged a Triton NVFP4 QSA writer (`qwen4_exp/nvidia/ops/qsa_nvfp4.py`, from #71659) -- our P1 contract matched it bit-for-bit and P3 is now a port, not a design. And main's AMD QSA now carries fp8 plus **Octave** 3-4 bit KV with RDNA4 HIP kernels at 196/216/248 B per K+V token vs our 288 B at 4.5 b/value. P4 (the reader) is still ours: upstream's reader is FlashInfer PrimTS, NVIDIA-only.**
| G17 KV precision vs the training recipe | **CLAIM VERIFIED 2026-12-04**: this checkpoint is **QAT'd for a native NVFP4 KV cache** (vLLM recipe page for this repo, updated 2026-12-04: "trained with quantization-aware training for a native NVFP4 KV cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16 K/V; the QSA indexer cache uses FP8"). The pack agrees by absence: no `fp4`/`e2m1`/`nvfp4` string anywhere and **zero KV scale tensors** (Flash-Next ships `kv_calibration_report_mtp.json` + `model-kvscales.safetensors`). Our fp8 sits between bf16 and the trained-for precision | runtime check on the pinned wheel: AMD QSA accepts only `auto`/`bfloat16` -- `nvfp4`, `nvfp4_4over6`, `mxfp4` **and `fp8_e4m3` all False**; fp8 runs only via `R9K_QSA_KVF8=1`. So 4-bit KV here is kernel work (e2m1 QSA writer + reader), and quality is *pre-justified* by QAT, which reverses the prior written earlier today. Upstream's `amd` column passes no KV dtype at all, only `--monokernel` (absent in 0.32.0) and `VLLM_ROCM_USE_AITER=1` |
| G16 answer-level stability (the verdict gate; G11 is the scalpel) | **MEASURED 2026-12-04 on the production shape** (TP4, 256k, graphs, MTP=0, `reasoning_effort=low`): 14 checkable questions x 6 greedy repeats -- **agreement 1.00, replies bit-identical 14/14, all 14 correct, `moved-and-wrong` 0**. Contrast the depth-160 history gate (4/48 answers move), so the residual is shallow at short answers and unmeasured for correctness at long ones. Added after a gate reading was over-claimed (logprob spread treated as a verdict). Trap recorded: the first version graded raw `/v1/completions` continuations and reported **6/14 wrong** on a serve that answers `14 / 27 / 28` correctly through chat -- it was extracting numbers out of the thinking span | `bench/greedy_stability.py MODE=answers` prints per-probe `agree`/`correct`/class and a `moved-and-wrong` summary; any arm (MTP, DP, graphs, KV dtype) is compared on that, not on logprob bits |
| G5 reasoning parser | **PASSED** with the shipped `qwen3` default: chat came back with `completion_tokens_details.reasoning_tokens` populated (50 of 66) and `content` clean; 200 more requests across the G4 arms all parsed | -- |
| G10 long prefill | **PASS to 106,094 prompt tokens** under both arms (`bench/needle_long.py` cannot run on this checkpoint at all -- see the tiktoken finding below, so the probe is `bench/depth_probe.py` with the serve's own `usage.prompt_tokens` as the ruler). Cold 106k prefill: 9.81 s eager / 8.95 s graphs = **~11-12k tok/s prefill**; the same haystack re-sent took 0.62 s -> **prefix caching works at 106k depth** on this family | -- |

**Parity, stated exactly:** at greedy `temperature=0`, content agrees between arms on all 8 short prompts and retrieval passes at all 3 needle depths (7,149 / 35,419 / 106,094 tokens). The **reasoning spans do not hash-match** between arms or even between two runs of the same arm -- so an exact-output parity gate is the wrong gate for this family with `MTP>=1`; compare content and task pass, not bytes.

**A trap that cost a minute of confusion:** with the reasoning parser on, a small `max_tokens` yields `content: ""` and looks like a broken serve. Three of eight probes came back empty until the budget went to 512 -- the model spent it all on reasoning (`finish_reason: length`). Clients that cap output tightly will see empty answers on this family; that is a serving-surface fact, not a model bug.

**`bench/needle_long.py` cannot size a haystack for this checkpoint.** It wants `tokenizer.json`; this pack is **tiktoken** (`tiktoken.model` 4.58 MB + `encoding_qwen4.py`/`tokenization_qwen4.py`, no `tokenizer.json`, no `vocab.json`), and the helper then falls back to `Tokenizer.from_pretrained(path)` and tries to treat a local directory as a Hub repo id (which on this box would mean reaching for the network for a tokenizer we already have). Measured depth has to come from the serve's own `usage.prompt_tokens` until someone ports the helper to the pack's encoding -- which is what `bench/depth_probe.py` now does.
| G8 chat template | **FOUND AND FIXED 2026-12-04.** The engine starts, `/v1/completions` answers perfectly (`17*23 =` -> ` 391`), and `/v1/chat/completions` 400s: *"default chat template is no longer allowed, so you must provide a chat template"*. Cause: this pack ships its template ONLY under `tokenizer-compat/` (there is no top-level `chat_template.jinja`), and the tokenizer vLLM actually builds with no remote code -- `TokenizersBackend`, vocab 248,077 -- carries none. `trust_remote_code=True` on the top level gives `Qwen4Tokenizer` (vocab 248,320) which **also** has no template, so remote code was never the answer. The launcher now defaults `--chat-template $MODEL/tokenizer-compat/chat_template.jinja` for `FAM=qwen4moe` (the shim links that subdir, so it resolves from the composed dir); `CHAT_TEMPLATE=` overrides, `none` opts out | `tests/test_qwen4moe_shim.py` DRY-runs the launcher against a fake pack: the flag must be there when the pack has a template and must NOT be invented when it does not |
| G6 hf_quant_config.json | the MTP draft path reads this file (Super-VL lesson) even when config.json carries quantization_config | the shim synthesizes it from quantization_config (it does, for fp8) |
| G7 vision kwargs | the Qwen `size` kwarg in `--mm-processor-kwargs` against this processor | compose ships the same preprocessor files; if rejected, `"{}"` like the nemotronh branch |

Silent-failure watch: the class-name hooks in `attn/qsa.py`, `comm/pipe.py:install` and friends match on
`Qwen4Exp*` class names. The compose route maps the arch onto those same stock classes, so they engage by
construction -- do NOT register a new `Qwen4Moe*` class name unless a gate forces it, because a missed hook is
silent, not loud.

| G8 tokenizer / processor remote code | NEW (found in the published configs, 2026-12-04): `tokenizer_config.json` and `processor_config.json` carry `auto_map` (`Qwen4Tokenizer`, `Qwen4VLProcessor`), so tokenizer/processor init wants remote code. `serve/native-flashnext.sh` passes `--trust-remote-code` only for `FAM=nemotronh`. G1 got past this -- a dummy boot still builds the tokenizer, so either the remote classes loaded from the pack's own `*.py` (they are linked into the composed dir) or `tokenizer-compat/` answered; which one, the boot log says | pass `--trust-remote-code` for this family, or have the compose step promote `tokenizer-compat/` to the top level |

## Box run, 2026-12-04 -- the first one, and what it cost

**The pack, on disk and verified.** `Qwen/Qwen4-35B-A3B-FP8` = 56.05 GiB over 33 shards, 55 files total, all present
and every LFS object sha256-matched against the Hub's `lfs.oid`. Plain `hf download` does not work from this box:
`huggingface.co:443` is not reachable directly (the TCP connect hangs), and the LAN proxy that git carries
(`192.168.1.200:16236`) is fine for API calls but stalls on big streams -- `hf download` with `https_proxy` set sat
on two 0-byte `.incomplete` files for a minute. The route that worked, and is what `~/qwen4moe-fetch.sh` now does:
metadata **and** the `/resolve` 302 through the proxy, the bytes direct from `us.aws.cdn.hf.co` (no proxy, 19-36
MB/s a stream; 54 MB/s at three), sha256 per shard before the `.part` is moved into place. Measured alternative:
`hf-mirror.com -L` = 36.7 MB/s aggregate (it 302s to `cas-bridge.xethub.hf.co`) -- usable, and it needs no
`huggingface.co` contact at all; `MIRROR=1` in the script flips to it.

**Then the landmine.** The first relaunch in two days found `~/venv-r9700/bin/vllm` missing -- gone since 2026-12-02
01:43, the leftover of the `cp -al` + `pip uninstall` documented in `notes/upstream-0.34-audit.md` (that note's
"production is back to exactly the 0.32.0 set" covered `site-packages` and missed `bin/`). The launch died at
`exec`, after the cards had already been cleared. Restored byte-identically against the dist RECORD (190 bytes,
sha256 `74061828...4792`), and the launcher now refuses in pre-flight instead. Detail + the audit snippet: same note.

**G1 (dummy): green.** Numbers above. Two things worth keeping: `Available KV cache memory 16.97 GiB` ->
`1,982,099 tokens` at the 32k profile = **8.97 KiB/token a rank**, ~12% better than this file's 10.2 KB estimate;
and the PLE table is `cpu, pinned=True` by vLLM's own `EngramConfig(cpu_offload=True)` default -- so the host
memory line above is the right one to budget, and `--engram-config '{"cpu_offload": false}'` (4.77 GiB a card on
the device) is the knob if host ever becomes the tight side instead.

**G2 (real load): died in the MoE, and it was ours.** The pack names its expert scales
`...experts.N.gate_proj.weight_scale_inv` (blockwise fp8, `[128,128]`); `r9700_vllm/models/qwen4_exp.py`
rewrote every `.weight_scale_inv` to `.weight_scale` **unconditionally** -- a compat rename written for the
tcclaviger Flash-Next packs, whose layers are compressed-tensors. Stock `Fp8Config` with `weight_block_size`
builds `w13_weight_scale_inv`/`w2_weight_scale_inv`, so the stream arrived with a name no parameter had:
`has no parameter 'w13_weight_scale'`, four workers, after the 56 GiB had already been read. So the line in the
Packages table ("the plugin's compat already renames these") was pointing the wrong way: that rename is the bug.

Now: the predicate moved to `r9700_vllm/utils/scales.py` (vllm-free, so `tests/test_scale_rename.py` runs with
stdlib only), keyed on the engine's resolved quant -- `['fp8', 'deepseek_v4_fp8']`, read off this wheel's
registry and re-checked against it by the test so a new engine cannot silently un-list a native name.
Production is unaffected and provably so: the live serve resolves `quantization=compressed-tensors` (rename ON,
unchanged); the 35B resolves `quantization=fp8` (rename OFF). `R9K_SCALE_RENAME=0/1` forces either arm for a
paired run. Draft pass (`mtp_weights`) asks the same question -- it re-quants MTP experts from a name it now
reads correctly.

**Window actually taken:** `STOP=1` 08:20:24 -> production answering 08:35:08 = **14.5 min** for a dummy boot, a
failed real load, the venv recovery inside it, and the restore. A clean G2 retry should be: real load (~2-4 min
of reading, watch host: pinned 19.08 + page cache over 56 GiB on a 93.8 GiB box) + KV profiling + gates.
**Also logged for next time:** the restored production reports `GPU KV cache size: 811,623 tokens / 5.99 GiB a
card` at 0.96, where `notes/native-4xr9700.md` records 892-915k for that util -- read idle VRAM before the next
window and settle that drift rather than explaining it afterwards.

## 2026-12-04, second window: G2 green, G8 found, and this family is now the production serve

Three boots:

1. `R9K_MTP_MLP` at its default -> died at `mtp.layers.40.mlp.experts has no parameter 'w2_weight_packed'`. The
   draft pass re-quants MTP experts fp8-block-128 -> MXFP4 because tcclaviger's 640-wide experts cannot shard by
   128 at TP2; a stock-Fp8 draft MoE has `w2_weight_scale_inv`, so packed MXFP4 is a load failure, not a variant.
   Host had reached 51.6 GiB used by then -- weights and pinned table were fine.
2. `R9K_MTP_MLP=off` -> **loaded clean**: `Model loading took 11.43 GiB / 43.2 s` a worker, `Available KV cache
   memory: 16.82 GiB`, `GPU KV cache size: 1,965,351 tokens`. `/v1/completions` then answered correctly
   (`The capital of France is Paris…`, `17*23 = 391`) -- the weights are real, not merely resident.
3. Chat 400'd (gate G8) -> fixed with the family's `--chat-template`; chat answered and the `qwen3` parser split
   the reasoning span out.

Then the predicates shipped and the serve was relaunched with **no `R9K_*` overrides at all**, logging its own
decisions: `scale-name rewrite ... OFF for the target pass (resolved quant='fp8')`, the same for the draft pass,
and `MTP expert re-quant fp8-block128 -> MXFP4 is OFF (resolved quant='fp8', R9K_MTP_MLP='')`. **That is the serve
now holding the four cards.**

**Production config** (`ps` + the launch line): `MODEL=~/models/Qwen4-35B-A3B-FP8-shim EAGER=1`, launcher
defaults -- `CTX=32k` (`--max-model-len 32768`), `NSEQ=16`, `MTP=1`, `--enforce-eager`,
`--chat-template $MODEL/tokenizer-compat/chat_template.jinja`, served name `Qwen4-35B-A3B`. **This is a much
narrower window than the Flash-Next serve it replaced (262,144 -> 32,768)**, and neither 256k nor 1m has ever
been booted on this family; if the box is supposed to serve long context, that is the next thing to take a window
for (and G4's graphs question decides whether it is eager or not).

**First measured numbers for this family** (single stream, eager, MTP=1): 400 tokens in 14.2 s = **~28 tok/s**;
MTP acceptance **215/241 = 89.2 %** at the one draft position (`spec_decode_num_accepted_tokens_total` over
`num_drafts_total`) -- that answers this file's "start correctness at MTP=0, measure acceptance at 1" for 1, and
acceptance is high enough to keep the draft on. Steady state: **30.5 GiB a card** (of 31.86) and host **52.3 GiB
used / 41.6 avail** -- the pinned PLE table is 19.08 of it, the rest is page cache over 56 GiB of shards. The
~38 GiB host estimate here was low by ~14 GiB, and the page cache is why, not the table.

**Downtime, whole day:** 08:20:24-08:35:08, 08:59:59-09:22:11 and 09:35:17-10:00:33 = **~54 min**.

## Production now: graphs ON at 256k (`CTX=256k` is this family's default now)

The last window closed the context regression the first 35B serve opened. `serve/native-flashnext.sh` now defaults
this family to `CTX:=256k` (262,144) -- deliberately not the small profile, because a bare launch that came back at
32,768 would cut the window 8x below the serve this family replaced and nothing downstream would notice until a
client's long request was truncated.

Live at 10:00:33 (graphs ON, **MTP=1** then): `--max-model-len 262144`, `NSEQ=16`, `--chat-template
…/tokenizer-compat/chat_template.jinja`, served name `Qwen4-35B-A3B`, `GPU KV cache size: 2,428,333 tokens` =
**9.26 concurrent full-window requests**, 30.2 GiB a card, host 75.5 used / 18.3 avail (the tightest reading this
box has given -- see the G4 row for what graphs costs in host RAM). That config is superseded an hour later by the
MTP decision below; the graphs/pool/host numbers still stand.

**Live now (since 11:31:10):** same except **MTP=0** -- `--max-model-len 262144`, `NSEQ=16`, graphs ON, no
`--speculative-config`, `GPU KV cache size: 2,903,905 tokens` = **11.08 concurrent full-window requests**.

**Not measured, and it matters:** `CTX=1m` on this family (still eager-guarded by inheritance -- and the patch
reason for that guard was wrong, see the correction above), graphs at 32k, any `NSEQ` other than 16, `MTP` other
than 0/1 (this pack ships exactly one draft layer, so 1 is the ceiling anyway), and the whole bf16-parity line (G6).

## 2026-12-04 GitHub sweep: what already exists for this family and this card that we are not using

Searched GitHub (unauthenticated API through the LAN proxy) for this model, this architecture and this card.
Everything below is quoted from the PR/repo text, not measured here, and each line names the action it implies.

* **vllm#71659 "[Model] Add Qwen4 MoE"** -- open, 9 commits, +5,437/-836, still moving the day of writing.
  *(Correction 2026-12-05: MERGED 2026-12-04T17:23Z, +5,437/−836 across 95 files. See the 2026-12-05 sweep section: native
  `qwen4_moe` plus the qwen4 renderer/parser land in the next release, not in 0.34.0.)*
  Upstream is adding `Qwen4MoeForConditionalGeneration` / `model_type qwen4_moe` on top of the existing Qwen4Exp
  implementation, which is precisely what `tools/qwen4moe-shim.py` fakes. It also carries native Qwen4 chat
  rendering and **`qwen4` reasoning/tool parsers** (Python and Rust -- our G8 would become a parser name),
  **AITER QSA indexer scoring and fused GDN prefill on AMD**, NVFP4 K/V for the QSA layers (FlashInfer on
  SM100/103/89/90 -- NVIDIA only, not our path) and new kernels under `csrc/qwen4_exp/`. Action: watch it, do not
  build on it; if it merges, the shim retires and the plugin's class-name hooks have to be re-checked against it.
* **AITER IS installed on this box -- the previous bullet said the opposite, and that was wrong.** `amd-aiter
  0.1.24.post1` and `flydsl 0.3.4.1` both live in `~/venv-r9700`; the probe that printed `find_spec('aiter') -> False`
  ran against the wrong interpreter. These imports need `LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu`
  -- the same trap that fakes out ~60 tests. More than present: the pinned wheel gates RDNA4 **by name**.
  `rocm_aiter_ops.is_rdna_aiter_enabled()` (`vllm/_aiter_ops.py:2139`) is "library present + `on_rdna4()` + the user
  enabled aiter", and its docstring is explicit that on gfx12 **only aiter's Triton kernels exist (no CK build)**. The
  three probes behind `is_rdna_gdn_triton_kernels_available()` all resolve in the installed wheel:
  `aiter/ops/triton/conv/causal_conv1d_update_single_token.py`, `aiter/ops/triton/gated_delta_net/`, and
  `fused_rms_gated_fp8_group_quant` (`aiter/ops/triton/quant/fused_fp8_quant.py:396`) -- i.e. the GDN half of this
  model (30 of 40 layers) plus its fp8 quant fusion. Sub-flags default ON under the umbrella: `VLLM_ROCM_USE_AITER_LINEAR`,
  `_MOE`, `_RMSNORM`; `sparse_indexer_topk_backend` accepts `"aiter"`; `LinearBackend` accepts `"aiter"`. Upstream's AMD
  recipe column for **this exact model** sets `VLLM_ROCM_USE_AITER=1`. **Measured here: nothing.** Launcher arm added:
  `AITER=1` (exports the env, says so on stdout, pinned by a DRY assertion) -- the boot is the gate. Note also that
  flydsl 0.3.4.1 sits *below* the >= 0.4.0 #66130 asks for, and that flydsl is what `vllm/models/deepseek_v41/amd/mono`
  (the `--monokernel` family, not available for this family in 0.32) imports.
* **Upstream's AITER-for-gfx1201 pace is worth following**: AMD's own CI runs GPQA on **gfx1201** both with and without
  AITER (vllm#71689, open), #71659 lists AITER QSA indexer scoring for AMD, and AITER itself has gfx1201-specific work
  landing now (ROCm/aiter#9015 config-driven decode crossover for gfx1201; #7558 fused_moe Swiglu MXFP4 shape fix; the
  FlyDSL MoE v2 series #9209/#9204). **Done 2026-12-04 (gate G20): `AITER=1` booted paired against a same-day baseline at
  the production shape -- 0% on throughput, power, pool and the effect gate, nothing visibly attached, and the two paths it
  targets (QSA indexer, fused_moe) are ones our plugin carries itself.** Re-run it when RDNA4 AITER kernels are actually the
  thing being gated, not before.
* **vllm#66130 "[ROCm] Add a FlyDSL MXFP4 linear backend for RDNA4"** -- open, 23 commits, `Rdna4Mxfp4LinearKernel`
  for **gfx1200/gfx1201** using native FP8 WMMA, requiring released FlyDSL >= 0.4.0; its numerical suite is
  reported passing on a Radeon AI PRO R9700. Dense linears, not MoE -- so it targets the Flash-Next
  MXFP4-FP8-GPTQ pack first. Action: scratch venv + FlyDSL, A/B the dense-linear share of a Flash-Next decode step.
* **vllm#71090 "[ROCm][RDNA][Perf] gfx1100 serving fixes"** -- five independent one-commit fixes, +6.1% e2e on a
  W7900 pair, GSM8K unchanged. Two of them hit our shapes: **QuickReduce's gfx11/gfx120x buffer-resource
  descriptor word3 ("QR returns zeros on RDNA -> correct")**, and **prefix_prefill: unroll 1 above head size 128
  giving 1.4-1.5x at head 192/256** -- our QSA `head_dim` is **256**. The third (skip weight row-stride padding on
  discrete gfx1100) is checkable for us: the wheel's platform module has `on_gfx12x()` / `_ON_RDNA4` helpers and
  `layers/utils.py` gates padding on `on_gfx9() or on_gfx1x()`. Our wheel still ships the `prefix_prefill`
  autotune block commented out (first-call latency), so an unroll A/B is a plugin-level patch at the call site --
  the kind of thing `r9700_vllm/` already does.
* **Cross-engine calibration on this card (measured by them, not us).** `SlyBase/vllm-sly-radiance`: a vLLM 0.34.0
  + ROCm 10.1 gfx1201 image with hand-written MXFP4 kernels and "DFlash2" spec decode, claiming ~154 tok/s
  single-stream Qwen3.8-27B on ONE 32 GB card, ~3,900 tok/s prefill, 480 tok/s at 8 concurrent.
  `mattbucci/2x-R9700-RDNA4-GFX1201-sglang-inference`: SGLang v0.5.23 + 122 RDNA4 patches, TP2 over PCIe at 256K,
  125.2 tok/s at 27 input tokens and 70.5 at 237K with a draft (77.0/49.1 without), **792 tok/s aggregate at 32
  concurrent on two cards** -- ~396 aggregate a card against our 35B's ~312 (1,243-1,251 / 4). Their two named
  levers are custom MXFP4 kernels and a better draft algorithm. `boxwrench/qwen4-35b-a3b-wrench` runs this same
  Qwen4-35B-A3B as Q4_K_M under llama.cpp Vulkan on a single R9700 -- a cross-engine quality reference and a
  one-card fallback shape.
* **`davetha/r9700-lru-expert-cache`** (already tracked here): device-side LRU expert cache for Flash-Next on
  2x R9700, PCIe expert traffic 432 -> 86 MB/step and MoE grouped GEMM 21.1 -> 4.2 ms/step. The 35B is
  VRAM-resident (14.01 GiB a card), so this stays a "when the MoE is bigger than the box" card.
* **Engram knobs we are not using.** The boot resolves `EngramConfig(cpu_offload=True, embedding_across_dp=False,
  dp_shared_memory=False, use_thp=False)` and the wheel exposes `--engram-config`. `use_thp` (transparent huge
  pages behind the pinned CPU table, best effort, falls back to ordinary pinned pages) is a one-flag experiment
  aimed at exactly our 19.08 GiB n-gram table; `cpu_offload=False` would move that table to VRAM, which does not
  fit at 0.96 util. Action: one boot each, `--engram-config '{"use_thp": true}'`, reading the pool line and decode
  rate.

## The MTP trade, measured (2026-12-04, third window, 24.0 min: STOP 11:07:09 -> answering 11:31:10)

Gate G11's decisive arm was `MTP=0`, and it did most of what it promised. What it costs and buys, measured on this
box at `CTX=256k` graphs, `bench/probe32.sh` at steady state:

| | @16 aggregate | per stream | KV pool | greedy instability |
|---|---|---|---|---|
| MTP=1 (acceptance 89.2 % isolated, 80.1 % cumulative) | 1,243-1,251 | 80.3-81.2 | 2,428,333 | 13/48 answers move |
| **MTP=0 (production now)** | 830-837 | 51.9-52.4 | **2,903,905** | **4/48** |

So the drafter was earning **~1.5x per-stream decode** (+49% aggregate) and costing 19.6% of the KV pool (draft
rows have to be resident) plus the instability. The call, made explicitly by the user on 2026-12-04: **answer
stability first**. `MTP=1` is one flag away and the family default now documents that trade in the launcher itself.

Two measurement caveats we nearly got wrong, both recorded so nobody re-reads them as physics: the first two
`probe32.sh` samples on a freshly booted MTP=0 serve read 485 and 528 aggregate -- **cold**, before prefix caching
and graph warm-up -- and only the third sample onward is the 830-837 steady state quoted above. And
`greedy_stability.py`'s first version read OpenAI-style `logprobs.content`, which this engine does not return (it
sends `token_logprobs` plus a per-position `top_logprobs` dict), so it reported zero deltas it had never measured.

## How to run gate G11 (every arm is one boot; the probes are already written)

```bash
# production config (graphs ON, 256k, MTP OFF) -- the residual 4/48 lives here now
~/venv-r9700/bin/python3 bench/greedy_stability.py http://127.0.0.1:8180 16 1,8,64,192
REPEAT=1 REPS=8 ~/venv-r9700/bin/python3 bench/greedy_stability.py http://127.0.0.1:8180 4
MODE=lengths   ~/venv-r9700/bin/python3 bench/greedy_stability.py http://127.0.0.1:8180
~/venv-r9700/bin/python3 bench/ple_history_gate.py http://127.0.0.1:8180 48 16 160

# the arms, one restart each -- note the polarity flipped when MTP became the default:
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k MTP=1   bash serve/native-flashnext.sh  # reproduce 13/48
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k ROUTED=1 bash serve/native-flashnext.sh # routed_experts per token
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k EAGER=1  bash serve/native-flashnext.sh # graphs out of the picture
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k PREFIX_CACHE=0 bash serve/native-flashnext.sh
```

`ROUTED=1` returns `routed_experts` as a base64 `.npy` of shape `(tokens, 40 layers, top-8)` uint8 -- decode it
with `np.load(io.BytesIO(base64.b64decode(s)))` and diff runs elementwise. That is how the top-k flip was seen;
nobody should try to read the payload as text (the first attempt diffed base64 characters and produced nonsense).

## Cross-engine calibration: the same checkpoint on Strata (checked 2026-12-04, and it corrected one of our own claims)

Someone ran Qwen4-35B-A3B to 288.8-319.6 tok/s decode on ONE RTX 3090 at 256K with MTP and vision loaded. I checked
the source rather than taking the number: `Niko1221/Strata` (50,635 stars, MIT) PR **#7774** -- open, +5,505/-110,
head `saatvik-viniak/Strata:qwen4-35b-a3b` -- carries a 327-line `docs/QWEN4_35B.md` bring-up with `results.json`
receipts (3x V100-16GB), and the 3090 claims live in the fork `alesha-pro/Strata` branch `qwen4-opt` (86 stars;
branch head commit "docs: update README for qwen4-opt (319.6 tok/s on 1x RTX 3090)"). The user's patch list appears
there word for word: `route_and_plan_256x8` (fusing the **256x8** top-k router with the resident-expert planner,
because upstream's fast path only handled **512x10** = Flash-Next), `STRATA_QFUSE/Q8_INPLACE/SMALL_UNR/Q8_SM60_BPS`,
`lfuse_on`, GDN `gdn_ab_body`, `native_bf16` GEMV. What I did NOT verify: their kernel-level speedups.

Architecture facts worth having in our ledger, independently confirmed and matching our pack's own
`config.json` (`full_attention_interval: 4` over 40 layers, `num_experts: 256`, `num_experts_per_tok: 8`,
`head_dim: 256`, `indexer_n_heads: 4`, `mtp_num_hidden_layers: 1`): **40 trunk layers = 30 GDN + 10 full-attention
(QSA)**, 256 experts top-8 = 10,240 experts, ff 512, HC rank 256, 1M context. And `block_count 41` = 40 trunk +
`blk.40` MTP using `nextn.hc_head_down/up/norm` -- NOT Flash-Next's `fc_*` layout, which is why their runtime
refused the published MTP sidecar. Same class of failure as our `w2_weight_packed` one: **the published pack's
layout vs what the engine expects**, and their fix is a re-pack tool (`mtp_qwen4_rt.py`, +203) rather than
turning the drafter off. Worth remembering when we decide the MTP question again.

Per-card decode, their receipts against ours (not the same quant, not the same engine -- that is the point):

| setup | per-card aggregate | per stream |
|---|---|---|
| 1x3090, UD-IQ4_XS (~4.25 bpw), 256K int8 KV, `--spec 4 --spec-min-p 0.35` | 224-250 @c=8, 145-181 @c=4 | 62-75 @c=4, 35-58 @c=8 |
| 1xV100-16GB, q4_lite | 77.8 chat decode; 4K prompt 2,498 tok/s; 16K prompt 2,606 | -- |
| 3xV100, **8 slots x 1M** | 200.2 aggregate, KV in 1.29 GiB pinned RAM per slot (`--kv int8 --kv-resident 20480`) | -- |
| **our 4xR9700, FP8, 256K graphs** | **~209 a card** (MTP=0, 830-837 @16) / ~312 (MTP=1, 1,243-1,251) | 51.9-52.4 / 80.3-81.2 |

So per card we are in the **same band as a 3090 running 4-bit** (209 vs 224-250 at 8 streams), not 2x behind; the
headline 288-320 is their best case (4-bit weights, 4 draft tokens, one stream). What they have that we do not,
in the order I would chase it:

1. **4-bit experts.** Decode on a 3B-active MoE is expert-weight bandwidth, and IQ4_XS moves ~4.25 bits where we
   move 8. On gfx1201 the named paths are vllm#66130 (FlyDSL MXFP4 linear for gfx1200/1201, needs FlyDSL >= 0.4.0 --
   our flydsl is 0.3.4.1) and AITER's fused_moe MXFP4 work (aiter#7558) -- both live in a wheel that **is** installed
   (amd-aiter 0.1.24.post1) but has never been switched on for a boot on this box.
2. **A 4-bit PLE/Engram table.** Theirs is `per_layer_token_embd.weight` at IQ4_NL = **11.5 GB**, kept in shard 2
   and read from RAM (`--ple-gguf`, `--ple-io ram`) -- the same table we carry at **19.08 GiB in fp8**, pinned.
   Our host RAM is the tightest resource this box has shown (75.5 GiB used with graphs ON), so 7-8 GiB of host
   headroom is worth having; `ENGRAM_THP=1` is the poor-man's version of the same worry.
3. **KV in pinned host with a resident prefix.** `--kv-resident 20480` with 1.29 GiB pinned per 1M-slot is how
   8 slots x 1M fit in 48 GiB of V100. That is the shape our `CTX=1m` profile should be compared against (the
   upstream work in this direction is vllm#54327, bounded capacity + LRU eviction for the filesystem tier).
4. **Confidence-gated speculation** (`--spec 4 --spec-min-p 0.35`). The pinned wheel has no min-p for MTP, but it
   does have `suffix_decoding_min_token_prob` (default 0.1) with the `suffix` and `dspark` methods, and
   `index_share_for_mtp_iteration` -- "do MTP iterations reuse the first step's sparse indices?" -- which is the
   exact lever vllm#55357's index-sharing theory points at, and it only becomes testable at MTP>=2.
5. **Vision encoder on CPU (0 MiB VRAM)**, while our G7 (vision kwargs) is still open. Freeing the encoder is KV
   headroom at long context.

**The correction:** our launcher said "never raise MTP above 1: the pack ships one mtp layer, there is no second
draft depth to ask for". That is wrong -- the engine runs the same MTP layer `num_speculative_tokens` times (its
own warning: "running multiple times of forward on same MTP layer, which may result in lower acceptance rate";
step3p5/inkling are exempt), and Strata drives this exact checkpoint at `--spec 4` from one MTP block. MTP=2/3 are
legal arms; and `MTP=2 SPEC_EXTRA='"index_share_for_mtp_iteration": false'` is now the arm that tests the
index-sharing theory behind G11's spec-decode divergence.

## Same card, same checkpoint, other engine: boxwrench/qwen4-35b-a3b-wrench (read 2026-12-04), and our own depth curve next to it

One R9700, upstream llama.cpp Vulkan (`model: qwen4 (#33626)`, build 59b71652), Q4_K_M, `-ngl 99 -c 131072 -fa on
--jinja --reasoning-effort low`, MTP sidecar and mmproj loaded, up in ~12 s, 26.9 GB VRAM during a 100K request.
Apache-2.0, 0 stars, but it carries receipts: `llama-bench-vulkan0.md`, `results/speed.md` (a depth curve with
`scripts/depth-curve.py`), and two agentic task runs (Blender 68 turns / 73,360 output tokens; Godot 186 turns /
160,693 tokens, grader 7/7). They run **`--jinja` explicitly** -- the G8 lesson again on a different engine.

`bench/depth_curve.py` is their protocol on our serve (streaming, filler unique per probe so the prefix cache
cannot flatter it, greedy, 128 output tokens, one pass per depth), measured 2026-12-04 on production (4xR9700,
FP8, graphs, **MTP=0**, raw `/v1/completions` so no reasoning split):

| prompt tokens | our TTFT | our prefill | our decode | their TTFT (1xR9700, Q4_K_M) | their decode |
|---|---|---|---|---|---|
| ~0 | 0.04 s | -- | **102.1** | 0.35 s | 75.5 |
| 9.3K | 0.67 s | 13,866 | 100.9 | 4.05 s | 73.7 |
| 32.8K | 2.27 s | 14,485 | 98.6 | 16.74 s @37K | 73.4 |
| 65.5K | 4.78 s | 13,708 | 98.5 | 37.65 s @75K | 67.9 |
| 131K | **10.68 s** | 12,268 | 97.2 | **69.19 s** @122K | 63.8 |

What that does and does not say. It is four cards against one, fp8 against 4-bit, vLLM against llama.cpp, and our
row is chat-less so the model is not paying for a thinking span. Given all that: **single-stream decode holds
~100 tok/s to 131K depth** (falls 5 % over the whole window -- the hybrid's linear attention doing its job),
prefill is 12-14.5k tok/s (~3.1-3.6k a card, ~1.5x their per-card pp), and **TTFT at 128K is 6.5x better**.
Equally important and easy to miss: our single stream is ~100 while `probe32.sh @16` gives 52 a stream -- the
cost of width, not a regression. And the operationally useful number is theirs: **one R9700 + llama.cpp serves
this model at 64-75 tok/s in 26.9 GB**, i.e. a real single-card fallback shape if one card is lost.

Their FACTS.md is worth having in our ledger because it is model-card-derived and matches our pack:
40 layers as 10 x (3 x GDN->MoE, 1 x QSA->MoE), **256 routed experts, 8 active + 1 shared**, expert ffn 512,
QSA 16 Q / 2 KV heads at head 256 with an indexer budget of **512 blocks = 2048 tokens** (our pack:
`indexer_budget: 2048`, `indexer_compress_ratio: 4` -- config-driven, read by the engine as `token_topk`, not a
flag), n-gram table 10M entries at layer 2, **`reasoning_effort` in {off, low, high, xhigh}**, recommended
sampling thinking temp 1.0 / top_p 0.95 / top_k 20 and non-thinking temp 0.7 / top_p 0.80 / top_k 20 with
**presence_penalty 1.5** (the card itself expects repetition without a control -- same fingerprint as the MTP
repetition reports), and the quant ladder Q4_K_M KL 0.1252 (87.9 % same top token) vs Q6_K 0.0479 vs Q8_0 0.0359 --
useful when someone asks what a 4-bit experts path costs in quality on this checkpoint. Their 14.1 GB n-gram table
is **read lazily from disk**, not pinned -- a third PLE strategy next to our pinned 19.08 GiB fp8 and Strata's
11.5 GB IQ4_NL-in-RAM.

**Measured on our serve (new, and a trap):** `chat_template_kwargs {"reasoning_effort": ...}` **is honored** --
`low` costs 3 reasoning tokens on a one-line arithmetic ask, `high` 11, `xhigh` runs to the output cap -- and the
template rejects anything else ("Supported efforts are xhigh, high, low and off"). But **`off` does not turn
thinking off here**: `reasoning_effort=off` still emitted a 51-token reasoning span with empty `content`. So a
client that asks for `off` still pays for thinking and can get an empty answer, which is the same failure mode as
the small-`max_tokens` trap in gate G5, reached from the other direction. Worth telling whoever configures the
front end: use `low`, not `off`, until that is explained.

## The same checkpoint at 1M on TWO R9700s: sincoice's hand-written HIP engine (blog.i8i8.xyz, read 2026-12-04)

<https://blog.i8i8.xyz/posts/daily-tests-2026-12-04-qwen4-35b-a3b-fp8-1m-tp2>. Post is client-rendered; the body came out of
`/rss.xml`, which is worth knowing for the next time this site is quoted. Claims, in their words: **2x R9700 32 GB (64 GiB),
gfx1201, ROCm 7.2.4, TP=2**, a **self-written C++20/HIP engine** (not vLLM), **1,050,624-token context at full blood**, **24.18
GiB a card**, **8.2 s warm start**, **GPU page-fault increments strictly 0** throughout. Eval: a fixed **632-question** suite,
same questions for both models, **540/632 = 85.44 % with 0 errors** for Qwen4-35B-A3B-FP8 against **536/632 = 84.81 %** for
Qwen3.8-Flash-Next-125B (MATH-500 82 % +4, MMLU-Pro 80 % +1.5, C-Eval 87.5 % +1.2), with **51.9 % fewer output tokens** (173.4 K
vs 360.7 K) and the whole suite in 628 s (**1.53x faster**). Kernel work: the block-FP8 [128,128] MoE core went 63.51 -> 12.50 ms
a step. A BF16 dimension-inversion bug is walked through, plus 64K/256K needle tests and a reproduction tutorial.

Why it matters to us, in order of how actionable it is:

1. **It is an independent second opinion on the swap we already made.** We moved production from a 125B Flash-Next to this 35B
   on capacity grounds; here is a same-suite result where the 35B *outscores* the 125B while emitting half the tokens. Not our
   measurement, not our suite, but it makes the swap look right rather than merely necessary, and it puts a number on what to
   build for G9: a fixed question list, count correct/0-error, count output tokens, wall-clock the suite. Their 632 questions
   in 628 s is a shape of gate we could run overnight on this box.
2. **Their memory budget checks out against our own boot logs**, which is why I trust the number enough to build an experiment
   on it -- see gate G14 above. The punchline: at TP=2 this model's KV is stored without duplication, and 24.18 GiB a card buys
   a full 1M window on two cards. Our TP4 duplicates KV 2x and gets a 2.90M-token pool on four cards. `TP=2` plus DP=2 is one
   flag each and is the most promising unmeasured throughput/capacity arm on this family.
3. **1M context on R9700s is not exotic** -- one more box (their pair) doing it, on the same GPU generation and the same FP8
   pack, with graphs presumably out of the picture at that depth. Our `CTX=1m` guard stays "unmeasured", but the risk estimate
   goes down, and their needle tests are at 64K/256K, not 1M, so nobody has yet shown a 1M *retrieval* pass on this family.
4. **8.2 s warm start against our ~3 min.** Ours reads 56 GiB of shards, pins a 19.08 GiB PLE table, and captures CUDA-graph
   replacements; theirs is a small engine that probably mmaps and skips graph capture entirely. Worth one measured breakdown of
   our boot phases before anyone calls 3 minutes normal -- our own logs already carry per-phase timestamps.
5. **"Page-fault increments strictly 0" as a release bar** is the same discipline our `test_journal_mca` / router-GEMM-OOB
   notes keep; they publish it as an acceptance condition rather than a debug afterthought. We should do the same in the G9
   run sheet.

## The TP2 x DP2 arm, tried and killed (2026-12-04, fourth window: STOP 13:04:26 -> answering 13:17:16 = 12.8 min)

`MODEL=... CTX=256k TP=2 DP=2 bash serve/native.sh`. What worked, first, because it is worth knowing the arm is not
structurally broken: the new pre-flight ran and printed its arithmetic (`PLE table 19.07 GiB x 1 = 19.07 GiB pinned host
(shared-per-node); /dev/shm needs 19.07 GiB (about 9.54 GiB per rank)`), **two engines came up** (`ApiServer_0/1`,
`EngineCore_DP0/DP1`, workers named `Worker_DP*_TP*`), and all four ranks loaded weights: **11.59 GiB a worker in 70.1 s**.

Then it died at **13:08:30, during `Capturing CUDA graphs (PIECEWISE)`**, with the kernel saying the quiet part:
`VLLM::Worker_DP invoked oom-killer`; the kernel's own summary at the kill read **~90 GB of anon and ~79 GB of
shmem/mapped** on a 93 GB box. Worker exit code -9, `RuntimeError: Engine core initialization failed`.

Three things learned, all of them now in code:

1. **`dp_shared_memory` nominally ON did not mean one table on this box.** The flag resolved to sharing, the pre-flight
   believed it, and the box still OOMed with four ranks each holding a 9.54 GiB PLE shard (38.15 GiB) *plus* TP2-sized
   weight shares *plus* a per-engine graph-capture cost. So the budget check now judges the **worst case across ranks**
   (`pinned_all_ranks`), not the promised shared figure -- the gate `tests/test_plebudget.py` asserts exactly that, and
   asserts the arm does not fit at 23 GiB free.
2. **The launcher refuses DP with graphs on** (measured, quoted in the message, `DP_GRAPHS=1` to override). The graph
   pool is per engine, and at TP2 the per-rank weight and PLE shares are double what TP4 had -- the combination that
   already had this box at 75.5 GiB used with one engine.
3. **The retry that is still alive is `EAGER=1 ENGRAM_EADP=1 DP=2`**: graphs off removes the per-engine capture cost,
   and `embedding_across_dp` puts one 4.77 GiB shard on every rank instead of a 9.54 GiB replica, which fits in 23 GiB.
   Not tried yet -- that is the next window's first experiment, and the KV claim behind it (TP4 duplicating a 2-head KV
   store, 5,986 B/token/rank against 5,120) is untouched by this failure.

Production after the failure is the same shape as before it: TP4, 256k, graphs, MTP=0, pool **2,902,889 tokens**,
answering 13:17:16.

## Getting fp4 KV done: the staged plan, the arithmetic that predicts block size 1792, and a contract that now has tests (gate G18, step 1 built 2026-12-04)

The instruction was to *get fp4 working*, not to keep explaining why it is hard. So the plan was pinned down to file
addresses, and the first layer -- a testable contract -- is built. Nothing here needs a kernel or a window; that is step 1
on purpose.

### What the pinned wheel already gives us (this is what de-risks the project)

* **The layout is not a guess.** `vllm/utils/torch_utils.py:556`:
  `nvfp4_kv_cache_full_dim(head_size) = head_size // 2 + head_size // 16` -- per KV side, packed e2m1 data plus one **e4m3**
  scale per 16 dims (not a UE8M0 exponent; that is MXFP4, a different format with its own packer in `mxfp4_utils.py`) -- and
  `nvfp4_split_data_scale` puts them in a `[data | scale]` row. `models/deepseek_v41/common/ops/cache_utils.py:45` says the
  same in prose: "V4.1 NVFP4 (288 B): 512 e2m1 values packed two per byte (**even element in the low nibble**), then 32 e4m3
  scales of 16 dims each."
* **A Triton NVFP4 KV reader already exists, in a platform-*common* directory**:
  `deepseek_v41/common/ops/cache_utils.py:592 _dequantize_and_gather_k_nvfp4_kernel`. It is not AMD code, but Triton runs on
  ROCm, and its decode is exact bit-level guidance: sign in bit 3, magnitudes `0,.5,1,1.5,2,3,4,6`, one e4m3 scale broadcast
  over 16 values. The pool layer (`v1/kv_cache_interface.py:104`, `KVQuantMode.NVFP4`) is likewise platform-agnostic: **only
  the kernels are missing for our backend.**
* **The e2m1 encoder trick is in the wheel too**: `model_executor/layers/quantization/utils/mxfp4_utils.py:275-318` casts
  float32 to packed e2m1 in Triton with round-to-nearest-ties-to-even and packs `evens | (odds << 4)`; the comment says it
  matches "hardware/aiter MXFP4 quantizers". Our writer needs this plus NVFP4's `scale = amax/6 -> e4m3` instead of MX's
  power-of-two scale.
* **Where the two ends live for our model**: writer `models/qwen4_exp/amd/ops/qsa_prepare.py:123 _to_dst_dtype` (handles bf16
  and `tl.float8e4nv` today), reader our own `kernels/r9k_qsa.hip` (`r9k_qsa_attn_f8`, which differs from the bf16 kernel
  only in its stage load) -- an `_f4` entry is the same geometry with an e2m1 unpack + per-16 scale in the stage load.
* **Two things to stop leaning on**: Triton 3.8 exposes no fp4 element type (`tl` has only the fp8 flavours), so the
  quantization is manual integer work; and `torch.float4_e2m1fn_x2` in torch 2.13.0+git733fca1 is **storage-only** -- both
  `copy_kernel` and dequantize raise `NotImplementedError` -- so torch cannot be the reference.

### The prediction that died, and what the boots actually showed

I predicted the attention block size would grow with the KV format, by taking Flash-Next's mamba page (449,828 B) as given and
fitting the observed 448 (bf16) and 896 (fp8) with it, then extrapolating nvfp4 -> 1792. Those two "observed" numbers were
never observed on **this** family -- curve fitting on someone else's data points.

**On this family the attention block is 1056 in every boot we have**: the 256k production serve, the G4 graphs run, and both P2
probes, fp8 and nvfp4 alike. This family's mamba page is about **536.6 KB** (1056 x 512 B/token, and the core logs `Padding
mamba page size by 0.76% to ensure that mamba page size and attention page size are exactly equal`), not 449,828 B.

Why nvfp4 changes nothing here: the block-size decision runs on the spec **before** `customize_spec` packs the page
(`v1/worker/utils.py:481` applies the customization later), so both formats look like 1 B x 256 dims x 2 sides = 512 B/token at
that moment -- which is exactly why both came out 1056. That last sentence is a *reading* of the code, consistent with both
boots, and it is worth recording as one because it is testable: if upstream moves the hook earlier, nvfp4's block would fall to
~ceil(536,600 / 288) = 1864 and the paging granularity would change with it.

**Both predictions died, and P2 measured it (2026-12-04, one 8.1-minute window: stop 14:19:31 -> production answering
14:27:36).** Two dummy-weight boots at identical settings (`CTX=32k EAGER=1 TP=4 --gpu-memory-utilization 0.96`, one with
`--kv-cache-dtype fp8_e4m3`, one with `nvfp4`):

```text
fp8    Setting attention block size to 1056 tokens ...   Available KV cache memory: 17.81 GiB   GPU KV cache size: 2,509,549 tokens
nvfp4  Setting attention block size to 1056 tokens ...   Available KV cache memory: 17.81 GiB   GPU KV cache size: 3,742,105 tokens
```

* **Block size: 1056 for both.** The 448 -> 896 -> 1792 ladder was the Flash-Next family's page math and it does not
  transfer: on this family the block comes out of the mamba-page constraint (`interface.py:1096`) independently of the KV
  dtype. So coarser paging is *not* a cost of 4-bit KV here -- and the arithmetic that "reproduced" 448 and 896 was fitting a
  curve to two points on a different model.
* **Pool: +49.1% (2,509,549 -> 3,742,105 tokens), not the predicted 1.60x and nowhere near 1.78x.** Per rank that is
  17.81 GiB / pool = **7,620 B/token (fp8) -> 5,110 B/token (nvfp4)**, a saving of 2,510 B/token, while the format itself only
  saves 2,240 B/token (1 KV head per TP4 rank x 2 sides x 10 QSA layers x (256 - 144) B). The ~270 B/token remainder is left
  unexplained -- plausibly pool rounding at a 1056-token block, but nobody measured it. The ratio is low because the GDN
  recurrent state and the bf16 indexer caches do not shrink, and at TP4 they are over a third of the pool. Scaling the
  production shape by the measured 1.491x puts the 256k pool at **~4.33M tokens** -- an extrapolation to be re-measured once
  real weights can load.
* **The allocation path is proven end-to-end at the real shapes**: all four ranks logged `r9700: QSA main KV cache as nvfp4
  (144 B per side per head at head_dim 256) -- ALLOCATION ONLY`, and `init engine (profile, create kv cache, warmup model)
  took 15.86 s`. Without `customize_spec` the allocator would have sized the pool at the un-packed 1024 B/token and it would
  have come out the same size as fp8's: the +49.1% is the patch working, not the core having done it for us.

Capacity, in our own measured units (5,986 B/token/rank today, of which 5,120 is the QSA KV and 866 is GDN state that does
*not* shrink): nvfp4 makes the QSA part 576/1024 of what it was, so **~3,746 B/token/rank and a pool of ~4.64M tokens =
1.60x** -- less than the 1.75x a naive "everything halves" estimate suggests, and it is the honest number to promise.

### The steps, in order, each with what it proves and what it costs

1. **P1 -- done today, no GPU.** `r9700_vllm/utils/nvfp4.py`: the layout and arithmetic as pure torch, transcribed from the
   three wheel sources above; `tests/test_nvfp4_kv.py`: **19 checks green**, including an independent re-transcription of the
   reader's decode (so a transcription slip fails), literal byte expectations for the nibble order, the 576 B/layer and 3.56x
   numbers, measured error bounds (block-amax-normalised rms 0.047, max 0.175 -- 4-bit cost stated as a number), the zero-block
   scale trap, and four drift guards against the installed wheel (layout helper, reader present, **AMD QSA still refuses
   nvfp4**). Bugs this caught while writing: a dequant that returned the block view instead of the flat vector, and a "guard"
   that clamped the division but still *stored* a zero scale byte.
2. **P2 -- done the same day (the window above).** `compat/qsa_kvf4.py` mirrors `qsa_kvfp8.py`: whitelist the dtype, run the
   layer constructor with `cache_dtype` reporting bf16 past the three guards (`amd/qsa.py:113,190,273`, side caches stay bf16),
   then set `kv_cache_dtype=nvfp4` / `kv_cache_torch_dtype=uint8` -- exactly what `get_kv_cache_spec()` (`amd/qsa.py:323-331`)
   reads -- and publish the packed page through `AttentionBackend.customize_spec` (`num_head_slots = 2 * num_kv_heads`,
   `state_content_bytes = 144`), following `flashinfer.py:432-445`. Two things the fp8 patch did not need: skipping
   `FlashAttentionBackend.supports_kv_cache_dtype`'s flash-attn probe (`flash_attn.py:433-440`, which says no to nvfp4 and is
   irrelevant here because QSA "consumes manager pages directly and does not use FA4 paged attention", `amd/qsa.py:75-78`), and
   an import-order dance (`amd.qsa` alone deadlocks on a circular import inside the model package). It is **deliberately
   unbootable for real traffic** -- it raises unless `--load-format dummy`, and `serve/native.sh` refuses `KVDTYPE=nvfp4` before
   taking the GPUs and prints the probe command. Covered by `tests/test_qsa_kvf4.py` (11 checks, CPU-only) and measured above.
3. **P3 -- writer.** Extend `_to_dst_dtype` for uint8 destinations: per-16 amax -> e4m3 scale, e2m1 codes with RTNE (the
   `mxfp4_utils` bit trick), pack `evens | (odds << 4)`, store data and scale regions. Gate: a Triton round-trip against
   `nvfp4.quantize`/`nvfp4.dequant` on real KV-shaped data -- byte-exact, not approximately.
4. **P4 -- reader.** `r9k_qsa_attn_f4` in `kernels/r9k_qsa.hip`: same geometry as `_f8`, stage load unpacks two nibbles and
   multiplies by the broadcast e4m3 scale. Gate: `tests/test_qsa_fp8.py`-style equivalence -- our fp4 kernel against a torch
   reference over the *same* fp4-quantised K/V must be as tight as the bf16 column; a separate column isolates the fp4 accuracy
   cost the way that test isolates fp8's.
5. **P5 -- the effect gate, which is the only thing that can call this a win.** Same shape as G16/GSM8K/needle: bf16 KV → fp8
   KV → nvfp4 KV on one boot-each window, reporting `moved-and-wrong` plus pool size and decode tok/s. If nvfp4 holds the pool
   at ~4.6M tokens and its `moved-and-wrong` stays inside the fp8 baseline's noise, it becomes the family default; if not, the
   kernel stays available behind the env and the measurement is the record.

### Honest unknowns (not to be papered over)

* **`nvfp4_4over6` has no encoder anywhere in this wheel** -- the dtype is named, the scale rule is not written down. Our
  `quantize` raises for it rather than inventing one: a guessed encoder agrees only with itself, and would be measured as
  correct against our own reference forever.
* **Does the QAT'd checkpoint expect a per-tensor *global* scale on top of the per-block e4m3 scales?** ModelOpt's NVFP4
  weight path usually has one; this KV layout ships only per-block scales, and the pack ships no KV calibration at all, which
  reads as "purely dynamic, global scale 1.0". That is a *reading*, not a fact. P5's bf16/fp8/nvfp4 ladder is the experiment
  that settles it, and if nvfp4 lands measurably worse than fp8 that is the first suspicion.
* **Block size 1792 has a second-order cost** we have not quantified: coarser paging for prefix caching and scheduling. Worth
  measuring in P2 rather than arguing about.

## What speed can we actually promise on this family, ranked by how well we know it (2026-12-04)

Three different things got mixed together in "how fast can it go", so they are separated here: **measured** (a number this
box produced), **arm exists but unmeasured** (one flag, and the boot is the gate), and **kernel gap** (no number exists
because nobody has profiled the step). Every number is TP4 unless stated, 256k, graphs, unless stated.

| lever | state | what we can say |
|---|---|---|
| CUDA graphs | **in production, measured** | 3.8x per-stream at 256k (21.4 -> 80.3 tok/s at c16); costs ~10% of the pool and ~20 GiB host RAM at capture |
| `MTP=1` drafter | **measured, still off by default -- but the verdict gate now says its quality cost is invisible at short answers** | **+49-51% aggregate** (835-841 -> 1,238-1,262 at c16; 52 -> 80 tok/s per stream), 201 vs 178 W a card, pool -16%. `MODE=answers` at MTP=1 is **identical to MTP=0** (agreement 1.00, 14/14 bit-identical, moved-and-wrong 0); its measured cost is at depth (history gate 13/48 vs 4/48) |
| `MTP=2` (deeper draft) | **measured: 0% over MTP=1** (gate G21) | accepted/draft 1.242 with position-1 acceptance 43.5%; throughput equal, power +8%, pool -1.9%. Depth is not the lever; a better drafter is |
| KV in nvfp4 (G18) | **measured at allocation level** | **+49.1% pool** (2,509,549 -> 3,742,105 tokens at CTX=32k dummy). Capacity, not speed: it becomes real only after the P3 writer + P4 reader, and its payoff is more concurrency/depth, not faster decode |
| `NSEQ` 16 -> 64 | **measured at the ceiling, cause not discriminated** | With `--max-num-seqs 16`, `@32` gives the *same* aggregate as `@16` (835-846 vs 835-841) while per-stream falls 52.5 -> 38.9, and single-stream is ~102 tok/s so c16 = **8.2x of 16x**. Two live readings: the batch cap binds (then `NSEQ` helps) or MoE weight bandwidth binds (then it does not). The `NSEQ=32` boot is the discriminator; Radiance's x1.55-to-c64 curve is evidence their step cost is lower, not that our batch is too small |
| **AITER RDNA4 Triton paths** | **MEASURED CLOSED: 0%** (gate G20, 2026-12-04) | `AITER=1` booted against a same-day baseline at the production shape: throughput, power, pool, effect gate and depth curve all unchanged (prefill -1..-4%). It cost a 12.5-minute window to rule out a claim from upstream's recipe column, and it produced the c16-plateau finding instead |
| the 1.7x gap to Radiance | **no local number exists** | Two external witnesses say our per-step cost on gfx1201 is the wall (their *unoptimized* baseline: 157.8 tok/s on 2 cards vs our ~100 on 4; sincoice's block-FP8 MoE rewrite 63.51 -> 12.50 ms). Until G15 profiles one decode step (MoE vs attention vs GDN vs AR), any prediction of what closes it is a guess dressed as a plan |

`MAMBA_SSM=float32` (G19) was listed here as a candidate stability lever. **It is closed and it was a no-op** (measured later the
same day): this family already resolves the GDN recurrent state to f32, so there was nothing to gain, and the boot that tested it
killed the cheapest candidate explanation for the drift instead. It stays off this table because it is not a lever at all.

## Should we move the vLLM pin for this model? No -- and the reason is upstream state, not our plugin (2026-12-04)

Checked against GitHub today rather than remembered: v0.34.0 is still the newest release (2026-11-16), and **the three
PRs we would be upgrading *for* are all still open** -- #71659 `[Model] Add Qwen4 MoE` (open, 12 commits, +5,437/-836: the
native `qwen4_moe` tree that would retire our shim), #66130 FlyDSL MXFP4 linear for gfx1200/1201 (open, +2,596/-15),
#71090 RDNA serving fixes (open, +162/-13). So an upgrade buys none of the three things we actually want.

*(Correction 2026-12-05: one of the three is now upstream -- #71659 merged the day after this was written, and #66130 is still
open. The decision does not change, but its reason does: **no release contains the merged work yet** (0.34.0, 2026-11-16, is still
newest). Re-run this question when 0.35 is cut: at that point the shim and the `--chat-template` workaround become removable rather
than papered over, and the ROCm-10 platform migration is the only remaining cost.)*

What it would cost is already measured by `notes/upstream-0.34-audit.md`, and the answer was not our code: **18/18 plugin
pieces attach and the import is clean**, one patch (`spec:mtp`) lost its target -- but the 0.34 wheel is `+rocm100` and
pins `torch==2.13.0+rocm10.0.0` plus the gfx1201 SDK packages off AMD's index, while this box runs a **ROCm 7.2 python
userspace on a ROCm 10.1 system and a 7.1.9 KMD**. That is a platform migration, multi-GB, not a pin bump; and the audit
already cost us once (the `bin/vllm` console script vanished with the clone's `pip uninstall` and bit the first relaunch --
now guarded in pre-flight). Priced there too: 5-30 min of downtime for a smoke pass, 3.5-5 h across two windows for a
paired publishable run, with `--block-size` 16 -> 64, KV-after-graph-capture sizing, MTP acceptance and a paired GSM8K all
needing re-measurement.

**So: stay on `0.32.0+rocm723`, and spend the next windows on `AITER=1` and `NSEQ=64`** -- both are arms on the pin we
ship. Move the pin when the thing that justifies it lands (native `qwen4_moe` merged, or an AMD recipe that requires the
newer `amd-aiter` 0.1.28 line and a ROCm-10 python side), and then run the audit's launch protocol, not a fresh evaluation.

## The 2026-12-05 sweep: what moved while we slept -- two of these change our plans

* **`vllm#71659 [Model] Add Qwen4 MoE` is MERGED** (2026-12-04T17:23Z, +5,437/−836, 95 files). Native `qwen4_moe` is in main.
  It also brought things we hand-rolled: `vllm/renderers/qwen4.py` (+169), `vllm/parser/qwen4.py`,
  `vllm/reasoning/qwen4_engine_reasoning_parser.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py`, a Rust tiktoken renderer,
  and `tests/models/qwen4_exp/test_qsa_amd.py` (+171). Follow-on `#71879 [Model] Qwen4: native Python tokenizer, no
  trust-remote-code` (+2,097) is open. **Our shim's reason (the arch-name gap) and our `--chat-template` workaround (G8) now have
  an upstream sunset date** -- but no *release* contains them yet (0.34.0 is still the newest, 2026-11-16), so the pin decision
  stands with corrected reasoning: "no release carries it yet", not "the PR is open".
* **A merged NVFP4 QSA store kernel exists: `vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` (+561, from #71659).**
  `qsa_store_nvfp4_cache` = "Write post-RoPE K or V as packed E2M1 plus one E4M3 scale per 16 values", and it is **pure Triton**:
  `scale = clamp(amax/6, 2^-9, 448)` as e4m3, non-finite block -> scale byte `0x7F` with zero codes, page dim
  `head_dim//2 + head_dim//16`. Our P1 contract is **validated bit-for-bit** (a parity check against upstream's
  midpoint-comparison form, 4,011 samples plus exact ties, now lives in `tests/test_nvfp4_kv.py`), and we adopted its two deltas
  (upper clamp 448; NaN -> 0x7F). Consequence for G18: **P3 is no longer a design task, it is a port of a merged kernel**. P4 (the
  reader) is still ours -- upstream's reader is FlashInfer PrimTS, NVIDIA-only.
* **Upstream main's AMD QSA now accepts fp8 natively -- and ships a 3-4 bit KV format with RDNA4 kernels: Octave.**
  `amd/qsa.py` on main: `_QSA_CACHE_DTYPES = (auto, bfloat16, fp8, fp8_e4m3, octave_k3v4, octave_k3v3, octave_k3v3_compact)`.
  `docs/design/rocm_octave.md`: 3-4 bits per value with **native HIP kernels on RDNA3/CDNA3/RDMA4** (WMMA on RDNA4,
  `rocm_octave_rdna4_attn.py`), slot bytes per (token, KV head) = **196 B at 3.06 b/value, 216 B at 3.38, 248 B at 3.88**;
  decode, **MTP verification** and short continuation chunks run the split-KV decode kernel over the packed cache, and it
  composes with QSA (QSA's `customize_spec` delegates to the Octave backend). **This competes head-on with G18:** our NVFP4 pages
  are 144 B per side = **288 B per K+V token/head at 4.5 b/value** -- more bits, but a *bigger* cache than Octave's 248/216/196 B,
  and Octave's kernels already exist while ours are still to be written. None of it is in our pin (which has only `turboquant_*`
  dtypes, and our QSA backend refuses those). Recorded decision point: before writing `r9k_qsa_attn_f4`, weigh "port a merged
  Triton writer + write our own 4.5-bit reader" against "chase a newer wheel for a 3-3.9 bit KV that already has RDNA4 kernels".
* **G22 (DFlash2) gained two witnesses, one on our exact card.** `harsha-gouru/qwen4-vk` (created 2026-12-04) is a standalone
  C++17 + Vulkan 1.3 engine for **one R9700 32 GB**: 41 GLSL compute shaders using RDNA4 Wave64 subgroups and
  `VK_KHR_cooperative_matrix` WMMA, packs the official `Qwen4-35B-A3B-FP8` safetensors into GPU-native NVFP4/FP8 weights, keeps the
  Layer-1 Engram n-gram table mmap'd on CPU (0 GiB VRAM), and wires **both `RadixArk/Qwen4-35B-A3B-Dflash2` (the same pack we
  probed) and the official 1-layer MTP** for "lossless speculative decoding", with a two-tier RAM/SSD KV store.
  `mxfp0/Qwen4-35B-A3B-NVFP4-RTX-5090` runs the same drafter under SGLang. Upstream's aux-state capture (`#66787`) is still open
  (now +435/−10) and **still nvidia-only**.
* **ROCm/RDNA4 work active the same day, several on our hot paths:** `#61848 [ROCm][Distributed] Enable custom all-reduce on RDNA4
  over PCIe peer-to-peer` (+386/−23, updated 12-04) -- we boot `disable_custom_all_reduce=True` and carry our own `r9k_ar`/
  `r9k_ar4`; `#71992 [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter`; `#64325
  [ROCm][Perf] Defer GDN spec decode state stores in the Triton MTP kernel` (+403) -- the spec-decode/GDN state machinery sitting
  under our G11 drift; `#66130` FlyDSL MXFP4 (open, +2,756); `#69191 [ROCm][Attention] FlyDSL FP8 extend kernel` (+1,458);
  `#52869` AITER MoE dispatch for gfx12; and **#71689 MERGED: `[ROCm][CI] Add GPQA eval entries for gfx1151 and gfx1201
  (R9700/Navi48)`** -- upstream CI now names our GPU.
* **A 3-line bugfix in an area we already patch:** `#71999 [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head`. Our pin's
  `amd/mtp.py:409` really does build `ParallelLMHead(...)` with no `quant_config`; we are not exposed the same way because the
  plugin substitutes its own head (boot log: `r9700: MTP draft LM head -> mxfp4 shadow (62080 x 2048 per rank)`). Anyone reopening
  MTP or G22 should read this before blaming MTP for pool cost.
* **New R9700-specific projects (created 2026-12-04/05, witnesses not adoptions):** `harsha-gouru/qwen4-vk`,
  `anpao47/qwen4-35b-a3b-r9700-opt` (llama.cpp Vulkan RDNA4 kernel fusion, "4-gate certification" promotion gates,
  `-ctk q8_0 -ctv q8_0` KV, `--spec-type draft-mtp`, Engram Q8_0 in CPU RAM), `muhammadn/amdgpu-rs` (a Rust amdgpu driver for the
  R9700), `NeuralNotwerk/vllm_r9700_mod`. Still active: `kr4ckhe4d/local-llm-benchmarks` (★19),
  `drwolfen/deepseek-v4.1-flash-r9700-affinity` (★7). Two of them keep the Engram/n-gram table in host RAM -- the same choice our
  `plebudget` pre-flight exists to keep honest.

## SealKV (Dao-AILab, read 2026-12-13): the third option at G18's decision point, and why it does not close it

**The question asked:** can `Dao-AILab/sealkv-kv-quant-inference` solve our KV problem? **The answer: no -- it is an H100 CUDA
project, and the part we would have to port is exactly the part G18 already knows is ours.** What it does buy us is a reference
and one cheap experiment. Cloned at `37c72bb` (46 MB, Apache-2.0, arXiv 2612.02036).

**What it is.** KV cache compressed to 2-4 bits/value with no calibration: a randomized Hadamard transform, per-block
block-mean subtraction (BMS), then CPTC -- a trellis code whose Viterbi search codes a whole 128-value token jointly. The first
128 tokens (sink) and the newest 256 stay BF16; everything between is sealed in 16-token blocks and **never decompressed to
HBM** -- the fused kernel reconstructs values in registers inside attention. Widths `KxVy` carry their metadata: K4V4 = 4.41
bits/value, K3V3/K4V2 = 3.41, K2V2 = 2.41. Ships fused CUDA decode kernels, Triton rotation kernels, and a vLLM plugin.

**Where it lands against our three KV facts.** Our problem is gate G17/G18: this checkpoint is QAT'd for a native NVFP4 KV,
our pin's AMD QSA accepts only `auto`/`bfloat16` (`models/qwen4_exp/amd/qsa.py:70`, re-read today), fp8 runs only through
`R9K_QSA_KVF8=1`, and the remaining work is a P3 writer (a port of upstream's merged Triton kernel at
`amd/ops/qsa_prepare.py:123 _to_dst_dtype`) plus a **P4 reader in HIP that nobody else has written**.

| What SealKV gives | What it costs us here |
|---|---|
| 4.41 b/value at KL 1.6e-3, against **NVFP4's 1.34e-2 at the same 4.50 b/value** -- their own table, and on `Qwen3-Coder-30B-A3B`, an A3B MoE like ours: SWE-bench 22.6 vs NVFP4's 18.6 | Our checkpoint is **QAT'd for NVFP4**, so their post-training NVFP4 number may not transfer. Unmeasured either way |
| A fused reader that reconstructs in registers and adds the block mean as one term per block -- a design for our `r9k_qsa_attn_f4` | The reader is **5,436 lines of CUDA** (`k2v2/k4v2/k4v4_decode.cu`) built on `cp.async` (80 uses), TMA/`TensorMap` (35), `ldmatrix` (44), `mma.sync`, and 45 inline-PTX blocks. gfx1201 has none of those four |
| Rotation kernels are **Triton** (`sealkv_vllm/rot_kernels.py`, `tl.dot` bf16) and prefill falls back to SDPA (`SEALKV_PREFILL_ATTN=sdpa`) -- both run on RDNA4 | The trellis encoder is CUDA-only as shipped: "the Triton trellis encoder is not bundled" (`sealkv_vllm/modes.py`) |
| `sealkv_hf`: a pure-PyTorch fake-quant that hooks an unmodified HF model or vLLM engine, parameterised by `head_dim` (`walsh_hadamard(n)` is general) | -- (this is the cheap experiment, below) |

**Four things that do not fit, each measured rather than argued.**

1. **Zero ROCm anywhere.** `grep -ril "rocm\|hipify\|gfx12\|amd"` over the whole tree: **no file**. Requirements pin
   `vllm==0.16.0`, CUDA 12.8, "one NVIDIA H100 (`sm_90a`)".
2. **`head_dim` is hard-wired to 128 in the served path** (`sealkv_vllm/backend.py:226`: `assert x.dtype == torch.bfloat16 and
   x.shape[-1] == 128`; `rot_kernels.py`: `D = 128`, Hadamard(128)). **Ours is 256** (`config.json: head_dim = 256`,
   `num_key_value_heads = 2`). The fake-quant path takes any width; the kernel path does not.
3. **It leaves vLLM's paged pool.** "The backend keeps the KV in its own per-request stores, not in vLLM's paged pool"
   (`--sealkv-pool-bytes-per-tok` defaults to **1**), and the documented engine flags are `enable_prefix_caching=False,
   enable_chunked_prefill=False`; the backend raises "chunked prefill split a sequence". **This box runs both ON**
   (`prefix_caching=True, chunked_prefill=True` on the live launch, `~/logs/setup-154926.log`), and what prefix caching is
   worth here is measured, not assumed: `tools/prefix-replay.py` over 6,560 calls / 581.9M prompt tokens says **98.2% of
   prompt tokens are already resident**, and the endpoint reports `cacheRead` for **99.1%** of them (p50 in the 30k tier,
   p99 245,792). SealKV's per-request store has no cross-request reuse at all. That is a bigger prefill regression than any
   KV saving on this traffic.
4. **No QSA, no MTP.** The patch asserts `attn_type == AttentionType.DECODER` and installs a full-attention spec; it knows
   nothing of Qwen4's QSA indexer (`qwen4_exp/{nvidia,amd}/ops/qsa_*.py`, our `compat/qsa_kvfp8.py` / `qsa_kvf4.py`), and
   Octave -- the competitor recorded above, in the 2026-12-05 addendum -- explicitly runs "decode, **MTP verification** and
   short continuation chunks". SealKV's
   tree has no `spec_decode`/`mtp`/`draft` string at all, and this stack runs DMTP.

**The capacity arithmetic, which is the part that decides it.** G18's measured cell (dummy weights, TP4/32k/eager):
**7,620 -> 5,110 B/token/rank**, pool **2,509,549 -> 3,742,105 = x1.49**, of which "the format accounts for 2,240 of the
2,510 observed". Split that cell into the K/V slice and everything else -- GDN state plus the bf16 indexer caches, which no
KV format shrinks. Two splits are defensible and both are quoted:

* **back-checked**: all 2,510 B of the observed delta is format -> K/V = 5,737 B, rest = 1,883 B. This one reproduces the
  measured nvfp4 cell exactly (5,110 B, x1.49), so it is the primary column.
* **conservative**: only the 2,240 B the note attributes to format -> K/V = 5,120 B, rest = 2,500 B. It reads x1.42 against
  the measured x1.49, i.e. it under-reads by exactly the 270 B that cell leaves unexplained.

Projecting each format onto those splits (bits/value scales the K/V slice only; **a projection, not a measurement**):

| Setting | bits/value | B/token/rank (back-checked / conservative) | pool vs today's fp8 |
|---|---:|---:|---:|
| today, fp8 (`R9K_QSA_KVF8=1`) | 8.0 | 7,620 (measured) | x1.00 |
| **our NVFP4 path** | ~4.5 | 5,110 (measured; formula 5,110 / 5,380) | **x1.49** (formula x1.49 / x1.42) |
| SealKV K4V4 | 4.41 | 5,045 / 5,322 | x1.51 / x1.43 |
| SealKV K3V3 | 3.41 | 4,328 / 4,682 | x1.76 / x1.63 |
| SealKV K2V2 | 2.41 | 3,611 / 4,042 | x2.11 / x1.89 |
| Octave k3v3 compact (upstream main, RDNA4 HIP) | 3.06 | 4,077 / 4,458 | x1.87 / x1.71 |
| Octave k3v4 | 3.88 | 4,665 / 4,983 | x1.63 / x1.53 |

**The conclusion is in the last four rows.** At 4 bits SealKV is a wash against the NVFP4 path we are already building
(x1.51 projected vs x1.49 measured -- 4.41 against ~4.5 bits/value). Real headroom starts at K3V3, and there **Octave's
k3v3-compact beats it on BOTH splits (x1.87/x1.71 against x1.76/x1.63) at a narrower width (3.06 against 3.41 bits/value),
with kernels that already exist on RDNA4 and a backend QSA delegates to.** SealKV's one clear win is K2V2 (x2.11 against
Octave's x1.87, +13%), and K2V2 is their weakest accuracy setting
(-3.81/-2.35/-0.37 points on Qwen3-4B/-8B/-14B) -- bought with a full CUDA-to-HIP rewrite of 5,436 lines of read path and a
re-derivation of the codec at head_dim 256.

**So: four things worth taking, none of them the engine.**

1. **Their fixtures are a reference for our P4 reader**: `tests/fixtures/trellis_triton_K{2,3,4,6}_T{64,128}.json` plus
   `sealkv/trellis_ref.py` (CPU) and the bit-exact `cuda` encoder backend. Our reader needs something to be checked against;
   this is one, at zero cost.
2. **The fused-reader design** -- reconstruct in registers, block mean as one term per block, never write a decompressed
   cache back to HBM -- for `r9k_qsa_attn_f4` in `kernels/r9k_qsa.hip`. Their "Hopper bottleneck" note (fewer payload bits
   cut HBM traffic but not the number of shared-memory lookups, so speedup flattens below 4 bits) is a warning about the
   shape of our own reader, and Trainium4/Rubin's native CPTC datatype tells us what the lookup costs when it is free.
3. **The KL-vs-bits ladder as a method** for G18's P5: they already publish NVFP4 at 4.50 b/value on the same axis
   (KL 1.34e-2), so our ladder gets a published point to sit next to instead of only its own.
4. **One cheap experiment, no kernels: `sealkv_hf` fake-quant on OUR checkpoint.** It hooks an unmodified model, takes
   `head_dim` as a parameter (so 256 is in range even though the kernel path pins 128), and simulates widths the fast
   kernels do not carry. Run at K4V4/K3V3/K2V2 against our fp8 KV it answers the one question their table raises and we
   cannot: **does a QAT'd-NVFP4 checkpoint care that SealKV beats NVFP4?** If the answer is "yes, by more than a point",
   SealKV earns its port; if "no", G18's P3+P4 stands and SealKV is a citation.

**Where it leaves the recorded decision point** (the 2026-12-05 addendum above): the choice was "port a merged Triton writer
+ write our own 4.5-bit reader" against "chase a newer wheel for a 3-3.9 bit KV that already has RDNA4 kernels" (Octave).
SealKV is a third option and it loses to both on this box: Octave's kernels already exist **on RDNA4** and compose with QSA,
and SealKV's do not exist on any AMD part, do not compose with QSA, and cost us the prefix cache. **Decision: SealKV is a
reference and a fake-quant experiment, not an adoption.**

## What `Maxrio9/Qwen4-Basalt-NVFP4` is, and the four things worth taking from it (read 2026-12-04)

**First, the honest answer to "should we use it": no -- it is not an engine we can run.** It is a **recipes + receipts repository**
(2,641 files, of which 2,592 are receipts) for **Basalt** (`jesdga95/basalt`: 2,768 stars, MIT, C++/CUDA, created 2026-10-06,
pushed the same day I read it). Basalt is a *Blackwell-only* engine: "built specifically for NVIDIA Blackwell (`sm_120`/`sm_121`) +
CUDA 13.0+ ... Pre-Blackwell Ampere, Ada, and Hopper GPUs are not supported". There is no ROCm path, so it is a witness and a
methodology source, not an engine candidate. (Qwen4 support landed in Basalt upstream the same day: PR `#1263`, 32 commits,
+16,284/-396, merged 2026-12-04.)

**1. Same checkpoint, real concurrency curves -- the c16 plateau lens we were missing.** `gate_pass.json` publishes per-card
numbers at c1/c4/c8/c32/c64, e.g. RTX PRO 6000 96 GB: c1 329.32 e2e / 493.03 decode, c8 551.71 e2e / **1,215.40 decode**, c32 624.63
e2e / 1,707.09 decode, c64 **678.53 e2e / 2,114.45 decode**, 37,306 MiB peak, 0 OOMs. Two lessons:

* They report **e2e and decode separately**. Our `probe32` numbers are e2e, so prefill dilution is inside them; at c8 their decode
table is 2.2x their e2e table. Any comparison of our c16 aggregate (~840) to their c64 e2e (679) must say which one it is.
* Their e2e grows only **1.23x from c8 to c64** while decode grows **1.74x** -- i.e. even a much cheaper engine saturates on the
prefill/step side. That is evidence our c16 plateau is *step cost* (G15), not merely a batch cap, and it is the second independent
witness for that reading (the first being Radiance's x1.55-to-c64 curve).

**2. `--kv int8`, not 4-bit KV -- even on a card with native FP4 tensor cores and an NVFP4 weight pack.** Every verified Basalt
recipe passes `--kv int8`. Their pack is NVFP4 *weights*, not NVFP4 KV. So the checkpoint being QAT'd for NVFP4 KV (our G17) does
not mean the fastest known serving stack uses NVFP4 KV. That does not close our G18 (int8 and fp8 are both 8-bit; their choice may
simply be what their kernels support), but it does mean "4-bit KV is obviously the win" is not a fact anyone has demonstrated on
this checkpoint. Recorded as a counter-witness next to our measured +49.1% *allocation* gain, which is capacity, not speed.

**3. There is an official-shaped NVFP4 weight pack, and it is in the arch our shim exists for:** `RadixArk/Qwen4-35B-A3B-NVFP4`
(35 files, `architectures: ["Qwen4MoeForConditionalGeneration"]`, has `hf_quant_config.json`). Two consequences: our shim's
`qwen4_moe -> qwen4_exp` mapping is the confirmed shape for future packs, and **gate G6 (`hf_quant_config.json` draft path) now has
a real target to test against** instead of a hypothetical. Do not confuse this with our pack (`Qwen/Qwen4-35B-A3B-FP8`): it is
NVFP4 **weights**, and RDNA4 has no fast NVFP4 linear path in our pin (`vllm#66130` adds MXFP4 via FlyDSL, still open, and MXFP4 is
not NVFP4). Downloading it to "see" would cost ~30 GB and buy nothing today.

**4. Their verification discipline is the standard we should copy, and it is cheap to state.** Every promoted recipe must satisfy:
stock factory clocks with NVML telemetry across the timed arms; **100% bit-exact greedy token-ID parity at `temperature=0` against
both a pinned control build and its own `--spec 0` baseline, at c=1 AND concurrently at c=4/c=8**; cold matched A/B/A (or A/B/B/A)
brackets so a candidate must beat both flanking control legs; and clean-release separation (receipts and SHAs in, private
calibration data out). Note what that parity gate is: correctness **under concurrency** -- which is exactly the gate our own
2026-10-04 Radiance run showed Radiance failing (18/900 bad at conc 9, 21/960 at conc 16) while nothing they published tested it.
They also carry a **quantization-quality ladder** we should steal for G18 P5: per prompt class (code / prose / structured, and 8k
variants) they record `ppl`, `kl_mean/kl_p95/kl_max`, `top1_agree`, `ppl_ratio_vs_reference` and `greedy_prefix_match` against an
fp16 reference -- e.g. their int8 KV arm: `kl_mean 0.026`, `ppl_ratio 0.985`, `top1_agree 0.934-0.961`. Our `MODE=answers` 14-probe
gate is coarser than that, and for an fp4 KV decision we want their shape.

One hygiene trap of theirs that maps onto us: their engine's `--answer-room auto` silently cut reasoning at 200 tokens and forced a
full 8,392-token re-prefill per request, distorting TTFT and decode tok/s -- so they require `--answer-room 0` for benchmarks. Our
analogue is `reasoning_effort` (G13) plus our own probe-length clusters in the request journal: a benchmark that does not pin the
reasoning setting is measuring the wrong thing.

## The drafter that actually scales on this architecture is not MTP: it is DFlash2 -- our pin already ships the loader, and one config-level line refuses it (gate G22, opened 2026-12-04, settled on CPU with zero GPU and zero weight download)

Found while reading `Maxrio9/Qwen4-Basalt-NVFP4` (the next section says what that repo is). It matters because of what G21 just
measured: **MTP depth is dead** (depth 2 buys 0% over depth 1; the reused MTP block's position-1 acceptance falls to 43.5%). The
receipts in the world that show big Qwen4 speculation numbers are not using deeper MTP. They use a different drafter.

**What exists, verified rather than believed:**

* `RadixArk/Qwen4-35B-A3B-Dflash2` (HF, created 2026-12-03): a drafter **trained for this exact target**. 395,158,784 parameters,
  one bf16 safetensors (~754 MiB), 5 causal GQA layers (16 q / 2 kv heads, head_dim 128), sliding window 2048, `block_size 8`
  = anchor + 7 proposals, selector rank 256 / top-k 16, `mask_token_id 248077 (<|MASK|>)`, aux target layers
  **`[19, 23, 27, 31, 35]`**, draft KV cache **5,120 B/token** at bf16, max positions 1,048,576. `library_name: sglang`,
  `architectures: ["DFlash2DraftModel"]`.
* Our pinned wheel **contains the whole drafter stack**: `model_executor/models/registry.py:636`
  `"DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM")`, the model file `model_executor/models/qwen3_dflash2.py`,
  and `v1/worker/gpu/spec_decode/dflash2/speculator.py` (Triton kernels -- not CUDA-only), dispatched in
  `v1/worker/gpu/spec_decode/__init__.py` by draft architecture. Our production boots say **`Using V2 Model Runner`** and our MTP
  drafter (`R9kQwen4ExpMTP`) already goes through that same speculator framework (`Capturing model for speculator...`). This is not
  another engine path; it is the path we are already on.
* The refusal, measured CPU-side (`EngineArgs(model=shim,
  speculative_config={"method":"dflash","model":<dflash2 config dir>,"num_speculative_tokens":7}).create_engine_config()`): the
  target resolves (`Qwen4ExpForConditionalGeneration`), the draft resolves (`DFlash2DraftModel`, and it even overrides the draft's
  1M max-model-len down to ours), then it dies at `vllm/model_executor/models/config.py:951-957`:

  ```
  NotImplementedError: Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers
  ```

**Upstream state: the fix exists, unmerged, with a map of every blocker.** `vllm#56088` enumerates five blockers to serving a
DeepSpec DFlash/DSpark drafter against `qwen4_exp` (filed for Qwen3.8-Flash-Next -- the same architecture as this pack), and
`PixelML/deepspec-qwen38-flash-next` (MIT) publishes the actual diffs: `01-model-runner-none-guard.diff`,
`02-dflash-speculator-anchor-layout.diff`, `03-qwen4exp-spec-method-allowlist.diff`, plus an 8 KB `adapter/adapter-overlay.patch`
and a `draft-config.json`. Checked against **our** pin:

| blocker (#56088) | on our pin |
|---|---|
| 1. V1 runner cannot prepare PLE inputs (`RuntimeError: PLE inputs were not prepared`) | **moot** -- we boot `Using V2 Model Runner` |
| 2. V2 runner subscripts a `None` `get_mtp_target_hidden_states()` | that accessor does not exist anywhere in this wheel (only `deepseek_v4*`), so not our blocker |
| 3. DFlash speculator raises on `sample_from_anchor=True` | present (`dflash/speculator.py:80`), but the DFlash2 pack's `dflash_config` has no such key -> not triggered |
| 4. `Qwen4Exp` spec-method allowlist omits `dflash`/`dspark` | **exactly the wall we hit.** Fix PRs: `vllm#56295` (needs-rebase), `vllm#66787` |
| 5. Adaptive verification structurally incompatible with GDN backends | only reached via `dspark`'s `enable_adaptive_verification`; skip adaptive verification and it does not bind |

And the part that is *not* a bug but a feature: the target must emit **auxiliary hidden states at the HyperConnection boundaries
the drafter was trained on**. `vllm#66787` (`[Model] Capture Qwen4Exp auxiliary states for PP speculative decoding`, open, 18
comments, updated the day I read it) is exactly that, and its own framing is the trap: the earlier capture "captured states that do
not match the HC-mean inputs used to train the DFlash2 drafter" -- a wrong capture does not crash, it silently halves acceptance.
Its independent validation is the number that makes this worth a gate: official FP8 pack, DFlash2 K=4, 4x H200 TEP4, **mean
acceptance 2.59 / 2.69 / 2.74 / 2.75 at C1/C4/C16/C64** (three repeats, agreeing within +-0.03) versus **1.92 / 2.01 / 2.04 /
2.04** with the earlier wrong capture.

**Arithmetic against our own G21:** our MTP=1 accepted 44,162 / 55,138 draft tokens = **0.812 accepted per draft**, and depth 2
collapsed. DFlash2's reported ~2.6-2.75 accepted tokens per verify step is a differently shaped metric, but the direction is not
subtle: a trained 5-layer block drafter is roughly a 3x better drafter than this pack's single MTP layer. `PixelML` measured
`num_speculative_tokens=5` as fastest while `7` gave the highest accepted length and was **slower** -- the same lesson as our G21
(deeper is not better), on a drafter that is actually good.

**Why this is not a flag, and what it would cost:** aux hidden states from 5 HyperConnection boundaries on a target we tune
through a plugin; a 395M bf16 drafter's weights plus 5,120 B/token of draft KV; graph mode unknown (PixelML's receipts are eager,
c=1, one boot per arm, and they say so). And spec decode on our GDN/PLE stack is exactly the machinery behind the G11 drift: our
pin has `--use-replayssm`, but RecoverSSM ops exist here only for `kimi_k3` -- Qwen4Exp's RecoverSSM is the open `vllm#58863` (39
comments). So any drafter arm re-runs the drift gates (`ple_history_gate`, `MODE=answers` at depth), not just a throughput table.
For whoever builds it: `vllm#70677` (`[Feat][AMD] dflash2: UltraQuant DFlash2 draft backends and verify decode`) and `vllm#71185`
(`DMTP: native MTP first token + DFlash2 block drafting`) are open work in the same space.

**Staged plan (each step falsifiable; only S2+ needs the box):**

1. ~~S0: does our pin contain the drafter, and where does it refuse?~~ Done, pinned by `tests/test_dflash2_support.py`.
2. S1: read the three diffs + the adapter overlay against this wheel; decide whether `r9700_vllm` can carry them the way it already
   carries `mtp_allowlist` (`r9700_vllm/spec/mtp_rocm.py` patches `SpecDecodeBaseProposer.__init__`).
3. S2: dummy-weight boot with the drafter (`--load-format dummy`) to find the *next* blocker without paying a real load.
4. S3: real load, measure **accepted tokens per verify step** (not accept rate -- PixelML's own correction: mean accept probability
   is not the accepted-prefix probability) at c1 and c16.
5. S4: only then compare throughput, and re-run `MODE=answers` + `ple_history_gate`; the launch decision stays what G21 said unless
   the drift gate says otherwise.

**S1 done (2026-12-05, CPU only -- no window), and the wall is much lower than the PR diff suggests.**
Read #66787's actual hunks and probed this wheel. Upstream's capture is ~50 lines in the decoder layer
(`_hc_stream_mean`: `hidden_states.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)`, taken at the layer entry so it is
the *previous* layer's output at native width, and **before** this layer's PLE addition) plus ~40 lines in the model, most
of which is **PP plumbing we do not need at PP=1** (slot keys, `pack_local_aux_hidden_states`,
`supports_aux_hidden_states_over_pp`, `spec_decode_needs_target_embed`).

What this pin already has (measured, not inferred):

| piece | state in `0.32.0+rocm723` |
| --- | --- |
| runner enables aux for our method | `v1/worker/gpu/model_runner.py:299-307` -- `use_aux_hidden_state_outputs = True` for `("eagle3","dflash","dspark","extract_hidden_states")` |
| aux layer ids come from the drafter pack | `get_eagle3_aux_layers_from_config` reads `dflash_config.target_layer_ids` and adds **+1** (capture-after semantics). Probed with the real pack: `[19,23,27,31,35]` -> **`(20,24,28,32,36)`** |
| speculator consumes them | `dflash/speculator.py:383-385`: `combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))` -- matches the pack's `fc` of `5 x 2048 -> 2048` |
| target declares the interface | `amd.model.Qwen4ExpForConditionalGeneration.supports_eagle3` is **already `True`** (via MRO) |
| drafter-side quirks | already ours: `r9700_vllm/models/dflash.py` (230 lines, registered over the stock arch; fp8-drafter fused context-KV dequant, `R9K_DRAFT_W4` MXFP4 option) |

What is missing -- three pieces:

1. the allowlist (`model_executor/models/config.py:951`): 2 lines, same shape as our `mtp_allowlist`;
2. `amd/model.py` decoder layer: emit the HC-stream mean at capture layers. **We do not need upstream's 4-tuple
   surgery**: the HC-mean can be computed from the layer's *incoming* `hidden_states` argument (which *is* layer L-1's
   output -- pre-mix, pre-PLE), so a wrapper keeps the existing 3-tuple return and the model loop stays untouched;
3. the inner model must collect the aux list and return `(hidden_states, aux)`, and the layer set must be settable. We do
   **not** need `EagleModelMixin` inheritance: the `isinstance(holder, EagleModelMixin)` assert lives inside the protocol's
   *default* `set_aux_hidden_state_layers`, and we already register our own arch class
   (`R9kQwen4ExpForConditionalGeneration`, `r9700_vllm/models/qwen4_exp.py:349`), so overriding that method on our
   subclass bypasses the assert cleanly. Measured: `amd.model.Qwen4ExpModel.__bases__ == (Module,
   TorchCompileWithNoGuardsWrapper)` -- no mixin today, which means booting `dflash` after only patching the allowlist
   would die on that assert.

Verdict: **carriable by the plugin**, roughly 120-180 lines plus tests, using two mechanisms already in the repo
(per-instance installers like `_qsa.install(self)`, and class swaps like the PLE embedding hook).

Two traps to keep in front of us:

- **the capture source is drafter-specific.** #66787 says DFlash2 was trained on the **HC-stream mean**; PixelML's serving
  README says the opposite for their DeepSpec DFlash -- "the learned HC contraction must never be replaced by a raw
  HC-stream mean". Different drafter, different capture; mixing them halves acceptance *silently* -- exactly the failure
  #66787 documents for the earlier PP relay (2.59/2.75 vs 1.92/2.04 accepted tokens).
- **aux is not free**: 5 x 2048 x 2 B = 20 KiB per token of extra outputs every step (~168 MB transient at an
  8,192-token batch), on top of the drafter's 5,120 B/token KV and 754 MiB of bf16 weights, and it changes what CUDA
  graphs capture. Re-measure KV pool and graph pool in S2 -- do not assume the current `2,899,840`-token pool survives.

S2 needed the drafter weights (754 MiB from HF, `RadixArk/Qwen4-35B-A3B-Dflash2`) and a boot window -- **both happened**
(2026-12-05, fetched with `tools/hf-lfs-fetch.sh`, sha256 against the Hub LFS oid).

**S1b built the same day (no window): the plugin now carries both halves, and the CPU probe clears config.**

- `r9700_vllm/utils/auxcapture.py` -- vLLM-free on purpose, because the risk in this feature is not the monkeypatch, it
  is *which tensor* the drafter was trained on and *in what order* they are handed back. `hc_stream_mean` is upstream's
  expression verbatim; `AuxCapture` keeps the pack's concat order (the drafter's `fc` was trained as `fc(cat(aux))` in
  **its** order, not engine order), refuses out-of-range/duplicate ids, and raises if a step captures fewer or more
  states than asked -- the drift detector for a wheel whose layer loop moved.
- `r9700_vllm/spec/dflash_target.py` -- the AMD-side capture. Wraps each decoder layer's `forward` and takes the mean of
  the **incoming** `hidden_states` (that is layer L-1's output, pre-mix, pre-PLE), so the wheel's 3-tuple layer contract
  and its model loop stay untouched; wraps the inner model's forward into the `(hidden_states, [aux...])` tuple the
  runner asserts; refuses PP>1 rather than pretending to carry the relay.
- `r9700_vllm/spec/dflash_allowlist.py` -- admits `method=dflash` for Qwen4Exp (dspark stays out: its adaptive
  verification is incompatible with the GDN backends). It swallows stock's refusal **only** when an AST check proves
  that refusal is the last statement of `verify_and_update_config`; if a pin adds validation after it, the patch
  re-raises instead of skipping checks. Pinned against this wheel's actual source.
- Overridden on both R9k arch classes: `set_aux_hidden_state_layers` (dodges the `EagleModelMixin` assert) and
  `get_eagle3_default_aux_hidden_state_layers` (raises -- a drafter fed guessed default layers is a silent
  half-acceptance bug, so the pack must ship `dflash_config.target_layer_ids`).
- `serve/native.sh`: `DFLASH=<dir>` (`DFLASH_N`, default 7 = the pack's block minus one), refusing `DFLASH`+`MTP`
  together and a dir without `config.json` before the cards are taken, and warning when graphs are on.

Measured on CPU with the plugin loaded (`load_format=dummy`, TP=1, eager): the config probe that used to die at the
allowlist now **passes** -- `Resolved architecture: DFlash2DraftModel`, draft max-model-len overridden 1048576 -> 8192,
`r9700: Qwen4Exp spec-method allowlist admits method=dflash`, and the scheduler warns
`max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings` (that warning is itself a lever:
chunked-prefill batch 2048 with 8 draft slots per sequence is tight, and it says so).

What is still unverified, and only a boot can say: that `install()` runs on the real arch classes, that the PLE/GDN
state paths survive a 7-token draft block on this family (upstream's Qwen4Exp RecoverSSM, #58863, is still open), that
the drafter's 754 MiB loads cleanly over TP4, what the pool/graph pool cost is, and -- the only numbers that matter --
accepted tokens per verify step and the drift gates. S2 is now one flag:

```bash
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k MTP=0 EAGER=1 DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 \
  EXTRA='--load-format dummy' bash serve/native.sh
```

Tests: `tests/test_aux_capture.py` (new: the mean, the order, the layer-0 case, every failure path, the AST fail-closed
rule including against the wheel's real source) and 6 new checks in `tests/test_dflash2_support.py` for our own half.

**S1c (2026-12-05, still no window): the drafter pack is on the box, and its contract matches this wheel tensor-for-tensor.**

`~/models/Qwen4-35B-A3B-Dflash2` via `tools/hf-lfs-fetch.sh` (the generalized version of the Qwen4 fetcher, kept in
the repo now; installed on this box as `~/hf-lfs-fetch.sh`: Hub API through
the LAN proxy, bytes from `us.aws.cdn.hf.co` direct, sha256 against the tree API's LFS oid). 4 files, 753.7 MiB;
`model.safetensors` sha256 `50dd263e...dc9d` **matches the Hub LFS oid**; provenance sidecar `.r9700-fetch.json` sits next
to it. One fetcher bug fixed on the way: small non-LFS files answer `307 -> /api/resolve-cache/...` (a *relative*
Location on the same host), which LFS-shaped redirect logic turned into garbage -- relative redirects are now rebuilt and
fetched through the proxy, since huggingface.co:443 is not reachable from this box directly.

The checkpoint (81 tensors, **395,158,784 params, all BF16**, keys top-level `layers.N....`) is the **same generation** as
this wheel's DFlash2, which was the biggest unknown left after S1:

| pack tensor | the wheel's module that consumes it |
| --- | --- |
| `fc.weight [2048, 10240]` | `DFlashQwen3Model.fc`, whose width `_get_dflash_fc_input_size` computes as 5 x 2048 from **the same** `get_eagle3_aux_layers_from_config` our capture reads -- so the drafter's `fc` and our capture set (20,24,28,32,36) **cannot drift apart** |
| `candidate_selector.{predecessor,successor}_codebook [248320, 256]`, `.hidden_projection.weight [256, 2048]` | `CandidateSelector` (`selector_rank 256`, `selector_top_k 16`) -- a top-k edge scorer over the vocabulary, which is why DFlash2 is not just "a small transformer" |
| `layers.N.attention_conv.base_kernel [2,2,2048]`, `.kernel_projection.weight [512,2048]`, the same pair under `mlp_conv` | `DFlashGroupedConv` (`conv_kernel_size 2`, `conv_group_size 16`) |
| no `embed_tokens`, no `lm_head` (`has_embed_tokens: false`) | `maybe_share_target_embed` + `get_target_lm_head` in `dflash/utils.py` share the target's -- so this pack is only ever correct **against this target** |

TP4 config probe with the real directory: passes. `aux layers this boot will demand: (20, 24, 28, 32, 36)`,
`drafter fc in_features: 10240`. **The next blocker is therefore not the drafter's weights** -- it is this family's
spec-decode state paths (PLE/GDN; RecoverSSM for Qwen4Exp is still open upstream, #58863) and whatever the boot reports.

One thing this surfaced about how S3 must be read: the launcher defaults to `R9K_TARGET_LMHEAD=mxfp4`, i.e. the target's
own logits come from our **mxfp4 shadow head**, while the drafter shares the *stock* `lm_head` module
(`get_target_lm_head` grabs `language_model.lm_head`, which the shadow leaves in place). Verification then compares a
proposal scored in bf16 against an argmax taken from an mxfp4 head. Not incorrect, but it is a systematic difference at
exactly the comparison acceptance is measured by -- so **S3 runs an `R9K_TARGET_LMHEAD=off` arm** before any low
acceptance number is attributed to the drafter.

## G19 closed -- and it cost us a correction: this family's GDN recurrent state is **already float32**, so `MAMBA_SSM=float32` was a no-op (2026-12-04, stop 16:01:40 -> answering 16:31:05 = 29.4 min, three boots)

The premise we had recorded was wrong. It came from reading the generic calculator during the 0.34 audit
(`mamba_utils.py:104-110`, `_mamba_state_dtype` returning the conv dtype when `auto`) and assuming that was the path this model
takes. It is not. Settled CPU-side, no card touched:

    Qwen4ExpForConditionalGeneration.get_mamba_state_dtype_from_config(vllm_config)
      mamba_ssm_cache_dtype="auto"     -> ['torch.bfloat16', 'torch.float32']
      mamba_ssm_cache_dtype="float32"  -> ['torch.bfloat16', 'torch.float32']

**Conv state bf16, recurrent state f32, by default** -- we were already where Radiance's `state-cache-dtype: f32` puts them, and
our kernels accept either (`r9700_vllm/models/gdn.py:110,146`: `state.dtype in (torch.float32, torch.bfloat16)`). The boot logs
said so if you knew how to read them: the arm's first symptom was that the KV pool came back **byte-identical** (2,902,889) with
the same `Padding mamba page size by 0.76%`.

The arm was booted anyway, so the numbers are real and they close the hypothesis rather than defer it:

| gate | MTP=0 default | MTP=0 + `float32` | MTP=1 default | MTP=1 + `float32` |
|---|--:|--:|--:|--:|
| history gate (48 probes, depth 160) | 4/48 | **3/48** | 13/48 | **12/48** |
| effect gate `MODE=answers` REPS=6 | 14/14, m-w 0 | identical | identical | identical |
| scalpel @depth 64 / @192 (streams differing) | 0/16, 2/16 | 0/16, 2/16 | -- | -- |
| @16 aggregate | 835-841 | 834-846 | 1,238-1,262 | -- (pool 2,425,332 vs 2,428,333) |
| power (busy median) | 178 W | 181 W | 201 W | -- |

**What that buys us: nothing to adopt, and one fewer open question.** Radiance's f32 state is *parity*, not an edge -- so it comes
off the "what do they have that we don't" list. And the enabler hypothesis for MTP is dead: the drafter's movement (12-13/48 at
depth 160) is not a state-dtype artifact, because the state was already f32 in the runs that moved. The leading suspect stays what
`ROUTED=1` showed -- MoE top-k flipping at near-ties -- and G15 remains the route to it.

One plugin note from the same window: the dtype log line added to `onepage_state_dtype_from_config` **never fires for this
family**, because qwen4_exp sizes its mamba cache through `get_mamba_specs_from_config` (our `onepage_specs_from_config`). That is
why the boot looked silent about dtypes; the resolved dtypes are now printed on the path that actually runs, so the next person
does not have to boot three times to find out what a flag does.

## G21, measured: **MTP depth 2 buys 0% over depth 1**, and the per-position acceptance counters say why (2026-12-04, stop 15:31:22 -> answering 15:52:01 = 20.6 min, three arms in one window)

The question was "why aren't we running MTP=2", and the honest precondition was that **depth 2 had never been booted on this
family**. So it got booted, and to make the comparison worth anything the same window also re-ran MTP=1 and restored MTP=0 --
three arms, same day, same shape (`TP4 CTX=256k graphs`), same probe (`bench/probe32.sh`), same gates
(`~/logs/g21-mtp2.log`, `~/logs/g21-mtp1.log`, `~/logs/prod-35b-256k-mtp0-f.log`).

| | MTP=0 | MTP=1 | MTP=2 |
|---|---|---|---|
| @16 x300 aggregate | 835.1 / 839.2 / 840.9 | **1,261.6 / 1,238.1 / 1,257.6** | 1,228.4 / 1,246.6 / 1,236.0 |
| per stream @16 | 52.3-52.6 | 79.8-80.6 | 78.9-80.1 |
| @32 x300 / @32 x1200 | 835-845 / 824-826 | 1,260-1,266 / 1,290-1,300 | 1,238-1,252 / 1,287-1,292 |
| **power, busy==100 median** | **178 W a card** | **201 W** | **217 W** |
| KV pool | 2,902,889 | 2,428,333 (−16%) | 2,383,309 (−18%) |
| full-context concurrency | 11.07x | 9.26x | 9.09x |
| graph pool | 1.36 GiB | (1.56 in the earlier window) | 1.70 GiB |
| `MODE=answers` REPS=6 | agreement 1.00, 14/14 identical, moved-and-wrong 0 | **identical** | **identical** |
| history gate (depth 160, 48 probes) | 4/48 | 13/48 | 8/48 (gate says INCONCLUSIVE by its own rule: a control that already moved cannot be attributed) |

**Depth 2 does not pay, and the counters show the mechanism.** The engine exposes per-position acceptance
(`vllm:spec_decode_num_accepted_tokens_per_pos_total`), which is the number this whole question turns on:

* MTP=1: accepted 53,696 / drafts 66,133 = **0.812 tokens per draft**, all of it at position 0.
* MTP=2: accepted 66,483 / drafts 53,537 = **1.242 tokens per draft**, split **position 0 = 80.7%**, **position 1 = 43.5%**
  marginal -- i.e. **conditional on position 0 having been accepted, the second draft survives only 53.9% of the time**.

So the reused MTP block is roughly **half as good on its second iteration** -- which is what the wheel's own warning
(`config/speculative.py:1381`, printed at boot: "running multiple times of forward on same MTP layer, which may result in lower
acceptance rate") says without giving numbers. **A prediction of mine died here:** I had argued depth 2 could reach
`p + p^2 = 0.89 + 0.79 = 1.68` accepted per draft; measured is **1.24**, so the bound was ~35% optimistic, and the +0.43
accepted token it does buy is entirely eaten by the extra MTP forward and the wider verify slot: throughput **1% lower**
(1,228-1,247 vs 1,238-1,262, i.e. equal within noise), **power 8% higher** (217 vs 201 W), pool 1.9% smaller, graph pool 0.14 GiB
bigger.

**The more useful thing the window produced: MTP=1's answer-level verdict is clean.** The reason we are on MTP=0 is G11's
**answer movement** (13/48 at depth 160 vs 4/48 with the drafter off) -- a scalpel, not a verdict. Run through the verdict gate
(14 checkable questions, greedy, 6 repeats each), **MTP=1 is indistinguishable from MTP=0**: agreement 1.00, replies
bit-identical 14/14, `moved-and-wrong` 0. Same for MTP=2. What that says exactly: **at short checkable answers the drafter
costs us nothing measurable in correctness**, and its real cost lives in (a) 16% of the KV pool, (b) longer continuations
(where the history gate still moves 13/48), and (c) 23 W a card. That is a live production trade, not a settled one -- stated
below as a decision to make, not a decision made.

Still unmeasured and now low priority: `SPEC_EXTRA='"index_share_for_mtp_iteration": false'` at depth 2 (the reachable QSA
knob; with position-1 acceptance already at 43.5% and depth 2 at 0% throughput, the upside is small unless it *raises*
acceptance -- which is the only reason to spend a boot on it).

## G20, measured: `AITER=1` buys **nothing** on this model and pin (0%), and the window produced a different finding instead (2026-12-04, stop 15:06:53 -> answering 15:19:22 = 12.5 min)

Booted the production shape (`TP4 CTX=256k MTP=0 graphs`) with `AITER=1` and measured it against the **same shape re-run
immediately after the arm was torn down** -- a paired comparison on the same day, which is the only kind worth having here
(`~/logs/g20-aiter.log` vs `~/logs/prod-35b-256k-mtp0-e.log`).

| quantity | AITER=1 | baseline (no AITER, same day) | delta |
|---|---|---|---|
| `probe32` @16 x300 | 824.4 / 834.9 / 845.5 agg (per-stream 51.7-52.9) | 835.1 / 839.2 / 840.9 (52.3-52.6) | **0%** (inside noise) |
| @32 x300 | 840.7 / 846.3 / 848.3 | 835.3 / 845.1 / 837.2 | 0% |
| @32 x1200 | 825.8 / 826.2 | 825.8 / 823.5 | 0% |
| power, `busy==100` samples | median 178 W a card (min 153, max 191, n=268) | median 178 (min 155, max 199, n=266) | 0 |
| KV pool | 2,903,905 tokens | 2,902,889 | +0.03% (noise) |
| effect gate `MODE=answers` REPS=6 | agreement 1.00, replies identical 14/14, moved-and-wrong 0 | same | identical |
| depth curve (9k/33k/65k/131k) | prefill 13,342 / 14,098 / 13,566 / 12,166; decode 108.3*/99.7/100.6/98.2 | 13,866 / 14,485 / 13,708 / 12,268; 100.9/98.6/98.5/97.2 | prefill **-1..-4%**, decode within noise (*that 108.3 row produced only 14 output tokens -- short-output decode numbers are not trustworthy) |

What AITER actually attached: **nothing visible**. The `[aiter] import [module_aiter_core]` line appears in both boots (the
library imports regardless of the flag), the all-reduce dispatch is unchanged (`PYNCCL` chosen; `AITER_CUSTOM` present in
the potential list, not selected; our own `r9k_ar`/`r9k_ar4` installed either way), and the plugin registration line is
**byte-identical** between the two logs (`md5 430fb68b`, `patch:glm5next_rdna4` present 5x in both). **My in-window guess
that enabling AITER enlarges our own patch surface was wrong** -- the `glm5next on RDNA4: indexer:aiter-gate` and
`deepseek_v41 on RDNA4: prefill-logits:aiter-triton` lines print with the flag off too. The aiter-gated seams in the wheel
that could touch *this* model are `mamba/gdn/qwen_gdn_linear_attn.py:76`, `fused_moe/oracle/fp8.py:499` and the
`rocm_aiter_fusion` compilation passes -- and none of them moved a number, which is consistent with our plugin owning this
model's hot paths (`r9700::gdn_core`, our QSA/indexer kernels, our AR). **Consistent is not proven**: gate G15 (profile one
decode step) is what would say whether those seams are even on the path.

**Decision: the launcher default stays AITER off.** The arm stays in `serve/native.sh` because the reason for the null is
plausibly "this aiter build has no gfx1201 kernels on our hot paths", not "the flag is broken" -- it becomes worth re-running
when the RDNA4 AITER work lands (aiter#9015 decode crossover, #7558 fused_moe MXFP4) or when a pin bump brings the newer
`amd-aiter` line. A null measured in 12.5 minutes is cheap insurance against a claim in someone else's recipe column.

**The finding the window actually produced: our throughput is already at a plateau at c16 -- and this experiment does not
discriminate why.** With `--max-num-seqs 16`, `@32` and `@16` give the *same* aggregate (835-846 vs 835-841) while per-stream
falls 52.5 -> 38.9. Two readings, both open:

* **(a) the batch cap binds** -- at c32 the engine still runs batches of at most 16, so more requests cannot raise the
  aggregate, and `NSEQ=64` might;
* **(b) MoE weight bandwidth binds** -- single-stream decode is ~102 tok/s, so c16 = 840 is **8.2x of a possible 16x**; with
  256 experts/layer and 8 per token, batch 16 already touches up to 128 experts a layer and batch 32 would touch nearly all
  256, so weight traffic grows almost linearly with batch and aggregate flattens. Under (b) `NSEQ` buys nothing either.

The discriminator is the arm itself: boot with `NSEQ=32` (or 64) and see whether aggregate moves at all. Note what this does
**not** change: Radiance's c16 -> c64 x1.55 is still evidence their engine's step cost is lower (they are not at a plateau at
c16), which points at G15, not at our batch size. Power for this family also got recorded here for the first time: **median
178 W a card busy** -- the ~299 W median in `notes/context-256k.md` is the *other* family, do not compare across them.

## A fourth same-GPU witness (`WANAB3/r9700x2-extreme`): no concurrency data -- and our own 2026-10-04 Radiance run already has the concurrency numbers these forks do not publish (2026-12-04)

Verified rather than skimmed: created 2026-12-02, pushed 2026-12-04, 4 stars, Apache-2.0, a Radiance **2.4.0** fork (branch
`mod/r9700-extreme`), 2,374 files. Its stated target is different from machddev's: **"optimizes single-stream speculative decode
throughput of Qwen3.8-Flash-Next IQR-V4 (113.32 GiB) on 2xR9700 TP=2"** -- i.e. our *previous* production family, which makes
it directly comparable to our own Flash-Next receipts.

**Answer to "does it have concurrency data": no.** Every measurement is at **`max-num-seqs=2`** (one section at 1), single-stream
by construction; there is no c4/c8/c16/c32 sweep and no overload-correctness run. The "4-stream `hc==4` loads" in its notes is
wave-level parallelism inside one all-reduce kernel, not serving concurrency. What it does publish, honestly and with deltas:
greedy 256-tok average 286.37 -> **355.91 tok/s (+27% vs pre-mod, +24% vs stock Radiance 2.4.0)**; 16K/32K prefill
7,988 -> **9,288 / 9,255 tok/s (+16.3/+16.5%)**; 49-token TTFT 42 ms cold, ~30 ms warm; and a *lossless* harness we should
rate higher than the last fork's -- 5/5 bit-identical greedy SHAs, `r4d_selftest` 100%, `chain_scalar_audit` 0 new violations,
`0 of 921,600 bf16 differ` for a rewritten attention kernel.
It also gives away its own attribution for free, including negative results: `M=20480, n=384` reads are **already
VRAM-bandwidth-bound** (a multi-row batching attempt was reverted), GQA-12 decode kernels taken to **0 VGPR spills / 0 private
memory** earned **+19.7 tok/s (+8.6%)** on long-context QSA decode, AR gather batching **3.31x** (30.09 -> 9.09 us/call), and the
decode/MTP batch upload compacted 240 KiB -> 7.75 KiB. Two of those four land exactly on kernels we carry ourselves
(`kernels/r9k_qsa.hip`, `r9k_ar.py`/`r9k_ar4.py`).

**The concurrency numbers these forks skip, we already measured ourselves -- and they are not flattering in either direction.**
`notes/radiance-test-run.md` (2026-10-04, Radiance **1.0.4**, 2xR9700, our clients, same checklist as a stack release), Flash-Next,
two cards, 210 W / -42 mV:

| | radiance 1.0.4 | ours (v0.2.4, vLLM) |
|---|--:|--:|
| KV cache tokens | **489,544** | 183,202 |
| time to healthy | **82 s** | ~8.5 min |
| BetterBench combined decode | 72.6 | **97.3** |
| BetterBench TTFT p50 | **141 ms** | 463 ms |
| aggregate c1 / 2 / 4 / 8 | 48.7 / 76.0 / 106.1 / **143.2** | **87.8 / 108.8 / 116.9 / 113.8** |
| prefill 2k / 8k / 16k / 32k | 468 / 838 / 1,251 / 1,426 | **2,149 / 3,511 / 3,834 / 3,784** |
| 16-client 25-min soak | 72 served, 10.6 out tok/s, median 359 s | **239 served, 39 out tok/s, median 104 s** |
| **strict sanity under overload** | **18 bad / 900 (conc 9), 21 / 960 (conc 16)**; 0/40 at conc 1 | **0 / 900, 0 / 960** |
| GSM8K 1,319 (conc 1) | 95.83% | 95.60% |

Read it exactly: Radiance 1.0.4 won startup, TTFT and KV size; we won decode at every concurrency level, prefill by ~3-4x, and
the soak by ~3x -- and **its two failures were correctness under concurrency** (wrong numbers appearing only at conc 9/16, with
the lossy `wht6` all-reduce wire partly, but not wholly, explaining it). Neither 2026-12 fork publishes anything that would
close that gap: both benchmark at `max-num-seqs` 2-16 and neither runs a strict-sanity-under-load test. So if switching engines
ever comes back to a vote, **the gate is overload correctness (strict sanity at conc 9/16 + a 25-min mixed soak), not another
throughput number** -- and `tp-wire: exact` (which both R9700 forks do use) is the setting that reduced those failures to 1/180
and 5/160 in our 2026 run, still not zero.

That run also carries the sharpest bandwidth lesson we have on this GPU generation, and it is Radiance's own: on an 8-card try with
`expert_tiered`, only 45% of the expert plane was resident and single-stream decode fell **152 -> 42.6 tok/s (28%)**, with
concurrency unable to hide the host streaming (56 at eight streams against 405). Same wall our G15 is hunting.

## A third same-model witness: `machddev/radiance-r9700-qwen4` (Radiance 2.4.1 tuned for 2×R9700, TP=2) -- and the one flag in its losslessness recipe we do not have (2026-12-04)

Verified rather than skimmed. The repo was **created 2026-12-04T12:02:55Z and pushed 53 s later**; it is a full import of
**Radiance 2.4.1** (upstream `codeberg.org/StillDeadcode/radiance`, HTTP 200; its own history runs through "Radiance 2.4.1"
and "radiance 2.4.0: new models and quantisation paths" on 2026-11-29) plus **two** tuning commits: 45 files,
**+3,939/-424**. Every file the README names was actually touched -- hyper-connections `r4d_hc_bf16.hip` +701/-179, DFlash2
wiring `qwen4_dflash2.h` +247, `r4d_fp8_layout.cpp` +129, `r4d_rows.cpp` +88, MoE `r4d_moe.hip` +73/-21, all-reduce
`r4d_ar_entry.hip` +41/-5, the paged-attention kernels +8/+4/+57, `gemm_8a8_prefill` +39/-38. It ships **raw JSON receipts**
(`benchmarks/data/*.json`), not just figures, so the numbers can be read instead of admired.

**What they actually run is not the FP8 pack as shipped.** Their recipe converts it to a `.rad` with: routed/trunk/shared
experts in **rotated int8** (`rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search` -- Hadamard-rotated
int8, no fp4 hardware needed); `qsa_qk`, `ple_key`, `ple_value` in a bit-exact **bf16x12**; hyper-connection matrices native
bf16; `lm_head` int8; and an MTP draft head as **2-bit candidate head + exact top-8 rerank against `output.weight`**. The
PLE n-gram table is kept **verbatim in host RAM** -- the same 19 GiB-class table we pin (`ngram-placement: ram`) -- and the
vision tower goes to host RAM too (`vision-tower-placement: ram`, matching our `MM_TP_MODE=data` finding). Serving: **bf16 KV
with f32 GDN state**, `tp-wire: exact`, `deterministic: true`, `prefix-resume: exact`, `max-model-len 131072`,
`max-num-seqs 128`, MTP-3.

**Their depth table is protocol-shaped like our `bench/depth_curve.py`, so it compares row by row** (single stream, zero
prefix cache; them 2 cards TP2 bf16 KV, us 4 cards TP4 fp8 KV graphs MTP=0):

| prompt tokens | them decode / prefill / TTFT | us decode / prefill / TTFT |
|---|---|---|
| 635 | 180.6 / 6,924 / 0.12 | ~102 / -- / 0.10 |
| 8,804 | 175.7 / 15,707 / 0.56 | 100.9 / 13,866 / 0.67 |
| 35,264 | 171.4 / 16,103 / 2.19 | 98.6 / 14,485 / 2.27 |
| 70,905 | 169.3 / 16,171 / 4.38 | 98.5 / 13,708 / 4.78 |
| 124,069 | 168.5 / 16,565 / 7.49 | 97.2 / 12,268 / 10.68 |

**1.73x the decode, 1.35x the prefill, 1.43x better TTFT -- on half the cards, with twice our KV bytes per token.** So the gap
is not bandwidth trickery; it is kernels and engine design. And the split of credit matters: their *unoptimized* Radiance
baseline (`00_baseline.json`) already decodes at **157.84 tok/s** with prefill 13,120 -- so most of the gap is the engine, not
this fork's two commits (which buy +8% decode, +19% prefill on top of it). Second independent witness next to sincoice for
our still-unmeasured gate G15 (MoE/step cost on gfx1201): hand-tuned RDNA4 kernels beat our fp8-block MoE + Triton path by a
lot, and rotated int8 is a path that does not wait for fp4 hardware.

**Concurrency cannot be compared at all today, and that is our problem not theirs.** Their arms run `max-num-seqs 128` and
report c1..c128 -- the unoptimized baseline saturates at c16 777 / c32 777 with TTFT exploding to 3.4 / 8.4 / 18.5 s, while
the optimized MTP-3 arm reaches c16 977, c32 1,259, c64 1,516, c128 1,709 with every user above 21.2 tok/s. Our serve runs
`--max-num-seqs 16` **per engine**, so c32 and beyond are unreachable without a restart. That is a config change, not code.

**How much weight the "0ULP lossless" headline deserves: less than the README claims, and one thing more than I first
thought.** Of the shipped JSONs, only `16a_final_0ulp_oracle.json` carries oracle fields (`oracle_ok: true`,
`oracle_max_logprob_diff: 0.0`, `oracle_mismatches: []`) -- and that is a no-spec run at short/4k contexts. The three arms that
produce the advertised numbers (`nospec.json`, `mtp3.json`, `dflash2.json`) carry **no oracle fields at all**, and the
"bit-exact inference requires deterministic reduction ordering, full-precision accumulation of recurrent states, and zero-ULP
lossless weight encoding" sentence is prose in the suite metadata, not a measurement. So: losslessness is evidenced for one
configuration and asserted for the fast ones. Against that, their reproducibility is at least self-consistent (three decode
trials: 170.63 / 170.61 / 170.60), and their oracle probe is the same instrument we built (`max_logprob_diff`) -- now the third
time that metric shows up as a *release gate* elsewhere rather than as our curiosity.

**The one mechanism in their losslessness recipe that we lack** *(written 2026-12-04 morning; **retracted the same afternoon --
see the G19 section: we already run f32**)*: they keep GDN state in f32, and the claim was that our
`mamba_ssm_cache_dtype="auto"` resolved the recurrent state to the model dtype (bf16), citing
`model_executor/layers/mamba/mamba_utils.py:104-110`. That calculator is not the one this family uses:
`Qwen4Exp*.get_mamba_state_dtype_from_config` returns (bf16 conv, **float32** ssm) under `auto`. So this row is parity, and the
`MAMBA_SSM=float32` launcher arm we added in response is a documented no-op on qwen4_exp (kept for families where the generic
calculator does apply).

**Tension with gate G18 worth stating plainly**: they serve bf16 KV on 2x32 GB at 131k context and never publish a KV pool
size, so nothing in this repo supports "KV quantization is necessary for this model on R9700". Our fp8/nvfp4 line is about
256k-1M context and concurrency, which their config does not attempt. Their receipts do not challenge G18; they do remind us
that KV bits are one lever among several, and not necessarily the cheapest one at 131k.

## The checkpoint is QAT'd for an NVFP4 KV cache: the claim is true, and on this box the blocker is kernels, not quality (2026-12-04)

Someone asserted the model was "trained with KV in fp4". Checked rather than argued, and **it is true**. vLLM's own recipe
page for this repo (`https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B`, `date_added`/`date_updated` both 2026-12-04) says, in a
section headed *Native NVFP4 KV cache*:

> "**The model is trained with quantization-aware training for a native NVFP4 KV cache** (`--kv-cache-dtype nvfp4`), about
> 3.6x smaller than BF16 K/V; the QSA indexer cache uses FP8 (`--attention-config.indexer_kv_dtype fp8`)."

The pack agrees by absence: grepping every json/py/md in `~/models/Qwen4-35B-A3B-FP8` for `fp4|e2m1|nvfp4` returns
**nothing**, and the weight map contains **no KV scale tensors at all** -- unlike the Flash-Next pack, which ships
`kv_calibration_report_mtp.json` and `model-kvscales.safetensors`. Dynamic per-block scales (NVFP4 is e2m1 with a scale per
16 values) are exactly the case where a checkpoint ships nothing for the cache.

**Why this matters, and what it does not buy.** Production runs `--kv-cache-dtype fp8_e4m3`, which sits *between* bf16 and
what the model was trained for. Two consequences:

* **It retires my earlier prior.** Earlier today I wrote that 4-bit KV "is where per-block scales and quality start to
  bite", citing the weight-side KL ladder (Q8_0 0.0359 vs Q4_K_M 0.1252). For *this* model that prior is wrong: it was
  QAT'd at 4-bit KV, so a 4-bit cache is **nearer** its training distribution than the fp8 we run today. A weight-side
  ladder says nothing about a quantity the model was trained to tolerate. **The obstacle on RDNA4 is kernels, not accuracy.**
* **The upside is the same capacity class as the DP win, without DP's cost.** 3.6x smaller than bf16 against our 2x (fp8)
  is ~1.8x smaller than what we run: at the measured 5,986 B/token/rank the TP4 pool goes from 2.90M tokens to roughly
  1.7-1.8x that -- comparable to `TP=2 DP=2`'s measured 1.97x, which cost 5x in decode.

**What the pinned wheel accepts (checked at runtime, not by reading).** The AMD QSA backend whitelists only `auto` and
`bfloat16` (`models/qwen4_exp/amd/qsa.py:70`):

```text
AMD QSA supports_kv_cache_dtype(auto) = True          (bfloat16)     = True
AMD QSA supports_kv_cache_dtype(fp8_e4m3) = False     (nvfp4)        = False
AMD QSA supports_kv_cache_dtype(nvfp4_4over6) = False (mxfp4)        = False
```

So `--kv-cache-dtype nvfp4` here is not a flag we forgot: the backend refuses it, and **our fp8 KV runs only because
`R9K_QSA_KVF8=1` reports `bfloat16` past the guards and then swaps the dtype** (`r9700_vllm/compat/qsa_kvfp8.py`). The 4-bit
step is the same shape of work plus kernels: the fp8 case leaned on a Triton *writer* that already existed upstream and our
own `kernels/r9k_qsa.hip` *reader*; nothing in this wheel writes an e2m1 QSA KV page.

Upstream's own hardware table corroborates the gap: the `hopper` and `blackwell` columns pass `--kv-cache-dtype nvfp4
--attention-config.indexer_kv_dtype fp8`, while the **`amd` column passes neither** -- it adds only `--max-model-len auto
--monokernel` and `VLLM_ROCM_USE_AITER=1`. (`--monokernel` does not exist in 0.32.0.) The AITER env is itself news: upstream's
AMD recipe for *this model* turns AITER on, independent support for the open item "evaluate AITER on gfx1201" (here
`find_spec('aiter')` is false).

One lever from that recipe is **not** wired for this family in our wheel: `--attention-config.indexer_kv_dtype` exists
(`config/attention.py:88`, options `auto|bf16|fp8|mxfp4|nvfp4`, "Quantized formats ... require indexer kernel support in the
backend") but **only `minimax_m3` reads it** -- no qwen4_exp use. qwen4_exp's own cache class does list `fp8`/`fp8_e4m3` as
"the optional e4m3 compressed indexer cache" (`models/qwen4_exp/common/qsa_cache.py:731-737`) while our patch deliberately
keeps those side caches bf16. Making the indexer's compressed cache e4m3 is a candidate follow-up, unmeasured.

## Where fp8 actually remains: three different things the word is standing for (read off the live process, 2026-12-11)

Asked plainly -- "why fp8 and not fp4?" -- the question is really three questions, because production is not an fp8
serve with an fp4 option. It is an fp4 serve with three fp8 residues, each for a different reason, and only one of the
three is a speed lever. The knob list below was read from the RUNNING process (`/proc/254050/environ`, `cmdline`), not
from a config file, so it is what this box is serving rather than what a launcher defaults to:

```
R9K_FP8_MOE_TO_MXFP4=1   R9K_TARGET_LMHEAD=mxfp4   R9K_DRAFT_LMHEAD=mxfp4
R9K_HC_FP8=r9k   R9K_HC_FP8_DOWN=1   R9K_HC_FREE_BF16=1   R9K_FP8_BLOCK=block   R9K_FP8_QA=1   R9K_AR_QUANT=1
R9K_MTP_QUANT_ROWS=32768   R9K_QSA_KVF8=1   --kv-cache-dtype fp8_e4m3        (no R9K_DENSE_MXFP4)
```

### 1. Weights: the biggest block is ALREADY fp4, and it is the one that matters for capacity

| resident weight bytes (config arithmetic, `tools/quant_preflight.py`'s own constants) | bytes | share |
|---|---|---|
| **experts -- all 256, MXFP4** (`R9K_FP8_MOE_TO_MXFP4=1`) | 16.11 GB | **83.0%** |
| dense trunk -- attn qkv/o, linear-attn in/out, shared expert (**16 bit on disk today**) | 3.02 GB | 15.6% |
| head (`R9K_TARGET_LMHEAD=mxfp4`, and the drafter's too) | 0.27 GB | 1.4% |
| total | 19.40 GB | |

Per step the split inverts, and that inversion is the whole reason the two tables are both here: only top-8 of 256
experts are read, so the **traffic** is dominated by the trunk.

| weight bytes per step (3.53 GiB total) | GiB | share |
|---|---|---|
| dense trunk | 2.81 | **79.6%** |
| experts, top-8 (MXFP4) | 0.47 | 13.3% |
| head | 0.25 | 7.1% |

So "why not fp4" on the weights means: **why not the remaining 15.6% of resident bytes / 79.6% of traffic** -- the
dense trunk. It has an arm (`R9K_DENSE_MXFP4=1`, `r9700_vllm/dense.py::quantize_after_load`), it has been measured, and
it is off by default for four reasons that are each checkable:

| | measured |
|---|---|
| speed | **+3.2%** at @32x300 (1572 vs 1523, three samples each) against a sample-to-sample spread of 2.0% (base) and 1.1% (dense) -- marginal; and at depth the bound in `notes/quant-ab-window.md` §4b puts it at **0.1-0.4%**, because chunked prefill at 8192 tokens/chunk amortises one weight read over 8192 tokens (0.17% of spec bandwidth) |
| quality | GSM8K-200 **190 -> 188**; se ~1.5 pp at n=200, so noise -- which also means it does not prove the arm is free |
| power | 249 -> 253 W/card for +3.2% = **+1.6% per watt** |
| cost of the arm itself | the dtype swap happens AFTER load, and vLLM's AOT compile-cache key covers model/shapes/rank but NOT which modules carry a quant method: the dense arm loaded the SAME artifact hash as production (`torch_aot_compile/0ffa2afb...`, a graph compiled against bf16 weights) and died in profile_run on `assert_size_stride(arg9_1, (3072, 2048), ...)`. Hence `VLLM_DISABLE_COMPILE_CACHE=1` for the arm -- one cold compile, and nothing written back into production's cache |

### 2. KV cache: fp8_e4m3 is the LOWEST RUNG WE HAVE, not a preference

This is the part with the most measured history behind it (gate G17, gate G18, and the section above about the QAT
recipe), summarised so it stops being three places to look:

| | |
|---|---|
| what the checkpoint was trained for | **native NVFP4 KV** -- QAT, "about 3.6x smaller than BF16 K/V", QSA indexer cache in fp8 (G17 CLAIM VERIFIED 2026-12-04; the pack agrees by absence: no `fp4`/`e2m1`/`nvfp4` string, zero KV scale tensors) |
| what the pinned wheel accepts | AMD QSA whitelists `auto`/`bfloat16` only -- `nvfp4`, `nvfp4_4over6`, `mxfp4` AND `fp8_e4m3` all False. **fp8 runs only because `R9K_QSA_KVF8=1` walks it past those guards** |
| what our nvfp4 KV is | **allocation-only** (G18 P1+P2 done 2026-12-04; P3 writer `amd/ops/qsa_prepare.py:_to_dst_dtype` and P4 reader `kernels/r9k_qsa.hip` unwritten). The plugin raises rather than serving garbage, and the launcher refuses `KVDTYPE=nvfp4` BEFORE the GPUs are taken (`R9K_KVF4_FORCE=1` is the escape) |
| what allocation-level measurement says | dummy weights, TP4/32k/eager/util 0.96: pool **2,509,549 -> 3,742,105 = +49.1%** (7,620 -> 5,110 B/token/rank). Two predictions falsified: the attention block is **1056 for both dtypes** (the 448/896/1792 doubling model was Flash-Next's), and the gain is **1.491x** not 1.60/1.78 because the GDN state and the bf16 indexer caches do not shrink |
| what upstream did meanwhile | main's AMD QSA takes fp8 natively AND ships **Octave**, a 3-4 bit KV format with **RDNA4 HIP kernels** (`rocm_octave_rdna4_attn.py`, WMMA on RDNA4): 196 B at 3.06 b/value, 216, 248 per (token, KV head) -- against our 144 B a side = **288 B at 4.5 b/value**. More bits, bigger cache, and its kernels already exist while ours are still to be written |

**The recorded decision point, unchanged:** before writing `r9k_qsa_attn_f4`, weigh "port the merged Triton writer +
write our own 4.5-bit reader" against "chase a newer wheel for a 3-3.9 bit KV that already has RDNA4 kernels".

### 3. The PLE table: fp8 in HOST RAM, and the knob that made it a question

19.07 GiB fp8 -> 10.13 GiB at MXFP4 (0.53125 B/element: 0.5 for e2m1 plus 1/32 for the e8m0 group scale), saving
**8.94 GiB**. Unmeasured, and until 2026-12-11 it only mattered if someone ran more than one engine. `INSTANCES=N` in
`tools/quant_preflight.py` turns "could we run four" into a gate result:

```
$ INSTANCES=4 python3 tools/quant_preflight.py --selftest
[BAD] host_ram  MemAvailable 15.8 GiB, ... INSTANCES=4 needs 4 x that = 76.29 GiB fp8 / 40.53 GiB MXFP4;
                headroom is 0.83 tables
```

Four engines at TP1 pin 19.07 GiB a rank where TP4 pins 4.77 -- same 76.29 total, so **TP degree does not buy host
RAM back**. Which is why the 2026-12-11 decision to stay on TP4 needed no new measurement: the shape that was kept is
the shape the RAM supports.

### Capacity and speed are different levers, and only one of them is left

| fp4 applied to | buys | state |
|---|---|---|
| experts | **capacity** -- 16.11 GB, 83.0% of resident | serving today |
| dense trunk | **speed** | +3.2% at concurrency, 0.1-0.4% at depth; arm measured, default off |
| KV cache | **capacity** -- +49.1% pool at allocation level, extrapolated production pool ~4.33M tokens | blocked on two kernels, and upstream Octave may pre-empt it |
| PLE table | host RAM (only matters past one engine) | unmeasured |

So on a TP4 box the largest unspent fp4 item is **KV, not weights** -- and it buys how many tokens fit, not how fast
they arrive, which is exactly what the 4x256k regime is short of (prefill-serialised, `--max-num-batched-tokens 8192`,
3.18 tok/s aggregate at 4x260864). That is the queue, and the Octave question above is the first step in it.

## Effect, not bits: the reproducibility gate gets a verdict-level sibling, and the DP2 verdict moves to throughput (2026-12-04)

The user's push-back was correct and it caught me doing the thing this note warns about elsewhere: I disqualified the
DP=2 arm partly on "probe 14 came back with **6 distinct first-token logprobs** (-2.43 … -1.23)". That is a statement
about the numerics, not about the reply. **Reproducibility is a scalpel, not a standard.** What decides a launch is:
does the same question get the same answer, and is that answer right. `bench/greedy_stability.py MODE=answers` is now
the verdict-level gate: 14 checkable questions, `REPS` greedy repeats each, reporting per probe `agree`, `correct` and a
class -- `steady` / `benign` (reply moved, still correct every time) / `DEFECT` (a repeat got it wrong) -- and in the
summary, `moved-and-wrong`, which is the only quantity that should be paid for in throughput.

**Effect-level baseline of the production shape** (TP4, 256k, graphs, MTP=0, `reasoning_effort=low`, 6 repeats of 14
questions): **agreement 1.00, replies bit-identical 14/14, all 14 correct, nothing moved.** The residual G11 measured
elsewhere (4/48 answers move at depth 160) is real but shallow, and **nobody has measured whether those 4 moves changed
correctness** -- which is exactly the question the MTP=0 default should have been decided on, and still has not been.

The trap that nearly wrote a false record: the first version of `MODE=answers` graded raw `/v1/completions`
continuations, took the last number out of a reasoning span, and reported **6/14 questions wrong** on a serve that
answers them correctly (`17-3 -> 14`, `f(9) -> 27`, `February 2026 -> 28`) through `/v1/chat/completions` with the
reasoning split out. A gate that grades the plumbing rather than the answer is worse than no gate, so the mode now uses
the chat path, extracts from `content` only, and prints the reasoning-token cost per probe.

**DP=2 (eager, `ENGRAM_EADP=1`), measured** -- fifth window of the day, STOP 13:22:45 -> up 13:26:12 (3.5 min), no OOM:
pre-flight printed the honest arithmetic (one table sharded across TP x DP, 4.77 GiB a rank, worst case 19.07 GiB), host
never went below 35.4 GiB available. **The KV claim is confirmed**: each engine reports `GPU KV cache size:
2,864,165 tokens`, so the box holds **~5.73M tokens (1.97x the TP4 pool)**, and the per-rank cost is 16.59 GiB /
2,864,165 = **6,242 B/token** -- two ranks per engine, i.e. ~12.5 KB/token box-wide against **23,946 B/token at TP4**.
The duplication is gone, exactly as gate G14 predicted. The verdict is throughput: single-stream decode **13-14 tok/s**
(vs 97-102 graphs), `@16` aggregate **170-171** (vs 830-837), `@32` 339-342, TTFT at 131k **13.68 s** (vs 10.68), prefill
~9.6-11k (vs 12.3-14.5k). Eager costs more than DP saves. DP2 is out on speed; the cross-engine logprob variation it
shows is a reason it would also be a poor fit for byte-parity-style requirements, but it is not what decided this.

## What to call the launcher now (2026-12-04): `serve/native.sh`

Everything earlier in this note says `serve/native-flashnext.sh`, and those lines stay as written -- the path still runs, as a
compat shim that says so and execs the real launcher. The name changed because `setup.py:recipes()` globs `serve/*.sh` and
prints the file name as the claim in the `--launch` list, so the box was offering a "flashnext" recipe that brings up this
checkpoint.

```bash
./setup.sh --launch native                 # the daily path: it records the recipe, ports and knobs it applied
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k bash serve/native.sh     # hand-launched, production shape
STOP=1 bash serve/native.sh                # stop (the old path does this too)
MODEL=$HOME/models/Qwen4-35B-A3B-FP8-shim CTX=256k TP=2 DP=2 bash serve/native.sh   # the gate G14 arm
```

## Decisions (do not re-litigate)

1. 4 cards, one engine, one served name `Qwen4-35B-A3B`, no aliases (repo policy; bench reads `/v1/models`
   through `bench/served_model.py`).
2. FP8 pack first; NVFP4 later only if KV headroom says so. **Refined 2026-12-11, not re-litigated:** the weights are
   already NVFP4 where the bytes are (83.0% of resident is MXFP4 experts; the trunk's fp4 arm measures +3.2% at
   concurrency and 0.1-0.4% at depth), so "later" is about the **KV cache**, which is blocked on a writer and a reader
   rather than on quality. See "Where fp8 actually remains" below, and the TP4-vs-replicas decision it sides with.
3. Bridge now via the composed dir; dismantle it when the engine moves to 0.34 (where the rename is native --
   at the known cost that the #64110 rename breaks two plugin imports; that is upgrade work, scheduled later).
4. Every number in the launcher's `FAM=qwen4moe` block is marked UNMEASURED until this box measures it --
   the repo rule: a third family's numbers must be measured before they become the launcher's defaults.

## Open items

* **`TP=2 DP=2` (gate G14): the KV arithmetic was right, the arm lost anyway.** TP=4 stores this model's KV twice (measured
  5,986 B/token/rank against the 5,120 single-KV-head bound), and sincoice's 24.18 GiB a card at TP=2 with a full 1M window
  reproduces to 23.5 by that arithmetic -- the existence proof that the weights fit. Predicted pool 2.90M -> ~5.0M,
  **measured 5.73M** at 6,242 B/token a rank. What killed it: eager decode 13-14 vs 97-102 tok/s, `@16` 170 vs 833 aggregate,
  and graphs+DP OOM-killed on this 93 GB box. Left open: `TP=2 DP=2` **with graphs** on a box with more host RAM, or with the
  pinned 19.07 GiB n-gram table shrunk enough that four ranks plus per-engine graph pools fit.
* **fp4 KV is a build, not a decision** (gate G18). P1 (contract, 19/19) and P2 (allocator + guards, 11/11, plus an on-box
  dummy probe: **+49.1% pool, 2,509,549 -> 3,742,105 tokens**) are done. Next: **P3 the writer** (Triton, in
  `amd/ops/qsa_prepare.py:_to_dst_dtype`), gated against `nvfp4.quantize` byte-for-byte; then P4 the reader `r9k_qsa_attn_f4`;
  then P5 the ladder that decides whether it ships. Real weights stay refused until then.
* **4-bit KV is now a kernel question, not a quality question** (gate G17). The model is QAT'd for NVFP4 KV, so a 4-bit cache
  is nearer its training distribution than the fp8 we run, and the ~1.8x pool over fp8 (2.90M -> ~5M tokens) is the same
  capacity class DP2 bought -- without DP's 5x decode penalty. Missing on RDNA4: an e2m1 QSA KV writer and reader (fp8 needed
  an upstream Triton writer plus our `kernels/r9k_qsa.hip` reader). Two precursors before any kernel: (a) measure the quality
  *slope* by booting bf16 KV (`R9K_QSA_KVF8=0 KVDTYPE=`) and comparing `MODE=answers` + GSM8K to the fp8 numbers -- a window,
  not a code change; (b) match NVFP4's layout (e2m1 + a scale per 16 values) instead of guessing MXFP4, since that is what the
  checkpoint was trained on.
* **Before writing `r9k_qsa_attn_f4` (G18 P4), choose between two KV routes with the arithmetic in hand.** Ours: NVFP4 QSA pages,
  144 B per side = 288 B per K+V token/head at 4.5 b/value, writer now portable from upstream's merged Triton kernel, reader to be
  written. Upstream's: **Octave** (`octave_k3v3_compact` 196 B / `octave_k3v3` 216 B / `octave_k3v4` 248 B per K+V token, 3.06-3.88
  b/value) with HIP kernels for RDNA4 already in main and QSA integration -- but not in our pin. The trade is "write a reader for a
  format we can run today" against "chase a release for a denser format whose kernels exist".
* **The pin question has to be re-asked when vLLM 0.35 is cut**, because #71659 (native `qwen4_moe`, qwen4 renderer/parser,
  AMD QSA tests) landed 2026-12-04 and retires our shim and G8 chat-template workaround at the source. Cost stays the ROCm-10
  platform migration, priced in `notes/upstream-0.34-audit.md`.
* **The best remaining speed lever found so far is a drafter, not a config flag (gate G22).** Our pin already ships DFlash2
  (`DFlash2DraftModel` -> `qwen3_dflash2`, `v1/worker/gpu/spec_decode/dflash2/speculator.py`, Triton) and we already run the V2
  runner plus that speculator framework; the wall is one allowlist (`NotImplementedError: Qwen4Exp speculative decoding supports
  only its native MTP checkpoint and linear n-gram proposers`, `model_executor/models/config.py:951`), behind which sits
  target-side HyperConnection aux-state capture. Upstream has the map (`vllm#56088`) and the patches (`vllm#56295`, `vllm#66787`,
  PixelML's three diffs + 8 KB overlay); published acceptance for DFlash2 on this family is 2.59-2.75 tokens/verify step versus
  our MTP=1's 0.812. S1 (read the diffs against this wheel) needs no window and is next.
* **Copy Basalt's promotion gate when we next evaluate an engine or a quantization:** bit-exact greedy token-ID parity at c1 *and*
  c4/c8 versus a pinned control, cold matched A/B/A brackets, stock clocks + NVML, and a per-prompt-class
  `ppl / kl_mean / top1_agree / greedy_prefix_match` ladder for quantization arms (G18 P5).
* **G19 is closed, and it bought a correction rather than a win.** The plan was: set `MAMBA_SSM=float32`, and if it removed the
  G11 residual, MTP=1 (+48% aggregate) becomes defensible. Booting it showed the flag is a **no-op on this family** -- the GDN
  recurrent state is already `float32` by default (CPU-probed: `(bf16, float32)` under `auto`), pool and page padding
  byte-identical, and the drift unchanged (MTP=0 4/48 -> 3/48; MTP=1 13/48 -> 12/48). So Radiance's `state-cache-dtype: f32` is
  parity, and the drafter's movement is not a state-dtype artifact. The MTP enabler route is dead; G15/`ROUTED` remain the way to
  the drift's mechanism.
* **G15 has free target lists now.** WANAB3's own attribution (and reverts) on gfx1201: `M=20480, n=384` reads already
  VRAM-bandwidth-bound; GQA-12 decode kernels to 0 VGPR spills = **+8.6% long-context QSA decode**; AR gather batching
  **3.31x**; decode/MTP batch upload 240 KiB -> 7.75 KiB. Two of those four sit on kernels we own (`r9k_qsa.hip`, `r9k_ar*`).
  G15's job is to say which of our four blocks (MoE / QSA / GDN / AR) is the wall; these are the first patches to try once it does.
* **NSEQ=32's payoff just got smaller, which is itself worth having.** WANAB3 gets **355.9 tok/s single-stream on 2 cards**
  (178/card) for a 113 GiB MoE at `max-num-seqs=2`; our 35B does ~102 on 4 cards (25/card). The gap is per-card step efficiency,
  not queue depth -- so the `NSEQ` boot is worth one cheap run as a discriminator for the c16 plateau, not as a hope.
* **If engine-switching ever comes back: the gate is overload correctness, not throughput.** Our 2026-10-04 Radiance 1.0.4 run
  found wrong answers appearing *only* under concurrency (18/900 at conc 9, 21/960 at conc 16; 0/40 at conc 1), reduced but not
  eliminated by `tp-wire: exact`. Neither 2026-12 fork runs such a test. Any future evaluation must run strict sanity at conc
  9/16 plus a 25-min mixed soak before any throughput claim is even read.
* **Raise the batch ceiling, but know what it can and cannot buy.** Production runs `--max-num-seqs 16` per engine. Measured
  2026-12-04: with that ceiling, `@32` and `@16` produce the **same aggregate** (835-846 tok/s) while per-stream falls
  52.5 -> 38.9 -- so requests above c16 are served, they just add no throughput. Whether `NSEQ=32/64` raises the aggregate is
  the open question with two live readings (batch cap vs MoE weight bandwidth; see the G20 section), and the boot itself is the
  discriminator. Also still unchecked and independent of throughput: the **G16 effect gate under load** -- concurrency changes
  numerics too, and nobody has measured answers at c32/c64.
* **The MTP default: now decided with data instead of taste -- and the data supports keeping MTP=0.** G21 removed the old
  reason for MTP=0 as a blanket choice (on the verdict gate MTP=1 is indistinguishable from MTP=0 at short answers while
  costing +49-51% throughput, 16% of the pool and 23 W a card), so the question became: **is our traffic short?** Read out of
  the request journal we already keep (`~/logs/requests-8180.jsonl`, 6,410 rows, both days 12-03/12-04), after dropping the
  completion lengths our own probes produce (300/1200/160/64/400/128/200...): **2,784 chat rows, p50 = 184 output tokens,
  p90 = 1,485, p99 = 6,306, max 65,536; only 35% of requests end by 128 tokens and 60% by 256, while 54% run past depth 160
  and 15% past 1,024.** The drafter's measured instability lives exactly at depth ~160 (13/48 vs 4/48), so it sits on the
  majority of real traffic -- **MTP=0 stays the default, and the launcher comment should now say "because 54% of real requests
  run past the depth where the drafter moves answers", not "because answers move"** (still to write there). Caveat stated
  honestly: the raw journal is dominated by our own benchmark traffic and the length-cluster filter is approximate, so these
  are estimates -- but p50 ~184 > 160 is not close to the boundary.
* **The journal cannot attribute traffic, and that blocked a decision we wanted to make.** `requests-8180.jsonl` rows carry
  `path: null` and `model: null` (written by the webui shim the launcher starts, `serve/native.sh:859/871`; the gateway's own
  rows in `serve/gateway.py:862` do carry `path`/`model`). So "which model, which endpoint, which client" is unanswerable from
  the ledger, and I had to subtract benchmark traffic by output-length clusters. Small fix, no window: populate `path`/`model`
  in the shim's tap row. Everything else in the row is good (usage, first_token_s, queue_s, boot id).
* **G15 is now the highest-value measurement on this family**, with three external witnesses pointing the same way (Radiance's
  unoptimized baseline at 157.8 tok/s on 2 cards vs our ~100 on 4; sincoice's block-FP8 MoE core 63.51 -> 12.50 ms; Radiance's
  engine not being at a plateau at c16 while ours is). What we lack is one profiled decode step split into MoE / QSA attention
  / GDN / all-reduce, and we have the plugin seams to get it.
* **`--mamba-ssm-cache-dtype float32`: tried, no-op here (gate G19 closed).** Both R9700 Radiance forks keep
  `state-cache-dtype: f32` as part of a lossless claim, and we read that as a gap for three weeks -- it is not: this family's
  GDN recurrent state is already f32. The arm stays in the launcher (documented as a no-op for qwen4_exp) because the generic
  calculator behind that flag does apply to other families.
* **G15 (MoE/step cost on gfx1201) now has two external witnesses and still no local number.** Radiance's *unoptimized*
  baseline decodes this model at 157.8 tok/s on 2xR9700 against our ~100 on 4; sincoice rewrote the block-FP8 MoE core from
  63.51 ms to 12.50 ms. The next step is not writing a kernel -- it is measuring our own per-step cost (MoE and attention
  timing from one short profile run) so we know which of the two is the wall.
* **`RadixArk/Qwen4-35B-A3B-Dflash2`: an 8-token block-diffusion drafter for this exact model**, outside vLLM's MTP. In
  Radiance's receipts DFlash2 runs 293 -> 245 tok/s from 0.6K to 124K context against no-spec 180 -> 168 (1.6x, TTFT unchanged)
  -- a drafter whose benefit barely decays with depth, the opposite of our MTP experience. **Not verified to exist as a public
  checkpoint** (would need Hugging Face; not fetched), and integrating a non-MTP drafter into vLLM is its own project. A lead,
  not a plan.
* **Rotated int8 experts (`fwht128`, group 128, bf16 scales, RTN with search)** are a quantization path for RDNA4 that needs no
  fp4 hardware -- directly relevant to our 4-bit-experts / MXFP4 / FlyDSL items, and a reminder that the step below fp8 weights
  is not only 4-bit.
* **AITER is not installed here** (`find_spec('aiter')` and `flydsl` both false) while upstream's `amd` column for *this very
  model* sets `VLLM_ROCM_USE_AITER=1`. Untried on gfx1201; the QSA indexer and fused-MoE paths are where it would matter.
* **`--attention-config.indexer_kv_dtype` (fp8/mxfp4/nvfp4) exists in the pinned config but only `minimax_m3` reads it**; the
  qwen4_exp cache class lists `fp8_e4m3` as an optional compressed indexer cache and our patch keeps those side caches bf16.
  Unmeasured lever.
* **Re-decide MTP=0 vs MTP=1 on EFFECT, not movement.** The default was set on "13/48 answers move", which says nothing
  about whether the moved answers are worse. Run `MODE=answers REPS=6` plus `bench/ple_history_gate.py` under `MTP=1` and
  compare `moved-and-wrong`, not `moved`. If the moves are benign, that trade gives back ~1.5x per-stream decode and ~49 %
  aggregate, and the default was wrong.
* **Residual G11 at MTP=0 (4/48 history gate, 2/16 streams differ at depth 192).** With `ROUTED=1` the culprit looks like
  MoE top-k flips at near-ties. Next step is a capture at N>=16 probes asking one question: do the two routings differ in a
  single slot with equal router logits (tie-break), or do the router logits themselves move (non-repeatable reduction)?
* **`reasoning_effort=off` returns empty content (G13).** Reproduce with `--reasoning-parser` off to see whether the template
  or the parser owns the bug, then tell the front end what to send.
* **G9 quality gates have no shape yet.** Their 632-question suite is a good template: fixed list, count correct, count output
  tokens, wall-clock the lot, and publish the page-fault delta as an acceptance line. GSM8K/HumanEval alone will not catch
  what this family does wrong.
* **G15: no local MoE step cost.** Everything else in the kernel conversation (12.50 ms, 4.2 ms) is somebody's measurement on
  somebody's engine.
* **G6/G7 stay open for this family:** the `hf_quant_config.json` draft path (the shim synthesizes it, unverified against a
  draft-only load) and vision kwargs / encoder placement.
* **`CTX=1m` has never booted on this family.** No longer patch-blocked (`vllm#62675` is in the wheel); graphs at that depth
  are the question, and two neighbouring boxes now run 1M-ish windows on R9700s.
* **Boot is ~3 min and unexplained phase-by-phase** while a hand-written engine warms in 8.2 s. The logs already carry the
  timestamps; sum them into a table once, then decide whether anything is worth fixing.
* The 4 x 4.3 host term; MTP acceptance at MTP=1 (vllm#55357 names this
  architecture tree for the repetition-loop shape -- start correctness at MTP=0, measure acceptance at 1).
* `R9K_TARGET_LMHEAD/R9K_DRAFT_LMHEAD` default to `mxfp4` (Flash-Next's pack shipped quantized heads; the FP8
  pack ships BF16 heads). Requant-at-load may just work; A/B it once G2 is green. The live recipe has both at
  `mxfp4` today.
* `MM_TP_MODE=data` and the `MM_MIN_PIX=1048576` floor are family-general lessons and carry over; the
  3-deepstack assumptions in `bench/mm_encoder.py` / `bench/mm_preprocessor_ab.py` do NOT apply to this
  checkpoint (no deepstack).
* `tuning/decode_moe_sweep.py --E 256` has never seen 256 experts on this box (its own default is `--E 512`).
* Stopping the engine: kill -9 only (SIGTERM leaves zombie workers holding the cards) -- unchanged.

## Box checklist (runs on the inference box; this Mac has neither `~/models` nor the venv)

```bash
# 0. the pack, on this box: API through the LAN proxy, bytes direct from the CDN, sha256 per shard
bash ~/qwen4moe-fetch.sh                 # resume-safe; MIRROR=1 switches to hf-mirror (no huggingface.co at all)
# 1. what the installed engines already know
~/venv-r9700/bin/python -c "import transformers as t; from transformers.models.auto.configuration_auto import CONFIG_MAPPING as C; print(t.__version__,'qwen4_moe' in C)"
~/venv-r9700/bin/python -c "from vllm.model_executor.models.registry import ModelRegistry; print([a for a in ModelRegistry.get_supported_archs() if 'Qwen4' in a])"
# 2. the bridge: compose, then verify it says the same thing twice
#    (re-compose whenever anything new lands in the pack: --check walks the PACK's entries, so a shard that
#     arrived after composing shows up as "missing or dangling link" rather than being ignored)
python tools/qwen4moe-shim.py --src ~/models/Qwen4-35B-A3B-FP8 --dst ~/models/Qwen4-35B-A3B-FP8-shim
python tools/qwen4moe-shim.py --src ~/models/Qwen4-35B-A3B-FP8 --dst ~/models/Qwen4-35B-A3B-FP8-shim --check
# 3. G1 before any weight download: the five-minute wiring gate
MODEL=~/models/Qwen4-35B-A3B-FP8-shim EAGER=1 DRY=1 bash serve/native-flashnext.sh   # read the launch line
MODEL=~/models/Qwen4-35B-A3B-FP8-shim EAGER=1 EXTRA=--load-format\ dummy bash serve/native-flashnext.sh
# 4. real load, then the standing gates
bench/gate.sh; bench/quality.py; bench/sanity_stress; soak; probe32
tuning/decode_moe_sweep.py --E 256
# 5. the test suite, the way it asks to be run
LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu ~/venv-r9700/bin/python3 tests/test_qwen4moe_shim.py
```

Two ways to waste an hour here, both done once. **Without that `LD_LIBRARY_PATH`**, every test that imports vLLM dies on
`OSError: libmpi_cxx.so.40: cannot open shared object file` -- about sixty files, and it reads exactly like the box's Python
environment regressed. The libs are in `~/opt/openmpi/usr/lib/x86_64-linux-gnu` (not in `ldconfig`), the launcher exports them
(`serve/native-flashnext.sh:213`), and several tests say so in their own docstrings. Second: **do not run the whole suite over a
live serve.** Several tests want a GPU (a section of `test_conv1d_mixed_step.py` replays a real `causal_conv1d_fn` step),
`test_gateway.py` wants a port, and a parallel sweep of all 94 files did not finish in 20 minutes while production held the
cards. On a serving box, run the files that touch what you changed.

## G22 S2-S4 on the box: DFlash2 **runs on this family and its acceptance is 4.80 tokens a verify step** -- and the graphs arm died on our own bookkeeping (window 2026-12-05, stop 02:17:09 -> answering 02:52:34 = **35.4 min**, four boots)

**S2, dummy weights, eager, CTX=32k, `DFLASH=... DFLASH_N=7`.** First blocker was not ours to predict from the wheel:
the KV-layout negotiation refuses the pair outright --

```
ValueError: No KV cache layout satisfies every supported set: [['BLNHC', 'BLHNC'], ['LHBNC', 'LBHNC']].
```

The target side is QSA (`models/qwen4_exp/common/qsa_cache.py:756` declares `BLNHC, BLHNC`); the drafter picked
ROCM_ATTN (`v1/attention/backends/rocm_attn.py:237` declares `LHBNC, LBHNC`). Empty intersection -> hard error, and the
lever is a config knob: the drafter's attention backend. **`"attention_backend": "TRITON_ATTN"` inside
`--speculative-config` clears it** because `TritonAttentionBackend` declares no layouts (the base returns `None` = "any
layout works"), so the intersection becomes QSA's own pair. The launcher now carries that as
`SPEC_EXTRA='"attention_backend": "TRITON_ATTN"'` with `DFLASH=`.

Then the plugin's own path proved out on real engine objects (this was the boot-only unknown from S1):

```
r9700: DFlash aux capture installed on Qwen4ExpModel (40 layers, hc_count=4 hidden=2048)   # x4 TP ranks
r9700: DFlash aux capture layers set to [20, 24, 28, 32, 36] (concat order [20, 24, 28, 32, 36])
```

Boot green: KV pool 1,099,077 tokens at 32k, `Application startup complete`, drafting active (78 draft tokens/s).
Acceptance 0 with dummy weights, which is what dummy means.

A warning worth understanding, not swallowing: `Speculative decoding (method=dflash) is enabled but no KV cache group
could be identified as the draft model's.` The annotation only fires on a `non_causal_multi_token_decode` spec marker
(Kimi-K3 DSpark) or the trailing-layer MTP fallback, and DFlash2 gets neither. Consequence, from
`v1/core/kv_cache_coordinator.py:129`: the coordinator **"conservatively falls back to flag all groups"**, so the EAGLE
last-block drop applies to **our QSA and GDN groups too** -- a prefix-cache efficiency cost (one block of re-prefill per
matched prefix), not a correctness break. Follow-up: annotate the drafter group ourselves instead of accepting the
flag-everything fallback.

**S3, real weights (target + drafter), eager, CTX=32k.** `Model loading took 11.38 GiB memory and 33.0 s` a worker, pool
1,107,558 tokens, startup clean. Answers correct (`391`, and the shoe-weeks question `3`). The number gate G21 was
asking for, from `/metrics` after a 16-way burst:

```
drafts 551 | draft tokens 3,857 (7 a step) | accepted 2,647
accepted tokens per verify step = 2,647 / 551 = 4.80          (MTP=1 measured 0.812 accepted per draft)
per position: 97.1 / 95.1 / 86.0 / 79.9 / 61.5 / 36.7 / 24.1 %
```

So the drafter architecture, not MTP depth, was the right read -- acceptance does not fall off a cliff the way MTP=2's
position-1 43.5% did. Two honest caveats: the burst traffic ("count 1 to 60") is repetitive, so 4.80 is an optimistic
point, not the traffic average; and it was measured in **eager**, where throughput did **not** improve --
`@16 x300 = 322.9 / 339.5 / 342.9` aggregate, per-stream median ~23.3, i.e. level with MTP=1 eager's 329-330 (a stream
21.4). Acceptance bought nothing at eager: 5 draft layers over 7 slots plus 8 verify rows eat the win.

**The launch standard, though, moved in our favour:** `MODE=answers REPS=6` on the drafter arm --
`mean agreement 1.00, replies identical 14/14, moved-but-still-correct 0, moved-and-wrong 0`. MTP=1 is what moved 13/48
on the history gate; on short answers DFlash2 did not move anything. (Depth gates -- `ple_history_gate` at 160 -- were
**not** run for this arm; that is still the open correctness question for a drafter that proposes 7 tokens a step.)

**S4, graphs at CTX=256k (the production shape): died twice, and both causes were ours.**

```
v1/worker/gpu/model_runner.py:2050, in execute_model
    assert isinstance(model_output, tuple)      # during determine_available_memory -> profile_run -> _dummy_run
```

1. first attempt: the capture wrapped `forward` as an **instance attribute**. With compilation on, the wheel's compile
   wrapper binds a forward at construction time, so the wrapper is bypassed and the model returns a bare tensor. Eager
   never noticed -- with no compiled call impl, `self.forward` really is the instance attribute. Fixed by patching the
   **class** (`lcls.forward` / `icls.forward`), guarded with `__r9k_aux__` so it can't double-wrap.
2. second attempt (class-level, installed and layers set): same assert. In the `PIECEWISE` path the runner calls
   `cudagraph_manager.run_pw_graph(self.model, ...)`, i.e. the **compiled** model, and dynamo loses the return chain when
   the bookkeeping is Python state (a dict of tensors) inside the compiled region.

Fix written the same night, **unbooted**: `AuxCapture` now reserves one `[rows, hidden]` bf16 buffer per capturing layer
up front (`reserve()`), the layer wrapper does an in-place `buf[:T].copy_(mean)`, and `finish()` returns
`(out, [buf[i][:T] ...])`. No per-step Python state, no allocation in the compiled region, and a step wider than the
reservation raises instead of silently reallocating. Buffer cost: 5 x rows x 2048 x 2 B (rows ~=
max_num_batched_tokens + slack) ~= tens of MB a rank. `tests/test_aux_capture.py` was rewritten against that API
(reserve/order/T-slicing/reuse across steps/over-wide step/unrequested layer/embedding width) and passes;
`test_dflash2_support.py` now pins that the wrappers are installed at **class** level, because the failure mode if
someone reverts that is "eager passes, graphs die".

Still open after this window: the graphs arm end-to-end (with the buffer capture), the depth drift gate for a 7-token
drafter, an `R9K_TARGET_LMHEAD=off` acceptance arm (see S1c: target argmax from the mxfp4 shadow head vs drafter
scored with the stock head), and the drafter-KV-group annotation so the last-block drop stops applying to QSA/GDN.
Production came back at the known shape: pool `2,899,840` tokens, verified answer `window closed`, `finish_reason: stop`.

## G22 S5 -- the graphs arm is **green**, and the answer it gives is **no**: DFlash2 costs 21 % of the KV pool and ~5 % of throughput, and the depth drift comes back (window 2026-12-05, stop 02:57:33 -> production answering 03:24 = **26.5 min**, two boots)

**Why the two earlier graphs boots died, settled from the wheel rather than guessed.** `vllm/compilation/wrapper.py`
does `compiled_ptr: Any = self.forward` inside the wrapper's `__init__` -- which runs *while the inner model is being
constructed*, before any plugin hook exists -- then `self._compiled_callable = torch.compile(compiled_ptr,
fullgraph=True, ...)` and its `__call__` dispatches to that (and, under `VLLM_USE_BYTECODE_HOOK`, straight to the
compiled bytecode afterwards). So **no `forward`-level patch, instance or class, is in the call chain under graphs**;
eager never notices because with no compile wrapper `self.forward` really is the dispatch point. The reachable hook is
`type(inner).__call__`, which every caller goes through including `cudagraph_manager.run_pw_graph`. Layer-level capture
still runs **inside** the compiled graph -- dynamo traces the first call, which happens after `install()` -- writing
into preallocated buffers with an in-place `copy_`, which is the same idiom the wheel itself uses to get data out of a
compiled forward (`_mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)`). Log proof from the green boot:
`r9700: this model is compile-wrapped; hooking __call__ (forward is captured at construction by
compilation/wrapper.py and would never be reached)`.

**Boot, at the production shape (CTX=256k, graphs, `DFLASH=... DFLASH_N=7`, drafter backend TRITON_ATTN):**
`GPU KV cache size: 2,290,404 tokens, Maximum concurrency for 262,144 tokens per request: 8.74x` against production's
`2,899,840 / 11.08x` -- **the drafter takes 609,436 tokens of pool, -21.0 %**. Target FULL graphs, then
`Capturing model for DFlash2 speculator` + `Capturing dflash2 CUDA graphs (FULL)`, then `Application startup complete`,
and `17*23 -> 391`.

**Acceptance on probe traffic -- and the S3 number retired.** Over the full probe32 load (32x300 x3, 32x1200, 16x300 x3):
`drafts 54,351 / draft tokens 380,457 / accepted 65,673` = **1.21 accepted tokens per verify step**, per position
**58.8 / 31.5 / 15.9 / 7.9 / 3.7 / 2.1 / 1.0 %**. So the 4.80 from S3 was what "count from 1 to 60" traffic buys, not
the average; it stays in the record only as that. For comparison: MTP=1 measured 0.812 accepted per draft, MTP=2 added
0 % because position 1 collapsed to 43.5 %. DFlash2 genuinely drafts better -- 1.21 is still below the point where a
5-layer drafter over 7 slots pays for itself here.

**Throughput at the production shape: it gets worse.** `@16 x300 = 779.5 / 796.0 / 798.9` aggregate
(per-stream 51.4-53.9) versus the **MTP=0 production baseline 830-841** (per-stream 51.9-52.4) -- **4-6 % slower**, and
that is with graphs, where the drafter's cost is best amortized. `@32 x300 = 768.8-798.8` aggregate, per-stream ~36
(no MTP=0 @32 baseline measured yet, so the c16-vs-c32 question (G15/NSEQ) still stands).

**And the drift comes back.** `ple_history_gate 48 16 160` moved **12/48** answers in the control run, which the gate
itself reports as INCONCLUSIVE -- but 12/48 is MTP=1's 13/48 signature, not MTP=0's 4/48. Short answers stay clean:
`MODE=answers REPS=6` = `mean agreement 1.00, 14/14 identical, moved-and-wrong 0`. Read together with G19 (the state
dtype was already float32) and G11 (the residual moves are MoE top-k flips at near-ties), the pattern is now
**consistent: on this family any drafter re-opens depth-drift, drafter-architecture-independent.**

**Verdict for G22, written where someone will find it: not a production candidate on this pin.** Acceptance improved
(0.812 -> 1.21 accepted a step) but on gfx1201 a 5-layer drafter over 7 slots costs more than it returns: -21 % KV pool,
-4..6 % throughput at c16, and the 12/48 depth drift. `MTP=0` stays the default. What G22 changed is the diagnosis: the
lever is the engine's per-step cost (G15 -- MoE/QSA/AR/GDN on RDNA4), not the drafter. The capability is not being
deleted -- `DFLASH=<dir>` is one flag, the launcher adds the drafter backend it needs, and the whole path is now booted
and pinned by tests, so if G15 changes the step economics this arm can be re-priced in one boot.
Not run in this window: the `R9K_TARGET_LMHEAD=off` acceptance arm (given the verdict, it only refines a number that is
already not a win), and any MTP=0 @32 baseline.

## External engine review: SmallTide (raspy135), 2026-12-06 -- phase-aware sampling is the transferable idea

Read at the user's pointer after a forum post claimed GPQA/AIME wins from "temperature 0.9 inside , 0.6 for
the answer". Verified against the repo (HEAD as of today), not the post:

**What it is**: a Rust custom engine (crates: backend-cpu/cuda/hip, cli) for 16 GB+ consumer cards -- gfx1201
explicitly lists "Radeon AI PRO R9700" among supported parts. Native-weight repack (no GGUF): ~21 GB safetensors
(dense FP8 + vision) + 14.7 GB `.stide` expert pack (NVFP4), PLE table read zero-copy from NVMe at 0 GiB VRAM.
Adaptive residency = TideLM 3-tier paging with threshold rescue: missing experts are loaded inline when their
routing share clears a moving gate (~80% budget spend per zone); below-gate misses are SKIPPED and renormalized --
their own LIMITATIONS.md: ~96% next-token agreement with the full model, NOT reproducible run to run (residency
follows traffic), rescue ~0.7 ms/expert, no-rescue decodes ~1.5x faster. Single-user shaped: concurrent requests
share batched rounds and lose speculative decoding; an image encode pauses every other request 0.3-0.8 s; no video.

**The benchmark claims, read skeptically**: "87.88% GPQA beats official BF16 86.90%" is +2 questions of 198
(~1 sigma -- noise); AIME 93.33 vs 90.00 is +1 question of 30 (noise; their doc's honest claim there is "NVFP4
degrades nothing", both precisions stalling on the same two problems). The part with substance is their INTERNAL
fixed-budget A/B: flat T=0.7 -> phase-aware 0.9/0.6 cut length stalls 33 -> 26 and all 7 newly-completed GPQA
questions were correct (+3.53 pp at N=198, still ~1 sigma but mechanistically coherent: hot thinking escapes
repetition attractors, cool answer keeps output clean).

**How they implement it** (qwen4_server.rs, verified): per emitted token, THINK_START sets in_think=true,
THINK_END clears it; each decode step picks `step_temp = if in_think {thinking_temperature} else {temperature}`.
Trivial because they own the sampler. vLLM has NO native equivalent (grep: no thinking_temperature/phase-aware
anywhere in the pinned wheel; SamplingParams are fixed at request start). Port options, cheapest first:
  (b) gateway two-pass -- request 1 with stop=[""] at T=0.9 for the thinking span, request 2 continues from the
      cached prefix at T=0.6 for the answer; incremental prefill is just the thinking tokens (~0.3-1 s against a
      60 s+ long-thinking generation). Zero engine risk.
  (a) engine patch -- per-step dynamic temperature in the sampler path: deep surgery on a pinned wheel, and it
      only pays if our traffic actually stalls/loops (the 2026-11-16 degeneration incident is the precedent that
      makes this worth MEASURING first, not building first).
Not relevant to us: expert paging (we are VRAM-rich; it costs speed AND reproducibility -- both things we sold),
their vision path (far behind: no video, encoder pauses the server). One artifact worth remembering:
RadixArk/Qwen4-35B-A3B-Dflash2 (~790 MB) is a PUBLIC DFlash2 drafter for this checkpoint -- if G22 is ever
reopened on vLLM (aux-capture correctness + KV-pool cost were the blockers, not drafter quality), that is the
weights to reach for. Their 66 tok/s decode figure is one 16 GB card WITH paging; our production is 203-205
tok/s single-stream on 4x R9700 fully resident -- different resource envelope, no comparison intended.

### Phase-aware sampling A/B on our stack: MEASURED, REJECTED (2026-12-06)

bench/phase_temp_ab.py -- AIME 2024 (N=30, integer answers), three arms on identical client-rendered
prompts (checkpoint's chat_template.jinja via completions API, so the two-pass arm is a token-exact
continuation landing on the prefix cache; per-problem seed for pairing). Arms: flat T=1.0/top_p 0.95/
top_k 20 (= the checkpoint generation_config = what production serves clients that pass no temperature),
flat T=0.7, and phase = two-pass 0.9 (stop at think-end) -> 0.6 continuation, budgets split 12288/4096
so every arm's total cap is 16384. Two independent runs (engine non-determinism under concurrency+MTP
means same-seed generations still differ run to run -- the stall sets move):

| run | flat1.0 | flat0.7 | phase 0.9/0.6 |
|-----|--------:|--------:|--------------:|
| 1   | 26/30   | 25/30   | 23/30         |
| 2   | **28/30** | 26/30 | 26/30 (acc-on-answered 88%) |

The mechanistically stable finding is not the totals but the ERROR TYPE: **flat T=1.0 produced ZERO
confidently-wrong answers in either run -- every loss was a cap stall** (run2: wrong={63,81}, both
stalled). The phase arm produced 2-3 genuine answer errors per run (#71/#89 in run1; #62/#64/#89 in
run2, all clean \boxed extractions, finish=stop): T=0.9 thinking sometimes derails the chain on this
checkpoint and the cool 0.6 continuation just makes the wrong answer look clean. SmallTide's stall-escape
benefit did not transfer: pass1 stalls (5) ~= flat arms' stalls (4-5), and their GPQA@16K regime had more
stalls to rescue than our AIME@16K does.

Secondary findings worth keeping: (a) the prefix-cache continuation machinery itself works beautifully --
pass2 warm wall avg 5.8 s, and it RESCUED 4 of phase's own 5 thinking-stalled problems in run 2 (continuing
from truncated thinking + the appended tag still reached correct answers); if a phase-aware recipe ever pays
off elsewhere, the plumbing is proven and cheap. (b) Run 2's flat T=1.0 at 93.3% equals SmallTide's best
published AIME number (93.33%, their phase-aware arm) -- our production default already matches it with no
temperature trickery. (c) Scorer bug found and fixed en route: run 1 extracted by pattern PRIORITY and read
a mid-reasoning hypothesis ("answer is 252") over the final \boxed{204}; extract_answer is now POSITION-based
(last match in text wins). Do not reintroduce priority ordering.

Decision: **no gateway two-pass plumbing, no engine patch, production sampling defaults unchanged.** The
binding constraint at a 16K cap is stalls, and the lever for those is budget (max_tokens), not temperature
phase -- consistent with SmallTide's own GPQA arm jumping 80.3%->87.9% when only the cap moved 16K->65K.
Clients that want fewer truncated long-thinking answers should ask for a larger max_tokens (our
--override-generation-config already permits up to 65536).
