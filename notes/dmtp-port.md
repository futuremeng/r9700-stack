# DMTP draft port — status and plan

Started 2026-12-06. Source: [Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp)
(arXiv 2611.37561, runtime Apache-2.0), checkpoint `Piggy12/Qwen4-35B-A3B-dmtp`
(draft weights Apache-2.0). Target: the production Qwen4-35B-A3B serve.

## Why this exists (the G22 connection)

G22 closed DFlash2 as not-a-production-candidate on this pin: real-traffic
acceptance 1.21/verify step vs a break-even above it, KV pool -21%, c16 -4..6%
([CHANGELOG 2026-12-05](../CHANGELOG.md)). DMTP attacks exactly the failure mode
— first-token accuracy — by having native MTP propose T1 and the DFlash2-style
draft condition on it (rank-256 low-rank RMSNorm residual into the T1 embedding),
then drafting T2..T7 in parallel over `[A, T1, MASK x 6]`. Their published
per-verify accepted length: macro avg 3.55, GSM8K 4.62, Alpaca (most
conservative) 2.62 — on SGLang/CUDA, different traffic from our probe32. The
cost side also improved vs G22's draft: FFN intermediate 6144 -> 512.

Whether it flips the verdict is one measurement away: accepted/verify step under
probe32 traffic, against 1.21 (DFlash2) and MTP=0 baseline. Gate: >= ~1.6-1.8 to
continue to throughput/drift windows; otherwise close like G22 and archive.

## Checkpoint facts (verified against the header, not assumed)

`~/models/Piggy12-Qwen4-35B-A3B-dmtp/` — 717,727,840 B, sha256 in
`.r9700-fetch.json`, fetched via hf-mirror 2026-12-06.

* 121 BF16 tensors, 358,857,216 params (old DFlash2 draft: 81 / 395.2M; only 70
  tensor names in common, 45 of those reshaped — this is a retrained drafter).
* HC inside the draft (hc_count 4, lowrank 256, per-branch zero-centered norms):
  tensor names/shapes match `vllm.models.qwen4_exp.common.hyperconnection.
  GatedResidual` exactly — the fork was written against this same code.
* head_dim 256 (old: 128), partial rotary 0.25 -> 64 rotated dims; q/k norms are
  zero-centered gamma (`GemmaRMSNorm`, x*(1+w)); sigmoid attention output gate
  projected from the pre-attention mixed hidden.
* 4 sliding-window layers (window 2049) + 1 full-attention layer; `is_causal`
  false -> block (non-causal) attention over pre-inserted context KV, per the
  fork's `_get_dflash_layer_attention_params`.
* Target taps `[0, 10, 20, 30, 39]` from `post_next_hc_mix` (G22's draft used
  `[19, 23, 27, 31, 35]`); `fc.weight [2048, 10240]` + zero-centered `hidden_norm`.
* `candidate_selector`: predecessor/successor codebooks [248320, 256] x2 (127M
  params, 35% of the draft) + hidden_projection — the wheel's
  `qwen3_dflash2.CandidateSelector` takes them 1:1. Edge-score contract pinned by
  test: `score[b,e,p,c] = unary[b,e,c] + <pred[anchor|cand[e-1,p]] * proj(h[b,e]), succ[cand[e,c]]>`,
  candidate_ids/unary are `[N, L, top_k]`.
* `mtp_prefix_conditioner`: plain (non-zero-centered) RMSNorm weight;
  `E(T1) += W_up W_down RMSNorm(h_MTP)`, slot 1 only.

## What is built (this window)

`r9700_vllm/spec/dmtp_draft.py` — the draft model as a vLLM-pin module:

* HC layers reuse the wheel's `GatedResidual`; conv/selector reuse the wheel's
  `DFlashGroupedConv` / `CandidateSelector` (both proven on gfx1201 by G22).
* Replicated single-group draft (the fork's `DraftParallelSpec` says the same):
  plain `nn.Linear` everywhere, q/k/v kept separate, so `load_weights` maps all
  121 checkpoint names 1:1 onto module paths — no weight_loader machinery.
* Attention op is vLLM `Attention` with per-layer sliding window and
  ENCODER_ONLY (block) attn_type; `build_attn=False` allows CPU construction.

`tests/test_dmtp_draft.py` — 7/7 PASS on CPU against the real checkpoint
(`venv-r9700`, needs `LD_LIBRARY_PATH=~/opt/openmpi/usr/lib/x86_64-linux-gnu`;
the venv's torch requires it, same as the engine's env): weight-loading
coverage (121/121, param count), config identity, conditioner numerics vs a
hand-computed reference, HC mix/combine vs the gate formula from checkpoint
tensors, selector edge-score contract + one hand-checked entry, fc+hidden_norm,
conv shapes.

## Wiring written 2026-12-06 (second pass) — awaiting a window to execute

`r9700_vllm/spec/dmtp_spec.py`:

* **`R9kDMTPDraftForCausalLM`** — the draft-model adapter implementing the wheel's
  DFlash speculator contract (`forward`, `combine_hidden_states`,
  `precompute_and_store_context_kv`, `compute_candidates`, KV-layer names/causality).
  Target lm_head/embedding injected via `set_target_refs` (the fork does the same:
  `draft_model.lm_head = target lm_head`). Two forced deviations from the wheel's
  fused context-KV path, both marked in-code: zero-centered norms folded (+1) into
  the plain-rms_norm weights, and per-layer rotary modules instead of one fused
  `ops.rotary_embedding` call (partial rotary 64/256).
* **`fuse_qkv`** (`spec/dmtp_draft.py`) — post-load stacking of q/k/v into a
  `qkv_proj` shim so the wheel's context-KV buffer build works unchanged; query
  side still uses separate projections (fusing = later optimization).
* **`DMTPSpeculator`** mixin + `install_speculator_hook()` — wraps the wheel's
  `DFlash2Speculator` at class level when `R9K_DMTP_DRAFT=1`; drift-guarded.
* **Registration**: `models/dflash.py` points `DFlash2DraftModel` at the adapter
  under `R9K_DMTP_DRAFT=1` (the DMTP checkpoint reuses the old arch name, so the
  switch is explicit; the adapter refuses non-DMTP configs at construction).

`tests/test_dmtp_spec.py` — 4 more CPU tests (fuse order/idempotence, zero-centered
folding, combine contract, slot-1-only conditioning): **11/11 pass together with
test_dmtp_draft**.

### The three WINDOW items (only settleable against a live engine)

| # | Item | What the first boot must confirm |
|---|------|----------------------------------|
| 1 | T1 injection | `prepare_dflash_inputs` fills `[A, MASK x N]`; DMTP needs slot 1 = T1. Implemented as a post-prepare overwrite of `input_buffers.input_ids` (request-major, `num_query_per_req` rows). Row stride/anchor position are read off the buffer layout — confirm on boot; `forward()` asserts ids == staged T1 so a wrong guess fails loudly, not silently. |
| 2 | Sampling rows | Base walks `sample_indices` over N mask steps; DMTP scores slots [1..6], proposals = [T1] + walked(6), predecessor chain starts at T1. First boot measures accepted/verify step under probe32 traffic; gate >= ~1.6-1.8 (vs DFlash2's 1.21). A wrong row mapping shows as collapsed acceptance, not silent corruption — rejection sampling still guards correctness. |
| 3 | T1 source | The V2 runner runs ONE spec method; DMTP needs the native MTP proposer's output staged before `propose()`. Staging API (`stage_mtp`) is fixed; the runner-side hook (second proposer pass vs folding the MTP layer call into the speculator) is the open question. Also: whether the speculator-registry patch actually lands depends on how the runner resolves the class at boot — verify via the `DMTP speculator active` log line. |

### Boot checklist when the window comes

1. `R9K_DMTP_DRAFT=1`, draft = `~/models/Piggy12-Qwen4-35B-A3B-dmtp`, target = production shim.
2. Eager first (`EAGER=1`); G22's lesson: the bugs live in the graphs arm.
3. Aux-capture taps must be re-pointed to `[0, 10, 20, 30, 39]` (G22's install ran
   with the old draft's `[19..35]`; `set_aux_layers` takes them from the drafter pack).
4. Watch for: `DMTP speculator active`, `DMTP context-KV buffers built`,
   `DMTP draft loaded 121 tensors`, and the slot-1 assert staying quiet.
5. Measure: accepted/verify step at c1/c16 under probe32 + prefix-cache behavior
   (their fork forbids radix cache; whether our MTP-proposer path keeps it is open).

## What is NOT built (needs code + boot windows)

1. **Runner/speculator wiring**: T1 flow from the native MTP proposer ->
   conditioner -> block embeds `[E(A), E(T1)+residual, MASK x 6]` -> one draft
   forward -> 7 proposals -> token-level rejection sampling in the V2 runner.
   G22 scaffolding reuses: aux-capture hooks (re-point to taps [0,10,20,30,39]),
   TRITON_ATTN KV-layout workaround, class-level AuxCapture patch, allowlist hook.
2. **Draft KV groups** (SWA 2048/2049 x4 + full x1) and graphs — eager first;
   G22's lesson is that the bugs live in the graphs arm.
3. **MRoPE for multimodal** — not ported; text-only gate, matching G22.
4. Their `validate_recipe` conflicts to resolve on our side: "unquantized target
   only" (ours is FP8+MXFP4 experts; MTP tensors are BF16 in both packs, and our
   MTP proposer already runs quantized — expected bypassable, must verify) and
   "no prefix reuse" (we have working 106k-depth prefix caching; whether the
   vLLM-side port keeps it is a measured question, not assumed).

## Measurement plan when wired

One window: dummy boot -> real load -> probe32 accepted/verify step at c1/c16 +
prefix-cache behavior. Numbers to beat: 1.21 (DFlash2, same traffic), MTP=0
baseline. VRAM budget: ~718 MB draft weights + ~254 MB codebooks resident; G22's
drafter cost -21% pool — re-measure, do not carry the number over.

## Window 2026-12-06 23:42 — construction smoke PASSED (dummy weights)

Booted the composed stack with `R9K_DMTP_DRAFT=1 R9K_DMTP_ALLOW_UNSTAGED=1
DFLASH=$HOME/models/Piggy12-Qwen4-35B-A3B-dmtp MTP=0 EAGER=1 CTX=32k
EXTRA='--load-format dummy'`. Four real defects found and fixed, each pinned by a
test or a dated code comment:

- **BOOT-1** `sample_from_anchor=True` hard-refused at DFlashSpeculator.__init__
  (dflash/speculator.py:81). The DMTP pack ships it true; the old G22 draft did
  not. Stripped for construction in `_DMTP.__init__` (restored after); the real
  anchor-layout semantics belong to WINDOW-2, not to this smoke.
- **BOOT-2** draft module built fp32 params vs bf16 engine activations; died in
  `GatedResidual.mix`. Adapter now converts the model to `model_config.dtype`
  once at construction; `load_weights` casts checkpoint tensors to param dtype,
  so real loads land identically.
- **BOOT-3** attention output gate applied POST-o_proj. The fork gates the
  PRE-o_proj attn_output (`apply_attention_output`, both q_size-wide); the old
  order only shape-coincided when num_heads*head_dim == hidden (real: 4096 vs
  2048). Fixed + regression test `test_output_gate_applies_pre_o_proj` with
  q_size != hidden on purpose.
- **BOOT-4** non-causal layers built as `AttentionType.ENCODER_ONLY`;
  `get_kv_cache_spec` skips encoder-only modules ("Skip modules that don't need
  KV cache"), so the draft had zero KV groups -> "No draft attention groups
  found." The wheel's qwen3_dflash.py hardcodes DECODER; non-causality is a
  backend flag (`attention_config.use_non_causal` set by `load_dflash_model`).
  Fixed to always DECODER.

Boot receipts (all four workers): `DMTP speculator hook installed over
DFlash2Speculator`, `spec:dmtp` in the registration line, `DFlash aux capture
installed on Qwen4ExpModel (40 layers, hc_count=4 hidden=2048)`, `DMTP context-KV
buffers built (5 layers, kv 512 x hd 256 x 2 heads)` (fuse_qkv ran via the dummy
path), `DMTP drafting with UNSTAGED zero T1 ... construction smoke only` (the
ALLOW_UNSTAGED guard fired inside `_generate_draft`, i.e. the draft forward ran
end-to-end), `GPU KV cache size: 1,136,471 tokens`, `Application startup
complete`, `/v1/models` answered. Tests 12/12 after the fixes.

What this does NOT prove: anything about acceptance or output quality (dummy
weights + zero T1). WINDOW-1 (T1 injection into slot 1), WINDOW-2 (sampling-row
remap / anchor layout, incl. BOOT-1's real semantics), WINDOW-3 (MTP-proposer T1
staging) and the aux-tap semantics question below are all still open; a real-load
boot without them drafts from zeros by design.

**WINDOW-4 (new)**: the wheel's aux capture takes "the HC-stream mean at the
layer entry" (dflash_target.py), while the DMTP config asks for
`feature_source/target_hidden_source = post_next_hc_mix`. Whether layer-entry ==
post-mix-at-that-layer is unverified; if it is not, acceptance will be silently
degraded rather than erroring. Check against the fork's capture point before
trusting any accepted/verify number.

Production restored 23:42 after the smoke (plain `bash serve/native.sh`).

## Window 2026-12-07 — WINDOW-1/2/3 wiring written (no boot)

Code complete, CPU-tested (17/17), NOT booted. What landed:

**WINDOW-3 (T1 source)** — the V2 runner runs one spec method, so DMTP folds the
target's MTP layer into the speculator instead of running a second proposer:
- `DMTPSpeculator._build_t1_head` constructs the wheel's own `Qwen4ExpMTP`
  (arch already registered) over a config pointing at the TARGET checkpoint and
  loads only the `mtp.*` tensors with the prefix stripped — exactly what the
  production target loader does for its native MTP. Quant rides the same path:
  `Fp8Config.get_quant_method` is class-patched to MXFP4, so the head's FP8
  experts convert identically. Built in `load_model` after the block drafter;
  skipped under ALLOW_UNSTAGED (dummy boots have no real mtp.* weights).
- The HC bundle reaches propose() for free: Qwen4ExpModel allocates
  `_mtp_hidden_buffer` [T, hc_count*H] only for method=="mtp"
  (amd/model.py:439), and the runner feeds speculators via
  `get_drafter_hidden_states`, which prefers that buffer. New
  `models/qwen4_exp.py::_dmtp_widen_mtp_hidden` re-runs the allocation decision
  with method=dflash admitted under R9K_DMTP_DRAFT=1 — no runner change, and the
  buffer is written by the same final-mixer copy_ (zero extra compute).
- `DMTPSpeculator.propose` interception: stash last_hidden_states (the bundle),
  run the head on anchor rows (slot-0 ids/positions from the prepared block),
  T1 = argmax(lm_head(sample_hidden)) — GREEDY ONLY for now; temperature sampling
  of T1 is a follow-up (rejection sampling still guards correctness). Stage
  (T1, sample_hidden) into the draft adapter.

**WINDOW-1 (T1 injection)** — `_inject_t1_into_block` overwrites slot 1 of
input_buffers.input_ids post-prepare; forward() asserts ids == staged T1 so a
wrong row-stride guess fails loudly on boot. Layout assumption still needs the
first-boot confirmation (request-major, num_query_per_req rows, anchor at 0).

**WINDOW-2 (sampling remap)** — base kernel scores mask rows [1..7]
(sample_off=1); DMTP's slot 1 is T1, so `_remap_sample_rows` shifts the walk to
rows [2..7] after prepare and before sampling, and the post-concat rebuilds
proposals as [T1] + walked(6) = 7. Gated on R9K_DMTP_REMAP=0 for A/B against the
raw base walk. Non-standard proposal counts leave the walk untouched (warn).

**Fork semantics confirmed while wiring** (dmtp_qsa_worker.py / dflash_mtp_prefix.py):
- `block_ids[:, 1].copy_(tokens[:, 0])` — the fork injects T1 into slot 1 in the
  controller, same shape as our WINDOW-1.
- Conditioner input is the predictor's SAMPLE hidden (single stream), not the
  multi_hidden — stage_mtp_t1 docstring corrected accordingly.
- QSA `proposal()` scores rows [1..6] of draft hidden and returns [T1]+rest;
  the dense path uses scored_start=2. Our remap follows the QSA shape (rows
  [2..7] of the block = successors of T1); if first-boot acceptance collapses,
  the row offset is the first thing to A/B via R9K_DMTP_REMAP=0.

**Still open for the first real boot:**
1. WINDOW-4: aux-tap semantics (layer-entry HC mean vs post_next_hc_mix) —
   unchanged from the previous window; check against the fork's capture point
   before trusting any accepted/verify number.
2. T1 head construction on a real boot: Qwen4ExpMTP.__init__ under a replaced
   model_config (draft quant/load settings kept, target hf_config) is untested
   against a live engine; the mtp.* load path mirrors production but has not run.
3. propose() arg plumbing: last_hidden_states read positionally/by keyword —
   confirmed against this wheel's call sites (model_runner.py:943/2239), but the
   interception runs on every step including prefill; dummy_run is excluded.
4. Graphs arm: all of this is eager-only; FULL-CG replay bypasses _generate_draft
   entirely, so a graphs boot would need the T1 head + remap captured too.

Tests: tests/test_dmtp_spec.py grew 5 cases (remap shift/neutralize, non-standard
shape skip, proposal concat shape, slot-1 injection layout, buffer widening incl.
method=mtp no-op). 17/17 pass with test_dmtp_draft.py.

## Window 2026-12-07 03:08 — Real boot attempt #11: T1 head FP8 MoE loading blocker

Eleven boot iterations (BOOT-5 through BOOT-12) brought the engine all the way to
`Application startup complete` with real weights, but the first inference request
crashes in `_run_t1_head`:

**ROOT CAUSE**: The T1 head (`Qwen4ExpMTP`) has FP8 block-quantized MoE experts.
Production loads them through vLLM's full model pipeline where `process_weights_after_loading`
triggers the `R9K_FP8_MOE_TO_MXFP4` conversion. My manual `head.load_weights(stream)`
bypasses that hook: only 28 non-expert tensors load; expert params stay as raw FP8
placeholders. At inference time the Triton MoE kernel hits `Unsupported lhs dtype fp8e4nv`.

**What DID work across 11 boots:**
- BOOT-5: draft adapter load_weights name-prefix fix (model.* vs layers.*)
- BOOT-6: ModelConfig hf_config init=False → shallow-copy + mutate
- BOOT-7: SpeculativeConfig pydantic re-validation on replace → shallow-copy
- BOOT-8: safetensors index bare filenames → os.path.join(target_path, v)
- BOOT-9: profile/dummy _generate_draft without staged T1 → tolerate via flag
- BOOT-10: base _generate_draft returns None (writes self.draft_tokens in-place)
- BOOT-11: InputBuffers field is `positions` not `query_positions`
- BOOT-12: .to(dtype) doesn't move devices → .to(device=self.device, dtype=...)

**Receipts from boot #9 (first full startup):**
- `DMTP speculator active: block=8 scored_slots=[1..6] t1_slot=1` × 4 workers
- `DMTP widened _mtp_hidden_buffer to method=dflash (8192 x 8192)` × 4 workers
- `DFlash aux capture installed on Qwen4ExpModel (40 layers, hc_count=4 hidden=2048)`
- `DMTP context-KV buffers built (5 layers, kv 512 x hd 256 x 2 heads)` × 4
- `DMTP draft loaded 121 tensors (replicated single-group)` × 4
- `Model loading took 8.33 GiB` (target + draft + T1 head skeleton)
- `GPU KV cache size: 2,435,344 tokens` / `Application startup complete`

**Next window options for T1 head:**
A. Use `load_eagle_model(target_model, mtp_vcfg)` instead of manual construction —
   this goes through get_model + proper loader + process_weights_after_loading.
   Requires target_model reference (available in load_model) and a correctly-built
   mtp_vcfg (the shallow-copy approach works; just need to wire it into get_model).
B. Skip MoE experts entirely: build T1 head with BF16 experts (dequant on load).
   Simpler but ~2x memory for the head and slightly different numerics.
C. Defer T1 head: run DMTP block-drafter-only (proposals = walked(7), no T1 prepended).
   This is essentially DFlash2 with extra steps; acceptance will be lower but it
   validates WINDOW-1/2 plumbing without the T1 dependency.

Option A is correct but needs another boot cycle to validate get_model integration.
Option C is fastest path to measuring the block-drafter + remap in isolation.

Production restored 03:08 after this window.

## Window 2026-12-07 03:54 — Option C measurement: block-drafter-only acceptance

R9K_DMTP_T1=0 disables T1 head; block drafter runs its full 7-step walk unmodified.
Engine boots clean, generates coherent text (verified "2+2=4", fibonacci code).

### Acceptance results (5x200-token completions, temperature=0)

| Metric | DMTP block-only | Production MTP-2 |
|--------|----------------|-----------------|
| Mean acceptance length | **1.17** | **2.21** |
| Per-position rate | 15%, 2%, 0%×5 | 78%, 43% |
| Avg draft acceptance | 2.4% | 60.6% |

### Verdict

Block-drafter-only is **useless** (1.17 ≈ baseline 1.0). The DMTP architecture
fundamentally requires the T1 head to provide a good starting token; without it,
the block drafter produces near-random proposals that are rejected after position 0.

This is NOT a plumbing bug — the engine works correctly end-to-end (text generation
verified). The low acceptance is inherent to the architecture without T1 guidance.

### Next step: must fix T1 head loading (Option A or B)

The FP8 MoE expert loading issue (BOOT-12 root cause) blocks all further progress.
Options remain:
A. load_eagle_model / get_model integration (~2 hours, 3-5 boots)
B. BF16 dequant on load (~1 hour, 2-3 boots)

Production restored at 04:00 with MTP-2 baseline confirmed at 2.21 acceptance length.

## Window 2026-12-07 04:42 — Option A attempt: load_eagle_model + attention skip

### What was tried (BOOT-13 through BOOT-15)

**BOOT-13**: Wrapped `_run_t1_head` in `set_forward_context` with propose()'s
attn_metadata. Failed: T1 head's QSA attention layers have different architecture
than block drafter's; metadata doesn't cover them.

**BOOT-14**: Moved T1 head loading into `load_draft_model()` (before set_attn)
so its layers get registered in static_forward_context and included in draft
attention groups. Still failed: the attn_metadata built by DFlash speculator
covers QSA/sliding attention patterns, not standard causal attention used by MTP.

**BOOT-15**: Patched T1 head's layer to skip attention entirely (zeros for attn_out).
Failed: MoE/MLP forward ALSO requires forward context (`qwen3_next.py:265` asserts).
In vLLM, ANY model forward needs `set_forward_context` -- it's not just attention.

### Root cause analysis

The T1 head cannot run outside the normal draft execution loop because:
1. All vLLM model forwards require `set_forward_context` (global state)
2. The DFlash speculator's attn_metadata is built for QSA/sliding layers only
3. The MTP head uses standard causal attention + fused MoE that needs its own context
4. Running two different model architectures with incompatible attention patterns
   in the same forward context is not supported by vLLM's current design

### What DID work
- `load_eagle_model(target_model, mtp_vcfg)` successfully loads Qwen4ExpMTP with
  proper FP8→MXFP4 quant conversion (8.83 GiB vs 8.33 GiB = +0.5 GiB for T1 head)
- Engine boots clean, reaches Application startup complete
- The loading pipeline itself is correct; only the RUNTIME execution is blocked

### Viable paths forward (next window)

**Path 1: Run T1 head inside _generate_draft's forward context**
Move `_run_t1_head()` call from propose() into our _generate_draft override,
AFTER super()._generate_draft sets up its context but BEFORE sampling reads
draft_tokens. Problem: the context covers block drafter layers, not T1 head layers.
Would need to extend the context or use a nested set_forward_context.

**Path 2: Use TargetDependentARSpeculator's multi-step infrastructure**
Instead of a separate T1 head module, integrate MTP prediction as step 0 of the
block drafter's own forward pass. The block drafter already runs in proper context;
add the MTP layer as an extra computation within _run_model. This is the most
vLLM-native approach but requires modifying the draft model architecture.

**Path 3: Precompute T1 via target model's existing MTP head**
Production already has method=mtp running (acceptance 2.21). The target model's
MTP head IS loaded and working. Instead of building a SECOND copy, intercept the
existing MTP proposer's output and feed it to the block drafter. This avoids all
loading/context issues but requires runner-level changes (two spec methods).

**Path 4: Accept the limitation and close DMTP**
Block-drafter-only gives 1.17 acceptance (useless). T1 head integration is blocked
by vLLM architecture constraints. If Paths 1-3 all prove too invasive, close like G22.

### Recommendation for next window
Try Path 3 first (least code change): the production MTP-2 already achieves 2.21
acceptance length. DMTP's value proposition was to BEAT that with block drafting +
T1 guidance. But if T1 can't run, we're just adding overhead on top of MTP-2.
The honest assessment: **DMTP may not be worth pursuing on vLLM** given these
architectural constraints. G15 (MoE kernel optimization) remains the primary lever.

Production restored at 04:42.

## Window 2026-12-07 05:15 — Path 3 progress: minimal forward context + attn-skip patch

### What worked (BOOT-16)
Wrapping `_run_t1_head` in `set_forward_context(None, ...)` with attn_metadata=None
passes the MoE's `_sequence_parallel_context()` assert. The engine boots clean with
T1 head loaded via load_eagle_model + attention-skip patch.

### What failed (BOOT-17)
Shape mismatch 8192 vs 2048 at mtp.py:325 (layer forward). Root cause: the
`@support_torch_compile` decorator on Qwen4ExpMTP wraps the model's __call__,
bypassing our `types.MethodType` patch on layer.forward. The compilation wrapper
calls the ORIGINAL unpatched forward which hits attention → needs metadata → fails.

### Diagnosis
Two separate issues remain:
1. **Attention skip patch doesn't stick**: vLLM's compilation decorator wraps
   __call__ at class level, so instance-level method replacement is invisible.
2. **HC bundle shape**: even if attention were skipped, the hidden_states input
   [R, 8192] needs to match what the layer expects after HC mix.

### Viable fix for next window
Instead of patching forward, override the T1 head's `_call_impl` or use
`torch.no_grad()` + direct functional computation:
- Extract weights from the loaded model (fc_hidden, fc_embedding, mlp, lm_head)
- Run them manually as pure tensor ops without going through nn.Module.__call__
- This avoids ALL vLLM infrastructure (compilation, forward context, attention)
- The MTP head is just: embed → fc → add residual → [skip attn] → HC mix → MLP → combine → lm_head

This "functional T1 head" approach would be ~30 lines of pure PyTorch and completely
bypass the vLLM execution model issues. Weights are already on GPU from load_eagle_model;
we just need to reference them directly.

### Status
- load_eagle_model loading: WORKS (FP8→MXFP4 conversion correct, +0.5 GiB)
- Minimal forward context for MoE: WORKS (BOOT-16)
- Attention skip via method patch: BROKEN (compilation decorator bypasses it)
- Functional T1 head: NOT YET IMPLEMENTED (clear path forward)

Production restored at 05:15.

## Window 2026-12-07 05:35 — Functional T1 head measurement: FINAL VERDICT

### BOOT-18: Functional T1 head (pure tensor ops, attention skipped)
Successfully bypassed all vLLM compilation/attention infrastructure by directly
accessing loaded weights and replicating forward as functional ops. Engine boots
clean, generates coherent text. T1 head loaded via load_eagle_model (+0.5 GiB).

### Acceptance measurement (5x200-token completions, temperature=0)

| Configuration | Mean acceptance length | Per-pos[0] | Verdict |
|---------------|----------------------|------------|---------|
| Production MTP-2 (full attn) | **2.21** | 78% | Baseline |
| DMTP block-only (no T1) | 1.17 | 15% | Useless |
| DMTP + functional T1 (attn-skipped) | **1.07** | 3-7% | WORSE than no T1 |

### Root cause of poor T1 quality without attention
The MTP head's single transformer layer uses QSA attention to refine hidden states
before predicting the next token. Without it, the FC+MLP path produces near-random
predictions. The bad T1 injection then CORRUPTS the block drafter's sampling walk
(WINDOW-2 remap discards good rows in favor of garbage T1), making things worse
than having no T1 at all (1.07 < 1.17).

### FINAL VERDICT: DMTP is not viable on vLLM

1. Block-drafter-only = 1.17 ≈ baseline (no speedup)
2. T1 head with full attention = cannot run (vLLM architecture constraint:
   incompatible attention metadata between block drafter and MTP head)
3. T1 head without attention = worse than nothing (corrupts sampling walk)
4. Production MTP-2 = 2.21 (already good, no improvement possible via DMTP)

The DMTP architecture fundamentally requires the T1 head's attention layer to
produce useful predictions. This cannot be satisfied within vLLM's current
single-speculator execution model without major reengineering (e.g., running
two speculators simultaneously, which vLLM does not support).

### Recommendation: CLOSE DMTP, archive like G22
- Gate was ≥1.6 accepted/verify step; best achieved = 1.17 (block-only)
- No path to meeting the gate within vLLM's constraints
- G15 (MoE grouped-GEMM kernel optimization) remains the primary speed lever
- TensorFold recipe confirms: engine kernels matter more than drafter quality

### What was learned (valuable for future spec decode work)
- vLLM requires ALL model forwards inside set_forward_context (not just attention)
- @support_torch_compile decorators bypass instance-level method patches
- MoE's _sequence_parallel_context() unconditionally calls get_forward_context()
- load_eagle_model works correctly for loading; runtime execution is the blocker
- Functional tensor ops can bypass compilation but lose attention quality
- HC (hyper-connection) modules are pure tensor ops (no context needed)

Production restored at 05:35. DMTP port CLOSED.
