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
| `model_type` | `qwen4_moe` |
| hidden / layers | 2048 / 40 (3x GDN + 1x QSA period) |
| QSA | head_dim **256**, 16 Q / 2 KV heads |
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
* PLE fp8: 10M x 2048 x 1 B = **20.5 GiB total, host-pinned** (TP-sharded: 5.1 a rank). (Arithmetic from the table shape.)
* Host memory, the formula this box measured on Flash-Next (`38.7 PLE-int6 + TP x OFFLOAD_GB + TP x 4.3 + page cache`,
  notes/native-4xr9700.md): swapping the PLE term for the fp8 one gives **20.5 + 4 x OFFLOAD_GB + 17.2 + cache ~= 38 GiB
  at OFFLOAD_GB=0** against 93.8. The swap is arithmetic; the 4 x 4.3 term riding unchanged onto this checkpoint is UNMEASURED.
* KV: fp8 KV cache ~= **10.2 KB/token (ESTIMATE -- verify against the boot log's pool line)** -> a 1M-token single
  request ~= 10.5 GiB. The 256k-profile pool lands around 5-6M tokens (ESTIMATE; the boot log decides).
* 1M is one request at a time: NSEQ=1, graphs off (the PLE piecewise-replay fix vllm#62675 is NOT in the pinned
  wheel), images off (the encoder-cache budget follows the window -- on the sibling checkpoint a 1,046,529-token
  budget killed a worker at init). "The pool is bigger at 1M" is a 256k effect (sizing bounded by NBT), not a 1m one.

## Engine gates, in the order to fail them

The bridge: `tools/qwen4moe-shim.py` composes a checkpoint dir of relative symlinks whose `config.json` is
rewritten to name the STOCK architecture (`Qwen4Moe* -> Qwen4Exp*`, `model_type: qwen4_moe -> qwen4_exp`) and
writes `.r9700-qwen4moe.json` as the provenance sidecar the launcher detects the family from -- because the
compose step rewrites exactly the strings a config grep would look for. This is the checkpoint-compat-layer
trick the EXL3 route already uses (`serve/ds41-exl3.sh` composes its dir the same way); the engine stays 0.32.

| Gate | What decides it | If it fails |
|---|---|---|
| G1 arch wiring | `--load-format dummy` boot of the composed dir: construction reaches the KV-profile line. Dummy proves wiring, not weights | the config rewrite missed a field the stock config class demands |
| G2 PLE fp8 loader | real load: does the stock fp8 method take an *embedding* target, or does the plugin's int6 hook (`ple/int6.py`, int6-only by design) stand aside silently? | plugin branch: dequant-gather the n-gram rows, or host-resident dequant |
| G3 QSA head_dim | `attn/qsa.py` `_fits` with head_dim **256** (Flash-Next: 128) | `R9K_QSA=stock` and keep the plugin for the rest |
| G4 PLE piecewise-replay padding | graphs ON at any depth | backport vllm#62675 (parked since Flash-Next reported `ple_layer_ids=None`); until then EAGER at 1m, graphs a measured opt-in at 32k/256k |
| G5 reasoning parser | boot with the `qwen3` parser default | probe parser names at boot; the fail is loud |
| G6 hf_quant_config.json | the MTP draft path reads this file (Super-VL lesson) even when config.json carries quantization_config | the shim synthesizes it from quantization_config (it does, for fp8) |
| G7 vision kwargs | the Qwen `size` kwarg in `--mm-processor-kwargs` against this processor | compose ships the same preprocessor files; if rejected, `"{}"` like the nemotronh branch |

Silent-failure watch: the class-name hooks in `attn/qsa.py`, `comm/pipe.py:install` and friends match on
`Qwen4Exp*` class names. The compose route maps the arch onto those same stock classes, so they engage by
construction -- do NOT register a new `Qwen4Moe*` class name unless a gate forces it, because a missed hook is
silent, not loud.

## Decisions (do not re-litigate)

1. 4 cards, one engine, one served name `Qwen4-35B-A3B`, no aliases (repo policy; bench reads `/v1/models`
   through `bench/served_model.py`).
2. FP8 pack first; NVFP4 later only if KV headroom says so.
3. Bridge now via the composed dir; dismantle it when the engine moves to 0.34 (where the rename is native --
   at the known cost that the #64110 rename breaks two plugin imports; that is upgrade work, scheduled later).
4. Every number in the launcher's `FAM=qwen4moe` block is marked UNMEASURED until this box measures it --
   the repo rule: a third family's numbers must be measured before they become the launcher's defaults.

## Open items

* G1-G7 above; the 4 x 4.3 host term; the KV pool line; MTP acceptance at MTP=1 (vllm#55357 names this
  architecture tree for the repetition-loop shape -- start correctness at MTP=0, measure acceptance at 1).
* `R9K_TARGET_LMHEAD/R9K_DRAFT_LMHEAD` default to `mxfp4` (Flash-Next's pack shipped quantized heads; the FP8
  pack ships BF16 heads). Requant-at-load may just work; A/B it once G1 is green.
* `MM_TP_MODE=data` and the `MM_MIN_PIX=1048576` floor are family-general lessons and carry over; the
  3-deepstack assumptions in `bench/mm_encoder.py` / `bench/mm_preprocessor_ab.py` do NOT apply to this
  checkpoint (no deepstack).
* `tuning/decode_moe_sweep.py --E 256` has never seen 256 experts on this box.
* Stopping the engine: kill -9 only (SIGTERM leaves zombie workers holding the cards) -- unchanged.

## Box checklist (runs on the inference box; this Mac has neither `~/models` nor the venv)

```bash
# 1. what the installed engines already know
~/venv-r9700/bin/python -c "import transformers as t; from transformers.models.auto.configuration_auto import CONFIG_MAPPING as C; print(t.__version__,'qwen4_moe' in C)"
~/venv-r9700/bin/python -c "from vllm.model_executor.models.registry import ModelRegistry; print([a for a in ModelRegistry.get_supported_archs() if 'Qwen4' in a])"
# 2. the bridge: compose, then verify it says the same thing twice
python tools/qwen4moe-shim.py --src ~/models/Qwen4-35B-A3B-FP8 --dst ~/models/Qwen4-35B-A3B-FP8-shim
python tools/qwen4moe-shim.py --src ~/models/Qwen4-35B-A3B-FP8 --dst ~/models/Qwen4-35B-A3B-FP8-shim --check
# 3. G1 before any weight download: the five-minute wiring gate
MODEL=~/models/Qwen4-35B-A3B-FP8-shim EAGER=1 DRY=1 bash serve/native-flashnext.sh   # read the launch line
MODEL=~/models/Qwen4-35B-A3B-FP8-shim EAGER=1 EXTRA=--load-format\ dummy bash serve/native-flashnext.sh
# 4. real load, then the standing gates
bench/gate.sh; bench/quality.py; bench/sanity_stress; soak; probe32
tuning/decode_moe_sweep.py --E 256
```
