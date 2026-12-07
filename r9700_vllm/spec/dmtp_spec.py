"""DMTP runner-side wiring: draft-model adapter + speculator subclass.

The wheel's ``DFlashSpeculator``/``DFlash2Speculator`` drive a drafter through a
model-side contract (read off qwen3_dflash.py / dflash2/speculator.py on this pin):

  model(input_ids, positions, inputs_embeds=None) -> [num_tokens, hidden]
  model.combine_hidden_states(cat_aux)            -> fc projection of aux taps
  model.precompute_and_store_context_kv(states, positions, slots)
  model.compute_candidates(hidden)                -> (ids, vals) via target lm_head top-k
  model.model.candidate_selector(...)             -> edge scores [N, L, K, K]
  model.get_draft_kv_cache_layer_names() / get_draft_attn_causal()

``R9kDMTPDraftForCausalLM`` implements that contract over ``spec/dmtp_draft.py``'s
DMTPDraftModel. Two deviations from the wheel's fused context-KV path are forced by
the checkpoint and marked WINDOW-VERIFY below: zero-centered norms folded into the
plain-rms_norm weights, and per-layer rotary modules instead of one fused
ops.rotary_embedding call (partial rotary 64/256).

``DMTPSpeculator`` adds the DMTP-specific orchestration on top of DFlash2Speculator.
Three items can only be settled against a live engine; each is marked WINDOW-n and
listed in notes/dmtp-port.md §wiring. Everything else here is CPU-testable and
tested (tests/test_dmtp_spec.py).

Registration: models/dflash.py points ``DFlash2DraftModel`` at this adapter when
``R9K_DMTP_DRAFT=1`` -- the DMTP checkpoint reuses the old draft's architecture
name, so the switch has to be explicit. The adapter refuses any config that is not
the DMTP Qwen4 export (load_dmtp_config), so a wrong boot fails at construction.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.logger import init_logger

from .dmtp_draft import DMTPDraftModel, fuse_qkv, load_dmtp_config

logger = init_logger("vllm." + __name__)


class R9kDMTPDraftForCausalLM(nn.Module):
    """Draft-model adapter for the DFlash speculator machinery.

    Target references (lm_head for candidates, embed_tokens for block embeddings)
    are injected by ``set_target_refs`` -- the same shape of wiring G22's launcher
    does for the old draft; the DMTP checkpoint ships neither (draft weights only).
    """

    def __init__(self, *, vllm_config, prefix: str = ""):
        nn.Module.__init__(self)
        spec = getattr(vllm_config, "speculative_config", None)
        assert spec is not None, "R9kDMTPDraftForCausalLM requires a speculative_config"
        self.draft_model_config = spec.draft_model_config
        hf = self.draft_model_config.hf_config
        # Validate identity from the on-disk config when available; fall back to
        # the in-memory hf_config dict for dummy boots.
        model_path = getattr(self.draft_model_config, "model", None)
        cfg_path = os.path.join(model_path, "config.json") if model_path else None
        if cfg_path and os.path.exists(cfg_path):
            cfg_dict = load_dmtp_config(cfg_path)
        else:
            raw = hf.to_dict() if hasattr(hf, "to_dict") else dict(hf)
            cfg_dict = _validate_in_memory(raw)
        self.cfg = cfg_dict
        dc = cfg_dict["dflash_config"]

        self.model = DMTPDraftModel(
            cfg_dict,
            cache_config=getattr(vllm_config, "cache_config", None),
            build_attn=True,
        )
        # BOOT-2 (2026-12-06): the module builds fp32 params by default (CPU-test
        # friendly); the engine feeds bf16 activations and died in GatedResidual.mix
        # on the dtype mismatch. Convert once here; load_weights casts checkpoint
        # tensors to whatever the params are, so real loads land in the same dtype.
        mc_dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", None)
        if isinstance(mc_dtype, str):
            mc_dtype = getattr(torch, mc_dtype.removeprefix("torch."), torch.bfloat16)
        self.model = self.model.to(mc_dtype or torch.bfloat16)
        self.mask_token_id = int(dc.get("mask_token_id", 248280))
        self.scored_query_slots = list(dc.get("scored_query_slots", [1, 2, 3, 4, 5, 6]))
        self.t1_slot = int(dc.get("mtp_t1_input_slot", 1))
        self.block_size = int(dc.get("block_size", cfg_dict.get("block_size", 8)))

        # Staged MTP state for the current step: (token_ids [R], hidden [R, H]).
        # Set by DMTPSpeculator.stage_mtp before the draft forward; consumed and
        # cleared by forward(). None => plain DFlash2-style block (no T1 residual).
        self._staged_t1: tuple[torch.Tensor, torch.Tensor] | None = None

        self.lm_head: nn.Module | None = None
        self._embed_tokens: nn.Module | None = None
        self.logits_processor = None  # built lazily once lm_head is shared in

    @property
    def config(self):
        """load_dflash_model reads getattr(dflash_model.config, 'has_own_lm_head').
        The DMTP checkpoint ships no head of its own -- always share the target's."""
        from types import SimpleNamespace

        return SimpleNamespace(has_own_lm_head=False)

    # -- target wiring -----------------------------------------------------

    def set_target_refs(self, lm_head: nn.Module, embed_tokens: nn.Module) -> None:
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        self.lm_head = lm_head
        self._embed_tokens = embed_tokens
        vocab = int(self.cfg["vocab_size"])
        self.logits_processor = LogitsProcessor(vocab, scale=1.0)
        logger.info("r9700: DMTP draft wired to target lm_head/embed; candidates via top-%d",
                    self.model.candidate_selector.top_k)

    # -- block embeddings + T1 conditioning ---------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor, *a, **k) -> torch.Tensor:
        # maybe_share_target_embed assigns the target's embedding onto
        # draft_inner (= self.model); set_target_refs is the manual fallback.
        embed = getattr(self.model, "embed_tokens", None) or self._embed_tokens
        if embed is None:
            raise RuntimeError("r9700: DMTP draft has no target embedding yet (load_dflash_model sharing did not run)")
        return embed(input_ids)

    def stage_mtp_t1(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> None:
        """Stage the native MTP proposer's output for the next draft forward.

        token_ids [R]: the T1 tokens (slot 1 of each request's block).
        hidden    [R, H]: the MTP representation h_MTP that predicted them --
            the fork's ``mtp_t1_hidden``, i.e. the predictor's SAMPLE hidden
            (single stream), which is what its conditioner was trained on.
        """
        self._staged_t1 = (token_ids, hidden)

    def condition_block_embeds(self, embeds: torch.Tensor, t1_hidden: torch.Tensor) -> torch.Tensor:
        """Apply E(T1) += W_up W_down RMSNorm(h_MTP) to slot-1 rows.

        embeds [R*block_size, H] in request-major block layout; t1_hidden [R, H].
        Pure function of its inputs -- tested on CPU without an attention op.
        """
        r = embeds.shape[0] // self.block_size
        if r != t1_hidden.shape[0]:
            raise ValueError(f"block rows {r} != staged T1 rows {t1_hidden.shape[0]}")
        blocks = embeds.view(r, self.block_size, -1)
        return self.model.mtp_prefix_conditioner(blocks, t1_hidden).reshape(-1, embeds.shape[-1])

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        embeds = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        staged, self._staged_t1 = self._staged_t1, None
        if staged is not None:
            t1_ids, t1_hidden = staged
            # WINDOW-1 (boot): the runner must have written T1 into slot 1 of
            # input_buffers.input_ids before this call; assert it here so a
            # missed write fails loudly instead of silently drafting from masks.
            if input_ids is not None:
                slots = input_ids.view(-1, self.block_size)[:, self.t1_slot]
                if not torch.equal(slots, t1_ids):
                    raise RuntimeError(
                        "r9700: DMTP slot-1 token ids != staged MTP T1 -- the runner "
                        "did not inject T1 into the block (WINDOW-1)")
            embeds = self.condition_block_embeds(embeds, t1_hidden)
        return self.model(embeds, positions)

    # -- speculator contract -------------------------------------------------

    def combine_hidden_states(self, cat_aux: torch.Tensor) -> torch.Tensor:
        # Same semantics as the wheel's DFlashQwen3ForCausalLM.combine_hidden_states:
        # fc projection only; hidden_norm is applied inside the context-KV path.
        expected = len(self.model.target_layer_ids) * int(self.cfg["hidden_size"])
        if cat_aux.shape[-1] != expected:
            raise ValueError(
                f"DMTP draft expects {expected} concatenated aux features "
                f"(taps {self.model.target_layer_ids}), got {cat_aux.shape[-1]}")
        return self.model.fc(cat_aux)

    def compute_candidates(self, hidden: torch.Tensor):
        """Top-k base candidates through the TARGET lm_head. load_dflash_model
        assigns dflash_model.lm_head = target_lm_head after construction; build
        the processor lazily around whatever head is there by then."""
        if self.lm_head is None:
            raise RuntimeError("r9700: DMTP draft candidates need the target lm_head (load_dflash_model sharing)")
        if self.logits_processor is None:
            from vllm.model_executor.layers.logits_processor import LogitsProcessor

            self.logits_processor = LogitsProcessor(int(self.cfg["vocab_size"]), scale=1.0)
        top_k = self.model.candidate_selector.top_k
        return self.logits_processor.get_top_k_tokens(self.lm_head, hidden, top_k)

    def get_draft_kv_cache_layer_names(self):
        return [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def get_draft_attn_causal(self):
        return [layer.self_attn.causal for layer in self.model.layers]

    # -- context KV (adapted from the wheel's fused path) ---------------------

    def build_context_kv_buffers(self) -> None:
        """Post-load buffer build. Two forced deviations, both WINDOW-VERIFY:

        (a) zero-centered folding: ops.rms_norm is plain x*w, but this checkpoint's
            hidden_norm and per-head k_norm are GemmaRMSNorm x*(1+w). Fold the +1
            into the stacked weights once here; forward-path norms keep their own
            modules and are untouched.
        (b) partial rotary: the wheel fuses RoPE for all layers through one
            ops.rotary_embedding call at full head width; DMTP rotates 64 of 256
            dims, so precompute applies each layer's rotary_emb module instead
            (5 small tensors per step -- negligible; revisit if it shows up).
        """
        m = self.model
        # Dummy-weight boots never call load_weights; fuse is idempotent, so run
        # it here too and the buffer build works on either path.
        fuse_qkv(m)
        layers_attn = [layer.self_attn for layer in m.layers]
        attn0 = layers_attn[0]
        self._hidden_norm_weight = m.hidden_norm.weight.data.float() + 1.0  # (a)
        self._k_norm_weights = torch.stack(
            [(a.k_norm.weight.data.float() + 1.0) for a in layers_attn], dim=0
        ).contiguous()                                                                 # (a)
        self._context_qkv_projs = [a.qkv_proj for a in layers_attn]
        self._context_q_sizes = [a.q_size for a in layers_attn]
        kv_weights = [a.qkv_proj.weight.data[a.q_size:] for a in layers_attn]
        self._fused_kv_weight = torch.cat(kv_weights, dim=0).contiguous()
        self._fused_kv_bias = None
        self._rope_modules = [a.rotary_emb for a in layers_attn]                    # (b)
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._rms_norm_eps = float(attn0.q_norm.variance_epsilon)
        for a in layers_attn[1:]:
            assert a.kv_size == self._kv_size and a.head_dim == self._head_dim
            assert a.num_kv_heads == self._num_kv_heads
        self._attn_layers = [layer.self_attn.attn for layer in m.layers]
        logger.info("r9700: DMTP context-KV buffers built (%d layers, kv %d x hd %d x %d heads)",
                    self._num_attn_layers, self._kv_size, self._head_dim, self._num_kv_heads)

    def precompute_and_store_context_kv(self, context_states, context_positions,
                                        context_slot_mapping=None) -> None:
        from vllm import _custom_ops as ops

        if not hasattr(self, "_num_attn_layers"):
            self.build_context_kv_buffers()
        num_ctx = context_states.shape[0]
        L, nkv, hd = self._num_attn_layers, self._num_kv_heads, self._head_dim

        # hidden_norm (folded zero-centered) then one fused KV GEMM for all layers.
        normed = torch.empty_like(context_states)
        ops.rms_norm(normed, context_states, self._hidden_norm_weight.to(context_states.dtype),
                     self._rms_norm_eps)
        all_kv = F.linear(normed, self._fused_kv_weight.to(normed.dtype), self._fused_kv_bias)
        all_kv = all_kv.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4).contiguous()
        all_k, all_v = all_kv[0], all_kv[1]                       # [L, num_ctx, nkv, hd]

        # Grouped K norm (folded zero-centered weights), then per-layer partial RoPE.
        knormed = torch.empty_like(all_k)
        ops.rms_norm(knormed, all_k, self._k_norm_weights.to(all_k.dtype), self._rms_norm_eps)

        if context_slot_mapping is None:
            return                                                  # dummy run: compute only
        for i in range(L):
            slot = context_slot_mapping[i] if isinstance(context_slot_mapping, (list, tuple)) \
                else context_slot_mapping
            if slot is None:
                continue
            k_i = knormed[i].reshape(num_ctx, nkv * hd)
            # (b) per-layer rotary module handles the 64/256 partial rotation.
            k_rot, _ = self._rope_modules[i](context_positions, k_i.clone(), k_i)
            attn = self._attn_layers[i]
            attn.impl.do_kv_cache_update(
                attn, k_rot.view(num_ctx, nkv, hd), all_v[i], attn.kv_cache, slot)

    # -- weights ---------------------------------------------------------------

    def load_weights(self, weights):
        # BOOT-5 (2026-12-07): the wheel's track_weights_loading compares against
        # THIS adapter's named_parameters() (prefix "model."), but DMTPDraftModel
        # returns checkpoint-matched names without that prefix. Prepend it so the
        # tracker sees every param initialized.
        loaded = self.model.load_weights(weights)   # 1:1 names; DMTP ships no lm_head/embed
        fuse_qkv(self.model)
        self.build_context_kv_buffers()
        prefixed = {f"model.{n}" for n in loaded}
        logger.info("r9700: DMTP draft loaded %d tensors (replicated single-group)", len(loaded))
        return prefixed


def _validate_in_memory(raw: dict) -> dict:
    """Identity check for the dummy-boot path (no config.json on disk)."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(raw, f)
        path = f.name
    try:
        return load_dmtp_config(path)
    finally:
        os.unlink(path)


class DMTPSpeculator:
    """Mixin over the wheel's DFlash2Speculator with DMTP orchestration.

    Mixed into a dynamically-built subclass (see install_speculator_hook): the
    wheel class is instantiated by the V2 runner, so we cannot replace it by
    import -- the plugin patches the speculator registry instead.

    WINDOW items (only settleable against a live engine; notes/dmtp-port.md §wiring):

    WINDOW-1  T1 injection into the block. prepare_dflash_inputs fills
              [A, MASK x N]; DMTP needs slot 1 = T1. Implemented as a post-prepare
              overwrite of input_buffers.input_ids (request-major, num_query_per_req
              rows) -- the row stride and anchor position are read off the buffer
              layout here but MUST be confirmed on first boot; forward() asserts
              ids == staged T1 so a wrong guess fails loudly.

    WINDOW-2  Sampling rows. The base walks self.sample_indices (built by the
              prepare kernel for N mask steps). DMTP scores slots [1..6] and its
              proposals are [T1] + walked(6): sample_indices/sample_pos must be
              remapped to the scored rows before CandidateSampler.sample, and the
              walk's predecessor chain starts at T1 (anchor for slot 1 is the MTP
              token, not the bonus). First boot measures accepted/step under
              probe32 traffic; gate >= ~1.6-1.8 (vs DFlash2's 1.21).

    WINDOW-3  T1 source -- IMPLEMENTED 2026-12-07, pending first real boot.
              The V2 runner runs ONE spec method, so DMTP folds the target's MTP
              layer into this speculator: ``_build_t1_head`` constructs a second
              Qwen4ExpMTP (the wheel's own class, arch already registered) from
              the TARGET checkpoint's ``mtp.*`` tensors, and ``propose`` runs it
              on the target's pre-final-mixer HC bundle before block drafting.

              The HC bundle reaches us for free: Qwen4ExpModel allocates
              ``_mtp_hidden_buffer`` [T, hc_count*H] only when method=="mtp"
              (amd/model.py:439), and the runner feeds speculators via
              ``get_drafter_hidden_states`` which prefers that buffer. The plugin
              widens the allocation condition to method=="dflash" under
              R9K_DMTP_DRAFT=1 (compat/qwen4_mtp_hidden.py), so propose()'s
              ``last_hidden_states`` IS the bundle -- no runner change.

              Per-step flow (eager; graphs arm is a later measurement):
                1. T1 head on anchor rows: input_ids=req last token, positions=
                   seq_len-1, hidden=HC bundle -> (sample_hidden [R,H],
                   multi_hidden [R,hc*H]).
                2. T1 = argmax(lm_head(sample_hidden)) -- greedy only for now;
                   temperature sampling of T1 is a follow-up (the fork samples
                   it; rejection sampling still guards correctness).
                3. stage_mtp(T1, sample_hidden); inject T1 into slot 1.
                4. Block draft as base, then WINDOW-2 remap: proposals =
                   [T1] + sampled(mask rows 2..7).
    """

    _speculator_name = "DMTP"

    def dmtp_init(self, draft_cfg: dict) -> None:
        dc = draft_cfg["dflash_config"]
        self._dmtp_scored_slots = list(dc.get("scored_query_slots", [2, 3, 4, 5, 6, 7]))
        self._dmtp_t1_slot = int(dc.get("mtp_t1_input_slot", 1))
        self._dmtp_block = int(dc.get("block_size", 8))
        # WINDOW-2: the base prepare kernel scores mask rows [1..N] (sample_off=1).
        # DMTP's slot 1 is the injected T1, so its row must drop out of the walk;
        # scored rows become [2..7] and proposals = [T1] + walked(6). The remap
        # happens in _generate_draft after super() fills sample_indices.
        self._dmtp_remap = True
        self._t1_head: nn.Module | None = None
        # Stash of propose()'s last_hidden_states (the target's HC bundle under
        # the widened _mtp_hidden_buffer); set every step, read by _run_t1_head.
        self._dmtp_last_hidden: torch.Tensor | None = None
        logger.info("r9700: DMTP speculator active: block=%d scored_slots=%s t1_slot=%d "
                    "(WINDOW-1/2/3 wired; first real boot pending)",
                    self._dmtp_block, self._dmtp_scored_slots, self._dmtp_t1_slot)

    def load_draft_model(self, target_model, target_attn_layer_names):
        """Override: load block drafter AND T1 head before set_attn.

        BOOT-14: the T1 head's Attention layers must be registered in
        static_forward_context BEFORE the base class computes draft_attn_layer_names
        and builds attention groups. Loading it here (inside load_draft_model,
        which runs before set_attn) ensures its layers get proper KV cache groups.
        """
        # Load the block drafter via the normal path.
        model = super().load_draft_model(target_model, target_attn_layer_names)

        # Build T1 head (unless disabled).
        if os.environ.get("R9K_DMTP_ALLOW_UNSTAGED", "0") == "1":
            logger.warning_once("r9700: DMTP T1 head NOT built (ALLOW_UNSTAGED smoke)")
            return model
        if os.environ.get("R9K_DMTP_T1", "1") == "0":
            self._dmtp_t1_disabled = True
            logger.warning_once("r9700: DMTP T1 head DISABLED (R9K_DMTP_T1=0) -- "
                                "block-drafter-only mode, no remap")
            return model
        self._build_t1_head(target_model)
        return model

    def load_model(self, target_model) -> None:
        super().load_model(target_model)

    def stage_mtp(self, token_ids: torch.Tensor, hidden: torch.Tensor) -> None:
        """Runner-facing staging point (WINDOW-3): call after the MTP proposer."""
        self.model.stage_mtp_t1(token_ids, hidden)

    def _inject_t1_into_block(self, num_reqs: int, t1_ids: torch.Tensor) -> None:
        """WINDOW-1: overwrite slot-1 token ids in the prepared block layout.

        Layout assumption (to confirm on boot): input_buffers.input_ids is
        request-major with num_query_per_req rows per request, anchor at row 0.
        """
        buf = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        view = buf.view(num_reqs, self.num_query_per_req)
        view[:, self._dmtp_t1_slot] = t1_ids

    def _build_t1_head(self, target_model) -> None:
        """WINDOW-3: construct the target's MTP head via load_eagle_model.

        Uses vLLM's full model loading pipeline (get_model) so that quant methods,
        process_weights_after_loading, and device placement all work correctly.
        This fixes BOOT-12 where manual construction + load_weights left FP8 MoE
        experts unconverted.

        The MTP head's load_weights internally filters to only mtp.* tensors from
        the target checkpoint (via _remap_mtp_weight_name), so passing the full
        target model_config is correct -- non-mtp weights are simply ignored.
        """
        import copy as _copy
        from dataclasses import replace as _replace
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
        from vllm.transformers_utils.config import get_hf_text_config

        spec = self.vllm_config.speculative_config
        target_mc = self.vllm_config.model_config          # the running TARGET config

        # --- MTP hf_config: clone the target's and stamp the mtp fields --------
        mtp_hf = _copy.deepcopy(target_mc.hf_config)
        text_cfg = get_hf_text_config(mtp_hf)
        n_predict = getattr(text_cfg, "mtp_num_hidden_layers",
                            getattr(text_cfg, "num_nextn_predict_layers", 1))
        mtp_hf.model_type = "qwen4_exp_mtp"
        mtp_hf.update({
            "hc_mult": int(text_cfg.hc_count),
            "n_predict": n_predict,
            "architectures": ["Qwen4ExpMTP"],
            "index_share_for_mtp_iteration": getattr(
                text_cfg, "index_share_for_mtp_iteration", False),
        })

        # --- ModelConfig: clone the TARGET's (keeps FP8 quant/dtype/tokenizer),
        # swap in the stamped mtp hf_config. BOOT-6: hf_config is init=False on
        # ModelConfig, so dataclasses.replace() refuses it; shallow-copy and mutate.
        mtp_mc = _copy.copy(target_mc)
        object.__setattr__(mtp_mc, "hf_config", mtp_hf)
        object.__setattr__(mtp_mc, "hf_text_config", text_cfg)
        object.__setattr__(mtp_mc, "runner", "draft")

        # --- vllm_config whose draft_model_config = the MTP config ------------
        # BOOT-7: dataclasses.replace on SpeculativeConfig re-triggers pydantic
        # validators. Shallow-copy + mutate instead.
        mtp_spec = _copy.copy(spec)
        object.__setattr__(mtp_spec, "draft_model_config", mtp_mc)
        mtp_vcfg = _replace(self.vllm_config,
                            model_config=target_mc,
                            speculative_config=mtp_spec)

        # --- Load via vLLM's full pipeline (quant + process_weights_after_loading)
        head = load_eagle_model(target_model, mtp_vcfg)

        # BOOT-18: No attention patch needed -- _run_t1_head uses functional
        # tensor ops that skip attention entirely by construction.
        self._t1_head = head.eval()
        logger.info("r9700: DMTP T1 head built via load_eagle_model "
                    "(Qwen4ExpMTP, functional-forward, dev=%s)", self.device)

    def _run_t1_head(self, num_reqs: int) -> None:
        """Functional T1 head: pure tensor ops bypassing vLLM compilation/attention.

        BOOT-18: Instead of calling head(...) which goes through @support_torch_compile
        decorators and hits attention metadata issues, we directly access the loaded
        weights and replicate the forward pass as functional ops. Attention is skipped
        (zeros); only embedding + FC + HC mix + MLP + final HC combine + lm_head run.
        """
        head = self._t1_head
        if head is None:
            raise RuntimeError("r9700: DMTP T1 head not built (load_model did not run?)")

        inner = head.model  # Qwen4ExpMultiTokenPredictor
        layer = inner.layers[0]

        buf = self.input_buffers
        nqpr = self.num_query_per_req
        anchor_ids = buf.input_ids[: num_reqs * nqpr].view(num_reqs, nqpr)[:, 0]
        hc_bundle = self._dmtp_last_hidden[:num_reqs]   # [R, hc_count*H]

        with torch.no_grad():
            T = num_reqs
            H = inner.hidden_size
            hc_count = inner.hc_count

            # 1. Embedding branch: embed -> norm -> fc_embedding -> [T, H]
            emb = inner.embed_tokens(anchor_ids)                    # [T, H]
            emb = inner.pre_fc_norm_embedding(emb)                  # RMSNorm
            emb = inner.fc_embedding(emb)                           # Linear [H,H]

            # 2. Hidden branch: reshape -> norm -> fc_hidden -> add embed residual
            # Matches mtp.py:310-316 exactly:
            #   hs = hs.view(T, HC, H)
            #   hs = pre_fc_norm_hidden(hs.flatten(-2)).view(T, HC, H)
            #   hs = fc_hidden(hs)  -- ColumnParallelLinear on last dim
            hs = hc_bundle.view(T, hc_count, H)                     # [T, HC, H]
            hs_flat = hs.reshape(T, hc_count * H)
            hs_normed = inner.pre_fc_norm_hidden(hs_flat).view(T, hc_count, H)
            hs_fc = inner.fc_hidden(hs_normed)                      # [T, HC, H] (last-dim linear)

            # Add embedding residual to every branch
            hs_combined = emb.unsqueeze(-2) + hs_fc                 # [T, HC, H]
            hs_flat = hs_combined.reshape(T, hc_count * H)          # [T, HC*H]

            # 3. Layer forward (attention skipped): attn_hc.mix -> zeros -> mlp_hc.combine_and_mix -> mlp
            attn_hc = layer.attn_hyper_connection
            mlp_hc = layer.mlp_hyper_connection

            # mix: produces block_input from multi-stream hidden
            _hs, block_input, injection = attn_hc.mix(hs_flat)

            # Skip attention -- zeros
            attn_out = torch.zeros_like(block_input)                # [T, H]

            # mlp_hc.combine_and_mix: fuses residual combine with next mix
            hs2, block_input2, _inj2 = mlp_hc.combine_and_mix(
                _hs, attn_out, injection)

            # MLP forward (needs forward context for MoE -- already set by caller)
            mlp_out = layer.mlp(block_input2)                       # [T, H]
            # NOTE: mlp_out is NOT added to hs2 here. It's the "pending block
            # output" that the final mixer consumes via combine_and_mix.
            # This matches the layer's return: (hidden_states, mlp_out, injection)

            # 4. Final HC combine: consume pending MLP output + produce sample_hidden
            final_mixer = inner.hyper_connection_mixer
            # combine_and_mix(hs2, mlp_out, injection) fuses the residual combine
            # with the final mix. Returns (multi_hidden, sample_hidden, _).
            _multi_hidden, sample_hidden, _ = final_mixer.combine_and_mix(
                hs2, mlp_out, _inj2 if _inj2 is not None else torch.zeros(T, H, device=hs2.device, dtype=hs2.dtype))

            # 5. LM head -> logits -> argmax
            logits = head.compute_logits(sample_hidden)

        t1_ids = logits.argmax(dim=-1).to(torch.long)
        self.model.stage_mtp_t1(t1_ids, sample_hidden)

    def propose(self, *args, **kwargs):
        """WINDOW-3 interception: run the T1 head before block drafting.

        The runner calls propose(last_hidden_states=..., aux_hidden_states=...)
        uniformly. Under R9K_DMTP_DRAFT the plugin widens Qwen4ExpModel's
        _mtp_hidden_buffer to method=dflash, so last_hidden_states IS the target's
        pre-final-mixer HC bundle [T, hc_count*H] (get_drafter_hidden_states
        prefers that buffer). We stash it, run the MTP head on the anchor rows,
        and stage T1 + sample hidden into the draft adapter; _generate_draft then
        injects slot 1 and remaps the sampling walk.
        """
        last_hidden = kwargs.get("last_hidden_states")
        if last_hidden is None and len(args) > 3:
            last_hidden = args[3]
        self._dmtp_last_hidden = last_hidden
        num_reqs = kwargs.get("input_batch")
        num_reqs = getattr(num_reqs, "num_reqs", None)
        if num_reqs is None and len(args) > 0:
            num_reqs = getattr(args[0], "num_reqs", None)
        dummy_run = kwargs.get("dummy_run", False)
        # BOOT-9: remember whether this step is a profile/dummy run so
        # _generate_draft can tolerate missing staging without raising.
        self._dmtp_dummy_step = bool(dummy_run)
        if (self._t1_head is not None and num_reqs
                and not dummy_run and last_hidden is not None):
            # BOOT-16: T1 head attention is patched out, but MoE's
            # _sequence_parallel_context() unconditionally calls get_forward_context().
            # Provide a minimal context (no attn, no dp) so the assert passes.
            from vllm.forward_context import set_forward_context, BatchDescriptor
            num_tokens = int(num_reqs)
            with set_forward_context(
                None,  # attn_metadata: not needed (attention patched out)
                self.vllm_config,
                num_tokens=num_tokens,
                batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
            ):
                self._run_t1_head(int(num_reqs))
        return super().propose(*args, **kwargs)

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, slot_mappings,
                        num_tokens_across_dp, cudagraph_runtime_mode=None):
        # Option C: T1 disabled -> just run the base walk unmodified.
        if getattr(self, "_dmtp_t1_disabled", False):
            super()._generate_draft(num_reqs, num_tokens_padded, attn_metadata,
                                    slot_mappings, num_tokens_across_dp,
                                    cudagraph_runtime_mode)
            return

        staged = getattr(self.model, "_staged_t1", None)
        if staged is None:
            # BOOT-9: profile/dummy runs call _generate_draft without staging T1
            # (propose skips the head on dummy_run). Synthesize inert zeros so the
            # construction path completes; acceptance from such a step means nothing.
            # Real serving steps always stage via propose -> _run_t1_head.
            is_dummy = getattr(self, "_dmtp_dummy_step", False)
            allow_unstaged = os.environ.get("R9K_DMTP_ALLOW_UNSTAGED", "0") == "1"
            if not is_dummy and not allow_unstaged:
                raise RuntimeError(
                    "r9700: DMTP _generate_draft ran without staged MTP T1 on a REAL "
                    "step (WINDOW-3: propose() must call _run_t1_head before drafting)")
            r = num_reqs
            h = int(self.model.cfg["hidden_size"])
            dev = self.input_buffers.input_ids.device
            staged = (torch.zeros(r, dtype=torch.long, device=dev),
                      torch.zeros(r, h, dtype=self.dtype, device=dev))
            if not is_dummy:
                logger.warning_once("r9700: DMTP drafting with UNSTAGED zero T1 "
                                    "(R9K_DMTP_ALLOW_UNSTAGED=1) -- construction smoke only")
        t1_ids, _ = staged
        # BOOT-9: skip injection on dummy/profile steps -- input_buffers may not be
        # fully populated yet, and the synthesized zeros carry no real T1 anyway.
        if not getattr(self, "_dmtp_dummy_step", False):
            self._inject_t1_into_block(num_reqs, t1_ids)

        # WINDOW-2 (pre-remap): the base prepare kernel scores mask rows [1..N]
        # and samples them in order. DMTP's slot 1 is the injected T1, so its row
        # must drop out of the walk: scored rows become [2..7], proposals =
        # [T1] + walked(6). The remap rewrites sample_indices/sample_pos AFTER
        # prepare (propose calls _generate_draft post-prepare) and BEFORE the base
        # sampling reads them. Gated on R9K_DMTP_REMAP=0 to fall back to the raw
        # base walk for A/B measurement of the mapping itself.
        do_remap = self._dmtp_remap and os.environ.get("R9K_DMTP_REMAP", "1") == "1"
        if do_remap:
            self._remap_sample_rows(num_reqs)

        # BOOT-10: base _generate_draft returns None; it writes into
        # self.draft_tokens[:num_reqs] in-place. Read from there.
        super()._generate_draft(num_reqs, num_tokens_padded, attn_metadata,
                                slot_mappings, num_tokens_across_dp,
                                cudagraph_runtime_mode)

        if do_remap:
            # WINDOW-2 (post): prepend T1 as proposal 0 and drop the last walked
            # row. draft_tokens is [max_num_reqs, num_speculative_steps]; the base
            # filled all N slots from rows [1..N]. After remap, entries [0..5] hold
            # rows [2..7] and entry [6] is stale (discarded). Rebuild as
            # [T1, walked(2..7)] = N proposals.
            walked = self.draft_tokens[:num_reqs]          # [R, N]
            self.draft_tokens[:num_reqs] = torch.cat(
                (t1_ids.view(num_reqs, 1), walked[:, :-1]), dim=1)

    def _remap_sample_rows(self, num_reqs: int) -> None:
        """Drop the T1 row (slot 1) from the base sampling walk.

        Base layout per request: sample_idx j <-> query row (j+1), i.e. rows
        [1..N]. DMTP wants rows [2..7] scored and proposal 0 = T1, so shift:
        new_sample_indices[j] = old row j+2 for j in [0..5], and the last slot's
        entry is neutralized (points at row 0, position 0) -- its output is
        discarded by the post-concat anyway. sample_pos follows the same rows.
        """
        n = self.num_speculative_steps          # proposals per request (7)
        scored = len(self._dmtp_scored_slots)   # mask rows actually scored (6)
        if n - 1 != scored:
            # Not the [T1 + 6 masks] shape this remap was written for; leave the
            # base walk untouched rather than guess.
            logger.warning_once("r9700: DMTP remap skipped: %d proposals vs %d "
                                "scored slots", n, scored)
            return
        rows = num_reqs * n
        old_idx = self.sample_indices[:rows].view(num_reqs, n)
        old_pos = self.sample_pos[:rows].view(num_reqs, n)
        # Row for proposal j (j>=1) is query row j+1; we want query rows 2..7,
        # i.e. old entries [1..6], shifted left by one. Entry 0 (the T1 row) is
        # replaced by entry 1, and the final entry points at row 0 (discarded).
        new_idx = torch.cat((old_idx[:, 1:], old_idx[:, :1]), dim=1)
        new_pos = torch.cat((old_pos[:, 1:], old_pos[:, :1]), dim=1)
        self.sample_indices[:rows] = new_idx.reshape(-1)
        self.sample_pos[:rows] = new_pos.reshape(-1)


def install_speculator_hook() -> bool:
    """Point the V2 runner's dflash2 speculator selection at DMTPSpeculator.

    Called from the plugin register path when R9K_DMTP_DRAFT=1. The wheel builds
    speculators by class lookup on method name; we wrap DFlash2Speculator so the
    mixin lands on whatever the runner instantiates. Returns False (and says why)
    when the wheel's module layout does not match what this was written against --
    a drift guard, in the spirit of tests/test_dflash2_support.py.
    """
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as s2
    except Exception as e:  # noqa: BLE001
        logger.warning("r9700: DMTP speculator hook skipped: %s", e)
        return False
    base = getattr(s2, "DFlash2Speculator", None)
    if base is None or not hasattr(base, "_generate_draft"):
        logger.warning("r9700: DFlash2Speculator layout drifted; DMTP hook not installed")
        return False

    class _DMTP(DMTPSpeculator, base):
        def __init__(self, vllm_config, device):
            # BOOT-1 (2026-12-06): the wheel's DFlashSpeculator.__init__ hard-refuses
            # sample_from_anchor=True ("anchor is the bonus token" layout). The DMTP
            # checkpoint ships it true -- its anchor/T1 semantics live in the fork's
            # controller, i.e. WINDOW-2 territory. Strip the flag for construction so
            # the buffers/KV-groups/graphs path can be exercised; the base then sets
            # self.sample_from_anchor=False and prepare_dflash_inputs gets False.
            # Real serving must revisit this together with WINDOW-2: whether the
            # anchor-as-bonus layout matches DMTP's [A, T1, MASK x 6] is a boot question.
            hf = vllm_config.speculative_config.draft_model_config.hf_config
            dc = getattr(hf, "dflash_config", None)
            saved = dc.pop("sample_from_anchor", None) if isinstance(dc, dict) else None
            try:
                super().__init__(vllm_config, device)
            finally:
                if saved is not None and isinstance(dc, dict):
                    dc["sample_from_anchor"] = saved
            raw = hf.to_dict() if hasattr(hf, "to_dict") else dict(hf)
            self.dmtp_init(_validate_in_memory(raw))
            logger.warning("r9700: DMTP constructed with sample_from_anchor stripped "
                           "(BOOT-1); anchor-layout semantics pending WINDOW-2")

    s2.DFlash2Speculator = _DMTP
    logger.info("r9700: DMTP speculator hook installed over DFlash2Speculator")
    return True
