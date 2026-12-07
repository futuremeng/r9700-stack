"""DMTP draft model for Qwen4-35B-A3B on the vLLM pin (gfx1201).

Port of Sylvan820/sglang-dmtp (runtime Apache-2.0; draft weights Apache-2.0),
checkpoint ``Piggy12/Qwen4-35B-A3B-dmtp``: 121 BF16 tensors, 358,857,216 params,
sha256 of model.safetensors recorded in the checkpoint dir's ``.r9700-fetch.json``.

Method (arXiv 2611.37561): native MTP proposes T1; this draft conditions on T1
through a frozen rank-256 low-rank RMSNorm residual added to the T1 embedding,
then drafts T2..T7 in parallel over the block ``[A, T1, MASK x 6]`` (8 slots,
7 proposals). The target verifies all seven with token-level rejection sampling.

Differences from the wheel's older DFlash2 draft (``qwen3_dflash2.py``, the one
G22 ran), each read off the checkpoint header rather than assumed:

* hyper-connections inside the draft (hc_count=4, lowrank 256, per-branch
  zero-centered norms). Reuses ``vllm.models.qwen4_exp.common.hyperconnection.
  GatedResidual`` -- its tensor names and shapes match the checkpoint exactly
  (the fork was written against this same code).
* head_dim 256 (old: 128), partial rotary 0.25 -> 64 rotated dims of 256.
* zero-centered-gamma q/k norms (``GemmaRMSNorm``, x*(1+w)) and a sigmoid
  attention output gate projected from the pre-attention mixed hidden.
* 4 sliding-window layers (window 2049) + 1 full-attention layer; the old draft
  was all-sliding at head_dim 128, partial rotary 1.0.
* target feature taps ``[0, 10, 20, 30, 39]`` from ``post_next_hc_mix`` (old:
  ``[19, 23, 27, 31, 35]``); ``fc`` projects the concatenated 5x2048 features.
* ``mtp_prefix_conditioner``: ``E(T1) += W_up W_down RMSNorm(h_MTP)``, plain
  (non-zero-centered) norm weight, applied to slot 1 only.

The draft runs SINGLE-GROUP replicated -- the fork's ``DraftParallelSpec`` says
the same -- so every projection here is a plain ``nn.Linear``: no TP sharding,
and ``load_weights`` maps checkpoint names 1:1 onto module paths (q/k/v stay
separate; fusing into one QKV GEMM is a later optimization, not a correctness
question).

Text-only gate: MRoPE position expansion for multimodal inputs is NOT ported
(the fork expands positions to ``[3, T]`` when its rotary carries
``mrope_section``); the evaluation window serves text, matching G22's gate.
The attention op itself (vLLM ``Attention``, context KV pre-inserted by the
runner) is the same mechanism G22 proved on gfx1201 via TRITON_ATTN.

Not yet wired (needs a boot window, see notes/dmtp-port.md): runner/speculator
integration, T1 flow from the native MTP proposer, draft KV groups, graphs.
"""

from __future__ import annotations

import json
import os
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm.logger import init_logger

logger = init_logger(__name__)

# Checkpoint constants (Piggy12/Qwen4-35B-A3B-dmtp config.json). Pinned here so
# a wrong checkpoint fails loudly instead of silently mis-shaping.
EXPECTED_TENSORS = 121
EXPECTED_PARAMS = 358_857_216


def load_dmtp_config(path: str) -> dict:
    """Read the draft's config.json and validate it is the DMTP Qwen4 export."""
    with open(path) as f:
        cfg = json.load(f)
    dc = cfg.get("dflash_config") or {}
    problems = []
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        problems.append(f"architectures={cfg.get('architectures')}")
    if not dc.get("mtp"):
        problems.append("dflash_config.mtp is not set")
    if dc.get("mtp_t1_residual_type") != "frozen_t1_lowrank_rmsnorm":
        problems.append(f"residual type {dc.get('mtp_t1_residual_type')}")
    if int(cfg.get("hidden_size", 0)) != 2048 or int(cfg.get("num_hidden_layers", 0)) != 5:
        problems.append("hidden/layers differ from the Qwen4-35B-A3B export")
    if int(cfg.get("head_dim", 0)) != 256:
        problems.append(f"head_dim={cfg.get('head_dim')}")
    if problems:
        raise ValueError(f"not the DMTP Qwen4 draft checkpoint: {'; '.join(problems)}")
    return cfg


class _PlainRMSNorm(nn.Module):
    """x * rsqrt(mean(x^2)+eps) * w -- plain weight, NOT zero-centered."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class DMTPPrefixConditioner(nn.Module):
    """``E(T1) += W_up W_down RMSNorm(h_MTP)``, slot 1 only.

    Checkpoint tensors (plain, non-zero-centered norm weight -- the config's
    ``mtp_t1_residual_norm_zero_centered_gamma`` is false):
      mtp_prefix_conditioner.norm.weight     [2048]
      mtp_prefix_conditioner.down_proj.weight [256, 2048]
      mtp_prefix_conditioner.proj.weight      [2048, 256]
    """

    def __init__(self, hidden_size: int = 2048, rank: int = 256, eps: float = 1e-6):
        super().__init__()
        # Checkpoint path is mtp_prefix_conditioner.norm.weight (plain weight,
        # zero-centered=false), so the norm lives in its own submodule.
        self.norm = _PlainRMSNorm(hidden_size, eps)
        self.down_proj = nn.Linear(hidden_size, rank, bias=False)
        self.proj = nn.Linear(rank, hidden_size, bias=False)

    def forward(self, blocks: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """blocks [N, 8, H] (embeddings of the draft block), hidden [N, H]."""
        normed = self.norm(hidden).to(self.down_proj.weight.dtype)
        residual = self.proj(self.down_proj(normed))
        out = blocks.clone()
        out[:, 1, :] = out[:, 1, :] + residual.to(blocks.dtype)
        return out


class DMTPAttention(nn.Module):
    """Draft attention: separate q/k/v projections, zero-centered-gamma per-head
    q/k norms over head_dim, partial rotary (64 of 256 dims), sigmoid output gate.

    Context K/V are pre-inserted into the cache by the runner (same contract as
    the wheel's ``DFlashQwen3Attention``); forward computes query tokens only.
    ``build_attn=False`` skips the vLLM ``Attention`` op so the module can be
    constructed and weight-loaded on CPU for tests.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        rope_theta: float = 1e7,
        partial_rotary_factor: float = 0.25,
        max_position: int = 262_144,
        eps: float = 1e-6,
        sliding_window: int | None = None,
        causal: bool = False,
        cache_config=None,
        build_attn: bool = True,
        prefix: str = "",
    ):
        super().__init__()
        # The runner reads layer.self_attn.attn.layer_name for KV-group setup
        # (same contract as the wheel's DFlashQwen3Attention).
        self.layer_name = prefix
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scaling = head_dim**-0.5
        self.sliding_window = sliding_window
        self.causal = causal

        from vllm.model_executor.layers.layernorm import GemmaRMSNorm

        # zero_centered_gamma.block_norms=true in the checkpoint config: q/k
        # norms are x*(1+w), i.e. GemmaRMSNorm, not plain RMSNorm.
        self.q_norm = GemmaRMSNorm(head_dim, eps=eps)
        self.k_norm = GemmaRMSNorm(head_dim, eps=eps)

        self.q_proj = nn.Linear(hidden_size, self.q_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.kv_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, hidden_size, bias=False)
        # use_attn_output_gate: gate from the PRE-attention mixed hidden.
        self.output_gate_proj = nn.Linear(hidden_size, self.q_size, bias=False)

        from vllm.model_executor.layers.rotary_embedding import get_rope

        self.rotary_emb = get_rope(
            head_dim,
            max_position=max_position,
            is_neox_style=True,
            rope_parameters={
                "rope_theta": rope_theta,
                "rope_type": "default",
                "partial_rotary_factor": partial_rotary_factor,
            },
        )

        self.attn = None
        if build_attn:
            from vllm.model_executor.layers.attention import Attention
            from vllm.v1.attention.backend import AttentionType

            # BOOT-4 (2026-12-06): always DECODER. ENCODER_ONLY layers are
            # skipped by get_kv_cache_spec (attn_utils.py: "Skip modules that
            # don't need KV cache"), so the draft ended up with zero KV groups
            # and died at "No draft attention groups found." Non-causality is a
            # backend flag -- load_dflash_model sets attention_config.
            # use_non_causal from dflash_has_any_non_causal() -- not an
            # attn_type; the wheel's qwen3_dflash.py hardcodes DECODER too.
            attn_type = AttentionType.DECODER
            self.attn = Attention(
                num_heads,
                head_dim,
                self.scaling,
                num_kv_heads=num_kv_heads,
                cache_config=cache_config,
                per_layer_sliding_window=sliding_window,
                prefix=f"{prefix}.attn" if prefix else "attn",
                attn_type=attn_type,
            )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        if self.attn is None:
            raise RuntimeError("DMTPAttention.forward needs build_attn=True")

        hd = self.head_dim
        q_shape, k_shape = q.shape, k.shape
        q = self.q_norm(q.view(*q_shape[:-1], q_shape[-1] // hd, hd)).view(q_shape)
        k = self.k_norm(k.view(*k_shape[:-1], k_shape[-1] // hd, hd)).view(k_shape)
        q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)
        # BOOT-3 (2026-12-06): the fork gates the PRE-o_proj attention output
        # (dflash_base.py apply_attention_output: attn_output * sigmoid(gate),
        # both q_size-wide). Gating post-o_proj only shape-coincided when
        # num_heads*head_dim == hidden; the real config is 16x256=4096 vs 2048.
        if self.output_gate_proj is not None:
            gate = self.output_gate_proj(hidden_states)
            attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class _DMTPMLP(nn.Module):
    """SwiGLU MLP; parameter paths match the checkpoint (mlp.gate_proj etc.)."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DMTPHCDecoderLayer(nn.Module):
    """One draft layer: HC mix -> (conv) -> gated attention -> (conv) -> HC
    combine, then HC mix -> conv -> MLP -> clip(1000) -> HC combine.

    Mirrors the fork's ``DFlashQwenHCDecoderLayer.forward`` op for op; the HC
    module is the wheel's own ``GatedResidual`` (identical tensor names).
    """

    def __init__(self, cfg: dict, layer_id: int, cache_config=None, build_attn: bool = True):
        super().__init__()
        from vllm.models.qwen4_exp.common.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        dc = cfg["dflash_config"]
        hidden = int(cfg["hidden_size"])
        self.hc_count = int(dc.get("hc_count", 4))
        hc_cfg = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=hidden,
            params_dtype=torch.float32,
            hc_lowrank=int(dc.get("hc_lowrank", 256)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            hc_per_branch_norm=bool(dc.get("hc_per_branch_norm", True)),
        )
        self.attn_hc = GatedResidual(hc_cfg, use_combine=True)
        self.mlp_hc = GatedResidual(hc_cfg, use_combine=True)

        layer_types = cfg.get("layer_types") or []
        is_sliding = layer_id < len(layer_types) and layer_types[layer_id] == "sliding_attention"
        window = int(cfg["sliding_window"]) if (is_sliding and cfg.get("use_sliding_window")) else None

        self.self_attn = DMTPAttention(
            hidden_size=hidden,
            num_heads=int(cfg["num_attention_heads"]),
            num_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            rope_theta=float(cfg.get("rope_theta", 1e7)),
            partial_rotary_factor=float(cfg.get("partial_rotary_factor", cfg.get("rotary_percent", 1.0))),
            max_position=int(cfg.get("max_position_embeddings", 262_144)),
            eps=float(cfg.get("rms_norm_eps", 1e-6)),
            sliding_window=window,
            causal=bool(dc.get("is_causal", False)),
            cache_config=cache_config,
            build_attn=build_attn,
            prefix=f"layers.{layer_id}.self_attn",
        )

        # Checkpoint names are mlp.{gate_proj,up_proj,down_proj}.weight -- keep
        # the nesting so load_weights maps 1:1.
        self.mlp = _DMTPMLP(hidden, int(cfg["intermediate_size"]))

        from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv

        conv_kwargs = dict(
            hidden_size=hidden,
            taps=int(dc.get("conv_kernel_size", 2)),
            group_size=int(dc.get("conv_group_size", 16)),
            block_size=int(dc.get("block_size", cfg.get("block_size", 8))),
            params_dtype=torch.float32,
        )
        self.attention_conv = DFlashGroupedConv(prefix=f"layers.{layer_id}.attention_conv", **conv_kwargs)
        self.mlp_conv = DFlashGroupedConv(prefix=f"layers.{layer_id}.mlp_conv", **conv_kwargs)

        self.clip_attn_output = float(dc.get("clip_attn_output") or 0.0)
        self.clip_mlp_output = float(dc.get("clip_mlp_output") or 0.0)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
        # hidden_states [N, hc_count*hidden]; returns same width (HC bundle).
        mixed, hc_residual = self.attn_hc.mix(hidden_states)
        mixed, kernel = self.attention_conv.prepare(mixed)
        output = self.self_attn(positions, mixed)
        output = self.attention_conv.finish(output, kernel)
        if self.clip_attn_output:
            output = output.clamp(-self.clip_attn_output, self.clip_attn_output)
        hidden_states = self.attn_hc.combine(output, hc_residual)

        mixed, hc_residual = self.mlp_hc.mix(hidden_states)
        mixed, kernel = self.mlp_conv.prepare(mixed)
        output = self.mlp(mixed)
        output = self.mlp_conv.finish(output, kernel)
        if self.clip_mlp_output:
            output = output.clamp(-self.clip_mlp_output, self.clip_mlp_output)
        return self.mlp_hc.combine(output, hc_residual), None


class DMTPDraftModel(nn.Module):
    """Assembly + 1:1 weight loading. Runner/speculator wiring is separate."""

    def __init__(self, cfg: dict, cache_config=None, build_attn: bool = True):
        super().__init__()
        self.cfg = cfg
        dc = cfg["dflash_config"]
        hidden = int(cfg["hidden_size"])
        num_layers = int(cfg["num_hidden_layers"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))

        self.layers = nn.ModuleList(
            DMTPHCDecoderLayer(cfg, i, cache_config=cache_config, build_attn=build_attn)
            for i in range(num_layers)
        )
        self.hc_count = int(dc.get("hc_count", 4))

        from vllm.models.qwen4_exp.common.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        hc_cfg = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=hidden,
            params_dtype=torch.float32,
            hc_lowrank=int(dc.get("hc_lowrank", 256)),
            rms_norm_eps=eps,
            hc_per_branch_norm=bool(dc.get("hc_per_branch_norm", True)),
        )
        # use_final_hc_mixer=true, has_final_layernorm=false.
        self.hc_mixer = GatedResidual(hc_cfg, use_combine=False)

        target_layer_ids = dc.get("target_layer_ids") or [0, 10, 20, 30, 39]
        self.target_layer_ids = list(target_layer_ids)
        # fc.weight [2048, 5*2048]; hidden_norm is zero-centered (hidden_norm=true).
        self.fc = nn.Linear(len(self.target_layer_ids) * hidden, hidden, bias=False)
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm

        self.hidden_norm = GemmaRMSNorm(hidden, eps=eps)

        from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector

        self.candidate_selector = CandidateSelector(
            hidden_size=hidden,
            vocab_size=int(cfg["vocab_size"]),
            rank=int(dc.get("selector_rank", 256)),
            top_k=int(dc.get("selector_top_k", 16)),
            params_dtype=torch.float32,
            prefix="candidate_selector",
        )

        self.mtp_prefix_conditioner = DMTPPrefixConditioner(
            hidden_size=hidden,
            rank=int(dc.get("mtp_t1_residual_rank", 256)),
            eps=float(dc.get("mtp_t1_residual_eps", 1e-6)),
        )

    # -- forward ----------------------------------------------------------

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Concatenated per-token features from the target taps -> draft hidden.

        ``target_hidden`` [N, len(target_layer_ids)*2048], feature order must be
        ``target_layer_ids`` ascending (runner's aux-capture responsibility).
        """
        expected = len(self.target_layer_ids) * self.cfg["hidden_size"]
        if target_hidden.shape[-1] != expected:
            raise ValueError(
                f"target feature dim {target_hidden.shape[-1]} != {expected} "
                f"(taps {self.target_layer_ids})"
            )
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm  # noqa: F401

        w = self.hidden_norm.weight.float() + 1.0
        projected = self.fc(target_hidden)
        x = projected.float()
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.hidden_norm.variance_epsilon) * w).to(
            projected.dtype
        )

    @torch.no_grad()
    def forward(self, input_embeds: torch.Tensor, positions: torch.Tensor):
        """input_embeds [T, 2048] over the 8-slot block; returns hidden [T, 2048].

        The T1 residual is applied by the caller (the worker owns h_MTP); this
        forward starts from already-conditioned embeddings, matching the fork's
        split between controller and draft model.
        """
        hidden = input_embeds.repeat(1, self.hc_count)  # identical HC streams
        for layer in self.layers:
            hidden, _ = layer(positions, hidden)
        hidden, _ = self.hc_mixer.mix(hidden)
        return hidden

    # -- weights ----------------------------------------------------------

    def expected_weight_names(self) -> set[str]:
        return {name for name, _ in self.named_parameters()}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """1:1 checkpoint-name -> module-path loading (replicated draft)."""
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        unexpected: list[str] = []
        for name, tensor in weights:
            param = params.get(name)
            if param is None:
                unexpected.append(name)
                continue
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"{name}: checkpoint {tuple(tensor.shape)} != module {tuple(param.shape)}"
                )
            param.data.copy_(tensor.to(dtype=param.dtype))
            loaded.add(name)
        missing = self.expected_weight_names() - loaded
        if unexpected:
            raise ValueError(f"unexpected checkpoint tensors: {sorted(unexpected)[:8]}")
        if missing:
            raise ValueError(f"missing module params: {sorted(missing)[:8]}")
        total = sum(p.numel() for p in self.parameters())
        if total != EXPECTED_PARAMS:
            logger.warning("DMTP draft param count %d != expected %d", total, EXPECTED_PARAMS)
        return loaded


class _FusedQKVShim(nn.Module):
    """qkv_proj stand-in for the wheel's context-KV machinery.

    ``DFlashQwen3Model._build_context_kv_buffers`` reads ``a.qkv_proj.weight[a.q_size:]``
    and checks ``isinstance(proj.quant_method, UnquantizedLinearMethod)``; this shim
    presents a stacked [q+2kv, hidden] weight with that exact interface, so the
    fused context-KV GEMM works without dragging QKVParallelLinear's TP machinery
    into a replicated draft. Query-side forward still uses the separate q/k/v
    projections (fusing those is a later optimization).
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x: torch.Tensor):
        return torch.nn.functional.linear(x, self.weight), None


def fuse_qkv(model: "DMTPDraftModel") -> int:
    """Post-load: stack each layer's q/k/v projections into ``self_attn.qkv_proj``.

    Required before the wheel's context-KV buffer build (it slices K/V out of a
    fused qkv weight). The separate q_proj/k_proj/v_proj parameters are kept --
    memory is trivial at this size and load_weights stays 1:1 with the checkpoint.
    """
    n = 0
    for layer in model.layers:
        attn = layer.self_attn
        if getattr(attn, "qkv_proj", None) is not None:
            continue
        w = torch.cat(
            [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data],
            dim=0,
        )
        attn.qkv_proj = _FusedQKVShim(w)
        n += 1
    return n


def load_from_dir(model_dir: str, dtype: torch.dtype = torch.float32):
    """Build the model and stream-load ``model.safetensors`` from a checkpoint dir."""
    cfg = load_dmtp_config(os.path.join(model_dir, "config.json"))
    model = DMTPDraftModel(cfg, build_attn=False).to(dtype)
    from safetensors import safe_open

    path = os.path.join(model_dir, "model.safetensors")
    loaded: set[str] = set()
    with safe_open(path, framework="pt") as f:
        # Stream tensor-by-tensor so a 684 MiB file never needs a full copy.
        def _stream():
            for name in f.keys():
                yield name, f.get_tensor(name).to(dtype)

        loaded = model.load_weights(_stream())
    logger.info("DMTP draft loaded: %d tensors from %s", len(loaded), path)
    return model, cfg
