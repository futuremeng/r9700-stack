"""R9700Mxfp4Experts: vLLM modular fused-MoE experts backed by libr9k's grouped MXFP4 x FP8 GEMM (gfx1201).

Layer weights (set by R9kMxfp4MoEMethod.process_weights_after_loading, quant/ct.py):
  w13_weight        [E, N1/16*K1/16*32] int32   fragment order   (N1 = 2*I, K1 = hidden)
  w2_weight         [E, N2/16*K2/16*32] int32                    (N2 = hidden, K2 = I)
  w13_weight_scale  [E, K1/32 + 1, N1]  uint8   exponents K-major + per-row reference (last row)
  w2_weight_scale   [E, K2/32 + 1, N2]  uint8
Flow per call: moe_align_block_size(16) -> per-token fp8 quant -> grouped gate_up GEMM -> activation ->
per-row fp8 quant -> grouped down GEMM with the router weight folded in -> moe_sum over top-k.
"""
from __future__ import annotations

import os

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation_supported
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import LoRAExpertsMixin
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from vllm.platforms import current_platform

from ..kernels import moe as K
from . import fold, route


def _cfg(env: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    v = os.environ.get(env)
    return tuple(int(x) for x in v.split(",")) if v else default  # type: ignore[return-value]


# (WV, SK, NPW) launch configs; tuned defaults for Flash-Next TP2 shapes, overridable for sweeps. Applied through
# K.legal_cfg, which swaps in pick_cfg when another TP size shards K to a shape the tuned SK does not divide.
CFG_GATE_UP = _cfg("R9K_MOE_CFG1", (2, 4, 2))
CFG_DOWN = _cfg("R9K_MOE_CFG2", (4, 2, 1))
# Per-rank shapes at other TP sizes, swept with tuning/decode_moe_sweep.py (2026-09-24, TP=4: w13 320x2560,
# 1-64 tokens): (1, 8, 1) is 8-11% faster than the TP=2 gate_up default; the down GEMM's legal_cfg fallback
# (4, 1, 1) is within 2% of its best, so only gate_up is keyed. An explicit R9K_MOE_CFG1 still wins.
CFG_GATE_UP_BY_N = {320: (1, 8, 1)}



def _punica_weights(w: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """w re-shaped as punica reads it, with nothing copied and nothing read.

    punica uses w1/w2 for ONE thing: its tuned-config lookup, `E, _, N = w2_shape` at fused_moe.py:1434, keyed by
    (E, N, dtype) (punica_gpu.py:601 and its w2 twin). Our w1/w2 are the PACKED mxfp4 tensors -- [E, N*K/8] int32,
    scales interleaved -- so the packed shape unpacks to two values, not three, and the first --enable-lora boot
    reached that line and died on it: "ValueError: not enough values to unpack (expected 3, got 2)",
    punica_gpu.py:601, 06:49:18 on 2026-12-12.

    as_strided hands the lookup the LOGICAL (E, N, K). The strides deliberately overlap (row stride, then 1, 1)
    rather than describing the packed layout, because only `.shape` is ever read; keeping the strides small is what
    bounds how far an accidental read could reach into the storage.
    """
    return torch.as_strided(w, (w.shape[0], N, K), (w.shape[1], 1, 1))

def _legal(cfg: tuple[int, int, int], W) -> tuple[int, int, int]:
    if cfg is CFG_GATE_UP and "R9K_MOE_CFG1" not in os.environ:
        cfg = CFG_GATE_UP_BY_N.get(W.N, cfg)
    return K.legal_cfg(cfg, W.N, W.K, 16 if isinstance(W, K.Nvfp4Experts) else K.GROUP)


FUSED_ACT = os.environ.get("R9K_FUSED_ACT", "1") == "1"
# R9K_MOE_FUSE=1: at decode (MT == 1, MXFP4 experts) the activation moves into the gate_up GEMM's epilogue and the
# per-row quant into the down GEMM's A-load (kernels/r9k_moe_mxfp4a8.hip FUSE): r9k_silu_mul_quant_fp8 is not
# launched. Same bytes and scales, one launch fewer a layer.
MOE_FUSE = os.environ.get("R9K_MOE_FUSE", "0") == "1"
FUSED_SUM = os.environ.get("R9K_FUSED_SUM", "1") == "1"
ZERO_DOWN = os.environ.get("R9K_MOE_ZERO_DOWN", "0") == "1"
# Cold-pass strategy by step width (routed rows = tokens x top-k). Measured 2026-09-18, MTP-3, 270 slots:
#  - few rows (e.g. 4 concurrent = 160 rows): bulk-staging the few cold experts beats latency-bound UVA reads
#    (@4: 182.5 vs 121.0 tok/s);
#  - mid widths (16 concurrent = 640 rows): many cold experts with ~1 row each; UVA reads each once, staging only
#    adds a copy (@16: 195.7 UVA vs 172.5 staged);
#  - prefill chunks: staging avoids re-reading an expert once per 16*MT-row block.
STAGE_MAX_ROWS = int(os.environ.get("R9K_STAGE_MAX_ROWS", "320"))
STAGE_MIN_WIDE = int(os.environ.get("R9K_STAGE_MIN_WIDE", "2048"))


def r9k_available() -> bool:
    if not current_platform.is_rocm():
        return False
    try:
        from vllm.platforms.rocm import on_gfx12x
        if not on_gfx12x():
            return False
        K.lib()
        return True
    except Exception:
        return False


# LoRA: the mixin is what the wheel's gate check asks for. `modular_kernel.py:591` reads
#   elif moe_config.is_lora_enabled and not cls.supports_lora(): return False, _make_reason("LoRA")
# and `supports_lora()` is False unless the class carries LoRAExpertsMixin -- which is how, on 2026-12-12, a
# --enable-lora boot died with "ValueError: R9700Mxfp4Experts does not support this MoE deployment since kernel
# does not support LoRA." Mixing it in flips the gate; the two apply() sites below are what make the gate TRUE.
# TritonExperts does the same (triton_moe.py:65), and with R9K_FP8_MOE_TO_MXFP4=0 the engine says so out loud:
# "Using TRITON Fp8 MoE backend", then "MoE model detected. Using fused MoE LoRA implementation".
class R9700Mxfp4Experts(LoRAExpertsMixin, mk.FusedMoEExpertsModular):
    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig,
                 max_num_tokens: int | None = None, num_dispatchers: int | None = None):
        super().__init__(moe_config=moe_config, quant_config=quant_config,
                         max_num_tokens=max_num_tokens, num_dispatchers=num_dispatchers)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def _supports_current_device() -> bool:
        return r9k_available()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        if activation == MoEActivation.SILU:
            return apply_moe_activation_supported(activation)
        if activation == MoEActivation.RELU2_NO_MUL:
            # an ungated MLP: w13 is one matrix and the epilogue is relu^2 -- needs this build's act+quant kernel
            return K.relu2_quant_supported()
        return False

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (moe_parallel_config.use_fi_nvl_two_sided_kernels
                    or moe_parallel_config.use_fi_nvl_one_sided_kernels)

    # native NVFP4 experts (quant/nvfp4.py prep_native_moe): (w13, w2) per-row fp32 multipliers [E, N]; the scale
    # tensors are then e4m3 bits [E, K/16, N] and the GEMMs run r9k_moe_nvfp4a8 (exact checkpoint bits, no fold/fuse)
    nv: tuple[torch.Tensor, torch.Tensor] | None = None

    def _dims(self, ws: torch.Tensor) -> tuple[int, int]:
        """(N, K) of one GEMM from its scale tensor: MXFP4 packed [E, K/32 + 1, N]; native NVFP4 [E, K/16, N]."""
        if self.nv is not None:
            return ws.shape[2], ws.shape[1] * 16
        return ws.shape[2], (ws.shape[1] - 1) * K.GROUP

    # folded-exponent kernels per GEMM (quant/ct.py decides per tensor at weight prep: layer._r9k_fold)
    fold = (False, False)

    def process_weights_after_loading(self, layer) -> None:
        sup = getattr(super(), "process_weights_after_loading", None)
        if sup is not None:
            sup(layer)
        self.fold = tuple(getattr(layer, "_r9k_fold", (False, False)))
        self.nv = ((layer.w13_weight_row_mult, layer.w2_weight_row_mult)
                   if getattr(layer, "_r9k_nvfp4", False) else None)

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        N1, _ = self._dims(self.w1_scale)
        # the gated contract stores gate|up in one w13, so the problem's intermediate is half its rows; an
        # ungated MLP (Nemotron-H) keeps them equal
        return w1.size(0), a1.size(0), N1 // 2 if self.moe_config.is_act_and_mul else N1, a1.size(-1), topk_ids.size(1)

    def workspace_shapes(self, M, N, K_, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        # Only the output buffer comes from the MK workspace; intermediates are allocated per call (they are
        # tiny at decode and come from the graph pool under cudagraph capture).
        return ((M, K_), (1,), (M, K_))

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input):
        assert not apply_router_weight_on_input, "R9700Mxfp4Experts: router weight on input not supported"
        assert hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
        N1, K1 = self._dims(self.w1_scale)
        N2, K2 = self._dims(self.w2_scale)
        M, topk = hidden_states.shape[0], topk_ids.shape[1]
        E = w1.shape[0]
        if global_num_experts == -1:
            global_num_experts = E
        numel = M * topk
        dev = hidden_states.device

        MT = K.pick_mt(numel, global_num_experts)
        blk = K.MOE_BLOCK * MT
        pf_down = K.pick_moe_prefill(MT, K2)      # LDS-tiled kernel for both GEMMs of wide (MT=4) steps
        pf_gate = K.pick_moe_prefill(MT, K1, gate_up=True)
        cache = getattr(self, "r9k_cache", None)
        if cache is None:
            # the fused router (moe/route.py) leaves this call's align tables on the RoutedExperts object
            tabs = route.take(getattr(self, "r9k_layer", None), topk_ids, blk, numel) if expert_map is None else None
            if tabs is None:
                tabs = moe_align_block_size(topk_ids, blk, global_num_experts, expert_map)
            if self.nv is not None:
                passes = [(K.Nvfp4Experts(w1, self.w1_scale, self.nv[0], N1, K1),
                           K.Nvfp4Experts(w2, self.w2_scale, self.nv[1], N2, K2), tabs)]
            else:
                passes = [(K.Mxfp4Experts(w1, self.w1_scale, N1, K1, self.fold[0]),
                           K.Mxfp4Experts(w2, self.w2_scale, N2, K2, self.fold[1]), tabs)]
        else:
            assert expert_map is None, "r9k expert cache: expert parallelism not supported"
            assert self.nv is None, "r9k expert cache: MXFP4 layout only (native NVFP4 experts stay VRAM-resident)"
            (h1, h2), (c1, c2) = cache.hot(), cache.cold()
            if cache.fused:
                # one launch: LRU manage + align over slots + align over host, then gather misses
                hot_al, cold_al = cache.update_fused(topk_ids, blk)
            else:
                cache.update(topk_ids)          # LRU manage + gather misses host -> VRAM slots
                hot_al = moe_align_block_size(topk_ids, blk, global_num_experts, cache.table)
                cold_al = moe_align_block_size(topk_ids, blk, global_num_experts, cache.map_cold)
            passes = [(h1, h2, hot_al)]
            # If numel <= min(max_distinct, max_inserts), the manager never reads through and never caps
            # inserts, so every routed expert is resident before the GEMMs: the cold pass is provably empty
            # and its two launches can be skipped on the host (no device sync needed; decode is always here).
            if numel > cache.no_cold_limit:
                if cache.stage is not None and (numel <= STAGE_MAX_ROWS or numel >= STAGE_MIN_WIDE):
                    s1, s2, smap = cache.stage_cold(topk_ids)      # bulk-copy cold experts to VRAM once
                    passes.append((s1, s2, moe_align_block_size(topk_ids, blk, global_num_experts, smap)))
                else:
                    passes.append((c1, c2, cold_al))

        xq, xs = K.quant_rows_fp8(hidden_states)
        mul = activation.is_gated                      # gated: w13 rows are the gate | up halves (N1 = 2I)
        # What the LoRA context needs, and what the fused paths below cannot give it. Three of them:
        #   * the w13 delta is added to the GATE/UP intermediate, so `gate_up` must exist as bf16 -- the fused
        #     gate_up->act path writes fp8 straight into `act` and never has a bf16 intermediate to add to;
        #   * the w2 delta is added to the POST-ACTIVATION intermediate (Triton passes intermediate_cache2),
        #     so the fused silu+quant epilogue has to step aside for a bf16 `act` as well;
        #   * punica's own align tables come back from the w13 call, so they are independent of the `passes`
        #     below -- which matters because the expert cache splits the experts across two tables.
        # With no context nothing here changes and production's launches are byte-identical.
        lc = getattr(self, "_lora_context", None)
        lora_x = lc.original_hidden_states if (lc is not None and lc.original_hidden_states is not None) \
            else hidden_states
        lora_tables: tuple | None = None
        fused = MOE_FUSE and mul and MT == 1 and pf_gate is None and pf_down is None and lc is None \
            and all(isinstance(W1, K.Mxfp4Experts) and isinstance(W2, K.Mxfp4Experts) for W1, W2, _ in passes)
        if fused:
            act = torch.empty((numel, N1 // 2), dtype=torch.float32, device=dev)
            for W1, _, (sid, eid, ntpp) in passes:
                K.moe_gemm(xq, xs, W1, act, sid, eid, ntpp, numel, topk, None, *_legal(CFG_GATE_UP, W1),
                           num_experts=global_num_experts, MT=1, fuse=1)
            aq, as_ = act, None
        else:
            gate_up = torch.empty((numel, N1), dtype=torch.bfloat16, device=dev)
            for W1, _, (sid, eid, ntpp) in passes:
                K.moe_gemm(xq, xs, W1, gate_up, sid, eid, ntpp, numel, topk, None, *_legal(CFG_GATE_UP, W1),
                           num_experts=global_num_experts, MT=MT, prefill=pf_gate)

            # Inside the else on purpose: the fused path never allocates gate_up, and it cannot run with a context
            # (fused carries `and lc is None`), but a block that reads as sibling to both says less than one that
            # reads as what it is.
            if lc is not None:
                # The w13 delta, into the gate/up intermediate, BEFORE the activation -- the same place Triton puts
                # it (intermediate_cache1, triton_moe.py:484) and with the same arguments. It returns punica's own
                # sorted/padded tables, which the w2 call below consumes: one w13 call feeds one w2 call.
                lora_tables = self.apply_w13_lora(
                    lc,
                    y=gate_up,
                    x=lora_x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    expert_map=expert_map,
                    w1=_punica_weights(w1, N1, K1),
                    w2=_punica_weights(w2, N2, K2),
                    num_tokens=M,
                    top_k_num=topk,
                )

        if fused:
            pass
        elif FUSED_ACT and mul and lc is None:
            aq, as_ = K.silu_mul_quant_fp8(gate_up)           # one launch: silu*mul + per-row fp8 quant
        elif FUSED_ACT and K.relu2_quant_supported() and lc is None:
            aq, as_ = K.relu2_quant_fp8(gate_up)              # one launch: relu^2 + per-row fp8 quant (ungated)
        else:
            act = torch.empty((numel, N1 // 2 if mul else N1), dtype=torch.bfloat16, device=dev)
            self.activation(activation, act, gate_up)
            aq, as_ = K.quant_rows_fp8(act)

        # Every routed row is written by exactly one pass when there is no expert map (the cache's hot and cold
        # tables partition the experts; the plain path covers all of them), so the buffer needs no zeroing:
        # at a 4096-token chunk the fill was 168 MB / 260 us per layer. Rows no pass writes -- other EP ranks --
        # must not feed moe_sum garbage, so expert parallelism (or R9K_MOE_ZERO_DOWN=1) keeps the zeros.
        if expert_map is not None or ZERO_DOWN:
            down = torch.zeros((numel, N2), dtype=torch.bfloat16, device=dev)
        else:
            down = torch.empty((numel, N2), dtype=torch.bfloat16, device=dev)
        tw = topk_weights.reshape(-1).to(torch.float32)
        for _, W2, (sid, eid, ntpp) in passes:
            K.moe_gemm(aq, as_, W2, down, sid, eid, ntpp, numel, 1, tw, *_legal(CFG_DOWN, W2),
                       num_experts=global_num_experts, MT=1 if fused else MT, prefill=None if fused else pf_down,
                       fuse=2 if fused else 0)
        folded = fold.installed(self)                     # the runner no longer adds the shared output: we must
        if lc is not None:
            # The w2 delta, into the down output, BEFORE moe_sum reduces over top-k: punica applies the router
            # weights itself (it is handed topk_weights), so the base path's `tw` and this delta are weighted the
            # same way, and the shared-expert fold below adds on top of both.
            self.apply_w2_lora(
                lc,
                # (M, topk, N2), not the flat (M*topk, N2): punica asserts
                # `output.shape[0] == topk_weights.shape[0]` (fused_moe_lora_op.py:1483) and does the top-k
                # reduction itself, so its y is shaped by TOKENS -- the same shape Triton's intermediate_cache3
                # has (triton_moe.py:338, and the same buffer it accumulates into at 594). moe_sum below reads
                # the same three-dimensional view, so the delta lands where the base MoE output will be summed.
                y=down.view(M, topk, N2),
                x=act,
                topk_weights=topk_weights,
                sorted_token_ids_lora=lora_tables[0],
                expert_ids_lora=lora_tables[1],
                num_tokens_post_padded_lora=lora_tables[2],
                token_lora_mapping=lora_tables[3],
                num_tokens=M,
                w1=_punica_weights(w1, N1, K1),
                w2=_punica_weights(w2, N2, K2),
                top_k_num=topk,
            )
        if FUSED_SUM and hasattr(K.lib(), "r9k_moe_sum"):
            shared = fold.shared_output(self, M, N2) if folded else None
            K.moe_sum(down.view(M, topk, N2), shared, output)
            if folded and shared is None:
                so = fold.shared_any(self)
                if so is not None:
                    output.add_(so)
        else:
            ops.moe_sum(down.view(M, topk, N2), output)
            if folded:
                so = fold.shared_any(self)
                if so is not None:
                    output.add_(so)
