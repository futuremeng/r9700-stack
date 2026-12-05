"""R9K_FP8_MOE_TO_MXFP4=1: convert block-fp8 MoE experts to MXFP4 at load time for libr9k grouped GEMM.

Why a monkey-patch and not a CT config override: this checkpoint ships hf_quant_config.json with
quant_method="fp8", so vLLM resolves to its built-in Fp8Config, never reaching R9kCompressedTensorsConfig.

Strategy: let the stock Fp8MoEMethod handle weight creation and loading (so parameter names match the
checkpoint), then intercept process_weights_after_loading to dequant fp8 -> requant MXFP4 -> install
the libr9k kernel. This avoids the create_weights mismatch that killed the first attempt.

Performance: stock Triton fp8 block MoE runs at ~15% BW efficiency on RDNA4 for decode shapes (M<=16).
libr9k MXFP4 achieves ~64%. Expected saving: ~1.5-2 ms/step across 40 layers.

Quality gate: must pass MODE=answers before production adoption (4-bit vs 8-bit precision reduction).
"""
from __future__ import annotations

import os

import torch
from torch.nn.parameter import Parameter

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)
_PATCHED = False


def _convert_and_install(layer) -> None:
    """Dequant fp8-block weights, requant to MXFP4, install libr9k kernel."""
    from ..quant.nvfp4 import quantize_mxfp4_search
    from ..moe.experts import R9700Mxfp4Experts
    from ..moe import prep, fold

    dev = torch.device("cuda", torch.cuda.current_device())
    w13 = layer.w13_weight.data          # [E, 2*N_inter, K] fp8_e4m3fn (after TP shard)
    w2 = layer.w2_weight.data            # [E, K, N_inter] fp8_e4m3fn
    # Native fp8 checkpoints use _inv suffix; CT uses no suffix. Handle both.
    s13_t = getattr(layer, "w13_weight_scale_inv", None)
    if s13_t is None:
        s13_t = getattr(layer, "w13_weight_scale", None)
    s2_t = getattr(layer, "w2_weight_scale_inv", None)
    if s2_t is None:
        s2_t = getattr(layer, "w2_weight_scale", None)
    if s13_t is None or s2_t is None:
        raise AttributeError(f"Cannot find fp8 block scales on {layer.layer_name}: "
                             f"has w13_weight_scale={hasattr(layer,'w13_weight_scale')}, "
                             f"w13_weight_scale_inv={hasattr(layer,'w13_weight_scale_inv')}")
    s13 = s13_t.data
    s2 = s2_t.data

    E = w13.shape[0]
    N2, K = w13.shape[1], w13.shape[2]   # 2*N_inter, hidden
    # w2 is [E, K, N_inter] -- extract per-expert dims
    N1 = w2.shape[2]                      # N_inter

    logger.info_once(
        "r9700: R9K_FP8_MOE_TO_MXFP4 -- converting %d experts from fp8-block to MXFP4 "
        "(w13=%s s13=%s w2=%s s2=%s)", E, tuple(w13.shape), tuple(s13.shape),
        tuple(w2.shape), tuple(s2.shape),
    )

    packed_w13 = torch.empty((E, N2, K // 2), dtype=torch.uint8, device=dev)
    e8m0_s13 = torch.empty((E, N2, K // 32), dtype=torch.uint8, device=dev)
    packed_w2 = torch.empty((E, K, N1 // 2), dtype=torch.uint8, device=dev)
    e8m0_s2 = torch.empty((E, K, N1 // 32), dtype=torch.uint8, device=dev)

    bn, bk = 128, 128
    for e in range(E):
        wf13 = w13[e].float()
        sb13 = s13[e].float()
        sb13_full = sb13.repeat_interleave(bn, 0)[:N2].repeat_interleave(bk, 1)[:, :K]
        wf13 = wf13 * sb13_full
        p, s = quantize_mxfp4_search(wf13)
        packed_w13[e] = p
        e8m0_s13[e] = s

        wf2 = w2[e].float()
        sb2 = s2[e].float()
        sb2_full = sb2.repeat_interleave(bn, 0)[:K].repeat_interleave(bk, 1)[:, :N1]
        wf2 = wf2 * sb2_full
        p, s = quantize_mxfp4_search(wf2)
        packed_w2[e] = p
        e8m0_s2[e] = s

    # Free fp8 originals
    del w13, w2, s13, s2
    torch.cuda.empty_cache()

    # Now set up as MXFP4 packed tensors and run prep + kernel install (same as R9kMxfp4MoEMethod._prep_mxfp4)
    layer.w13_weight_packed = Parameter(packed_w13, requires_grad=False)
    layer.w2_weight_packed = Parameter(packed_w2, requires_grad=False)

    w13p = prep.permute_in_place(layer.w13_weight_packed.data)
    w2p = prep.permute_in_place(layer.w2_weight_packed.data)
    s13p = prep.pack_scales_gpu(e8m0_s13, dev)
    s2p = prep.pack_scales_gpu(e8m0_s2, dev)

    layer.w13_weight = Parameter(w13p, requires_grad=False)
    layer.w2_weight = Parameter(w2p, requires_grad=False)
    delattr(layer, "w13_weight_packed")
    delattr(layer, "w2_weight_packed")
    layer.w13_weight_scale = Parameter(s13p, requires_grad=False)
    layer.w2_weight_scale = Parameter(s2p, requires_grad=False)

    from ..kernels.moe import fold_decide
    name = getattr(layer, "layer_name", "") or "moe"
    layer._r9k_fold = (fold_decide(s13p, name + ".w13", logger.info),
                       fold_decide(s2p, name + ".w2", logger.info))

    # Install the libr9k MXFP4 kernel
    from vllm.model_executor.layers.fused_moe.config import mxfp4_w4a16_moe_quant_config
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import make_mxfp4_moe_kernel, Mxfp4MoeBackend

    moe_quant_config = mxfp4_w4a16_moe_quant_config(
        w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale)
    routing_tables = layer._expert_routing_tables() if hasattr(layer, "_expert_routing_tables") else None
    moe_kernel = make_mxfp4_moe_kernel(
        moe_quant_config=moe_quant_config, moe_config=layer.moe_config,
        experts_cls=R9700Mxfp4Experts, mxfp4_backend=Mxfp4MoeBackend.MARLIN,
        routing_tables=routing_tables)
    moe_kernel.fused_experts.process_weights_after_loading(layer)
    moe_kernel.fused_experts.r9k_layer = layer
    fold.alias(moe_kernel)

    # Store on the quant_method so vLLM's dispatch finds it
    layer.quant_method.moe_quant_config = moe_quant_config
    layer.quant_method.moe_kernel = moe_kernel


def patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    if os.environ.get("R9K_FP8_MOE_TO_MXFP4", "0") != "1":
        return False

    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

    _orig_get_quant_method = Fp8Config.get_quant_method
    _orig_process_weights = Fp8MoEMethod.process_weights_after_loading

    def _patched_get_quant_method(self, layer, prefix):
        result = _orig_get_quant_method(self, layer, prefix)
        # Only intercept block-fp8 MoE layers
        if (isinstance(result, Fp8MoEMethod)
                and isinstance(layer, RoutedExperts)
                and self.weight_block_size is not None
                and "moe" not in {s.strip() for s in os.environ.get("R9K_DISABLE", "").split(",")}):
            # Wrap process_weights_after_loading to do fp8->mxfp4 conversion
            _orig_pw = result.process_weights_after_loading

            def _wrapped(lay, _orig=_orig_pw):
                # Skip stock processing entirely; we do our own conversion + kernel install
                _convert_and_install(lay)

            result.process_weights_after_loading = _wrapped
            logger.info_once(
                "r9700: R9K_FP8_MOE_TO_MXFP4 -- fp8-block MoE -> MXFP4 via libr9k (prefix=%s)", prefix)
        return result

    Fp8Config.get_quant_method = _patched_get_quant_method
    _PATCHED = True
    logger.info("r9700: R9K_FP8_MOE_TO_MXFP4 -- Fp8Config.get_quant_method patched")
    return True