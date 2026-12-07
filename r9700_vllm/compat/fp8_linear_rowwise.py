"""R9K_FP8_LINEAR_ROWWISE=1: serve dense FP8 block-fp8 linears with libr9k's split-K GEMM.

Why: vLLM's Triton block-FP8 GEMM runs at ~175 GB/s on gfx1201 for decode shapes (M<=16).
libr9k's fp8 GEMM (kernels/r9k_gemm_fp8.hip) reaches ~600 GB/s -- 3.4x faster. At decode M the
dense projections (QKV, O, gate/up/down for shared expert) are weight-bandwidth-bound matvecs;
the Triton kernel has no split-K and leaves most CUs idle.

Strategy: same monkey-patch pattern as fp8_moe_mxfp4.py. Let stock Fp8LinearMethod handle weight
creation and loading (parameter names match the checkpoint), then intercept
process_weights_after_loading to dequant block-fp8 -> requant rowwise -> store Fp8Weight.
Intercept apply() to quantize activations per-token and call gemm_fp8_tiled.

Precision trade: per-row weight scales instead of per-128x128-block; per-token activation scales
instead of per-128-group. Same trade as the fp8 hyper-connection path (hc.py FP8_DECODE).
Gate with MODE=answers / GSM8K before production adoption.

VRAM: neutral -- original block weight + scales freed after requant, replaced by rowwise weight
+ per-row scales (same byte count for the weight; scales shrink from N/128 * K/128 to N).
"""
from __future__ import annotations

import os

import torch
from torch.nn.parameter import Parameter

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)
_PATCHED = False


def _requant_and_install(layer) -> None:
    """Dequant block-fp8 weights, requant to rowwise fp8, store for libr9k GEMM."""
    from ..linear.fp8_block import requant_rowwise
    from ..kernels import fp8 as F8

    w = layer.weight.data            # [N, K] fp8_e4m3fn (block-quantized)
    ws = layer.weight_scale_inv.data  # [N//128, K//128] float32 block scales
    N, K = w.shape

    logger.info_once(
        "r9700: R9K_FP8_LINEAR_ROWWISE -- converting dense fp8-block linear [%d, %d] to rowwise",
        N, K)

    # Requant: dequant with block scales -> per-row amax -> fp8 + per-row scale
    fw = requant_rowwise(w, ws, block=(128, 128))

    # Free original block weight and scales (VRAM neutral)
    del layer.weight
    if hasattr(layer, "weight_scale_inv"):
        del layer.weight_scale_inv
    elif hasattr(layer, "weight_scale"):
        del layer.weight_scale

    # Store the rowwise fp8 weight + scale as parameters
    layer.register_parameter("weight", Parameter(fw.q, requires_grad=False))
    layer.register_parameter("weight_scale", Parameter(fw.ws, requires_grad=False))
    # Mark for our apply path
    layer._r9k_fp8_rowwise = fw


def _rowwise_apply(layer, x: torch.Tensor) -> torch.Tensor:
    """Forward through libr9k's split-K fp8 GEMM with per-token activation quant."""
    from ..kernels import fp8 as F8
    from ..kernels import moe as KM

    fw = layer._r9k_fp8_rowwise
    # Quantize activations: per-token (per-row) scale
    x_q, x_s = KM.quant_rows_fp8(x)
    return F8.gemm_fp8_tiled(x_q, x_s, fw)


def patch() -> bool:
    """Install the monkey-patch. Returns True if successful."""
    global _PATCHED
    if _PATCHED:
        return True

    if os.environ.get("R9K_FP8_LINEAR_ROWWISE", "0") != "1":
        return False

    try:
        from vllm.model_executor.layers.quantization.fp8 import (
            Fp8Config, Fp8LinearMethod,
        )
        from vllm.model_executor.layers.linear import LinearBase
    except ImportError as e:
        logger.warning("r9700: R9K_FP8_LINEAR_ROWWISE -- import failed: %s", e)
        return False

    _orig_process = Fp8LinearMethod.process_weights_after_loading
    _orig_apply = Fp8LinearMethod.apply

    _skip_count = 0
    _convert_count = 0

    def _patched_process(self, layer):
        # Only intercept block-quant linears (not per-tensor, not MoE)
        if not self.block_quant:
            _patched_process._skip_count += 1
            if _patched_process._skip_count <= 3:
                logger.info("r9700: R9K_FP8_LINEAR_ROWWISE -- skip non-block linear #%d %s",
                           _patched_process._skip_count, type(layer).__name__)
            return _orig_process(self, layer)
        # Call original first (handles weight reshaping, scale processing)
        _orig_process(self, layer)
        # Then requant to rowwise and install our kernel
        try:
            _requant_and_install(layer)
            _patched_process._convert_count += 1
            if _patched_process._convert_count <= 3:
                logger.info("r9700: R9K_FP8_LINEAR_ROWWISE -- converted #%d block linear",
                           _patched_process._convert_count)
        except Exception as e:
            logger.warning("r9700: R9K_FP8_LINEAR_ROWWISE -- requant failed for %s: %s",
                           type(layer).__name__, e)

    def _patched_apply(self, layer, x, bias=None):
        if hasattr(layer, "_r9k_fp8_rowwise"):
            out = _rowwise_apply(layer, x)
            if bias is not None:
                out = out + bias
            return out
        return _orig_apply(self, layer, x, bias)

    Fp8LinearMethod.process_weights_after_loading = _patched_process
    Fp8LinearMethod.apply = _patched_apply
    _PATCHED = True
    logger.info("r9700: R9K_FP8_LINEAR_ROWWISE -- Fp8LinearMethod patched "
                "(block-fp8 -> rowwise libr9k GEMM)")
    return True
