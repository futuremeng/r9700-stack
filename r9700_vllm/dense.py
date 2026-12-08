"""Qwen4Exp's dense trunk at 4 bit on RDNA4: these bf16 linears are the last 16-bit trunk left (opt-in).

Why, and how much it could be worth -- the arithmetic is from the shipped ``config.json``
(``Qwen/Qwen4-35B-A3B``, rev 849378c8), not from a benchmark:

  H=2048, 40 layers (10 full attention + 30 gated-delta), 256 routed experts / top-8,
  moe_intermediate 512, shared_expert_intermediate 512, vocab 248320, hc_count 4 / lowrank 256.

  routed experts   32.212 B params  ->  7.50 GiB resident at 4 bit (MXFP4, already adopted)
  dense trunk       1.510 B params  ->  2.81 GiB bf16 | 1.41 GiB fp8 | 0.35 GiB 4 bit
      shared expert 0.126 B, full-attn qkv/o 0.189 B, GDN in/out proj 1.007 B, HC 0.168 B, router 0.021 B
  lm_head           0.509 B params  ->  0.95 GiB bf16 (served 4 bit already: R9K_TARGET_LMHEAD=mxfp4)

Per token, box-wide across TP4, the weights a decode step must stream are 0.469 GiB of 4-bit experts
(40 x 8 x 3 x 2048 x 512 x 0.5 B) plus the dense trunk plus the head. So the dense trunk is ~80% of the
weight traffic while being ~19% of the resident bytes -- it is the only part of the trunk that is still
16 bit, and it is read once per layer per token instead of 8-of-256.

  * single stream: 200 tok/s with 2.21 accepted tokens/step is ~90 steps/s, so 2.81 GiB of dense is
    253 GB/s of the 2.56 TB/s the four cards can move -- 10%. 4 bit takes that to 2.5%. The step is
    node-bound at this width (notes/g15-findings.md), so do NOT expect a 4x here: the ceiling is the
    1.33 ms/step the dense GEMMs already account for (~14% of a step), i.e. low single digits to ~14%.
  * concurrency: 1,502 tok/s aggregate is ~680 steps/s, and 3.52 GiB of weights a step is 2.4 TB/s --
    essentially all of it. At that width the box is bandwidth-bound, so cutting dense bytes 4x is the
    one lever with room to actually move aggregate throughput.

This is the measurement the estimate needs: one boot with ``R9K_DENSE_MXFP4=1`` and one without, at
CTX=256k, through ``bench/depth_curve.py`` + ``bench/probe32.sh`` + ``bench/greedy_stability.py``.

What it does: after the checkpoint is loaded, every still-unquantized 2-D bf16 linear whose name matches
the gate is served from the existing MXFP4 linear kernel (``linear/mxfp4.py``, W4A8 -- e2m1 weights with
E8M0/32 scales, fp8-e4m3 activations per row), using the same converter as the experts
(``quant/nvfp4.py:quantize_mxfp4_search``) and the same disk cache as every other load-time conversion
(``quant/convertcache.py``), so the second and later boots pay nothing.

Gate: ``R9K_DENSE_MXFP4=<regex>``; the literal ``1`` means the default pattern below. Empty/unset = off,
so production is untouched until someone asks for it. ``R9K_DENSE_MXFP4_MTP=1`` extends it to the MTP
replica (off by default: the draft pass is acceptance-bound, and a 4-bit draft changes acceptance, not
only bytes).

Known interactions, all deliberate:
  * the head, the embedding, the PLE table, the HC mixers (already fp8 via ``hc.py``) and the vision tower
    never match: they are either not ``UnquantizedLinearMethod``, not 2-D, or named outside the pattern;
  * ``linear_attn.in_proj`` is the same tensor GGZ14 converts with ``R9K_BF16_TO_MXFP4=in_proj_ba`` to
    merge with the MXFP4 ``in_proj_qkvz`` (``models/gdn.py``). A layer already carrying ``_r9k_mx`` or
    ``_r9k_fp8_rowwise`` is skipped here rather than converted twice;
  * rows must be %16 and columns %32 for the packing. At TP4 every dense width divides (2048/4096/8192
    /512 -> 512/1024/2048/128); anything else is skipped and counted in the log, never fatal.

Quality: 4 bit where 16 bit was, so it needs the same gate the experts needed -- ``MODE=answers``
(14 questions x 6 greedy runs, character for character) plus GSM8K-200, which the MXFP4 expert arm has
not run either. Until then this is a measurement switch, not a production one.
"""
from __future__ import annotations

import os
import re

import torch
from torch import nn
from torch.nn.parameter import Parameter

from vllm.logger import init_logger

logger = init_logger("vllm.r9700.dense")

#: full-attention qkv/o, the gated-delta projections, and the shared expert. The router is deliberately
#: absent: 21 M params (0.04 GiB) for a numerically sharp gate is not a trade worth taking blind.
DEFAULT_PATTERN = (r"(self_attn\.(qkv|o)_proj"
                   r"|linear_attn\.(in_proj|out_proj)"
                   r"|mlp\.shared_expert\.(gate|up|down)_proj)")

# Not anchored: the guard exists for an MTP replica hung under the target (e.g. language_model.mtp.*),
# which is where one would appear if a future integration attaches it as a submodule. Today's production
# target carries no mtp.* submodule at all (the loader strips those names), so this matches nothing there.
_MTP = re.compile(r"(^|\.)mtp\.")
_DONE_ATTRS = ("_r9k_mx", "_r9k_fp8_rowwise")


def pattern() -> str:
    """The active selection pattern, or "" when the pass is off."""
    v = os.environ.get("R9K_DENSE_MXFP4", "")
    if not v or v == "0":
        return ""
    return DEFAULT_PATTERN if v == "1" else v


def available() -> bool:
    return bool(pattern())


def _unquantized(m: nn.Module) -> bool:
    # layers.linear, not the quantization package: that is where this pin defines it
    # (same import as quant/ct.py and models/glm5next.py).
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    return type(getattr(m, "quant_method", None)) is UnquantizedLinearMethod


def _selectable(name: str, m: nn.Module) -> bool:
    """A 2-D bf16/fp16/fp32 weight, still on a stock linear method, not already converted."""
    w = getattr(m, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        return False
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if any(getattr(m, a, None) is not None for a in _DONE_ATTRS):
        return False
    return _unquantized(m)


def select(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Every module this pass would convert, as (name, module). Names, so a log line is actionable."""
    pat = pattern()
    if not pat:
        return []
    mtp_ok = os.environ.get("R9K_DENSE_MXFP4_MTP", "0") == "1"
    rx = re.compile(pat)
    out = []
    for name, m in model.named_modules():
        if not _selectable(name, m) or not rx.search(name):
            continue
        if not mtp_ok and _MTP.search(name):
            continue
        out.append((name, m))
    return out


def _on_gpu(w: torch.Tensor) -> bool:
    """Whether this weight is on a device the pass serves. A seam, not a policy: tests/test_dense_mxfp4.py
    replaces it to drive _install itself on CPU. Without that seam the only way to exercise this function was a
    real launch, which is how an UnboundLocalError on the cache-miss branch reached a box (2026-12-08) -- every
    layer raised, the pass swallowed it, and no test could have said otherwise."""
    return w.device.type == "cuda"


def _install(name: str, m: nn.Module) -> int:
    """Swap the layer onto the MXFP4 method and convert it. Returns bytes freed, 0 on a skip."""
    from .quant import convertcache
    from .quant.ct import R9kMx4UnquantMethod
    from .quant.nvfp4 import mxfp4_linearize
    from .linear.mxfp4 import R9700Mxfp4LinearKernel
    from vllm.model_executor.kernels.linear.mxfp4.base import MxFp4LinearLayerConfig

    w = m.weight.data
    if not _on_gpu(w):
        # The pass serves GPUs. A CPU weight means a unit-test fake or a misconfigured load: converting it
        # would write convert-cache entries under names no real model has.
        return 0
    N, Kd = w.shape
    if N % 16 or Kd % 32:
        logger.info_once("r9700: R9K_DENSE_MXFP4 skip %s -- [%d, %d] is not [%d]%16 x [%d]%32",
                         name, N, Kd, 16, 32)
        return 0
    # The cache stores the tensors AS QUANTIZED -- [N, K/2] u8 and [N, K/32] e8m0 -- because that is what both
    # branches below start from. It used to store whatever mxfp4_linearize left on the layer, which by then was
    # libr9k's post-processed layout (K.permute_fragments -> [1, N*K/8], K.pack_scales -> [1, K/32+1, N]) filed
    # under these pre-processing shapes. Measured 2026-12-08: a warm-cache launch read all 480 entries back and
    # failed every one of them with "size of tensor a (1024) must match tensor b (786432)", the pass swallowed 480
    # warnings, and the engine came up serving as base while labelled dense. The tag carries -v2 so no entry ever
    # written by that bug can be read again, on any box.
    shapes = ((N, Kd // 2), (N, Kd // 32))
    tag = name + "/bf16-mxfp4-v2"
    hit = convertcache.load(tag, shapes, keys=("packed", "e8"))
    if hit is not None:
        packed = torch.empty(shapes[0], dtype=torch.uint8, device=w.device)
        e8 = torch.empty(shapes[1], dtype=torch.uint8, device=w.device)
        packed.copy_(hit["packed"].to(w.device))
        e8.copy_(hit["e8"].to(w.device))
        kern = R9700Mxfp4LinearKernel(MxFp4LinearLayerConfig(activation_quant_key=None))
        m.weight = Parameter(packed, requires_grad=False)
        m.weight_scale = Parameter(e8, requires_grad=False)
        kern.process_weights_after_loading(m)
    else:
        # One implementation of the quantisation, and it owns the assignment: mxfp4_linearize packs, hands the raw
        # pair to on_raw for the cache, then assigns and processes. Processing happens exactly once per layer here,
        # in whichever branch ran -- process_weights_after_loading consumes the raw pair and is not idempotent.
        kern = mxfp4_linearize(m, w.float(),
                               on_raw=lambda p, s: convertcache.put(tag, {"packed": p, "e8": s}, shapes))
    m.quant_method = R9kMx4UnquantMethod()
    m._r9k_mx = kern
    return N * Kd * 2 - (N * Kd // 2 + N * Kd // 32)


def quantize_after_load(model: nn.Module) -> tuple[int, float]:
    """Run the pass. Returns (converted layers, GiB freed). Never raises: a plugin must not break a load."""
    pat = pattern()
    if not pat:
        return 0, 0.0
    done = freed = failed = 0
    first_err = ""
    try:
        for name, m in select(model):
            try:
                got = _install(name, m)
                if got > 0:                 # a skip (shape guard, non-CUDA) is not a conversion
                    freed += got
                    done += 1
            except Exception as e:
                failed += 1
                first_err = first_err or f"{name}: {e}"
                logger.warning("r9700: R9K_DENSE_MXFP4 failed on %s: %s", name, e)
    except Exception as e:
        logger.warning("r9700: R9K_DENSE_MXFP4 pass aborted: %s", e)
        return done, freed / 2**30
    # Loud on purpose. The per-layer except above is right -- a plugin must not break a load -- but it made the
    # 2026-12-08 warm-cache failure look like a healthy launch: 480 warnings scrolled past and the summary line
    # read "0 dense linears to 4 bit", so an arm measured under that label was really measuring base. Anything
    # that failed is now stated at ERROR level with the first cause, next to the number that converted.
    if failed:
        logger.error("r9700: R9K_DENSE_MXFP4 -- %d of %d selected dense linears FAILED (%d converted). "
                     "This engine is NOT running the 4-bit dense arm; do not label its numbers dense. "
                     "First cause: %s", failed, done + failed, done, first_err)
    logger.info("r9700: R9K_DENSE_MXFP4=%s -- %d dense linears to 4 bit, %.2f GiB freed box-wide "
                "(per token: dense reads dropped the same factor)%s", pat, done, freed / 2**30,
                f" [{failed} FAILED]" if failed else "")
    return done, freed / 2**30