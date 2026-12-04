"""nvfp4 (e2m1 + e4m3 block scales) KV cache for Qwen4-35B-A3B QSA on ROCm: open the guards, teach the backend the packed page, and refuse real weights until the kernels exist.

Status when written (2026-12-04, gate G18 step P2): **allocation only.** The pool layout can be made correct today
because the core already has the mechanism -- ``AttentionBackend.customize_spec``
(``vllm/v1/attention/backend.py:138``, called from ``platforms/interface.py:1013,1035`` and ``v1/worker/utils.py:481``) --
and NVIDIA's flashinfer backend uses it for exactly this dtype (``flashinfer.py:432-445``). What this stack does not have
is a writer that produces e2m1 pages (``models/qwen4_exp/amd/ops/qsa_prepare.py:_to_dst_dtype`` knows bf16 and fp8 only)
and a reader (our ``kernels/r9k_qsa.hip`` has bf16 and ``r9k_qsa_attn_f8``). So this patch is deliberately unbootable for
real traffic: it raises unless ``--load-format dummy``, which is what makes P2 a fast falsifiable probe (does the pool
allocate, and does the attention block come out at the predicted 1792) instead of a serve that computes garbage.

Three jobs, mirroring what ``compat/qsa_kvfp8.py`` learned the hard way:

1. **Whitelist the dtype** on the AMD QSA backend, whose ``supported_kv_cache_dtypes`` is ``["auto", "bfloat16"]``
   (``amd/qsa.py:70``) -- the same reason fp8 needed this patch.
2. **Construction window.** The layer's guards compare ``cache_config.cache_dtype`` against bf16 in three places
   (``amd/qsa.py:113,190,273``); ``__init__`` runs with it reporting ``bfloat16`` -- which also keeps the *side* caches
   (indexer raw/compressed keys) bf16 as intended -- then ``kv_cache_dtype = "nvfp4"`` and
   ``kv_cache_torch_dtype = torch.uint8`` are set, because ``get_kv_cache_spec()`` (``amd/qsa.py:323-331``) reads exactly
   those, and it already derives ``kv_quant_mode`` from the dtype string.
3. **customize_spec for the packed page**: K and V become ``2 * num_kv_heads`` head slots of
   ``nvfp4_kv_cache_full_dim(head_size)`` bytes each -- 144 B per side per head at head_dim 256, i.e. 288 B/token/layer,
   against 512 at fp8 and 2048 at bf16. Without this the allocator would size an nvfp4 pool as if it were byte-wide and
   every number downstream would be quietly wrong.

Not claimed: that the AITER ROCm backend would do this for us. ``rocm_aiter_fa.py`` shares the head-slot machinery (its
comments at ``:842`` and ``:1513`` are about K/V planes and ``customize_spec``) but contains no ``nvfp4`` handling.

Off unless ``R9K_QSA_KVF4=1``. Never fatal: a vLLM that moved the model turns the patch off with a warning.
"""
from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)

_PATCHED = False


def patch() -> bool:
    """Install the nvfp4 KV allocation path. Returns False when off, already installed, or the target is absent."""
    global _PATCHED
    if os.environ.get("R9K_QSA_KVF4", "0") != "1" or _PATCHED:
        return False
    try:
        # Import order matters: touching `...amd.qsa` first deadlocks on a circular import inside the model package
        # (qsa imports model, model imports qsa), so warm the package through `model` and then take the names.
        import vllm.models.qwen4_exp.amd.model  # noqa: F401
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention as Layer
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAFlashAttentionBackend as Backend
        from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim
    except Exception as e:                                            # a vLLM that moved things: off, not fatal
        logger.warning("r9700: QSA nvfp4 KV patch not installed (%s)", e)
        return False
    from . import gate
    gate.check("qsa_kvf4")

    # 1) the dtype whitelist -- and the probe that a whitelist entry does not cover.
    # `FlashAttentionBackend.supports_kv_cache_dtype` (flash_attn.py:433-440) additionally asks
    # `flash_attn_supports_kv_cache_dtype(...)` for quantized dtypes, i.e. "can the flash-attention build read this cache".
    # For nvfp4 that says no, and for THIS backend the question is irrelevant: the class says so itself --
    # `get_supported_kernel_block_sizes` returns MultipleOf(16) because "QSA consumes manager pages directly and does not
    # use FA4 paged attention" (amd/qsa.py:75-78). The reader that has to handle the format is ours (kernels/r9k_qsa.hip),
    # which is exactly why the dummy-load guard below stays. fp8 needed none of this: the ROCm FA build already says yes
    # to fp8_e4m3, which is why the same whitelist trick sufficed there.
    if "nvfp4" not in Backend.supported_kv_cache_dtypes:
        # Only plain nvfp4: the contract module implements that format, and `nvfp4_4over6` has no encoder anywhere (see
        # r9700_vllm/utils/nvfp4.py), so whitelisting it would offer a surface nothing here can fill.
        Backend.supported_kv_cache_dtypes = list(Backend.supported_kv_cache_dtypes) + ["nvfp4"]
    orig_supports = Backend.supports_kv_cache_dtype

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype):
        if kv_cache_dtype == "nvfp4":
            return True
        return orig_supports(kv_cache_dtype)

    Backend.supports_kv_cache_dtype = supports_kv_cache_dtype

    # 2) the packed page (flashinfer.py:432-445 is the reference for this shape)
    from dataclasses import replace

    @classmethod
    def customize_spec(cls, spec):
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        hs_k = nvfp4_kv_cache_full_dim(spec.head_size)
        hs_v = nvfp4_kv_cache_full_dim(spec.head_size_v)
        if hs_k != hs_v:
            raise RuntimeError(f"r9700: nvfp4 QSA with asymmetric K/V head sizes ({hs_k} vs {hs_v}) is not supported")
        return replace(spec, num_head_slots=2 * spec.num_kv_heads,
                       state_content_bytes=hs_k * get_dtype_size(spec.dtype))

    Backend.customize_spec = customize_spec

    # 3) construction window
    orig = Layer.__init__

    def __init__(self, *args, **kwargs):
        vc = kwargs.get("vllm_config")
        cc = getattr(vc, "cache_config", None) if vc is not None else None
        asked = str(getattr(cc, "cache_dtype", "auto")) if cc is not None else "auto"
        if not asked.startswith("nvfp4"):
            return orig(self, *args, **kwargs)
        # No e2m1 writer or reader exists on this box yet, so real weights would produce a pool full of garbage that
        # still passes every boot check. Dummy load is the only honest use until P3/P4 land.
        load_format = str(getattr(getattr(vc, "load_config", None), "load_format", ""))
        if load_format != "dummy" and os.environ.get("R9K_KVF4_FORCE", "0") != "1":
            raise RuntimeError(
                "r9700: nvfp4 KV on ROCm QSA is allocation-only (gate G18): the writer "
                "(models/qwen4_exp/amd/ops/qsa_prepare.py:_to_dst_dtype) and the reader (kernels/r9k_qsa.hip) do not "
                "handle e2m1 pages yet, so a real checkpoint would serve garbage. Probe with --load-format dummy, or "
                "set R9K_KVF4_FORCE=1 if you have landed P3/P4 and know better."
            )
        prev = cc.cache_dtype
        cc.cache_dtype = "bfloat16"                                   # the guards compare against this
        try:
            orig(self, *args, **kwargs)                               # side caches bf16, impl guard passes
        finally:
            cc.cache_dtype = prev
        self.kv_cache_dtype = prev
        self.kv_cache_torch_dtype = torch.uint8                       # the packed page is bytes; the code knows the format
        impl = getattr(self, "impl", None)
        if impl is not None:
            impl.kv_cache_dtype = prev
        logger.info("r9700: QSA main KV cache as %s (%d B per side per head at head_dim %s) -- ALLOCATION ONLY",
                    prev, nvfp4_kv_cache_full_dim(self.head_dim), self.head_dim)

    Layer.__init__ = __init__
    Layer._r9k_kvf4 = True
    _PATCHED = True
    return True
