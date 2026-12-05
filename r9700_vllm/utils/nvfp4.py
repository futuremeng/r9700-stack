"""NVFP4 KV cache contract: the layout and the arithmetic, in pure torch, testable without a GPU or a kernel.

Why this file exists (gate G17 -> gate G18). The Qwen4-35B-A3B checkpoint is **QAT'd for a native NVFP4 KV cache**
(vLLM's recipe page for the repo, 2026-12-04), and our wheel already knows the *layout* -- what it does not have is an
AMD QSA reader/writer for it (`models/qwen4_exp/amd/qsa.py:70` whitelists only auto/bf16; even fp8_e4m3 needs our
`compat/qsa_kvfp8.py`). Before writing a single line of kernel, the semantics have to be pinned somewhere we can test:
this module is that place, and later the Triton writer and the `r9k_qsa.hip` reader are measured against it.

Everything here is transcribed from the pinned wheel, not invented. The three sources:

* `vllm/utils/torch_utils.py:556 nvfp4_kv_cache_full_dim(head_size) = head_size // 2 + head_size // 16`, and
  `nvfp4_split_data_scale`: each KV side is a uint8 row of ``[data | scale]``, data = head_size/2 bytes (two e2m1 codes
  per byte), scale = head_size/16 bytes, and **the scale bytes are ``torch.float8_e4m3fn``** -- not UE8M0 exponents
  (that is MXFP4/MXFP8, a different format; `mxfp4_utils.py` is the one with exponent-only scales).
* `vllm/models/deepseek_v41/common/ops/cache_utils.py:45` states the same format in words: "V4.1 NVFP4 (288 B): 512
  e2m1 values packed two per byte (**even element in the low nibble**), then 32 e4m3 scales of 16 dims each."
* `.../cache_utils.py:634-656` (`_dequantize_and_gather_k_nvfp4_kernel`) gives the exact bit-level decode, reproduced
  verbatim in `dequant_codes` below: sign in bit 3, magnitudes ``0, .5, 1, 1.5, 2, 3, 4, 6``, one e4m3 scale per 16
  values broadcast over the block.

Two things this deliberately does NOT pretend to know:

* **The quantizer's rounding/scale rule is only half-specified by the wheel.** The reader fixes the *encoding*; nothing
  in this wheel writes an NVFP4 QSA page, so the encode rule (how the block scale is chosen, and the rounding of a value
  to the nearest e2m1) is ours to choose and must be recorded as a choice: we implement NVFP4's ``scale = amax / 6``
  rounded to e4m3 (the standard ModelOpt rule, 6 being e2m1's largest finite magnitude) plus the ``nvfp4_4over6``
  variant the wheel names, and round codes to nearest with ties to even -- matching the OCP MX rule the wheel's own
  Triton MXFP4 packer uses (`mxfp4_utils.py:300-309`, which says out loud it matches "hardware/aiter MXFP4 quantizers").
  If a future upstream QSA writer picks something else, tests/test_nvfp4_kv.py is where the disagreement surfaces.
* **Whether e4m3 scales can be 0.** An e4m3 scale of 0 would make a whole 16-element block decode to 0 regardless of
  codes. Upstream's fp8 KV writer clamps its block amax (`cache_utils.py:139 fmaxf(amax, 1e-4)`), so we clamp the same
  way and keep the scale non-zero, which is also what makes a zero block encode to zero *codes* rather than garbage.

Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_nvfp4_kv.py
"""
from __future__ import annotations

import torch

# e2m1: 1 sign, 2 exponent (bias 1), 1 mantissa. Largest finite magnitude is 6; the code table the wheel decodes.
E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = 6.0
QUANT_BLOCK = 16  # dims per e4m3 block scale -- fixed by the layout (head_size/16 scale bytes)

# Same clamp upstream's KV writer uses for its block amax (cache_utils.py:139).
AMAX_CLAMP = 1e-4
# Smallest positive e4m3 value (2^-9, its smallest subnormal). A block scale that rounds below this encodes as the byte
# 0, and a 0 scale would silently zero a whole 16-element block no matter what codes it carries -- so the scale is
# clamped to this before encoding, not merely guarded after (an earlier draft guarded only the division and left the
# stored byte at 0; tests/test_nvfp4_kv.py now pins the zero-block case).
E4M3_MIN = 2.0 ** -9
# e4m3fn's largest finite magnitude. Upstream's merged NVFP4 QSA writer clamps the block scale into [2^-9, 448] before
# encoding (`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py:_store_qat_row`, merged 2026-12-04 in vllm#71659:
# `tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0)`). Without the upper clamp a block whose amax/6 exceeds 448 converts to
# e4m3 as NaN -- an entire 16-element block silently scaled by NaN. Cheap to match, so we match it.
E4M3_MAX = 448.0


def full_dim(head_size: int) -> int:
    """Bytes per KV side per token: packed e2m1 data + one e4m3 scale per 16 dims.

    Must stay equal to ``vllm.utils.torch_utils.nvfp4_kv_cache_full_dim``; the test asserts that against the wheel
    when one is importable.
    """
    assert head_size % 32 == 0, f"NVFP4 KV wants head_size a multiple of 32, got {head_size}"
    return head_size // 2 + head_size // QUANT_BLOCK


def dequant_codes(codes: torch.Tensor) -> torch.Tensor:
    """4-bit codes (uint8, low nibble first by convention) -> float32 values.

    Transcribed from `_dequantize_and_gather_k_nvfp4_kernel` (cache_utils.py:640-648): even element in the low nibble,
    sign in bit 3, magnitudes 0/.5/1/1.5/2/3/4/6.
    """
    c = codes.to(torch.int32)
    mag_code = c & 7
    e = (mag_code >> 1).to(torch.float32)
    m = (mag_code & 1).to(torch.float32)
    mag = torch.where(mag_code < 2, m * 0.5, (1.0 + m * 0.5) * torch.exp2(e - 1.0))
    return torch.where(c >= 8, -mag, mag)


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """[..., 2n] 4-bit codes -> [..., n] uint8, even index in the LOW nibble (the wheel's convention)."""
    n = codes.shape[-1]
    assert n % 2 == 0, "codes must come in pairs"
    evens = codes[..., 0::2].to(torch.uint8) & 0xF
    odds = codes[..., 1::2].to(torch.uint8) & 0xF
    return evens | (odds << 4)


def unpack_codes(data: torch.Tensor) -> torch.Tensor:
    """[..., n] uint8 -> [..., 2n] codes, low nibble first (inverse of `pack_codes`)."""
    lo = data & 0xF
    hi = data >> 4
    out = torch.stack((lo, hi), dim=-1).to(torch.uint8)
    return out.reshape(*data.shape[:-1], data.shape[-1] * 2)


def _round_to_e4m3(scale: torch.Tensor) -> torch.Tensor:
    """Round a positive float scale to e4m3 and return (encoded_uint8, decoded_float)."""
    enc = scale.to(torch.float8_e4m3fn).view(torch.uint8)
    dec = enc.view(torch.float8_e4m3fn).to(torch.float32)
    return enc, dec


def quantize(x: torch.Tensor, variant: str = "nvfp4") -> tuple[torch.Tensor, torch.Tensor]:
    """[..., d] floats -> (data uint8 [..., d/2], scales uint8 [..., d/16] holding e4m3).

    Only ``variant="nvfp4"`` is implemented: scale = amax / 6 (6 being e2m1's largest finite magnitude), clamped to
    [2^-9, 448], rounded to e4m3, with codes rounded to nearest / ties to even.

    That rule is **no longer ours to choose**: it is what upstream's merged NVFP4 QSA store kernel does
    (`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py`, merged 2026-12-04 in vllm#71659). Its e2m1 rounding is written as
    alternating midpoint comparisons (``> .25s, >= .75s, > 1.25s, >= 1.75s, > 2.5s, >= 3.5s, > 5s``) and was checked
    against `_e2m1_codes` below: they agree bit-for-bit, including which ties round up.

    ``nvfp4_4over6`` is named in the wheel's CacheDType list but **no encoder for it ships anywhere in this wheel**, and
    the choice is not free to guess: it changes which scale a block gets, so a guessed version would silently disagree
    with any future upstream writer and make our kernel look correct against our own reference only. It therefore
    raises rather than pretends (gate G18 open item: find the rule in ModelOpt/flashinfer or decide it ourselves and
    say so out loud).
    """
    if variant != "nvfp4":
        raise NotImplementedError(
            f"NVFP4 variant {variant!r} has no encoder in this stack (and none in the pinned wheel): the scale rule "
            "is a spec choice, not a detail to guess. Implement it against a source, then delete this."
        )
    assert x.dim() >= 2 and x.shape[-1] % QUANT_BLOCK == 0
    xf = x.to(torch.float32)
    lead, d = xf.shape[:-1], xf.shape[-1]
    blocks = xf.reshape(*lead, d // QUANT_BLOCK, QUANT_BLOCK)
    # A non-finite block amplitude means the block carries a NaN/Inf. Upstream's writer encodes that as the e4m3 NaN byte
    # (0x7F) with zero codes rather than letting it produce a normal scale; mirror it, so a poisoned K/V row is visibly
    # garbage instead of a plausible-looking block.
    finite = torch.isfinite(blocks.abs().amax(dim=-1))
    amax = blocks.abs().amax(dim=-1).clamp(min=AMAX_CLAMP, max=E2M1_MAX * E4M3_MAX)

    scale_f = (amax / E2M1_MAX).clamp(min=E4M3_MIN, max=E4M3_MAX)
    enc, dec = _round_to_e4m3(scale_f)
    enc = torch.where(finite, enc, torch.full_like(enc, 0x7F))

    q = torch.where(finite.unsqueeze(-1), blocks / dec.unsqueeze(-1), torch.zeros_like(blocks))
    codes = _e2m1_codes(q)
    data = pack_codes(codes.reshape(*lead, d))
    return data, enc


def _e2m1_codes(q: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest, ties-to-even onto the e2m1 grid, keeping the sign in bit 3."""
    a = q.abs()
    sign = (q < 0) & (a != 0)
    # Boundaries between consecutive magnitudes, at the midpoint; RTNE means a tie goes to the even code.
    bounds = [(0.25), 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    code = torch.zeros_like(a, dtype=torch.uint8)
    for i, b in enumerate(bounds, start=1):
        code = code + (a > b).to(torch.uint8) + ((a == b) & (code % 2 == 1)).to(torch.uint8)
    code = torch.minimum(code, torch.full_like(code, 7))
    return code | (sign.to(torch.uint8) << 3)


def dequant(data: torch.Tensor, scales: torch.Tensor, head_size: int) -> torch.Tensor:
    """(data, e4m3 scales) -> float32 [..., head_size], the exact inverse of `quantize`'s encoding step."""
    codes = unpack_codes(data)
    vals = dequant_codes(codes)
    sc = scales.view(torch.float8_e4m3fn).to(torch.float32)
    *lead, d = vals.shape
    assert d == head_size, f"expected {head_size} values, got {d}"
    blocks = vals.reshape(*lead, d // QUANT_BLOCK, QUANT_BLOCK)
    return (blocks * sc.unsqueeze(-1)).reshape(*lead, d)


def bytes_per_token(head_size: int, num_kv_heads: int, k_and_v: bool = True) -> int:
    """Bytes a single token costs in the main KV cache, for capacity arithmetic worth pinning."""
    return full_dim(head_size) * num_kv_heads * (2 if k_and_v else 1)
