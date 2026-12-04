"""Gate G18 step 1: the NVFP4 KV contract must be exact, because a kernel will later be judged against it.

What is asserted, and why each one:

1. The e2m1 code table, all 16 codes, equals what the pinned wheel's Triton NVFP4 KV reader decodes
   (`vllm/models/deepseek_v41/common/ops/cache_utils.py:640-648`). Checked against an **independent transcription** of
   those lines, written here rather than imported, so a transcription slip in `r9700_vllm/utils/nvfp4.py` fails.
2. Packing convention: **even index in the LOW nibble** -- the wheel says it twice (`cache_utils.py:45` and the reader's
   `tl.interleave((packed & 0xF), (packed >> 4))`). Getting this backwards corrupts every value and is invisible to any
   test that only round-trips through its own packer, hence a hard-coded byte expectation.
3. Page arithmetic: `full_dim(256) == 144` (128 data + 16 e4m3 scales), and per token per layer 576 B for 2 KV heads --
   which is 3.56x under bf16 and 1.78x under our fp8. The recipe page's "about 3.6x smaller than BF16 K/V" is thereby
   tied to our own numbers, and the capacity claim for this box is no longer folklore.
4. Encode/decode closure: every decoded value is one of the 8 magnitudes times the stored scale, and the error against
   the original sits inside measured bounds when normalised by the block amax (rms ~0.047, max ~0.175 on gaussian
   data -- this is what 4-bit costs, stated as a number instead of an opinion).
5. The scale trap: an all-zero block must still store a **non-zero** e4m3 scale (a 0 scale zeroes 16 values regardless
   of codes) and decode to 0; and values above 6x the block scale saturate at 6x -- the e4m3 scale ceiling of 448 caps
   one element at 2688.
6. `nvfp4_4over6` raises: the wheel names the dtype but ships no encoder, and the scale rule is a spec choice. A guessed
   encoder would only ever agree with itself.
7. Drift guards against the installed wheel, skipped (not faked) when vllm is unimportable: the layout helper's value,
   the presence of the NVFP4 KV reader we transcribed, and the fact that the **AMD QSA backend still refuses nvfp4** --
   which is what makes this a kernel project rather than a flag.

No GPU. Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_nvfp4_kv.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from r9700_vllm.utils import nvfp4 as N  # noqa: E402

fail = 0


def ck(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fail += 1


# ---- 1) code table, against an independent transcription of the wheel's reader ----
# vllm/models/deepseek_v41/common/ops/cache_utils.py:640-648, line by line.
def wheel_decode(code):
    mag_code = code & 7
    e = (mag_code >> 1) & 0xFFFFFFFF
    m = mag_code & 1
    if mag_code < 2:
        mag = m * 0.5
    else:
        mag = (1.0 + m * 0.5) * (2.0 ** (e - 1.0))
    return -mag if code >= 8 else mag


want = [wheel_decode(c) for c in range(16)]
got = [N.dequant_codes(torch.tensor([c])).item() for c in range(16)]
ck("e2m1 code table matches the wheel reader for all 16 codes", got == want, f"{got} != {want}")
ck("e2m1 magnitudes are 0,.5,1,1.5,2,3,4,6", [N.dequant_codes(torch.tensor([i])).item() for i in range(8)]
   == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

# ---- 2) nibble order, pinned as literal bytes ----
packed = N.pack_codes(torch.tensor([[1, 2, 0, 15]], dtype=torch.uint8))
ck("even index goes to the LOW nibble (wheel: 'even element in the low nibble')",
   packed[0].tolist() == [0x21, 0xF0], f"{packed[0].tolist()} != [0x21, 0xf0]")
ck("pack/unpack round-trips codes", torch.equal(N.unpack_codes(packed), torch.tensor([[1, 2, 0, 15]], dtype=torch.uint8)))

# ---- 3) page arithmetic, tied to the capacity claim we quote ----
ck("full_dim(256) == 128 data + 16 e4m3 scales == 144", N.full_dim(256) == 144, str(N.full_dim(256)))
b = N.bytes_per_token(256, 2)
ck("one token of QSA KV (10 layers, 2 heads, head_dim 256) costs 576 B/layer", b == 576, str(b))
ck("that is ~3.6x under bf16, the recipe page's number", 3.5 < 2048 / b < 3.7, f"{2048 / b:.2f}")
ck("and ~1.8x under the fp8 we run today", 1.7 < 1024 / b < 1.9, f"{1024 / b:.2f}")

# ---- 4) closure and measured error ----
torch.manual_seed(0)
x = torch.randn(512, 256)
data, sc = N.quantize(x)
y = N.dequant(data, sc, 256)
ck("encoded shapes are the layout: (rows, d/2) data and (rows, d/16) e4m3 scales",
   data.shape == (512, 128) and sc.shape == (512, 16), f"{tuple(data.shape)} {tuple(sc.shape)}")

scales = sc.view(torch.float8_e4m3fn).to(torch.float32)
ratio = (y.reshape(512, 16, 16) / scales.unsqueeze(-1).repeat_interleave(16, dim=-1)).abs().unique()
ck("every decoded value is one of the 8 e2m1 magnitudes times its stored scale",
   all(any(abs(r - m) < 1e-6 for m in N.E2M1_MAG) for r in ratio.tolist() if r > 0),
   f"{sorted(ratio.tolist())[:8]}")

bmax = x.reshape(512, 16, 16).abs().amax(-1).repeat_interleave(16, dim=-1)
rel = ((y - x).abs() / bmax)
rms, mx = rel.pow(2).mean().sqrt().item(), rel.max().item()
ck(f"error normalised by block amax stays inside measured bounds (rms {rms:.4f} <= 0.06, max {mx:.4f} <= 0.20)",
   rms <= 0.06 and mx <= 0.20, f"rms={rms:.4f} max={mx:.4f}")

# ---- 5) the scale traps ----
zdata, zsc = N.quantize(torch.zeros(1, 256))
zdec = zsc.view(torch.float8_e4m3fn).to(torch.float32)
ck("an all-zero block stores a NON-ZERO scale (a 0 scale would silently zero 16 values)",
   bool((zdec > 0).all()), f"scale bytes decoded to {zdec[0, :3].tolist()}")
ck("and decodes to zero", torch.equal(N.dequant(zdata, zsc, 256), torch.zeros(1, 256)))

big, bsc = N.quantize(torch.full((1, 256), 3000.0))
top = N.dequant(big, bsc, 256)[0, 0].item()
ck("values above 6x the block scale saturate at 6x (e4m3 scale ceiling 448 -> element cap 2688)",
   top == 2688.0, str(top))

# ---- 6) the variant we refuse to guess ----
try:
    N.quantize(x, "nvfp4_4over6")
    ck("nvfp4_4over6 raises instead of guessing the scale rule", False, "it returned a result")
except NotImplementedError:
    ck("nvfp4_4over6 raises instead of guessing the scale rule", True)

# ---- 7) drift guards against the installed wheel ----
try:
    from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

    hs = 256
    ck(f"wheel's nvfp4_kv_cache_full_dim({hs}) agrees with ours ({N.full_dim(hs)})",
       nvfp4_kv_cache_full_dim(hs) == N.full_dim(hs), str(nvfp4_kv_cache_full_dim(hs)))
    ck("and for 128 too (the GDN side dims use other paths, but the helper is generic)",
       nvfp4_kv_cache_full_dim(128) == N.full_dim(128))
    import vllm.models.deepseek_v41.common.ops.cache_utils as cu

    ck("the Triton NVFP4 KV reader we transcribed still exists in this wheel",
       hasattr(cu, "_dequantize_and_gather_k_nvfp4_kernel"))
    import vllm.models.qwen4_exp.amd.model  # noqa: F401  (import order: qsa alone hits a circular import)
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAFlashAttentionBackend as B

    ck("AMD QSA still refuses nvfp4 -- G18 is a kernel project, not a flag to set",
       B.supports_kv_cache_dtype("nvfp4") is False,
       "the wheel gained native support: re-read notes/qwen4-35b-a3b.md G17/G18 before writing kernels")
except Exception as e:  # not just ImportError: torch can die on a missing libmpi_cxx first
    print(f"  --   wheel drift guards skipped: vllm not importable here ({type(e).__name__}: {str(e)[:70]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
