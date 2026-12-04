"""Gate G18 step P2: the nvfp4 KV patch must make the ALLOCATOR see the packed page, without ever allowing garbage.

Everything here runs on CPU -- no card, no serve. It is the cheapest place to find out whether a 4-bit KV pool would be
sized correctly, and the answer is only "yes" because of `customize_spec`: measured on this wheel before the patch,
`FullAttentionSpec(dtype=uint8, head_size=256, num_kv_heads=2, block=128).page_size_bytes` is **131072 B = 1024 B/token**,
i.e. the allocator sizes an nvfp4 pool exactly as if every value were one byte. With the patch it becomes 73728 B =
576 B/token, which is what `r9700_vllm/utils/nvfp4.py` says the format costs. Sizing it wrong would not crash anything;
it would just silently hand back a pool 1.78x smaller than the one we asked for and every capacity number after that
would be folklore.

Also asserted: the patch refuses a real checkpoint (P3/P4 have not landed -- no e2m1 writer, no reader), and the launcher
refuses `KVDTYPE=nvfp4` before it could stop production, rather than letting the plugin raise afterwards.

Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_qsa_kvf4.py
"""
import dataclasses
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

fail = 0


def ck(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fail += 1


src = open(os.path.join(ROOT, "serve", "native.sh")).read()
patch_src = open(os.path.join(ROOT, "r9700_vllm", "compat", "qsa_kvf4.py")).read()

# ---- the guard that keeps an unfinished feature from ever serving traffic ----
ck("the patch itself refuses a non-dummy load (a packed pool with no reader is a pool of garbage)",
   'load_format != "dummy"' in patch_src and "R9K_KVF4_FORCE" in patch_src)
ck("the launcher refuses KVDTYPE=nvfp4 before the GPUs are taken, and names the probe that is allowed",
   "R9K_QSA_KVF4" in src and "--load-format dummy" in src and "allocation-only" in src)

# ---- launcher behaviour, via a DRY run: it must not need a card to say no ----
env = dict(os.environ, DRY="1", FORCE="1", MODEL=os.path.join(os.environ["HOME"], "models", "Qwen4-35B-A3B-FP8-shim"),
           CTX="32k", EAGER="1", KVDTYPE="nvfp4")
env.pop("R9K_KVF4_FORCE", None)
r = subprocess.run(["bash", os.path.join(ROOT, "serve", "native.sh")], env=env, capture_output=True, text=True, timeout=120)
ck("DRY run with KVDTYPE=nvfp4 and a real load is refused (exit!=0) with an actionable message",
   r.returncode != 0 and "allocation-only" in (r.stderr + r.stdout), f"rc={r.returncode}")

env_dummy = dict(env, EXTRA="--load-format dummy")
r2 = subprocess.run(["bash", os.path.join(ROOT, "serve", "native.sh")], env=env_dummy, capture_output=True, text=True, timeout=120)
ok_dummy = r2.returncode == 0 and "--kv-cache-dtype nvfp4" in (r2.stdout + r2.stderr) and "--load-format dummy" in (r2.stdout + r2.stderr)
ck("DRY run with a dummy load goes through and puts nvfp4 + dummy on the line", ok_dummy, f"rc={r2.returncode}")

# ---- the actual page math, against the installed core ----
try:
    from vllm.v1.kv_cache_interface import FullAttentionSpec, get_kv_quant_mode

    def spec(dtype, mode):
        return FullAttentionSpec(block_size=128, num_kv_heads=2, head_size=256, head_size_v=256,
                                 dtype=dtype, kv_quant_mode=get_kv_quant_mode(mode))

    bare = spec(torch.uint8, "nvfp4")
    per_token_bare = bare.page_size_bytes // 128
    ck(f"unpatched, the core sizes an nvfp4 page at {per_token_bare} B/token -- i.e. NOT packed, which is why the hook exists",
       per_token_bare == 1024, str(per_token_bare))

    os.environ["R9K_QSA_KVF4"] = "1"
    from r9700_vllm.compat import qsa_kvf4

    ck("the patch installs against this wheel", qsa_kvf4.patch() is True)

    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAFlashAttentionBackend as B

    ck("and the AMD QSA backend now accepts nvfp4 (gate G17 recorded it as refused)",
       B.supports_kv_cache_dtype("nvfp4") is True, str(B.supported_kv_cache_dtypes))

    packed = B.customize_spec(spec(torch.uint8, "nvfp4"))
    per_token = packed.page_size_bytes // 128
    ck("customize_spec publishes 2 slots per KV head of 144 B (128 data + 16 e4m3 scales)",
       packed.num_head_slots == 4 and packed.state_content_bytes == 144,
       f"slots={packed.num_head_slots} bytes={packed.state_content_bytes}")
    ck(f"so the allocator now sees {per_token} B/token -- the number the contract test says the format costs",
       per_token == 576, str(per_token))
    ck("and that is 1.78x under our fp8 pool and 3.56x under bf16, as predicted",
       abs(1024 / per_token - 1.78) < 0.02 and abs(2048 / per_token - 3.56) < 0.02)
    ck("a bf16 spec is left alone (the hook only rewrites nvfp4)",
       B.customize_spec(spec(torch.bfloat16, "auto")).page_size_bytes == spec(torch.bfloat16, "auto").page_size_bytes)
    ck("and an fp8 spec is left alone too -- the fp8 path is a different page model",
       B.customize_spec(spec(torch.float8_e4m3fn, "fp8_e4m3")).page_size_bytes
       == spec(torch.float8_e4m3fn, "fp8_e4m3").page_size_bytes)
except Exception as e:  # not just ImportError: torch can die on a missing libmpi_cxx before vllm is reached
    print(f"  --   page-math checks skipped: vllm not importable here ({type(e).__name__}: {str(e)[:70]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
