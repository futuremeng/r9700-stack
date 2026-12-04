"""Gate G17: what KV cache precisions this engine will actually accept for Qwen4-35B-A3B on ROCm, and the claim
that the checkpoint was TRAINED for one we cannot use.

Verified on 2026-12-04 and worth pinning, because it changes what is worth building:

* vLLM's recipe page for `Qwen/Qwen4-35B-A3B` says the model is "trained with quantization-aware training for a native
  NVFP4 KV cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16 K/V; the QSA indexer cache uses FP8". So a
  4-bit KV cache is *nearer* this model's training distribution than the fp8 we run -- quality is not the argument
  against it.
* The pinned wheel's AMD QSA backend whitelists only `auto`/`bfloat16`. `nvfp4`, `nvfp4_4over6`, `mxfp4` AND
  `fp8_e4m3` are all refused. Production runs fp8 only because `r9700_vllm/compat/qsa_kvfp8.py` reports `bfloat16` past
  the guards and then swaps the dtype. Upstream's own `amd` recipe column passes no `--kv-cache-dtype` at all.

So this test is a drift guard in both directions: if a future wheel starts accepting nvfp4 (or fp8 natively), the
notes and the launcher comment are stale and this test fails on purpose, saying so. A skipped guard is honest; a faked
one is what got us the fp8 mess in the first place.

No GPU needed. The vllm half is skipped -- not faked -- when the wheel cannot be imported (on this box torch can die on
a missing libmpi_cxx before vllm is reached; set LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu).

Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_kv_dtype_support.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

fail = 0


def ck(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fail += 1


src = open(os.path.join(ROOT, "serve", "native.sh")).read()
notes = open(os.path.join(ROOT, "notes", "qwen4-35b-a3b.md")).read()

# ---- what the launcher promises today ----
ck("the family default KV dtype is still fp8_e4m3 behind R9K_QSA_KVF8",
   ": ${R9K_QSA_KVF8:=1}" in src and ": ${KVDTYPE:=fp8_e4m3}" in src)
ck("the launcher never DEFAULTS to an nvfp4 KV dtype (it is reachable only by an explicit KVDTYPE=)",
   "KVDTYPE:=nvfp4" not in src and '"--kv-cache-dtype" "nvfp4"' not in src)
ck("nvfp4 is reachable but guarded: the launcher refuses it unless the load is dummy (allocation-only, gate G18)",
   "R9K_QSA_KVF4" in src and "allocation-only" in src and "--load-format dummy" in src)
ck("and the compat patch that makes nvfp4 possible is opt-in and refuses a real checkpoint",
   'os.environ.get("R9K_QSA_KVF4", "0") != "1"' in open(os.path.join(ROOT, "r9700_vllm", "compat", "qsa_kvf4.py")).read())
ck("the launcher says out loud that the model is QAT'd for NVFP4 KV and this wheel refuses it",
   "QAT" in src and "nvfp4" in src and "R9K_QSA_KVF8" in src)

# ---- the recorded claim, pinned by its own words ----
ck("gate G17 records the trained-for precision",
   "G17" in notes and "quantization-aware training for a native NVFP4 KV cache" in notes)
ck("gate G17 keeps the correction of the quality prior on the record",
   "kernels, not quality" in notes or "kernels, not accuracy" in notes)

# ---- the drift guard: what the installed wheel really accepts ----
try:
    import vllm.models.qwen4_exp.amd.model  # noqa: F401  (importing qsa first hits a circular import)
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAFlashAttentionBackend as B

    ck(f"this wheel's AMD QSA whitelist is still exactly auto/bfloat16: {B.supported_kv_cache_dtypes}",
       list(B.supported_kv_cache_dtypes) == ["auto", "bfloat16"],
       "changed upstream: re-read notes/qwen4-35b-a3b.md gate G17 and the launcher's KV comment")
    for d in ("nvfp4", "nvfp4_4over6", "mxfp4"):
        ck(f"4-bit KV dtype {d} is refused by this wheel (so 4-bit KV here is kernel work, not a flag)",
           B.supports_kv_cache_dtype(d) is False)
    ck("fp8_e4m3 is NOT natively supported either -- production fp8 depends on our R9K_QSA_KVF8 patch",
       B.supports_kv_cache_dtype("fp8_e4m3") is False,
       "the wheel gained native fp8: our compat patch may be redundant, and notes/kv-fp8-qsa.md needs re-reading")
    patch = open(os.path.join(ROOT, "r9700_vllm", "compat", "qsa_kvfp8.py")).read()
    ck("and that patch is still there, still keyed to the same guard strings",
       "R9K_QSA_KVF8" in patch and "bfloat16" in patch)
except Exception as e:  # not just ImportError: torch can fail on a missing libmpi_cxx first
    print(f"  --   wheel drift guard skipped: vllm not importable here ({type(e).__name__}: {str(e)[:70]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
