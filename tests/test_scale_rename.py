#!/usr/bin/env python3
"""tests/test_scale_rename.py - the scale-name rewrite gets asked, not assumed.

`*.weight_scale_inv -> *.weight_scale` used to fire on every Qwen4Exp checkpoint. That is right for the
tcclaviger Flash-Next packs (compressed-tensors layers, parameter named `weight_scale`) and wrong for a pack
quantized by vLLM's own fp8 method, whose FusedMoE parameters are named `w13_weight_scale_inv` /
`w2_weight_scale_inv` -- i.e. exactly what the checkpoint already carries. The unconditional rename is what
killed the Qwen4-35B-A3B-FP8 real load on the box on 2026-12-04, four workers deep, after the pack had been
read off disk (notes/qwen4-35b-a3b.md, gate G2):

    AttributeError: Layer language_model.model.layers.0.mlp.experts has no parameter 'w13_weight_scale'
      for checkpoint weight 'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_scale'

The second half of this test is the drift guard: the native-fp8 name list lives in r9700_vllm/utils/scales.py,
and if a future engine registers another name that resolves to Fp8Config, the list must learn it -- here that
is checked against the wheel when one is importable, and skipped (not faked) when there is none.

No GPU, no vllm needed for the policy itself: the module is loaded by path, stdlib only.

Run: ./.venv/bin/python3 tests/test_scale_rename.py     (or any python3)
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

_spec = importlib.util.spec_from_file_location("r9k_scales", os.path.join(ROOT, "r9700_vllm", "utils", "scales.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

fail = 0


def ck(name, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print(("  ok   " + name) if cond else ("  FAIL " + name + ("" if not detail else f"  {detail}")))


# ---- the rename itself: one leaf, one suffix, nothing else ----
ck("a DeepSeek-style block scale leaf is renamed",
   S.rename_scale("model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv")
   == "model.layers.0.mlp.experts.3.gate_proj.weight_scale")
ck("an already-CT name is left alone",
   S.rename_scale("model.layers.0.mlp.experts.3.gate_proj.weight_scale")
   == "model.layers.0.mlp.experts.3.gate_proj.weight_scale")
ck("the weight is never touched",
   S.rename_scale("model.layers.0.mlp.experts.3.gate_proj.weight") == "model.layers.0.mlp.experts.3.gate_proj.weight")
ck("a `_inv` that is not on a weight_scale leaf stays put",
   S.rename_scale("model.layers.0.attn.indexer.inv_freq") == "model.layers.0.attn.indexer.inv_freq")
ck("and a name ending in `.weight_scale_inv` mid-string is not rewritten twice",
   S.rename_scale("a.b.weight_scale_inv.weight_scale_inv") == "a.b.weight_scale_inv.weight_scale")

# ---- the policy: which checkpoints get the rewrite ----
for q in ("fp8", "deepseek_v4_fp8"):
    ck(f"native fp8 method {q!r}: rewrite OFF (the checkpoint already names the parameter)",
       S.want_scale_rename(q) is False)
for q in ("compressed-tensors", "gptq", "modelopt_mixed", "exl3", "quark", "bitsandbytes"):
    ck(f"quant {q!r}: rewrite ON (the tcclaviger case, unchanged)", S.want_scale_rename(q) is True)
ck("no quant resolved: unchanged historical behaviour (ON, and a no-op on such packs)",
   S.want_scale_rename(None) is True)
ck("R9K_SCALE_RENAME=0 forces OFF even for a CT pack (a gate arm needs to be able to do this)",
   S.want_scale_rename("compressed-tensors", "0") is False)
ck("R9K_SCALE_RENAME=1 forces ON even for a native fp8 pack (the other arm)",
   S.want_scale_rename("fp8", "1") is True)
ck("an empty override means no opinion, not 'off'", S.want_scale_rename("fp8", "") is False
   and S.want_scale_rename("gptq", "") is True)
ck("a garbage override is ignored rather than treated as a 0",
   S.want_scale_rename("fp8", "maybe") is False and S.want_scale_rename("gptq", "maybe") is True)

# ---- the second rewrite that has to be asked: the MTP experts' fp8 -> MXFP4 pack-up ----
# Same trap, other pass: the plugin re-quants the draft's experts to MXFP4 (parameters `*_weight_packed`) because
# the tcclaviger pack's 640-wide experts cannot shard by 128 at TP2. A stock-fp8 pack's FusedMoE has
# `w2_weight_scale_inv`, so packed MXFP4 is a load failure, not a variant.
for q in ("fp8", "deepseek_v4_fp8"):
    ck(f"native fp8 method {q!r}: MTP MXFP4 pack-up OFF (the draft MoE would be handed *_weight_packed it lacks)",
       S.want_mtp_mxfp4(q) is False)
for q in ("compressed-tensors", "gptq", "modelopt_mixed"):
    ck(f"quant {q!r}: MTP MXFP4 pack-up ON (the reason it exists, unchanged)", S.want_mtp_mxfp4(q) is True)
ck("R9K_MTP_MLP=mxfp4 still forces it ON even for a native-fp8 pack (an arm a gate may want to run)",
   S.want_mtp_mxfp4("fp8", "mxfp4") is True)
ck("R9K_MTP_MLP=off|stock|none forces it OFF for a CT pack too", all(
    S.want_mtp_mxfp4("compressed-tensors", v) is False for v in ("off", "stock", "none")))
ck("unset R9K_MTP_MLP is what makes the predicate speak",
   S.want_mtp_mxfp4("fp8", "") is False and S.want_mtp_mxfp4("compressed-tensors", "") is True)
_mx_src = open(os.path.join(ROOT, "r9700_vllm", "models", "qwen4_exp.py")).read()
ck("the model file passes the RAW R9K_MTP_MLP env -- the old `get(..., \"mxfp4\")` default would silence the predicate",
   'os.environ.get("R9K_MTP_MLP", "")' in _mx_src and 'get("R9K_MTP_MLP", "mxfp4")' not in _mx_src)

# ---- the drift guard: the native list must still be what the installed wheel says ----
try:
    from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS, get_quantization_config
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    native = []
    for n in QUANTIZATION_METHODS:
        try:
            cls = get_quantization_config(n)
        except Exception:
            continue
        if isinstance(cls, type) and issubclass(cls, Fp8Config):
            native.append(n)
    ck(f"this wheel's Fp8Config names {sorted(native)} are all in r9700_vllm/utils/scales.py's NATIVE_FP8",
       set(native) <= set(S.NATIVE_FP8), f"list is {S.NATIVE_FP8}")
except Exception as e:
    # not just ImportError: on this box torch can die on a missing libmpi_cxx before vllm is ever reached,
    # which is an environment gap, not a policy failure
    print(f"  --   wheel drift guard skipped: vllm not importable here ({type(e).__name__}: {str(e)[:60]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
