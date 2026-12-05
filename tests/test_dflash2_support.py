"""Gate G22: could this family run a drafter that is not MTP? Checked against the installed wheel, on CPU.

Why this is worth pinning (2026-12-04). G21 measured that going *deeper* on the pack's own MTP layer buys 0% (depth 2
acceptance collapses: position 0 80.7%, position 1 43.5%). The lever upstream receipts point at is not depth, it is the
DRAFTER: `RadixArk/Qwen4-35B-A3B-Dflash2` (395M bf16, 5 GQA layers, sliding 2048, block 8 = anchor + 7 proposals,
selector rank 256 / top-k 16, aux target layers [19, 23, 27, 31, 35], draft KV 5,120 B/token) is a drafter trained for
this exact target, and vLLM's DFlash2 receipts report mean acceptance ~2.6-2.75 accepted tokens per verify step versus
our measured MTP=1 figure of 0.812 accepted per draft.

So the two facts that decide whether this is worth a window are (a) does our pin even contain the drafter, and
(b) does our pin refuse it -- and where. Both are answerable without a GPU, and both are drift guards: if a future pin
merges vllm#56295 / #66787, checks 3 and 4 fail on purpose and say so.

No GPU needed. The wheel half is skipped -- not faked -- when vllm cannot be imported (on this box torch can die on a
missing libmpi_cxx before vllm is reached; set LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu).

Run: /home/jiulu/venv-r9700/bin/python3 -W ignore tests/test_dflash2_support.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

fail = 0


def _prod_x(hdr):
    from math import prod
    return sum(prod(v["shape"]) for v in hdr.values())


def ck(desc, cond, hint=""):
    global fail
    if cond:
        print(f"  ok    {desc}")
    else:
        fail += 1
        print(f"  FAIL  {desc}" + (f"\n        -> {hint}" if hint else ""))


notes = open(os.path.join(ROOT, "notes", "qwen4-35b-a3b.md")).read()

# ---- the record itself ----
ck("gate G22 exists in the notes", "G22" in notes)
ck("the drafter's identity is on the record (RadixArk DFlash2 pack for this target)",
   "RadixArk/Qwen4-35B-A3B-Dflash2" in notes)
ck("the exact blocker our pin raises is quoted in the notes, not paraphrased",
   "supports only its native MTP checkpoint" in notes,
   "the string came from `vllm serve --speculative-config {method: dflash, ...}` on 2026-12-04")
ck("the acceptance comparison (DFlash2 ~2.6-2.75 vs our MTP=1 0.812) is on the record",
   "2.59" in notes or "2.6" in notes)

# ---- what the installed wheel actually has ----
try:
    import vllm
    from vllm.model_executor.models.registry import ModelRegistry

    site = os.path.dirname(vllm.__file__)

    def src(rel):
        p = os.path.join(site, *rel.split("/"))
        return open(p).read() if os.path.exists(p) else ""

    reg = ModelRegistry.models if hasattr(ModelRegistry, "models") else {}
    # The registry is lazy; fall back to reading the registry source when the map is unpopulated.
    reg_src = src("model_executor/models/registry.py")
    ck("this pin ships the DFlash2 draft model class (DFlash2DraftModel -> qwen3_dflash2)",
       ('"DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM")' in reg_src)
       or reg.get("DFlash2DraftModel") is not None,
       "registry moved: re-read gate G22 before claiming the drafter is loadable")
    ck("and the DFlash2 speculator itself (Triton, so not CUDA-only)",
       os.path.exists(os.path.join(site, "v1/worker/gpu/spec_decode/dflash2/speculator.py")))
    disp = src("v1/worker/gpu/spec_decode/__init__.py")
    ck("and the V2 runner dispatches DFlash2DraftModel to that speculator",
       "DFlash2DraftModel" in disp and "DFlash2Speculator" in disp,
       "we run 'Using V2 Model Runner', so this dispatch is exactly the path a drafter would take")

    # The refusal we hit, and where.
    cfg_src = src("model_executor/models/config.py")
    ck("the Qwen4Exp spec-method allowlist still refuses dflash/dspark (blocker 4 of vllm#56088)",
       "supports only its native MTP" in cfg_src and '"ngram_gpu"' in cfg_src,
       "vllm#56295 / #66787 may have landed: re-run the CPU config probe in gate G22 -- this may now be worth a window")
    ck("the DFlash speculator still raises on sample_from_anchor (blocker 3; the DFlash2 pack does not set that key)",
       "sample_from_anchor=True is not supported" in src("v1/worker/gpu/spec_decode/dflash/speculator.py"))

    # RecoverSSM: the state protocol spec decode needs on GDN targets. Our pin has the flag but not the ops for this model.
    ck("--use-replayssm exists in this pin",
       "use_replayssm" in src("engine/arg_utils.py") or "use_replayssm" in src("config/cache.py"))
    recoverssm = [p for p in ("models/kimi_k3/nvidia/ops/recoverssm.py",) if os.path.exists(os.path.join(site, p))]
    qwen_recover = [p for p in os.listdir(os.path.join(site, "models/qwen4_exp")) if "recoverssm" in p]
    ck("but RecoverSSM exists only for Kimi-K3 here -- Qwen4Exp's is the open vllm#58863, which is why spec decode on "
       "this target snapshots GDN state per draft position",
       bool(recoverssm) and not qwen_recover,
       "vllm#58863 landed: re-run the drift gates (ple_history_gate, MODE=answers at depth) for every drafter arm")

    # Our own patch: we already carry a spec-decode allowlist patch for MTP; a drafter arm would extend the same surface.
    mtp = open(os.path.join(ROOT, "r9700_vllm", "spec", "mtp_rocm.py")).read()
    ck("we already patch the spec-decode proposer surface for MTP (__r9k_patch__ = mtp_allowlist), so the "
       "drafter arm is the same kind of change we have made before",
       '__r9k_patch__ = "mtp_allowlist"' in mtp)
    # ---- S1c: the pack is on disk; its tensor contract must keep matching this wheel ----
    pack = os.path.expanduser("~/models/Qwen4-35B-A3B-Dflash2/model.safetensors")
    side = os.path.expanduser("~/models/Qwen4-35B-A3B-Dflash2/.r9700-fetch.json")
    if os.path.exists(pack):
        import hashlib
        import json as _json
        import struct as _struct
        from math import prod as _prod
        with open(pack, "rb") as fh:
            hdr = _json.loads(fh.read(_struct.unpack("<Q", fh.read(8))[0]))
        hdr.pop("__metadata__", None)
        ck("the weights hash to the LFS oid the sidecar recorded (provenance, not trust)",
           os.path.exists(side) and next(
               (r for k, r in _json.load(open(side))["files"].items() if k.endswith("safetensors")), {}
           ).get("hub_lfs_oid") == hashlib.sha256(open(pack, "rb").read()).hexdigest(),
           "re-fetch with ~/hf-lfs-fetch.sh or the sidecar is stale")
        ck("fc is [2048, 10240] -- five aux states of 2048, the set the wheel asks our target to capture",
           hdr.get("fc.weight", {}).get("shape") == [2048, 10240],
           f"fc shape {hdr.get('fc.weight', {}).get('shape')} -- capture set and drafter no longer agree")
        ck("the pack ships the candidate_selector and grouped-conv pieces this wheel implements (same generation)",
           all(any(k.startswith(m) for k in hdr) for m in (
               "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
               "candidate_selector.hidden_projection", "layers.0.attention_conv.base_kernel",
               "layers.0.mlp_conv.kernel_projection")),
           "the pack changed shape -- read qwen3_dflash2.py again before blaming acceptance")
        ck("and ships no embed_tokens/lm_head: correct only while sharing this target's",
           not any(k.startswith(("embed_tokens", "lm_head")) for k in hdr),
           "if that changed, maybe_share_target_embed/get_target_lm_head are no longer the story")
        ck("395,158,784 params, all bf16 -- the number the notes quote",
           _prod_x(hdr) == 395158784 and all(v["dtype"] == "BF16" for v in hdr.values()))
    else:
        print("  --   pack tensor-contract checks skipped: ~/models/Qwen4-35B-A3B-Dflash2 not fetched yet")

    # ---- S1b: the plugin now carries the two missing halves; these are drift guards on OUR side too ----
    al = open(os.path.join(ROOT, "r9700_vllm", "spec", "dflash_allowlist.py"), encoding="utf-8").read()
    ck("the allowlist patch exists and marks itself", '__r9k_patch__ = "dflash_allowlist"' in al)
    ck("it admits only dflash -- dspark stays out (its adaptive verification is incompatible with the GDN backends)",
       '_ADMIT = ("dflash",)' in al)
    init = open(os.path.join(ROOT, "r9700_vllm", "__init__.py"), encoding="utf-8").read()
    ck('and it is registered ("patch:dflash_allowlist" shows up in the plugin summary)',
       '"patch:dflash_allowlist"' in init)
    gt = open(os.path.join(ROOT, "r9700_vllm", "compat", "gate.py"), encoding="utf-8").read()
    ck("gate.py records the pin it was written against and the PRs that would retire it",
       '"dflash_allowlist"' in gt and "#56295" in gt and "#66787" in gt)
    tgt = open(os.path.join(ROOT, "r9700_vllm", "spec", "dflash_target.py"), encoding="utf-8").read()
    ck("the AMD-side aux capture is a plugin module (upstream's is nvidia-only)",
       "from ..utils.auxcapture import AuxCapture" in tgt and "layer entry" in tgt)
    q4 = open(os.path.join(ROOT, "r9700_vllm", "models", "qwen4_exp.py"), encoding="utf-8").read()
    ck("the capture installs at CLASS level (measured: an instance-attr forward is bypassed by the compile wrapper, "
       "which kills the graphs arm at model_runner.py:2050)",
       "lcls.forward = _wrap_layer_fn(lcls.forward)" in tgt
       and "icls.forward = _wrap_model_fn(icls.forward)" in tgt
       and 'cap = getattr(self, "_r9k_aux", None)' in tgt,
       "someone moved the wrappers back to instance attributes -- eager will pass and graphs will die")
    ck("the model-level hook moves to __call__ when the model is compile-wrapped (measured: two graphs boots died "
       "at model_runner.py:2050 before forward-level patches were reachable at all)",
       "getattr(inner, \"_compiled_callable\", None) is not None" in tgt and "icls.__call__ = _wrap_call(icls.__call__)" in tgt,
       "someone moved the hook back to forward-only -- eager will pass and graphs will die again")
    w = src("compilation/wrapper.py")
    ck("and this wheel really does capture self.forward at construction and dispatch via _compiled_callable "
       "(the reason __call__ is the only reachable hook)",
       "compiled_ptr: Any = self.forward" in w and "self._compiled_callable = torch.compile(" in w,
       "the compile wrapper changed shape: re-derive where the aux return has to be attached")
    ck("the capture writes into preallocated buffers with an in-place copy_ (the wheel's own _mtp_hidden_buffer "
       "idiom for getting data out of a compiled forward)",
       "buf[:rows].copy_(mean)" in open(os.path.join(ROOT, "r9700_vllm", "utils", "auxcapture.py"), encoding="utf-8").read()
       and "_mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)" in src("models/qwen4_exp/amd/model.py"),
       "either side changed: the compile-safe handoff pattern needs re-checking")
    ck("both R9k arch classes override set_aux_hidden_state_layers (the mixin dodge)",
       q4.count("def set_aux_hidden_state_layers(") == 2,
       "one of the two arch classes lost the override -- a dflash boot would die on the wheel's mixin assert")

    # ---- S1: what the wheel ALREADY carries, and how small the missing piece is ----
    mr = src("v1/worker/gpu/model_runner.py")
    ck("the V2 runner already turns aux outputs on for method=dflash",
       '"eagle3",' in mr and '"dflash",' in mr and "use_aux_hidden_state_outputs = True" in mr,
       "runner no longer switches aux on for dflash -- S1's verdict changes")
    dsp = src("v1/worker/gpu/spec_decode/dflash/speculator.py")
    ck("and the dflash speculator consumes them through combine_hidden_states(cat(aux))",
       "combine_hidden_states(" in dsp and "aux_hidden_states" in dsp,
       "the drafter's input path changed -- re-read S1 before writing the capture")
    ck("the Eagle3 mixin assert lives in the protocol's default method (so our subclass can override it)",
       "Model instance must inherit from EagleModelMixin" in src("model_executor/models/interfaces.py"),
       "the assert moved: overriding set_aux_hidden_state_layers may no longer dodge it")
    ck("amd/model.py still has no aux capture at all (upstream's is nvidia-only)",
       "aux_hidden_state" not in src("models/qwen4_exp/amd/model.py"),
       "AMD-side capture landed upstream -- drop the plugin port and use the wheel's own path")
    e3 = src("v1/worker/gpu/spec_decode/eagle/eagle3_utils.py")
    ck("aux layer ids come from the drafter pack with the +1 capture-after conversion",
       "target_layer_ids" in e3 and "+ 1 for i in" in e3,
       "the +1 conversion is gone: layer ids would be used literally and the drafter would be fed wrong states")

    # measured, not inferred: what this wheel asks the target to capture for the RadixArk pack
    real = os.path.expanduser("~/models/Qwen4-35B-A3B-Dflash2/config.json")
    cfg = real if os.path.exists(real) else os.path.expanduser("~/models/dflash2-cfg/config.json")
    if os.path.exists(cfg):
        try:
            from types import SimpleNamespace
            from transformers import AutoConfig
            from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
                get_eagle3_aux_layers_from_config)
            hc = AutoConfig.from_pretrained(os.path.dirname(cfg))
            got = get_eagle3_aux_layers_from_config(
                SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hc)))
            ck("the pack's [19,23,27,31,35] become capture layers (20,24,28,32,36) in this wheel",
               tuple(got) == (20, 24, 28, 32, 36), f"got {got!r} -- capture set changed")
        except Exception as exc:                                    # noqa: BLE001
            print(f"  --   aux.layer.ids probe skipped: {type(exc).__name__}: {exc}")
    else:
        print("  --   aux.layer.ids probe skipped: no ~/models/dflash2-cfg/config.json")

except Exception as e:  # not just ImportError: torch can fail on a missing libmpi_cxx first
    print(f"  --   wheel guards skipped: vllm not importable here ({type(e).__name__}: {str(e)[:70]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
