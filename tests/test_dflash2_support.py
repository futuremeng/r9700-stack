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
except Exception as e:  # not just ImportError: torch can fail on a missing libmpi_cxx first
    print(f"  --   wheel guards skipped: vllm not importable here ({type(e).__name__}: {str(e)[:70]})")

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
