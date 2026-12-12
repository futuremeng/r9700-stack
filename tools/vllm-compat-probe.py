#!/usr/bin/env python3
"""Does r9700_vllm still hook the vLLM it is installed against? Same repo, two venvs, one table.

WHY THIS EXISTS. Everything this repo adds to the engine is attached through vLLM's own extension points plus a
handful of version-gated monkeypatches (`r9700_vllm/__init__.py:register()`). Those reach into vLLM internals by
name -- `CompressedTensorsW4A4Mxfp4MoEMethod`, the QSA fp8-KV reader, the MTP attention-type allowlist, the GDN
in_proj override. A vLLM upgrade does not announce which of those moved; it just stops importing at 03:00 inside
someone's launch. The 0.33 evaluation (`notes/vllm-0.33.md`) answered this by reading a 107-commit diff by hand.
This answers it in about a minute instead: import every piece, in its own process, and report.

WHAT IT DOES NOT CLAIM. It never opens a HIP context (it runs with the devices made invisible and says so), so a
green row means "the symbols are still where we reach for them and the module imports", not "it serves on four
cards at 262k". A launch is still the only test of that. And with no device visible, `register()` itself can bail
out early on platform detection; the per-piece rows are what this tool is for.

    ~/venv-r9700/bin/python3 tools/vllm-compat-probe.py            # the pin we run today
    ~/venv-034/bin/python3    tools/vllm-compat-probe.py            # the release under audit

Isolation is by subprocess (the tool re-executes itself with --only <name>), because one piece failing to import
must not hide whether the next eleven still attach.
"""
import argparse
import importlib.metadata
import os
import subprocess
import sys
import time

# name -> (module, what it attaches to). Keep in sync with r9700_vllm/__init__.py:register(); the test
# tests/test_vllm_compat_probe.py fails if a piece is registered there and missing here.
PIECES = [
    ("ops",            "r9700_vllm.ops",                "torch custom ops r9700::*"),
    ("platform",       "r9700_vllm.platform",           "RocmPlatform subclass (TP all-reduce, MLA prefill pick)"),
    ("quant:ct",       "r9700_vllm.quant.ct",           "quantization config 'compressed-tensors'"),
    ("quant:modelopt", "r9700_vllm.quant.modelopt",     "quantization config 'modelopt_mixed'"),
    ("quant:exl3",     "r9700_vllm.quant.exl3",         "quantization config 'exl3'"),
    ("models:qwen4",   "r9700_vllm.models.qwen4_exp",   "Qwen4Exp archs (CausalLM / MTP / VLM)"),
    ("models:dflash",  "r9700_vllm.models.dflash",      "DFlash / DFlash2 drafters"),
    ("models:q35",     "r9700_vllm.models.qwen3_5",     "Qwen3.5 archs"),
    ("models:gdn",     "r9700_vllm.models.gdn",         "QwenGatedDeltaNetAttention OOT override (in_proj merge)"),
    ("models:glm5",    "r9700_vllm.models.glm5next",    "GLM-5.3-Flash on RDNA4 (indexer gate, top-k ops)"),
    ("models:dsv41",   "r9700_vllm.models.deepseek_v41_rdna4", "DeepSeek-V4.1 on RDNA4"),
    ("models:dsv4-exl3", "r9700_vllm.models.deepseek_v41_exl3", "DeepSeek-V4.1 EXL3 loader glue"),
    ("attn:triton3d",  "r9700_vllm.attn.triton3d",      "attention backend CUSTOM = triton-attn + split-KV spec verify"),
    ("spec:mtp",       "r9700_vllm.spec.mtp_rocm",      "MTP k>1 attention-type allowlist patch"),
    ("compat:qsa_kvfp8", "r9700_vllm.compat.qsa_kvfp8", "QSA main KV cache as fp8_e4m3 patch"),
    ("compat:qsa_kvf4",  "r9700_vllm.compat.qsa_kvf4",  "QSA KV as nvfp4 (allocation/page math; gate G18)"),
    ("compat:fp8_moe_mxfp4", "r9700_vllm.compat.fp8_moe_mxfp4", "R9K_FP8_MOE_TO_MXFP4=1 -- fp8 MoE experts converted to mxfp4"),
    ("compat:fp8_linear_rowwise", "r9700_vllm.compat.fp8_linear_rowwise", "R9K_FP8_LINEAR_ROWWISE=1 -- row-wise fp8 linear path"),
    ("spec:dmtp",       "r9700_vllm.spec.dmtp_spec",    "R9K_DMTP_DRAFT=1 -- T1 injection on the wheel's DFlash2 speculator"),
    ("spec:dflash_allowlist", "r9700_vllm.spec.dflash_allowlist", "gate G22 -- method=dflash is not refused at config time"),
    ("layer:dense",     "r9700_vllm.dense",             "R9K_DENSE_MXFP4 -- opt-in 4 bit for the bf16 dense trunk"),
    ("compat:mm_last_turn", "r9700_vllm.compat.mm_last_turn", "only the last chat turn's images get processed"),
    ("compat:gate",    "r9700_vllm.compat.gate",        "the launch gate's own reader"),
    ("moe:exl3_place", "r9700_vllm.moe.exl3_placement", "load-time expert placement for EXL3 packs"),
]


# Pieces that attach by CALLING something at register() time. Importing them proves the symbols exist; calling
# their apply function proves the patch still finds its target and reports whether it applied (they return a bool
# by convention: False means "this vLLM does not need / does not expose it", which is a finding, not a pass).
APPLY = {
    "ops": "register",
    "attn:triton3d": "register",
    "spec:mtp": "patch",
    "spec:dflash_allowlist": "patch",
    "spec:dmtp": "install_speculator_hook",
    "compat:qsa_kvfp8": "patch",
    "compat:qsa_kvf4": "patch",
    "compat:fp8_moe_mxfp4": "patch",
    "compat:fp8_linear_rowwise": "patch",
    "compat:mm_last_turn": "patch",
    "models:glm5": "patch",
    "models:dsv41": "patch",
    "moe:exl3_place": "install",      # env-gated: False with R9K_EXL3_EP_MAP unset is expected
    # The five below are env-gated on the production line, so a False is the expected answer with the knob unset and
    # a True is the answer when it is set: what the row proves either way is that the patch still FINDS its target,
    # which is the part a vLLM upgrade silently moves. "layer:dense" has no apply function -- pattern() names a
    # string, and the pass itself runs from the model's load_weights.
    "spec:dflash_allowlist": "patch",
    "spec:dmtp": "install_speculator_hook",
    "compat:fp8_moe_mxfp4": "patch",
    "compat:fp8_linear_rowwise": "patch",
    "compat:qsa_kvf4": "patch",
}


def probe_env(base: dict) -> dict:
    """The environment a probe subprocess runs in: devices hidden on purpose.

    The engine holds all four cards at 0.96 utilisation, and this box has a documented history of an amdgpu SVM /
    GPU-fence deadlock during a load window (notes/load-oom-svm-wedge.md). An import audit has no business opening
    a HIP context, so the devices are invisible to the probe and a piece that needs one reports that instead of
    running one.
    """
    env = dict(base)
    env["HIP_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def torch_imports(timeout: int = 120) -> tuple[bool, str]:
    """Can THIS interpreter import torch, in the probe's own environment and with the cards hidden?

    Measured 2026-12-12: run without LD_LIBRARY_PATH on the openmpi trees, this tool reported

        1/24 import clean, 23 do not   [vllm 0.32.0+rocm723, torch 2.13.0+git733fca1]

    with 23 rows reading "FAIL ... OSError: libmpi_cxx.so.40: cannot open shared object file" -- a sentence about the
    SHELL, printed in a column labelled "what it attaches to"'s verdict, next to a header claiming torch 2.13.0. A
    reviewer reading that concludes the plugin broke, when the only broken thing was the environment: torch's own
    loader wants libmpi_cxx.so.40, which lives under $HOME/opt/openmpi and is not on the default path. Same shape as
    every other gate here -- three states, PASS / FAIL / N/A, and the third one names its own cause.
    """
    env = probe_env(os.environ)
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                           capture_output=True, text=True, timeout=timeout, env=env,
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except subprocess.TimeoutExpired:
        return False, f"import torch did not finish within {timeout}s"
    if p.returncode == 0:
        return True, (p.stdout or "").strip().splitlines()[-1] if (p.stdout or "").strip() else ""
    err = (p.stderr or "").strip().splitlines()
    return False, (err[-1][:150] if err else f"rc {p.returncode}")


def run_one(name: str, module: str, timeout: int, apply: bool = False) -> tuple[str, str, float]:
    """Import `module` in a fresh interpreter, and optionally call its apply function.

    Returns (verdict, detail, seconds)."""
    code = (
        "import importlib, sys\n"
        f"m = importlib.import_module({module!r})\n"
    )
    fn = APPLY.get(name) if apply else None
    if fn:
        code += (
            f"r = getattr(m, {fn!r})()\n"
            # None means the function has no applied/not-applied contract (register() style); do not report that
            # as "no-op", which would read as "this vLLM did not need it".
            "print('APPLY=' + ('applied' if r is True else 'no-op' if r is False else 'ran, returns None'))\n"
        )
    code += (
        "try:\n"
        "    import torch\n"
        "    touched = bool(getattr(torch, 'cuda', None)) and torch.cuda.is_initialized()\n"
        "except Exception:\n"
        "    touched = False\n"
        f"print('DEVICE_TOUCHED' if touched else 'NO_DEVICE')\n"
    )
    env = probe_env(os.environ)
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    except subprocess.TimeoutExpired:
        return "timeout", f">{timeout}s", time.time() - t0
    dt = time.time() - t0
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip().splitlines()
    if p.returncode == 0:
        touched = any(l.startswith("DEVICE_TOUCHED") for l in out.splitlines())
        ap = next((l.split("=", 1)[1] for l in out.splitlines() if l.startswith("APPLY=")), None)
        verdict = "ok" if ap is None else f"ok, patch {ap}"
        if touched:
            verdict += " BUT touched a device"
        # The patches log WHY they declined ("cannot import name ...", "no chat serving module to patch: ...") on
        # stderr under our own logger prefix. That line is the finding, so keep it even for a clean import.
        why = [l for l in (p.stderr or "").splitlines() if "r9700" in l and ("not installed" in l or "untested" in l or "no " in l)]
        return verdict, (why[-1][:170] if why else ""), dt
    return "FAIL", (err[-1][:150] if err else f"rc {p.returncode}"), dt


def tally(results: dict) -> dict:
    """Counts over probe verdicts. Split out of main() because the counting is the part that can lie: a patch that
    returns None (register()-style, no contract) must not be counted with the patches that declined, and a clean
    import whose apply function was never called is neither."""
    out = dict(total=len(results), imported=0, failed=0, applied=0, declined=0, no_contract=0, unusable=0)
    for verdict, _detail, _dt in results.values():
        if verdict.startswith("n/a"):
            out["unusable"] += 1
            continue
        if not verdict.startswith("ok"):
            out["failed"] += 1
            continue
        out["imported"] += 1
        if "applied" in verdict:
            out["applied"] += 1
        elif "no-op" in verdict:
            out["declined"] += 1
        elif "returns None" in verdict:
            out["no_contract"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="internal: import one piece and exit (used by the subprocesses)")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--jobs", type=int, default=1, help="how many probes to run at once (each imports vllm)")
    ap.add_argument("--apply", action="store_true",
                    help="also CALL each piece's register()/patch()/install(): import is necessary, not sufficient")
    args = ap.parse_args()

    if args.only:
        mod = dict((n, m) for n, m, _ in PIECES)[args.only]
        verdict, detail, dt = run_one(args.only, mod, args.timeout, apply=args.apply)
        print(f"{args.only}\t{verdict}\t{dt:.1f}\t{detail}")
        return 0

    try:
        vv = importlib.metadata.version("vllm")
    except Exception as e:
        vv = f"not installed ({e!r})"
    try:
        tv = importlib.metadata.version("torch")
    except Exception:
        tv = "not installed"
    print(f"interpreter : {sys.executable}")
    print(f"vllm        : {vv}")
    print(f"torch       : {tv}")
    print(f"pieces      : {len(PIECES)} (each in its own process; devices hidden"
          + (", apply functions called)" if args.apply else ", import only)") + "\n")

    names = [n for n, _, _ in PIECES]
    tok, tokwhy = torch_imports()
    results = {}
    if not tok:
        print("probe         torch does not import in this environment:\n"
              f"              {tokwhy}\n"
              "              Every row below is N/A, not a finding: the piece was never reached, and a FAIL here\n"
              "              would be a sentence about LD_LIBRARY_PATH. Run it with\n"
              "                LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/x86_64-linux-gnu:$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu\n")
        for n, _m, _what in PIECES:
            results[n] = ("n/a", tokwhy, 0.0)
        t = dict(total=len(results), imported=0, failed=0, applied=0, declined=0, no_contract=0, unusable=len(results))
        print("%-21s %-24s %s" % ("piece", "verdict", "what it attaches to"))
        for n, _m, what in PIECES:
            # The row reads its verdict out of the SAME dict the tally counts, so a row and a number cannot disagree:
            # the first version printed a literal "n/a" here, and a mutation charging the rows as FAILs left the table
            # looking green while the tally counted twenty-four failures.
            print("%-21s %-24s %s" % (n, results[n][0], what))
        print(f"\n0/{t['total']} probed, {t['unusable']} unusable (torch does not import)   "
              f"[vllm {vv}, torch {tv}]")
        return 3
    if args.jobs > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for name, m, _ in PIECES:
                results[name] = ex.submit(run_one, name, m, args.timeout, args.apply).result()
    else:
        for name, m, _ in PIECES:
            verdict, detail, dt = run_one(name, m, args.timeout, args.apply)
            results[name] = (verdict, detail, dt)
            print(f"  {name:<19} {verdict:<20} {dt:5.1f}s  {detail}", flush=True)

    print("\n%-21s %-24s %s" % ("piece", "verdict", "what it attaches to"))
    for n, m, what in PIECES:
        verdict, detail, _ = results[n]
        print("%-21s %-24s %s" % (n, verdict, what))
        if detail:
            print("%-21s %-24s %s" % ("", "", f"    {detail}"))
    t = tally(results)
    # "declined" is not a failure: a patch returns False when this vLLM needs nothing, or when its target moved.
    # What a reviewer has to read is the other venv's row beside it -- the confounds (hidden devices, no engine
    # loaded) are identical on both sides, so a row that CHANGES is the finding.
    print(f"\n{t['imported']}/{t['total']} import clean, {t['failed']} do not"
          + (f"   (patches: {t['applied']} applied, {t['declined']} declined, {t['no_contract']} no contract"
             " -- read the other venv's row beside it: a row that CHANGES is the finding)"
             if args.apply else "")
          + f"   [vllm {vv}, torch {tv}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
