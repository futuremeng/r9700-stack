"""Checkpoint quant-shape policy: which name/shape rewrites a given pack should get.

Kept free of vLLM imports on purpose: tests/test_scale_rename.py reads this file with stdlib only, no engine, no
card -- the same no-GPU rule tools/qwen4moe-shim.py follows.

Two rewrites used to fire on every Qwen4Exp checkpoint, and both are wrong for a pack quantized by vLLM's OWN fp8
method (found by loading Qwen/Qwen4-35B-A3B-FP8 on the box, 2026-12-04, notes/qwen4-35b-a3b.md gates G2/G7):

  * ``*.weight_scale_inv`` -> ``*.weight_scale``. Written for the tcclaviger Flash-Next packs: DeepSeek-style
    scale names on layers that are compressed-tensors, whose parameter is ``weight_scale``. Stock ``Fp8Config``
    with ``weight_block_size`` instead builds ``w13_weight_scale_inv`` / ``w2_weight_scale_inv`` -- exactly the
    name the checkpoint already carries, so renaming it is the failure:

        AttributeError: Layer language_model.model.layers.0.mlp.experts has no parameter 'w13_weight_scale'
          for checkpoint weight 'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_scale'

      (On this pack 31,488 of the index's scale tensors end in ``_scale_inv`` and zero end in ``_scale``, so the
      unconditional rewrite was mis-naming every one of them.)

  * MTP experts fp8-block-128 -> MXFP4 (``*_weight_packed``). Written because the tcclaviger pack's 640-wide
    experts cannot shard by 128 at TP2. A stock-fp8 pack's FusedMoE parameters are ``w2_weight_scale_inv``, so
    handing it packed MXFP4 is not a variant, it is a load failure:

        AttributeError: Layer mtp.layers.40.mlp.experts has no parameter 'w2_weight_packed'

Both questions are now asked per checkpoint. The native names below were read off the wheel's own registry, and
the test re-derives them from the wheel when one is importable.
"""

# The method names the pinned wheel resolves to its own Fp8Config. Read off that wheel's registry
# (``vllm.model_executor.layers.quantization``: get_quantization_config(n) issubclass Fp8Config) on 2026-12-04,
# vllm 0.32.0+rocm723. A new engine may add names here; the boot log prints each decision and the quant it keyed
# on, so an unlisted native name shows up as a wrong decision rather than a silent one -- and
# tests/test_scale_rename.py fails when the wheel and this tuple disagree.
NATIVE_FP8 = ("fp8", "deepseek_v4_fp8")


def rename_scale(name: str) -> str:
    """``weight_scale_inv`` (dequant multiplier, same values/shape as CT's ``weight_scale``) -> CT's name.

    Only a trailing ``_inv`` on a ``.weight_scale_inv`` leaf is touched; nothing else in the name moves."""
    return name[: -len("_inv")] if name.endswith(".weight_scale_inv") else name


def native_fp8(quant: str | None) -> bool:
    """Is this checkpoint being loaded by vLLM's own Fp8Config (rather than compressed-tensors / GPTQ / ModelOpt)?"""
    return bool(quant) and quant in NATIVE_FP8


def want_scale_rename(quant: str | None, env: str = "") -> bool:
    """Should the scale-name rewrite run for this checkpoint?

    ``quant`` is the engine's resolved quantization method name (``model_config.quantization``); ``env`` is the
    ``R9K_SCALE_RENAME`` override, which wins outright so a gate can force either arm without a code change.
    Unresolved / unquantized keeps the historical ``True`` -- such checkpoints carry no ``*_scale_inv`` at all,
    so the rewrite is a no-op there and behaviour stays unchanged."""
    if env in ("0", "1"):
        return env == "1"
    if not quant:
        return True
    return not native_fp8(quant)


def want_mtp_mxfp4(quant: str | None, env: str = "") -> bool:
    """Should the MTP experts be re-quantized fp8-block-128 -> MXFP4 on load?

    ``env`` is the RAW ``R9K_MTP_MLP`` value (not a defaulted one, or the predicate could never speak):
    ``mxfp4`` forces ON, ``off`` / ``stock`` / ``none`` / ``0`` force OFF, unset asks the checkpoint's quant.
    Production (compressed-tensors) still gets ``True`` -- the rewrite it was written for is untouched."""
    if env in ("0", "1"):
        return env == "1"
    e = env.lower()
    if e in ("mxfp4", "on"):
        return True
    if e in ("off", "stock", "none", "fp8", "bf16"):
        return False
    return not native_fp8(quant)
