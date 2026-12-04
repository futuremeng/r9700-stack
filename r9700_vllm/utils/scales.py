"""Checkpoint scale-name policy. Kept free of vLLM imports on purpose: tests/test_scale_rename.py reads this
file with stdlib only, no engine, no card -- the same no-GPU rule tools/qwen4moe-shim.py follows.

``*.weight_scale_inv`` -> ``*.weight_scale`` is a compat rename for the tcclaviger Flash-Next packs: they carry
DeepSeek-style block-fp8 scale names while the layers that load them are compressed-tensors layers, whose
parameter is ``weight_scale``. A pack quantized by vLLM's OWN fp8 method is the opposite case: stock ``Fp8Config``
with ``weight_block_size`` builds ``w13_weight_scale_inv`` / ``w2_weight_scale_inv`` and expects exactly the name
the checkpoint already carries. ``Qwen/Qwen4-35B-A3B-FP8`` is that case, and the unconditional rename is what
killed its real load on 2026-12-04 (notes/qwen4-35b-a3b.md, gate G2):

    AttributeError: Layer language_model.model.layers.0.mlp.experts has no parameter 'w13_weight_scale'
      for checkpoint weight 'language_model.model.layers.0.mlp.experts.0.gate_proj.weight_scale'

-- the stream said ``weight_scale`` because this file renamed it; the parameter was ``..._scale_inv``.
"""

# The method names the pinned wheel resolves to its own Fp8Config. Read off that wheel's registry
# (``vllm.model_executor.layers.quantization``: get_quantization_config(n) issubclass Fp8Config) on 2026-12-04,
# vllm 0.32.0+rocm723. A new engine may add names here; the boot log prints the decision and the quant it keyed
# on, so an unlisted native name shows up as a wrong rename rather than a silent one.
NATIVE_FP8 = ("fp8", "deepseek_v4_fp8")


def rename_scale(name: str) -> str:
    """``weight_scale_inv`` (dequant multiplier, same values/shape as CT's ``weight_scale``) -> CT's name.

    Only a trailing ``_inv`` on a ``.weight_scale_inv`` leaf is touched; nothing else in the name moves."""
    return name[: -len("_inv")] if name.endswith(".weight_scale_inv") else name


def want_scale_rename(quant: str | None, env: str = "") -> bool:
    """Should the rename run for this checkpoint?

    ``quant`` is the engine's resolved quantization method name (``model_config.quantization``); ``env`` is the
    ``R9K_SCALE_RENAME`` override, which wins outright so a gate can force either arm without a code change.
    Unresolved / unquantized keeps the historical ``True`` -- such checkpoints carry no ``*_scale_inv`` at all,
    so the rename is a no-op there and behaviour stays unchanged."""
    if env in ("0", "1"):
        return env == "1"
    if not quant:
        return True
    return quant not in NATIVE_FP8
