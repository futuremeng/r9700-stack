"""r9700_vllm: gfx1201 (Radeon AI PRO R9700) kernels for stock vLLM on ROCm 10, through vLLM's extension points.

Entry points (pyproject.toml):
  vllm.platform_plugins  r9700 = r9700_vllm.platform:detect   RocmPlatform subclass -> libr4d TP=2 all-reduce
  vllm.general_plugins   r9700 = r9700_vllm:register           everything below, in every vLLM process

register():
  * torch custom ops (r9700::*) for the libr9k kernels                         ops.py
  * quantization config "compressed-tensors" -> R9kCompressedTensorsConfig    quant/ct.py
  * model classes for Qwen4Exp{ForConditionalGeneration,ForCausalLM,MTP}     models/qwen4_exp.py
  * DFlash/DFlash2 drafters with fp8 attention (context-KV dequant)          models/dflash.py
  * attention backend CUSTOM = TRITON_ATTN + split-KV for spec verify      attn/triton3d.py
  * one version-gated monkeypatch: MTP k>1 attention-type allowlist          spec/mtp_rocm.py
  * GLM-5.3-Flash on RDNA4: indexer aiter gate + the missing _C top-k ops      models/glm5next.py
  * quantization config "exl3" (ExLlamaV3 packs) + DeepSeek-V4.1 loader glue  quant/exl3.py, quant/exl3_moe.py, models/deepseek_v41_exl3.py
Only engages on ROCm. R9K_DISABLE=quant,models,mtp turns individual pieces off (R9K_PLATFORM=0 for the platform).
"""
import os

__version__ = "0.4.5"


def _disabled(name: str) -> bool:
    return name in {s.strip() for s in os.environ.get("R9K_DISABLE", "").split(",") if s.strip()}


def register() -> None:
    from vllm.logger import init_logger
    log = init_logger("vllm.r9700_vllm")
    try:
        from vllm.platforms import current_platform
        if not current_platform.is_rocm():
            log.info("r9700_vllm: not ROCm, nothing registered")
            return
    except Exception:
        return
    done = []
    from . import ops
    ops.register()
    if not _disabled("quant"):
        from .quant import ct  # noqa: F401  (registers "compressed-tensors")
        done.append("quant:compressed-tensors")
        try:
            from .quant import modelopt  # noqa: F401  (registers "modelopt_mixed")
            done.append("quant:modelopt_mixed")
        except Exception as e:
            log.warning("r9700_vllm: modelopt_mixed not registered: %r", e)
    if not _disabled("models"):
        from vllm import ModelRegistry
        from .models.qwen4_exp import ARCHS
        from .models.dflash import ARCHS as DF_ARCHS
        from .models.qwen3_5 import ARCHS as Q35_ARCHS
        for arch, qualname in (ARCHS | DF_ARCHS | Q35_ARCHS).items():
            ModelRegistry.register_model(arch, qualname)
        done.append("models:" + ",".join(ARCHS | DF_ARCHS | Q35_ARCHS))
        if os.environ.get("R9K_DMTP_DRAFT", "0") == "1":
            # DMTP draft adapter (notes/dmtp-port.md): wrap the wheel's DFlash2
            # speculator so the T1-injection / sampling-remap hooks land on it.
            from .spec import dmtp_spec

            if dmtp_spec.install_speculator_hook():
                done.append("spec:dmtp")
    if not _disabled("gdn"):
        from .models import gdn  # noqa: F401  (registers the QwenGatedDeltaNetAttention OOT override)
        done.append("layer:QwenGatedDeltaNetAttention(in_proj merge)")
    if not _disabled("attn"):
        from .attn import triton3d
        triton3d.register()
        done.append("attn:CUSTOM(triton-3d)")
    if not _disabled("mtp"):
        from .spec import mtp_rocm
        if mtp_rocm.patch():
            done.append("patch:mtp_allowlist")
    if not _disabled("dflash"):
        # gate G22: let a Qwen4Exp boot ask for method=dflash at all (stock refuses it at config time). Paired with
        # spec/dflash_target.py, which is the AMD-side aux capture the refusal was really protecting.
        from .spec import dflash_allowlist
        if dflash_allowlist.patch():
            done.append("patch:dflash_allowlist")
    if os.environ.get("R9K_FP8_MOE_TO_MXFP4", "0") == "1":
        from .compat import fp8_moe_mxfp4
        if fp8_moe_mxfp4.patch():
            done.append("patch:fp8_moe_mxfp4")
    if os.environ.get("R9K_DENSE_MXFP4"):
        # opt-in 4 bit for the bf16 dense trunk (r9700_vllm/dense.py); the pass itself runs from the
        # model's load_weights, this line only makes the boot log say which pattern it will use.
        from . import dense
        done.append("layer:dense-mxfp4(" + (dense.pattern() or "off") + ")")
    if os.environ.get("R9K_FP8_LINEAR_ROWWISE", "0") == "1":
        from .compat import fp8_linear_rowwise
        if fp8_linear_rowwise.patch():
            done.append("patch:fp8_linear_rowwise")
    if not _disabled("qsa_kvfp8"):
        from .compat import qsa_kvfp8
        if qsa_kvfp8.patch():
            done.append("patch:qsa_kvfp8")
    if not _disabled("qsa_kvf4"):
        # nvfp4 KV for QSA on ROCm: allocation/page math only until the e2m1 writer and reader land (gate G18, P3/P4).
        # It raises for a real checkpoint on purpose, so a probe can allocate a packed pool without ever serving garbage.
        from .compat import qsa_kvf4
        if qsa_kvf4.patch():
            done.append("patch:qsa_kvf4")
    # REMOVED 2026-11-21: compat/mm_ocr_pass.py, which read a picture with k narrow per-line asks and put the text in
    # the prompt. It worked (CER 96.8% -> 32.3%) and its premise was refuted the same day: pictures were unreadable
    # because the vision tower was split across the TP ranks, and `MM_TP_MODE=data` makes the model read them exactly.
    # The measurement and the whole strategy live on in bench/mm_ocr_ab.py, which does it client-side; the code is in
    # git history (6cc716c).
    if not _disabled("mm_last_turn"):
        # only the images of the last submitted turn of a chat request are processed (compat/mm_last_turn.py)
        from .compat import mm_last_turn
        if mm_last_turn.patch():
            done.append("patch:mm_last_turn")
    if not _disabled("glm5next"):
        from .models import glm5next
        if glm5next.patch():
            done.append("patch:glm5next_rdna4")
    if not _disabled("exl3"):
        # EXL3 packs (DeepSeek-V4.1-Flash 2.9 bpw): experimental; a failure here must never take the production configs down
        try:
            from .quant import exl3  # noqa: F401  (registers "exl3")
            from .models.deepseek_v41_exl3 import ARCHS as EXL3_ARCHS
            from vllm import ModelRegistry
            for arch, qualname in EXL3_ARCHS.items():
                ModelRegistry.register_model(arch, qualname)
            done.append("quant:exl3" + ("+" + ",".join(EXL3_ARCHS) if EXL3_ARCHS else ""))
            from .moe import exl3_placement      # R9K_EXL3_EP_MAP: load-time expert placement (off when unset)
            if exl3_placement.install():
                done.append("exl3:ep_map")
        except Exception as e:  # pragma: no cover
            log.warning("r9700_vllm: exl3 not registered: %r", e)
    if not _disabled("dsv41"):
        from .models import deepseek_v41_rdna4
        if deepseek_v41_rdna4.patch():
            done.append("patch:dsv41_rdna4")
    plat = type(current_platform).__name__
    log.info("r9700_vllm %s registered: %s (platform %s)", __version__, ", ".join(done) or "nothing", plat)
