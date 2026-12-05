"""Admit method=dflash for Qwen4Exp, which stock refuses at config time (gate G22; the AMD half of vllm#56295/#66787).

Stock keeps a per-architecture spec-decode allowlist in ``model_executor/models/config.py``:

    if spec_config is not None and spec_config.method not in {"mtp", "ngram", "ngram_gpu"}:
        raise NotImplementedError("Qwen4Exp speculative decoding supports only its native MTP checkpoint and
                                   linear n-gram proposers")

That refusal is the outer wall S0 hit (CPU probe, no weights), and it is blocker 4 of upstream issue #56088; the
upstream fixes are open. The refusal is worth understanding before relaxing it: the reason it exists is the sentence
underneath it -- the target has to emit the aux hidden states the drafter was trained on, and nobody had written that
for the AMD model we run. ``spec/dflash_target.py`` writes it. Admitting the method *without* that capture would fail
loudly later (the mixin assert), not silently, which is the right failure order.

Fail-closed on drift: we swallow the error only when the refusal really is the last check in that function. If a pin
moves it, swallowing could skip validation that now follows it, so in that case we re-raise instead of guessing.
"""
from __future__ import annotations

import functools
import inspect
import os

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)
_PATCHED = False
_REFUSAL = "Qwen4Exp speculative decoding supports only its native MTP"
_ADMIT = ("dflash",)          # dspark stays out: its adaptive verification is incompatible with the GDN backends


def _refusal_is_last(src: str) -> bool:
    """True when the spec-method refusal really is the tail of the verified function (checked with the parser, not by
    counting lines -- a counted window cannot tell "last check" from "second-to-last check")."""
    import ast
    import textwrap
    try:
        tree = ast.parse(textwrap.dedent(src))
    except (SyntaxError, ValueError, TypeError):
        return False
    fn = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    if fn is None:
        return False
    body = fn.body
    if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]                                    # docstring
    if not body:
        return False
    return _REFUSAL in ast.dump(body[-1])


def patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return True
    from ..compat import gate
    gate.check("dflash_allowlist")
    if os.environ.get("R9K_DFLASH", "1") != "1":
        logger.info("r9700: R9K_DFLASH=0 -- leaving stock's Qwen4Exp spec-method refusal in place")
        return False
    try:
        from vllm.model_executor.models import config as mcfg
    except Exception as e:                                        # noqa: BLE001
        logger.warning("r9700: DFlash allowlist hook not installed (%s)", e)
        return False
    cls = getattr(mcfg, "Qwen4ExpForConditionalGenerationConfig", None)
    orig = getattr(cls, "verify_and_update_config", None) if cls is not None else None
    if orig is None:
        logger.warning("r9700: no Qwen4ExpForConditionalGenerationConfig.verify_and_update_config here -- "
                       "gate G22's wall moved, re-read it")
        return False
    if isinstance(orig, staticmethod):
        orig = orig.__func__
    if getattr(orig, "__r9k_patch__", None) == "dflash_allowlist":
        _PATCHED = True
        return True

    try:
        src = inspect.getsource(orig)
    except Exception:                                             # noqa: BLE001
        src = ""
    if _REFUSAL not in src:
        logger.warning("r9700: the Qwen4Exp spec-method refusal is gone from verify_and_update_config -- "
                       "upstream may have landed #56295/#66787; re-read gate G22 before trusting this patch")
        return False
    last = _refusal_is_last(src)

    @functools.wraps(orig)
    def verify_and_update_config(vllm_config):                    # noqa: ANN001
        try:
            orig(vllm_config)
            return
        except NotImplementedError as e:
            if _REFUSAL not in str(e):
                raise
            if not last:
                raise NotImplementedError(
                    "r9700: refusing to bypass the Qwen4Exp spec-method check -- it is no longer the last check in "
                    "verify_and_update_config, so swallowing it would skip later validation. Re-read gate G22.") from e
            spec = getattr(vllm_config, "speculative_config", None)
            method = getattr(spec, "method", None)
            if method not in _ADMIT:
                raise
            logger.info("r9700: Qwen4Exp spec-method allowlist admits method=%s (stock refuses; upstream "
                        "vllm#56295/#66787 still open). The target-side aux capture is spec/dflash_target.py -- if "
                        "this boot reports the EagleModelMixin assert, that capture did not install.", method)

    verify_and_update_config.__r9k_patch__ = "dflash_allowlist"
    cls.verify_and_update_config = staticmethod(verify_and_update_config)
    _PATCHED = True
    return True
