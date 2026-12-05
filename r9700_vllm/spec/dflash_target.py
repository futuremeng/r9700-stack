"""DFlash2 on a Qwen4Exp target: make the target emit the aux hidden states the drafter was trained on (gate G22).

S1 (2026-12-05) settled what this pin already does and what it does not. Already there, measured: the V2 runner turns
aux outputs on for method=dflash (``model_runner.py:299-307``), the capture layers come from the drafter pack with the
+1 capture-after conversion, the dflash speculator consumes them as ``combine_hidden_states(torch.cat(aux, -1))``, the
target class already reports ``supports_eagle3 = True``, and the drafter side is ours (``models/dflash.py``). The three
missing pieces are this file, ``spec/dflash_allowlist.py`` (the config allowlist), and the two overrides on our own
arch class below.

Why not just inherit ``EagleModelMixin`` the way upstream's #66787 does? Because the wheel's ``isinstance(holder,
EagleModelMixin)`` assert sits inside the protocol's *default* ``set_aux_hidden_state_layers``, and we already register
our own arch class over the stock one -- overriding that method on the subclass is smaller and keeps us out of the
mixin's PP machinery (slot keys, ``pack_local_aux_hidden_states``, ``supports_aux_hidden_states_over_pp``), none of
which applies at PP=1. Upstream's capture lives in ``models/qwen4_exp/nvidia/model.py``; the AMD model we actually run
has no aux capture at all, so this is the AMD-side half of a change that has not been written upstream.

Known rough edge, stated rather than hidden: the layer wrappers append to a Python dict, which is a side effect
torch.compile has to see through. Under ``--enforce-eager`` there is no dynamo at all, so the first arm (S2/S3) must
run eager; if a compiled/graph arm graph-breaks or drops states, the fallback is upstream's shape -- have the layer
return a 4-tuple and unpack it in the model loop -- which means duplicating the wheel's loop in the plugin and
drift-guarding it. That trade is recorded in notes/qwen4-35b-a3b.md (G22, S1).
"""
from __future__ import annotations

import functools
import os
import types

import torch

from vllm.logger import init_logger

from ..utils.auxcapture import AuxCapture

logger = init_logger("vllm." + __name__)
_METHODS = ("dflash",)


def wanted(vllm_config) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    return spec is not None and getattr(spec, "method", None) in _METHODS


def _inner_decoder(model):
    """Same unwrap rule vLLM uses (eagle3_utils._inner_decoder): the nn.Module that owns `.layers`."""
    parent = model
    if hasattr(model, "get_language_model"):
        parent = model.get_language_model()
    elif hasattr(model, "language_model"):
        parent = model.language_model
    inner = getattr(parent, "model", parent)
    if not hasattr(inner, "layers"):
        raise RuntimeError(f"{type(model).__name__}: cannot find a decoder owning .layers for aux capture")
    return inner


def install(model, vllm_config) -> bool:
    """Wrap the decoder layers and the model forward so aux states can be emitted when the drafter asks.

    Runs at model construction; the capture stays inert (one attribute test per layer) until the engine calls
    ``set_aux_layers`` with the pack's layer ids. Returns False when this model is not drafting with dflash, so a
    production MTP=0 boot never pays for it.
    """
    if not wanted(vllm_config):
        return False
    if os.environ.get("R9K_DFLASH", "1") != "1":
        logger.warning("r9700: R9K_DFLASH=0 -- refusing to add aux capture; method=dflash will die on the "
                       "EagleModelMixin assert (that is the stock behaviour)")
        return False
    pp = int(getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) or 1)
    if pp > 1:
        raise NotImplementedError(
            "r9700: aux capture for Qwen4Exp drafters is carried at PP=1 only; the PP relay upstream builds "
            "(#66787) is not part of this plugin")
    inner = _inner_decoder(model)
    cfg = getattr(inner, "config", None)
    hc_count = getattr(cfg, "hc_count", None)
    hidden_size = getattr(cfg, "hidden_size", None)
    num_layers = getattr(cfg, "num_hidden_layers", None)
    if not hc_count or not hidden_size or not num_layers:
        raise RuntimeError(f"r9700: {type(inner).__name__} exposes no hc_count/hidden_size/num_hidden_layers; "
                           "gate G22's capture geometry needs re-deriving for this vLLM")
    cap = AuxCapture(hc_count, hidden_size, num_layers)
    inner._r9k_aux = cap

    n = 0
    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]
        orig = layer.forward

        def fwd(*a, _idx=idx, _orig=orig, _cap=cap, **k):
            if _cap.wants(_idx):
                hs = k.get("hidden_states")
                if hs is None:
                    hs = a[0] if a else None
                if not isinstance(hs, torch.Tensor):
                    raise RuntimeError(f"layer {_idx} was called without a hidden_states tensor to capture")
                _cap.take(_idx, hs)                     # layer entry == layer idx-1's output, pre-mix, pre-PLE
            return _orig(*a, **k)

        layer.forward = fwd
        n += 1

    # layer 0 means the embedding output (before HyperConnection expansion). The model's own loop reaches it through
    # embed_input_ids, so record that tensor rather than recomputing an embedding.
    orig_embed = inner.embed_input_ids

    def embed_input_ids(input_ids, *a, _cap=cap, **k):
        out = orig_embed(input_ids, *a, **k)
        if 0 in _cap.order and _cap._buf is not None and 0 not in _cap._buf:
            _cap._buf[0] = out
        return out

    inner.embed_input_ids = embed_input_ids

    orig_forward = inner.forward

    @functools.wraps(orig_forward)
    def forward(*a, _cap=cap, _orig=orig_forward, **k):
        if not a and "intermediate_tensors" in k and k["intermediate_tensors"] is not None:
            raise NotImplementedError("r9700: aux capture does not carry PP intermediates; run PP=1")
        embed = k.get("inputs_embeds")
        _cap.begin(embed if isinstance(embed, torch.Tensor) else None)
        try:
            out = _orig(*a, **k)
        except BaseException:
            _cap.cancel()
            raise
        if isinstance(out, torch.Tensor):
            return _cap.finish(out)                     # (hidden_states, [aux...]) -- what the runner asserts
        _cap.cancel()
        return out

    inner.forward = forward
    logger.info("r9700: DFlash aux capture installed on %s (%d layers, hc_count=%s hidden=%s); waiting for the "
                "drafter pack's layer ids -- eager arm first, see gate G22 S1 on torch.compile",
                type(inner).__name__, n, hc_count, hidden_size)
    return True


def set_aux_layers(model, layers) -> None:
    """Our replacement for the protocol's default set_aux_hidden_state_layers (bypasses the mixin assert)."""
    inner = _inner_decoder(model)
    cap = getattr(inner, "_r9k_aux", None)
    if cap is None:
        raise RuntimeError(
            "r9700: the drafter asked this target for aux hidden states but no capture was installed -- "
            "spec/dflash_target.install() did not run for this boot (method/spec mismatch, R9K_DFLASH=0, or the "
            "arch is not the R9k class)")
    cap.set_layers(layers)
    logger.info("r9700: DFlash aux capture layers set to %s (concat order %s)", list(cap.layers), list(cap.order))


def default_aux_layers(model):
    """No defaults for this target: a drafter trained on unknown states is a silent half-acceptance bug."""
    raise NotImplementedError(
        "r9700: this target has no default aux layer set; the drafter checkpoint must ship "
        "dflash_config.target_layer_ids (RadixArk/Qwen4-35B-A3B-Dflash2 ships [19, 23, 27, 31, 35])")
