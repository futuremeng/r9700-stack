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


def _wrap_layer_fn(orig):
    """Layer forward -> capture the incoming multi-stream state, then delegate."""

    @functools.wraps(orig)
    def layer_forward(self, *a, **k):
        cap = getattr(self, "_r9k_aux", None)
        if cap is not None and cap.wants(getattr(self, "_r9k_aux_idx", -1)):
            hs = k.get("hidden_states")
            if hs is None:
                hs = a[0] if a else None
            if not isinstance(hs, torch.Tensor):
                raise RuntimeError(f"layer {self._r9k_aux_idx} was called without a hidden_states tensor to capture")
            cap.take(self._r9k_aux_idx, hs)        # layer entry == layer idx-1's output, pre-mix, pre-PLE
        return orig(self, *a, **k)

    layer_forward.__r9k_aux__ = True
    return layer_forward


def _wrap_model_fn(orig):
    """Model forward -> hand the runner the (hidden_states, [aux...]) tuple it asserts on."""

    @functools.wraps(orig)
    def model_forward(self, *a, **k):
        cap = getattr(self, "_r9k_aux", None) if hasattr(self, "_r9k_aux") else None
        if cap is None:
            return orig(self, *a, **k)
        if (len(a) > 2 and a[2] is not None) or k.get("intermediate_tensors") is not None:
            raise NotImplementedError("r9700: aux capture does not carry PP intermediates; run PP=1")
        embed = k.get("inputs_embeds")
        if isinstance(embed, torch.Tensor):
            cap.take_embed(embed)
        out = orig(self, *a, **k)
        if isinstance(out, tuple):
            return out                             # already captured (instance wrapper shadowed by class one)
        if isinstance(out, torch.Tensor):
            return cap.finish(out)
        return out

    model_forward.__r9k_aux__ = True
    return model_forward


def _wrap_call(orig_call):
    """Type-level __call__ for a compile-wrapped model: run the compiled path, then hand back the aux tuple.

    The layer wrappers still run INSIDE the compiled graph (dynamo traces the first call, which happens after this
    install), writing into preallocated buffers with an in-place copy_ -- the same idiom the wheel itself uses for
    `_mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)` to get data out of a compiled forward. Only the return
    plumbing has to live outside dynamo, which is exactly where __call__ is.
    """

    @functools.wraps(orig_call)
    def __call__(self, *a, **k):
        cap = getattr(self, "_r9k_aux", None)
        if cap is None:
            return orig_call(self, *a, **k)
        if (len(a) > 2 and a[2] is not None) or k.get("intermediate_tensors") is not None:
            raise NotImplementedError("r9700: aux capture does not carry PP intermediates; run PP=1")
        embed = k.get("inputs_embeds")
        if isinstance(embed, torch.Tensor):
            cap.take_embed(embed)
        out = orig_call(self, *a, **k)
        if isinstance(out, tuple):
            return out                          # the eager forward wrapper already did it
        if isinstance(out, torch.Tensor):
            return cap.finish(out)              # (hidden_states, [aux...]) -- what the runner asserts
        return out

    __call__.__r9k_aux__ = True
    return __call__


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
    # Buffers are reserved BEFORE the drafter pack's layer ids arrive (that happens at engine setup, after the
    # compile/capture machinery has already looked at the graph), so their size is a static number the compiler and
    # CUDA-graph capture can see. Rows cover the widest step the scheduler can build: a prefill chunk plus one full
    # speculative block per sequence.
    sched = getattr(vllm_config, "scheduler_config", None)
    par = getattr(vllm_config, "parallel_config", None)
    rows = int(getattr(sched, "max_num_batched_tokens", 2048) or 2048)
    nspec = int(getattr(getattr(vllm_config, "speculative_config", None), "num_speculative_tokens", 0) or 0)
    rows += nspec * int(getattr(par, "world_size", 1) or 1) * 8          # 8 = the drafter's block, generous slack
    cap_rows = rows

    # Three boots' worth of measured history sits here, and the LAST one wins (2026-12-05, gate G22):
    # (1) an instance-attribute forward patch is bypassed under compilation, and the runner dies on
    # `assert isinstance(model_output, tuple)` (v1/worker/gpu/model_runner.py:2050) in profile_run's dummy run;
    # (2) so the layer wrappers went to CLASS level -- graphs still died, because compilation/wrapper.py does
    # `compiled_ptr = self.forward` in its __init__ (which runs while the inner model is being constructed, before
    # any hook exists), torch.compiles it, and __call__ dispatches to `self._compiled_callable`. No forward-level
    # patch, class or instance, is in the call chain under graphs;
    # (3) the reachable hook is type(inner).__call__, below, and that boot went green. Eager never notices any of
    # this because with no compile wrapper `self.forward` really is the dispatch point -- so a forward patch alone
    # would pass eager and kill graphs, which is the exact shape test_dflash2_support.py warns about.
    lcls = type(inner.layers[inner.start_layer]) if inner.end_layer > inner.start_layer else None
    if lcls is not None and not getattr(lcls.forward, "__r9k_aux__", False):
        lcls.forward = _wrap_layer_fn(lcls.forward)

    n = 0
    for idx in range(inner.start_layer, inner.end_layer):
        layer = inner.layers[idx]
        layer._r9k_aux_idx = idx
        layer._r9k_aux = cap
        # Same instance-shadowing trap as the model forward below: if a per-layer compiled callable sits in the
        # instance __dict__, a class-level patch never runs. Wrap what is actually on the instance.
        inst = layer.__dict__.get("forward")
        if inst is not None:
            layer.forward = _wrap_layer_fn(inst)
        n += 1

    # layer 0 means the embedding output (before HyperConnection expansion). The model's own loop reaches it through
    # embed_input_ids, so record that tensor rather than recomputing an embedding.
    icls = type(inner)
    if not getattr(icls.embed_input_ids, "__r9k_aux__", False):
        orig_embed = icls.embed_input_ids

        @functools.wraps(orig_embed)
        def embed_input_ids(self, input_ids, *a, **k):
            out = orig_embed(self, input_ids, *a, **k)
            cap = getattr(self, "_r9k_aux", None)
            if cap is not None and 0 in cap.order:
                cap.take_embed(out)
            return out

        embed_input_ids.__r9k_aux__ = True
        icls.embed_input_ids = embed_input_ids

    # And the same trap at the model level, which is what the graphs arm actually died on (2026-12-05, third boot):
    # the wheel's compile wrapper puts a compiled callable in the INSTANCE __dict__ (self.forward = ...), so a
    # class-level patch is shadowed and the runner sees a bare tensor (model_runner.py:2050). Wrapping the instance
    # attribute keeps the wrapper OUTSIDE dynamo (it calls the compiled graph and reads the buffers the graph wrote
    # in place), which is exactly where it belongs.
    # The model-level hook has to sit on __call__, not forward, and the wheel tells us why (read on 2026-12-05 after
    # two failed graphs boots): compilation/wrapper.py captures `compiled_ptr = self.forward` in the wrapper's
    # __init__ -- which runs while the inner model is being constructed, before any plugin hook -- compiles it, and
    # then __call__ dispatches to `self._compiled_callable` (and, with VLLM_USE_BYTECODE_HOOK, straight to the
    # compiled bytecode after the first call). So neither an instance attribute nor a class-level `forward` patch is
    # in the call chain under graphs. __call__ is resolved on the type, so patching it there catches every caller
    # including cudagraph_manager.run_pw_graph. Under eager (no compile wrapper on the instance) the forward patch is
    # still the right place.
    if getattr(inner, "_compiled_callable", None) is not None:
        if not getattr(icls.__call__, "__r9k_aux__", False):
            icls.__call__ = _wrap_call(icls.__call__)
            logger.info("r9700: this model is compile-wrapped; hooking __call__ (forward is captured at "
                        "construction by compilation/wrapper.py and would never be reached)")
    elif not getattr(icls.forward, "__r9k_aux__", False):
        icls.forward = _wrap_model_fn(icls.forward)

    cap._r9k_reserve_rows = cap_rows      # reserved for real once set_layers knows which layers to hold
    logger.info("r9700: DFlash aux capture installed on %s (%d layers, hc_count=%s hidden=%s), at CLASS level "
                "(instance attrs are bypassed by the compile wrapper -- measured); waiting for the drafter pack's "
                "layer ids", type(inner).__name__, n, hc_count, hidden_size)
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
    if not cap._buf:
        rows = getattr(cap, "_r9k_reserve_rows", 0)
        dev = next(inner.parameters()).device if _has_params(inner) else torch.device("cpu")
        cap.reserve(rows, torch.bfloat16, dev)
    logger.info("r9700: DFlash aux capture layers set to %s (concat order %s), %d aux buffers x %d rows",
                list(cap.layers), list(cap.order), len(cap._buf), cap._rows)


def _has_params(mod) -> bool:
    return next(mod.parameters(), None) is not None


def default_aux_layers(model):
    """No defaults for this target: a drafter trained on unknown states is a silent half-acceptance bug."""
    raise NotImplementedError(
        "r9700: this target has no default aux layer set; the drafter checkpoint must ship "
        "dflash_config.target_layer_ids (RadixArk/Qwen4-35B-A3B-Dflash2 ships [19, 23, 27, 31, 35])")
