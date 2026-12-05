"""Auxiliary hidden-state capture for drafter speculative decoding, against a HyperConnection target (gate G22).

Deliberately vLLM-free (torch only) so the arithmetic and the bookkeeping can be tested without the engine -- the
hard part of this feature is not the monkeypatch, it is (a) which tensor a drafter was trained on and (b) handing
them back in the order the drafter's `fc` concatenates them.

What a DFlash2 drafter consumes (settled 2026-12-05 by reading vllm#66787's hunks, not its README):
DFlash2 was trained on the **mean over the HyperConnection streams** of the target's decoder layers, taken at the
*entry* of layer L -- i.e. layer L-1's output at native width, before layer L's PLE addition. vLLM's wheel already
converts a pack's ``dflash_config.target_layer_ids`` into capture layers with +1 (capture-after semantics), so the
RadixArk pack's ``[19, 23, 27, 31, 35]`` asks this target for ``(20, 24, 28, 32, 36)``; that conversion is pinned in
tests/test_dflash2_support.py so a pin bump cannot quietly feed the drafter different states.

Why the concat order is not ours to choose: the drafter's input projection was trained as
``fc(cat(aux))`` over its pack's own layer order. The wheel sorts the layer ids for capture purposes; we keep the
pack order for the returned list and only use the set to decide which layers capture. Reordering silently changes
what the drafter sees -- the same class of failure #66787 documents for the earlier PP relay, which halved mean
accepted tokens (1.92/2.04 vs 2.59/2.75) while everything kept running.
"""
from __future__ import annotations

import torch


def hc_stream_mean(hidden: torch.Tensor, hc_count: int, hidden_size: int) -> torch.Tensor:
    """Average a multi-stream HyperConnection state [T, hc_count*hidden_size] over its streams -> [T, hidden_size].

    This is the "native width" view of the previous layer's output, and the exact expression upstream's
    ``Qwen4ExpDecoderLayer._hc_stream_mean`` uses. It is not a learned contraction: for a drafter trained on the
    learned HC mixing (PixelML's DeepSpec DFlash says so explicitly) this is the wrong tensor, and nothing here
    will complain -- the shapes still fit.
    """
    if hc_count < 1 or hidden_size < 1:
        raise ValueError(f"bad HyperConnection geometry hc_count={hc_count} hidden_size={hidden_size}")
    if hidden.dim() != 2:
        raise ValueError(f"expected a [T, hc_count*hidden_size] state, got shape {tuple(hidden.shape)}")
    if hidden.shape[-1] != hc_count * hidden_size:
        raise ValueError(f"state width {hidden.shape[-1]} != hc_count*hidden_size == {hc_count * hidden_size}")
    return hidden.unflatten(-1, (hc_count, hidden_size)).mean(dim=-2)


class AuxCapture:
    """Per-forward bookkeeping for the target's aux outputs: which layers capture, in which order they are handed back.

    Lifecycle per engine step: ``begin()`` -> ``take(idx, hidden)`` from each capturing layer -> ``finish(out)``.
    Outside that window ``wants()`` is False, so an installed-but-unused capture costs one attribute test per layer.
    """

    def __init__(self, hc_count: int, hidden_size: int, num_layers: int) -> None:
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.order: tuple[int, ...] = ()      # the drafter's concat order
        self._want: frozenset[int] = frozenset()
        self._buf: dict[int, torch.Tensor] | None = None

    @property
    def layers(self) -> tuple[int, ...]:
        """Capture layers in engine order (ascending), for logging and for tests."""
        return tuple(sorted(self._want))

    def set_layers(self, layers) -> None:
        """Accept the layer ids exactly as the drafter pack asked for them.

        The order is kept, because it is the order the drafter's projection concatenates them in. The ids must be
        valid for this target: 0 means "the embedding output, before HyperConnection expansion" (everything else is
        "the completed state of layer id-1", captured at layer id's entry).
        """
        order = tuple(int(x) for x in layers)
        if not order:
            raise ValueError("empty aux layer list")
        for i in order:
            if not 0 <= i <= self.num_layers:
                raise ValueError(f"aux layer {i} outside 0..{self.num_layers} for this target")
        if len(set(order)) != len(order):
            raise ValueError(f"duplicate aux layer ids: {order}")
        self.order = order
        self._want = frozenset(i for i in order if i > 0)

    def wants(self, layer_idx: int) -> bool:
        return self._buf is not None and layer_idx in self._want

    def begin(self, embed: torch.Tensor | None = None) -> None:
        """Open a capture window. ``embed`` is required only when the pack asks for layer 0."""
        self._buf = {}
        if 0 in self.order:
            if embed is None:
                self.cancel()
                raise RuntimeError(
                    "aux layer 0 was requested but the embedding output was not offered; the capture cannot "
                    "represent the drafter's first input")
            if embed.dim() != 2 or embed.shape[-1] != self.hidden_size:
                self.cancel()
                raise RuntimeError(f"embedding output {tuple(embed.shape)} is not [T, {self.hidden_size}]")
            self._buf[0] = embed

    def take(self, layer_idx: int, hidden_states: torch.Tensor) -> None:
        if self._buf is None:
            raise RuntimeError(f"layer {layer_idx} offered an aux state outside a capture window")
        if layer_idx in self._buf:
            raise RuntimeError(f"layer {layer_idx} captured twice")
        self._buf[layer_idx] = hc_stream_mean(hidden_states, self.hc_count, self.hidden_size)

    def cancel(self) -> None:
        self._buf = None

    def finish(self, out: torch.Tensor):
        """Close the window and return what the engine's last-rank contract wants: (hidden_states, [aux...])."""
        buf, self._buf = self._buf, None
        if buf is None:
            raise RuntimeError("aux capture finished without being begun")
        missing = [i for i in self.order if i not in buf]
        if missing:
            raise RuntimeError(
                f"aux capture missed layers {missing} of {list(self.order)} -- the capture points no longer line "
                "up with this vLLM's layer loop (re-read gate G22 S1)")
        extra = sorted(set(buf) - set(self.order))
        if extra:
            raise RuntimeError(f"aux capture produced unrequested layers {extra}")
        return out, [buf[i] for i in self.order]
