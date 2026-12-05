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
        self._rows = 0                        # buffer capacity in tokens
        self._dev: torch.device | None = None
        self._dtype: torch.dtype | None = None
        self._buf: dict[int, torch.Tensor] = {}   # preallocated [rows, hidden] per capturing layer
        self._embed: torch.Tensor | None = None   # aux layer 0, when asked for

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

    def reserve(self, rows: int, dtype: torch.dtype, device: torch.device) -> None:
        """Preallocate one [rows, hidden] buffer per capturing layer.

        The write is an in-place ``copy_`` into one of these, not a Python dict insert. That is not a style choice:
        the graphs arm measured on 2026-12-05 shows dynamo losing the aux return chain when the bookkeeping is plain
        Python state inside the compiled region (model_runner.py:2050 then asserts on a bare tensor). Tensor writes
        and static slices stay visible to the compiler and to CUDA-graph capture.
        """
        self._rows, self._dtype, self._dev = int(rows), dtype, device
        self._buf = {i: torch.zeros(self._rows, self.hidden_size, dtype=dtype, device=device)
                     for i in self._want}
        if 0 in self.order:
            self._embed = torch.zeros(self._rows, self.hidden_size, dtype=dtype, device=device)

    def wants(self, layer_idx: int) -> bool:
        return bool(self._buf) and layer_idx in self._want

    def take(self, layer_idx: int, hidden_states: torch.Tensor) -> None:
        """Mean the incoming multi-stream state into this layer's buffer (in place)."""
        buf = self._buf.get(layer_idx)
        if buf is None:
            raise RuntimeError(
                f"layer {layer_idx} offered an aux state but no buffer is reserved for it "
                f"(layers={sorted(self._want)}, reserved={sorted(self._buf)}) -- re-read gate G22 S1")
        mean = hc_stream_mean(hidden_states, self.hc_count, self.hidden_size)
        rows = mean.shape[0]
        if rows > buf.shape[0]:
            raise RuntimeError(
                f"aux buffer holds {buf.shape[0]} tokens, this step has {rows} -- raise the reservation "
                "(max_num_batched_tokens) rather than allocating inside the compiled region")
        buf[:rows].copy_(mean)

    def take_embed(self, embed: torch.Tensor) -> None:
        """Aux layer 0 is the embedding output before HyperConnection expansion."""
        if self._embed is None:
            return
        if embed.dim() != 2 or embed.shape[-1] != self.hidden_size:
            raise RuntimeError(f"embedding output {tuple(embed.shape)} is not [T, {self.hidden_size}]")
        rows = embed.shape[0]
        if rows > self._embed.shape[0]:
            raise RuntimeError(f"aux embedding buffer holds {self._embed.shape[0]} tokens, this step has {rows}")
        self._embed[:rows].copy_(embed)

    def finish(self, out: torch.Tensor):
        """Return what the engine's last-rank contract wants: (hidden_states, [aux...]) in the drafter's order."""
        if not self._buf:
            raise RuntimeError("aux capture finished with nothing reserved -- set_layers/reserve never ran")
        rows = out.shape[0]
        missing = [i for i in self.order if i == 0 and self._embed is None]
        if missing:
            raise RuntimeError(f"aux layer 0 was requested but no embedding buffer exists ({missing})")
        return out, [(self._embed if i == 0 else self._buf[i])[:rows] for i in self.order]
