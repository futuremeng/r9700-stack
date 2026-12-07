"""CPU tests for the DMTP runner-side wiring (r9700_vllm/spec/dmtp_spec.py).

Covers what is testable without an engine: fuse_qkv stacking, the zero-centered
norm folding in build_context_kv_buffers, combine_hidden_states shape contract,
and condition_block_embeds (the T1 residual applied to slot-1 rows of a block).
The WINDOW-1/2/3 items in DMTPSpeculator need a live boot; see notes/dmtp-port.md.

Run with the engine venv:  LD_LIBRARY_PATH=~/opt/openmpi/usr/lib/x86_64-linux-gnu \
    /home/jiulu/venv-r9700/bin/python -m pytest tests/test_dmtp_spec.py -q
"""

from __future__ import annotations

import os

import torch

CKPT = os.path.expanduser("~/models/Piggy12-Qwen4-35B-A3B-dmtp")

import pytest

from r9700_vllm.spec.dmtp_draft import DMTPDraftModel, fuse_qkv, load_dmtp_config
from r9700_vllm.spec.dmtp_spec import R9kDMTPDraftForCausalLM


@pytest.fixture(scope="module")
def loaded(ckpt_or_skip):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    cfg = load_dmtp_config(os.path.join(CKPT, "config.json"))
    with set_current_vllm_config(VllmConfig()):
        import torch.distributed as dist

        if not dist.is_initialized():  # shared session guard (test_dmtp_draft too)
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method="tcp://127.0.0.1:29588", backend="gloo")
            initialize_model_parallel(1)
        m = DMTPDraftModel(cfg, build_attn=False)
        from safetensors import safe_open

        with safe_open(os.path.join(CKPT, "model.safetensors"), framework="pt") as f:
            m.load_weights((k, f.get_tensor(k).float()) for k in f.keys())
    return m, cfg


@pytest.fixture(scope="module")
def ckpt_or_skip():
    if not os.path.exists(os.path.join(CKPT, "model.safetensors")):
        pytest.skip(f"checkpoint not present at {CKPT}")
    return CKPT


def test_fuse_qkv_stacks_in_order(loaded):
    m, _ = loaded
    n = fuse_qkv(m)
    assert n == 5
    attn = m.layers[0].self_attn
    w = attn.qkv_proj.weight.data
    assert tuple(w.shape) == (4096 + 512 + 512, 2048)
    assert torch.equal(w[:4096], attn.q_proj.weight.data)
    assert torch.equal(w[4096:4608], attn.k_proj.weight.data)
    assert torch.equal(w[4608:], attn.v_proj.weight.data)
    # Idempotent.
    assert fuse_qkv(m) == 0


def test_context_kv_buffers_fold_zero_centered(loaded):
    """build_context_kv_buffers lives on the adapter; exercise its math directly:
    folded weights must equal (checkpoint weight + 1), and the fused KV slice must
    match k/v stacked per layer."""
    m, cfg = loaded
    fuse_qkv(m)

    class _Stub(R9kDMTPDraftForCausalLM):
        def __init__(self, model):
            torch.nn.Module.__init__(self)
            self.model = model
            self.cfg = cfg

    stub = _Stub(m)
    # build_context_kv_buffers reads hidden_norm/k_norm/qkv/attn layers; the attn
    # op objects do not exist on CPU (build_attn=False), so stub those two attrs.
    for layer in m.layers:
        layer.self_attn.attn = object()
    stub.build_context_kv_buffers()

    hn = m.hidden_norm.weight.data.float() + 1.0
    assert torch.allclose(stub._hidden_norm_weight, hn, atol=1e-6)
    kn = torch.stack([l.self_attn.k_norm.weight.data.float() + 1.0 for l in m.layers])
    assert torch.allclose(stub._k_norm_weights, kn, atol=1e-6)
    # Fused KV weight: per layer [2*kv_size, hidden] = cat(k_proj, v_proj).
    kv0 = stub._fused_kv_weight[: 2 * 512]
    assert torch.equal(kv0[:512], m.layers[0].self_attn.k_proj.weight.data)
    assert torch.equal(kv0[512:], m.layers[0].self_attn.v_proj.weight.data)


def test_combine_hidden_states_contract(loaded):
    m, _ = loaded
    fuse_qkv(m)

    class _Stub(R9kDMTPDraftForCausalLM):
        def __init__(self, model):
            torch.nn.Module.__init__(self)
            self.model = model
            self.cfg = {"hidden_size": 2048}

    stub = _Stub(m)
    aux = torch.randn(3, 5 * 2048)
    out = stub.combine_hidden_states(aux)
    assert tuple(out.shape) == (3, 2048)
    with pytest.raises(ValueError):
        stub.combine_hidden_states(torch.randn(3, 4 * 2048))


def test_condition_block_embeds_slot1_only(loaded):
    m, _ = loaded
    r, block, h = 3, 8, 2048
    embeds = torch.randn(r * block, h)
    t1_hidden = torch.randn(r, h)

    class _Stub(R9kDMTPDraftForCausalLM):
        def __init__(self, model):
            torch.nn.Module.__init__(self)
            self.model = model
            self.block_size = block
            self.t1_slot = 1

    stub = _Stub(m)
    out = stub.condition_block_embeds(embeds, t1_hidden)
    assert out.shape == embeds.shape
    ob = out.view(r, block, h)
    eb = embeds.view(r, block, h)
    for slot in range(block):
        if slot == 1:
            assert not torch.equal(ob[:, slot], eb[:, slot]), "slot 1 must move"
        else:
            assert torch.equal(ob[:, slot], eb[:, slot]), f"slot {slot} moved"
    # The delta equals the conditioner's residual for the same hidden.
    ref = m.mtp_prefix_conditioner(eb, t1_hidden)
    assert torch.allclose((ob - eb).view(r, block, h)[:, 1], (ref - eb)[:, 1], atol=1e-5)
    # Row-count mismatch fails loudly.
    with pytest.raises(ValueError):
        stub.condition_block_embeds(embeds, torch.randn(r + 1, h))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# ---------------------------------------------------------------------------
# WINDOW-1/2/3 wiring (2026-12-07): pure-index logic, no engine needed.

def _dmtp_mixin():
    from r9700_vllm.spec.dmtp_spec import DMTPSpeculator
    return DMTPSpeculator


class _RemapStub:
    """Minimal stand-in exposing only what _remap_sample_rows touches."""

    def __init__(self, num_reqs, n_steps=7):
        self.num_speculative_steps = n_steps
        rows = num_reqs * n_steps
        # Base kernel layout: sample_idx j <-> query row j+1 (sample_off=1).
        self.sample_indices = torch.arange(rows) + 1
        self.sample_pos = torch.arange(rows) + 5   # arbitrary distinct positions
        self._dmtp_scored_slots = [2, 3, 4, 5, 6, 7]

    def _warn(self, *a, **k):
        pass

    _remap_sample_rows = _dmtp_mixin()._remap_sample_rows


def test_remap_sample_rows_drops_t1_row():
    """WINDOW-2: the base walk scores rows [1..7]; DMTP must score [2..7] and
    let proposal 0 be T1. After remap, entry j (j<6) points at row j+2 and the
    last entry is neutralized (its output is discarded by the post-concat)."""
    stub = _RemapStub(num_reqs=3)
    # Clone BEFORE the in-place remap (the stub's tensors are mutated directly).
    before_idx = stub.sample_indices.clone().view(3, 7)
    before_pos = stub.sample_pos.clone().view(3, 7)
    stub._remap_sample_rows(3)

    new_idx = stub.sample_indices.view(3, 7)
    new_pos = stub.sample_pos.view(3, 7)
    for r in range(3):
        for j in range(6):
            # proposal j (j>=1 after concat) comes from old entry j+1 -> row j+2.
            assert new_idx[r, j] == before_idx[r, j + 1]
            assert new_pos[r, j] == before_pos[r, j + 1]
        # Last slot wraps to old entry 0 (the T1 row); its output is discarded
        # by the post-concat [:, :-1], so its value does not matter -- pin only
        # that it is one of the request's own rows.
        assert new_idx[r, 6] in (before_idx[r, 0].item(),)


def test_remap_sample_rows_skips_nonstandard_shape():
    """A pack whose proposal count != scored+1 must leave the walk untouched
    rather than guess a mapping."""
    stub = _RemapStub(num_reqs=2, n_steps=5)   # 5 proposals vs 6 scored slots
    before_idx = stub.sample_indices.clone()
    stub._remap_sample_rows(2)
    assert torch.equal(stub.sample_indices, before_idx)


def test_proposal_concat_shape():
    """The post-remap concat [T1] + walked[:-1] must yield num_speculative_steps
    proposals per request (the runner's contract)."""
    r, n = 4, 7
    t1_ids = torch.arange(r) + 100
    walked = torch.randn(r, n)
    out = torch.cat((t1_ids.view(r, 1), walked[:, :-1]), dim=1)
    assert tuple(out.shape) == (r, n)
    assert torch.equal(out[:, 0], t1_ids)


def test_inject_t1_into_block_layout():
    """WINDOW-1: slot-1 overwrite on the request-major block layout."""

    class _Stub:
        pass

    stub = _Stub()
    r, nqpr = 3, 8
    buf = torch.zeros(r * nqpr, dtype=torch.long)
    t1 = torch.tensor([11, 22, 33])

    class _Buffers:
        input_ids = buf

    stub.input_buffers = _Buffers()
    stub._dmtp_t1_slot = 1
    stub.num_query_per_req = nqpr
    _dmtp_mixin()._inject_t1_into_block(stub, r, t1)
    view = buf.view(r, nqpr)
    assert torch.equal(view[:, 1], t1)
    # Everything else untouched.
    assert torch.count_nonzero(view) == r


def test_widen_mtp_hidden_buffer():
    """WINDOW-3: the plugin-side allocation widening for method=dflash."""
    from r9700_vllm.models.qwen4_exp import _dmtp_widen_mtp_hidden

    def _make_model():
        # Per-instance buffers: a class-attribute default would leak state
        # across the three cases below.
        class _Inner:
            def __init__(self):
                self._mtp_hidden_buffer = None

        class _LM:
            def __init__(self):
                self.model = _Inner()

        class _Model:
            def __init__(self):
                self.language_model = _LM()

        return _Model()

    class _Spec:
        method = "dflash"

    class _HFText:
        hc_count = 4
        hidden_size = 2048

    class _MC:
        hf_text_config = _HFText()
        dtype = torch.bfloat16

    class _Sched:
        max_num_batched_tokens = 64

    class _VCfg:
        speculative_config = _Spec()
        model_config = _MC()
        scheduler_config = _Sched()

    import unittest.mock as mock
    import vllm.distributed as dist

    class _PPG:
        def is_last_rank(self):
            return True

    model = _make_model()
    with mock.patch.object(dist, "get_pp_group", return_value=_PPG()):
        _dmtp_widen_mtp_hidden(model, _VCfg())
    buf = model.language_model.model._mtp_hidden_buffer
    assert buf is not None and tuple(buf.shape) == (64, 4 * 2048)
    assert buf.dtype == torch.bfloat16

    # method=mtp (stock path) must NOT be re-allocated by the plugin.
    class _SpecMtp(_Spec):
        method = "mtp"

    class _VCfgMtp(_VCfg):
        speculative_config = _SpecMtp()

    model2 = _make_model()
    with mock.patch.object(dist, "get_pp_group", return_value=_PPG()):
        _dmtp_widen_mtp_hidden(model2, _VCfgMtp())
    assert model2.language_model.model._mtp_hidden_buffer is None
