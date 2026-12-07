"""CPU tests for the DMTP draft port (r9700_vllm/spec/dmtp_draft.py).

Runs against the real checkpoint when present at ~/models/Piggy12-Qwen4-35B-A3B-dmtp
(684.5 MiB, sha256 in its .r9700-fetch.json); skips otherwise. No GPU needed:
the attention op is not constructed (build_attn=False), and every numerical
check compares the ported math against a reference computed straight from the
checkpoint tensors.

Run:  python3 -m pytest tests/test_dmtp_draft.py -v   (or directly)
"""

from __future__ import annotations

import json
import os
import struct

import torch

CKPT = os.path.expanduser("~/models/Piggy12-Qwen4-35B-A3B-dmtp")

import pytest

from r9700_vllm.spec.dmtp_draft import (
    EXPECTED_PARAMS,
    EXPECTED_TENSORS,
    DMTPDraftModel,
    load_dmtp_config,
)


def _header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


@pytest.fixture(scope="module")
def ckpt_or_skip():
    if not os.path.exists(os.path.join(CKPT, "model.safetensors")):
        pytest.skip(f"checkpoint not present at {CKPT}")
    return CKPT


@pytest.fixture(scope="module")
def model(ckpt_or_skip):
    # vLLM CustomOps (GemmaRMSNorm, ReplicatedLinear) need a current config;
    # same pattern as tests/test_dsv4_glue.py.
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    cfg = load_dmtp_config(os.path.join(ckpt_or_skip, "config.json"))
    with set_current_vllm_config(VllmConfig()):
        # ReplicatedLinear inside the selector/conv needs a TP group; world 1.
        import torch.distributed as dist

        if not dist.is_initialized():  # shared session guard (test_dmtp_spec too)
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0,
                distributed_init_method="tcp://127.0.0.1:29587", backend="gloo",
            )
            initialize_model_parallel(1)
        m = DMTPDraftModel(cfg, build_attn=False)
        from safetensors import safe_open

        with safe_open(os.path.join(ckpt_or_skip, "model.safetensors"), framework="pt") as f:
            loaded = m.load_weights((k, f.get_tensor(k).float()) for k in f.keys())
    return m, cfg, loaded


def test_weight_loading_complete(model):
    m, cfg, loaded = model
    assert len(loaded) == EXPECTED_TENSORS, f"loaded {len(loaded)} != {EXPECTED_TENSORS}"
    total = sum(p.numel() for p in m.parameters())
    assert total == EXPECTED_PARAMS, f"{total} params != {EXPECTED_PARAMS}"


def test_config_is_the_dmtp_export(ckpt_or_skip):
    cfg = load_dmtp_config(os.path.join(ckpt_or_skip, "config.json"))
    dc = cfg["dflash_config"]
    assert dc["target_layer_ids"] == [0, 10, 20, 30, 39]
    assert dc["mtp_t1_input_slot"] == 1
    assert int(dc["selector_rank"]) == 256 and int(dc["selector_top_k"]) == 16
    assert cfg["layer_types"].count("sliding_attention") == 4


def _rmsnorm_ref(x, w, eps=1e-6):
    """Plain RMSNorm with a plain weight (conditioner: zero-centered=false)."""
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()


def test_conditioner_matches_reference(model, ckpt_or_skip):
    from safetensors import safe_open

    m, _, _ = model
    with safe_open(os.path.join(ckpt_or_skip, "model.safetensors"), framework="pt") as f:
        w_norm = f.get_tensor("mtp_prefix_conditioner.norm.weight").float()
        w_down = f.get_tensor("mtp_prefix_conditioner.down_proj.weight").float()
        w_up = f.get_tensor("mtp_prefix_conditioner.proj.weight").float()

    torch.manual_seed(0)
    n, h = 4, 2048
    blocks = torch.randn(n, 8, h)
    hidden = torch.randn(n, h)
    out = m.mtp_prefix_conditioner(blocks, hidden)

    ref = _rmsnorm_ref(hidden, w_norm) @ w_down.T @ w_up.T
    expected = blocks.clone()
    expected[:, 1, :] += ref
    assert torch.allclose(out, expected, atol=1e-5), "conditioner residual mismatch"
    # Only slot 1 moves.
    for slot in (0, 2, 3, 4, 5, 6, 7):
        assert torch.equal(out[:, slot], blocks[:, slot])


def test_hc_mix_combine_matches_reference(model, ckpt_or_skip):
    """GatedResidual.mix/combine against the formula computed by hand from the
    checkpoint tensors: gate = sigmoid(W_up . silu(W_down . normed / hc) ),
    mixed = mean(gate * normed); injection = 2*sigmoid(W_inject . normed / hc)."""
    from safetensors import safe_open

    m, _, _ = model
    layer = m.layers[0]
    with safe_open(os.path.join(ckpt_or_skip, "model.safetensors"), framework="pt") as f:
        t = {
            k.split("attn_hc.")[1]: f.get_tensor(k).float()
            for k in f.keys()
            if k.startswith("layers.0.attn_hc.")
        }

    torch.manual_seed(1)
    n, hc_count, h = 3, m.hc_count, 2048
    hyper = torch.randn(n, hc_count * h)

    # Reference: per-branch zero-centered grouped norm (group = hidden_size),
    # computed flat [N, HC*H] like GatedResidual._normalize does.
    xg = hyper.view(n, hc_count, h).float()
    var = xg.square().mean(-1, keepdim=True)
    normed3 = xg * torch.rsqrt(var + 1e-6) * (t["hc_norm.weight"] + 1.0).view(1, hc_count, h)
    normed = normed3.flatten(1)

    gate = torch.sigmoid(
        torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(normed, t["input_mix_weight_down.weight"]) / hc_count),
            t["input_mix_weight_up.weight"],
        )
    ).view(n, hc_count, h)
    mixed_ref = (gate * normed3).mean(dim=1)

    mixed, residual = layer.attn_hc.mix(hyper)
    assert torch.allclose(mixed.float(), mixed_ref, atol=2e-3), "HC mix mismatch"

    block_out = torch.randn(n, h)
    combined = layer.attn_hc.combine(block_out, residual)
    inject = 2.0 * torch.sigmoid(
        torch.nn.functional.linear(normed3.flatten(1), t["block_inject_weight.weight"]) / hc_count
    )
    comb_ref = (xg + block_out.view(n, 1, h) * inject.unsqueeze(-1)).flatten(1)
    assert torch.allclose(combined.float(), comb_ref, atol=2e-3), "HC combine mismatch"


def test_selector_edge_scoring(model, ckpt_or_skip):
    """Pin the _score_edges contract the wiring will rely on: candidate_ids are
    [N, L, top_k] (per-slot top-k from the target head), output [N, L, P, C].
    The module's own forward is vLLM's (torch.compile-wrapped); what this port
    owns is that the checkpoint tensors land in it with these semantics."""
    from safetensors import safe_open
    from vllm.model_executor.models.qwen3_dflash2 import _score_edges

    m, _, _ = model
    sel = m.candidate_selector
    wproj = dict(sel.named_parameters())["hidden_projection.weight"]
    with safe_open(os.path.join(ckpt_or_skip, "model.safetensors"), framework="pt") as f:
        pred = f.get_tensor("candidate_selector.predecessor_codebook").float()
        succ = f.get_tensor("candidate_selector.successor_codebook").float()
        # The loaded module params must equal the checkpoint tensors.
        assert torch.equal(sel.predecessor_codebook.data.float(), pred)
        assert torch.equal(sel.successor_codebook.data.float(), succ)

    torch.manual_seed(2)
    n, top_k, h = 2, sel.top_k, 2048
    cand = torch.randint(0, 248320, (n, 7, top_k))  # [N, L, K] per-slot candidates
    unary = torch.randn(n, 7, top_k)  # score[b,e,p,c] = unary[b,e,c] + <...>
    hidden = torch.randn(n, 7, h)
    anchor = torch.randint(0, 248320, (n,))

    hproj = torch.nn.functional.linear(hidden.float(), wproj.float())
    scores = _score_edges(pred, succ, cand, unary, hproj, anchor, top_k)
    assert scores.shape == (n, 7, top_k, top_k), scores.shape

    # Spot-check one entry against the formula by hand:
    # score[b,l,p,c] = unary[b,l,c] + <pred[anchor or cand[l-1,p]] * hproj[b,l], succ[cand[l,c]]>
    b, l, p, c = 1, 3, 2, 5
    pred_id = int(anchor[b]) if l == 0 else int(cand[b, l - 1, p])
    manual = float(unary[b, l, c]) + float(
        ((pred[pred_id] * hproj[b, l]) * succ[int(cand[b, l, c])]).sum()
    )
    assert abs(float(scores[b, l, p, c]) - manual) < 1e-2, "edge score formula mismatch"


def test_fc_and_hidden_norm_shapes(model):
    m, _, _ = model
    w = dict(m.named_parameters())
    assert tuple(w["fc.weight"].shape) == (2048, 5 * 2048)
    assert tuple(w["hidden_norm.weight"].shape) == (2048,)
    # hidden_norm is zero-centered: reference uses (1 + weight).
    torch.manual_seed(3)
    feats = torch.randn(2, 5 * 2048)
    out = m.project_target_hidden(feats)
    x = torch.nn.functional.linear(feats, w["fc.weight"].float()).float()
    ref = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (w["hidden_norm.weight"].float() + 1.0)
    assert torch.allclose(out.float(), ref, atol=2e-3), "fc+hidden_norm mismatch"


def test_conv_param_shapes_match_checkpoint(model):
    w = dict(model[0].named_parameters())
    for side in ("attention_conv", "mlp_conv"):
        assert tuple(w[f"layers.0.{side}.base_kernel"].shape) == (2, 2, 2048)
        # kernel_projection: ReplicatedLinear(2048 -> 2*taps*num_groups=512)
        assert tuple(w[f"layers.0.{side}.kernel_projection.weight"].shape) == (512, 2048)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_output_gate_applies_pre_o_proj():
    """BOOT-3 regression: the real config has q_size (16*256=4096) != hidden
    (2048); gating post-o_proj only worked by shape coincidence. The fork gates
    the PRE-o_proj attention output (dflash_base.py apply_attention_output)."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from r9700_vllm.spec.dmtp_draft import DMTPAttention

    torch.manual_seed(0)
    hidden, heads, hd = 64, 2, 64  # q_size = 128 != hidden on purpose
    with set_current_vllm_config(VllmConfig()):
        m = DMTPAttention(hidden_size=hidden, num_heads=heads, head_dim=hd,
                           build_attn=False)
    assert m.output_gate_proj is not None
    # Stub the attention op: constant attn output so the composition is checkable.
    m.attn = lambda q, k, v: torch.full_like(q, 0.5)
    n, seq = 2, 3
    positions = torch.arange(seq).unsqueeze(0).expand(n, seq)
    hs = torch.randn(n, seq, hidden)
    with torch.no_grad():
        out = m(positions, hs)
        gate = m.output_gate_proj(hs)
        ref = torch.nn.functional.linear(
            0.5 * torch.sigmoid(gate), m.o_proj.weight)
    assert out.shape == (n, seq, hidden)
    assert torch.allclose(out, ref, atol=1e-5)
