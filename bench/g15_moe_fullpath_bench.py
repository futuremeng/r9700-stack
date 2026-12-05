#!/usr/bin/env python3
"""G15: full-path R9700Mxfp4Experts.apply() timing at PRODUCTION TP4 shapes.

The old g15_moe_microbench.py used TP1 shapes (inter=512); production shards inter to 128/rank
(confirmed by the conversion log: w13=(256, 256, 2048)). This bench calls the real apply() with
production layout (fragment-permuted packed weights + packed e8m0 scales) and times it under CUDA
graph capture so launch overhead doesn't pollute the number.

Answers: what fraction of the 9.2 ms ITL is routed-expert MoE?

usage: LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu \
       ~/venv-r9700/bin/python3 bench/g15_moe_fullpath_bench.py [--rows M]
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from r9700_vllm.quant.nvfp4 import quantize_mxfp4_search
from r9700_vllm.moe import prep
from r9700_vllm.moe.experts import R9700Mxfp4Experts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

# Production shapes at TP=4 (Qwen4-35B-A3B-FP8)
HIDDEN = 2048
INTER_PER_RANK = 128          # 512 / TP4
N1 = 2 * INTER_PER_RANK       # gate_up fused rows = 256
K1 = HIDDEN                   # 2048
N2 = HIDDEN                   # down output = 2048
K2 = INTER_PER_RANK           # down input = 128
E = 256
TOPK = 8


def build_weights():
    """Synthetic MXFP4 weights in the exact layout apply() consumes."""
    dev = "cuda"
    # gate_up: [E, N1, K1] bf16 -> packed [E, N1, K1/2] u8 + e8m0 [E, N1, K1/32]
    w13_bf16 = torch.randn(E, N1, K1, device=dev) * 0.05
    w2_bf16 = torch.randn(E, K2 if False else K2, N2, device=dev).transpose(1, 2).contiguous()  # placeholder
    # w2 in vLLM layout is [E, hidden, inter] = [E, N2, K2]? apply passes w2 to moe_gemm with (N2, K2) dims.
    # _dims(w2_scale) returns (N2, K2); pack_scales_gpu expects scale [E, N, K/32].
    # So build w2 as [E, N2, K2] = [E, 2048, 128].
    w2_bf16 = torch.randn(E, N2, K2, device=dev) * 0.05

    packed13 = torch.empty((E, N1, K1 // 2), dtype=torch.uint8, device=dev)
    e8_13 = torch.empty((E, N1, K1 // 32), dtype=torch.uint8, device=dev)
    packed2 = torch.empty((E, N2, K2 // 2), dtype=torch.uint8, device=dev)
    e8_2 = torch.empty((E, N2, K2 // 32), dtype=torch.uint8, device=dev)

    for e in range(E):
        p, s = quantize_mxfp4_search(w13_bf16[e])
        packed13[e], e8_13[e] = p, s
        p, s = quantize_mxfp4_search(w2_bf16[e])
        packed2[e], e8_2[e] = p, s

    # Production prep: fragment permute + scale pack (same as _prep_mxfp4 / our conversion)
    w13 = prep.permute_in_place(packed13.data).view(torch.int32) if False else None
    w13t = prep.permute_in_place(packed13.data)   # returns viewed int32 [E, -1]
    w2t = prep.permute_in_place(packed2.data)
    s13 = prep.pack_scales_gpu(e8_13, torch.device("cuda"))
    s2 = prep.pack_scales_gpu(e8_2, torch.device("cuda"))
    return w13t, w2t, s13, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2, help="M: tokens per step (MTP=1 verify = 2)")
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    torch.cuda.set_device(0)
    dev = "cuda"
    M = args.rows

    print(f"Building synthetic MXFP4 weights (E={E}, N1={N1}, K1={K1}, N2={N2}, K2={K2})...")
    w1, w2, s13, s2 = build_weights()
    torch.cuda.synchronize()

    # Bare instance: w1_scale/w2_scale are properties reading quant_config; provide a mock
    class QC:
        pass
    qc = QC()
    qc.w1_scale = s13
    qc.w2_scale = s2
    exp = object.__new__(R9700Mxfp4Experts)
    exp.quant_config = qc
    exp.fold = (False, False)
    exp.nv = None

    hidden = torch.randn(M, HIDDEN, device=dev, dtype=torch.bfloat16)
    topk_ids = torch.randint(0, E, (M, TOPK), device=dev, dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn(M, TOPK, device=dev), dim=-1)
    output = torch.empty(M, HIDDEN, device=dev, dtype=torch.bfloat16)

    def call():
        exp.apply(output, hidden, w1, w2, topk_weights, topk_ids, MoEActivation.SILU,
                  E, None, None, None, None, None, None, False)

    # Warmup (also JITs any lazy paths)
    for _ in range(10):
        call()
    torch.cuda.synchronize()

    # CUDA graph capture: true GPU time without launch overhead
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        call()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()

    import time
    t0 = time.perf_counter()
    for _ in range(args.iters):
        g.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / args.iters * 1e6

    numel = M * TOPK
    # Weight bytes actually read: up to numel distinct experts, each gate_up [N1,K1] + down [N2,K2] at 4 bit + scales
    per_expert_bytes = (N1 * K1 + N2 * K2) // 2 + (N1 * K1 // 32 + N2 * K2 // 32)
    read_bytes = min(numel, E) * per_expert_bytes
    floor_us_600 = read_bytes / 600e9 * 1e6

    print(f"\nM={M} rows (numel={numel}): apply() = {us:.1f} us/layer under graph replay")
    print(f"  x40 layers = {us*40/1000:.2f} ms/step (+ MTP draft layer ~{us/1000:.3f} ms)")
    print(f"  weight-read floor @600 GB/s: {read_bytes/1e6:.2f} MB -> {floor_us_600:.1f} us "
          f"(efficiency {floor_us_600/us*100:.0f}%)")
    print(f"  as fraction of 9.2 ms ITL: {us*40/1000/9.2*100:.0f}%")

    # ---- shared expert (same shapes, dense MXFP4 linear path, one per layer) ----
    bench_shared(M, args.iters)


def bench_shared(M, iters):
    import time
    from r9700_vllm.moe import shared as SH
    from r9700_vllm.kernels import moe as KM

    dev = "cuda"
    # dense MXFP4 linear layout: same fragment permute + packed scales, single matrix (E=1)
    p13 = torch.empty((1, N1, K1 // 2), dtype=torch.uint8, device=dev)
    e13 = torch.empty((1, N1, K1 // 32), dtype=torch.uint8, device=dev)
    p2 = torch.empty((1, N2, K2 // 2), dtype=torch.uint8, device=dev)
    e2 = torch.empty((1, N2, K2 // 32), dtype=torch.uint8, device=dev)
    for src_p, src_e, shape in ((p13, e13, (N1, K1)), (p2, e2, (N2, K2))):
        w = torch.randn(*shape, device=dev) * 0.05
        p, s = quantize_mxfp4_search(w)
        src_p[0], src_e[0] = p, s
    wq1 = prep.permute_in_place(p13.data)
    wq2 = prep.permute_in_place(p2.data)
    wsr1 = prep.pack_scales_gpu(e13, torch.device(dev))
    wsr2 = prep.pack_scales_gpu(e2, torch.device(dev))
    wg = torch.randn(K1, device=dev, dtype=torch.bfloat16) * 0.02

    x = torch.randn(M, K1, device=dev, dtype=torch.bfloat16)

    def call():
        return SH.shared_expert(x, wq1, wsr1, wq2, wsr2, wg, N1, K1, N2, K2, False, False)

    for _ in range(10):
        call()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = call()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / iters * 1e6
    print(f"\nshared expert M={M}: {us:.1f} us/layer -> x40 = {us*40/1000:.2f} ms/step "
          f"({us*40/1000/9.2*100:.0f}% of ITL)")


if __name__ == "__main__":
    main()