"""Measure production TRITON Fp8 block MoE kernel cost at decode shapes.

Calls invoke_fused_moe_triton_kernel directly with production shapes to get real per-layer cost.
Only measures the gate_up (w13) GEMM since that's the dominant cost and has a simpler calling convention.

Usage:
    LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu \
    ~/venv-r9700/bin/python3 bench/g15_triton_moe_bench.py
"""
import os, sys, time
os.environ.setdefault("VLLM_USE_TRITON_FLASH_ATTN", "0")
import torch

HIDDEN = 2048
MOE_INTER_PER_RANK = 128   # 512 / TP4
NUM_EXPERTS = 256
TOP_K = 8
BLOCK_SHAPE = [128, 128]

def bench_gate_up(num_tokens):
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        invoke_fused_moe_triton_kernel, try_get_optimal_moe_config,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    import triton.language as tl

    E, N, K = NUM_EXPERTS, MOE_INTER_PER_RANK, HIDDEN
    w13 = (torch.randn(E, 2*N, K, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    s13 = torch.ones(E, (2*N)//BLOCK_SHAPE[0], K//BLOCK_SHAPE[1], device="cuda", dtype=torch.float32) * 0.01

    A_bf16 = torch.randn(num_tokens, K, device="cuda", dtype=torch.bfloat16)
    a_scale = torch.ones(num_tokens, 1, device="cuda", dtype=torch.float32) * 0.01
    A_fp8 = (A_bf16.float() / a_scale).clamp(-127, 127).to(torch.float8_e4m3fn)

    topk_ids = torch.randint(0, E, (num_tokens, TOP_K), device="cuda", dtype=torch.int32)
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, 128, E)

    config = try_get_optimal_moe_config(w13.shape, w13.shape, TOP_K, "fp8", num_tokens*TOP_K, BLOCK_SHAPE)
    C = torch.empty(num_tokens, TOP_K, N, device="cuda", dtype=torch.bfloat16)

    # Warmup
    for _ in range(5):
        invoke_fused_moe_triton_kernel(
            A_fp8, w13, C, a_scale, s13, None,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            False, TOP_K, config, compute_type=tl.bfloat16,
            use_fp8_w8a8=True, use_int8_w8a8=False,
            use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=False, block_shape=BLOCK_SHAPE,
        )
    torch.cuda.synchronize()

    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        invoke_fused_moe_triton_kernel(
            A_fp8, w13, C, a_scale, s13, None,
            sorted_token_ids, expert_ids, num_tokens_post_padded,
            False, TOP_K, config, compute_type=tl.bfloat16,
            use_fp8_w8a8=True, use_int8_w8a8=False,
            use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=False, block_shape=BLOCK_SHAPE,
        )
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    if not torch.cuda.is_available():
        print("ERROR: no CUDA/HIP device"); sys.exit(1)
    dev = torch.cuda.get_device_name(0)
    print(f"Triton Fp8 Block MoE gate_up Benchmark ({dev})")
    print(f"E={NUM_EXPERTS}, N_inter/rank={MOE_INTER_PER_RANK}, K={HIDDEN}, top_k={TOP_K}")
    print()

    for rows in [1, 2]:
        us = bench_gate_up(rows)
        per_step_ms = us * 40 / 1000
        # Weight bytes read: active experts * (gate_up size). With random routing ~all E are hit.
        # But with top_k=8 and rows<=2, at most rows*top_k distinct experts are touched.
        eff_experts = min(rows * TOP_K, NUM_EXPERTS)
        weight_bytes = eff_experts * (2 * MOE_INTER_PER_RANK * HIDDEN)  # fp8 = 1 byte
        floor_us = weight_bytes / 600e9 * 1e6
        print(f"  rows={rows}: gate_up={us:.1f} us/layer -> x40 = {per_step_ms:.2f} ms/step")
        print(f"    theoretical @600 GB/s: {eff_experts} experts, {weight_bytes/1e6:.2f} MB -> {floor_us:.1f} us")
        print(f"    efficiency vs floor: {floor_us/us*100:.0f}%")

if __name__ == "__main__":
    main()