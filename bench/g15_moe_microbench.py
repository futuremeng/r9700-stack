#!/usr/bin/env python3
"""G15 MoE kernel microbenchmark: isolate r9k_moe_mxfp4a8 at batch=1 decode dimensions.

Measures actual kernel execution time for one MoE layer's gate_up and down GEMMs,
compared against theoretical bandwidth-bound time. Runs on a single GPU without TP.

usage: python3 bench/g15_moe_microbench.py [--iters N] [--warmup N]

Dimensions match Qwen4-35B-A3B-FP8 per-card at TP=4:
  hidden=2048, moe_inter=512, experts=256, active=8+1shared
  Per expert: gate_up [2*512, 2048] = [1024, 2048], down [2048, 512]
  At batch=1 decode: numel = 8 (one token x 8 active experts)
"""
import argparse
import ctypes
import os
import sys
import time

import torch

# Add repo to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from r9700_vllm.kernels import moe as K

def main():
    parser = argparse.ArgumentParser(description="G15 MoE kernel microbenchmark")
    parser.add_argument("--iters", type=int, default=200, help="Number of timed iterations")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    parser.add_argument("--device", type=int, default=0, help="GPU device index")
    args = parser.parse_args()

    dev = f"cuda:{args.device}"
    torch.cuda.set_device(args.device)

    # Qwen4-35B-A3B dimensions (per card at TP=4)
    HIDDEN = 2048
    MOE_INTER = 512
    NUM_EXPERTS = 256
    ACTIVE_EXPERTS = 8
    TOPK = ACTIVE_EXPERTS  # 8 active per token

    # gate_up: N = 2 * MOE_INTER (gated: gate + up halves), K = HIDDEN
    GATE_UP_N = 2 * MOE_INTER   # 1024
    GATE_UP_K = HIDDEN           # 2048

    # down: N = HIDDEN, K = MOE_INTER
    DOWN_N = HIDDEN              # 2048
    DOWN_K = MOE_INTER           # 512

    # At batch=1 decode: numel = topk * 1 = 8 rows total across all active experts
    NUMEL = TOPK  # 8 routed rows for one token

    print(f"=== G15 MoE Kernel Microbenchmark ===")
    print(f"Device: {dev} ({torch.cuda.get_device_name(args.device)})")
    print(f"Dimensions: hidden={HIDDEN}, moe_inter={MOE_INTER}, experts={NUM_EXPERTS}/{ACTIVE_EXPERTS}")
    print(f"  gate_up: N={GATE_UP_N}, K={GATE_UP_K}")
    print(f"  down:    N={DOWN_N}, K={DOWN_K}")
    print(f"  numel (batch=1 decode): {NUMEL}")
    print(f"  iters: {args.iters}, warmup: {args.warmup}")
    print()

    # --- Allocate dummy weights in MXFP4 format ---
    # wq: [E, N/16 * K/16 * 32] int32 (fragment order)
    # wsr: [E, K/32 + 1, N] uint8 (packed scales)
    E = NUM_EXPERTS

    # Create random weights in the expected format
    gate_up_wq_size = (GATE_UP_N // 16) * (GATE_UP_K // 16) * 32
    down_wq_size = (DOWN_N // 16) * (DOWN_K // 16) * 32

    gate_up_wq = torch.randint(0, 256, (E, gate_up_wq_size), dtype=torch.uint8, device=dev).view(torch.int32)
    down_wq = torch.randint(0, 256, (E, down_wq_size), dtype=torch.uint8, device=dev).view(torch.int32)

    # Scales: [E, K/32 + 1, N] uint8
    gate_up_ws = torch.randint(120, 130, (E, GATE_UP_K // 32 + 1, GATE_UP_N), dtype=torch.uint8, device=dev)
    down_ws = torch.randint(120, 130, (E, DOWN_K // 32 + 1, DOWN_N), dtype=torch.uint8, device=dev)

    # Compute estride (bytes per expert in the wq tensor)
    gate_up_estride = gate_up_wq.element_size() * gate_up_wq.shape[1]
    down_estride = down_wq.element_size() * down_wq.shape[1]

    # Create Mxfp4Experts objects
    gate_up_experts = K.Mxfp4Experts(gate_up_wq, gate_up_ws, GATE_UP_N, GATE_UP_K)
    down_experts = K.Mxfp4Experts(down_wq, down_ws, DOWN_N, DOWN_K)

    # --- Create activation tensors (fp8 quantized input) ---
    # a_q: [numel, K] fp8_e4m3, a_s: [numel] fp32 scale per row
    a_q_gate = torch.randint(0, 256, (NUMEL, GATE_UP_K), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    a_s_gate = torch.ones(NUMEL, dtype=torch.float32, device=dev)

    a_q_down = torch.randint(0, 256, (NUMEL, DOWN_K), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    a_s_down = torch.ones(NUMEL, dtype=torch.float32, device=dev)

    # Output buffers
    out_gate = torch.empty((NUMEL, GATE_UP_N), dtype=torch.bfloat16, device=dev)
    out_down = torch.empty((NUMEL, DOWN_N), dtype=torch.bfloat16, device=dev)

    # --- Create routing tables (moe_align_block_size output format) ---
    # sorted_ids: [numel] int32 -- which row goes to which position
    # expert_ids: [max_blocks] int32 -- which expert each block belongs to
    # ntpp: [E] int32 -- number of tokens per expert (padded to block)
    blk = K.MOE_BLOCK  # 16

    # Simple routing: distribute NUMEL rows across ACTIVE_EXPERTS experts
    # For decode batch=1, each expert gets at most 1 row typically
    sorted_ids = torch.arange(NUMEL, dtype=torch.int32, device=dev)
    
    # Expert assignment: first ACTIVE_EXPERTS experts get one row each (simplest case)
    expert_assign = torch.zeros(NUMEL, dtype=torch.int32, device=dev)
    for i in range(min(NUMEL, E)):
        expert_assign[i] = i % E

    # ntpp: tokens per expert (padded to block size)
    ntpp = torch.zeros(E, dtype=torch.int32, device=dev)
    for e in range(E):
        count = (expert_assign == e).sum().item()
        if count > 0:
            ntpp[e] = ((count + blk - 1) // blk) * blk

    # expert_ids and sorted_ids need to be in block-aligned order
    # For simplicity, use identity-like tables since we're just measuring kernel time
    max_blocks = min(ntpp.numel(), (NUMEL + blk - 1) // blk + min(NUMEL, E))
    
    # Build proper align tables
    expert_ids_buf = torch.zeros(max_blocks, dtype=torch.int32, device=dev)
    sorted_ids_buf = torch.zeros(NUMEL, dtype=torch.int32, device=dev)
    ntpp_buf = torch.zeros(E, dtype=torch.int32, device=dev)

    # Simple: assign rows 0..NUMEL-1 to experts 0..ACTIVE_EXPERTS-1 round-robin
    pos = 0
    block_idx = 0
    for e in range(min(ACTIVE_EXPERTS, E)):
        rows_for_e = max(1, NUMEL // ACTIVE_EXPERTS)
        if pos >= NUMEL:
            break
        actual = min(rows_for_e, NUMEL - pos)
        padded = ((actual + blk - 1) // blk) * blk
        ntpp_buf[e] = padded
        for r in range(actual):
            sorted_ids_buf[pos + r] = pos + r
        if block_idx < max_blocks:
            expert_ids_buf[block_idx] = e
            block_idx += 1
        # Fill padding blocks with same expert
        while padded > actual and block_idx < max_blocks:
            expert_ids_buf[block_idx] = e
            block_idx += 1
            padded -= blk
        pos += actual

    topk_w = torch.ones(NUMEL, dtype=torch.float32, device=dev)

    # --- Warmup ---
    print(f"Warmup ({args.warmup} iterations)...")
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(args.warmup):
        K.moe_gemm(a_q_gate, a_s_gate, gate_up_experts, out_gate,
                   sorted_ids_buf, expert_ids_buf, ntpp_buf, NUMEL, 1,
                   topk_w=topk_w, WV=2, SK=4, NPW=2, MT=1)
        K.moe_gemm(a_q_down, a_s_down, down_experts, out_down,
                   sorted_ids_buf, expert_ids_buf, ntpp_buf, NUMEL, 1,
                   topk_w=topk_w, WV=2, SK=4, NPW=2, MT=1)
    torch.cuda.synchronize()

    # --- Timed gate_up GEMM ---
    print(f"\n--- Gate-Up GEMM (N={GATE_UP_N}, K={GATE_UP_K}, numel={NUMEL}) ---")
    
    # Use CUDA events for accurate GPU timing
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]

    torch.cuda.synchronize()
    for i in range(args.iters):
        start_events[i].record()
        K.moe_gemm(a_q_gate, a_s_gate, gate_up_experts, out_gate,
                   sorted_ids_buf, expert_ids_buf, ntpp_buf, NUMEL, 1,
                   topk_w=topk_w, WV=2, SK=4, NPW=2, MT=1)
        end_events[i].record()
    torch.cuda.synchronize()

    gate_times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    gate_med = sorted(gate_times)[len(gate_times) // 2]
    gate_mean = sum(gate_times) / len(gate_times)
    gate_p10 = sorted(gate_times)[len(gate_times) // 10]
    gate_p90 = sorted(gate_times)[9 * len(gate_times) // 10]

    print(f"  median: {gate_med:.3f} ms")
    print(f"  mean:   {gate_mean:.3f} ms")
    print(f"  p10-p90: [{gate_p10:.3f}, {gate_p90:.3f}] ms")

    # Theoretical bandwidth time for gate_up
    # Weight bytes per expert: N * K / 2 (4-bit packed) + scales
    weight_bytes_per_expert = GATE_UP_N * GATE_UP_K // 2 + (GATE_UP_K // 32 + 1) * GATE_UP_N
    active_weight_bytes = ACTIVE_EXPERTS * weight_bytes_per_expert
    # At TP=4, each card handles N/4 or K/4 -- but the kernel sees full N,K per expert
    # Actually in this model the experts are NOT split across TP for MoE (each card has all experts)
    # Wait -- need to check. For Qwen4 with TP=4 and 256 experts:
    # If experts are replicated: each card reads all active weights = full amount
    # If experts are partitioned: each card reads 1/4
    # From the notes: "MoE weight read/card/step (TP4): 280 MiB" which is total/4
    # So experts ARE split across TP. But the kernel call sees per-card dimensions.
    # Let me recalculate with TP=4 splitting:
    # Actually the moe_gemm call uses the FULL expert weights on each card for the routed experts.
    # The TP splitting happens at a higher level (expert parallelism or tensor parallelism within FFN).
    # For this microbenchmark, we measure what the kernel actually does with these dimensions.
    
    bw_peak = 640e9  # bytes/s (R9700 estimate)
    theo_gate_ms = active_weight_bytes / bw_peak * 1000
    
    print(f"  Weight data: {active_weight_bytes/1024/1024:.1f} MiB ({ACTIVE_EXPERTS} experts x {weight_bytes_per_expert/1024:.0f} KiB)")
    print(f"  Theoretical min (at peak BW): {theo_gate_ms:.3f} ms")
    print(f"  Efficiency: {theo_gate_ms/gate_med*100:.1f}% of peak BW")

    # --- Timed down GEMM ---
    print(f"\n--- Down GEMM (N={DOWN_N}, K={DOWN_K}, numel={NUMEL}) ---")
    
    torch.cuda.synchronize()
    for i in range(args.iters):
        start_events[i].record()
        K.moe_gemm(a_q_down, a_s_down, down_experts, out_down,
                   sorted_ids_buf, expert_ids_buf, ntpp_buf, NUMEL, 1,
                   topk_w=topk_w, WV=2, SK=4, NPW=2, MT=1)
        end_events[i].record()
    torch.cuda.synchronize()

    down_times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    down_med = sorted(down_times)[len(down_times) // 2]
    down_mean = sum(down_times) / len(down_times)

    print(f"  median: {down_med:.3f} ms")
    print(f"  mean:   {down_mean:.3f} ms")

    weight_bytes_down = ACTIVE_EXPERTS * (DOWN_N * DOWN_K // 2 + (DOWN_K // 32 + 1) * DOWN_N)
    theo_down_ms = weight_bytes_down / bw_peak * 1000
    print(f"  Weight data: {weight_bytes_down/1024/1024:.1f} MiB")
    print(f"  Theoretical min: {theo_down_ms:.3f} ms")
    print(f"  Efficiency: {theo_down_ms/down_med*100:.1f}% of peak BW")

    # --- Full MoE layer estimate ---
    print(f"\n--- Full MoE Layer Estimate (gate_up + down) ---")
    layer_ms = gate_med + down_med
    print(f"  One layer: {layer_ms:.3f} ms")
    print(f"  40 layers: {layer_ms * 40:.2f} ms/step (MoE only)")
    print(f"  Implied tok/s from MoE alone: {1000/(layer_ms*40):.0f}")
    print()

    # --- Compare with measured end-to-end ---
    e2e_step = 9.5  # ms, measured ITL
    moe_share_est = layer_ms * 40
    print(f"--- Comparison with End-to-End Measurement ---")
    print(f"  Measured step time: {e2e_step:.1f} ms")
    print(f"  MoE kernel estimate: {moe_share_est:.2f} ms ({moe_share_est/e2e_step*100:.0f}% of step)")
    print(f"  Non-MoE overhead:   {e2e_step - moe_share_est:.2f} ms")
    print()

    if moe_share_est > e2e_step * 0.5:
        print("  => MoE IS the dominant cost. Kernel optimization is the priority.")
    elif moe_share_est < e2e_step * 0.2:
        print("  => MoE is NOT dominant. Look elsewhere (AR, dispatch, engine).")
    else:
        print("  => MoE is significant but not sole bottleneck. Multiple targets needed.")

    # --- Batch size sweep ---
    print(f"\n--- Batch Size Sweep (gate_up only) ---")
    print(f"{'numel':>6} {'median ms':>10} {'theo ms':>8} {'eff%':>6}")
    for batch in [1, 2, 4, 8, 16, 32]:
        n = batch * TOPK
        if n > sorted_ids_buf.shape[0]:
            # Need larger buffers -- skip for now
            print(f"{n:>6} {'(skip)':>10}")
            continue
        
        # Quick timing with fewer iters
        torch.cuda.synchronize()
        times = []
        for _ in range(20):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            K.moe_gemm(a_q_gate[:n], a_s_gate[:n], gate_up_experts, out_gate[:n],
                       sorted_ids_buf[:n], expert_ids_buf, ntpp_buf, n, 1,
                       topk_w=topk_w[:n], WV=2, SK=4, NPW=2, MT=1)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
        
        med = sorted(times)[len(times)//2]
        wb = ACTIVE_EXPERTS * weight_bytes_per_expert  # same weights regardless of batch
        th = wb / bw_peak * 1000
        eff = th / med * 100 if med > 0 else 0
        print(f"{n:>6} {med:>10.3f} {th:>8.3f} {eff:>5.1f}%")

    print("\nDone.")

if __name__ == "__main__":
    main()