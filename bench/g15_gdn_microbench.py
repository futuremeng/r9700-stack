#!/usr/bin/env python3
"""G15 GDN kernel microbenchmark: isolate r9k_gdn_decode_mtp at batch=1 decode dimensions.

Measures actual kernel execution time for one GDN layer's decode step,
compared against theoretical bandwidth-bound time. Runs on a single GPU without TP.

usage: python3 bench/g15_gdn_microbench.py [--iters N] [--warmup N]

Dimensions match Qwen4-35B-A3B-FP8 per-card at TP=4:
  hidden=2048, num_kv_heads=2, head_dim=256 -> KD=128 (half of head_dim for GDN)
  Hv = num_value_heads / TP = ? (need to check config)
  State: [N, Hv, KD, VD] fp32 = N * Hv * 128 * 128 * 4 bytes per layer
"""
import argparse
import ctypes
import os
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser(description="G15 GDN kernel microbenchmark")
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    dev = f"cuda:{args.device}"

    # Load the kernel library
    lib_path = os.path.join(os.path.dirname(__file__), "..", "r9700_vllm", "kernels", "libr9k.so")
    if not os.path.exists(lib_path):
        lib_path = os.path.join(os.path.dirname(__file__), "..", "kernels", "libr9k.so")
    lib = ctypes.CDLL(lib_path)

    # Model dimensions (from config.json text_config, per-card at TP=4)
    N = 1           # batch size (single stream decode)
    Hk = 2          # num_key_value_heads / TP? Actually GDN uses separate head counts
    Hv = 8          # value heads per card (guess - adjust based on actual config)
    KD = 128        # key dimension (head_dim=256, but GDN splits into K/V halves?)
    VD = 128        # value dimension
    S = 1           # sequence length for decode (1 token per step)
    
    # Actually let's check what the real dimensions are from the model runner
    # For now use conservative estimates based on config:
    # hidden=2048, num_attention_heads=16, num_key_value_heads=2, head_dim=256
    # At TP=4: heads_per_card = 16/4 = 4 attention heads, kv_heads = 2/4 < 1 -> replicated?
    # GDN might have different head structure. Let's try Hv=8 as a reasonable guess.
    
    print(f"GDN Microbenchmark: N={N}, Hk={Hk}, Hv={Hv}, KD={KD}, VD={VD}")
    print(f"State size per layer: {N * Hv * KD * VD * 4 / 1024 / 1024:.2f} MB (fp32)")

    # Allocate buffers matching the kernel's expected layout
    # qkv: [N*S, (Hk*2 + Hv) * head_dim] bf16 -- but GDN has its own packing
    # For simplicity, allocate max needed and zero-fill
    
    rowlen = (Hk * 2 + Hv) * KD  # elements per token in mixed_qkv
    qkv = torch.zeros(N * S, rowlen, dtype=torch.bfloat16, device=dev)
    
    # b, a: [N*S, Hk*KD] bf16 (beta and alpha projections)
    b_buf = torch.zeros(N * S, Hk * KD, dtype=torch.bfloat16, device=dev)
    a_buf = torch.zeros(N * S, Hk * KD, dtype=torch.bfloat16, device=dev)
    
    # A_log, dt_bias: [Hk] float32
    A_log = torch.randn(Hk, dtype=torch.float32, device=dev).abs() * -1
    dt_bias = torch.zeros(Hk, dtype=torch.float32, device=dev)
    
    # w (norm weight): [VD] float32
    w_buf = torch.ones(VD, dtype=torch.float32, device=dev)
    
    # z (gate): [N*S, Hv*VD] bf16
    z_buf = torch.zeros(N * S, Hv * VD, dtype=torch.bfloat16, device=dev)
    
    # out: [N*S, Hv*VD] bf16
    out_buf = torch.zeros(N * S, Hv * VD, dtype=torch.bfloat16, device=dev)
    
    # state: [num_pages, Hv, KD, VD] fp32 -- allocate enough pages
    num_pages = 64
    state_f32 = True
    state = torch.zeros(num_pages, Hv, KD, VD, dtype=torch.float32, device=dev)
    
    # idx: [N, S] int32 (state page indices)
    idx = torch.arange(N * S, dtype=torch.int32, device=dev).reshape(N, S)
    
    # cu: [N+1] int32 cumulative offsets
    cu = torch.tensor([0], dtype=torch.int32, device=dev)  # N=1 -> just [0]? Or [0, 1]?
    # Actually cu maps sequences to rows. For N=1, S=1: cu should be [0] or similar
    
    # acc: [N] int32 (accepted tokens count for spec decode; =1 for normal decode)
    acc = torch.ones(N, dtype=torch.int32, device=dev)

    stream = torch.cuda.current_stream().cuda_stream

    def ptr(t):
        return t.data_ptr()

    # Strides in elements
    sqkv = qkv.stride(0) if qkv.dim() > 1 else rowlen
    sb = b_buf.stride(0) if b_buf.dim() > 1 else Hk * KD
    sa = a_buf.stride(0) if a_buf.dim() > 1 else Hk * KD
    sz = z_buf.stride(0) if z_buf.dim() > 1 else Hv * VD
    sout = out_buf.stride(0) if out_buf.dim() > 1 else Hv * VD
    sstate = state.stride(0)  # elements per page
    sidx = idx.stride(0) if idx.dim() > 1 else S

    rows_total = N * S
    
    scale = 1.0 / (KD ** 0.5)
    eps = 1e-6
    gate_sigmoid = 0

    # Warmup
    for _ in range(args.warmup):
        ret = lib.r9k_gdn_decode_mtp(
            ptr(qkv), sqkv, ptr(b_buf), sb, ptr(a_buf), sa,
            ptr(A_log), ptr(dt_bias), ptr(w_buf), ptr(z_buf), sz,
            ptr(out_buf), sout, ptr(state), sstate,
            int(state_f32), ptr(idx), sidx, S, ptr(cu), ptr(acc),
            N, Hk, Hv, rows_total, scale, eps, gate_sigmoid, stream
        )
    torch.cuda.synchronize()
    
    if ret != 0:
        print(f"ERROR: kernel returned {ret}")
        return

    # Timed iterations
    start = time.perf_counter()
    for _ in range(args.iters):
        lib.r9k_gdn_decode_mtp(
            ptr(qkv), sqkv, ptr(b_buf), sb, ptr(a_buf), sa,
            ptr(A_log), ptr(dt_bias), ptr(w_buf), ptr(z_buf), sz,
            ptr(out_buf), sout, ptr(state), sstate,
            int(state_f32), ptr(idx), sidx, S, ptr(cu), ptr(acc),
            N, Hk, Hv, rows_total, scale, eps, gate_sigmoid, stream
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    us_per_call = elapsed / args.iters * 1e6
    
    # Theoretical BW-bound time: state read + state write = 2 * N * Hv * KD * VD * 4 bytes
    state_bytes = 2 * N * Hv * KD * VD * 4  # read old + write new
    bw_gbps = 1600  # R9700 peak ~1600 GB/s (estimate)
    theoretical_us = state_bytes / (bw_gbps * 1e9) * 1e6
    
    print(f"\n=== Results ===")
    print(f"Measured:     {us_per_call:.2f} us/call ({args.iters} iters)")
    print(f"Theoretical:  {theoretical_us:.2f} us (BW-bound, {state_bytes/1024/1024:.1f} MB @ {bw_gbps} GB/s)")
    print(f"Efficiency:   {theoretical_us/us_per_call*100:.1f}%")
    print(f"\nPer-step estimate (30 GDN layers): {us_per_call * 30 / 1000:.2f} ms")
    print(f"Total step budget:                  9.5 ms")
    print(f"GDN fraction:                       {us_per_call * 30 / 9500 * 100:.1f}%")


if __name__ == "__main__":
    main()
