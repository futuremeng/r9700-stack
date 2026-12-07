# G15 Baseline: Per-Step Cost Analysis (2026-12-05)

## Measured Decode Rate (single stream, production shape)

| Depth | Prompt tokens | TTFT s | Prefill tok/s | Decode tok/s | ITL ms |
|-------|--------------|--------|---------------|-------------|--------|
| 50K   | 56,505       | 4.11   | 13,754        | 101.3       | ~9.4   |
| 100K  | 100,282      | 7.85   | 12,780        | 103.1       | ~9.4   |
| 200K  | 200,022      | 18.19  | 10,997        | 101.9       | ~9.4   |
| 250K  | 250,265      | 24.47  | 10,228        | 110.4       | ~9.4   |

**Key finding: decode rate is ~100 tok/s regardless of context depth.** The hybrid linear attention (GDN) keeps
the recurrent state constant-size, so depth does not affect per-step cost. This matches the earlier measurement
of "~100 tok/s to 131K depth" in notes/qwen4-35b-a3b.md.

ITL measured via `bench/itl.py` at conc=1: **median 9.4 ms, p90 9.8 ms** → ~106 tok/s (short prompt, no depth effect).

## Theoretical Analysis

### Model Architecture (Qwen4-35B-A3B-FP8)
- 40 layers: 30 GDN (linear_attention) + 10 QSA (full_attention, every 4th)
- MoE per layer: 256 routed experts, 8 active + 1 shared, expert FFN intermediate = 512
- Hidden size: 2048, head_dim: 256, KV heads: 2, Q heads: 16
- TP=4 on 4x R9700 (gfx1201)

### Bandwidth Budget Per Step (TP4, single stream, batch=1)

| Component | Data per card | Time @ 640 GB/s | Notes |
|-----------|--------------|-----------------|-------|
| MoE weights | 280 MiB | 0.46 ms | 8 active + 1 shared × 40 layers / TP4 |
| QSA weights + KV | 50 MiB | 0.08 ms | 10 layers, indexer budget 2048 pos |
| GDN state | 7.7 MiB | 0.01 ms | f32 recurrent + bf16 conv |
| AllReduce | ~320 KiB | ~0.5-1.0 ms | latency-bound (80 ARs × 4 KiB) |
| **Total theoretical** | | **~1.3 ms** | → **767 tok/s ceiling** |

### The Gap

| | Step time | tok/s |
|---|-----------|-------|
| Theoretical minimum (bandwidth-bound) | 1.3 ms | 767 |
| Measured | ~10 ms | ~100 |
| **Gap factor** | **7.7x** | |

## Diagnosis

The 7.7x gap means **we are NOT bandwidth-bound**. The bottleneck is one or more of:

1. **Kernel execution efficiency** — Triton/HIP codegen on gfx1201 may be far from peak
   - sincoice's block-FP8 MoE rewrite: 63.51 ms → 12.50 ms (5.08x) on a different model
   - WANAB3's hand-tuned RDNA4 kernels: +27% over stock Radiance
2. **Kernel launch overhead** — 40 layers × multiple kernels per layer = hundreds of launches/step
   - At ~5-10 μs per launch, 200+ launches = 1-2 ms just in dispatch
3. **AllReduce latency** — 80 small ARs at ~10-20 μs each = 0.8-1.6 ms
4. **Python/scheduling overhead** — vLLM's engine loop between steps

### What WANAB3 Tells Us (free target list)

From their gfx1201 attribution on a similar MoE:
- `M=20480, n=384` reads already VRAM-bandwidth-bound → multi-row batching reverted
- GQA-12 decode kernels → 0 VGPR spills = **+8.6% long-context QSA decode**
- AR gather batching **3.31x** (30.09 → 9.09 μs/call)
- Decode/MTP batch upload 240 KiB → 7.75 KiB

Two of these sit on kernels we own (`r9k_qsa.hip`, `r9k_ar*`).

## Next Steps for G15

The theoretical analysis says the hardware can do 767 tok/s but we get 100. To close the gap:

1. **Profile one decode step** with rocprofv3 to get actual kernel time distribution
   - Requires restarting serve under `rocprofv3` wrapper (see profiling/profile-decode.sh)
   - Or enable VLLM_TORCH_PROFILER_DIR and use /start_profile API
2. **Compare against sincoice's 12.50 ms MoE step** — if our MoE is ~60 ms, that's the whole gap
3. **Try WANAB3's patches** on our own kernels (QSA VGPR spills, AR gather batching)

## Scripts Created

- `bench/g15_quick.sh` — quick rate measurement at custom depths
- `bench/g15_step_profile.py` — standalone depth probe with ITL measurement  
- `bench/g15_kernel_breakdown.sh` — profiled breakdown (needs /start_profile support)

## How to Re-run

```bash
# Rate only (~3 min):
~/venv-r9700/bin/python3 bench/depth_curve.py http://127.0.0.1:8180 50000,100000,200000,250000 64

# ITL at conc=1 (~30s):
~/venv-r9700/bin/python3 bench/itl.py 1

# Full kernel profile (needs serve restart under rocprofv3):
# See profiling/profile-decode.sh for the pattern
```