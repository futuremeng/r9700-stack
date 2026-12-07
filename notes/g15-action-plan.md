# G15 Action Plan: From 100 to 240+ tok/s

## Diagnosis Summary (UPDATED after discriminator tests)

| Metric | Value |
|--------|-------|
| Current single-stream decode | ~105 tok/s (9.5 ms/step ITL) |
| BW utilization | **~5%** of peak (640 GB/s) — GPU mostly idle |
| Power during decode | 82W/card (vs ~300W under load = 27% util) |
| Radiance baseline (same model, 2 cards) | 157 tok/s → 6.34 ms/step |
| Realistic target (4 cards) | **200-240 tok/s** via MoE kernel optimization |

## Discriminator Test Results

rocprofv3 is incompatible with vLLM's multiprocess TP (HSA signal error on forked workers).
/start_profile not registered. py-spy needs sudo. Python hooks don't fire under graphs.

Used **TP degree + power** as discriminators instead:

| Config | ITL ms | tok/s | Power/card | Conclusion |
|--------|--------|-------|------------|------------|
| TP=4 graphs (prod) | 9.5 | 105 | 82W | Baseline |
| TP=2 graphs | 11.7 | 86 | 67W | **AR NOT bottleneck** (slower!) |
| TP=2 eager | 66.3 | 15 | 44W | Graphs = 7x speedup |

### What this proves:
1. **AllReduce is NOT the bottleneck** — TP=2 would be faster if AR dominated; it's slower
2. **Engine overhead is eliminated by graphs** — eager→graphs = 7x, so production config is correct
3. **Per-card compute is the wall** — more cards = faster = MoE kernel execution dominates
4. **82W/card = GPU mostly idle** — kernels have poor occupancy/efficiency at batch=1

## Estimated Step Breakdown (9.5 ms)

| Component | Est. ms | % | Evidence |
|-----------|---------|---|----------|
| MoE grouped-GEMM (40 layers) | ~6.0 | 63% | TP scaling works; sincoice proved 5x possible |
| AllReduce (80 × 4 KiB) | ~1.2 | 13% | Latency floor, can't eliminate |
| Kernel dispatch / graph overhead | ~1.0 | 11% | Fixed per-step cost |
| QSA attention (10 layers) | ~0.5 | 5% | Small fraction of step |
| GDN recurrent update (30 layers) | ~0.3 | 3% | Depth-independent confirmed |
| Sampling + engine loop | ~0.5 | 5% | Post-graph Python |

## Next Action: MoE Kernel Microbenchmark

Since we can't profile the live serve, write a standalone benchmark that isolates `r9k_moe_mxfp4a8`:

1. Load one layer's MXFP4 expert weights (realistic dims for Qwen4-35B-A3B)
2. Run at batch=1 with M=numel tokens across 8 active experts
3. Measure actual kernel time vs theoretical bandwidth time
4. Check VGPR usage / occupancy via rocprofv3 counter collection on the microbenchmark
5. Compare against sincoice's approach and WANAB3's tuned kernels

### Key files:
- Source: `kernels/r9k_moe_mxfp4a8.hip` (1826 lines)
- Build: `kernels/build.sh` (`hipcc -O3 --offload-arch=gfx1201`)
- Python binding: `r9700_vllm/kernels/moe.py`, `r9700_vllm/moe/experts.py`
- Radiance reference: `codeberg.org/StillDeadcode/radiance` (`r4d_moe.hip`)

### Expected outcome:
If MoE kernel improves 3x (conservative): 9.5 → 5.5 ms = **182 tok/s**
If MoE kernel improves 5x (sincoice level): 9.5 → 4.7 ms = **213 tok/s**

## Resources

| What | Where |
|------|-------|
| HIP kernel source | `kernels/*.hip` (in this repo, up to date) |
| Kernel build script | `kernels/build.sh` |
| Current compiled lib | `r9700_vllm/kernels/libr9k.so` |
| MoE Python binding | `r9700_vllm/moe/experts.py` |
| Radiance reference | `codeberg.org/StillDeadcode/radiance` |
| Timing test script | `bench/g15_step_timing.py` |
| Baseline notes | `notes/g15-baseline.md` |

## Success Criteria

| Milestone | Decode tok/s | Verification |
|-----------|-------------|--------------|
| Baseline (today) | ~105 | `g15_step_timing.py` short prompt ITL |
| + MoE microbenchmark done | -- | Kernel time isolated |
| + MoE kernel 3x faster | 180+ | Same protocol |
| + MoE kernel 5x faster | 210+ | Same protocol |
| + AR/dispatch optimization | 240+ | Full stack improvement |