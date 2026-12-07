# G15 Best Practices Research: What We Might Be Missing (2025-12-05)

## Sources Consulted
- `notes/decode-nodes.md` (Flash-Next, 2026-10-07): launch fusion experiments
- `notes/decode-step.md` (Flash-Next, 2026-10-09/13): fp8 hc, fused quant, AR analysis
- `notes/qwen4-35b-a3b.md`: gate status G14-G22
- `/home/jiulu/radiance-ref/docs/QWEN4-35B.md`, `docs/KERNELS.md`, `docs/MOE-W4.md`
- `/home/jiulu/radiance-ref/libr4d/r4d_moe.hip`: fused router+topk+sort kernel

## Key Best Practices Radiance Has That We Don't

### 1. Fused Router GEMM + Top-K + Sort/Scatter (ONE launch)
Radiance's `r4d_rad_router_topk_scatter` combines:
- Router GEMM (hidden -> n_experts logits)
- Softmax + top-k selection  
- Token sort by expert ID
- Scatter tables for grouped GEMM

**Our status**: Separate kernels (`r9k_router_gemm` + stock vLLM topk/sort). 
The fused version exists in our tree as `R9K_MOE_ROUTE=r9k` but is **OFF by default**.
Measured on Flash-Next: ~0.1 ms/step. Never tested on Qwen4.

**Action**: Try `R9K_MOE_ROUTE=r9k` on Qwen4 production shape.

### 2. Shared Expert Gate Fused Into Router Launch
Radiance folds the shared expert's gate projection into the router launch as "one more workgroup."
This removes a separate kernel dispatch per layer.

**Our status**: Not implemented. The fold infrastructure exists (`R9K_MOE_FOLD=r9k`) but 
it fuses moe_sum + shared add, not the gate itself.

### 3. MoE gate_up + silu + down Fusion
Radiance can issue gate_up and down as a pair in one launch for decode.
Our tree has `R9K_MOE_FUSE=1` which moves activation into gate_up epilogue and quantizes 
in down's A-load, but it was measured at **zero gain** on Flash-Next (the separate launches 
were already overlapped).

**Action**: Probably not worth re-testing on Qwen4 given the Flash-Next result.

### 4. IQR-V4 / W4NL Quantization for Experts
Radiance uses 4-bit trellis codes (IQR-V4) for expert gate/up and W4NL codebook for down,
with BF16 protection for high-energy experts. This reduces expert weight bytes by ~2x vs FP8.

**Our status**: We use MXFP4 for experts (`r9k_moe_mxfp4a8`). The byte count should be similar.
But Radiance's calibration-aware per-expert format selection could give better quality at same size,
or allow smaller formats where safe.

**Impact on decode speed**: Minimal — our MoE microbench shows 97% BW efficiency already.
The bottleneck isn't expert weight bytes; it's the serial chain and dispatch overhead.

### 5. Graph-Native Architecture (No vLLM Overhead)
Radiance is a standalone engine, not built on vLLM. It has:
- No Python between kernel launches during decode
- Direct HIP graph capture of the entire step
- No scheduler/sampler overhead in the critical path

**Our status**: We run inside vLLM with CUDA graphs. The graph captures the model forward,
but there's still Python-level scheduling, sampling, and detokenization between steps.
However, our ITL measurement (9.5 ms) is pure GPU time within the graph replay,
so inter-step overhead doesn't affect per-token latency.

## What decode-nodes.md Taught Us (Applies to Qwen4)

1. **Launch fusion buys almost nothing** (~0.15 ms for 240 removed nodes on Flash-Next).
   Dispatch overlaps execution tails; the GPU isn't idle between small kernels in a graph.

2. **The real bottleneck is the serial dependency chain**: ~1,700 small kernels each finishing
   before the next starts, with GPU idle at every tail. The lever is "fewer, fatter kernels."

3. **What actually moved Flash-Next's step time**:
   - fp8 hyper-connection GEMMs: -0.8 ms (half the weight bytes)
   - Fused activation quant in dense fp8 GEMM: -0.4 ms (removed 96 launches + their I/O)
   - Nightly vLLM update: -0.6 ms (compiler/scheduler improvements)

4. **All-reduce is within ~1 us of its floor** on this topology. The lever is handshake count
   (inherent to row-parallel TP), not the AR kernel itself.

## Specific Questions for Qwen4-35B-A3B

### Q: Is our dense fp8 GEMM using the same fused-quant path as Flash-Next?
A: Yes — `R9K_FP8_QA=1` is the default in native.sh. Already optimized.

### Q: Does Qwen4 have hyper-connections like Flash-Next?
A: No — Qwen4 uses standard residual connections, not hyper-connections.
The fp8 hc optimization doesn't apply. Our dense GEMMs are just qkv/o/shared projections.

### Q: What's our actual kernel count per step?
A: Unknown. Flash-Next had ~1,766 kernels/step at 48 layers. Qwen4 has 40 layers with
a different mix (30 GDN + 10 QSA). Estimate: ~1,200-1,500 nodes/step.
At 2.3 us/node = 2.8-3.5 ms pure graph dispatch floor.

### Q: Could we reduce node count meaningfully?
A: The MoE route/fold fusions would remove ~160 nodes (~0.37 ms theoretical, probably 
~0.1 ms real based on Flash-Next experience). Not a game-changer.

The bigger lever would be fusing entire layer blocks (norm + proj + attn + norm + moe)
into mega-kernels, but that's a research project, not a knob turn.

## Recommended Actions (Ranked by Expected ROI)

| # | Action | Expected Gain | Effort | Risk | Status |
|---|--------|---------------|--------|------|--------|
| ~~1~~ | ~~Test `R9K_MOE_ROUTE=r9k` on Qwen4~~ | ~~0.1 ms~~ | - | - | **DEAD: FusedTopKRouter doesn't exist in this vLLM pin; install() returns 0 silently** |
| 2 | Profile QSA cost via source analysis | Unknown | Medium | None | Open |
| 3 | Investigate if Qwen4 has any bf16 GEMMs that could be fp8 | Up to 0.5 ms? | Medium | Medium | Open |
| 4 | Check if vLLM nightly gives free improvement (like Flash-Next's -0.6 ms) | Unknown | Low | Low | Open |
| 5 | Custom skinny matvec for batch=1 projections | ~0.5-0.8 ms | High | Medium | Open |

### R9K_MOE_ROUTE=r9k Test Result (2025-12-05)

Tested on Qwen4-35B-A3B production shape:
- Baseline: 9.4 ms/step, 106 tok/s
- With `R9K_MOE_ROUTE=r9k`: 9.5 ms/step, 103 tok/s (within noise)

**Root cause**: The fused routing kernel (`r9k_moe_route.hip`) requires `FusedTopKRouter` 
from vLLM's MoE layer, but this class **does not exist in the pinned vLLM version**. 
The `route.install()` function checks for it and silently returns 0 when not found.
No log message is emitted. The knob is dead code on this pin.

This matches the decode-nodes.md note: "The routing + fold patches fail to start on this vLLM 
(the rebound MoERunner.forward unpacks three values from a changed return): they stay off and 
are not re-ported for 0.13 ms." That was written about Flash-Next but the same API drift applies here.

## Conclusion

We are **not missing a single silver-bullet best practice**. The gap to Radiance (9.5 vs 6.34 ms)
is distributed across:
- ~1.7x more kernel nodes (vLLM overhead + less aggressive fusion)
- Lower dense GEMM efficiency (14-35% vs Radiance's presumably higher utilization)
- Possible QSA implementation differences (unmeasured)

The path forward is incremental: test existing knobs, profile what we can, and consider
custom kernels for the lowest-efficiency operations. There is no architectural shortcut
that closes the gap in one step.
