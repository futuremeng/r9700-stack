# Plan: FP8-Block MoE Experts → MXFP4 via libr9k

## Motivation
Production TRITON Fp8 block MoE gate_up measures **45.8 µs/layer** (15% BW efficiency).
Our r9k MXFP4 kernel measures **22.0 µs/layer** (64% BW efficiency) at the same shapes.
Switching saves ~0.95 ms/step on gate_up alone; with down projection, est. **1.5-2.0 ms/step total**.

At MTP=1, this would bring step time from 9.5 → ~7.5-8.0 ms = **~230-240 tok/s** single-stream.

## What exists
- `R9kMxfp4MoEMethod` (ct.py:69): handles native MXFP4 checkpoints, calls `_prep_mxfp4` + installs `R9700Mxfp4Experts`
- `R9kW8A8Fp8._to_mxfp4` (ct.py:128): converts fp8 LINEAR to MXFP4 using `quantize_mxfp4_search`
- `quantize_mxfp4_search` (nvfp4.py:56): MSE-optimal bf16/f32 → MXFP4 packed + e8m0 scales
- `convertcache`: disk cache for converted weights (avoids re-converting on restart)
- `R9700Mxfp4Experts` (experts.py:92): the libr9k grouped GEMM experts class

## What's missing
A method class that bridges FP8-block MoE → MXFP4 experts. Specifically:
1. Detect `CompressedTensorsW8A8Fp8` scheme on MoE layers (not just linears)
2. In `process_weights_after_loading`: dequant fp8-block weights to f32, requant via `quantize_mxfp4_search`, set packed/scale tensors, then call existing `_prep_mxfp4` + `_install_kernel`

## Implementation sketch
```python
class R9kFp8BlockMoeToMxfp4(R9kMxfp4MoEMethod):
    """FP8-block MoE experts requantized to MXFP4 at load time."""
    
    def process_weights_after_loading(self, layer):
        # 1. Dequant fp8-block w13/w2 to f32 using block scales
        w13_f = dequant_fp8_block(layer.w13_weight.data, layer.w13_weight_scale.data)
        w2_f = dequant_fp8_block(layer.w2_weight.data, layer.w2_weight_scale.data)
        
        # 2. Requant to MXFP4 (chunked to avoid OOM)
        for each expert e:
            p13, s13 = quantize_mxfp4_search(w13_f[e])
            p2, s2 = quantize_mxfp4_search(w2_f[e])
        
        # 3. Set as packed tensors on layer
        layer.w13_weight_packed = Parameter(packed_w13)
        layer.w2_weight_packed = Parameter(packed_w2)
        layer.w13_weight_scale = Parameter(e8m0_s13)
        layer.w2_weight_scale = Parameter(e8m0_s2)
        
        # 4. Delegate to existing MXFP4 prep + kernel install
        super().process_weights_after_loading(layer)
```

## Wiring point
In `R9kCompressedTensorsConfig.get_quant_method()` (ct.py:~432):
```python
if isinstance(m, CompressedTensorsW8A8Fp8MoEMethod) and os.environ.get("R9K_FP8_MOE_TO_MXFP4"):
    return R9kFp8BlockMoeToMxfp4(m.moe)
```

## Quality risk
- FP8 (8-bit) → MXFP4 (4-bit): 2x precision reduction for expert weights
- Mitigation: `quantize_mxfp4_search` is MSE-optimal with 2-candidate E8M0 search
- Precedent: GGZ14 serves Qwen3.8-27B with fp8→mxfp4 LINEARS at same GSM8K (98%)
- Expert weights are different from linears (more capacity-sensitive), but top-8 of 256 means each expert sees few tokens → lower per-weight sensitivity
- Gate: must pass `MODE=answers` + ideally GSM8K before production adoption

## Performance estimate
| Component | Current (Triton fp8) | Proposed (r9k mxfp4) | Savings |
|-----------|---------------------|----------------------|---------|
| gate_up ×40 | 1.83 ms | 0.88 ms | 0.95 ms |
| down ×40 | ~1.2 ms (est.) | ~0.5 ms (est.) | ~0.7 ms |
| Total MoE | ~3.0 ms | ~1.4 ms | **~1.6 ms** |
| Step time | 9.5 ms | ~7.9 ms | -17% |
| tok/s @MTP=1 | 190 | ~228 | +20% |

## Effort estimate
- Core conversion logic: ~80 lines (reuse `_to_mxfp4` pattern)
- Dequant helper for fp8-block MoE layout: ~30 lines
- Wiring in `get_quant_method`: ~5 lines
- Convertcache integration: reuse existing
- Testing: dummy boot + real load + MODE=answers gate
- **Total: ~2-3 hours of focused work**

## Risks
1. FP8-block scale layout may differ between linear and MoE paths → need to verify tensor shapes
2. `quantize_mxfp4_search` expects [N, K] with K%32==0; expert intermediate=128 ✓, hidden=2048 ✓
3. Memory during conversion: f32 transient for one expert at a time = 2*128*2048*4 = 2 MB (trivial)
4. First-boot latency: converting 256 experts × 40 layers = 10,240 requant calls; chunked + cached after first boot

## Decision gate
Implement behind `R9K_FP8_MOE_TO_MXFP4=1` env flag (default off). Measure:
1. Throughput improvement (target: ≥15% step reduction)
2. Quality gate (`MODE=answers`, GSM8K if time permits)
3. Only adopt as default if both pass
