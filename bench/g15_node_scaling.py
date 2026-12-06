"""Graph-replay GPU cost vs node count on gfx1201 -- the per-node floor behind the "unaccounted 4 ms".

A Qwen4 decode step is not ~400 nodes: the two GatedResidual (HC) modules per layer each run a
5-op chain (hc_combine_norm + down GEMM + hc_silu + up GEMM + hc_gate_mix), so HC alone is ~400
launches over 40 layers, on top of norms/rope/router/indexer glue. This measures the GPU-timeline
cost of one extra node inside a captured graph (event-timed per replay, median), so
(nodes/step) x (us/node) is the dispatch-floor component of the step. The CPU-side launch floor
(~6 us/replay) is measured separately in bench/g15_segment_overhead.py.

Run: LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/lib/x86_64-linux-gnu ~/venv-r9700/bin/python3 bench/g15_node_scaling.py
"""
import statistics

import torch

torch.cuda.set_device(0)
dev = "cuda"
x = torch.randn(2048, device=dev, dtype=torch.bfloat16)
y = torch.empty_like(x)


def capture_k(k):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(k):
            torch.mul(x, 1.0001, out=y)
    return g


ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
print(f"{'nodes':>6} {'gpu us (median)':>15} {'us/node vs prev':>16}")
prev = None
for k in (1, 50, 100, 200, 400, 800):
    g = capture_k(k)
    for _ in range(30):
        g.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(200):
        ev0.record()
        g.replay()
        ev1.record()
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1) * 1e3)
    med = statistics.median(samples)
    per_node = (med - prev[1]) / (k - prev[0]) if prev else float("nan")
    print(f"{k:>6} {med:>15.2f} {per_node:>16.3f}")
    prev = (k, med)
