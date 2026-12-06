"""Per-segment CPU overhead floor for piecewise CUDA-graph decode (G15 "unaccounted 4 ms").

A Qwen4 decode step runs as ~40-60 PIECEWISE graph segments (splitting_ops: r9700::gdn_core x30,
qsa prepare/with_output x10-20, kv-cache updates). Between segments the engine does Python-side
work: input staging, metadata, then the next replay(). This measures the FLOOR of that cost on
this box -- pure hipGraphLaunch from Python with a trivial tensor op in between -- so the segment
count times this number is a lower bound on what piecewise execution costs per step beyond GPU
kernel time.

Run: ~/venv-r9700/bin/python3 bench/g15_segment_overhead.py
"""
import torch
import time

dev = "cuda"
torch.cuda.set_device(0)

# A tiny kernel stand-in for one segment's work (a few us of GPU time, like a norm/glue op).
x = torch.randn(2048, device=dev, dtype=torch.bfloat16)
y = torch.empty_like(x)


def seg_work():
    torch.mul(x, 2.0, out=y)


# Capture N graphs the way vLLM captures piecewise segments: one graph per "segment".
N = 8
graphs = []
for _ in range(N):
    g = torch.cuda.CUDAGraph()
    seg_work()                      # warm on side stream semantics not needed for mul
    with torch.cuda.graph(g):
        seg_work()
    graphs.append(g)
torch.cuda.synchronize()

# 1) pure replay cost: N replays back-to-back, no Python between them (GPU-bound floor).
REPS = 2000
t0 = time.perf_counter()
for _ in range(REPS):
    for g in graphs:
        g.replay()
torch.cuda.synchronize()
pure = (time.perf_counter() - t0) / REPS / N * 1e6

# 2) replay + a Python-level tensor op between segments (staging stand-in).
t0 = time.perf_counter()
for _ in range(REPS):
    for g in graphs:
        y.copy_(x)                  # stands in for input staging between segments
        g.replay()
torch.cuda.synchronize()
with_glue = (time.perf_counter() - t0) / REPS / N * 1e6

# 3) replay + copy + a small CPU-side metadata touch (dict build, like attention meta).
meta_src = {"a": 1, "b": [2, 3], "c": torch.zeros(4, device=dev)}
t0 = time.perf_counter()
for _ in range(REPS):
    for g in graphs:
        y.copy_(x)
        m = dict(meta_src)
        g.replay()
torch.cuda.synchronize()
with_meta = (time.perf_counter() - t0) / REPS / N * 1e6

# 4) GPU-only time of one segment's work, for reference (event-timed).
ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
for _ in range(50):
    seg_work()
torch.cuda.synchronize()
ev0.record()
for _ in range(REPS):
    seg_work()
ev1.record()
torch.cuda.synchronize()
gpu_only = ev0.elapsed_time(ev1) / REPS * 1e3

print(f"segment GPU work (event-timed):        {gpu_only:7.2f} us")
print(f"{N}x replay, no Python between:        {pure:7.2f} us/segment  <- hipGraphLaunch floor")
print(f"{N}x replay + copy_ staging:           {with_glue:7.2f} us/segment")
print(f"{N}x replay + copy_ + dict meta:       {with_meta:7.2f} us/segment")
print()
for segs in (40, 50, 60):
    print(f"if a step has ~{segs} segments: floor {segs*pure/1000:.2f} ms | "
          f"+staging {segs*with_glue/1000:.2f} ms | +meta {segs*with_meta/1000:.2f} ms")
