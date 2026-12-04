# Tested and rejected -- the index

Why this file exists: the measurements live in [CHANGELOG.md](../CHANGELOG.md),
[PROGRESS.md](../PROGRESS.md) and the notes, and they are chronological -- nothing in the tree lets you ask
"has anyone already burned a day on this knob?" This file is that index. It duplicates nothing: every row
is a verdict, the measured cost, and a pointer to where the full record lives. Ideas that were never run
are not rows here; they belong in [PLAN.md](../PLAN.md).

How to use it: before proposing a knob, an env var or a serve-config change, grep this file for the name.
If a row is there, re-reading its pointer is cheaper than re-paying the tuition. Entries carry a date and,
where it matters, the machine and configuration the measurement ran on -- **a rejection is dated and can go
stale** (the UTIL row below is the proof). And per the README's rule on its speed tables, a capped-box
number is never quoted beside an uncapped one; the same care applies to every number below.

What counts as a row: something measured, with numbers and a pointer. For a knob whose whole claim is that
it does not move the numbers ("operands bit-identical"), the gate is `bench/parity.sh`, not statistics --
see the round-3 row for why that sentence needs a machine checking it, and the script's header for what
the gate cannot prove. The noise floor to quote alongside any paired comparison is `bench/eval.py selftest`
(the same config twice at conc 1 and 8; its header cites the six earlier runs that scattered 95.6-97.4% --
the stack itself not being reproducible at conc > 1, not the sampler).

## Decode kernels and knobs

- **Round-3 decode fusions left on as defaults** -- the trio `R9K_ROUTER` / `R9K_QSA_GLUE` /
  `R9K_HC_MIX` (each reverts with `=stock`). 800-question paired eval at conc 1: round 3 sits 96.88-97.25%
  against the round-2 build's 97.9-98.0%; identical output on 31.5%, discordants 10 vs 1, McNemar p = 0.012;
  per component each drop is at the edge of detection (6/1, p = 0.125), together ~0.5 point for ~10% of
  decode. Shipped with the trade stated at v0.2.0. The row that justifies `bench/parity.sh`: every member
  claims to differ only in fp32 summation order or near-tie routing flips, yet a third of outputs differed
  -- "bit-identical operands" checked statistically is how this stayed a default.
  [PROGRESS.md, 2026-09-28 round 3 "Paired eval: round 3 is WORSE" and the round-4 close 2026-09-29;
  CHANGELOG [0.2.0] Quality]
- **32 KB one-shot all-reduce cap** -- decode step 16.42 -> 16.77 ms (+0.35) against a base that repeated at
  16.42-16.44. [PROGRESS.md 2026-10-09/10 (decode step work); CHANGELOG [0.3.1] Performance,
  "Measured and rejected"]
- **`R9K_HC_FP8_DECODE_KB`** (split-K across blocks for the hc down kernel) -- slower at every setting.
  [same two pointers]
- **Scalar fp8 hc decode kernel** (before the WMMA one) -- 15.64 ms/step against 15.01 for the WMMA path.
  [PROGRESS.md 2026-10-09/10]
- **hipBLASLt for the skinny decode GEMMs** -- the whole recoverable envelope is ~2.2% of a step at best
  (graph-replay floor 4.88 us, a 128x128 matmul 12.12 us, hipBLASLt does the 2.62 MB router GEMM in 15.0 us,
  and the HC GEMMs are already off hipBLASLt in decode). Declined; the same note records that
  `R9K_ROUTER_MAX_M` above 8 is a loss and that the served router's bf16 cast costs ~1.0% a step.
  [CHANGELOG [Unreleased], the upstream `#62799` entry; measurements in `tuning/skinny_probe.py`]

## The router GEMM cap

- **`R9K_ROUTER_MAX_M=8` under spec decode** -- the draft step at conc 8 is exactly M=8 (one row per
  request), the `MT=8` instantiation faults, and 20 s into GSM8K the 262k launch dies: two deaths, device
  error naming the kernel. Cap 0 costs +0.3 ms of single-stream ITL and passes the full protocol;
  **cap 4 is baked into the recipe** -- 9 h 37 m of clean traffic at the cap, keeps the kernel's ~0.3 ms on
  the 1-2 stream steps, and excludes the faulting instantiation as completely as 0 does.
  ITL at caps 8/4/0: 12.9/14.7/18.5, 13.0/15.1/18.4, 13.2/15.0/18.5 ms at conc 1/2/4.
  [notes/bug-router-gemm-oob.md (the 2026-11-08 deaths); CHANGELOG "the device names a kernel";
  notes/launch-methodology.md section 12 (the test-config discriminator and the revert)]

## Prefill and load knobs

- **`NBT=2048` as a default** -- +48k tokens of KV for -24% prefill (2,393 -> 1,821) and nothing else: the
  knob for someone who needs the context more than the prompt speed.
  [PROGRESS.md 2026-09-29 (Flash-Next TP2 with offload); CHANGELOG [0.2.1] "Rejected, with numbers"]
- **`NBT=8192` as a prefill knob** -- no gain at 9k (4,395 vs 4,392) and the engine dies with HTTP 500 at a
  20.7k prompt, measured 2026-09-21 in the prefill sweep that came out of the libr4d-independence work.
  Note: the 262k native recipe carries `NBT=8192` for its own reasons (chunking a 262,144-token context on
  four cards) -- the row is about the question it was measured against, so carry neither direction to
  another machine without re-measuring.
  [PROGRESS.md 2026-09-21 "Prefill knobs measured and rejected"; the native recipe: PROGRESS.md 2026-11-08]
- **240 expert slots** -- +80k tokens of KV for -28% on the mixed batch, -6% single stream, -7% prefill:
  the misses cost more than the room buys, as the routing profile said (17.4% against 13.3%).
  [PROGRESS.md 2026-09-29; CHANGELOG [0.2.1]]
- **`R9K_STAGE_COLD=1`** -- bit-exact and tested: staging cold experts into VRAM removes the duplicate
  expert reads but gives no measurable prefill gain, in the profile where every 4096-token chunk routes to
  nearly all 512 experts per layer and all ~240 non-resident experts cross PCIe once per chunk anyway.
  The real prefill levers named there: a Gen4 host link, more VRAM for experts, or CPU-side compute of
  rarely-hit experts. [PROGRESS.md 2026-09-18 pm (prefill investigation)]
- **cudagraph capture of prefill chunks above 2048 tokens** -- rejected twice: 2026-09-25 on padding cost,
  re-measured 2026-09-28 and rejected again. Padding to the next capture size costs where it wins nothing:
  2,166 tok 293 -> 323 ms and 3,086 tok 394 -> 435 TTFT, flat at 6k/12.7k/25k (the eager 4k chunk is not
  CPU-bound in practice), and KV capacity 258,389 -> 176,128. Capture sizes stay dense to 2048.
  [PROGRESS.md 2026-09-28 (re-profiled, the TP=4 down GEMM)]

## Memory and layout

- **`VLLM_KV_CACHE_LAYOUT=BLHNC`** -- our kernels could take it and it routes to the unpadded grouping,
  but that path sizes every block to the widest page (the GDN state): a 32k request asked 21.7 GiB.
  [PROGRESS.md 2026-10-03 (GDN state-page design)]
- **32 GiB swap to stop load-time paging** -- more disk reads per load (134.8-137.5 vs 109.5-118.6 GiB,
  +17%) with the same stalls either way; reverted. Less swap is better for this load.
  [PROGRESS.md 2026-11-01 (swap capacity A/B)]
- **The keep-it-out-of-swap family** (populate, mlock, draining swap, `vm.swappiness=1`, a
  `R9K_CACHE_WINDOW` fadvise window) -- closed as fixes for the slow post-load window, not as nothing: the
  A/B moves the marker without moving the window (swap at window start 911-1094 -> 624-636 MiB, major
  faults -40%, window 11.2-12.9 s vs 10.4-11.5 s controls). The fault counts stay useful as a diagnostic
  of which regime a launch landed in. [PROGRESS.md 2026-11-01 (populate-vs-control; C6 entry)]

## Serve-config and host settings

- **`--gpu-memory-utilization 0.96` on TP2 with offload** -- rejected 2026-10-01 with numbers (15 minutes at
  32,555 of 32,624 MiB, then died on a 150 MiB allocation with 69 MiB free when the queue drained),
  retested and **adopted** 2026-10-02 once the short-conv prefill batch that owned that allocation was
  fixed: the killing soak served 86 with none failed, the mixed soak 227 with none failed, VRAM flat; the
  restarted-launch case stopped at 5.7 minutes and a full-length soak is still owed on it. This is the
  ledger's own lesson: a rejection is dated, and it goes stale when the bug that killed it is fixed --
  grep here, then read the pointer before re-running the experiment or skipping it.
  [CHANGELOG [0.2.2] "Rejected, with numbers" and [0.2.3]; PROGRESS.md 2026-10-01 and 2026-10-02]
- **Queue/wakeup knobs: MWAITX, HWQ** -- the A/B is negative, the defaults win: MWAITX=0 costs 3x on wall
  time, HWQ=2 is neutral. [PROGRESS.md 2026-11-01 (queue/wakeup A/B and the C16/C17 correction)]
- **`--safetensors-prefetch-num-threads` / `-block-size`** -- inert: on EXT4 the prefetch path is never
  taken (auto-prefetch needs a network FS that fits in RAM), so the flags tune a code path that does not
  run; forcing the strategy on a 110.6 GiB checkpoint with 93.8 GiB RAM is an OOM path, and the ungated
  launch that tried it wedged the box (`notes/load-oom-svm-wedge.md`). The only usable numbers: 2.02x of a
  cold start is page-cache state -- more than any knob vLLM exposes here. Use
  `bench/coldstart_ab.sh`, which measures that axis behind the memory gate.
  [bench/prefetch_ab.sh header (kept as the record)]

## Not rejections, but do not re-litigate

- **`R9K_PRESTAGE_MTP=1`** -- kept: off costs 16.1 s of draft requant with cold page-cache bytes, 6.5 s
  when a previous launch left them resident. The benefit is real but cache-dependent, so quote it that way.
  [PROGRESS.md 2026-11-01 (prestage A/B)]
- **`R9K_ROUTER_MAX_M=4` in the recipe** -- not a free default and not up for quiet change: the cap lives
  in the launcher's env snapshot so `tools/recipe-check.py` compares it by value; an operator shell at 8
  reads as a test config, per notes/launch-methodology.md section 12. [CHANGELOG 2026-11-08]
- **`R9K_FP8_TO_MXFP4=1`** -- the default is the measured one: setting it 0 (leaving MLP layers 56-63 on
  the fp8 kernel) gave prefill -21% (3,456 vs 4,392) and decode 94.7 vs 115.1. [PROGRESS.md 2026-09-21]

## Where the rest of the evidence lives

[ablation/RESULTS.md](../ablation/RESULTS.md) -- the kernel-contribution ablation table (what each shipped
kernel buys, one run per toggle). This file indexes rejections across the whole program; the full runs,
with their protocols and caveats, stay in CHANGELOG.md and PROGRESS.md. The two tools that settle the two
kinds of claim: `bench/eval.py` (paired McNemar, and its selftest for the noise floor) for "as good as,"
and `bench/parity.sh` for "byte-identical to."
