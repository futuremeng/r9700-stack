# The per-card plan: three tests in ranked order, 2 hours of GPU downtime, no more (2026-12-10)

**The situation it answers.** [r9700-4card-competitive-review.md](r9700-4card-competitive-review.md) §4, revised
2026-12-10: per-card, one 4-bit card decodes 434-922 tok/s where our four cards read 24-50 single-stream and 377
at c32. The gap decomposes into two levers the review already named -- weight width (their ~4.25 bits on routed
experts, our 8, first slice taken with MXFP4) and drafter depth (their DFlash2 K7/16-wide windows, our MTP=2 at
2.21 accepted/step) -- plus one shape fact: per-card efficiency falls as TP widens, and the 2-card point is the
sweet spot every 2-card report lands on (~88-100/card, machddev/magiccodingman; radeonrun 2026-12-10 added 76.4
and 82.0 at C1 on two cards). The levers that need code (MXFP4 full slice, rung 4/5's 16-wide drafter) are weeks;
this plan spends **at most 2 hours of stopped GPU** buying the three measurements that decide whether those weeks
are worth it, in value order.

## The ladder

| # | test | reboots | stopped GPU | what it buys | what it costs if it fails |
|---|---|---|---|---|---|
| T1 | DFlash2 on 4 cards, vLLM | 2 | ~40 min | the depth half of the gap, measured on our engine | one boot, findings recorded |
| T2 | 2x TP2 dual instance | 2 | ~60 min | the per-card shape question, answered with our own box | production engine restored, verdict = "keep TP4" |
| T3 | longwave on the production shape | 0 | 0 min (runs on a live engine) | the concurrency x depth cell nobody has filled | none; elapsed ~40 min off-peak |

**Budget: 40 + 60 + 20 reserve = 2 h 00 min.** T3 spends elapsed time, not downtime -- it runs against the engine
the ladder hands back. If T1 or T2 overruns, the reserve absorbs it and T3 moves to the next quiet window.

## T1 -- DFlash2 on 4 cards (~40 min, two boots)

Why it is first: the pack's license barrier is gone ([tensorfold-rc3o-qwen4-35b-a3b.md](tensorfold-rc3o-qwen4-35b-a3b.md)
§3 -- RadixArk added Apache-2.0 in `e2d5734`, 2026-12-07, and our [reaching-16.md](reaching-16.md) already priced
this pack: 395M params, width 8, aux layers [19, 23, 27, 31, 35]); `serve/native.sh` is wired for it
(`DFLASH=... DFLASH_N=7`); [bench/spec_ab.sh](../bench/spec_ab.sh) refuses before it spends a boot and prints the
delta itself; and there is no training -- rung 5's 11.9 h soak stays unspent until T1 says the 16-wide is worth it.

1. Preflight (no GPU): pack present on the box or `fetch` it; `git pull` the repo; `spec_ab.sh` dry refusal.
2. Boot 1: `DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2 DFLASH_N=7 bash serve/native.sh` (256k, graphs, as
   production). Gates: [bench/spec_yield.py](../bench/spec_yield.py) accepted/round against the MTP=2 baseline
   2.21; `quality.py 300 8` inside the 95.0-96.0% band; greedy SHA-256 parity on the canary prompt set (the
   receipt discipline from rc3o, new here).
3. Boot 2: same, `DFLASH_N=5` (PixelML's fast arm), same gates.
4. Verdict: DFlash2's AL on four cards vs 2.21 -- this is the number rung 4's gate and rung 5's price tag were
   written against. If vLLM's allowlist still refuses DFlash2 at MTP>2 (G22's 1.21 accepted/step was the old
   number), **stop after boot 1** and record the refusal; the 40-minute cap holds.

## T2 -- 2x TP2 on the same box (~60 min, two boots, one engine each way)

**Re-scoped 2026-12-11 -- read [the section at the foot of this file](#t2-re-scoped-2026-12-11-2x-tp2-or-4x-tp1-and-the-host-ram-gate-now-answers-the-second-one)
first.** The shape this row tests may be four single-card engines rather than two TP2 pairs, and `INSTANCES=N` in the
quant pre-flight decides which before the downtime clock starts. Everything below is unchanged; step 2 gains the gate.

Why: per-card at TP2 is arithmetic-free -- two replicas, each measured whole. Every 2-card report in the review
says ~88-100/card at depth and our TP4 says 24-50; if our own box reproduces that, the shape answer is "replicate,
don't widen" for anything that does not need 256k, and TP4 stays reserved for the capacity cases.

1. Stop the production engine (downtime clock starts). Note: cards 0/1 sit on different PCIe switches
   ([qwen4-35b-a3b.md](qwen4-35b-a3b.md)) -- the replica pair must be (0,1) and (2,3), and the TP2 pair inside a
   replica eats the switch penalty on one of them; measured, not assumed.
2. Gate first: `INSTANCES=2` (or `4` at TP=1) through `tools/quant_preflight.py --selftest`, seconds, no GPU. Then
   boot replica A (cards 0,1) and replica B (cards 2,3), TP2, same FP8+MXFP4 pack, MTP=2, 256k each. Host RAM is
   the abort line: two engines double the graph and PLE-pinning footprint against the 75.5 GiB-used baseline; if
   the box cannot hold both, record it and restore TP4 -- that IS the finding.
3. Bench each replica: [bench/probe32.sh](../bench/probe32.sh) for the c32 cell, one depth probe for the per-card
   number at depth. One replica runs `quality.py 300 8` as the band gate; the other is left untouched as the
   control.
4. Restore TP4 production (downtime clock ends). Verdict table: per-card aggregate and per-card single-stream,
   replicas vs TP4, same prompts.

## T3 -- longwave, zero downtime

Runs on whatever 256k engine the ladder hands back, off-peak, ~40 min elapsed:
`PRESETS=8x131072,4x262144 WAVES=2 LW_OUT=bench/longwave-2026-12-10.json python3 bench/longwave.py`.
This fills the cell [the review](r9700-4card-competitive-review.md) named as the actionable part -- aggregate
throughput at a full 128k/256k prompt -- and the JSON commits beside the claim instead of being described in prose.
No reboot, no downtime, no risk beyond capacity contention with live traffic.

## What the ladder does NOT buy (and why that is the point)

* No MXFP4 full slice, no head screen, no rung 4/5 training: those are the weeks-long levers, and T1/T2's verdicts
  decide their funding. If DFlash2's AL on our box lands near 16-wide's promise, rung 5's 11.9 h soak is bought;
  if replicas beat TP4 per-card by the arithmetic the community shows, the 4-card shape for <256k traffic changes.
* No new kernels. Everything here runs stock vLLM 0.33 + the existing plugin -- the plan is spendable in an
  afternoon and reversible by one `serve/native.sh` call.

## Access note (2026-12-10, from the dev Mac; corrected same day)

**The 4-card box is 192.168.1.120** -- on this Mac's LAN and answering on :22 (the `notes/qwen4-35b-a3b.md`-era
addresses 192.168.0.155/0.123 are the other-subnet pair and have no route from 192.168.1.x; 192.168.1.100 is the
3090 box, 192.168.1.150 db-server). Key auth from the dev Mac is not yet working -- jiulu/futuremeng/root/devops
against the stored keys all refuse -- so **the ladder runs from the box itself** (console or an existing session),
not from here. Owner executes T1 tomorrow (2026-12-11); preflight step 1 and T3's command are the only pieces that
need nothing from the box beforehand.

Downtime clock rules for the run: start it at `serve/native.sh`'s kill, stop it when production answers `/health`
again; T1's two boots and T2's two boots each count against their row above; if the box comes up warm (graphs
cached, pack resident), the reserve is real slack and T3 can run the same evening.
## The ladder's result: 2026-12-11 -- it did not spend a boot. Both T-rows are unmeasured; TP4 never left.

Collected from the dev Mac over key auth (`jiulu@192.168.1.120`, working as of 2026-12-11 08:54 UTC -- the access
note above is closed), read-only: no GPU touched, nothing restarted. The task was to bank T1/T2's numbers; the
finding is that **neither T1 nor T2 ever booted on this box**, and the ladder's 2 h budget is unspent.

### The one fact that decides everything

| check | reading | what it says |
|---|---|---|
| engine process start | `pid 254050`, **Tue Dec 8 03:00:06 2026**, up 3 d 05:56 h at collection time | `serve/native.sh` kills this process on every boot. No restart since 12-08 03:00 means **no DFlash2 boot and no TP2 replica boot has ever happened** -- T1 needs two, T2 needs two |
| what that engine runs | TP4, `--max-model-len 262144`, MTP=2, graphs to 256, kv fp8_e4m3, `Qwen4-35B-A3B-FP8-Abliterated-shim`, :8180 | production shape, verbatim, uninterrupted for 3+ days |
| liveness | `/health` 200 on :8180 and :8080, GPUs 100 %, request journal appending (9,007 entries at collection) | production is not merely up, it is serving |
| host RAM | 78 / 93 GiB used, 15 available, 55 in shared (PLE pinning + engine) | T2's abort line was never tested, but 15 GiB of headroom against a second engine's graphs + KV sizing is the number the next run faces |

So: T1 -- **not run** (0 of 2 boots). T2 -- **not run** (0 of 2 boots). Mid-run casualties -- none, because nothing
ran. Production TP4 256k restored -- it never left; the 12-08 03:00 boot *is* the restoration from the quant-ab
window two days before the ladder was scheduled.

### Where 12-11's console time actually went

The box's pi session (2026-12-07, still open) shows 12-11 spent on repo work with `DRY=1` launches only:

| commit | what it is | GPU cost |
|---|---|---|
| `b01766e` 00:32 | spec_ab: target checkpoint comes from this box + preflight before any boot | 0 |
| `4396afa`/`253b897`/`658cf62` 04:29-04:31 | LoRA branch merge + tests + recipe-check against the live process | 0 |
| `9b4aabc` 05:41 | greedy_stability answers-grader fix; run against the LIVE production engine (12/12 probes, agreement 1.00) | 0 |
| `6fd4eb1` 07:50 | quant_ab long-wave preset fit; dense 4x256k window priced, not run | 0 |

The 12-09 `spec-ab-dflash{5,7}-*` receipt dirs in `bench/results` (35 of them, present on both this box and the
dev Mac) are **not T1 numbers**: each holds only `index.json` -- preflight/dry metadata from the rung-1 window, and
their `model_dir` is the hardcoded Mac path `/Users/futuremeng/models/Qwen4-35B-A3B-FP8-MXFP4`, the exact default
`b01766e` removed because it belonged to another machine. No accepted/round measurement against 2.21 exists on
this box for DFlash2 at either `DFLASH_N`.

### What the gates would have compared against (the standing baseline, all from 12-08, same engine lineage)

| gate | baseline, measured | receipt |
|---|---|---|
| T1: `spec_yield.py` accepted/round | **2.21/step** (MTP=2, engine counters); live re-check 12-11: prose 0.852/round @width 2 (MAL 1.852), code 1.314 (MAL 2.314) -- consistent, no drift | `notes/qwen4-35b-a3b.md`; live counters |
| T1: `quality.py 300 8` band 95.0-96.0 | GSM8K **190/200 = 95.00 %** -- at the band's floor | `bench/results/gates-base-20261208/gsm8k.log` |
| T2: `probe32.sh` c32 cell | @32x300 **1541.0 / 1519.5 / 1510.0** tok/s agg (median 70-71 per stream); @32x1200 1610.6 / 1614.2 | `bench/results/gates-base-20261208/probe32.log` |
| T2: host RAM abort line | 15 GiB available with ONE engine up | `free -g` 12-11 08:56 UTC |

T3 also did not run: no 12-10/12-11 longwave receipt; the standing cell remains
`bench/results/longwave-base-20261208/` (12.5 tok/s at 8x131072, 3.2 at 4x256k, prefill-serialised).

### Verdict, under the 256k constraint

The owner's hard constraint stands: Qwen4-35B-A3B serves **256k** (single-card 4-bit's ~100K shape is out), and the
verdict rule was "T2 passes -> TP2 DP2 is the candidate shape; otherwise TP4 stays production."

**T2 was never measured, so TP4 stays production -- and it never stopped being.** The per-card shape question
("replicate, don't widen") is still open, and with it both levers the plan bought: DFlash2's accepted/round on our
engine, and per-card throughput at TP2. Nothing in 12-11's repo work changes those questions; it only cleaned the
path (`spec_ab.sh` now preflights against THIS box's pack and refuses before a boot).

### What the re-run costs next window, preflighted

Everything T1/T2 needs is already on the box: `~/models/Qwen4-35B-A3B-Dflash2` present (754 MiB, config +
safetensors), `spec_ab.sh` fixed (`b01766e`), gates and baselines above committed, key auth from the dev Mac
working so the run can be driven without the console. Budget unchanged: 40 min (T1) + 60 min (T2) + 20 reserve.
One new number to watch at T2 step 2: 15 GiB available RAM is the abort line's input -- if the second engine's
graph + KV sizing does not fit beside the first, the finding is written the same day and TP4's restoration is one
`serve/native.sh` call.

## T2, re-scoped 2026-12-11: 2x TP2 **or** 4x TP1, and the host-RAM gate now answers the second one

The community material this ladder was written against argues for **single-card quantised engines, one per card** --
not TP2 pairs. That is a different shape than T2's step 2, and it costs nothing to say so here: `INSTANCES=N` in the
quant pre-flight charges N pinned PLE tables against MemAvailable, so "can this box hold four engines" is a gate
result rather than an opinion. Measured on this box, read-only:

```
$ INSTANCES=4 python3 tools/quant_preflight.py --selftest
[BAD] host_ram  MemAvailable 15.8 GiB, /dev/shm free 46.3 GiB, PLE table 19.07 GiB fp8 -> 10.13 GiB at MXFP4
                (saves 8.94 GiB); INSTANCES=4 needs 4 x that = 76.29 GiB fp8 / 40.53 GiB MXFP4;
                headroom is 0.83 tables [PLE table 19.07 GiB x 4 = 76.29 GiB pinned host ...]
```

| the question | reading on this box | source |
|---|---|---|
| one engine's pinned table | **19.07 GiB fp8** (10.13 at MXFP4; the pack ships fp8) | `ple_table_bytes` on `config.json`, cross-checked against a boot's "19.08 GiB" |
| four engines | **76.29 GiB fp8 / 40.53 GiB MXFP4** | `INSTANCES=4`, gate 3 |
| what is free | **15.4-16.0 GiB MemAvailable** with production up (93.85 GiB total, 55.4 in Shmem) | `/proc/meminfo`, read four times in one session |
| headroom, in tables | **0.83** -- not even one *more* engine at fp8 | gate 3's own division |
| per-rank residency, TP4 vs TP1 | **4.77 GiB a rank** vs **19.07 GiB a rank**; same 76.29 total | `INSTANCES=4` at TP=4 and TP=1 -- TP degree does not buy host RAM back |

So the four-engine shape needs the **MXFP4 PLE table first** (40.53 GiB, and MemAvailable then has to grow past it by
stopping something), or it needs the table sharded rather than replicated (`ENGRAM_EADP=1`, one shard a rank). Both
are recorded in `r9700_vllm/utils/plebudget.py`; `tests/test_plebudget.py` now pins the composition gate 3 relies on
(N engines = N tables, sharing off, per-rank worst case), because "one table shared per node" is what the default
would have reported for four engines -- one table, and a gate that passes.

### The ceilings, from this box's own constants (no boot, no card)

Active weights per step are 3.79 GB (3.53 GiB) today -- dense trunk at 16 bit, experts and head already 4 bit -- so
one R9700 at its 640 GB/s spec has these single-stream ceilings, and the community's figures sit where the
arithmetic puts them:

| width | bytes a step | single-card ceiling | what the material claims |
|---|---|---|---|
| today (dense bf16, experts 4 bit) | 3.79 GB | **169 tok/s** | upstream vLLM, 2-card TP: 34-40 |
| dense -> 4 bit (`R9K_DENSE_MXFP4=1`) | 1.58 GB | **406 tok/s** | "Paiton 3-bit ~346" = **85% of this** |
| dense + experts 3 bit | 1.21 GB | **527 tok/s** | "TensorFold EXL3 + DFlash2 335-434" (434 is above the 4-bit row, so it includes speculation) |

KV is 10.0 KiB a token (10 full-attention layers x 2 KV heads x head_dim 256 x (K,V) x fp8), and a TP1 engine's
resident weights are ~19.4 GB, leaving ~11.3 GB of a 32 GB card -- **1.11M tokens of KV on one card**. That is wider
than this box's whole TP4 pool (2,428,333 tokens = ~607k a card's worth), which is what makes "single card ~400k
context" plausible rather than remarkable.

### What T2 still buys, and what it does not

The one number nobody on this box has is **TP4's own communication cost**: single-stream here measures 175-259 tok/s
against a pure-bandwidth ceiling of ~675 (a card reads its quarter-shard, 0.95 GB a step), i.e. **26-38%**. That gap
is what "don't widen, replicate" is claiming, and it is unmeasured -- cards 0/1 sit on different PCIe switches, so
part of it may be topology rather than TP. T2's step 2 therefore reads:

1. `INSTANCES=2` then `INSTANCES=4` through the pre-flight (seconds, no GPU). If four do not fit, the four-engine
   shape is settled *before* the downtime clock starts, and T2 runs as the 2x TP2 pair it was written as.
2. Boot, bench, restore -- unchanged, same 60 min, same probe32 + one depth probe per engine.
3. Verdict table adds one column: **per-rank pinned PLE GiB**, since that is the number a third engine would need.
