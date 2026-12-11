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

Why: per-card at TP2 is arithmetic-free -- two replicas, each measured whole. Every 2-card report in the review
says ~88-100/card at depth and our TP4 says 24-50; if our own box reproduces that, the shape answer is "replicate,
don't widen" for anything that does not need 256k, and TP4 stays reserved for the capacity cases.

1. Stop the production engine (downtime clock starts). Note: cards 0/1 sit on different PCIe switches
   ([qwen4-35b-a3b.md](qwen4-35b-a3b.md)) -- the replica pair must be (0,1) and (2,3), and the TP2 pair inside a
   replica eats the switch penalty on one of them; measured, not assumed.
2. Boot replica A (cards 0,1) and replica B (cards 2,3), TP2, same FP8+MXFP4 pack, MTP=2, 256k each. Host RAM is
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
