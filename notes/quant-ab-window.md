# 4-bit A/B on 4× R9700: the on-box window, and the four numbers to bring back

**The whole thing needs three commands and one window.** Everything that can be checked without a GPU has
already been checked — 40 `tests/test_sidecars.py` checks, 19 `tests/test_weight_bytes.py`, the preflight tool's
own self-test, both bench scripts rehearsed against a stub server, and a fake model pack that proves
`weight_bytes.py` reads a real checkpoint. This page is the part that is still in somebody's head instead of in
the repo: what order to do it in, how long each step costs, what each failure means, and what has to come back.

Design constraint this was written for: **the box keeps serving.** Production is a 4×R9700 instance answering
Qwen4-35B-A3B while we measure, so nothing here may need the GPUs to ourselves for more than one boot, and
every step must be resumable from a receipt on disk.

---

## 0. What is already done, and what is not

| | done off-box | evidence |
|---|---|---|
| dense 4-bit kernel installed and reachable | **yes** | `r9700_vllm/dense.py` + `models/qwen4_exp.py::_load_target`; `tests/test_dense_mxfp4.py` (needs torch on the box: it skips cleanly without one) |
| per-kernel weight-byte measurement | **yes**, code | `bench/weight_bytes.py`, `tests/test_weight_bytes.py` 19/19, `--dry` reports 3.406 GiB/pass, dense 78.0% |
| preflight that refuses a bad arm before it costs a boot | **yes** | `tools/quant_preflight.py --selftest` — five gates against a synthetic pack, sparse 15 GiB shard, no torch, no GPU |
| one arm, one command, two measurements, attributable | **yes** | `bench/quant_ab.sh`, `DRY=1` rehearsed, receipts + `index.json` verified |
| sidecar state witnessed at measurement time | **yes** | `serve/lib/sidecar-count.awk`, `serve/lib/after-up.sh`, checks 26–40 |
| **any real number from either arm** | **no** | this page |
| is our drafter's MTP head the one upstream shipped on 2026-12-07? | **no** | our pack is rev `849378c8`; upstream HEAD is `e45bb95` "Update MTP weights (1207)", 12-07 12:22 UTC, and ours is not among upstream's 12 most recent commits — [notes/qwen4-mtp-head-2026-12-07.md](qwen4-mtp-head-2026-12-07.md) |

The arithmetic that motivates it is config arithmetic, not a measurement: dense is 1.510 B params served bf16
while routed experts already ride at MXFP4, and dense is **78.0% of weight traffic per decode step**
(`weight_bytes.py --dry`). 4-bit dense would take a step from 3.406 GiB to 1.497 GiB — **2.27× less, not 4×**,
because MXFP4 is 0.53125 B/weight and lm_head/MTP already ride narrow. Single-stream is 13.3% of the 2.56 TB/s
the box has; c16 is 100.8%. **So the two arms can only differ where bandwidth is the bound, and judging an arm
at one concurrency point gives the verdict backwards.**

---

## 1. The three commands

```bash
cd ~/r9700-stack && git pull

# -1. is the drafter the one upstream shipped on 2026-12-07? Our pack predates it and acceptance is the number
#     this whole comparison is read against, so a head that changes mid-window moves every baseline at once.
#     Weights only -- no code, no kernel, no dependency. See notes/qwen4-mtp-head-2026-12-07.md for the sources,
#     their llama.cpp table and the comparison rule if you change the head in the middle of a window.
ls -l --time-style=long-iso $HOME/models/<pack>/*.safetensors | tail -3   # when was this pack pulled?
grep -o '"model.safetensors.index.json"' -m1 $HOME/models/<pack>/*.json   # and does it index an MTP block?
# The two commands that answer it properly -- which shards carry the drafter, and what acceptance the current head
# gives -- are in notes/qwen4-mtp-head-2026-12-07.md. Run them here and step 2 becomes the baseline on the head
# production would run tomorrow, rather than on the one it happened to be installed with.

# 0. prove the tool before trusting it, from wherever you are: five gates against a synthetic pack
python3 tools/quant_preflight.py --selftest      # 3.53 GiB a step, dense 79.6 %, 13.3 % / 100.8 % reproduced
python3 bench/weight_bytes.py --dry              # 3.406 GiB a pass, dense 78.0 %; R9K_DENSE_MXFP4=1 -> 1.497 GiB

# 1. preflight: no boot, no torch, no GPU time. It reads the box and the pack and refuses a plan the box
#    contradicts -- an arm that would fail 40 minutes in is a plan that fails now.
MODEL_DIR=$HOME/models/<pack> python3 tools/quant_preflight.py --model $HOME/models/<pack> --arms base

# 2. the control arm: today's production build, measured twice
MODEL_DIR=$HOME/models/<pack> bash bench/quant_ab.sh base

# 3. the 4-bit dense arm, with the three gates neither arm has had, and a comparison against step 2's receipt
R9K_DENSE_MXFP4=1 MODEL_DIR=$HOME/models/<pack> bash bench/quant_ab.sh dense \
    QUALITY=1 GSM8K=1 LONGWAVE=1 \
    COMPARE=bench/results/quant-ab-base-<ts>/wb-c1.json
```

If step -1 says your pack carries the pre-update head and you take the update: **re-pull the MTP shard, then run
step 2 again before believing any number from step 3.** `notes/qwen4-mtp-head-2026-12-07.md` has the commit, the
upstream table and the rule; the short form is that an arm on the old head and an arm on the new one are not the
same box, the way a zero-resident snapshot is not the same box as one measured with the group up.

`<pack>` is the model directory the production launcher uses — `serve/native.sh` reads it from the machine-local
file, and `bench/relaunch.sh` uses the same value, so if production is up the two agree without you setting
anything. `BASE=` overrides the endpoint if you are measuring against an instance you started yourself.

**Do them in that order.** Step 2's receipt directory is step 3's `COMPARE` input, and the preflight is what
tells you whether step 3's arm can even install (`R9K_DENSE_MXFP4` needs `r9700_vllm` 0.4.5+ and a checkpoint
whose dense tensors are 8192×2048-class rows; a pack that fails has not cost a boot yet).

---

## 2. What each step costs

Measured anchors from this repo's own windows, not guesses: a boot is **~3 min and unexplained phase-by-phase**
(`notes/qwen4-35b-a3b.md`), a 14.5-minute window bought one boot plus production answering, and 26.5–35.4 minutes
bought two to four boots. A GSM8K-200 run is 2.9–3.2 min on this family with a drafter, 7.1 min at conc 8 on
another model; treat 20 min as the planning figure (`notes/quant-headroom-research.md` §6 already budgets it).

| step | cost | what it is for |
|---|---|---|
| preflight | seconds | the arm list, the box's own contradictions |
| `quant_ab.sh base` → depth_curve | ~2 min | 8k / 32k / 64k / 131k prefill and decode, one serve |
| → probe32 | ~5 min | @16 and @32 in flight, 300-token waves, the aggregate number |
| → greedy_stability | ~2 min | 14 questions × N greedy runs, bit-identical check |
| → weight_bytes @ c1 and @ c32 | ~2 min | per-kernel bytes and GB/s: **the measurement the arithmetic needs** |
| `quant_ab.sh dense` + QUALITY | ~15 min | 14 Q × 6 reps, effort=low: does 4-bit dense move answers |
| → GSM8K=1 | +20 min | 200 questions, the gate neither 4-bit arm has |
| → LONGWAVE=1 | +10 min | 48 waves, 4 workers, 256K full-window aggregate — the empty cell on both sides |
| dense + LONGWAVE=1 with `LW_COMPARE` | +10 min, one boot | the same cell for the dense arm, diffed as it runs (§4b) |
| MTP head check + re-pull + c=1 re-measure | ~5 min + one boot | upstream moved the drafter's weights on 2026-12-07; acceptance is what the A/B is read against |
| total, everything on | **~65–80 min**, two or three boots | one per arm, plus one if the head changes |

If the window is 30 minutes: preflight, then `base`, then `dense` **without** the gates. You still get the two
numbers that decide whether 4-bit dense is worth a default, and the gates can wait for a longer window. If the
window is 20 minutes: preflight and `base` only — a control arm with no comparator is still a baseline nobody
has to re-litigate.

---

## 3. Failure modes, and what each one means

**Preflight exits nonzero.** Read the row: it names the arm, the box fact, and the fix. Common ones are a model
pack whose dense tensors are not the shapes MXFP4 needs, `r9700_vllm` older than 0.4.5, or a
`weight_bytes.py`/serve mismatch. Nothing was spent.

**`serve is not answering; set BASE or LAUNCH=1`.** The engine did not come up, or came up on a different port.
`serve/native.sh` and `serve/serve.sh` now bring the CPU group up through `serve/lib/after-up.sh`; if you started
the engine by hand instead, `bash serve/sidecars.sh STATUS` tells you what else is resident and
`tail -40 $HOME/logs/sidecars-<label>.log` tells you whether the group owed and failed.

**`(warmup did not run clean; first numbers may be cold)`.** Not fatal, but it means the first wave is a warm-up
in name only. `bench/longwave.py` treats its first wave that way anyway unless `-W1`; if you see this line, read
wave 1 of any long-wave receipt as warm-up regardless.

**`residents up: 0` in the snapshot.** Legal. The A/B is still valid against an arm taken the same way; a
comparison against a number recorded while the group *was* up is not the same box, and the receipt says so.

**`weight_bytes.py` gets a 404 on `/start_profile`, or drives fine and then exits 3 with no receipt.** Two different
failures that look alike. The 404 is the launch: vLLM registers the profile router only when `--profiler-config` was
passed (`vllm/entrypoints/serve/profile/api_router.py::attach_router`), so a native serve has no such route at all.
Since 2026-12-08 that is one flag -- `PROF=1 bash serve/native.sh`, default trace dir `~/wb-prof` -- and the reader
has to be pointed at it with `PROF_DIR=` because `/start_profile`'s body cannot move the directory (`extra="ignore"`).
The second failure is worse and was measured on this box the same night: **the torch profiler and CUDA graphs do not
coexist here.** With `PROF=1` on the production recipe (graphs ON, TP4, MTP=2, vLLM 0.32.0) the serve came up clean,
answered `/start_profile` + `/stop_profile` with 200 and wrote four rank traces for an idle profiler window, then died
on the first real request: `profiler_start` at 00:46:42, a 7,504-token prefill scheduled at 00:52:08, workers stopped
responding, `shm_broadcast.acquire_read` raised `TimeoutError`, EngineCore fatal, `/stop_profile` 500. Same family as
the one already written down for Super VL in [notes/nemotron-super-vl.md](nemotron-super-vl.md) ("workers stop making
progress ... EngineCore dies with RPC call to sample_tokens timed out and the trace directory stays empty") -- except
that note's case narrowed `torch_profiler_activities` to `["CUDA"]`, and **this one used the platform default**
(CPU+CUDA), so narrowing is not the discriminator; graphs are. The glm53 eight-rank breakdown that this flag was added
for predates v0.32.0 and this checkpoint, and does not carry over.

What that costs: number 2 below (real per-kernel bandwidth against the 78-79.6% dense-share arithmetic) cannot be
taken on the production shape at all today. The options, in the order I would try them -- each is one boot:
`EAGER=1 PROF=1` with a SMALL `--depth` (the byte table divides per-layer kernel counts by `calls_per_pass`, so depth
buys nothing there and 255k tokens of profiled prefill is pure risk; ~2k words exercises every layer just the same) --
but an eager arm's tok/s and GB/s are not production numbers, only its byte split is; or leave number 2 as config
arithmetic and say so in the article. Do NOT retry `PROF=1` on a graphs launch expecting a different answer.

**The dense arm dies at `profile_run` with an `assert_size_stride` on `(3072, 2048)`.** Not a kernel bug -- a cache
bug. `R9K_DENSE_MXFP4` repacks weights *after* load, and vLLM's standalone AOT compile cache does not see that: the
dense launch loaded the same artifact hash as production (`torch_aot_compile/0ffa2afb...`, last written Dec 6) and
ran a graph compiled against bf16 weights. `(3072, 2048)` is the per-rank merged GDN `in_proj_qkvz`
(`(8192+4096)/TP4` rows x K=2048); the packed tensor arrived where the cached graph wanted bf16. Fixed by construction
in `serve/native.sh`: when `R9K_DENSE_MXFP4` is set it exports `VLLM_DISABLE_COMPILE_CACHE=1`, which gates both the
disk load and the write-back (`vllm/compilation/decorators.py`), so an arm cannot read another arm's graph or poison
production's. Cost: one cold compile, and the dense arm's tok/s is then measured on a freshly compiled build -- say so
when quoting it next to a base number that came off a warm cache.

**The two arms' acceptance differs by more than the quantisation should explain.** Check the MTP head before
blaming the arm: upstream moved the drafter's weights on 2026-12-07 ([notes/qwen4-mtp-head-2026-12-07.md](qwen4-mtp-head-2026-12-07.md)),
and a pack pulled before 12:22 UTC drafts against an older head than one pulled after it. Both receipts carry the
plugin commit; neither carries the checkpoint's MTP revision, so write the head down by hand for the window.

**The dense arm's answers move.** That is the gate doing its job: `QUALITY=1` runs 14 questions × 6 greedy reps
and compares. A moved answer with `REPS=6` agreement below 1.00 is a real difference, not jitter — the family's
known jitter is depth drift, and `bench/greedy_stability.py`'s bit-identical check is what separates them.

---

## 4. The four numbers to bring back

Each one answers something a published table on either side of this comparison cannot:

1. **Does 4-bit dense move c16/c32 throughput?** `wb-c1.json` vs `wb-c32.json` for both arms. Expected if the
   arithmetic is right: single-stream barely moves (13.3% of bandwidth is not the bound), c16 moves a lot
   (100.8% is). If c16 does *not* move, the bound is not bandwidth and `notes/quant-headroom-research.md` §4's
   premise is wrong — that is worth as much as a win.
2. **Real per-kernel bandwidth, against the 78–79.6% dense-share arithmetic.** `weight_bytes.py` measures bytes
   and GB/s per kernel family from a live serve. The config says dense is 78.0% of a step; if the measurement
   disagrees, the config arithmetic is wrong and every estimate built on it is.
3. **GSM8K-200 for both 4-bit arms** — the gate neither has. MXFP4 experts passed 96 vs 97 on GLM-5.3-Flash and
   78.3% vs 78.0% draft acceptance, which is the standard this has to clear, not beat.
4. **The full-window aggregate cell.** 48 waves × 4 workers at 256K. Every published table on both sides is
   short-wave (300–1,200 tokens) or single-stream; this is the number nobody has, on either side of the fence.

A fifth condition, recorded here rather than in the numbers: all four must be taken on **one** MTP head, and this
repo's published ~200 tok/s / 2.21 tok-step was taken on the pre-2026-12-07 one.

Write them into `notes/quant-headroom-research.md` with the receipt path beside each, and update the article's
"this cell is unmeasured" wording (`~/Documents/r9700-outreach/2026-12-07-qwen4-35b-a3b-4x-r9700.md`) once the
long-wave receipt exists.

---

## 4b. What came back on 2026-12-08, and what it says

Both arms measured the same night, same box, same script, sidecar group resident (7 processes), production recipe
(TP4, MTP=2, 256k window, graphs on). Receipts: `bench/results/gates-base-20261208/` and
`bench/results/gates-dense-20261208/`; the dense arm's throughput run is `quant-ab-dense-20261208-024448/`. The
dense arm converted **120 linears per rank, 0 failures** (`~/logs/dense-arm4-1208.log`) -- confirm that line before
quoting any of its numbers, because an earlier launch that converted 0 also came up healthy (§3).

| | base | dense MXFP4 |
|---|---|---|
| @32 x300 aggregate (3 samples) | 1541 / 1520 / 1510 | **1563 / 1573 / 1580** |
| @32 x1200 aggregate | 1611 / 1614 | **1672 / 1664** |
| @16 x300 aggregate | 1361 / 1517 / 1509 | **1506 / 1504 / 1567** |
| power, busy=100 only (median) | 249 W/card | 253 W/card |
| prefill tok/s @9.3k -> @131k | 14400 -> 11647 | 14618 -> 11848 |
| single-stream decode (noisy, see below) | 223 / 177 / 205 / 203 | 180 / 259 / 190 / 175 |
| answers gate (14q x 6 reps) | agreement 1.00, identical 14/14 | agreement 1.00, identical 14/14 |
| **GSM8K-200** | **95.00% (190)** | **94.00% (188)** |

**Number 1 answered, and the answer is smaller than the model predicted.** At concurrency 32 the 4-bit dense arm is
~3% faster (1572 vs 1523 aggregate over three samples each; +3.5% at x1200), for ~1.6% more power per card. The
arithmetic in §4 expected "c16 moves a lot", because it puts the box at 100.8% of bandwidth at c16 and says dense is
79.6% of weight traffic -- taking dense to 4 bit should cut a step's bytes from 3.53 GiB to about 1.5, i.e. the
`if_dense_were_4bit_TBs_at_680_steps_s` line dropping 2.58 -> 1.07 TB/s. **Three percent is not that.** So either the
box is not bandwidth-bound where the model thinks it is, or the W4A8 path spends what it saves on dequantisation and
fp8 activation quantisation. That is the finding: `notes/quant-headroom-research.md` §4's premise does not survive
contact with a measurement, and per §4's own words that is worth as much as a win.

**Number 3 answered: no measurable quality loss.** 188 vs 190 of 200. At n=200 the standard error on each is ~1.5pp,
so a 1-question-per-200 gap is noise; nothing here supports "4-bit dense costs accuracy" on this pack, and nothing
supports it being free either -- 200 questions cannot resolve a 1pp difference. The answers gate is identical on both
arms (agreement 1.00, 14/14 replies byte-identical across 6 reps), which says the two builds agree with *themselves*
equally well; it does not compare them to each other.

**Single-stream decode from `depth_curve.py` is not a signal on this box and should not be quoted.** The same arm,
same depths, ranges 175-259 tok/s run to run -- the dense row's 258.9 at 32k sits between base's 176.5 and 204.9 at
its neighbours. `max_tokens=128` over one stream is too few tokens to average out MTP acceptance variance; the @32
aggregate, three samples each, is what to quote.

**Number 4 came back later the same night, on the running production-shape engine -- no reboot, no downtime.**
Receipts `bench/results/longwave-base-20261208/{longwave.json,longwave-256k.json}`, sidecar snapshot beside them
(7 residents). Base arm only; there is no dense counterpart yet.

| wave (measured, not warm-up) | wall | aggregate | per-stream median | TTFT p50 / p95 | prefill mean |
|---|---|---|---|---|---|
| 8 x ~148.5k tok in flight | 93.7 s | **12.5 tok/s** | 3.5 [2.9..168.2] | 56.9 / 91.4 s | 3,800 tok/s |
| 4 x ~261k tok in flight | 110.3 s | **3.2 tok/s** | 4.1 [2.5..207.0] | 82.1 / 109.3 s | 4,894 tok/s |

The cell is filled and it is brutal: 3.2 tok/s aggregate at 4x256k against probe32's ~1,570 at 32x300 -- a factor of
~490. The shape of the collapse is visible in the TTFT column rather than hidden inside an average: 28 / 55 / 82 /
109 s is an arithmetic series with ~27 s spacing, i.e. **the four prefills are effectively serialised** behind
`--max-num-batched-tokens 8192`, and each stream's decode rate (2.5-4.7 tok/s) is measured while the others are still
being prefilled. So at this depth the box is not KV-bound and not bandwidth-bound in the way §4 assumed -- it is
prefill-pipe bound, which is what `notes/context-256k.md` measured as an arithmetic series too. Anyone quoting a
"tok/s at 256K" number from a short-wave table is quoting a different regime.

### 4b. The dense arm owes the 4x256k cell — one command, and the delta is printed

The base cell above is measured; **there is no dense counterpart**, so the one comparison that would settle whether
4-bit dense is a default is still half a table. This is what it costs on a box that is already up, no reboot:

```bash
cd ~/r9700-stack && git pull

# the dense arm's long-wave, diffed against base's receipt as it runs. Same presets and same MAXOUT, or the two
# numbers are two regimes rather than two arms -- longwave.py refuses quietly on neither and says so loudly.
#
# LW_PRESETS is written out rather than inherited: the receipt named below carries exactly one preset, 4x260864,
# and --compare matches on (preset, wave), so a default of `8x131072,4x262144` yields zero pairs -- the whole table
# comes back "this run only" against "the receipt only", 30 minutes of window spent on two regimes side by side.
# (It was worse than useless before 2026-12-11, when that default's deep preset was 4x262144: 262144 + 256 out +
# 1024 headroom over a 262144 window is refused before any request is sent. The largest depth that fits is
# 262144 - 256 - 1024 = 260864, which is where that receipt's number comes from.)
R9K_DENSE_MXFP4=1 MODEL_DIR=$HOME/models/<pack> \
LW_PRESETS=4x260864 \
LW_COMPARE=bench/results/longwave-base-20261208/longwave-256k.json \
bash bench/quant_ab.sh dense LONGWAVE=1
```

For the other cell, pair `LW_PRESETS=8x131072` with `longwave.json` (it carries both `8x131072` and the refused-era
`4x262144`, whose wave lost most of its workers). **Both receipts are box-local -- only `bench/results/*/index.json`
is committed** -- so on another machine `LW_COMPARE` points at a path that does not exist until the receipt is copied
across; the delta is printed here because the two arms were measured on one box, one night, one window.

`LW_COMPARE` is why this is one command instead of two terminals: `bench/longwave.py --compare` prints the delta
**next to the measurement**, matches on `(preset, wave)` and falls back to each side's latest measured wave when
the two runs took different wave counts (labelled, because a hand-copied table would have compared wave 2 against
wave 3 silently). It warns on a differing window or `max_tokens` — the mistake `e44ceec` made was 334k of words in
a 262k window — and names a receipt whose waves carry failed requests, because a 4-worker wave that ran 3 workers
has an aggregate for a box that was never there.

**The bound, computed before the window is spent -- and this cell cannot see dense.** The receipt's per-worker
rows (`longwave-256k.json`, wave 2) put the whole wall in prefill, and then the arithmetic says how much of it
dense is allowed to move:

| measured | |
|---|---|
| TTFTs, one per stream | 28.10 / 55.26 / 82.06 / 109.26 s, spacing 27.16 s; **wall 110.29 s = the last TTFT** |
| prefill tokens, all four | 1,044,000 -> **9,466 tok/s box-wide** |
| steps/s, at the production `--max-num-batched-tokens 8192` | 9466 / 8192 = **1.156** (one 8192-token chunk every 0.865 s) |
| weight traffic in that regime | 3.53 GiB x 1.156 = **4.38 GB/s**, i.e. **0.17% of the 2.56 TB/s** spec (4 x 640 GB/s) |
| what dense's saving is worth there | (2.81 - 0.75) GiB x 1.156 = **2.55 GB/s = 0.10%**; if the 3.53 GiB is read per CARD rather than box-wide, x4 = **0.40%** |
| the threshold §4b sets | **3%** |

So the cell is short of the threshold by **7.5x to 30x**, and W4A8's dequantisation plus fp8 activation quantisation
is a cost inside a compute-bound prefill step, not a saving -- the delta may come back negative. What settles it is
that chunked prefill at 8192 tokens/chunk amortises one weight read over 8192 tokens; the same arm's +3.2% at
@32x300 lives in decode steps, where a read is amortised over 16 rows instead. Two regimes, two shares of step
time, two orders of magnitude apart -- which is why one arm's win and the other's null are the same measurement.

**It is a function of `NBT`, not a law.** The share goes as prefill_rate / NBT: at `NBT=512` the same numbers give
1.6-6.4% and dense's saving would be visible in this cell. `NBT` stayed at 8192 because 16384 measured BACKWARDS
(cold prefill 6,787 -> 5,310 tok/s, TTFT 4.43 -> 5.66 s, `serve/native.sh:68`). To see dense at depth without
changing `NBT`, change the preset instead: `LW_PRESETS=4x16384 LW_MAXOUT=4096` puts ~7 s of prefill against ~20 s
of decode, which is the regime where the +3.2% should reappear.

**What settles the question.** If dense moves 4x256k by more than the ~3% it moved at concurrency -- which the bound
above says it cannot do by bandwidth -- the collapse is not purely prefill-serialisation and
`--max-num-batched-tokens` is not the whole story. That is the wager worth the window, more than the yield: a >3%
pass would falsify the prefill story, while a null merely confirms arithmetic already derivable from committed
numbers. If it does not move — and
the 3% at c32 plus number 3's 188 vs 190 both point that way — then 4-bit dense is a **memory** decision here, not
a throughput one, and the honest sentence for the article is that the trunk's 78% share of weight bytes buys
bandwidth headroom this regime cannot spend.

**Number 2 is still missing.** No per-kernel bandwidth: this launch carried no profiler, so `weight_bytes.py` drove
fine and exited 3 with no receipt (§3 has why `PROF=1` cannot simply be added -- graphs). Its interpretive value has
dropped since number 1 came back at 3%: an eager trace's GB/s is not comparable to a production shape, and the byte
split it would confirm (3.53 GiB/step, dense 79.6%) is already known from config arithmetic.

---

## 5. Where to stop if the window closes

Everything above writes a receipt as it goes, under `bench/results/quant-ab-<label>-<ts>/`. An arm that died at
step 3 is a partial receipt with `index.json` naming what completed — **do not restart it from zero**, point
`COMPARE` at what exists and take the missing measurement in the next window. The receipts carry the arm's env,
the plugin version and the commit, so a number quoted later is traceable to the build that produced it.

Rollback, if the dense arm needs the box back for production: `R9K_DENSE_MXFP4` is opt-in and off by default,
so production is untouched until someone sets it — `./stop.sh` then `serve/native.sh` with no env restores today's
shape exactly, and `serve/lib/after-up.sh` brings the CPU group back with it.