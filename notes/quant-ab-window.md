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
| total, everything on | **~60–75 min**, two boots | one per arm |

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

Write them into `notes/quant-headroom-research.md` with the receipt path beside each, and update the article's
"this cell is unmeasured" wording (`~/Documents/r9700-outreach/2026-12-07-qwen4-35b-a3b-4x-r9700.md`) once the
long-wave receipt exists.

---

## 5. Where to stop if the window closes

Everything above writes a receipt as it goes, under `bench/results/quant-ab-<label>-<ts>/`. An arm that died at
step 3 is a partial receipt with `index.json` naming what completed — **do not restart it from zero**, point
`COMPARE` at what exists and take the missing measurement in the next window. The receipts carry the arm's env,
the plugin version and the commit, so a number quoted later is traceable to the build that produced it.

Rollback, if the dense arm needs the box back for production: `R9K_DENSE_MXFP4` is opt-in and off by default,
so production is untouched until someone sets it — `./stop.sh` then `serve/native.sh` with no env restores today's
shape exactly, and `serve/lib/after-up.sh` brings the CPU group back with it.