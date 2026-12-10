# TensorFold rc3o on one R9700: jayleaton's Qwen4-35B-A3B recipe, audited (2026-12-10)

*What: an audit of [jayleaton/qwen4-35b-a3b-tensorfold](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold) at
`ccaa9fcb625fa85add1642f9cf6e90b3c84817b0` (PR #16, release **rc3o**, cloned 2026-12-10), triggered by a community
post that quoted its headline numbers. Why it belongs in our notes: the post's 505.5 tok/s looked like it exceeded
the card's bandwidth roofline, the recipe turns out to be the most complete single-card R9700 record for this model,
and two of its claims touch notes we already carry -- [reaching-16.md](reaching-16.md) and
[r9700-4card-competitive-review.md](r9700-4card-competitive-review.md) §4. Everything below is read from the clone;
one license fact needed Hugging Face (blocked from this host over curl, checked through the browser).*

## 1. What it is

One stock Radeon AI PRO R9700 (gfx1201, 32 GB, 0 mV / 300 W stock), serving
[`jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3) on
**TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0, pinned at `c05d9ff3b879`,
pinned tree `4ecc0da25c31`, patched tree `3e915a0a09b2`; Zig 0.17.0, ROCm/HIP 7.17) via 19 engine patches
(`r9700/patches/hip` 0001-0019). A second checkpoint, kusuriya-labs' **EXL3-INT8 4.0 bpw** (`mul24 0x00DCD12D`),
is served by the same binary through grouped `i8a8` WMMA kernels. Every model file is pinned by HF revision, size
and sha256 in `r9700/pins.json`; measurements carry machine-readable receipts
(`r9700/receipts/r9700x1/bench-receipt.json`).

**Different engine from ours.** The 19 patches touch only `zig/kernels/hip/` and `zig/src/` -- no file-level
overlap with our one vLLM 0.32.0 patch in `patches/`; no kernel is directly portable. The value is architectural
(§3) and comparative (§2, §4), not code.

## 2. The numbers, and where the post's 505.5 actually sits

The post mixed two recipes; the repo's tuning table separates them (all rows 100% SHA-256 greedy-exact vs stock,
0 `dmesg` faults; DFlash2 = speculative default):

| Checkpoint / profile | code | edit | plain M=1 | 23.5K prefill |
|---|---:|---:|---:|---:|
| 4.36bpw-v3, stock 300 W / 0 mV / 1259 MHz | 434.0 | 690.1 | 146.3 | 13.61K |
| 4.36bpw-v3, 300 W / -80 mV / 1340 MHz | 457.8 | 727.5 | 154.3 | 14.48K |
| 4.36bpw-v3, 330 W / -80 mV / 1340 MHz | 459.5 | 735.9 | 155.1 | 14.86K |
| EXL3-INT8-4bpw, stock | 484.3 | 729.6 | 167.7 | 12.45K |
| **EXL3-INT8-4bpw, 300 W / -80 mV / 1340 MHz** | **505.45** | 760.1 | 175.9 | 13.00K |
| EXL3-INT8-4bpw, 330 W / -80 mV / 1340 MHz | 507.46 | 770.4 | 176.6 | 13.41K |

* The post's 505.5 is the INT8-4bpw row at -80 mV / 1340 MHz **with DFlash2 drafting** -- speculative decoding is
  what lifts decode past the ~400-430 tok/s weight-streaming roofline at 4 bpw on ~640 GB/s: each engine step bills
  the weights once but accepts several tokens. Our own draft arithmetic (rung 4's 16-per-round gate,
  [reaching-16.md](reaching-16.md)) is the same lever; 434.0 plain-DFlash2-C1 vs 146.3 no-drafts prices it at ~3x.
* **1385 MHz MCLK: silent greedy SHA-256 corruption, 0 dmesg faults** -- observed on soak edit replies and
  post-soak prefill. 1340 MHz is their verified-exact ceiling. A crash-free overclock is not a stable one; the
  canary is greedy token parity, not `dmesg`.
* 400K-token prompt on NVMe KV (`kv=nvme`): 7,036 prefill / 285.6-289.2 decode, 128/128 token-identical to rc3m,
  7.6 GiB of KV on SSD, 57 s warm time-to-first-token.
* C32 aggregate 922.7 tok/s (plain, distinct prompts 682.0); from ~4 streams up the server prices drafting against
  plain and mostly runs plain -- concurrency rows are plain rows.

## 3. The license question, resolved: DFlash2 drafter was unlicensed, then wasn't

jayleaton's `r9700/README.md` warns the default drafter
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is **unlicensed** and
ships `--no-drafter` (MTP-3, Apache-2.0 from Qwen) as the compliant fallback. Our [reaching-16.md](reaching-16.md)
says the same pack is "Apache-2.0, modified 2026-12-07". Both are true; the dates reconcile it:

* jayleaton pins revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`; its raw README carries **no license field**
  (checked 2026-12-10, browser -- HF answers nothing to curl from this host).
* The repo's commit history shows **e2d5734 "Add Apache-2.0 license", dated 2026-12-07** -- the same date our own
  reaching-16 note recorded. Current main shows "License: apache-2.0" in the sidebar.

**Consequence for us:** as of 2026-12-07 the drafter is Apache-2.0 and usable/redistributable **from current main**;
jayleaton's warning binds only his pre-12-07 pin. Our `DFLASH=$HOME/models/Qwen4-35B-A3B-Dflash2` route
(reaching-16 §2) needs no license caveat if the local copy is from main after that commit; if any copy on the box
predates 12-07, re-pull it.

## 4. Where this touches notes we already carry

* **[r9700-4card-competitive-review.md](r9700-4card-competitive-review.md) §4 is stale on this row.** It lists
  jayleaton at 335.7 code / 520.9 edit, 16 streams 921.6 / 620.0, 400K 5,433 / 189.8 -- rc3o moves those to
  **434.0 / 690.1**, C32 922.7 plain (682 distinct), 400K 7,036 / ~287. The review's conclusion ("one 4-bit card
  decodes this model as fast as our four cards do") holds, only stronger. Worth a follow-up commit; not done here.
* **The 16-row verify window is our rung 4's number, shipped.** Patch 0007 ("decode 16-row verify windows") and
  0013 ("window decode tiles above B=16") implement, on TensorFold, the same 8x2=16-per-round accounting our rung 4
  gate specifies for vLLM ([reaching-16.md](reaching-16.md), rung 4 commit `6335bd2`). When rung 1's
  `spec_ab.sh` measures our box's AL, rc3o's receipts are the off-box comparator that uses the same width.
* **The radiance family keeps consolidating.** rc3o's Credits adopt ideas from spizzerp
  (`qwen4-35b-a3b-r9700-radiance`), davetha (Radiance-IQ4R-V4-DFlash2 adaptive depth, measured by StillDeadcode's
  radiance) -- all already listed in our review §4 and [radiance-test-run.md](radiance-test-run.md). "Ideas only,
  no code copied" is stated for each.
* **The 41 GB n-gram table**: rc3o keeps "the per-layer embeddings and the 41 GB n-gram table" host-side, mmap'd.
  41 GB decimal / 2 B = 20.5e9 elements -- the same 10,000,384 x 2,048 PLE table our ledger computes at 20,480,458,752
  elements, held in **BF16** where we pin it in fp8 at 19.08 GiB
  ([qwen4-35b-a3b.md](qwen4-35b-a3b.md) packages table). Same table, different host dtype (ARITHMETIC -- their
  README does not name the dtype). Their host-RAM discipline is worth a look: only touched rows are read, prompts
  slow on cold page cache.
* **Their TP ceiling is our floor's strength**: `--tp > 1` refuses the drafter, drafter runs one rank, no TP over
  cards on this recipe. The 4-card TP4 route our Qwen4 ledger is building is precisely the shape rc3o cannot take.

## 5. Methodology worth absorbing into `bench/`

1. **Greedy SHA-256 parity as the universal canary** -- one hash per prompt, compared against a stock baseline; it
   catches both overclock corruption and engine regressions that no crash-based check sees. Harder than our
   `quality.py 95%` band for regression work; cheap to add to `bench/`.
2. **`drafted == plain, token for token`** across 15/15 spec cells, 16/16 concurrent streams and 3/3
   rejection-heavy prompts -- the exactness property our drafter notes have never demanded of DFlash-class drafters.
3. **Machine-readable receipts** (`bench-receipt.json`) and an append-only improvement log (the KaizenAI card's
   50-transaction PR-merge history) -- numbers stay attributable to the tree that produced them, `3e915a0a09b2`
   here.

## 6. Known limits (their words, `r9700/README.md`, for when we quote the card)

Raw `/v1/completions` prompts are never cached (chat is); from ~4 streams up drafting is priced out and mostly runs
plain; 400K TTFT 57 s warm / 63 s cold; n-gram mmap means cold-cache prompts read from disk; `kv_dir` must be SSD,
never tmpfs; drafter is single-rank; kernels target RDNA 4 only.

## Sources

* `https://github.com/jayleaton/qwen4-35b-a3b-tensorfold` @ `ccaa9fcb` (PR #16, rc3o): `r9700/README.md`,
  `r9700/pins.json`, `r9700/patches/hip` 0001-0019, `r9700/receipts/`
* `https://kaizenai.codes/recipes/@jayleaton/qwen4-35b-a3b-tensorfold` -- the public card and transaction log
* `https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2` commits page (browser, 2026-12-10): `e2d5734` "Add
  Apache-2.0 license", 2026-12-07; pinned revision `cb9d9b2` raw README, no license field
* our own: `notes/reaching-16.md`, `notes/r9700-4card-competitive-review.md`, `notes/qwen4-35b-a3b.md`,
  `notes/radiance-test-run.md`, `notes/exl3-plan.md`