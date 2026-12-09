# vLLM 0.35.0 (2026-12-08): the sync question, re-asked one day late -- and the two premises it falsifies

v0.35.0 shipped 2026-12-08. Two standing decision points pointed at it: the 2026-12-04 hold decision
(commit `33df1cd`, "don't upgrade; the reason is upstream's state, not our plugin") and this file's own
predecessor's addendum (`notes/upstream-0.34-audit.md`, 2026-12-05): *"Re-ask the question **when v0.35 is
cut**: at that point the shim and the G8 `--chat-template` workaround become deletable."* Checked against the
tag rather than remembered. **The re-ask fires; one premise is false, two moved in our favor, and the cost
side got more expensive.**

---

## 1. What v0.35.0 is installable as -- the platform answer

Verified from the wheel index and Docker Hub, 2026-12-09:

| | 0.34.0 (audited 12-02) | 0.35.0 |
|---|---|---|
| ROCm wheel | `0.34.0+rocm100`, **cp312** | `0.35.0+rocm101`, **cp314 only** -- `wheels.vllm.ai/rocm/0.35.0/rocm100/` 404s; there is no 3.12 or 10.0 build |
| torch pin | 2.13.0+rocm10.0.0 | 2.13.0+**rocm10.1.0** |
| AITER / MORI | 0.1.28.post1 / -- | **0.1.30.post2 / 1.2.4** (#62536, #69442) |
| Docker | `v0.34.0` (rocm100, py3.12) | `v0.35.0-rocm101` -- all release images move to **Python 3.14** (#68457) |

This box is py3.12, ROCm 7.2 python userspace on a 10.1 system and 7.1.9 KMD. So 0.35 is not a wheel swap
off 0.34's audit; it is that audit **plus** a Python 3.12 -> 3.14 move, a ROCm 10.0 -> 10.1 torch move, and a
rebuild of every `r9k_` `.so` and the serving image against 3.14 (our Dockerfile's BASE moves from
`v0.33.0-rocm100` to a 3.14-based tag). The port items 0.34 already carries are unchanged: `spec:mtp`'s target
is still gone (v0.35.0's `vllm/v1/spec_decode/` is still `__init__.py, dynamic/, metrics.py` -- verified at
the tag), `orjson`, `--block-size` 16 -> 64 default, post-capture KV sizing.

## 2. Premise falsified: #71659 is NOT in 0.35.0, so the shim does not retire

The 12-05 addendum expected the merged Qwen4 MoE tree (#71659, merged 2026-12-04T17:23Z) to be the reason to
move at 0.35. It is not there:

- `compare/v0.35.0...937ab383` (the merge commit): **diverged, ahead by 267** -- the merge is not an ancestor
  of the tag; the release branch was cut before 12-04.
- No `vllm/models/qwen4_moe/` at the tag (404); the release notes' Qwen items are Qwen4Exp/3.5 NVIDIA-side.
- #66130 (FlyDSL MXFP4 RDNA4) and #71090 (RDNA serving fixes) are still **open** at 0.35 too.

So every reason the 12-04 decision named for waiting is still a reason to wait: **nothing we want is in
0.35.0.** The shim (`tools/qwen4moe-shim.py`) and the `--chat-template` workaround stay load-bearing; their
retirement waits for #71659 to be *released* (0.36, plausibly) or a source build of main.

## 3. Two premises that moved -- and moved earlier, at 0.34

Read at the tags, not from PR bodies:

1. **AMD QSA already accepts `fp8`/`fp8_e4m3` natively at v0.34.0**, not 0.35. `amd/qsa.py` carries the dtype
   tuple (`v0.34.0` lines 111-127; `v0.35.0` lines 155-178, now with `octave_k3v4/k3v3/k3v3_compact`):
   "Qwen4Exp QSA requires a BF16, FP8-e4m3, or Octave main KV cache". The 0.34 audit's `compat:qsa_kvfp8` row
   ("declined on both -- probe limit") never got this checked because the probe cannot answer it without a
   model config. Consequence: **our fp8 work's retirement is available one release earlier than recorded** --
   `compat/qsa_kvfp8.py` and the three-guard workaround can go at 0.34, while the fp8 branch of
   `r9k_qsa.hip` stays as our fast path (the kernel was 7-11% faster than the Triton reader it replaced).
2. **0.35 ships RDNA4 Octave KV** (#67844, release notes: RDNA improvements) -- 3-4 bit main KV with RDNA4
   kernels, the next capacity step past our fp8 (pool 1,021,931 tokens / 3.90x at 262k). This is gates
   **G17/G18** in `notes/qwen4-35b-a3b.md`, and it is the one 0.35 item with a prize we have not banked.

Also relevant, all **Reported** (PR bodies, not our shapes): `ROCM_RDNA_ATTN` (#63383, RDNA attention tables
-- a yardstick, our private attention is ahead), fused AITER gluon GDN decode +2.2-3.1% tok/s (#61428), QSA
HiSparse (#59209), fused GDN MTP verify to 16 tokens (#70253), and AITER 0.1.30.post2 -- newer than this
box's 0.1.24.post1 that the `AITER=1` arm (12-04) is waiting on.

## 4. How we sync -- the same three stages, priced

The mechanism did not change; the 0.34 audit built it and it is repeatable:

1. **Zero-cost audit (no window, no card).** 0.34 -> 0.35 is a source diff the same way 0.33 was
   (`notes/vllm-0.33.md`, 107-commit read) and 0.34 was (`notes/upstream-0.34-audit.md`): run
   `tools/vllm-compat-probe.py` under both, checking the 18 attach pieces and the `compat/gate.py` TESTED
   targets (`spec:mtp` re-anchor-or-drop, `mm_last_turn` seam, the model subclasses). **Blocked on hardware:**
   the probe imports vLLM, and 0.35 needs py3.14 + torch 2.13+rocm10.1 installed -- a CPU-only 3.14 venv with
   the wheel is enough for imports (no HIP context; the SVM-wedge rule keeps cards out). This is the one new
   cost 0.35 adds to the audit path: a 3.14 staging venv instead of `cp -al` of the 3.12 one.
2. **The launch (the expensive part, unchanged).** Per the 0.34 audit's protocol: `bench/gate.sh`
   (MemAvailable >= 55 GiB, SwapFree >= 6 GiB, VRAM < 512 MiB), `--no-sidecars`, `probe32`, then the rows the
   upgrade actually moves -- **`--block-size` 16 vs 64** (#63231, default changed under us at 0.34), post-capture
   KV pool (#56492), MTP acceptance (our 2x decode claim), needles at 30k/150k/250k, paired GSM8K. ~1-1.5 h
   smoke (5-30 min downtime), 3.5-5 h publishable paired across two windows. If 0.35: plus a kernel rebuild
   pass (`kernels/build.sh` against 3.14 / ROCm 10.1) before any of it.
3. **After adoption.** Add the pin to the gate's TESTED tuples only after a launch validates it; retire
   `compat/qsa_kvfp8.py` (available from 0.34, section 3); move `docker/Dockerfile`'s BASE; re-check every
   model subclass against the new tree; delete `~/venv-034` once its question is settled.

## 5. Recommendation

**Hold 0.32.0+rocm723 -- the 12-04 decision survives its own trigger.** 0.35.0 is a platform migration
(py3.14, ROCm 10.1, kernel rebuilds) that delivers **none** of the three things we listed as reasons to
upgrade, while 0.34 -- one release back, cp312-compatible -- already contains the fp8-QSA retirement. The
shape of the next move is now cleaner than it was:

- **If the platform migration gets paid once, pay it at 0.36, not 0.35** -- #71659 should be in it, and the
  shim + chat-template workaround retire in the same move instead of waiting a release after paying.
- **The 0.34-audit's open question is now cheaper than 0.35**: if a migration is wanted sooner (Octave KV,
  AITER 0.1.30.post2, `ROCM_RDNA_ATTN`), 0.34 is the stepping stone; 0.35 doubles the platform move for no
  new plugin-side prize.
- **Zero-cost, this week**: the windows already earmarked on 12-04 -- `AITER=1` and NSEQ=64 arms on the
  current pin -- stay the plan. The one correction to carry forward: fix the 0.34 audit's checklist line
  ("fp8 QSA at 0.35") to say 0.34, and its shim-retirement line to say 0.36.