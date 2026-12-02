# Looped Qwen3.8-Flash-Next (`alesha-pro`): a recurrent-depth adapter, re-scored from its own traces, and what it would cost here

Asked whether `github.com/alesha-pro/Strata` (branch `feat/looped-qwen4exp`) and
`huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next` are worth bringing into this stack. Short answer: **the artifact
is real, its published numbers reproduce, and it does not belong on this box's serving line** -- it spends the one
resource we are short of (decode compute), it drops the feature that pays for half of our decode throughput (MTP),
and its measured win lives in exactly the workload shape we are not: long thinking, short outputs are a measured
regression there. What is worth keeping is the *technique* as a candidate arm for a future engine window, and the
fact that its evidence is auditable -- we re-scored it below from their own JSONL.

Checked 2026-12-02. Repo: fork of `Niko1221/Strata` (a CUDA-first consumer engine, "inkling" backend, GGUF packs,
DFlash2 drafting -- the same *role* as the radiance comparison in `notes/radiance-test-run.md`, on NVIDIA hardware).
Branch `feat/looped-qwen4exp` is now its default branch; the loop work landed 2026-12-01, ~8 h before this pass.
MIT, both repo and model repo. Model repo is **0.33 GB total**: one 281 MB overlay plus 731 x 2 per-item eval traces.

## 1. What it actually is

Not a new model, not a retrain: a **frozen-base adapter** that makes part of the trunk run more than once.

`ckpt_final.json` (the whole recipe):

```
arch qwen4_exp · core_start 16, core_end 32 · num_passes 4 (max_passes 8) · mode gated_workspace
mixer_rank 128 · entry_rank 128 · lora_rank 16 (targets routing_and_out) · lora_moe_router true
coda_lora_rank 16 / 8 layers · per_pass_conditioning true · dflash_bridges tap_layers [5,15,25,35,45]
loop_cd_omega 0.0 · loop_cd_ref prev · loop_cd_rms_match true · loop_cd_thinking true · step 200 · stage flash_stage2_rlvr
```

So: the recurrent core is layers **16..31** (16 of 48), 70.2M FP32 adapter params = 0.056 % of the base, base weights
untouched, depth `T` selectable at launch (their evals use `T=2`, which makes 48 layers behave as 64).
`LoopCD-Hidden` is an optional extrapolation across passes (`omega`, RMS-matched to the previous pass, gated to
thinking spans). The vLLM side is a genuine `vllm.general_plugins` package (7 files, 4.4k lines): it registers
`LoopedQwen4ExpForCausalLM` and **builds itself on top of vLLM's own `qwen4_exp` classes**, with an explicit
`current_platform.is_rocm()` branch to `vllm.models.qwen4_exp.amd.model` (0.34 layout) and a fallback to
`vllm.model_executor.models.qwen4_exp`. Its `SlicedLoRALinear` wraps the frozen `QKVParallelLinear` /
`MergedColumnParallelLinear` / `RowParallelLinear` and proxies `quant_method`, so the base stays quantized and the
low-rank path rides beside it -- that part is well built.

No AMD result exists anywhere in the repo or the card: the ROCm branch is coded, the published numbers are H200.

## 2. Their claim, recomputed from their published traces

They publish per-item JSONL for both arms, which is rare and worth rewarding. We pulled it and counted (one trailing
row per file carries no item id and is not scored, so the denominators come out exactly as documented):

| suite | n | their `T=1` -> `T=2` | our recount from their traces | discordants | McNemar z |
|---|---:|---|---|---|---:|
| LiveCodeBench v6 | 175 | 77.71 % -> 85.71 % (+8.00 pp) | **136 -> 150** | **+18 / -4** | **2.98** |
| HumanEval+ (direct, no-think) | 164 | 84.15 % -> 79.88 % (-4.27 pp) | **138 -> 131** | **+1 / -8** | **2.33** |
| HumanEval+ (think) | 164 | 82.32 % -> 82.93 % (+0.61 pp) | **135 -> 136** | +5 / -4 | 0.33 |
| all three above | 503 | -- | 409 -> 417 | +24 / -16 | 1.26 |

Token and truncation claims also reproduce: HumanEval+ direct 250.8 -> 220.6 avg tokens (they say 252 -> 222,
-12.0 %), LCB 26,116 -> 17,379 (-33.5 %), 64k caps 30 -> 11.

Read the table rather than their headline: **the +8 pp on LiveCodeBench is statistically real, the -4.27 pp on the
no-think HumanEval+ slice is also statistically real, and the aggregate "+0.96 pp" is not distinguishable from noise**
(their own +29/-22 gives z = 0.98). A technique whose measured effect is "much better at long agentic coding, worse
at short direct answers, a wash overall" is a *specialist*, and their own wall-clock columns say the payback only
arrives in the long-thinking suites: LCB -5.1 %, GPQA -3.9 %, but **HumanEval+ think +74 % and direct +61 % wall** --
the -34 % token saving does not repay 33 % more compute per token once the outputs are short.

## 3. What it would cost on this box (Expected, not measured)

Two costs, and the second is the one that ends the conversation.

**(a) The loop itself.** `T=2` over a 16-layer core of 48 is 64 effective layer visits, i.e. **+33 % of the per-layer
decode work**. From the decode-step denominator in `notes/decode-step.md` (16.4 ms step, 11.4 ms of kernels;
hyper-connection 3.48, routed MoE 2.65, dense fp8 1.90, MoE glue 1.40, shared expert 0.82, GDN 0.75, all-reduce 1.25,
`hc_combine_norm` 0.29 -- essentially all of it repeating per visit), +33 % of ~12.5 ms is **+4.1 ms/step**, i.e.
16.4 -> ~20.5 ms, **about -25 % tok/s**. The adapter math itself is rank-128 mixers and rank-16 LoRAs: noise.

**(b) Speculative decoding is gone.** The plugin's `WeightsMapper` maps `"mtp.": None` -- it *drops* the MTP weights,
and there is no proposer/drafter path in the looped model at all. Our serving line runs
`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`, which is a large share of our decode
throughput. Their Strata engine needed explicit `dflash_bridges` at layers [5,15,25,35,45] to keep drafting alive
under a loop, because the trunk's hidden states now exist twice; nobody has done the equivalent for vLLM's MTP.
Stacked, (a) + (b) is on the order of **2.5-3x slower per token than the line we run today**. On an H200 that is a
rounding error; on four R9700s at a 16.4 ms step it is the whole budget.

## 4. Integration against our plugin, honestly

- The trunk choice is `_import_vllm_qwen4_exp()`: it wants `Qwen4ExpModel`, `Qwen4ExpDecoderLayer`,
  `Qwen4ExpForCausalLM` from a vLLM module. **On this box those exist in both venvs** -- `vllm/models/qwen4_exp/{amd,nvidia,common}`
  is present in 0.32.0+rocm723 as well as 0.34.0+rocm100, so their README's "vLLM 0.34+" is about their FP8 recipe,
  not about the module layout. Checked on the real code, not by grep: with the package on `PYTHONPATH` (no install,
  devices hidden), `build_qwen4_exp_classes()` succeeds under both interpreters and binds

  ```
  LoopedQwen4ExpModel -> vllm.models.qwen4_exp.amd.model.Qwen4ExpModel -> torch.nn.Module
  ```

  i.e. it takes the **ROCm branch** and lands on the stock class our own plugin wraps. Version is not the blocker.
- Our own arch classes (`r9700_vllm/models/qwen4_exp.py`, 443 lines) are **thin subclasses of that stock ROCm class** --
  forward/compute graphs are stock; everything we add is at construction and weight-load time: the tcclaviger
  quant-name compat (`weight_scale_inv` -> `weight_scale`, dropping the fork's fp8-attention scales and the
  fork-private 4-bit draft head), int6 PLE table, exact-size pinning for UVA expert offload, quantized LM heads, our
  QSA sparse attention (`attn/qsa.py` + `kernels/r9k_qsa.hip`) bound onto every full-attention layer, and MTP expert
  re-quantization.
- **The looped class re-derives the model container, so all of that is bypassed.** What `R9kQwen4ExpForCausalLM`
  actually contributes, item by item, is:
  `construction_scope()` around `__init__`; ten installers (`qsa`, `ple_conv`, `hc`, `router`, `hc_mix`, `shared`,
  `route`, `fold`, `pipe`, `memsnap`); `load_weights` through `_load_target` plus `_hc.quantize_fp8` and the shadow
  LM head; `compute_logits` through the quantized head; and three arch-level classmethods
  (`get_mamba_state_shape_from_config` / `..._dtype_from_config` / `get_mamba_specs_from_config`) that tell vLLM how
  to size our one-page-per-request GDN state under speculative decoding. The looped class defines **none** of the
  five groups, so a looped run today would silently use stock PLE construction, stock QSA, stock MoE glue, stock LM
  head and stock GDN page sizing, and would probably not load our MXFP4/GPTQ checkpoint at all (the scale-name and
  draft-head rewrites are ours). A faithful port is a class that derives from `LoopedQwen4ExpForCausalLM` and re-runs
  that list -- ~40 lines -- **plus** re-validating ten installers against a trunk whose layers now execute more than
  once. That is a day of work and a full re-validation, not a `pip install`. Class-level patches that key on
  functions/classes rather than arch names (`compat/qsa_kvfp8`, the GDN `in_proj` merge, the MoE method in
  `quant/ct.py`) would still apply, which is the one friendly part of this.
- Per-pass state: the loop visits QSA and GDN layers multiple times. Their README claims "Native V1 Hybrid KV +
  GatedDeltaNet / QSA Cache" and the Strata engine says "isolated per-pass GDN + QSA state", but nothing in the repo
  exercises that on ROCm, and our `R9K_QSA_KVF8` fp8-KV practice plus the QSA indexer metadata are our own surface.
  This is where a port would actually be measured.
- Adjacent, not part of this: the same repo pushes an "abliterated / uncensored" control-vector pack
  (`--control-vector-scaled`, refusal-direction GGUFs). The looped adapter is a separate artifact and does not need
  it; we would not bring the refusal-removal half in. The 27B sibling (`LoopedQwen3_5ForCausalLM`) is a worse bet for
  us than the Flash-Next one: upstream `qwen3_5` greedy decode on RDNA4 is an open bug we watch
  (`notes/upstream-watch.md:103`, vllm#71026), and we already ship our own `r9700_vllm/models/qwen3_5.py`, which the
  looped 27B class would bypass the same way.

## 5. Decision, and the cheap version of a follow-up

**Not introduced.** Not now, not as a serving line: it costs ~25 % of a decode step to buy a technique whose real
measured win is long-horizon coding, whose short-answer behaviour regresses on this model, and whose only aggregate
claim is inside noise -- while giving up MTP, which is worth more to us than the loop is worth in quality. Our own
decode work (`notes/decode-step.md`: 16.42 -> 14.4 ms, 199 -> 225-228 tok/s) is a better use of the same budget.

Two things to keep:

1. **If** a future window ever runs a validated 0.34 / ROCm-10 line (`notes/upstream-0.34-audit.md`), a looped arm is
   cheap to *try* once the container-port question is answered, and it should be run as: `T=1` identity control
   (`VLLM_LOOPED_CKPT=none`) to prove the plumbing and our QSA binding survive, then `T=2, omega=0.0`, on
   LiveCodeBench-style long generations only, with MTP off and reported separately. Adapter is 281 MB:
   `hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json --local-dir ./looped-adapter`
   (not fetched today; nothing here needs it yet).
2. **The technique is the interesting part, not this repo.** A trained recurrent-depth adapter at 0.056 % of base
   weights, switchable at launch, with per-item traces published -- that is the shape of a change we could want to
   make ourselves later, and it composes with quantization rather than fighting it.

## 6. Reproducing section 2

The traces are plain per-item JSONL (`arm`, `T`, `omega`, `i`, `finish`, `passed`, `tokens`, `think_tokens`, `text`);
one row per file carries no `i` and is not part of the denominator, which is why the files hold 176/165 rows for
175/164 scored items.

    export HTTPS_PROXY=http://192.168.1.200:16236      # HF resolve needs -L (temporary redirect)
    for f in livecodebench_v6_T1 livecodebench_v6_T2 humaneval_plus_direct_T1 humaneval_plus_direct_T2; do
      curl -sSL "https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/resolve/main/eval_flash_full/$f.jsonl" \
           -o "$f.jsonl"
    done

    python3 - <<'PY'
    import json, math
    load = lambda f: [json.loads(l) for l in open(f) if l.strip()]
    for s in ("livecodebench_v6", "humaneval_plus_direct", "humaneval_plus_think"):
        a = {r["i"]: bool(r["passed"]) for r in load(s+"_T1.jsonl") if r.get("i") is not None}
        b = {r["i"]: bool(r["passed"]) for r in load(s+"_T2.jsonl") if r.get("i") is not None}
        c  = set(a) & set(b)
        w  = sum(1 for k in c if not a[k] and b[k]); l = sum(1 for k in c if a[k] and not b[k])
        z  = abs(w-l)/math.sqrt(w+l) if w+l else 0.0
        print(f"{s:24} n={len(c)} {sum(a[k] for k in c)} -> {sum(b[k] for k in c)} +{w}/-{l} z={z:.2f}")
    PY

The McNemar normal approximation is fine here (4 <= w+l <= 22) and is deliberately the plain version: what is being
checked is whether a published delta survives its own discordant pairs, not a subtler correction.
