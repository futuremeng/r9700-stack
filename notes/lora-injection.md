# LoRA injection on r9700-stack: plan, compatibility verdict, and the 120 handoff (2026-12-11)

Item 48, digital-education line. The KnowledgeLora repo (gitea jiulultd/KnowledgeLora, local
`/Users/futuremeng/github/futuremeng/KnowledgeLora`) trains course knowledge into hot-mountable vLLM LoRA
adapters; this stack is the kernel+plugin layer that has to be able to serve them. Training/eval were定型 on
the vLLM 0.28 era (single 3090); this box serves 0.32-era stock vLLM natively. The adapters and the final base
pair are being delivered by the education line (item 45 pipeline adds a Qwen4-35B-A3B-base version); nothing
below waits on that delivery except the 120 on-box test itself.

## 1. How the machines are reached (as of 2026-12-11)

| box | address | login | role |
|---|---|---|---|
| 120 | `192.168.1.120`, hostname `jiulu-9700` | `jiulu@` -- **key auth works from the dev Mac since 2026-12-11** (owner added `~/.ssh/id_ed25519.pub`, the key that also opens 100; before that day every stored key refused and the percard ladder ran from the box console) | 4x R9700 gfx1201, production: Qwen4-35B-A3B TP4 256k, door :8080 (`serve/gateway.py`), engine :8180 via `serve/native.sh`, `~/venv-r9700` = vllm 0.32.0+rocm723, repo at `~/r9700-stack` |
| 100 | `192.168.1.100`, hostname `jiulu-GPU` | `jiulu@` with `~/.ssh/id_ed25519` | 2x 3090; education line's training/eval box; `/mnt/data/github/knlora-exp/` holds the first-round adapters; vllm 0.28.0 venv at `/mnt/data/services/narrative-operator-MinerU/.venv`; stackctl (dual3090-stack) lives at `/mnt/data/services/dual3090-stack/` |
| 150 | `192.168.1.150` | `jiulu@` + `~/.ssh/id_ed25519_150` | db-server; useful as a LAN probe only |

The 0.x subnet (192.168.0.100/0.155/0.123, the Proxmox host and VM100) has no route from this Mac. 120 and 100
talk over plain LAN; 120 reaches neither HF nor docker.io directly (weights historically came from
hf-mirror.com). 192.168.1.200:16236 is the foreign-network proxy and is for 100-side pip/HF only -- 120-side
pulls do not need it (owner correction 2026-12-11).

## 2. The injection plan (shipped in this tree)

The two routes, both stock vLLM, both now first-class knobs of the launchers:

* **Boot mount** -- `--enable-lora --max-loras N --max-lora-rank R --max-cpu-loras C
  --lora-modules name=path ...`. Adapters register under their own names before the first request.
* **Hot mount** -- `POST /v1/load_lora_adapter {"lora_name": ..., "lora_path": ...}` on the running engine.
  The route is gated on `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` (`vllm/entrypoints/serve/lora/api_router.py`
  attaches it only when set), and the gate must be in the **serve process environment** -- an export in the
  caller's shell does not always reach the child. `serve/native.sh` and `serve/serve.sh` now export it
  themselves whenever LoRA is on, per the repo's hygiene rule that env decides which code path runs.

Knobs (identical in `serve/native.sh` and `serve/serve.sh`; serve.sh also mounts each adapter path read-only
into the container):

| knob | default | meaning |
|---|---|---|
| `LORA=1` | off | enable the LoRA path with no static adapters (hot-mount only) |
| `LORA_MODULES=name=path[,name=path...]` | empty | adapters pinned at boot; each entry validated (has `=`, dir exists) -- a launch refuses before the GPUs start loading otherwise |
| `LORAS` | 2 | `--max-loras`; the education harness runs with 2 |
| `LORARANK` | 64 | `--max-lora-rank`; rank-32 adapters fit under it with room |
| `LORACPU` | 2 | `--max-cpu-loras` (CPU offload of inactive adapters) |

The defaults are deliberately the values `KnowledgeLora/run_eval.py` serves with, so the eval harness and a
launcher-started serve see the same engine.

Request conventions (measured on 0.28 2026-12-11, education line's坑清单 confirmed on 0.32 code):

* a request addresses an adapter as `"model": "<lora_name>"` -- e.g. `s32` -- **not** `base:s32` (that 404s);
  the base itself stays `"model": "base"` (whatever `--served-model-name` says).
* `/v1/load_lora_adapter` answers **200 with a plain-text body, not JSON** on success.
* `POST /v1/unload_lora_adapter {"lora_name": ...}` removes it; a name may be re-loaded after unload.
* hot-mount is亚秒级 on the education line's 3090 numbers (TTFT 0.055 s mean vs 0.162 s for the 8 KB-prompt arm).

Recipe visibility: a LoRA launch writes its LoRA face into the recipe file (`lora` block in
`~/r9700-web-meta-<port>.json`: enable/max caps/boot module names/hot-mount env), and `tools/recipe-check.py`
now compares the launcher's LoRA flags against that block, so a test serve left running with LoRA flags reads
as a deviation the same way a changed `NSEQ` does. `LORA`/`LORA_MODULES`/`LORAS`/`LORARANK`/`LORACPU` joined
`OPERATOR_KNOBS`, so an ambient `LORA=1` in the shell cannot move the production answer.

Slot shape (owner instruction 2026-12-11): 120's LoRA verification slot registers as an **all-day on-demand
slot**, not a nightly window -- the jev-train form from `/mnt/data/services/dual3090-stack/stack.toml`:
jobs are投 by the gateway, idle services are evicted when the slot is needed, and drain restores by itself.
The education line's corpus is growing to full books, so training/eval frequency will outgrow a 01:00-08:00
window. The production downtime-clock rule still applies: the clock starts at `serve/native.sh`'s kill and
stops when production answers `/health` again.

## 3. Version compatibility: 0.28-era adapters on 0.32-era vLLM

**Verdict: the adapter artifacts load directly -- no education-line retrain needed for format reasons.** The
one thing that DID require new training is the base model, and that is already being handled by item 45 (see 4).

Evidence, from the upstream sources of both eras and the artifacts themselves:

* **The format is PEFT's, and PEFT's on-disk format is the stable part.** The first-round adapters
  (`/mnt/data/github/knlora-exp/adapters/{m32,s16,s32,s64}`) are plain `adapter_config.json` +
  `adapter_model.safetensors`, `peft_version 0.18.0`, `peft_type: LORA`, rank 32, alpha 64, target modules
  q/k/v/o/gate/up/down proj, `use_dora: false`, no rank/alpha patterns, no modules_to_save. vLLM's LoRA
  loader reads exactly this pair of files in both eras.
* **`vllm/lora/peft_helper.py` diff 0.28 -> 0.32 is a backward-compatible superset.** 0.32 reads more
  optional config fields (`lora_bias`, `init_lora_weights`, `alora_invocation_tokens`, `layer_replication`,
  `use_bdlora`, `use_qalora`, `rank_pattern`, `alpha_pattern`) purely to *reject* adapters using features it
  does not implement. Every extra field in the m32 config is null/false/empty, so all 0.32 rejection paths
  stay closed. Scaling is unchanged for plain LoRA (`alpha/r`; the `use_rslora` branch existed in 0.28 too).
  0.32 dropped 0.28's tensorizer side-path -- irrelevant to these adapters.
* **The 0.32-era serve side has every knob the plan uses.** `--enable-lora`, `--max-loras`,
  `--max-lora-rank`, `--max-cpu-loras` (`vllm/engine/arg_utils.py`, lora group), `--lora-modules` +
  static-LoRA init (`vllm/entrypoints/launchers/api_server/app_state.py`), and
  `/v1/load_lora_adapter` + `/v1/unload_lora_adapter` gated on `VLLM_ALLOW_RUNTIME_LORA_UPDATING`
  (`vllm/entrypoints/serve/lora/api_router.py`). The 120 engine reports 0.32.0+rocm723; the eval harness's
  exact serve line runs against it unchanged.
* **Config/load path changes that DO exist** are error-message improvements and new-feature *rejections*
  (PiSSA/OLoRA/CorDA/LoftQ inits, aLoRA, BD-LoRA, QALoRA, LoRA bias) -- none apply to a stock
  PEFT-saved LoRA with default init.

Two environment traps found on the way (both cost a debug cycle on 100; both are documented so nobody pays
again):

1. **A base-model directory copied from an HF cache snapshot needs its `chat_template.jinja`.** The first
   copy (`knlora-exp/base-qwen3-8b`, a symlink farm into the HF cache) lacked it; vLLM then reached for the
   hub for the template and hung (no route) or died offline. The adapters' directories carry a copy --
   `cp adapters/m32/chat_template.jinja base-qwen3-8b/` fixes it. 120's Qwen4-35B-A3B pack has its own
   template story already (`serve/native.sh` handles `tokenizer-compat/`), so this only bites 8B-base copies.
2. **Do not set `HF_HUB_OFFLINE=1` on 0.28 for a local-path serve.** 0.28's `EngineArgs.__post_init__`
   resolves *every* model through `get_model_path` when offline is set, and on this box that path went to
   the hub and failed. Local paths do not need offline mode; the traps above only fire when a file is
   genuinely missing.

## 4. What the base swap changed, and what it means for delivery

The education line confirmed (2026-12-11) that the Qwen3-8B adapters do **not** fit Qwen4-35B-A3B -- 8B is
36 dense layers hidden 4096; 35B-A3B is 40 layers MoE -- so their item 45 pipeline is delivering a
Qwen4-35B-A3B-base adapter. 120's test target is therefore **Qwen4-35B-A3B + the new adapter** (path is a
placeholder until delivery). The four 8B adapters stay on 100 as pipeline-correctness references only. The
r9700-stack side is base-agnostic: the knobs above take any adapter whose target modules exist in the served
model; only the adapter path and the `model=<lora_name>` name change when the new one lands.

## 5. Runtime verification done on 100 (0.28 era, 8B base + m32) -- separate from 120's上线 test

Purpose: prove the recipe and conventions end-to-end at the version the adapters were trained against, so
the only unknown left on 120 is the 0.32 engine itself.

* Server: `vllm 0.28.0` venv (`/mnt/data/services/narrative-operator-MinerU/.venv`), GPU1 (3090),
  `CUDA_VISIBLE_DEVICES=1`, serve line mirroring `run_eval.py`:
  `--served-model-name base --enable-lora --max-loras 2 --max-lora-rank 64 --max-cpu-loras 2
  --lora-modules m32=/mnt/data/github/knlora-exp/adapters/m32 --gpu-memory-utilization 0.85
  --max-model-len 24576 --port 8124`, plus `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` exported to the child.
* Boot-mount path: engine answers `/health`; `/v1/models` lists `base` and the statically-mounted `m32`;
  a chat completion with `"model": "m32"` returns text.
* Hot-mount path: `POST /v1/load_lora_adapter {"lora_name":"s32","lora_path":".../adapters/s32"}` -> 200
  plain text; a chat completion with `"model": "s32"` returns text; `/v1/unload_lora_adapter` removes it.

Results (2026-12-11, engine 0.28.0 on 100, measured against the education line's LIVE eval engine -- their
`run_eval.py` five-arm run had 8123 up with `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` in the serve child's
environment and no boot modules, which is exactly the hot-mount shape this plan ships):

* **Hot mount, full cycle.** `POST /v1/load_lora_adapter {"lora_name":"s32","lora_path":"/mnt/data/github/knlora-exp/adapters/s32"}`
  -> `HTTP 200`, body the plain text `Success: LoRA adapter 's32' added successfully.` (not JSON).
  A chat completion with `"model": "s32"` answered the course question ("编辑是出版业最重要的岗位…承上启下"
  -- the m32full/s32 course knowledge, not generic filler) in 0.86 s total on a 3090. Then
  `POST /v1/unload_lora_adapter {"lora_name":"s32"}` -> 200, and `/v1/models` fell back to `["base",
  "m32full"]`. The engine's own eval had hot-mounted and answered `m32full` (rank-32 multi-book, the new
  adapter trained the same day) the same way -- two adapters, one engine, sub-second hot swaps.
* **Request convention.** `"model": "m32full"` and `"model": "s32"` answer; `"model": "base:m32full"`
  returns **404** -- the education line's坑清单 item 1, reproduced on 0.28 and predicted identical on 0.32
  by the shared router code.
* **Boot mount, engine-level.** Our own launcher's serve line (`--enable-lora --max-loras 2
  --max-lora-rank 64 --max-cpu-loras 2 --lora-modules m32=...`) reached full engine init on a 3090 with
  the boot adapter in place -- weights loaded (16.0 GiB), LoRA kernels configured, torch.compile clean,
  profile run clean -- and died only at CUDA-graph capture on a co-tenant OOM (the education line's eval
  and trainings held both cards that afternoon; neither 3090 ever offered 21 GiB free at once). The
  boot-mounted adapter registers into the same name registry the hot path proved above; the missing piece
  is one answered request against it, which pi@120's run covers on the real target anyway.
* **The 100 contention note for whoever reruns this:** both 3090s are a shared shelf -- GPU0 carries Haru
  (primary voice) and the eval engine alternates, GPU1 carries the education line's train/eval queue and the
  MinerU-Popo on-demand worker. A Qwen3-8B LoRA serve needs ~20 GiB on ONE card (0.92 utilization, 8k
  context); the launch recipe waits for that much free VRAM (`/tmp/lora_wait_launch.sh` on 100 is that
  watcher, in the shape a slot runner would use).
* Launcher-side verification done on the dev Mac: `DRY=1` shows the exact flags for `LORA=1` and
  `LORA_MODULES=`; a malformed entry (`no-equals`) or a missing adapter dir refuses the launch before any
  GPU work (and still prints the launch line under DRY); a no-LoRA launch is byte-identical to before this
  change; `tools/recipe-check.py`'s LoRA comparison unit-checked against matching, mismatching, missing and
  LoRA-off recipe blocks.

## 6. Handoff to pi on 120 (the on-box test)

You are `jiulu@192.168.1.120` (`jiulu-9700`), key auth works from the dev Mac; from the box itself you are
at home. Repo is `~/r9700-stack` (git, on `master` @ 562674d). **This tree's branch is already pushed to the
box**: `futuremeng/feat-course-lora-injection` (also on atomgit) -- `git fetch && git checkout
futuremeng/feat-course-lora-injection` brings in the LoRA knobs above plus this note. Production is Qwen4-35B-A3B TP4 256k on all four cards at UTIL 0.96: **there is no free VRAM for a
second engine**, so the test needs the downtime clock -- start it at the production kill, stop it when
production answers `/health` again (percard-plan rules). Two boots total:

**Step 0 -- bring in the adapter (placeholder until item 45 delivers).** The new adapter directory will be
handed over (expected shape: `adapter_config.json` + `adapter_model.safetensors`, PEFT-saved, target modules
inside Qwen4-35B-A3B's layers). Put it at `~/models/lora/<name>/` -- or, since no one on this box has an ssh
account on the box that produced it, `POST /api/lora/upload` (section 7), which needs only the door's key and
leaves the bytes in the same place. Either way, look at it first: `python3 tools/lora_check.py <path>` runs the
endpoint's own checks (rank, target modules against the pack's index, base model) without writing anything. If you
are running before the 45 delivery
and want a smoke test of the mechanism only, any small LoRA whose target modules exist in the Qwen4 pack
works; note in the receipt that it is not the course adapter.

**Step 1 -- stop production.** `bash stop.sh --engine --yes`, at the REPO ROOT (`serve/stop.sh` does not exist, and
`stop.sh` is mode 644 on this box, so `./stop.sh` answers "Permission denied" -- measured 2026-12-12). Downtime clock
starts. It takes the engine, its Monitor page and its tmux session down and leaves the door and the CPU sidecars
standing, which is the right half: the door fronting a stopped engine is honest, and the sidecars hold no GPU.

**Step 2 -- the arm.** `bash bench/lora_window.sh <label>` runs Steps 2-4 with the gates recorded, and it takes
`STOP_ACK=1` before stopping anything. Its arm is **TP2 on GPUS=0,1**, not one card:

```bash
STOP_ACK=1 PROBE=1 ADAPTER=~/models/lora/q4m32_shim LORA_MOUNT=0 LORA_NAME=q4m32_shim \
  LORA_PATH=~/models/lora/q4m32_shim bash bench/lora_window.sh q4lora
```

*Two cards, measured.* Production's own workers read **"Model loading took 7.85 GiB memory"** at TP4
(`~/logs/setup-032004.log`, all four ranks, 2026-12-12 03:22:30), and the experts shard across TP, so the weights
total **4 x 7.85 = 31.4 GiB** against a card of **31.86 GiB** and a budget of **0.94 x 31.86 = 29.95 GiB**. The TP1
attempt of this window died in expert-weight creation, not in KV:

> `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 512.00 MiB. GPU 0 has a total capacity of 31.86 GiB
> of which 64.00 MiB is free. Of the allocated memory 31.53 GiB is allocated by PyTorch` --
> `qwen4_exp/amd/model.py:237` -> `fused_moe/routed_experts.py:207` -> `quantization/fp8.py:565`

The earlier claim that one card fits came from the pack's **on-disk** size (19.40 GB), which is not its resident
size. At TP2 the arm holds ~15.7 GiB of weights a card and has ~14 GiB a card for KV, graphs and activations.

*The port is 8182, not 8181.* 8181 is this box's MONITOR (`native.env`'s `WEBUI_PORT`), and native.sh's port map
refuses a launch whose engine port belongs to something else: `PORT=8181 ... DRY=1` printed "the port map says no"
and no launch line.

*`LORA_MOUNT=0` on purpose.* It pre-flights the adapter and boots without `--lora-modules`, so the boot proves
`--enable-lora` alone and the adapter's arrival is `POST /v1/load_lora_adapter`'s doing. Boot-mounting as well puts
any failure of the model's own lora support in front of the hot-mount evidence.

*`PROBE=1`, and a second arm.* `idle_cost` is only a claim about `--enable-lora` if the other side is measured on
the same shape, so the window is run twice: `LORA_FLAG=0` boots the identical arm flagless (its line gate asserts
the four flags are ABSENT -- 999 bytes against 1064). The probe is aimed at the arm, not the door: `bench/bench.py`
used to hardcode `http://localhost:8080`, which during the window fronts a stopped engine, and `probe32.sh`'s last
command is `cat`, so a probe that reached nothing still exited 0.

Gates, all recorded in the receipt: `/health`; `/v1/models` names the served model; the launch's own meta file
carries the `lora` block; `POST /v1/load_lora_adapter` -> **200 plain text, in seconds**; `{"model": "<adapter>"}`
answers; **`{"model": "<base>:<adapter>"}` MUST 404** (the negative gate is what proves the scoping); unload -> 200;
`tools/recipe-check.py` on the arm; the probe's eight waves; and the restore (`bash setup.sh --launch native`, NOT
`bench/relaunch.sh` -- see the script's header for the ten env deviations that cost a window to discover).

**Step 3 -- hot-mount route.** On the SAME engine (it was started hot-mount-capable). The engine's own route, by
hand:

```bash
curl -sS -X POST http://127.0.0.1:8181/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name": "course2", "lora_path": "/home/jiulu/models/lora/<another-or-same>"}'
```

Or through section 7's endpoint, which writes the bytes, checks them, and then sends this same request: `curl -F
name=course2 -F file=@course.zip :8080/api/lora/upload`. Expect **200, plain-text body** (not JSON) from the
engine; the endpoint wraps that as `{"engine": 200, ...}` and answers 502 when the engine did not take it, so a
stored-but-unloaded adapter cannot read as a load. Then `{"model": "course2", ...}` answers. `model=base:course2`
must 404 -- record that too; it is the convention the eval harness depends on. Unload with
`/v1/unload_lora_adapter`. If the engine was started WITHOUT `LORA=1`, load returns an error naming the env
gate -- that failure is also worth a line in the receipt.

**Step 4 -- eval.** `KnowledgeLora/eval/run_eval.py` runs against any of these engines with `--vllm`
pointed at 120's venv vllm and `--base` at the Qwen4 pack; it owns the五臂 A/B, TTFT and判分器, and brings
its own题集 (`data/eval_questions.json`) and语料 (`data/authored_items.jsonl` -- do not touch either from
this repo's side). On 120 the serve flags it uses (`--enable-lora --max-loras 2 --max-lora-rank 64
--max-cpu-loras 2`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` passed explicitly) are exactly what
`serve/native.sh` now bakes, so `LORA=1 LORAS=2 LORARANK=64 LORACPU=2` + `LORA_MODULES=...` is the
launcher-spoken form of the same engine.

**Step 5 -- restore.** Stop the test engine, relaunch production (`bash serve/native.sh`, the standing
256k/TP4 recipe), `/health` again, downtime clock stops.

**Receipt to send back:** both routes' serve config, the request/response evidence (model=lora_name 200s,
plain-text 200 on load, the 404 for `base:name`), hot-load seconds, and any place 0.32-era vLLM deviates
from what section 3 predicted -- a deviation here is the one thing that could still force an education-line
retrain, so it is the headline of the report either way.

## 6b. What the window measured on 120 (2026-12-12) -- and the one thing missing

`bench/lora_window.sh` ran for real three times. The mechanism half of §6 works; what stops it is the box's own
quantisation, and now it is named rather than assumed.

| arm | TP | experts | `--enable-lora` | what the boot said |
|---|---|---|---|---|
| production (standing) | 4 | MXFP4 (`R9K_FP8_MOE_TO_MXFP4=1`) | off | `Model loading took 7.85 GiB`, `Available KV cache memory: 19.01 GiB`, `GPU KV cache size: 3,006,651 tokens` (`~/logs/setup-032004.log`) |
| q4lora | 1 | MXFP4 | on | `torch.OutOfMemoryError: Tried to allocate 512.00 MiB ... 31.53 GiB is allocated by PyTorch` on a **31.86 GiB** card, at `qwen4_exp/amd/model.py:237` -> `fused_moe/routed_experts.py:207` -> `quantization/fp8.py:565` |
| q4lora | 2 | MXFP4 | on | `ValueError: R9700Mxfp4Experts does not support this MoE deployment since kernel does not support LoRA.` |
| q4fp8 | 2 | fp8-block (`=0`) | on | `Using TRITON Fp8 MoE backend`, `MoE model detected. Using fused MoE LoRA implementation`, then OOM at `lora/layers/fused_moe.py:167 _create_lora_a_weights` (128 MiB asked, 82 MiB free) |
| q4fp8tp4 | 4 | fp8-block (`=0`) | on | `Model loading took **28.3 GiB** memory` on all four ranks, then `Available KV cache memory: **-1.08 GiB**` |

**The two facts that decide the delivery.**

1. *The switch is `R9K_FP8_MOE_TO_MXFP4`, not the box.* With it on, the experts are our libr9k kernel
   `R9700Mxfp4Experts`, which does not carry `LoRAExpertsMixin`; the wheel's
   `modular_kernel.py:591` (`elif moe_config.is_lora_enabled and not cls.supports_lora()`) fails closed with
   `_make_reason("LoRA")` -> "kernel does not support LoRA". `TritonExperts` DOES mix it in (`triton_moe.py:65`),
   and with the knob off the engine says so: "Using TRITON Fp8 MoE backend" then "fused MoE LoRA implementation".
   So LoRA and the MXFP4 experts are mutually exclusive today, by capability, cleanly and by name.

2. *Turning the experts back to fp8 costs 20.45 GiB a rank, and no TP gives it back.* 28.3 GiB at TP4 against
   production's 7.85, with the budget at `0.96 x 31.86 = 30.59 GiB` leaving the KV pool at **-1.08 GiB** -- the
   serve cannot reach serving at any rank count, and the TP2 attempt died in the LoRA stacks before it got there.
   (Whether 28.3 GiB is TP-invariant is NOT measured: the TP2 arm never printed its own "Model loading took" line,
   having died inside `_create_lora_a_weights`. What is measured is that it did not fit.)

So the missing half of "LoRA into production" is not the endpoint (§7), the store, the check or the gates -- those
ran, and `tools/lora_check.py` passed the real r=32 adapter against the served pack (`10/10 targets are layers of
the served pack (177 leaves)`). It is **`LoRAExpertsMixin` on `R9700Mxfp4Experts`**: teach the libr9k grouped GEMM
path the mixin's `set_lora_context` / `apply_w13_lora` / `apply_w2_lora` plumbing, and `--enable-lora` stops
costing the experts. Until then the honest statement is: the adapter is deliverable to the box, checkable, and
loadable *given a serve without MXFP4 experts* -- which this box, at this quantisation, cannot afford.

**Also measured, and it cost a window each.** The stop is `bash stop.sh --engine --yes` at the repo root (mode 644,
so `./stop.sh` says "Permission denied"); the restore is `bash setup.sh --launch native`, NOT `bench/relaunch.sh`
(its eight `R9K_*` exports and its `after-up.sh` make production read as ten deviations); the arm's port is 8182,
not this box's MONITOR 8181; `READY_SECS` was an iteration count and polled a dead engine for 75 minutes; and the
window's own environment travelled into its restore twice -- `LOCAL_ENV_DROP` sent production to the DOOR's port
8080 (`OSError: [Errno 98] Address already in use`) and `R9K_FP8_MOE_TO_MXFP4=0` would have travelled the other way
into production's recipe. The restore now runs as `eval env $RESTORE_UNSET bash setup.sh --launch native`, and the
receipt carries the `R9K_*` the arm really ran with.

Downtime, from the receipts' own clocks: 392 s, 1061 s and 605 s for the three arms above, each ending with
production answered and `tools/recipe-check.py http://127.0.0.1:8180` at rc=0.

## 7. The upload endpoint (added on 120, 2026-12-12)

Step 0 above says "put it at `~/models/lora/<name>/`", which presupposes someone with an ssh account on 120. The
adapter is produced elsewhere (section 1: the training box, the dev Mac), and measured on this box the second
route was closed: `ssh jiulu@192.168.1.100` from 120 answers `Permission denied (publickey,password)`. So the
delivery needs a path that asks only for the door's key.

```
POST /api/lora/upload          multipart/form-data:  name=<adapter>  file=<zip | tar.gz | adapter files>
                               load=1 (default) hand the engine its path; load=0 store and check only
POST /api/lora/unload          name=<adapter>  [disk=1 to unlink it and prune the digest]
GET    /api/lora               what is on disk, per name, with the check re-run; plus the unreferenced digests
```

Reached through the door as `:8080/api/lora/upload`, answered by the pages sidecar (`serve/webui.py`, `:8181`),
which is where the door already sends `/api/*` (`PREFIX = (("/web/", PAGES), ("/api/", PAGES))`). Four reasons it
lands there and nowhere else:

* **It is keyed without a new rule.** `serve/gateway.py`'s `auth_group` keys every path it does not know, and
  `/api/lora/*` is not in `OPEN_EXACT` -- the door's own stated principle is that a new route is "protected by
  being unknown". An endpoint that writes files off the LAN gets that for free.
* **Restart the sidecar, not the engine.** The launch line stays 1000 bytes; `LORA=1` would add 65 (`--enable-lora
  --max-loras 2 --max-lora-rank 64 --max-cpu-loras 2`, measured byte-for-byte through `DRY=1 FORCE=1`).
* **`do_POST` already answers one non-relayed endpoint** (`/api/notify`, "our own endpoint, never relayed to the
  serve"), with the same shape of problem: a page-side action whose answer must outlive the request.
* **The wheel has no upload route.** `entrypoints/serve/lora/api_router.py` exposes only
  `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`, both taking `LoadLoRAAdapterRequest(lora_name, lora_path,
  load_inplace, is_3d_lora_weight)` -- a path, never a file. Nothing is duplicated.

**The store is content-addressed, because the same adapter arrives twice.** `serve/lib/lora-store.py` keeps
`$LORA_DIR/.store/<sha256>/` and makes each name a symlink to it, so `$LORA_DIR/<name>` is what `lora_path`
points at and two names over one adapter cost nothing. The digest is over the EXTRACTED set -- sorted (path,
bytes) -- and not over the archive, which is what makes "zipped twice in a different order" the same adapter.
Measured live against the production engine: a `.zip` with a top-level directory, the same two files as two
`file=` parts, and a repeat of the first all produced `sha256 eb5642728...`, one directory in `.store`, and two
names pointing at it. Repointing a name prunes the digest nothing points at any more; `GET /api/lora` lists what
is left as orphans rather than deleting it, because an orphan is a fact about a request somebody made.

**The check runs after the store and before the load.** Every failure this stack can predict about an adapter is
visible in its config -- rank over `--max-lora-rank`, a target module the served pack has no layer for, a
`base_model_name_or_path` that is not the pack on disk -- and the ones it cannot predict (does this quantised pack
take the LoRA path at all?) only answer at load. So: store, check, **load only if the check passes**. The pack's
leaf names come from its own `model.safetensors.index.json` (177 leaves on this box), not from a list in a note,
and the check compares against the model the engine says it is serving (`/v1/models`' `root`), or `$LORA_PACK`.

Status splits stored from loaded, which is the point:

| | |
|---|---|
| 200 | stored and loaded (or `load=0`) |
| 422 | stored, and the check failed -- the engine was never asked |
| 502 | stored, valid, and the engine did not load it -- **today every upload**, since the production engine has no `--enable-lora` and answers `404 {"detail":"Not Found"}` |
| 413 | over `LORA_MAX_MB` (512 default), checked on the assembled bytes and not only on `Content-Length` |
| 400 | the name (`[A-Za-z0-9][A-Za-z0-9._-]{0,63}`, so no `../etc`) or the parts |

Every upload appends a row to `$LORA_LEDGER` (`~/logs/lora-uploads.jsonl`): name, sha256, bytes, files,
published/deduped/shared, replaced, pruned, the checks, the engine's status and body, and why the load did or did
not happen. The reply carries the same, so "uploaded" and "loaded" are never one word.

**The same rules run before an upload.** `tools/lora_check.py <path>` loads the same module and checks a
directory, a `.zip` or a `.tar.gz` without writing anything: `0` passed, `1` a check failed, `4` it could not run
("invalid" and "unverified" are different facts). That is Step 0's first look at a delivered adapter, and it costs
seconds rather than a boot.

Knobs: `LORA_DIR` (`~/models/lora`), `LORA_LEDGER`, `LORA_MAX_MB` (512), `LORA_MAX_RANK` (64 -- what
`serve/native.sh` passes as `--max-lora-rank`), `LORA_PACK`, `LORA_ENGINE`, `LORA_LOAD_TIMEOUT`.

What it does NOT do: it does not boot-mount anything (that is `LORA_MODULES`, section 2), it does not validate
the safetensors tensors against the pack's shapes (only their presence -- the shapes are vLLM's problem at load),
and it does not survive a lost engine: the store is on disk, the loaded state is not.

## 8. What is NOT in this change

* No kernels, no plugin code: LoRA rides stock vLLM's path; `r9700_vllm`'s LoRA-adjacent names
  (`kv_lora_rank`, MTP `lora_rank` columns in hc.py) are a different thing that happens to share a word.
* No corpus/eval changes: the题集 and authored items stay in KnowledgeLora.
* No stack.toml edit from this repo: 120 has no stackctl; the slot shape in section 2 is how its on-demand
  registration is to be done where 120's scheduling lives (gateway投作业, eviction, drain-restore).
## 9. The bound, written before the spend (arm `q4lora4s`, 2026-12-12 12:5x)

Every number below is recomputed off a log, not quoted from a note:

| arm | TP | slots×rank | sharded | CTX | Model loading | KV cache | KV tokens | how it ended | source |
|---|---|---|---|---|---|---|---|---|---|
| production | 4 | — | — | 256k | **7.85 GiB** | **19.01 GiB** | 3,006,651 @262,144 | served | `~/logs/setup-084743.log` |
| q4lora4 | 4 | 2×64 | no | 32k | **24.71 GiB** | — | — | punica `ValueError` | window log 064605 |
| q4lora4r1 | 4 | 1×32 | no | 32k | **12.07 GiB** | **13.72 GiB** | 1,480,021 @32,768 | **`exit code: -9`** in "Capturing decode CUDA graphs (FULL)" | `~/logs/lora-window-q4lora4r1-20261212-074828.log` |
| q4lora2r1 | 2 | 1×32 | no | 32k | 17.50 GiB | 7.86 GiB | 620,606 | served; 9 gates FAILED on tool defects | window log 080154 |

The device arithmetic (unit-checked: the ratio is a count, not a coincidence):

* delta over production's weights: `(1×32) = 12.07 - 7.85 = 4.22 GiB`; `(2×64) = 24.71 - 7.85 = 16.86 GiB`.
* `16.86 / 4.22 = 3.995` — four, which is `(2×64) / (1×32)`. Rank is charged per adapter and slots multiply, so
  the two knobs are the same axis. Hence `--fully-sharded-loras` (÷TP = 4 here) predicts:

**q4lora4s = TP4, `LORAS=2 LORARANK=64 LORACPU=4 LORASHARD=1`, CTX=32k, one book (`q4m32_shim`), PROBE=0.**

| what | predicted | band | read off |
|---|---|---|---|
| Model loading | **12.07 GiB** (= 7.85 + 16.86/4) | 11.5 – 13.0 | "Model loading took …" ×4 ranks |
| KV cache | **13.7 GiB** (the same-shape arm's 13.72; the delta is unchanged, so the pool is too) | 13.0 – 14.5 | "Available KV cache memory:" |
| host `Shmem` at capture | **≤62 GiB** | — | `tools/host_witness.sh`, same field names as `~/logs/hostmem*-*.txt` |
| `lora_check` | **10/10 targets, ≤177 leaves** against the served pack | — | `tools/lora_check.py`, per book |

**What would falsify it.** `Shmem` peaking above 68 GiB, or a second `-9`, says the shard flag does not move the
*host* pressure at all — that the 4.22 GiB it buys back is device-side, and the next lever is whatever writes those
shared bytes (the mxfp4 convert cache, `/dev/shm` at 6.70 GiB on this box) or a shorter `CGSIZES`. That is why the
contrast is deliberately SAME-shape: q4lora4r1 at (1×32) unsharded and q4lora4s at (2×64) sharded carry the *same*
device delta, so the only variable between the two logs is the flag. Production's own witness, taken before the stop,
is `Shmem` **54–57 GiB** with `available` 21 GiB and swap 6 GiB used — which is why the threshold is 62 and not "the
number looks small": on this box a large `shared` is the normal state, not the symptom.

## 10. What the window measured (arm `q4lora4s`, 2026-12-12 12:56:22 → 13:10), and the four defects it exposed

Receipts `bench/results/lora-window-q4lora4s-20261212-125622`, boot log
`~/logs/lora-window-q4lora4s-20261212-125622.log`, window log `~/logs/window-q4lora4s.log`, host witness
`~/logs/hostmem-q4lora4s.txt` (122 samples). Production down at 12:56:52 after 30 s of pre-flight.

**The prediction sheet, read against the measurement.**

| what | §9 predicted | measured | verdict |
|---|---|---|---|
| Model loading (×4 TP ranks) | 12.07 GiB, band 11.5–13.0 | **12.86 GiB** (49.3–49.6 s each rank) | band held, at its top |
| KV cache | 13.7 GiB, band 13.0–14.5 | **12.9 GiB** | **under band** |
| KV tokens | 1,595,985 @32,768 | **1,391,957 @32,768** | −12.8 % |
| host `Shmem` at capture | ≤62 GiB; falsifier >68 | **75 GiB, `avail` 0, swap 7 GiB** (13:01:48; **25 samples above 68 GiB**, ≈4 min) | **falsified, and it survived anyway** |
| `lora_check` | 10/10 targets, ≤177 leaves | **10/10, 177 leaves** | held |

So `--fully-sharded-loras` did exactly what the device arithmetic says — the flag is worth 4.22 GiB of *device* —
and **nothing** for the host: `Shmem` reached the same **75 GiB** as the (1×32) unsharded arm that died on `-9`, at
`avail=0`, on a 93 GiB box with production stopped. §9's falsifier fired and the second `-9` did not follow, which
means the box rode the swap out (7 GiB of 8.4 used) rather than the peak being benign. Two witnesses agree on the
peak to the second: `~/logs/hostmem-q4lora4s.txt` (120 samples, this window) and `~/logs/hostmem2-q4lora4tp2.txt`
(2,721 samples, still running from the 08:01 window) both read `Shmem=75G avail=0G` at 13:01:48–13:01:50. The next
lever is therefore host-side, not the flag: the mxfp4 convert cache, `/dev/shm` (6.70 GiB cap), or a shorter
`CGSIZES` (`serve/native.sh:79` default `1,2,…,256`, sixteen sizes).

**Four defects, each with the sentence that exposed it.**

1. **`code_of`'s `$1` is the URL, and five call sites passed `-X POST` first.** `code_of() { curl -s -o "$2" -w
   '%{http_code}' "${@:3}" "$1" 2>"$2.err" || echo 000; }` — with `code_of -X POST "$BASE/v1/load_lora_adapter"
   "$OUT.load"` curl read `-o POST`, took the out-file as a SECOND url, met the trailing `-X` with
   `curl: option -X: requires parameter`, printed nothing, and `|| echo 000` handed it back as a code. Result:
   `load`, `answer`, `scoped`, `unload` all FAIL "000 -- (no stderr)" while `health` and `models` read 200 on the same
   base. No `.err` travelled into the receipt; the reason sat in **`./POST.err` in the repo root** (100 B:
   `curl: option -X: requires parameter`). "000 with (no stderr) means the request was never sent" was the rule; the
   rule was satisfied four times over and each gate read it as an engine answer. Fixed: the guard names a URL in the
   out-file slot **on stderr** (a guard that complains on stdout hands its prose back as the code), all five sites
   were re-ordered, and `tests/test_lora_window.py` CALLS the function both ways — the well-ordered call must reach
   curl, the shifted one must print nothing and say "not an out-file".
2. **The window leaked `META` into the tmux server, and production's Monitor wore the arm's recipe.** `native.env:83`
   names `META`; `serve/lib/localenv.sh` sources it under `set -a`, so `META` was ALREADY exported when this window
   reassigned it — and a reassignment keeps the export attribute (`. serve/lib/localenv.sh; META=/x/y.json; export -p |
   grep -c "^declare -x META"` → **1**). `setup.py::launcher_env()` harvests every `${NAME}` it finds in
   `serve/native.sh` and passes those to `tmux new-session -e`, so `META=…8182.json` landed in the SERVER's
   environment, travelled through `arm_watch()`'s `env=dict(os.environ, …)` into the restore, and `serve/webui.sh:79`
   `[ -n "$META" ] && ARGS+=(--meta "$META")` took it verbatim. Production came up healthy and its door described the
   arm: `maxlen 32768`, `lora.enable_lora true`, `boot_modules ["book_a"]` beside an engine serving `262144` with
   `lora False`. `tools/recipe-check.py` caught it (rc=1, "21 environment knob(s) differ" then the two measured knobs);
   **the window's own `restore_check` did not, because it asks the ENGINE's page, which was right.** Repaired by hand
   (`tmux set-environment -gu META` — one name per call, `-gu META -gu X` is "too many arguments"), then the sidecar
   was restarted with the ENGINE's own harvested env (34 names) → `recipe-check` rc=0. Now: the scrub reads `BOOT_ENV`'s
   own names plus the ones `native.sh` derives, the server's copies are cleared one `-u` at a time, and the new `pages`
   gate reads `/proc/<pid>/cmdline` of the sidecar and says which recipe file the Monitor would publish.
3. **The `check` gate asked "is this the PRODUCTION recipe?" of an arm.** rc=1 with seven flags and two knobs differing
   is what an arm with `--enable-lora` is *for*; the gate read the LAST line of `recipe-check`'s output, which was the
   exposure note `the engine on :8180 no answer` — a sentence about production, down for the whole window — and it
   travelled into the receipt as the arm's reason. Now it COUNTS: deviations whose key is one this window set (or a fact
   about the production it stopped) PASS with the count; anything else FAILs naming the offender. An empty receipt is a
   FAIL, not a pass — `foreign = 0` alone was the needle that passed.
4. **The header disagreed with its own pre-flight.** `adapter (none: the mechanism runs on whatever is in $LORA_DIR)`
   on line 5, above a pre-flight that listed `[book_a] … 104.70 MiB, sha256 9b0b37…` and PASSED, in the same run. The
   header read the scalar `$ADAPTER`; the mount list is `$LORA_MODULES`.

**What the arm proved, and what is still missing.** The shard flag survives CUDA-graph capture at TP4 with two books'
slots on the card (recipe `{"enable_lora": true, "max_loras": 2, "max_lora_rank": 64, "max_cpu_loras": 4,
"fully_sharded": true, "boot_modules": ["book_a"]}`), `adapters` PASS "1 of 1 named on
http://127.0.0.1:8182/v1/models: book_a", and no second `-9`. Still missing, all four blocked by defect 1: cold-adapter
first-hit latency, thrash when books exceed `--max-loras`, mixed-batch vs pure-base throughput, and the numeric proof
of the delta (needs `--enforce-eager`). `idle_cost`'s pair is still empty (`LORA_FLAG=0` never measured on the same
shape).

**Next.** Re-spend `q4lora4s` (or `q4lora2r1` at TP2 first, which served on 17.50 GiB of weights and never needed the
shard flag) with the gates repaired; the host bound is written again off `~/logs/hostmem-q4lora4s.txt`, not off §9.

## 11. The window that answered: `q4lora4t3`, 2026-12-12 17:32:27 → 17:43

Receipts `bench/results/lora-window-q4lora4t3-20261212-173227` (index.json), window log
`~/logs/window-q4lora4t3.log`, boot log `~/logs/lora-window-q4lora4t3-20261212-173227.log`, host witness
`~/logs/hostmem-q4lora4t3.txt`. Knobs: `TP=4 GPUS=0,1,2,3 LORAS=2 LORARANK=64 LORACPU=4 LORASHARD=1
LORA_MODULES="book_a=$HOME/models/lora/q4m32_shim,book_b=$HOME/models/lora/book_b_r32" PROBE=0`.

**23 gates: 22 PASS, 1 SKIP** (`idle_cost`, PROBE=0) — the last line of the window log is `every gate passed.`
Two books, both real, both served, both unloaded:

| gate | what it read |
|---|---|
| `lora_check`, `lora_check:book_b` | rc=0 on both, per adapter's own rank |
| `models` | `Qwen4-35B-A3B,book_a,book_b` — the base, then both books, one id each |
| `adapters` | `2 of 2 named on http://127.0.0.1:8182/v1/models: book_a book_b` |
| `load`, `load:book_b` | PASS on the engine's own 400: *"The lora adapter 'book_a' has already been loaded…"* — the boot mount, restated |
| `answer` | `model=book_a, 200, said on reasoning: The user is asking about "Qwen Bloop" — presumably some series or` — content=null, finish_reason=length |
| `answer:book_b` | `model=book_b, 200, said on reasoning: The user asks: "Say the first word of every Qwen Bloop in` — content=null, reasoning=57 chars |
| `scoped`, `scoped:book_b` | `base:book_a -> 404`, `base:book_b -> 404` — the negative gate, per book |
| `unload`, `unload:book_b` | `200 Success: LoRA adapter 'book_a' removed successfully.` |
| `check` | `rc=1: 9 deviation(s), every one a knob this window set (or a fact about the production it stopped)` |
| `release`, `restore`, `restore_check`, `pages`, `pages_body` | cards freed, production back, recipe-check rc=0, the Monitor on :8181 reading production's own meta |

Clock: `production down 672 s (pre-flight 30 s + window 672 s)`.

**Device and host, unchanged by the gates**: `Model loading took 12.86 GiB` ×4 (49.3–49.6 s/rank),
`Available KV cache memory: 12.92 GiB`, `GPU KV cache size: 1,394,005 tokens` — within 0.2 % of `q4lora4t2`'s
1,394,005 (a second boot of the same shape), and 2.9 % below `q4lora4s`'s 1,391,957. Host witness: **peak
`meminfoShmem=75G` at 17:37:50**, 18 samples ≥68 G, one sample at `avail=0G`, from a 54–57 G baseline — the same
peak as `q4lora4s` (75 G, 13:01:48) and `q4lora4t2` (75 G, 17:10:14), so the ceiling is reproducible and is not the
LoRA slots. It is set during CUDA-graph capture, with production's own `/dev/shm` residents still in place.

**What changed between `q4lora4s`'s 000s and this.** Four defects, each committed, each with a test that fails when
the fix is taken out:

1. **The separator** (`519c890`). `LORA_MODULES="book_a=/p/a book_b=/p/b"` — a space — was one entry whose path was
   `/p/a book_b=/p/b`, and `parse_lm` said only `[BAD] no such path`. It now says *"separator is a comma, not a
   space"* and quotes the path.
2. **The fake safetensors** (`be5db23`). `~/models/lora/smoke_probe/adapter_model.safetensors` is 128 bytes of text;
   `lora_check` read the FILE LIST and passed it, and the boot died in `init_static_loras` with *"Error while
   deserializing header: header too large"*. `serve/lib/lora-store.py` now reads the header (u64 length bounds-checked,
   the JSON parsed, offsets inside the data region) and REFUSES on the bytes.
3. **The gates asked the wrong questions** (`b921904`). `load` read a 400 that vLLM owed the boot mount; `answer`
   read `content` when the words arrived in `reasoning`; `adapters` ran after the unloads and reported "0 of 2";
   `check` counted the exposure note (`  WARN: …`) as a foreign knob.
4. **The host bound** had been read off §9's prose instead of off the witness; §11's numbers are recomputed from
   `~/logs/hostmem-q4lora4t3.txt` (147 samples, `awk -F'meminfoShmem='`).

**Still missing, and what each needs.** `idle_cost`'s pair (a `LORA_FLAG=0` boot of the same shape, never measured);
cold-adapter first-hit latency and thrash when books exceed `--max-loras` (now unblocked: the gates that measured
them are the ones that were broken); mixed-batch vs pure-base throughput; and the numeric proof of the delta under
`--enforce-eager`. Both answers in this window spent their whole 16-token budget on `reasoning` and hit
`finish_reason=length` — the completion never reached the answer channel, so a quality comparison still needs a larger
`max_tokens`.

**The real adapter (item 45).** Still undelivered: `ssh jiulu@192.168.1.100` is `Permission denied (publickey,
password)`, so it has to arrive over `POST /api/lora/upload` — the endpoint `tools/lora_check.py` and this window's
pre-flight already speak.

## 12. The three measurements, at last: `q4lora4t6`, 2026-12-12 22:01:11 → 22:11

Receipts `bench/results/lora-window-q4lora4t6-20261212-220111` (index.json, 27 gates), window log
`~/logs/window-q4lora4t6.log`, boot log `~/logs/lora-window-q4lora4t6-20261212-220111.log`, host witness
`~/logs/hostmem-q4lora4t6.txt`. Same shape as §11: `TP=4 GPUS=0,1,2,3 LORAS=2 LORARANK=64 LORACPU=4 LORASHARD=1
MAXTIME=120 THRASH_N=6 MIX_N=6` and the same two books. `down_total_s` 615, `boot_s` 281, `pre_flight_s` 29.

**27 gates: 24 PASS, 1 FAIL (`cold:book_b`), 1 SKIP (`idle_cost`, PROBE=0), 1 NA (`pages_body`, the payload read as
`000` while production was still warming — the same claim reads 200 by hand at 22:12).** The three gates that §10
blocked and §11 unblocked ran, and they are the reason for this section:

| gate | what it read |
|---|---|
| `thrash` | `6 requests, 6 answered; book rows mean 19461ms (n=6), base rows mean 0ms (n=0); slowest 19471ms (thrash-book_b-1)` |
| `mixed` | `6 requests, 6 answered; book rows mean 284ms (n=3), base rows mean 262ms (n=3); slowest 304ms (mix-base)` |
| `cold` | `book_a cold hit 1046ms, warm 121ms (delta -925ms), reload 200` |
| `cold:book_b` | `book_b cold hit after reload: 404 (reload 500, 31ms)` — the arm answered, and not with 200 |

The rows behind the means, which are the actual receipt (they sat one level up from the receipt directory until
`collect_receipt()` became a rule rather than a list):

```
.fan.rows    thrash-book_a-0 200 19417   thrash-book_a-2 200 19470   thrash-book_b-5 200 19469
             thrash-book_a-4 200 19468   thrash-book_b-1 200 19471   thrash-book_b-3 200 19471
.mix.rows    mix-base 200 229   mix-base 200 254   mix-book_b 200 283
             mix-book_a 200 284   mix-book_a 200 287   mix-base 200 304
```

**What the numbers say.**

1. **A batch wider than `--max-loras` loses nothing and costs latency.** Six concurrent rows over two resident
   slots, all six answered 200 — the scheduler's skip path (`vllm/v1/core/sched/scheduler.py:897,941-950` admits at
   most `max_loras` DISTINCT adapters per step) never dropped a request; it queued them. Every row landed at
   19.417–19.471 s, a 54 ms spread, which is the shape of six requests released together at the end of one wait
   rather than six finishing on their own. So the price of thrash on this box is ~19.4 s of latency per request, not
   a lost request.
2. **The mixed batch is where a serving line lives, and the book half is nearly free.** Book rows mean 284 ms, base
   rows mean 262 ms, on the same six requests fired together: +22 ms, +8%, on rows that were themselves 260–300 ms.
   The thrash figure is not the serving figure — it is what happens when the batch is deliberately wider than the
   ceiling.
3. **The cold hit is real and the warm hit skips it: 1046 ms cold against 121 ms warm, delta −925 ms.** §11's arm
   quoted a reload of 17441 ms for book_b; here book_a's reload answered in well under a second. The reload cost is
   measured, not asserted, but it moves with the host (see 4).

**4. The host bound, reproduced a second time — on the reload path.** `VllmWorker-1 died unexpectedly (exit code:
-9)` at 22:07:42 (boot log line 1531), during book_b's reload; `POST /v1/load_lora_adapter` answered 500 at
22:07:51 with `RuntimeError: Executor failed.` over `EngineDeadError` / `RuntimeError: cancelled`, and the cold hit
that followed read 404 because the adapter was no longer anywhere. The witness (143 samples, `awk -F'meminfoShmem='`)
peaks at **76G with `avail=0G free=0G swap=7G`**, eleven samples at 75G, eight at `avail=0G` — the same worker, the
same signal (−9) and the same ceiling as `q4lora4t4`'s 20:30:18, both times on the *second* book's reload. So the
binding constraint is not the boot: `q4lora4t3` booted and ran 22 gates at the same knobs. It is the reload, and the
levers are still `r9700_vllm/quant/convertcache.py`, `/dev/shm` (6.70 GiB cap), `serve/native.sh:79 CGSIZES`, or
narrower books.

**The two tool defects this window cost, both fixed (commits `36c8819`, `d94c045`).**

1. **The fan waited on the arm, not on its rows.** A bare `wait` at the end of the thrash batch waits for *every*
   child, and this window's other long-lived child is the arm it launched (`env "${BOOT_ENV[@]}" setsid bash
   serve/native.sh &`). Window `q4lora4t5` wrote `.fan.rows` at 21:04 and sat in `do_wait` until it was killed at
   21:45 — production down the whole time, `/proc/<pid>/wchan` reading `do_wait`, the mixed batch never fired. Now
   `FAN_PIDS` collects `$!` per row and `wait $FAN_PIDS` waits on those, and `fire_one` passes
   `--max-time "${MAXTIME:-120}"` because a row with no deadline holds that same wait.
2. **The receipt kept the reason and not the measurement.** Collection was a hand list of eight gate names plus a
   glob for `.err`; `q4lora4t6`'s directory held those eight bodies, six *empty* `.err` files, and none of the cold
   pair, the rows or the per-book bodies. `collect_receipt()` now moves every `"$OUT."*` file, and index.json carries
   `receipt_files` so "a gate PASSed and its body is missing" is countable. Beside it: an empty half of a fan no
   longer averages to `0ms (n=0)` — it names the pattern that matched nothing.

**Still missing.** `idle_cost`'s pair (`LORA_FLAG=0` on the same shape, never measured); `PROBE=1`; a reload that
survives the host ceiling, which is the precondition for `cold:book_b` and every number after it; and the quality
comparison, still 16 tokens of `reasoning` with `finish_reason=length` on both books. The real adapter (item 45)
still arrives over `POST /api/lora/upload`.

## 13. `tools/reload_ladder.sh` — where the 77.5 GB comes from, and the third cycle that dies

Spent by hand at 00:22–00:31 (2026-12-13, production down), receipts `~/logs/reload-ladder.txt`, boot
`~/logs/boot-reloadladder.log`, witness `~/logs/hostmem-reloadladder.txt`. Same shape as §12 — `TP=4 GPUS=0,1,2,3
LORAS=2 LORARANK=64 LORACPU=4 LORASHARD=1`, the same two books, arm on `:8182` — but no gate list: unload, load and
hit **one book, three times**, with the host's numbers written beside every step. Commit `9eaa521`.

| step | code | `Shmem` | `MemAvailable` | `SwapFree` |
|---|---|---|---|---|
| boot, both books mounted | — | **77552 MB** | **1028 MB** | **1 MB** |
| `drop book_a #1` | 200 | 77552 | 1026 | 1 |
| `load`+`hit book_a #1` | 200 / 200 | 77748 | 948 | 10 |
| `load`+`hit book_a #2` | 200 / 200 | 78040 | 699 | 4 |
| `drop book_a #3` | 200 | 78040 | **622** | 4 |
| `load book_a #3` | **500** | 58630 | 22988 | 271 |
| every worker gone | — | 50.2 → 35.8 → 20.4 → **3 MB** | → 90 GB | |

**The ceiling is not the reload.** The arm *boots* with `MemAvailable=1028MB` and `SwapFree=1MB` on a 93 GiB box.
Every unload/load/hit cycle of the same book then creeps `Shmem` up monotonically — **+195 MB, +288 MB, +5 MB** —
and the third cycle is the one that answers 500. `VllmWorker-1` died at 00:30:28 with **`exit code: None`**, not the
`-9` of §12's two windows, and `RuntimeError: cancelled` followed nine seconds later; the ladder's own witness
peaked at `Shmem=76G avail=0G` during the graph capture. So a reload failure is the last few hundred megabytes of a
budget the boot already spent, and the count of cycles a book survives is a property of the host, not of the book.

**And the `Shmem` is the arm's own.** That is the part §12 could not say. `/dev/shm` held **31 MB** (`psm_*` files,
cap 47 G), SysV segments: none, `ShmemHugePages` 0, `memfd` 0 — and each worker's own `smaps_rollup` reports
`Shared_Clean+Shared_Dirty` of **37–41 MB** against 77552 MB of `Shmem` box-wide. Whatever counts as `Shmem` on this
box, it travels with the arm's live processes: it unwinds to **3 MB** with `MemAvailable` at 90 GB the moment they
exit, with nothing else on the machine changing. So "host RAM is the binding constraint" is really "one TP4 LoRA
instance costs ~77.5 GB of `Shmem`", and production's own TP4 instance costs 54–57 GB — the two cannot coexist, and
no lever on `/dev/shm` or the convert cache is a lever on this number until something accounts for the 77.5.

The tool keeps what the windows threw away: rows of `label<TAB>verb<TAB>code<TAB>ShmemMB<TAB>availMB<TAB>swapfreeMB`
plus the workers' own shared total, and a verdict that names the first bad step *with the host beside it* —
`book_a: 2/3 cycles answered, the first bad step was load #8 -> 500 at Shmem=58630MB avail=22988MB`. It stops
nothing and restores nothing. Two defects the writing exposed: the predicate that **decides** the first bad step and
the one that **names** it were two copies of the same needle, so a mutation of the first half-escaped; and the
mutation "stops where the book died" escaped twice for two different reasons — a guard placed after the inner `done`
breaks out of a finished loop, and a guard placed after the `hit` step never sees a death written by the next `load`.

**Still open, and now a single question**: why 77.5 GB. The cheapest discriminator is a boot of the same shape with
`LORACPU=2` — if the boot's `Shmem` moves with the host-side LoRA pool, the pool is part of the number; if it does
not, the pool is a rounding error and the candidates are the graph set (`serve/native.sh:79 CGSIZES`) and the
mxfp4 convert cache (`r9700_vllm/quant/convertcache.py`).

### 13b. The discriminator, spent: `LORACPU=2` — the pool is what a RELOAD spends

One question: is the host-side LoRA pool part of the 77.5 GB? Same shape, same books, production down,
`LORACPU=2` (`LORAS=2`, so the pair is `vllm/config/lora.py:120-126`'s own `(2,2)`; boot `~/logs/boot-loracpu2.log`,
witness `~/logs/hostmem-loracpu2.txt`, ladders `~/logs/ladder-loracpu2{,-c6}.txt`).

| | `LORACPU=4` (§13) | `LORACPU=2` |
|---|---|---|
| boot `Shmem` | 77552 MB | **77137 MB** |
| boot `MemAvailable` | 1028 MB | 1070 MB |
| `Shmem` across the ladder | +195, +288, +5 MB per cycle | **flat at 77595 MB, 36 steps** |
| cycles survived | **2 of 3** (third answered 500) | **6 of 6 on each book** (36 rows, PASS) |
| `MemAvailable` floor | 622 MB, then death | **755 MB** |
| workers' `Shared_*` | 37–41 MB each | 42–43 MB each, total 177 MB |

So the two numbers really are two numbers. **The boot's ~77.5 GB of `Shmem` moves with neither setting**
(77552 MB at 4, 77137 MB at 2 — a 0.5% difference against a 93 GiB box, inside the noise of the KV cache the two
boots carved identically at 1,394,005 tokens), while **the per-cycle creep is the pool**: halve `LORACPU` and the
reload stops growing anything. `serve/native.sh` and the window had defaulted `LORACPU` to 4 on the argument that
"the host half is the cheap half to raise" — argued off the 73.2 MiB of adapter weights on disk, which is true of the
disk and silent about the host. `serve/serve.sh:55` had `LORACPU:=2` all along, which is how the family came to
disagree, and the disagreement survived because a boot-only measurement cannot see a knob whose whole cost is a few
hundred MB per reload.

Both defaults are now `LORAS`, the boot's number is documented as the one that does *not* move, and a test asserts
the family rather than the number (`test_the_whole_launch_family_agrees_on_the_host_pool`) — three mutations:
`serve.sh` back to 3, the window back to 4, `native.sh` back to 4; all caught. 166 tests OK.

**What is still unexplained is the boot's 77.5 GB**, and it is now the only thing left between this stack and a
reload that survives. Each worker's `smaps_rollup` is `rss≈21.2GB` with `Shared_*` of 42 MB, EngineCore `rss≈1.0GB`,
so the four workers' private pages are the bulk of the box and the `Shmem` accounting sits beside them without
being in `/dev/shm`, in SysV, in memfd, or in the workers' own shared pages. The next cut is a boot with `CGSIZES`
shortened (`serve/native.sh:79`) and one with the mxfp4 convert cache off, each read off the witness at the moment
`/health` answers — because the ladder says the reload is not the problem any more.

### 13c. The three controls: the host bill is the GRAPH CAPTURE under `--enable-lora`, not the adapters

Four boots of one shape (`TP=4 GPUS=0,1,2,3 CTX=32k SERVED_NAME=Qwen4-35B-A3B`, arm on `:8182`, production down,
witness `~/logs/hostmem-armctl.txt`), read off `/proc/meminfo` the moment `/health` answers, so all four are the
same measurement and not a transcription:

| boot | knobs | `Shmem` | `MemAvailable` | model/card | KV tokens |
|---|---|---|---|---|---|
| A — control | `LORA=0`, graphs | **56800 MB** | 23447 MB | 7.85 GiB | 2,056,192 |
| B | `(2,64,LORACPU=2,shard)`, graphs | 77137 MB | 1070 MB | 12.86 GiB | 1,394,005 |
| C | `(2,32,LORACPU=2,shard)`, graphs | 76019 MB | 1708 MB | 10.35 GiB | 1,658,197 |
| D | `(2,64,LORACPU=2,shard)`, **`EAGER=1`** | **40479 MB** | **35778 MB** | 12.86 GiB | 1,708,714 |

(boot logs `~/logs/boot-armctl.log`, `boot-armr32.log`, `boot-armeager.log`; `Shmem` in MB = `/proc/meminfo`'s kB
÷ 1024, so B is the same arm as §13b's 77137 MB.)

**Three things fall out, and the third is the lever.**

1. **`--enable-lora` costs ~20.3 GB of HOST memory** (A → B: 56800 → 77137 MB) for a device bill of 5.01 GiB per
   card (7.85 → 12.86 GiB). The host charge is four times the device charge, and it is the reason a TP4 LoRA arm
   boots with `MemAvailable=1070MB` and `SwapFree=1MB` on a 93 GiB box: the reload ladder was never spending the
   adapters, it was spending what was left of the graph capture.
2. **The rank does not move it.** Halving the rank from 64 to 32 halves the device LoRA bill (12.86 → 10.35 GiB per
   card, exactly 2×) and buys back 264,192 KV tokens, and the host moves by **1118 MB** (77137 → 76019, −1.4%) —
   against a 5.01 GiB per-card device change. The workers' `smaps_rollup` `Rss` agrees: 21161–21268 MB at rank 64,
   20730–21207 MB at rank 32, 16406–16636 MB with LoRA off. So the host bill is neither the adapter weights (73.2 MiB
   each) nor the punica stacks (which scale with rank) nor `--max-cpu-loras` (§13b's flat 77595 MB over 36 steps).
3. **`EAGER=1` gives it back, and then some: 40479 MB — 16.3 GB *below* the no-LoRA control with graphs on.** Same
   LoRA knobs, same books, graphs off. `MemAvailable` at the moment `/health` answers is **35778 MB** instead of
   1070 MB, and the reload ladder runs it to completion: `PASS book_a: 6/6, book_b: 6/6, 36 rows`, `Shmem` flat at
   40677 MB, floor `avail=34746MB`, `workers_shared=4084MB`
   (`~/logs/ladder-armeager.txt`, `.rows`). The first reload ladder in this stack to finish 36 steps with 34 GB to
   spare — the 12 reloads that killed §13's engine are now the cheap half of the run.

What `EAGER=1` costs, from the boot log and not from a note: KV cache 1,708,714 tokens against the control's
2,056,192 (−16.9%) and 1,394,005 for the same knobs with graphs; and `serve/native.sh:100`'s own figure for the
shape, "330 / 21.4 with `--enforce-eager` -- 3.8x, paid for with 10 % of the KV pool". So the trade is prefill
throughput and a sixth of the KV pool against a third of the box's RAM. For a MEASUREMENT window that is the better
side of the trade: it is the difference between two reloads and thirty-six.

**What is left.** The 20.3 GB is charged to the graph capture *of the LoRA path*, which is a claim about where it is
spent rather than why: the next cut is the graph set itself (`serve/native.sh:79 CGSIZES`, sixteen sizes at the
default) with `EAGER=0`, and if that does not scale, the per-adapter graph (`VLLM_LORA_ENABLE_DUAL_STREAM`, off
here by `vllm/config/lora.py:129-134` because `--fully-sharded-loras` and dual stream are mutually exclusive). Until
then the honest setting for a LoRA window on this box is `EAGER=1` with the ladder's own number written beside it.

### 13d. And the restore's own defect: a Monitor restarted by hand carries the RESTART SHELL's env

Restoring this window went wrong once, and the tool that caught it was the one that mattered. Production came back
with `8080/8095/8180/8181` all `200`, the door's key accepted, the meta file fresh, and
`tools/recipe-check.py` still returned **rc=1** with *"21 environment knob(s) differ — these change which kernel
runs"* — every one of the 21 rows reading `this tree says mxfp4, the live serve says engine=None meta=mxfp4`. Same
box, same engine, same `~/r9700-web-meta-8180.json`. The only thing that differed was **how the Monitor was
started**: by hand, `META=… UPSTREAM=http://127.0.0.1:8180 bash serve/webui.sh`, from a shell that knew two names
and not the engine's 25. The Monitor is a host process whose own namespace (`ENV_NS = ^(R9K_|R9700_)`) is what the
recipe check reads, so a page missing its recipe reports as a *mismatch* rather than as *nothing to compare*.

Two failures of nerve, both now written into `serve/webui.sh`:

- **"all the ports answer" is not "the page is truthful".** The ports were 200 and the meta was right, and I nearly
  called the window closed. `recipe-check.py`'s rc is the only thing in the window that reads the page's own env.
- **`serve/webui.sh` now harvests the recipe from the live process** (`# MARK:harvest-begin`): it picks the pid
  that **carries** the most `R9K_`/`R9700_` names — `vllm serve`'s own environment has 25 on this box, `VLLM::EngineCore`
  and `VLLM::Worker_TPn` each carry **6** — exports what the page does not already have, lets a typed value or the
  machine-local file win, and prints the count with the names. `ENGINE_PID` overrides the search, `WEBUI_HARVEST=0`
  skips the block notes included.

Six checks (`tests/test_sidecars.py` (41)–(46)), two fake engines — an older `VLLM::WorkerZ` carrying 2 names and a
`vllm serve` carrying 61, so "oldest" and "recipe carrier" are different processes and the wrong rule is visible.
Four mutations: J1 oldest-not-carrier → (41); J2 the caller's name loses → (43); J3 `R9700_` not harvested → (42);
J4 `WEBUI_HARVEST=0` no longer mutes → (46). All caught, each by the check that owns its claim. Production then came
back through the tool: `harvested 22 R9K_/R9700_ knob(s) from engine pid …`, `8080/8095/8180/8181 = 200`,
`recipe-check.py rc=0`, and `166` unittests plus six script suites green.

### 13e. The 2×2, spent: the host bill is the graph set, and the adapters DOUBLE it

§13c left a claim about *where* the 20.3 GB is spent. This window spent it: four more boots at one shape
(`TP=4 GPUS=0,1,2,3`, arm on `:8182`, witness `~/logs/hostmem-{armcut80,armcut80k,armg}.txt`, setups
`~/logs/setup-031730.log`, `setup-033033.log`, `setup-034504.log`), the knob under test being
`CGSIZES` (`serve/native.sh:79`'s sixteen sizes vs `80` alone — the one size the decode batch actually reaches at
`NSEQ=16 MTP=4`). Reading `Shmem`/`MemAvailable` at the moment `/health` answers, and the device side off the
same boot's `gpu_worker.py:1034` line:

| knobs (all `LORAS=2 LORARANK=64 LORACPU=2 LORASHARD=1`) | `CGSIZES` | Shmem | MemAvailable | KV tokens | device: consumed / graph |
|---|---|---|---|---|---|
| production, no LoRA, `CTX=256k` | 16 sizes | **57074 MB** | 22.1 GB | 3,006,651 | 9.07 / 1.70 GiB |
| E — no LoRA, `CTX=256k` | `80` | **38326 MB** | 36480 MB | 3,220,769 | 9.05 / 0.40 GiB |
| B — LoRA, `CTX=32k` (§13b) | 16 sizes | **77137 MB** | 1070 MB | 1,394,005 | 13.96 / 2.90 GiB |
| G — LoRA, `CTX=32k` | `80` | **42780 MB** | 32342 MB | 1,658,197 | 13.98 / 0.48 GiB |
| F — no LoRA, `CTX=32k` | `80` | **38046 MB** | 36645 MB | 2,199,552 | 9.05 / 0.40 GiB |
| F16 — no LoRA, `CTX=32k` | 16 sizes | **55840 MB** | 18440 MB | 2,055,509 | 9.08 / 1.70 GiB |

- **The graph set is the host bill.** Cutting the list from sixteen sizes to one, with nothing else moved, takes
  18,748 MB off the no-LoRA boot at production's own depth (57074 → 38326) and **34,357 MB** off the LoRA boot at
  32k (77137 → 42780, −44.5%). The graph pool it buys back is 1.70→0.40 GiB and 2.90→0.48 GiB per card.
- **The adapters do not cost the device bill's 4.9 GiB through graphs.** G keeps LoRA's `consumed memory` at
  13.98 GiB with ONE size where B's sixteen cost 13.96 — the LoRA bytes are weights, and they are on the card
  whatever is captured. Only the *host* number halves.
- **So the host bill is the graph set × the adapters.** Per *extra* captured size — the divisor is 15, not 16, since
  the first size is captured either way: **1,250 MB** with no LoRA at production's depth (18,748/15) against
  **2,290 MB** with two adapters pinned at `CTX=32k` (34,357/15) — a factor of **1.8**. `cudagraph_specialize_lora`
  is True in every boot here, so a size is captured per adapter and the pool grows with `max_loras` × sizes.
- **The last corner is filled (2026-12-13, arm `cell-f16`, `~/logs/setup-073854.log`)**: no LoRA × sixteen sizes at
  `CTX=32k` → Shmem **55,840 MB**, MemAvailable 18,440 MB, KV **2,055,509 tokens**, device consumed 9.08 GiB /
  graph 1.70 GiB, `cudagraph_capture_sizes` = `[1,2,4,…,256]`, no `--enable-lora`. With it both slopes are read at
  ONE depth, which is what the corner was for:

  | slope: Shmem per extra captured size | no LoRA | two adapters pinned | ratio |
  |---|---|---|---|
  | at `CTX=32k` (F16→F, and B→G) | **1,186 MB** ((55840−38046)/15) | **2,290 MB** ((77137−42780)/15) | **1.93** |
  | at `CTX=256k` (production→E) | **1,250 MB** ((57074−38326)/15) | — | — |

  The no-LoRA slope agrees across depths to within **5%** (1,186 vs 1,250), so the graph set's host cost is a property
  of the list and not of the context. And depth, holding the graph set fixed at sixteen sizes, moves the KV pool
  (3,006,651 → 2,055,509 tokens, −31.6%) for **1,234 MB** of host (57074 → 55840) — the corner confirms §13e's
  prediction that depth is not where this bill lives.
- **G runs the ladder, and it passes.** `tools/reload_ladder.sh BASE=…:8182 CYCLES=6` → `PASS book_a: 6/6, book_b:
  6/6, 36 rows`, Shmem min/med/max **42780 / 42975 / 42975 MB** (+195 MB over the whole ladder — the same first
  creep the old arm made in ONE cycle), `avail` floor **32307 MB**, swapfree floor 3221 MB, zero non-200 (`~/logs/
  ladder-armg.txt`, `.rows`). The first LoRA instance on this box to reload six times per book with graphs ON.
- **And the same ladder, run on F, exposed a tool defect.** F was launched without `LORA=1`/`LORA_MODULES`, so the
  engine had no `--enable-lora`: all 36 rows answered **404** and the ladder reported *"FAIL book_a: 0/6 cycles
  answered, the first bad step was load #2 -> 404"* — a claim about a reload, read off a door that was never there
  (`{"detail":"Not Found"}`). `no_route()` now names it, and the ladder stops after cycle one rather than spending
  the rest on a missing route (`tools/reload_ladder.sh`, five mutations caught).

**The setting this argues for**: a LoRA window on this box wants `EAGER=1` (§13c, Shmem 40479 MB, ladder PASS) *or*
`CGSIZES=80` with graphs (42780 MB, ladder PASS, prefill runs uncaptured above 80 rows). What the box cannot afford
is `--enable-lora` against a sixteen-size list: 77,137 MB of host at `MemAvailable=1070 MB`, which is §13's dead
engine. `serve/native.sh`'s comment at `:79` says an extra size "costs graph pool (KV tokens)" — measured here, the
same size also costs **1,186 MB of *host* with no adapters and 2,290 MB with two pinned** (both read at `CTX=32k`,
the filled corner above).

### 13f. The REAL adapter arrives (item 45, 2026-12-13): it is the size we assumed, its base string is provenance, and production's own shape OOMs the host

The handoff landed: `/home/jiulu/data/knlora-adapters/q4m32` on 120, seven files, 105 MB — `adapter_model.safetensors`
76,755,704 B, `tokenizer.json` 33,006,252 B, `adapter_config.json`, `chat_template.jinja`, `tokenizer_config.json`,
`README.md`, `train_meta.json`. Copied from `/mnt/data/github/knlora-exp/adapters/q4m32` on machine 100.

**Was our assumed scale too large? No — it is shape-identical.** `torch` will not import in `venv-r9700`
(`OSError: libmpi_cxx.so.40`), so the safetensors headers were parsed with `struct` directly:

| adapter | tensors | bytes | dtype / format | first tensor | last tensor |
|---|---|---|---|---|---|
| **q4m32 (real)** | 500 | 76,755,704 B (73.2 MiB) | BF16 / pt | `…layers.0.linear_attn.in_proj_qkv.lora_A.weight` | `…layers.9.mlp.shared_expert.up_proj.lora_B.weight` |
| q4m32_shim (ours) | 500 | 76,755,704 B (73.2 MiB) | BF16 / pt | same | same |
| book_b_r32 (ours) | 500 | 76,755,704 B (73.2 MiB) | BF16 / pt | same | same |

`r=32`, `lora_alpha=64`, dropout 0.05, peft 0.18.0, CAUSAL_LM; targets `in_proj_qkv, in_proj_z, q/k/v/o_proj,
gate/up/down_proj, out_proj`; `train_meta.json`: 72 steps, 4 epochs, lr 1e-4, 851.5 s wall, peak 19.15 GiB,
38,338,560 trainable params. **Every knob we had been synthesising was the real one** — so §13's host bill, §13e's
2×2 and the ladder rows all describe this adapter's shape, not a fiction of ours.

**The base string is provenance, and refusing on it cost us the adapter.** `lora_check.py --engine :8180` answered
rank ok (32 ≤ 64), targets ok (10/10 layers of the served pack, 177 leaves), alpha ok — and `[BAD] base`:
*(the string here was first written down as `Qwen4-35B-Abliterated-bf16`; corrected 2026-12-13 against
`adapter_config.json`, which is what the tool read)*
`base_model_name_or_path=/mnt/data/models/Qwen4-35B-A3B-uncensored-bf16` against the served pack
`…/Qwen4-35B-Abliterated-shim`. `serve/lib/lora-store.py` compared the two paths, and so does vLLM's
`plugins/lora_resolvers/filesystem_resolver.py:38`. **But nothing on the `--lora-modules` path reads that string**:
`lora/peft_helper.py:176-208` (`from_local_dir`, `validate_legal`) takes `r`, `rank_pattern` and `bias` only, and the
resolver is consulted when resolving a *name*, not when the launch line already gave `name=path`. Measured, on arm
`lora-armreal2`: the engine logged *"Loaded new LoRA adapter: name 'q4real', path '/home/jiulu/data/knlora-adapters/
q4m32'"* (`serving.py:226`) and the adapter **moves the output** — same prompt, temperature 0, `logprobs=3`:

```
model=Qwen4-35B-A3B   lp=-1.191503  " Paris, and the capital of Spain is Madrid. This relationship ..."
model=q4real          lp=-0.696975  " Paris, a city of 2.1 million people and one of the most ..."
```

So `base` is now a **warning that names its own code**, and `LORA_BASE_STRICT=1` puts the refusal back for an
operator who trained against another model. Two defects rode along and are fixed with it:

- `valid` refused on a check that had already warned. A warn now reads past in the verdict (`ok` keeps the fact:
  the strings DO differ), which is what made `[BAD] … REFUSED` answer from a `validate()` that called it valid.
- `tools/lora_check.py`'s mark read `ok` **before** `warn`, so a warning could print `[BAD]` (base mismatch) or
  `[ok ]` (a hub-id base, a missing `lora_alpha`) — a fact that warns wearing the colour of a pass. Warn first now;
  five tests own it (`TheToolVerdict`), four mutations caught.

**Production's own shape OOMs the host with this adapter.** Arm `lora-armreal` (TP4, `CTX=256k`, the default
sixteen graph sizes, `LORAS=1 LORARANK=32`) climbed to **Shmem 76 G, MemAvailable 0 G**, and the kernel killed
`VLLM::Worker_TP` (pid 3954920, `shmem-rss ≈19.86 GB`) — engine core init failed, `/health` answered `000` after
600 s (`~/logs/oom-armreal.txt`: witness lines + `journalctl -k`; plain `dmesg` is not permitted here). That is
§13e's dead cell, arrived at from the other side: **one adapter × sixteen sizes at 256k is ~76 GB of host**, and
the box has 93.8 GiB with ~17.3 GB of non-engine overhead.

**The cheap shape takes it, and reloads.** Arm `lora-armreal2` (`CTX=32k CGSIZES=80 LORAS=1 LORARANK=32`,
`LORA_MODULES="q4real=…"`, `KEEP=1`, `~/logs/setup-053924.log`): `/health` 200 in ~195–240 s, KV **1,745,578
tokens**, device *weights + non-torch 13.18 GiB, peak activation 1.22 GiB, CUDAGraph 0.48 GiB*, host **Shmem
43,848 MB / MemAvailable ≈27.6 GB**. The ladder on it: `PASS q4real: 6/6 cycles answered, none lost — 18 rows`,
Shmem flat at **44,202 MB**, `avail` floor 27,6xx MB (`~/logs/ladder-armreal2.txt`, `.rows`).

**Two things the API says, worth writing down.** `/v1/models` lists **both** `Qwen4-35B-A3B` and `q4real`, while
`/v1/lora_adapters` answers **404** (no such route in this vLLM) — so residency is asked through `/v1/models`, not
through a LoRA route. And an adapter is addressed as **`model=<name>`**: the first smoke test here sent no `model`
field at all, got base text twice, and nearly read "the adapter does nothing" off two identical replies. The
`model` field in the reply is the discriminator — `"model":"q4real"` came back only once the request asked for it.

### 13g. The real adapter, asked six questions: it moves every one, and the base's greedy degeneration goes with it

Arm `lora-q4real` (`CTX=32k CGSIZES=80 LORAS=1 LORARANK=32`, `LORA_MODULES="q4real=…"`, `KEEP=1`,
`~/logs/setup-070302.log`): `/health` 200, KV **1,745,578 tokens**, `/v1/models` = `[Qwen4-35B-A3B, q4real]`, host
Shmem **43,849 MB** / MemAvailable 28.5 GB — the same cell as `lora-armreal2`, re-measured. Six prompts, greedy
(`temperature=0`), `max_tokens=1024`, both arms of every pair asked on the same engine minutes apart
(`/tmp/q4cmp.sh` → `~/logs/q4cmp-base-vs-q4real.txt`):

| prompt | base: finish / ctok / most-repeated line | q4real: finish / ctok / rep |
|---|---|---|
| `The capital of France is` | length / 1024 / **89×** | length / 1024 / 1× |
| `问:LoRA 是什么?答:` | length / 1024 / **13×** | length / 1024 / 1× |
| `一个水池…两管齐开多久注满?答:` | stop / 46 / 1× | length / 1024 / 1× |
| `Write a Python function … n-th Fibonacci` | length / 1024 / 2× | length / 1024 / 1× |
| `问:Qwen3-30B-A3B 的激活参数量是多少?答:` | length / 1024 / **7×** | length / 1024 / 1× |
| `List three reasons a database index …` | stop / 134 / 1× | length / 1024 / 1× |

- **Six of six differ.** Not one prompt answered the same text on both arms, and the logprob pair in §13f
  (−1.191503 vs −0.696975) was the first of them, not a fluke.
- **The base's greedy degeneration is the loudest difference.** On `The capital of France is` the served pack
  repeats one line — *"Final Answer: United States of America."* — **89 times** inside 1024 tokens; the adapter
  answers once and moves on. 13× and 7× on two more prompts; `rep=1` in all six q4real rows. Six prompts on one
  box at temperature 0 is a distribution of six, not a law — but the direction is the same in every row.
- **The adapter's voice is a course voice.** Asked about Qwen3-30B-A3B it answers *"总参数 30.5B,每 token 激活约
  3.3B … 在 24GB 显存上它和 14B 稠密模型一样能跑"* and keeps selling the deployment choice; asked what LoRA is it
  gives a textbook paragraph ending *"2021 年由微软团队提出"*. That is the register of a training corpus about
  deploying these models, which is what `train_meta.json` says was fed in (`data/built/train_multi.jsonl`, 72
  steps). **One factual slip is visible in it**: "48 个专家里只路由 8 个" where Qwen3-30B-A3B has 128 experts.
- **What this is NOT.** Not a score. The五臂 harness (`KnowledgeLora/eval/run_eval.py`) and the baseline
  `verdicts_q4.jsonl` are still on machine 100 and **neither is reachable from here**: `ssh jiulu@192.168.1.100`
  is `Permission denied (publickey,password)`, and `git clone https://gitea.jiulultd.com/jiulultd/KnowledgeLora.git`
  dies at `gnutls_handshake() failed: The TLS connection was non-properly terminated`. So the题集, the判分器 and
  the baseline stay unrun on this box; what is measured here is *movement*, not quality.
- **The budget still runs out.** Five of six rows answer `finish=length` on BOTH arms — the same wall §12 hit,
  and the reason a real comparison needs `max_tokens` in the thousands or a判分器 that reads the first answer.

**Restore**: `stop.sh --engine`, `setup.sh --launch native` (`~/logs/setup-071302.log`), 8080/8095/8180/8181 all
200, `recipe-check.py` rc=0, KV 3,006,651 at CTX=262144 with no LoRA, Shmem 55,874 MB / MemAvailable 22.0 GB,
Monitor pid 4095579 with `--upstream :8180` and 28 `R9K_/R9700_` names. Witnesses stopped (`hostmem-lora-q4real.txt`).

**The handoff, wired (`tools/knlora_eval.py`, 2026-12-13).** Rather than leave the eval as a paragraph, it is now a
tool that refuses to guess. With `KL_EVAL_DIR` (default `$HOME/data/knlora-eval`) holding none of the four inputs it
names each one, where it would land, and where it lives today, then exits **2** with *"VERDICT: eval NOT RUN — 4
input(s) absent, nothing was scored"*; with them present it **runs `run_eval.py --help`** and prints the harness's own
flags beside this box's engine (`--vllm`, `--base`, the door, and `~/data/knlora-adapters/q4m32`), because §5 records
only `--vllm`/`--base` and a remembered CLI is how a wrong command gets written down. A harness that answers `rc≠0`
is `[BAD]`, not "present and working" (exit 3). Three ways in are printed: push KnowledgeLora where this box can read
it (github.com/futuremeng works — this repo's own remote; `gitea.jiulultd.com` does not resolve, and
`git ls-remote git@github.com:{futuremeng,jiulultd}/KnowledgeLora.git` answers *"Repository not found."*), scp the
four paths, or `ssh-copy-id` a key onto 100. Eleven tests (`tests/test_knlora_eval.py`, OK), five mutations caught:
a missing file read as present, the verdict claiming it ran, the flags remembered instead of asked, `rc≠0` read as
fine, and the port dropped from the receipt. One fixture trap: the stub harness must be a real script — a file that
merely *contains* the help text answers `SyntaxError` and reads as "the harness is broken".

### 13h. The eval, run at last: the adapter and the base TIE on their rubric — and the difference is where the budget went

**The handoff arrived.** `gitea.jiulultd.com` (§5, §13g) does not resolve; `getent hosts gitea.jiulu.ltd` answers
**39.106.146.188**, `api/v1/version` answers **1.21.1**, and the repos are private (401 anonymous) but readable over
ssh: `git@gitea.jiulu.ltd:jiulultd/KnowledgeLora.git` → `~/data/knlora-eval/KnowledgeLora` @ **7441530** (215M) and
`jiulultd/OpenMAICData.git` → `~/data/knlora-eval/OpenMAICData` @ **bbf5f07** (27M). Both halves of the corpus check
out: all **38** file specs in `data/courses.json` resolve under the clone (0 missing), and all **7** files of
`adapters/q4m32/` are byte-identical by hash to the `~/data/knlora-adapters/q4m32/` this box has been booting since
§13f. `tools/knlora_eval.py` was rewritten to that layout — six inputs, not four — and runs clean: *"PRESENT: all 6
inputs"*, rc=0. Twelve tests, five mutations caught.

**Why our runner and not theirs.** `run_eval.py` (231 lines) serves its OWN engine with **no
`--tensor-parallel-size`** — TP1 does not fit a 31.86 GiB R9700 at this shape — carries none of the `R9K_*` knobs,
`fuser -k`s its port, and reads all 38 corpus files unconditionally. So `bench/knlora_eval.py` drives the engine
`serve/native.sh` already brought up, on their题集, with their request shape (chat completions, streaming,
temperature 0) and their rubric, writing `run_eval.py`'s own artefacts (`eval_<ARM>.json`, `judge_pack.md`,
`server_metrics.json`). Arms are **model names on the engine**, checked against `/v1/models` before a question is
spent; `"base"` is an alias for the primary served name. Three defects found by running it: `/v1/models` probed with
a POST (it is a GET — the POST answers SSE and reads as *"no models served"*), `--dir/--out` marked required (which
broke `--score`, a mode that reads no run), and the alias map overridden by its own identity pass.

**The defect that made window 1 lie.** At `max_tokens=1024` the runner reported base **58/84** and q4real **28/84**
answers *empty*. Nothing was empty: this engine streams its thinking under **`reasoning`**, not OpenAI's
`reasoning_content`, so the runner was reading a key that never arrives and calling silence what it had not read.
`stream_chat` now returns `(ttft, content, reasoning, total)`, every row carries `reasoning` and
**`answered_from ∈ {content, reasoning, none}`**, and the judge pack prints `- ANSWER (content|reasoning)`. A
thinking-only answer is **labelled, not read as silence**.

**Window 3 (`~/logs/knlora-eval3`, `max_tokens=4096`) — the set that was judged.** Arm `eval-q4`
(`CTX=32k CGSIZES=80 LORAS=1 LORARANK=32`, `~/logs/setup-094205.log`): `/v1/models` = `[Qwen4-35B-A3B, q4real]`,
KV **1,745,578**, Shmem **43,849 MB**. Content length medians: base **1393** (min 0, max 3481), q4real **1135**
(min 0, max 2565). All 84 answers on both arms were then judged by hand against each row's own `key`, one
question at a time, `/tmp/v*.jsonl` and `/tmp/b*.jsonl` batched and concatenated once:

| arm | 旧卷 (e01–e30) | 新卷 (n01–n54) | 合计 | content-empty | short (<400 chars) |
|---|---|---|---|---|---|
| **base** (`Qwen4-35B-A3B`) | 22/30 | 23/54 | **45/84** | **6/84** | 10/84 |
| **q4real** (the real adapter) | 23/30 | 22/54 | **45/84** | **2/84** | 4/84 |
| their baseline (`results2/verdicts_q4.jsonl`) | 18/30 | 12/54 | 30/84 | — | — |

- **The two arms tie.** 45 vs 45, and the split differs by exactly one question in each direction (base wins the
  new paper 23–22, q4real wins the old paper 23–22). One judge, one pass, unblinded: **±1 question is noise**, and
  the honest reading of this table is *"the adapter did not move their rubric"* — not *"it lost"*.
- **Both arms beat the baseline by +15**, which is mostly the ENGINE, not the adapter: their 30/84 came from
  transformers on a bf16 base at `max_new_tokens 512`; this is an FP8/TP4 engine through vLLM at `--max-tokens 4096`.
  Same questions, same rubric — **not the same decoder**. The deviation is carried here rather than smoothed over.
- **Where the adapter does show: the budget.** Base spent six questions entirely inside `reasoning` — content never
  started (`e27`, `n15`, `n17`, `n27`, `n41`, `n51`) — plus three truncated stubs (`n01` content **16 chars** with
  **8,093** in reasoning; `n07` **279**; `n49` **337**). q4real spent two (`n06`, `n41`). That is the same finding as
  §13g's repetition loops, at scale: **the base burns the window thinking; the adapter answers.**
- **Length is not credit.** `n06` (base) runs **7,192 chars** cycling institution names; `n41` (both arms) runs
  **6,597 chars** of one 2014 sentence. Both are long and both say nothing, so both score **0** — the report says so
  rather than blaming the budget.

**Restore.** Arm stopped (`pkill -f "webui.py --port 81[8]2"` — the unbracketed pattern killed this shell twice,
exit 143), `stop.sh --engine`, `setup.sh --launch native` (`~/logs/setup-143416.log`): 8080/8180/8181/8095 all 200,
`recipe-check.py` **rc=0**, KV **3,006,651** at CTX=262144 with no LoRA, Shmem **56,120 MB** / MemAvailable 18,469
MB, Monitor pid **189954** carrying `--upstream http://127.0.0.1:8180`. Witness over the window (2,657 rows,
`~/logs/hostmem-eval-q4.txt`, every 10 s): Shmem median **42 GiB** (max 54, the production cells at either end),
MemAvailable median **27 GiB** (min 17). Witnesses stopped.

### §13i LoRA in production, at full context: the cell that fits (2026-12-14 01:11)

Every LoRA cell above was an ARM on port 8182. This is the first one that is **production**, and it keeps
production's own context: `LORA=1 CGSIZES=80 LORAS=1 LORARANK=32 LORACPU=2
LORA_MODULES=q4real=/home/jiulu/data/knlora-adapters/q4m32 bash setup.sh --launch native`,
`~/logs/setup-011120.log`.

| | no-LoRA production (256k x 16) | **this: LoRA, 256k x CGSIZES=80** |
|---|---|---|
| KV pool | 3,006,651 tokens | **2,555,403** (-451,248, **-15.0%**) |
| max concurrency @262,144 | 11.47x | **9.75x** (the Monitor's own `kv_cache_max_concurrency` 9.748) |
| host Shmem | 55,991 MB | **44,128 MB** (-11.9 GB) |
| MemAvailable | 20,831 MB | **26,153-26,357 MB** (+5.5 GB) |
| `/v1/models` | `['Qwen4-35B-A3B']` | **`['Qwen4-35B-A3B', 'q4real']`** |

The host bill went **down**, which is §13e's finding again from the other side: the bill is graph set x adapters,
so one adapter at `CGSIZES=80` (44,128 MB) costs less host than no adapter at the default sixteen sizes
(55,991 MB). The cell that does not fit is the one §13e predicted -- LoRA at CTX=256k x sixteen sizes, measured as
`lora-armreal`: Shmem 76 G, MemAvailable **0 G**, oom-kill of a `VLLM::Worker_TP` (`~/logs/oom-armreal.txt`).

**The gate needed a second face, and the file that carries it.** `tools/recipe-check.py` answered **rc=1** on the
first boot with exactly one deviation:

    enable_lora: this tree says False, the live serve says engine=None meta=True

because `LORA`, `LORAS`, `LORARANK`, `LORACPU` and `LORA_MODULES` are all in `OPERATOR_KNOBS`, so `clean_env()`
strips them from the process env and `production_args()` never sees them -- the tree's line had no `--enable-lora`
to compare against. The caps already had a fix (`live_cmd`, the running process's own argv, `:150-156`); the
on/off flag needed the machine-local file, which `clean_env()` does not strip. So the six names went into
`~/.config/r9700-stack/native.env`, dated, with the numbers above and a rollback line, and `production_args()`
now prints `--enable-lora --max-loras 1 --max-lora-rank 32 --max-cpu-loras 2
--lora-modules q4real=...` on its own. **recipe-check rc=0**, env read from `/proc/339609/environ`.

**The Monitor is truthful about it, without a restart of its own.** The sidecar came up with this launch (pid
339609) and harvested the new engine's env -- `LORA=1 LORAS=1 LORARANK=32 LORACPU=2 LORA_MODULES=q4real=...
CGSIZES=80` all present in `/proc/339609/environ`, the harvest rule being "the pid that CARRIES the recipe". Its
payload reports `config.kv_cache_size_tokens = 2555403`, `config._all.max_lora = 1`, and empty
`running/waiting_lora_adapters` while idle. One thing on that payload is NOT a defect and is written down here so
the next reader does not chase it: `rate.kv_tok_s` read **-272,817** on the poll after two finished requests. It
is a gauge delta, not a counter, and `serve/webui.py:804-806` says so -- "goes NEGATIVE when requests finish and
free blocks".

**Proof through the door, not beside it.** Two keyed `POST /v1/chat/completions` on **8080**, same prompt,
`temperature 0`, `max_tokens 160`: base answered `"用一句话说明什么是KV cache。" — "Explain in one sentence…"`,
`q4real` answered `"Explain in one sentence what KV cache is."` -- different generations, both `finish_reason:
length` at 160 because this engine thinks first (the `reasoning` key, §13h). The adapter is addressed as
`"model": "q4real"`; there is no `/v1/lora_adapters` route on this build (a 404 there is the ROUTE, not a failed
reload).

**What this does NOT settle.** The reload ladder was not re-run on this shape: the adapter is pinned at boot, so
nothing here hot-reloads, and §13b's per-cycle creep (+195/+288/+5 MB, third cycle answering 500) is a property of
the reload route rather than of residency. `LORACPU=2` is the education harness's cap, not a tuned number, and
`LORAS=1` means the second adapter (`book_b_r32`) is not resident -- a request naming it will be refused, which is
the shape's own contract.
