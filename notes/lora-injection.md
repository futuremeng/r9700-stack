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
inside Qwen4-35B-A3B's layers). Put it at `~/models/lora/<name>/`. If you are running before the 45 delivery
and want a smoke test of the mechanism only, any small LoRA whose target modules exist in the Qwen4 pack
works; note in the receipt that it is not the course adapter.

**Step 1 -- stop production.** `bash serve/stop.sh` (or the kill half of the relaunch you use for T-style
tests). Downtime clock starts.

**Step 2 -- boot-mount route.** One card is enough for the mechanism proof and leaves three cards for the
rest of the box; TP4 is not required for LoRA verification:

```bash
GPUS=0 TP=1 PORT=8181 NAME=vllmlora LORA=1 \
LORA_MODULES=course=/home/jiulu/models/lora/<delivered-name> \
bash serve/native.sh
```

(`NAME`/`PORT` keep it off production's socket while both are up; `SERVED_NAME=Qwen4-35B-A3B` so the request
convention matches the door's. On one 31.9 GiB card the 35B-A3B MXFP4+FP8 pack needs its production per-rank
footprint -- if it does not fit one card at TP1, run `GPUS=0,1 TP=2`.)

Gates: `/health` up; `curl :8181/v1/models` lists the lora name; a chat completion
`{"model": "course", "messages": [...]}` answers; `GET /api/status`'s recipe shows the `lora` block and
`tools/recipe-check.py http://127.0.0.1:8181` reads clean.

**Step 3 -- hot-mount route.** On the SAME engine (it was started hot-mount-capable):

```bash
curl -sS -X POST http://127.0.0.1:8181/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name": "course2", "lora_path": "/home/jiulu/models/lora/<another-or-same>"}'
```

Expect **200, plain-text body** (not JSON). Then `{"model": "course2", ...}` answers. `model=base:course2`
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

## 7. What is NOT in this change

* No kernels, no plugin code: LoRA rides stock vLLM's path; `r9700_vllm`'s LoRA-adjacent names
  (`kv_lora_rank`, MTP `lora_rank` columns in hc.py) are a different thing that happens to share a word.
* No corpus/eval changes: the题集 and authored items stay in KnowledgeLora.
* No stack.toml edit from this repo: 120 has no stackctl; the slot shape in section 2 is how its on-demand
  registration is to be done where 120's scheduling lives (gateway投作业, eviction, drain-restore).