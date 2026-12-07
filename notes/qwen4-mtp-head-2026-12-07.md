# Qwen4-35B-A3B: upstream moved the MTP head on 2026-12-07, and our pack predates it

**Our production numbers were measured against the MTP head that shipped before 2026-12-07.** That is not a
defect — it is a condition — but it is a condition nobody wrote down until now, and it sits directly under the one
number this repo publishes loudest: ~200 tok/s single-stream, acceptance 2.21 tok/step at MTP=2.

## What happened, and where it is recorded

Two independent sources, both from 2026-12-07:

1. **Upstream Qwen** pushed a commit titled `Update MTP weights (1207)`, `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`,
   at 12:22:50 UTC — the HEAD of `Qwen/Qwen4-35B-A3B`'s main branch as of this writing. Read from
   `https://hf-mirror.com/api/models/Qwen/Qwen4-35B-A3B/commits/main` (huggingface.co itself is unreachable from
   the laptop this was written on; the mirror serves the same commits API).
2. **danielhanchen (Unsloth)** posted it in `unsloth/Qwen4-35B-A3B-GGUF` discussion **#66**, pinned, with a
   measurement on llama.cpp — one card, single stream, their own build:

| MTP | acceptance draft 1 / 2 / 3 | mean accepted length | tok/s | speedup |
|---|---|---|---|---|
| previous, built in | 0.87 / 0.49 / 0.16 | 2.51 | 192.1 | 1.31× |
| updated, built in | 0.85 / 0.68 / 0.54 | 3.07 | 220.8 | 1.51× |
| previous, `mtp-…-Q8_0.gguf` | 0.87 / 0.49 / 0.15 | 2.51 | 196.0 | 1.34× |
| updated, `mtp-…-Q8_0.gguf` | 0.85 / 0.68 / 0.55 | 3.07 | 237.9 | 1.63× |

The draft-2 acceptance is the number that moved: **0.49 → 0.68**. Draft 3 went 0.16 → 0.54. Both matter to us
because `serve/native.sh` runs `--speculative-config` with **two** draft tokens, and our receipt records
acceptance 2.21 tok/step against a ceiling of 2.0 drafts + 1 bonus — i.e. we are in the same neighbourhood as
their *previous* head's 2.51, not their updated one's 3.07.

## Where our pack sits

```
upstream HEAD    e45bb95  "Update MTP weights (1207)"     2026-12-07T12:22:50Z
our recorded rev 849378c8                                not among upstream's 12 most recent commits
```

So `~/models/<pack>` on the box was pulled from a snapshot **before** the MTP update. Nothing about the plugin,
the kernels or the launch recipe is implicated: the drafter's weights are simply the older ones.

## What is NOT established, and must not be assumed

- **Their table is llama.cpp on one card.** Ours is vLLM 0.33 at TP4 with a plugin. A 1.31× → 1.51× speedup on
  their stack says nothing about the size of ours; it says a drafter whose drafts land more often is worth
  re-measuring, which is the only claim this page makes.
- **`mean accepted length` is not our `accepted tok/step`.** Theirs counts the accepted draft plus the bonus token
  per step in llama.cpp's accounting; ours is what `spec_decode_num_accepted_tokens_total / step` reports under
  vLLM's. The two sit close (2.51 vs 2.21) and the direction is the same, but they are **different meters**, and a
  note that equates them is a note that will be wrong in some later table.
- **Whether the 2026-12-07 R9700 benchmark site's numbers include this update is unknown.** `jyohukuchan`'s engine
  compare ran `--mtp --mtp-drafts 2` (shelf) and `--spec-draft-n-max 2` (llama.cpp) on the same day; whether their
  weights predate 12:22 UTC is not recorded anywhere on the page. Do not build a comparison on the assumption.
- **The updated head has not been grafted onto our box.** Everything above is a reading of two sources and one
  receipt, not a measurement.

## What it costs to find out

Weights only: no code change, no kernel recompile, no new dependency. The drafter's tensors are the thing that
changed upstream, so the window's step order changes by one line — **re-pull the MTP shard, then re-measure c=1
before taking any A/B number**, because an acceptance change moves the baseline every arm is compared against:

```bash
# on the box, production still serving. Confirm which head the pack carries, then take only what moved.
python3 - <<'PY'
import json, pathlib, urllib.request
p = pathlib.Path.home() / "models/<pack>" / "model.safetensors.index.json"
idx = json.loads(p.read_text()) if p.exists() else {}
mtp = sorted({f for f, w in (idx.get("weight_map") or {}).items() if "mtp" in w.lower()})
print("MTP shards this pack holds:", mtp or "none indexed -- check config.json's mtp block")
PY
```

then re-measure the two figures the update is supposed to move, on the same build:

```bash
BASE=http://127.0.0.1:8080 bash bench/probe32.sh          # c=1 acceptance and ITL, same command as the baseline
```

**Comparison rule, because this is where a receipt goes wrong:** an arm measured on the old head and an arm
measured on the new one are **not the same box** in the way `notes/quant-ab-window.md` §3 already means it for a
zero-resident snapshot. If the head changes mid-window, take both arms after the change, or take both before it.
The receipts carry the plugin version and commit; they do not carry the checkpoint's MTP revision, which is the
gap this page exists to close — record the head alongside the rev on the box and in the receipt by hand until
`bench/quant_ab.sh` reads it.

## Where this leaves the article

`~/Documents/r9700-outreach/2026-12-07-qwen4-35b-a3b-4x-r9700.md` publishes ~200 tok/s and 1,502 tok/s @16 as
measured on rev `849378c8`. That stays true. What it needs is the sentence the 4-bit A/B page already has in its
§0 table: *the MTP head is the pre-2026-12-07 one, and upstream has since moved it.* A reader who pulls the
current checkpoint and lands somewhere else has been told why before they were surprised — which is the whole
argument for writing conditions down instead of results down.