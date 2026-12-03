# Loop-collapse defenses: proposals only (nothing here has run on the box)

The evidence is in `notes/repetition-loop-defenses.md` — §2 (what 0.32 already has), §4 (hook points),
§7 (104 loops read out of the Zed history of the `narrative-operator-MinerU-Popo` workspace). Every
number below comes from that file or from the 0.32 source; **no proposal here has been measured on
this box**, which is the point of writing them down first.

Two of these correct things said earlier in the note, and both corrections make a proposal cheaper:
a launch flag *can* cap what a request commits (P1), and a counter for the rate is already inside the
`/metrics` body the gateway fetches anyway (P7).

| # | proposal | mechanism | cost | decides-it |
|---|---|---|---|---|
| P1 | cap committed tokens | launch flag | ~0 | one request with no `max_tokens` |
| P2 | observe-only loop counter | `check_stop` wrap that never aborts | scheduler path, bounded | hours of the real workload |
| P3 | arm stock `repetition_detection` | per-request field | ~0 | deliberate loop → `finish_reason` |
| P4 | cap the thinking channel | `thinking_token_budget` | ~0 | does the answer survive |
| P5 | abort by span-patience | `check_stop` wrap that aborts | scheduler path | P2's precision/recall |
| P6 | gate MTP draft depth | confidence schedule | drafter A/B | loops/hour at `MTP=0/2/gated` |
| P7 | surface the rate | parse `/metrics` in the door | 1 parse | Monitor shows loops/hour |

Order of work on the box: **P1 → P7 → P2 → P3 → P4 → P5**, with P6 whenever a drafter A/B is free.
P2 before P3/P5 because those two are threshold decisions and this box has never produced its own
loop population — §7's numbers are another deployment's.

**Status (2026-12-03).** P1 is in the tree; nothing has run on the box. The knob is
`MAX_NEW_TOKENS` (default 8,192, `=0` for stock behaviour) in `serve/native-flashnext.sh`, recorded in the recipe
file, compared by `tools/recipe-check.py` — including the flag-level comparison against the live argv — and replayed
by the Monitor's restart hint so a click cannot restore an uncapped serve. P2–P7 are not implemented.

---

## P1 — Cap what a request may commit (a launch flag does this)

`serve/gateway.py:441-445` already names this as the real fix, and §2.2 was too pessimistic about
reaching it: the whitelist in `config/model.py:1869-1887` **does** carry `max_new_tokens`, renames it
to `max_tokens`, and the serving layer turns it into `override_max_tokens`
(`completion/serving.py:82-83`, `chat_completion/serving.py:177`), which
`serve/utils/api_utils.py:195-204` folds in as

```python
return min(val for val in (model_max_tokens, fallback_max_tokens, override_max_tokens,
                           platform_max_tokens) if val is not None)
```

— a hard `min()`, so it clamps a client that sends nothing **and** a client that asks for 200k, on
both endpoints. No client change, no body read, no byte-pipe violation, no plugin.

```bash
# serve/native-flashnext.sh, next to the other engine args
--override-generation-config '{"max_new_tokens": 8192}'
```

Sizing is the only judgement: it must sit above the longest legitimate request. The standing
workload's ceiling is the essay benches (`bench/ds41/ledger/workload.py`: 3,000-word essays, so
~6k tokens before thinking), and the OCR paths cap at 800 themselves (`bench/mm_ocr_ab.py:147`).
8,192 clears both; it turns the 2026-11-16 incident (~261,612 tokens committed per request) into a
request that ends in seconds.

**In the tree (2026-12-03), unmeasured.** `MAX_NEW_TOKENS` defaults to 8,192 in
`serve/native-flashnext.sh`, where a comment carries the reasoning above and `MAX_NEW_TOKENS=0` puts no flag on the
line at all. `serve/webmeta.sh` needed nothing (it is a generic `k=v` passthrough) and the launcher records
`max_new_tokens` in the recipe file; `tools/recipe-check.py` gained the flag in `JSON_FLAGS`, the knob in
`OPERATOR_KNOBS` so an exported probe value cannot move the PRODUCTION answer, and a `compare()` clause in which 0
and "no flag" are the same state; `launch_hint()` in `serve/webui.py` replays it, because a restart line that omits
it hands whoever clicked restart an uncapped serve. Tests: `tests/test_webui.py` covers all four directions of the
gate and both spellings of "cap off".

**Box test.** (a) POST with no `max_tokens` on a prompt that cannot answer → expect
`finish_reason: "length"` at 8,192, not at 261,612, and `usage.completion_tokens == 8192`. (b) POST
with `"max_tokens": 200000` → same clamp. (c) the 3,000-word essay bench unchanged, to confirm the
cap is above real need. **Drop it if** (c) regresses.

## P2 — Measure the box's own loop population, aborting nothing

A wrap of `check_stop` — installed as `vllm.v1.core.sched.scheduler.check_stop`, because
`scheduler.py` binds the name at import and patching `…sched.utils.check_stop` does nothing — that
runs a period-with-dropout test over the last few thousand output tokens, **logs and counts, returns
`False` always**. Same file:line discipline as `compat/mm_last_turn.py:355-404`, env-gated
(`R9K_DEGEN=observe`), behind `gate.check` (`compat/gate.py:54-60`).

It must also record, per request, how it eventually finished. That is what §7 could not get from
Zed and what P3/P5 thresholds depend on: not "did a loop happen" but **"given a loop of length L, how
often does this model recover"** on *this* deployment. §7's curve (5 % dead under 300 words, 100 %
over 3,000) is the thing to re-measure, not to assume.

Cost is the one honest objection: the test runs on the scheduler's critical path, once per
finished-token batch. Bound it — a window cap in the few-thousand-token range (this is what upstream
PR #46700 exists for), a `min_tokens` gate, and `max_period × min_repeats` bounded work per call.

**Box test.** Hours of the real workload (the progress-report / tidying shape, which is where §7 saw
19.3 loops per 1,000 turns vs 4.7 on id-dense analysis and 0 elsewhere). Output: loops/hour, words
burned, and the recover rate by loop length. **Everything after P2 is a threshold, and this is the
measurement that sets it.**

## P3 — Arm stock `repetition_detection`, with §7's thresholds, as a backstop

Per-request only (§2.2: the flag cannot carry it). Body:

```json
{"repetition_detection": {"max_pattern_size": 8, "min_pattern_size": 1, "min_count": 8}}
```

Expect it to be a partial instrument, not a defense: on §7's corpus it catches 19/30 doomed loops and
60 % of the burned words at any `min_count` from 4 to 128, aborts 26 of 74 loops that were going to
heal, and never fires on 11 doomed loops holding 38 % of the waste. Keep it for the tail it does
catch — it is free and it turns an hour-long hang into a visible `finish_reason: "repetition"`.

Where the default lives is still open (§4.1): client sends it, the door injects it (costs the
byte-pipe property), or the plugin defaults it front-end side — and note a front-end wrap is
`/v1/chat/completions` only, so `/v1/completions` would need the engine-process variant.

**Box test.** Deliberate looping completion → expect `finish_reason: "repetition"` and
`stop_reason: "repetition_detected"` (source says so, §2.1; this catches a fork/pydantic difference,
not a missing feature). Then the real question: on this box's workload, what fraction of
`repetition` finishes were requests that would have answered? That is P2's recover rate, applied.

## P4 — Cap the thinking channel instead of killing the request

The single strongest §7 fact: **104 of 104 loops were in the thinking channel**, and the answer comes
after it. 0.32 has the knob on both endpoints — chat
`entrypoints/openai/chat_completion/protocol.py:265`, threaded at `:780`; described as "Maximum
number of tokens allowed for thinking operations (reasoning models)", `-1` unlimited. This is the
`reasoning-budget.cpp` pattern §3 already called worth stealing: force the end of thinking, keep the
answer, leave the request alive.

Sizing: healthy thinking means 457 words in that corpus, and turns that looped *and recovered* were
p50 6,387 / p90 25,393 words — so the cap has to be generous (8-16k tokens) or it starts eating
legitimate reasoning. Whether the answer after a forced end-of-thinking is still good is **untested**,
and is the whole proposal.

**Box test.** Same prompt set, thinking on, `MTP=2`, budget on vs off: does the channel actually
terminate (two ways to fail quietly: the chat template's end-of-thinking token not matching what the
engine was told, and the truncation reading as an ordinary `stop`), and does answer quality hold.
If quality holds, this is the one to keep even after P5.

## P5 — Abort by patience, not by periodicity

The defense §7's data actually supports: abort once the loop has *spanned* ~3,000 tokens, where this
model's death probability is already ~100 % and the collateral among shorter loops is near zero.
Periodicity alone cannot express patience — that is exactly why P3's recall is flat in `min_count`.
This is the fork's `--degen-*` shape (`notes/tcclaviger-dev-flags.txt:227-237`: `--degen-max-period`,
`--degen-min-repeats`, `--degen-min-span`), still unported (`notes/tcclaviger-fork-analysis.md:451-459`).

It is P2's file with the return value switched on, so the work is one hook and two thresholds, and
both thresholds come from P2's own precision/recall rather than from this document.

**Box test.** Re-run P2's population with aborts enabled at the chosen span: loops caught, answers
lost, GPU-seconds saved. Then move the span ±1 and watch both numbers, so the knob's sensitivity is
on record.

## P6 — Shrink one suspected cause: confidence-gated MTP draft depth

Not a loop defense. The drafter accepts ~54 % (`CHANGELOG.md`), and radiance's τ≈0.28 with schedule
`1:8, 2:7, 4:6, 8:5, 16:4` is a middle point between `MTP=2` and `MTP=0`. With P2 counting, this is
three rows in an afternoon: loops/hour at `MTP=0`, `MTP=2`, gated. Upstream already reports MTP
turning generation into repetition loops on hybrid/PLE models (`serve/native-flashnext.sh:473`).

## P7 — Put the rate on the Monitor

`vllm:request_success` is a counter labelled by `finished_reason`, value from
`FINISH_REASON_STRINGS` (§2.1), so `vllm:request_success_total{finished_reason="repetition"}` exists
the moment P3 or P5 is on — and it is already in the 68 KB `/metrics` body the door fetches every
`GATE_METRICS_S`, off the request path. Only the parse is missing. That makes the collapse rate a
passive number over days, which is the only way to measure a once-every-few-hours event at all, and
the answer to the collapse rate `notes/multimodal-input.md` says is owed.

---

## What I need decided before the box pass

1. **The P1 number.** 8,192 is in the launcher; it is a judgement about the longest legitimate request,
   and it clamps everyone, including clients that ask for more. Box test (c) is what confirms or drops it.
2. **Whether P2 may run in the scheduler path.** It is the only way to get this box's own recover
   curve; if the answer is no, P3/P5 thresholds stay borrowed from §7's corpus and labelled as such.
3. **Whether a plugin-side default is acceptable at all** (§4.1) — it makes this stack differ from
   stock vLLM, which is exactly what `tools/recipe-check.py` exists to make visible.
4. **The P4 number**, and whether to accept "quality after forced end-of-thinking is untested" as a
   first experiment.

## Sources for the two corrections

* `…/v0.32.0/vllm/config/model.py:1869-1887` — `available_params` carries `max_new_tokens` and
  renames it to `max_tokens` (P1)
* `…/v0.32.0/vllm/entrypoints/serve/utils/api_utils.py:169-204` — `get_max_tokens` folds
  `override_max_tokens` in as a `min()`, i.e. a clamp, not a default (P1)
* `…/v0.32.0/vllm/entrypoints/openai/completion/serving.py:80-83,157-162` and
  `…/openai/chat_completion/serving.py:175-177,343-350` — both endpoints build and apply it (P1)
* `…/v0.32.0/vllm/entrypoints/openai/chat_completion/protocol.py:265,:780` — `thinking_token_budget`
  on the chat request (P4)
