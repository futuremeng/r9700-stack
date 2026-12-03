# Degenerate repetition: what other engines do, and what this stack already has

Spark: a request that starts emitting `in e758 in intractable in → in gate in ?? if pmin_sub gate:
… in in in in in in in …` and keeps going until the token budget burns out with
`finish_reason=length`. Question asked: does this stack defend against it?

**Short answer: no — and it does not have to be built.** Stock vLLM 0.32 (this repo's pin) already
ships a per-request loop guard that aborts, and it is switched off because its default is `None`.
Everything else found below is either a penalty that reshapes the junk, or a guard that does not
exist. Sources at the end; every claim is either read from source or labelled as reported/inferred.

**Status (2026-12-03).** One defense is now in the tree, and none of it has run on the box. Proposals
**P1** — a launch-time cap on what one request may commit — is implemented in `serve/native-flashnext.sh`, with
`tools/recipe-check.py` and the Monitor's restart hint carrying the knob so a test value cannot survive a revert or
a click. P2–P7 are not implemented. §1 is the current state; `notes/repetition-loop-proposals.md` is what is still
owed and what has to be measured before any of it is tuned.

---

## 1. What this stack does today

| Place | Defense |
|---|---|
| `serve/native-flashnext.sh` | **a cap on what one request may commit**: `MAX_NEW_TOKENS` (default 8,192) → `--override-generation-config '{"max_new_tokens": 8192}'`, which vLLM folds into `get_max_tokens` as a `min()`. Landed as proposals **P1**; it caps the request that sends no `max_tokens` and the one that asks for 200k alike, and it has **not been measured on this box**. No penalty of any kind, no loop detector, no abort. |
| `serve/serve.sh` | none — no `--override-generation-config`, no penalty of any kind (the clamp lives in the native launcher only, the one this box runs) |
| `serve/baseline-tcclaviger/serve-flashnext-gptq.sh:52` | `"presence_penalty": 1` — the fork baseline only, not the shipped path |
| `serve/gateway.py` | deliberately a byte pipe; it never reads a body, so it cannot see output tokens |
| `r9700_vllm/` | no scheduler wrap, no logits processor, no loop detector (`grep` for `check_stop`, `degen`, `repetition` finds nothing) |
| the serve path end to end | **no SAMPLING parameter is set server-side** — no temperature, seed or penalty, no `--generation-config`; those come from whatever the client sends (§6 for what that means for recovery). The one exception is the committed-token clamp in the first row, which is not a sampler setting but a ceiling on `max_tokens`, and which cannot tell a loop from a long honest answer |
| `bench/mm_ocr_ab.py:170` (`collapsed()`), `bench/mm_preproc_ab.py:57` | **measurement**, not defense: offline collapse counting for a bench table |

`notes/tcclaviger-dev-flags.txt:227-237` documents the fork's two features (`--dry-*`,
`--degen-max-period/-min-repeats/-min-span`), and `notes/tcclaviger-fork-analysis.md:451-459`
settled their fate in the port: **"Skip entirely: DRY"**, with degen-loop stop listed as still to
be ported via a `scheduler.check_stop` wrap. It never was. So the fork's defenses are not here.

## 2. The thing we already own: upstream `repetition_detection`

Read directly from the 0.32 sources.

`vllm/sampling_params.py` (docs build dated 2026-10-17 for `v0.32.0`):

```python
@dataclass
class RepetitionDetectionParams:
    max_pattern_size: int = 0   # 0 disables
    min_pattern_size: int = 0   # 0 -> 1; must be <= max_pattern_size
    min_count: int = 0          # must be >= 2 when max_pattern_size > 0

class SamplingParams(...):
    repetition_detection: RepetitionDetectionParams | None = None
    """Parameters for detecting repetitive N-gram patterns in output tokens.
    If such repetition is detected, generation will be ended early. LLMs can
    sometimes generate repetitive, unhelpful token patterns, stopping only
    when they hit the maximum output length (e.g. 'abcdabcdabcd...' or
    '\emoji \emoji \emoji ...'). This feature can detect such behavior and
    terminate early, saving time and tokens."""
```

That docstring is this repo's complaint, written by someone else.

`vllm/v1/core/sched/utils.py@v0.32.0` — the check sits at the tail of `check_stop`, after
EOS / stop-ids / length, and after the `min_tokens` gate:

```python
if request.num_output_tokens < sampling_params.min_tokens:
    return False

repetition_detection = sampling_params.repetition_detection
if repetition_detection is not None and (
    check_sequence_repetition(request.output_token_ids, repetition_detection)
):
    request.status = RequestStatus.FINISHED_REPETITION
    request.stop_reason = "repetition_detected"
    return True
```

(The upstream comment above that gate says the *order* of the checks matters for `min_tokens`, and
points at PRs #47489, #49521, #51299 — relevant if anyone ever moves this check.)

Semantics that matter for choosing thresholds, from `check_sequence_repetition` /
`_has_repeating_pattern` in that same file:

* it walks `pattern_len` from `min_pattern_size` to `max_pattern_size`, and for each one demands
  the tail be **exactly periodic** — every one of the `min_count` copies must match token for
  token;
* it returns `False` as soon as `pattern_len * min_count > len(output_token_ids)`, so the cost is
  bounded by `max_pattern_size * min_count` tokens of tail, not by the whole output;
* one call per finished-token batch, host-side, in the scheduler.

Two properties to hold in mind:

1. **Off by default.** There is no server-side default in 0.32 — open PR #51036 proposes one.
   So either the client sends it, the gateway injects it, or this repo sets the default.
2. **Exact periodicity.** The messy mid-collapse line in the example (`in e758 in intractable in →
   in gate in ??`) will not fire it; the pure `in in in in…` tail will, at `pattern_len == 1`.
   This is a budget-burning stop, not a rescue of the answer.

It is not rejected under speculative decoding (only `trace_decode_token_ids` conflicts with it),
so it is usable with `MTP=2` running — unlike the logits-processor route, see §4.

### 2.1 The request surface already accepts it, and what the abort looks like

Read from `v0.32.0`, so the first question in §5 is no longer a guess:

* `entrypoints/openai/chat_completion/protocol.py:519` declares
  `repetition_detection: RepetitionDetectionParams | None` on the **chat** request and `:784` passes
  it into `to_sampling_params`;
* `entrypoints/openai/completion/protocol.py` does the same for `/v1/completions` (field with the
  docstring above, `repetition_detection=self.repetition_detection` in `to_sampling_params`).

So the field is accepted per-request on both endpoints, body-level, as a nested object:

```json
{"repetition_detection": {"max_pattern_size": 8, "min_pattern_size": 1, "min_count": 4}}
```

What comes back when it fires: `v1/request.py:411` maps
`RequestStatus.FINISHED_REPETITION → FinishReason.REPETITION`, and
`vllm/v1/engine/__init__.py:36` is `FINISH_REASON_STRINGS = ("stop", "length", "abort", "error", "repetition")`,
so the OpenAI response carries `finish_reason: "repetition"` with `stop_reason: "repetition_detected"`.
That is a countable signal — a collapse *rate* can be scraped off the response without any text
heuristic, which is the thing `notes/multimodal-input.md` reports as owed. It is also countable
**without any client cooperation**: `v1/metrics/loggers.py:807-818` registers
`vllm:request_success` with a `finished_reason` label, one series per `FinishReason`, labelled with
`str(reason)` — and `FinishReason.__str__` is `FINISH_REASON_STRINGS[value]` (§2.1), so the series is
`vllm:request_success_total{finished_reason="repetition"}`. `serve/gateway.py` already GETs the whole
`/metrics` once per `GATE_METRICS_S` (12 ms, 68 KB, in a coroutine off the request path), so that
counter is *already in the bytes the door fetches*; only the parsing is missing. See §6.

### 2.2 Two things that cannot arm it (both now settled from source, not guessed)

1. **`--override-generation-config` cannot carry it.** `config/model.py:1869-1877`
   (`get_diff_sampling_param`) filters the server default through an explicit whitelist —
   `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `temperature`, `top_k`, `top_p`,
   `min_p`, `max_new_tokens` — and `repetition_detection` is not in it. A
   `--override-generation-config '{"repetition_detection": …}'` is dropped in silence. This closes
   the launch-flag option: on 0.32 the guard is armable **only** per-request.

   That last sentence is about *this* field only. The same whitelist **does** carry `max_new_tokens`
   and renames it to `max_tokens`, which the serving layer turns into `override_max_tokens` and folds
   into `get_max_tokens` as a hard `min()` — so a launch flag *can* cap what a request commits, on
   both endpoints, without reading a body. That is P1 in `notes/repetition-loop-proposals.md`, and it
   is the cheapest item on that list.
2. **Unknown knobs are swallowed, not rejected.** `OpenAIBaseModel` is
   `model_config = ConfigDict(extra="allow")` (`entrypoints/serve/engine/protocol.py:37-39`). So a
   body containing a parameter 0.32 does not implement returns **200 and does nothing** — no 4xx.
   This retroactively voids the `no_repeat_ngram_size` half of
   `notes/multimodal-input.md:641-642` / `CHANGELOG.md` (`MM_TP_MODE=data` section): if those runs
   went through this stack's OpenAI endpoint, the knob was ignored rather than measured.
   `repetition_penalty` is a real 0.32 field and stays refuted on its own evidence.

## 3. What the other engines actually do

Everything below was read from source. "Aborts" means the request ends; "penalizes" means the
model keeps generating with different logits.

| Engine | Mechanism | Default | Action |
|---|---|---|---|
| **vLLM 0.32** | `repetition_detection` (§2) | off (`None`) | **aborts**, `finish_reason="repetition"` |
| vLLM | `repetition_penalty` (1.0), `presence_/frequency_penalty` (0.0) — all live in V1 via `v1/sample/ops/penalties.py` | neutral | penalizes |
| vLLM | `no_repeat_ngram_size` | **not a field in 0.32** (V0-era; no V1 implementation found), and `extra="allow"` means a body that sends it is silently ignored (§2.2) | — |
| **llama.cpp** | DRY: `dry_multiplier` 0.0, `dry_base` 1.75, `dry_allowed_length` 2, `dry_penalty_last_n` 64, breakers `{"\n", ":", "\"", "*"}` | off | penalizes |
| llama.cpp | `penalty_repeat` 1.0, `penalty_last_n` 64, `penalty_freq/present` 0.0 (chain: PENALTIES → DRY → … → TEMPERATURE) | neutral | penalizes |
| llama.cpp | loop detector that aborts | **none** — not in the sampler chain, not in `speculative.cpp`, not in `tools/server/` | — |
| llama.cpp | `reasoning-budget.cpp`: on budget exhaustion, force-emit the end-of-thinking token | opt-in | aborts a *channel*, pattern is reusable |
| HF transformers | `RepetitionPenaltyLogitsProcessor` (sign-aware multiplicative), `NoRepeatNGramLogitsProcessor` (−inf ban), `Frequency/PresencePenalty…` (removed on main), XTC (never merged), ContrastiveSearch (removed) | `repetition_penalty=1.0`, `no_repeat_ngram_size=0` | penalizes / bans |
| HF transformers | loop abort = you write a `StoppingCriteria.__call__` returning `is_done` | nothing built in | user code |
| TGI | `repetition_penalty` 1.0, `frequency/presence_penalty` 0.0 (range −2..2), stop strings; old router watchdog is gone | neutral | penalizes |
| Ollama | `repeat_penalty` 1.0, `repeat_last_n` 64, `num_predict -1`; `mirostat*` and `penalize_newline` are in `deprecatedParameters` and ignored | neutral now (1.1 is historical) | penalizes |
| mlx-lm | `make_repetition_penalty(penalty, context_size=20)` — windowed, so it penalizes only the recent loop | API default 1.0 | penalizes |
| ExLlamaV2 | `token_repetition_penalty: **1.025**`, DRY off (`dry_multiplier 0.0`, base 1.75, allowed 2) | **non-neutral** | penalizes |
| SGLang | frequency/presence (0.0) and repetition (1.0) penalties as on-device count tables, host-sync-free for the overlap scheduler + CUDA graphs; `NGRAM`/`DFLASH`/`DSPARK` drafting; `req.py` rewrites an out-of-range/NaN accepted token to EOS and finishes | neutral | penalizes; aborts only bad *tokens* |
| TensorRT-LLM | penalties + `-inf` bans incl. `no_repeat_ngram_size`; but under spec decode `enable_penalty` **defaults False and penalty users are rejected at admission**, and bans lag the host history | neutral | penalizes / bans |
| LMDeploy | penalties, `stop`, `bad_words`, `max_new_tokens` clamped to `max_session_len`; no watchdog anywhere | neutral | penalizes |
| radiance | `patch_mtp_loopbreak.py` + confidence-gated draft depth (`RADIANCE_DRAFT_TAU` code default **0.28**, docstring says 0.35; schedule `1:8,2:7,4:6,8:5,16:4`) | on | aborts **draft depth**, never the request |

Two things this survey settles:

* **Nobody else aborts on a loop.** The only per-request loop-abort mechanisms found anywhere were
  upstream vLLM's `repetition_detection` and this fork's `check_degeneration`. Everything else is a
  penalty, and our own measurement agrees with why — though read `notes/multimodal-input.md:641-642`
  as *one* experiment, not two: only the `repetition_penalty` arm was ever live (§2.2).
* **`duplicate_suppression` in llama.cpp does not exist** — zero hits in the sampler, `common/`, or
  the server. If it shows up in a future plan as "what llama.cpp does", it is folklore.

## 4. Hook points, ranked by how much they cost us

1. **Set `repetition_detection`** — free, upstream, per-request, and per §2.2 *only* per-request.
   The choices are: client sends it; the gateway injects it into the body (which breaks the
   byte-pipe property `serve/gateway.py:720-730` is built around and is exactly the 2-3 ms the door
   refuses to pay); or this repo's plugin defaults it. For the third there is already a working
   precedent **in this repo**: `r9700_vllm/compat/mm_last_turn.py:355-404` finds the chat serving
   class in `vllm.entrypoints.openai.chat_completion.serving`, wraps `render_chat_request`, mutates
   the request object before handing it to the original, is env-gated (`R9K_MM_LAST_TURN`, default
   on; `_disabled("mm_last_turn")` at `r9700_vllm/__init__.py:76-80`), and calls
   `gate.check("mm_last_turn")` (`compat/gate.py:54-60`), which warns when the running vLLM commit is
   outside the tested set. Defaulting
   `request.repetition_detection` when it is `None` is the same shape, in the front-end process,
   chat-only. The engine-process variant (set the field where `check_stop` will read
   `request.sampling_params`) would also cover `/v1/completions`. Either is a decision to make, not
   a fact to assume, and either makes this stack differ from stock vLLM — which is what
   `tools/recipe-check.py` exists to make visible.
2. **Wrap `check_stop`** for the fuzzy case — the fork's design, and the only way to catch
   non-periodic collapse. One trap: `v1/core/sched/scheduler.py` does
   `from vllm.v1.core.sched.utils import check_stop` at import (reported: line 55, call site line
   2506), so patching `…sched.utils.check_stop` changes nothing; the wrapper must be installed as
   `vllm.v1.core.sched.scheduler.check_stop`. This runs on the scheduler's critical path — upstream
   PR #46700 is about capping this window for exactly that reason.
3. **DRY as a logits processor** — the right *mechanism* for this symptom (it penalizes extending a
   token-id suffix match by `mult * 1.75**(len - allowed)`, so `in in in…` escalates instead of
   continuing), but in 0.32 custom logits processors are rejected when speculative decoding is on
   (reported: `STR_SPEC_DEC_REJECTS_LOGITSPROCS` in `v1/sample/logits_processor/__init__.py`), and
   we run `MTP=2`. Verified separately: `min_p` and `logit_bias` are refused with spec decode by
   `SamplingParams._validate_spec_decode`. So this route costs the drafter.
4. **Bound the burn** — `serve/gateway.py:441-445` already states the real fix is a limit on what a
   request may *commit*; the incident at `serve/gateway.py:136-140` was four requests with no
   `max_tokens`, each committing ~261k tokens and each running ~1 h. Independent of any detector.
5. **Confidence-gated MTP depth** — a middle point between `MTP=2` and `MTP=0`, which the acceptance
   rate (~54%, §CHANGELOG) makes a cheap experiment. Not a loop defense; it shrinks one suspected
   cause.

## 5. What is still owed on the box

The proposals, their order, and their per-item box tests live in
`notes/repetition-loop-proposals.md`; the list below is what this file could not settle from source.

Settled from source since the first pass, so these are no longer open: the field is accepted on both
endpoints (§2.1), the launch flag cannot set it (§2.2), and an unimplemented knob returns 200 while
being ignored (§2.2). What is left:

1. **Round-trip check, not a capability check.** POST
   `{"repetition_detection": {"max_pattern_size": 8, "min_pattern_size": 1, "min_count": 4}}` with a
   deliberately looping completion and confirm the response actually reads
   `finish_reason: "repetition"` / `stop_reason: "repetition_detected"`. Source says it will
   (§2.1); this is to catch a pydantic-version or fork difference, not to discover support.
2. **Confirm the void, and repair the record.** POST `no_repeat_ngram_size: 3` and expect **200 with
   no effect** (§2.2 predicts this). If it does, add a bracket to
   `notes/multimodal-input.md:641-642` and to the `MM_TP_MODE=data` CHANGELOG entry saying that arm
   was ignored by 0.32 — as written today, both read as two refuted knobs.
3. Does the collapse in the Spark above reproduce with `repetition_detection` armed but `MTP=2` on?
   If the abort fires at ~200 tokens instead of 2,500 with empty `content`, that alone converts a
   hung request into a fast, visible one — and gives a collapse *rate* to count, which
   `notes/multimodal-input.md` says is still owed (§6 says how to count it at one incident per few
   hours, which is not by benching).
4. Where should the default live (§4.1)? Gateway injection costs the door's central property; a
   plugin-side default makes the stack behave differently from stock vLLM, which is the kind of
   difference `tools/recipe-check.py` exists to make visible. Note the detector only catches the
   strictly periodic tail (§2), so whichever way this goes, it is a budget stop and not a fix.

## 6. What the reported envelope changes

Reported 2026-12-03: this collapse shows up on **short** jobs — OCR data being tidied — at roughly
**one incident every few hours**. Both halves of that change the design, and in opposite directions.

**Rarity makes it worth arming and makes it unmeasurable by benching.** One incident per few hours is
frequent enough to be a real cost — the 2026-11-16 incident in `serve/gateway.py:136-140` shows what
one unbounded request does (~261k tokens committed, 3,196–4,214 s each, four of them pegging a
902,153-token pool) — and rare enough that no afternoon of benching will produce a rate. So do not go
looking for the rate with an active bench; arm the guard and read
`vllm:request_success_total{finished_reason="repetition"}` over days (§2.1), which is a passive
counter and needs no text heuristic. At this frequency a false positive is also the more expensive
error: a guard that truncates one correct tidied answer a day is worse than the hang it prevented,
because the hang is loud and the truncation is not.

**Short structured output is where the detector can bite a correct answer.** Two properties of
`_has_repeating_pattern` decide this (§2): it inspects only the **tail**, so a legitimate
`|---|---|---|` in the *middle* of a markdown table is safe, and `min_tokens` is a *floor* that
suppresses detection below it — so for short jobs `min_tokens` must stay `0`, and the whole safety
margin has to come from `min_count`. What a tidying job can legitimately *end* on: a table rule line,
form blanks (`____`), a run of trailing newlines, repeated CJK characters that were in the source.
`min_count: 4` is inside reach of those; `min_count: 8` and up is not. That part holds — but §7
measured 104 real loops and found `min_count` is **not** where the real trade is: the far more common
false positive is a loop that was about to heal itself. Start at `max_pattern_size` 8,
`min_pattern_size` 1, `min_count` 8 as a floor against the structured-output cases above, and read
§7 before treating that as the defense.

**A retry only helps if it perturbs.** The OCR paths run greedy — `bench/mm_ocr_ab.py:152` and
`bench/mm_preproc_ab.py:88` both send `temperature: 0`. A greedy retry of the same prompt re-enters
the same attractor, so pairing the abort with a same-params retry buys a second failure, faster.
The recovery is a retry at `temperature` > 0 or a different `seed` (`bench/soak.py:25` already uses
0.7), and this is inference from the detector's semantics plus the bench parameters, not something
measured here.

**The cap does most of the work anyway.** For this task the honest ceiling is small: the OCR bench
caps at 800 tokens (`bench/mm_ocr_ab.py:147`) and the picture-reader comparison in
`serve/native-flashnext.sh:385-389` measures CER at 300- and 1,024-token caps. A server-side default
`max_tokens` in the low thousands bounds one incident to seconds instead of an hour, is independent
of any detector, and is what `serve/gateway.py:441-445` already names as the real fix. With both
armed, the detector fires first (~tens of tokens) and the cap is only the floor under a detector miss.

## 7. The 104 loops that are actually on this machine

The user's reports ("short data, OCR tidying, once every few hours", "一般是 `in` 或 `in e69` 或
`in R22`") are checkable: the Zed history of the `narrative-operator-MinerU-Popo` workspace contains
the incidents. This is observational evidence from real turns, not a controlled experiment, and it
changes what the defense should be.

**Method (reproducible).** Zed stores threads as zstd blobs in
`~/Library/Application Support/Zed/threads/threads.db`; `select data from threads where folder_paths
like '%narrative-operator-MinerU-Popo%'` returns 27 threads (2026-11-14 … 2026-12-02), 166 MB after
`zstd -d`. A loop = ≥ 20 standalone `in` tokens each within 45 chars of the next, searched inside
each message block separately. "Standalone" matters: `in-slice`, `in-volume`, `in-sequence` are
vocabulary words of this task, and matching them as `in` inflates every count.

**Corpus.** Model is LiteLLM `Qwen3.8` in 26 threads and `qwen3.8-flash-next-iq3_s` in one (418
thinking turns, no loop — too small to mean anything). `thinking_enabled` is true in all 27. The
LiteLLM endpoint is not recorded in the thread data, so **these turns are not known to have been
served by this box**; what they establish is the shape of this model family's failure, not this
deployment's rate.

**Where it happens.** 104 loops, and **all 104 are in the Agent `Thinking` blocks** — the one loop
found anywhere else was in a `User` block, which is the pasted example in this very question. 49 of
~9,800 thinking turns contained at least one loop (**0.5 %**), burning **452,027 words** in total.
Per loop: p50 = 443 words, p90 = 14,828, max = 63,815 (words, measured on whitespace; tokens are
probably somewhat higher — inferred, not measured).

**The shape.** The backbone is always the single token `in`, at period 1 or 2. In the period-2 case
the other slot is a *constant* identifier from the task being reasoned about — `e69`, `e758`, `e244`,
`p378`, `p1114`, `R21`, `R22`, `R26-A`, `R35-A` — and **no run showed the identifiers incrementing**.
The run usually starts as drift (words dropped and re-inserted from a fixed phrase) and settles into
pure period-1:

```
in tie group in tie in tie in tie in tie in tie …            (f5f9f2f0 msg#107, 63,815 words)
in R21: R21: R21-only's R21 in R21-only's R21: R21: R21-only …  (a6df7dfb msg#148, 5,976 words)
in their containing in-sequence in children in in-sequence in in in in — but they're in …  (0fb3d1ac msg#159)
```

**What predicts death is length, not periodicity.** "Died" here means the loop ran to the end of the
thinking block; "recovered" means ordinary text resumed inside the same block.

| loop length (words) | n | died | % died |
|---|---|---|---|
| 0–300 | 44 | 2 | 5 % |
| 300–1,000 | 25 | 3 | 12 % |
| 1,000–3,000 | 13 | 5 | 38 % |
| 3,000–10,000 | 4 | 4 | 100 % |
| 10,000–40,000 | 17 | 15 | 88 % |
| 40,000+ | 1 | 1 | 100 % |

Most loops self-heal. A loop under 300 words is 95 % survivable; past ~3,000 it is a coin flip gone
bad, and past 10,000 it is lost. So the decision the defense has to make is *how long to be patient*,
which is a quantity upstream's detector does not have.

**And this is where §6's advice was wrong.** Raising `min_count` — which §6 recommended as the safety
knob, at 8–12 — barely changes anything, because a long pure-`in` streak is common to both doomed and
surviving loops:

| `min_count` (period 1) | loops it aborts | doomed caught | recoverable ones killed |
|---|---|---|---|
| 4 | 51 | 19 / 30 | 32 / 74 |
| 8 | 49 | 19 / 30 | 30 / 74 |
| 16 | 48 | 19 / 30 | 29 / 74 |
| 64 | 45 | 19 / 30 | 26 / 74 |
| 128 | 45 | 19 / 30 | 26 / 74 |

Recall is flat at 63 % for every threshold from 4 to 128: the tail-periodicity test is **blind to the
only variable that matters here**. At `min_count` 64 it catches 60 % of the burned words
(270,639 of 452,027), aborts 26 turns that would have answered on their own, and never fires at all
on 11 doomed loops holding 173,437 words — 38 % of the total waste. So `repetition_detection` is a
partial blunt instrument: worth having, not a defense. Its own false-positive mode is far more
common than the structured-output truncation §6 worried about.

**The workload split confirms the report.** Loop rate by what the turn was doing:

| task family | thinking turns | loops | per 1,000 turns |
|---|---|---|---|
| progress reporting / 汇报 / summarize (short answers) | 4,193 | 81 | **19.3** |
| ToC / rule-engine analysis (id-dense) | 4,942 | 23 | 4.7 |
| everything else | 657 | 0 | 0.0 |

**What follows.** Two levers match this data, and neither is the one §4 ranked first:

1. **Patience by span, not by period** — abort only once the loop has run ~3,000 tokens, where death
   is already ~100 %. That is exactly the fork's `--degen-min-span` shape
   (`notes/tcclaviger-dev-flags.txt:227-237`), i.e. the §4.2 `check_stop` wrap, and it is the only
   mechanism here that implements it. The 30 doomed loops cost 396,955 words between them; the 74
   survivors cost 55,072. Stopping at 3,000 costs almost nothing in survivable cases and takes most
   of the doomed cost away.
2. **Cap the thinking channel, do not kill the request** — since 100 % of the loops are thinking
   tokens and the answer comes after them, forcing the end of thinking preserves the answer that
   aborting destroys. 0.32 already carries the knob on both endpoints: `thinking_token_budget` on
   the chat request (`entrypoints/openai/chat_completion/protocol.py:265`, passed at `:780`) and on
   the completion request, described as "Maximum number of tokens allowed for thinking operations
   (reasoning models)". This is the `reasoning-budget.cpp` pattern §3 already called worth stealing,
   and on this corpus it is the right one. Whether the truncated thinking still yields a good answer
   is **untested**.

## Sources

* `raw.githubusercontent.com/vllm-project/vllm/v0.32.0/vllm/v1/core/sched/utils.py` — `check_stop`,
  `check_sequence_repetition`, `_has_repeating_pattern` (read in full this session)
* `…/v0.32.0/vllm/entrypoints/openai/chat_completion/protocol.py:519,:784` and
  `…/entrypoints/openai/completion/protocol.py` — `repetition_detection` as a request-body field,
  and its pass-through into `to_sampling_params` (§2.1)
* `…/v0.32.0/vllm/entrypoints/serve/engine/protocol.py:37-39` — `OpenAIBaseModel`, `extra="allow"`
  (§2.2: unknown knobs are accepted and ignored)
* `…/v0.32.0/vllm/config/model.py:1847-1902` — `get_diff_sampling_param` and its `available_params`
  whitelist (§2.2: `--override-generation-config` cannot carry the guard)
* `…/v0.32.0/vllm/v1/request.py:370-411` and `…/vllm/v1/engine/__init__.py:36,48-70` —
  `RequestStatus.FINISHED_REPETITION → FinishReason.REPETITION → "repetition"` (§2.1)
* `…/v0.32.0/vllm/v1/metrics/loggers.py:807-818` — `vllm:request_success`, labelled by
  `finished_reason` over every `FinishReason`, value `str(reason)` (§2.1: the rate is already in the
  `/metrics` body the gateway polls)
* In-repo: `r9700_vllm/compat/mm_last_turn.py:355-404`, `r9700_vllm/compat/gate.py:54-60`,
  `r9700_vllm/__init__.py:76-80` — the existing front-end request wrap that §4.1 option 3 would
  follow
* `…/v0.32.0/vllm/entrypoints/openai/chat_completion/protocol.py:265,:780` —
  `thinking_token_budget` on the chat request (§7's second lever)
* `…/v0.32.0/vllm/config/model.py:1869-1887`,
  `…/vllm/entrypoints/serve/utils/api_utils.py:169-204`,
  `…/vllm/entrypoints/openai/completion/serving.py:80-83,157-162` and
  `…/openai/chat_completion/serving.py:175-177,343-350` — `--override-generation-config
  '{"max_new_tokens": N}'` reaches `get_max_tokens` as a clamp on both endpoints (§2.2's correction,
  proposals P1)
* `~/Library/Application Support/Zed/threads/threads.db` — 27 zstd thread blobs of the
  `narrative-operator-MinerU-Popo` workspace, read this session; source of every number in §7
  (method and its two caveats are in §7)
* `docs.vllm.ai/en/v0.32.0/api/vllm/sampling_params.html` — `RepetitionDetectionParams`,
  `SamplingParams` fields and defaults, `_validate_spec_decode`, `_validate_trace_replay`
* vllm-project/vllm PRs #35451 (the feature), #46700 (window cost), #51036 (server-side default),
  #40099, #52677 — reported by a research pass, not re-read line by line
* `raw.githubusercontent.com/ggml-org/llama.cpp/master/`: `src/llama-sampler.cpp`
  (`llama_sampler_dry_apply:3367`, `llama_sampler_penalties_apply:2923`), `common/common.h`
  (sampler chain), `common/sampling.{h,cpp}`, `common/arg.cpp`, `common/speculative.cpp`,
  `common/ngram-cache.{h,cpp}`, `common/reasoning-budget.cpp`, `tools/server/server-task.cpp`
* `…/huggingface/transformers/main/src/transformers/generation/{logits_process.py,stopping_criteria.py,configuration_utils.py}`
* `…/huggingface/text-generation-inference` (`router/src/validation.rs`, backend queues),
  `…/ollama/ollama` (`api/types.go`, `parser/parser.go`, `llm/llama_server.go`),
  `…/ml-explore/mlx-lm/main/mlx_lm/{sample_utils.py,generate.py}`,
  ExLlamaV2 0.3.2 / ExLlamaV3 1.6.9 wheels from PyPI
* `…/sgl-project/sglang` (`srt/sampling/sampling_params.py`, `srt/sampling/penalties.py`,
  `managers/req.py:1317-1330`, `arg_groups/fields/spec.py`),
  `…/NVIDIA/TensorRT-LLM` (`tensorrt_llm/sampling_params.py`, `_torch/pyexecutor/sampler/`),
  `…/InternLM/lmdeploy` (`sampling_params.py`, `pytorch/engine/engine.py:478-490`),
  `…/GGZ14/vllm-mxfp4` (`radiance_draft*.py`, `patch_mtp_loopbreak.py`, `radiance_verifyhead.py`)
* In-repo: `notes/tcclaviger-dev-flags.txt:227-237`, `notes/tcclaviger-fork-analysis.md:85-89,451-459`,
  `notes/multimodal-input.md:542-549,641-642`, `serve/gateway.py:136-140,441-445,720-730`,
  `bench/mm_ocr_ab.py:170`, `bench/mm_preproc_ab.py:57`
