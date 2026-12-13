#!/usr/bin/env python3
"""Build a Monitor fixture: today's live status plus yesterday's finished rows, for the render harness.

    ~/venv-r9700/bin/python tools/monitor-fixture.py [JOURNAL] [BASE] [OUT] [--rows N] [--wedged] [--gate-observe]
                                                                                                    [--gate-hold]
                                                                                                    [--alert]

`--gate-observe` (and the fallback when no gateway answers) replaces whatever the live gateway reported with the
SHIPPED gate's payload shape: GATE_POLICY=observe, harm signal on, `arrived_shut` split by declared size class, and
the door's duty cycle (`shut`: fraction of the ring, the current unbroken span, the longest one). `--gate-hold`
gives the shape of an armed door (`held_now`, `expired`, `small_passed`, `held_over`); `--gate-v2` is its old name.

`--alert` adds the standing hardware alert (the claim setup.py raises into .r9700-state/ALERT.json), so the
fault card's alert branch can be rendered offline.

`--no-lengths` deletes the context-size block, which is what a sidecar older than the card sends. The card has
to be provably HIDDEN rather than filled with zeros in that case, and the only way to keep that covered is to
render a payload that lacks the block.

`--sizes` replaces the newest-N rows with a sample that COVERS the context bands: per band, the row with the
largest uncached context in it. The newest rows on this box are 24-token data-processing pings, so a fixture
built from them fills one band and leaves the card's whole reason to exist (the tail: 64k, 128k, the one request
that used the entire window) unchecked. The rows stay real rows from the journal, and the list goes back to
newest-first like the page's own.

`--wedged` replaces the watchdog fields with the branch a healthy box never shows: a wedged launch (ranks still
holding the GPUs while /health is silent) and several fault lines across fewer events on one card. Keep it in the
pair of runs -- from 2026-11-15 the live serve DOES carry these reads, so a harness that only ever renders a
healthy payload stops covering the copy that exists for the unhealthy one.

Why this exists. `tests/render-monitor.mjs` renders the page against a live serve, so the request rows it
prints are whatever happens to be in the serve's memory at the moment -- and the interesting rows (a 160k
prompt that got preempted, a request that shared the engine with six others) are gone a minute later. The
journal keeps them, so a fixture of `status from the live box + rows from the journal` lets the row layout be
checked offline, against real values, without sending anything to a busy serve.

The rows go through the same `shared_decode` the Monitor applies, so the fixture exercises the derived field
rather than stubbing it.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "serve"))
from webui import LEN_BANDS, Journal, _band, length_stats, shared_decode      # noqa: E402


def main(argv):
    journal = Path(argv[0]) if argv else Path.home() / "logs/requests-8080.jsonl"
    base = (argv[1] if len(argv) > 1 else "http://127.0.0.1:8080").rstrip("/")
    out = Path(argv[2] if len(argv) > 2 else "/tmp/monitor-fixture.json")
    rows = 8
    if "--rows" in argv:
        rows = int(argv[argv.index("--rows") + 1])
    # Compute the derived field over a WIDE window and then trim. `shared_decode` counts the requests in
    # flight during each row's decode span, so handing it six rows would report x1 for a request that really
    # shared the engine with five -- the same mistake the page's own tooltip warns about, made by the fixture.
    wide = Journal(journal, keep=max(rows * 12, 240)).replay()
    for r, n in zip(wide, shared_decode(wide)):
        r["shared_decode"] = n
    keep = wide[:rows]
    if "--sizes" in argv:
        def _cold(r):
            u = r.get("usage") or {}
            return u.get("prompt_tokens", 0) - ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        picked, seen = [], set()
        for b in range(len(LEN_BANDS) + 1):
            cand = [r for r in wide if _band(((r.get("usage") or {}).get("prompt_tokens") or -1)) == b]
            if not cand:
                continue
            best = max(cand, key=_cold)
            if best.get("seq") not in seen:
                seen.add(best.get("seq"))
                picked.append(best)
        if picked:
            keep = sorted(picked, key=lambda r: -(r.get("started_at") or 0))
    try:
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as f:
            status = json.load(f)
        src = base
    except OSError as e:                                   # the box may be down -- which is when these rows matter
        status = {"mode": "fixture", "at": time.time(), "live": {}, "rate": {}, "since": {}, "gpus": [],
                  "gpus_history": [], "pcie": [], "pcie_history": [], "pcie_events": [], "journal": None,
                  "note": "fixture: no live serve was answering, so the status side of this render is empty"}
        src = f"no live serve ({type(e).__name__})"
    # The CPU sidecars the gateway aggregates (GET /api/sidecars). The fixture has to carry them: the render
    # harness reads the slot list out of monitor.html and fails any slot the page never writes, so a card that
    # only exists when a gateway is answering would fail the fixture render -- and a card that quietly never
    # renders is exactly the silent rot these checks exist to catch. Numbers from the live box, 2026-11-15:
    # the embedder at -t 15 (one more thread than that range has online cpus costs ~33% of its throughput),
    # Committed_AS 85.3 of 93.8 GiB with all three serves up.
    try:
        with urllib.request.urlopen(f"{base}/api/sidecars", timeout=5) as f:
            sidecars = json.load(f)
    except OSError:
        sidecars = {"sidecars": [
            {"name": "/v1/embeddings", "health": 200, "rates": {"rate": 1112.4, "busy": 0.0, "deferred": 0.0},
             "serve": {"threads": "15", "ctx": "8192", "batch": "512"},
             "host": {"committed_as_kb": 89397784, "embed_rss_kb": 1618092}},
            {"name": "/v1/rerank", "health": 200, "rates": {"rate": 1014.0, "busy": 1.0, "deferred": 0.0},
             "serve": {"threads": "16", "ctx": "4096", "batch": "512"},
             "host": {"committed_as_kb": 89397784, "embed_rss_kb": 1171012}}], "at": time.time()}
    # The gateway's admission gate (GET /api/gate), for the same reason the sidecars are here: the render
    # harness fails any slot in monitor.html the page never writes, so a card that only exists while a gateway
    # is answering would fail the offline render. The fallback is deliberately the branch the shipped box shows:
    # GATE_POLICY=observe, harm signal ON (a preemption counter that moved, with the pool clause as the second
    # reason), and the counters reporting what the door would have done rather than what it did -- arrived_shut
    # split by declared size class. Numbers of the shape this box produced at 0.86 of a 902,153-token pool on
    # 2026-11-16, including the duty cycle (0.71 of the ring, a 339 s unbroken span) that is now printed because
    # 900 strip dots could not say "effectively permanently shut". `--gate-hold` (--gate-v2 is its old name) swaps
    # in the HOLDING shape: held/held_now/released/expired/small_passed/held_over, the two escapes and the ceiling
    # the armed door runs on. Both shapes are rendered, because the page's words follow the payload and a fixture
    # that only ever shows one stops covering the copy that exists for the other.
    try:
        with urllib.request.urlopen(f"{base}/api/gate", timeout=5) as f:
            gate = json.load(f)
    except OSError:
        gate = {}
    CFG = {"GATE_ON": True, "GATE_POLICY": "observe", "GATE_KV_HIGH": 0.92, "GATE_KV_LOW": 0.85,
           "GATE_PREEMPT_S": 20.0, "GATE_WAIT": 0, "GATE_MAX_INFLIGHT": 0, "GATE_SMALL_BYTES": 8192,
           "GATE_MAX_HELD": 8, "GATE_HOLD_S": 5.0, "GATE_METRICS_S": 1.0,
           "GATE_STALE_S": 5.0, "GATE_HIST": 900, "pool_tokens": 902153}
    WHY = ("7 preemption(s) observed, door shut 12 s more (window 20 s); "
           "kv 0.860 >= 0.85 (775,851 of 902,153 tokens)")
    GAUGES = {"kv": 0.86, "run": 24.0, "wait": 3.0, "prem": 7.0, "at": time.time()}
    HIST = [0] * 18 + [1] * 12                      # a load ramp on a 1 s axis: open, then shut
    if "--gate-hold" in argv or "--gate-v2" in argv:
        gate = {"closed": True, "why": WHY, "policy": "hold", "policy_err": None,
                "gauges": GAUGES, "err": None, "shut": {"frac": 0.4, "run_s": 12, "max_s": 12},
                "inflight": 27, "polls": 4210, "thrash_left": 12.0, "prem_seen": 7, "pool_shut": True,
                "hist": HIST, "hist_n": 900, "hist_span_s": 900,
                "gated": ["/v1/chat/completions", "/v1/completions"],
                "counters": {"held": 41, "held_now": 2, "released": 26, "expired": 11, "refused": 0,
                             "admitted": 812, "small_passed": 214, "held_over": 4, "gated_seen": 1026,
                             "declared_small": 214, "declared_big": 812, "arrived_shut": 61,
                             "arrived_shut_small": 19, "arrived_shut_big": 42},
                "config": {**CFG, "GATE_POLICY": "hold"}, "at": time.time()}
    elif "--gate-observe" in argv or not gate.get("config"):
        gate = {"closed": True, "why": WHY, "policy": "observe", "policy_err": None,
                "gauges": GAUGES, "err": None, "shut": {"frac": 0.71, "run_s": 339, "max_s": 464},
                "inflight": 0, "polls": 4210, "thrash_left": 12.0, "prem_seen": 7, "pool_shut": True,
                "hist": HIST, "hist_n": 900, "hist_span_s": 900,
                "gated": ["/v1/chat/completions", "/v1/completions"],
                "counters": {"held": 0, "held_now": 0, "released": 0, "expired": 0, "refused": 0,
                             "admitted": 1026, "small_passed": 0, "held_over": 0, "gated_seen": 1026,
                             "declared_small": 214, "declared_big": 812, "arrived_shut": 61,
                             "arrived_shut_small": 19, "arrived_shut_big": 42},
                "config": CFG, "at": time.time()}
    # The watchdog row's inputs (webui's KFD rank->card join and its kernel-journal fault count). Same reason the
    # gate and sidecar blocks are here: the render harness fails any slot the page never writes, so a row that
    # only exists against a newer sidecar has to be renderable offline or it is invisible to that check. The
    # fallback is deliberately the branch a healthy box will not show you -- a WEDGED launch (three ranks still
    # holding the GPUs while /health is silent) and two faults on the card that took them, both of the shape the
    # driver wrote on 2026-11-15 -- because those are the states the row exists to catch.
    live = status.setdefault("live", {})
    # --wedged forces the branch even when a healthy live serve answered, because the row's whole reason to exist
    # is a state a healthy box never shows: without this, the wedged copy and the fault-line/event distinction go
    # uncovered the moment the sidecar carries the reads (which is the normal case from 2026-11-15 on).
    forced = "--wedged" in argv
    if forced or "engine_state" not in status:
        status["engine_state"], status["ranks_holding"] = "wedged", 3
    if forced or not status.get("faults"):
        # 3 driver lines across 2 events on one card -- the shape the real journal has on this box (11 lines
        # across 8 events since boot, three of them in the same second on 11-06), because the headline number is
        # how many TIMES it faulted and the per-card number is the line count, and a fixture that shows only one
        # of those two would let the page drop the other without anyone noticing.
        status["faults"] = {"total": 3, "events": 2, "by_card": {"c3:00.0": 3},
                            "last": {"at": "2026-11-15T09:52:00+00:00", "card": "c3:00.0", "pid": 591142},
                            "error": None, "at": time.time()}
    # The split between "this launch" and "earlier this boot" (webui fault_window) is what decides whether a card
    # raises its voice at all. --wedged states it explicitly, and coherently with the wedged engine: the launch on
    # screen is the one that faulted. A live sidecar older than the split sends no `now`, and that arm -- the page
    # showing since-boot and SAYING it cannot attribute -- is left unforced so it stays covered by the plain run.
    fl = status.get("faults") or {}
    if forced and "now" not in fl:
        fl["anchor"] = time.time() - 1800
        fl["now"] = {"total": fl.get("total", 0), "events": fl.get("events", 0), "by_card": fl.get("by_card", {})}
        fl["earlier"] = {"total": 0, "events": 0, "by_card": {}}
        fl["unattributed"] = 0
        status["faults"] = fl
    if "--alert" in argv:
        # The standing hardware claim setup.py writes to .r9700-state/ALERT.json when one PCI function takes
        # HW_ALERT_N page-fault events inside the window. Paired here with faults attributed to the launch on
        # screen being FEW and the alert count being SIX over a week: that is the case the copy has to handle,
        # where "this launch has barely faulted" and "this card keeps faulting under whatever runs on it" are
        # both true and the card can only show one number.
        status["alert"] = {"at": time.time() - 1800, "card": "c3:00.0", "count": 6, "window_s": 7 * 86400,
                           "since": "2026-11-14T20:59:09+00:00", "until": "2026-11-15T09:52:00+00:00",
                           "cards": {"c3:00.0": 6}, "families": {"read / SQC (data) / ring 24": 6},
                           "what": "6 driver page faults on 0000:c3:00.0 within 7 d "
                                   "(2026-11-14T20:59:09 .. 2026-11-15T09:52:00) -- 6 read / SQC (data) / ring 24",
                           "do": "the fault follows the CARD, not the rank: swap this card with a neighbour and "
                                 "see whether the faults move with it",
                           "session": "r9700-native", "recipe": "native.sh",
                           "config": "262k", "log": "/home/jiulu/logs/setup-132052.log",
                           "sig": "illegal memory access", "age_s": 1800.0,
                           # The delivery attempt, refused. This is the branch a healthy box never shows and the
                           # one that matters most: a red card that nobody could have seen is the failure mode of
                           # every monitor, and DingTalk answers a wrong keyword with 200 + a JSON error that only
                           # the errcode reveals. The fixture carries the REFUSAL so the page is tested saying it.
                           "notify": {"sent": False, "at": int(time.time()) - 1790, "errcode": 310000,
                                      "errmsg": "keywords not in content", "http": 200,
                                      "error": "errcode 310000: keywords not in content"}}
    if forced or "prompt_bound" not in live:
        live.update({"prompt_bound": 1000.0, "prompt_big": 2, "prompt_n": 65, "prompt_big_pct": 3.1,
                     "prompt_big_all": 41, "prompt_n_all": 1180, "prompt_big_all_pct": 3.5})
    live.setdefault("preemptions", 3)
    live.setdefault("preemptions_total", 27)
    for i, g in enumerate(status.get("gpus", [])):
        if forced or "rank" not in g:
            g["rank"] = f"Worker_TP{i}"
            g["rank_pid"] = 659221 + i
            g["rank_gib"] = round((g.get("vram_used") or 30.9e9) / 2**30, 1)
        if forced or "faults" not in g:
            g["faults"] = 3 if (g.get("bus") or "").lower().endswith("c3:00.0") else 0
        if forced or "faults_launch" not in g:
            g["faults_launch"] = ((status.get("faults") or {}).get("now") or {}).get("by_card", {}) \
                .get((g.get("bus") or "").lower(), 0)
    # Context size, computed HERE over exactly the rows this fixture hands to the page. Overriding whatever the
    # live box reported is deliberate: the live block describes the 100 rows that serve holds, while the page is
    # about to be handed these N, and the render harness checks the chips against a recount of the rows. A block
    # that describes a different set than the list beside it is the failure mode (the card would be self-
    # inconsistent and the check would pass anyway).
    # --synth: a box with nothing on it still has to render. Everything above is a FALLBACK for a field a live
    # serve would have answered; what it cannot fall back on is the box itself -- no journal, no cards, no poll
    # ring, no engine version -- and without those four the harness reports 4-5 BADs from a page that renders fine
    # (measured 2026-12-07). --synth supplies exactly those, deterministically, so `bash tests/render-pages.sh`
    # works on a laptop with no GPU, no serve and no journal. It fills GAPS only: a live box's own cards, ring and
    # version still win, so the same command gives a real verdict on the box and a complete one off it.
    if "--synth" in argv:
        # The name inside a SYNTHETIC row is data, and it is the same drift class as a request body's: a fixture
        # naming yesterday's checkpoint renders a Monitor talking about a model this box does not serve (it said
        # "Qwen4-35B-A3B-FP8-MXFP4" against a box serving "Qwen4-35B-A3B", found by tests/test_served_names.py on
        # 2026-12-12). So it asks the serve like every other tool here, and "fixture" is the honest name for a row
        # nobody ever served -- the same third state tools/lora_check.py gives an unchecked field.
        synth_name = os.environ.get("SERVED_NAME", "")
        if not synth_name:
            sys.path.insert(0, str(HERE.parent / "bench"))
            try:
                from served_model import served_ids
                synth_name = (served_ids(base) or [""])[0]
            except (Exception, SystemExit):
                # `except Exception` was NOT enough here, and the box proved it: served_ids() reports an absent
                # serve with `raise SystemExit(...)`, which is a BaseException, so on a box with nothing running
                # the fixture died rc=1 -- "refusing to post a model name this process did not read from the
                # serve" -- and tests/test_render_pages.py's setUp took six ERRORs with it (measured 2026-12-13,
                # production stopped for an eval arm). The whole point of --synth is a box with nothing on it, so
                # the fallback has to catch what the lookup actually raises. tests/test_render_pages.py now runs
                # this path against a DEAD base and requires rc=0.
                synth_name = ""
        synth_name = synth_name or "fixture"
        if not keep:
            # 12 rows, one per context band plus the three states the list exists for: a preempted 160k prompt, a
            # 503 and a cached-prefix repeat. Bands come from LEN_BANDS so a change to them moves the fixture.
            plan = [(512, 64), (3_000, 220), (20_000, 900), (60_000, 1400), (150_000, 600), (250_000, 300),
                    (8_000, 1800), (90_000, 400), (300_000, 256), (1_500, 80)]
            for i, (ptok, ctok) in enumerate(plan):
                st = 1769990000 + i * 137
                keep.append({"id": f"cmpl-{1000 + i}", "seq": i + 1, "path": "/v1/chat/completions",
                             "model": synth_name, "state": "done", "started_at": st,
                             "wallclock_s": round(ctok / 180 + 2, 2), "first_token_s": round(0.4 + i * 0.11, 2),
                             "load_s": 0.05, "queue_s": round(0.02 * i, 3), "stream": i % 2 == 0,
                             "http_status": 200, "response_format": "stream" if i % 2 else "none",
                             "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                                       "prompt_tokens_details": {"cached_tokens": ptok // 2 if i % 3 == 0 else 0}},
                             "timings": {"predicted_per_second": round(150 + i, 1),
                                         "prompt_per_second": round(9000 + i * 137, 1)},
                             "boot": "1769990000-4242"})
            keep.append({"id": "cmpl-1999", "seq": 900, "path": "/v1/completions", "state": "preempted",
                         "model": synth_name, "started_at": 1769992000, "wallclock_s": 18.4,
                         "first_token_s": 10.7, "load_s": 0.05, "queue_s": 3.2, "stream": True,
                         "http_status": 200, "response_format": "stream",
                         "usage": {"prompt_tokens": 160_000, "completion_tokens": 120,
                                   "prompt_tokens_details": {"cached_tokens": 0}},
                         "timings": {"predicted_per_second": 42.0, "prompt_per_second": 14_900.0},
                         "boot": "1769990000-4242"})
            keep.append({"id": "cmpl-2000", "seq": 901, "path": "/v1/chat/completions", "state": "error",
                         "model": synth_name, "started_at": 1769992100, "wallclock_s": 0.9,
                         "first_token_s": None, "load_s": 0.04, "queue_s": 0.0, "stream": False,
                         "http_status": 503, "response_format": "none", "usage": None, "timings": None,
                         "boot": "1769990000-4242"})
            keep.sort(key=lambda r: -(r.get("started_at") or 0))
        for r in keep:
            r.setdefault("shared_decode", 1.0)
        # Cards: four, one of which is the bus the fault block above names -- the harness fails a fault note whose
        # bus no card row carries, and an empty gpus list is the shape a downed box leaves behind.
        if not status.get("gpus"):
            status["gpus"] = [{"idx": i, "name": "Radeon AI PRO R9700", "bus": b,
                               "util": 96 - i, "vram_used": 30.4 * 2**30, "vram_total": 31.86 * 2**30,
                               "temp": 64 + i, "power_w": 299 - i, "fan_pct": 41}
                              for i, b in enumerate(("c1:00.0", "c2:00.0", "c3:00.0", "c4:00.0"))]
        # A header with a version in it: brandStack() takes the dotted token from engine.vllm_version and labels
        # it, so a payload without one leaves the page unable to name the engine -- and that is a BAD, not a NOTE.
        status.setdefault("engine", {"vllm_version": "vllm 0.33+rocm10 (this process)"})
        status.setdefault("stack", {"plugin": "0.4.5", "vllm": "0.33", "commit": "44c2da9",
                                    "branch": "master", "dirty": False})
        # Two rings, different lengths: the 1 h button reads history_slow and the harness fails it when pressing
        # the button changes nothing, which an empty or equal-length ring cannot fail usefully.
        if not status.get("history"):
            t = 1769990000
            status["history"] = [{"at": t + i * 10, "gen_tok_s": 180 + i % 40, "prompt_read_tok_s": 11000 + i % 900,
                                  "step_s": 9.8 + (i % 5) * 0.1, "running": i % 4, "kv_used_pct": 12 + i % 4,
                                  "requests_per_min": 3 + i % 3, "accept_pct": 74.0} for i in range(90)]
        if not status.get("history_slow"):
            t = 1769990000
            status["history_slow"] = [{"at": t + i * 60, "gen_tok_s": 170 + i % 60,
                                       "prompt_read_tok_s": 10000 + i % 700, "step_s": 10.1 + (i % 7) * 0.1,
                                       "running": i % 5, "kv_used_pct": 14 + i % 5,
                                       "requests_per_min": 2 + i % 4, "accept_pct": 73.0} for i in range(360)]
        # What the About page reads and the Monitor page does not: the launch's own argv, the process env, the
        # engine's resolved config and the flags it resolved. No serve answers these, and a page handed none of
        # them renders three empty blocks and a BAD -- so the same fixture proves BOTH pages.
        status.setdefault("argv", ["python3", "-m", "vllm", "serve", "/models/pack", "--tensor-parallel-size", "4",
                                   "--max-model-len", "262144", "--port", "8080", "--language-model-only"])
        status.setdefault("env", {
            "file": {"path": str(Path.home() / ".config/r9700-stack/native.env"), "exists": True,
                     # HOST is the bind address and the About page must show it when the file carries it: it is
                     # the one var a reader checks first, because it decides what "connect here" means.
                     "vars": {"HOST": "127.0.0.1", "CTX": "262144", "TP": "4", "PORT": "8080", "MTP": "2"}},
            "vars": {"CTX": "262144", "TP": "4", "VLLM_USE_V1": "1"}})
        status.setdefault("config", {"_all": {"VLLM_USE_V1": "1", "MAX_MODEL_LEN": "262144",
                                              "TENSOR_PARALLEL_SIZE": "4", "R9K_FP8_MOE_TO_MXFP4": "1",
                                              "SPECULATIVE_CONFIG": "mtp, num_speculative_tokens=2"}})
        status.setdefault("meta", {"mm_effective": "off", "reasoning": "off"})
    if "--no-lengths" in argv:
        status.pop("lengths", None)
    else:
        status["lengths"] = length_stats(keep)
    out.write_text(json.dumps({"status": status, "requests": {"requests": keep},
                               "sidecars": sidecars, "gate": gate}, indent=1))
    print(f"{out}: status from {src}, {len(keep)} rows from {journal}")
    L = status.get("lengths") or {}
    if L:
        print(f"  lengths: {L['rows']} rows, prompt max {L['prompt']['max']}, uncached max {L['uncached']['max']}, "
              f"rate {L['rate_tok_s']} tok/s, cold {L['uncached']['sum']} tok = {L['read_s']} s")
    for r in keep[-3:]:
        t = r.get("timings") or {}
        print(f"  {r.get('seq')}: prompt {r['usage']['prompt_tokens']} decode {t.get('predicted_per_second')} "
              f"tok/s shared x{r['shared_decode']}")


if __name__ == "__main__":
    main(sys.argv[1:])
