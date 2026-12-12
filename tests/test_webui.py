#!/usr/bin/env python3
"""tests/test_webui.py - the Monitor/About sidecar (serve/webui.py).

Four things are worth testing here, and only one of them is "the HTTP works":

  (1) /metrics reading. vLLM's gauges are per rank: summed, "one rank's KV pool is full" disappears.
      Histogram buckets are kept, but ONLY as their own `family;le=<bound>` keys — folded into the family they
      turn every mean into a lie, and the "+Inf" bucket is the count twice over. The KV pool size exists only
      inside labels.
  (2) the request ring: eviction, the fields the page reads, the 256 KiB honesty flag.
  (3) the amdgpu sysfs read against a fake tree (this test must not touch a card).
  (4) end to end against a fake vLLM: the SSE bytes reach the client exactly as they left the
      upstream, and the record the Monitor lists was taken from the stream that passed.

Run: ~/venv-r9700/bin/python3 tests/test_webui.py      (also: pytest tests/test_webui.py)
"""
import json
import http.client
import os
import types
from collections import deque
import re
import shutil
import tempfile
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "serve"))

import webui as W  # noqa: E402

fail = 0


def ck(name, cond, detail=""):
    global fail
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        fail += 1


METRICS = """# HELP vllm:num_requests_running Number of requests currently running on GPU.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Qwen3.8",engine="0"} 1.0
vllm:num_requests_running{model_name="Qwen3.8",engine="1"} 3.0
vllm:num_requests_waiting{model_name="Qwen3.8",engine="0"} 0.0
vllm:num_requests_waiting{model_name="Qwen3.8",engine="1"} 2.0
vllm:gpu_cache_usage_perc{model_name="Qwen3.8",engine="0"} 0.40
vllm:gpu_cache_usage_perc{model_name="Qwen3.8",engine="1"} 0.72
vllm:cache_config_info{block_size="1088",num_gpu_blocks="456",num_cpu_blocks="0",cache_format=""} 1.0
vllm:prompt_tokens_total{model_name="Qwen3.8"} 1000.0
vllm:generation_tokens_total{model_name="Qwen3.8"} 200.0
vllm:num_preemptions_total{model_name="Qwen3.8"} 0.0
vllm:prefix_cache_queries_total{model_name="Qwen3.8"} 900.0
vllm:request_prompt_tokens_sum{model_name="Qwen3.8"} 120000.0
vllm:request_prompt_tokens_count{model_name="Qwen3.8"} 40.0
vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="500.0"} 25.0
vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="1000.0"} 34.0
vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="+Inf"} 40.0
vllm:prefix_cache_hits_total{model_name="Qwen3.8"} 300.0
vllm:spec_decode_num_drafts_total{model_name="Qwen3.8"} 40.0
vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen3.8"} 90.0
vllm:spec_decode_num_draft_tokens_total{model_name="Qwen3.8"} 120.0
vllm:iteration_tokens_total_sum{model_name="Qwen3.8"} 640.0
vllm:iteration_tokens_total_count{model_name="Qwen3.8"} 128.0
vllm:time_to_first_token_seconds_sum{model_name="Qwen3.8"} 4.0
vllm:time_to_first_token_seconds_count{model_name="Qwen3.8"} 8.0
vllm:time_to_first_token_seconds_bucket{le="0.25"} 2.0
vllm:time_to_first_token_seconds_bucket{le="+Inf"} 8.0
vllm:time_per_output_token_seconds_sum{model_name="Qwen3.8"} 1.6
vllm:time_per_output_token_seconds_count{model_name="Qwen3.8"} 80.0
vllm:request_queue_time_seconds_sum{model_name="Qwen3.8"} 0.02
vllm:request_queue_time_seconds_count{model_name="Qwen3.8"} 8.0
vllm:request_prefill_time_seconds_sum{model_name="Qwen3.8"} 1.2
vllm:request_prefill_time_seconds_count{model_name="Qwen3.8"} 8.0
vllm:e2e_request_latency_seconds_sum{model_name="Qwen3.8"} 20.0
vllm:e2e_request_latency_seconds_count{model_name="Qwen3.8"} 8.0
"""

# The same serve a window later: four more requests, 600 more generated tokens, and every histogram
# moved by an amount that makes the derived means below checkable by hand.
METRICS2 = METRICS \
    .replace('vllm:request_prompt_tokens_count{model_name="Qwen3.8"} 40.0',
             'vllm:request_prompt_tokens_count{model_name="Qwen3.8"} 50.0') \
    .replace('vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="500.0"} 25.0',
             'vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="500.0"} 30.0') \
    .replace('vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="1000.0"} 34.0',
             'vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="1000.0"} 40.0') \
    .replace('vllm:generation_tokens_total{model_name="Qwen3.8"} 200.0',
             'vllm:generation_tokens_total{model_name="Qwen3.8"} 800.0') \
    .replace('vllm:prompt_tokens_total{model_name="Qwen3.8"} 1000.0',
             'vllm:prompt_tokens_total{model_name="Qwen3.8"} 1600.0') \
    .replace('vllm:e2e_request_latency_seconds_count{model_name="Qwen3.8"} 8.0',
             'vllm:e2e_request_latency_seconds_count{model_name="Qwen3.8"} 12.0') \
    .replace('vllm:time_to_first_token_seconds_sum{model_name="Qwen3.8"} 4.0',
             'vllm:time_to_first_token_seconds_sum{model_name="Qwen3.8"} 6.0') \
    .replace('vllm:time_to_first_token_seconds_count{model_name="Qwen3.8"} 8.0',
             'vllm:time_to_first_token_seconds_count{model_name="Qwen3.8"} 12.0') \
    .replace('vllm:time_per_output_token_seconds_sum{model_name="Qwen3.8"} 1.6',
             'vllm:time_per_output_token_seconds_sum{model_name="Qwen3.8"} 2.4') \
    .replace('vllm:time_per_output_token_seconds_count{model_name="Qwen3.8"} 80.0',
             'vllm:time_per_output_token_seconds_count{model_name="Qwen3.8"} 120.0') \
    .replace('vllm:iteration_tokens_total_sum{model_name="Qwen3.8"} 640.0',
             'vllm:iteration_tokens_total_sum{model_name="Qwen3.8"} 660.0') \
    .replace('vllm:iteration_tokens_total_count{model_name="Qwen3.8"} 128.0',
             'vllm:iteration_tokens_total_count{model_name="Qwen3.8"} 132.0') \
    .replace('vllm:prefix_cache_queries_total{model_name="Qwen3.8"} 900.0',
             'vllm:prefix_cache_queries_total{model_name="Qwen3.8"} 1200.0') \
    .replace('vllm:prefix_cache_hits_total{model_name="Qwen3.8"} 300.0',
             'vllm:prefix_cache_hits_total{model_name="Qwen3.8"} 400.0') \
    .replace('vllm:spec_decode_num_drafts_total{model_name="Qwen3.8"} 40.0',
             'vllm:spec_decode_num_drafts_total{model_name="Qwen3.8"} 44.0') \
    .replace('vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen3.8"} 90.0',
             'vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen3.8"} 120.0') \
    .replace('vllm:spec_decode_num_draft_tokens_total{model_name="Qwen3.8"} 120.0',
             'vllm:spec_decode_num_draft_tokens_total{model_name="Qwen3.8"} 160.0')


# ------------------------------------------------------------------ (1) /metrics -------------------
cur, cap, info = W.parse_metrics(METRICS)
ck("series parsed", len(cur) >= 20, f"{len(cur)} series")
ck("buckets skipped", "time_to_first_token_seconds_bucket" not in cur)
ck("buckets are kept under their own key rather than folded into the family",
   cur.get("time_to_first_token_seconds;le=0.25", [None])[0] == 2.0, str(sorted(k for k in cur if ";le=" in k)))
ck('and the "+Inf" bucket is dropped, since it is the count again and differencing it against _count would '
   "report 0", not any(";le=+" in k for k in cur))
ck("counter summed over ranks", cur["prompt_tokens_total"][0] == 1000.0)
ck("gauge max is the worst rank", cur["gpu_cache_usage_perc"][1] == 0.72, str(cur["gpu_cache_usage_perc"]))
ck("KV capacity from labels", cap == 456 * 1088, f"{cap}")
ck("model name harvested", info.get("model_name") == "Qwen3.8", str(info))
ck("block size harvested", info.get("block_size") == "1088")

prev, _, _ = W.parse_metrics(METRICS)
cur2, cap2, info2 = W.parse_metrics(METRICS2)
st = W.derive(cur2, prev, 10.0, cap2, info2, "observe", 0, [])
ck("generation rate over the window", st["rate"]["generation_tok_s"] == 60.0, str(st["rate"]["generation_tok_s"]))
ck("requests per window", st["rate"]["requests"] == 4.0)
ck("mean TTFT over the window", abs(st["rate"]["ttft_ms"] - 500.0) < 1e-9, str(st["rate"]["ttft_ms"]))
ck("mean ITL from per-output-token", abs(st["rate"]["itl_ms"] - 20.0) < 1e-9, str(st["rate"]["itl_ms"]))
ck("stream tok/s is 1/per-output-token", abs(st["rate"]["stream_tok_s"] - 50.0) < 1e-9)
ck("spec acceptance 90/120", abs(st["rate"]["accept_pct"] - 75.0) < 1e-9, str(st["rate"]["accept_pct"]))
ck("tokens per engine step", abs(st["rate"]["tokens_per_iter"] - 5.0) < 1e-9)
ck("KV uses the worst rank", abs(st["live"]["kv_used_pct"] - 72.0) < 1e-9, str(st["live"]["kv_used_pct"]))
# How much of the traffic is BIG -- the exposure gauge for the GDN routing knob (R9K_GDN_PREFILL_MAX). A step
# whose prefill tokens clear the knob still reaches stock's chunked core, i.e. still builds the step shape that
# carried six device faults, so "no faults since the change" is only interpretable next to this number. It is
# taken at the nearest PUBLISHED bucket, and the payload has to say which bucket that was: the recipe's bound is
# 1 024 and the build publishes 1 000, and a page that implies otherwise is reporting precision it does not have.
ck("big-prefill exposure over the window: 4 of 10 finished requests",
   st["live"]["prompt_big"] == 4.0 and abs(st["live"]["prompt_big_pct"] - 40.0) < 1e-9,
   f"{st['live']['prompt_big']} of {st['live']['prompt_n']} = {st['live']['prompt_big_pct']}%")
ck("and since launch: 10 of 50", st["live"]["prompt_big_all"] == 10.0
   and st["live"]["prompt_n_all"] == 50.0 and abs(st["live"]["prompt_big_all_pct"] - 20.0) < 1e-9,
   f"{st['live']['prompt_big_all']}/{st['live']['prompt_n_all']}")
ck("the bound the numbers were taken at is in the payload", st["live"]["prompt_bound"] == 1000.0,
   str(st["live"]["prompt_bound"]))
ck("a build with no prompt-size histogram reports None, not 0 big requests",
   W.derive(W.parse_metrics(METRICS.replace('vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="500.0"} 25.0', '')
                            .replace('vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="1000.0"} 34.0', '')
                            .replace('vllm:request_prompt_tokens_bucket{model_name="Qwen3.8",le="+Inf"} 40.0', ''))[0],
            prev, 10.0, cap2, info2, "observe", 0, [])["live"]["prompt_big"] is None)
# A request COUNT summed across series, a pool FULLNESS taken at its worst. Two engines running 1 and 3 requests
# is 4 requests on the box: max would report 3 and the page's "N running" would be a per-engine number wearing a
# box-level label. The percentage is the other way -- summing 0.40 and 0.72 into 112% is the classic way a gauge
# becomes impossible, so `kv_used_pct_mean` divides by the series count and the count itself travels so the page
# can say which it is looking at.
ck("running/waiting are summed across engines, not the max of them", st["live"]["running"] == 4.0
   and st["live"]["waiting"] == 2.0, str({k: st["live"][k] for k in ("running", "waiting")}))
ck("the pool mean is a MEAN over series (56%, not the 112% the sum gives), and the series count rides along",
   abs(st["live"]["kv_used_pct_mean"] - 56.0) < 1e-9 and st["live"]["kv_series"] == 2,
   str({k: st["live"][k] for k in ("kv_used_pct", "kv_used_pct_mean", "kv_series")}))
ck("prefix hit rate", abs(st["live"]["prefix_hit_pct"] - 100.0 / 3.0) < 1e-6)
ck("a counter that did not move reads None, not 0", W.derive(cur2, cur2, 10.0, cap2, info2, "observe", 0, [])
   ["rate"]["ttft_ms"] is None)

# The two rates the headline row is built from are the two that move WHILE a request runs. Measured on this
# box (0.32.0+rocm723, 2026-11-02): generation_tokens_total advances every engine step (one 900-token stream
# moved it ~120 tokens per 0.5 s sample) and so does the KV gauge (0.036 -> 0.1007 across a 51,859-token
# prefill), while prompt_tokens_total, iteration_tokens_total_* and every latency histogram are credited when
# the request finishes (that same prefill held the prompt counter flat for 10 s, then one jump 129 -> 51,988).
ck("single-stream rate = aggregate over running, live",
   abs(st["rate"]["stream_tok_s_live"] - 15.0) < 1e-9,
   f"{st['rate']['stream_tok_s_live']} for 60 tok/s across 4 running (1 + 3 across two engines)")
METRICS3 = METRICS2.replace('vllm:gpu_cache_usage_perc{model_name="Qwen3.8",engine="1"} 0.72',
                           'vllm:gpu_cache_usage_perc{model_name="Qwen3.8",engine="1"} 0.75')
cur3, cap3, info3 = W.parse_metrics(METRICS3)
stk = W.derive(cur3, cur2, 10.0, cap3, info3, "observe", 0, [])["rate"]
ck("context growth in tokens a second, from the live gauge",
   abs(stk["kv_tok_s"] - 0.03 * 456 * 1088 / 10.0) < 1e-6, str(stk.get("kv_tok_s")))
nojob = METRICS2.replace('vllm:num_requests_running{model_name="Qwen3.8",engine="0"} 1.0',
                         'vllm:num_requests_running{model_name="Qwen3.8",engine="0"} 0.0') \
                .replace('vllm:num_requests_running{model_name="Qwen3.8",engine="1"} 3.0',
                         'vllm:num_requests_running{model_name="Qwen3.8",engine="1"} 0.0')
ncur, _, _ = W.parse_metrics(nojob)
ck("no streams running gives no single-stream rate, not a division by zero",
   W.derive(ncur, prev, 10.0, cap2, info2, "observe", 0, [])["rate"]["stream_tok_s_live"] is None)

# The two latency families are different quantities under speculation and the TOKEN rate is the per-token one.
# Measured on this launch (MTP=2), one stream, one window: step 12.84 ms, per accepted token 6.27 ms, and
# generation_tokens_total moving 155 tokens a second -- which is 1/6.27 ms (159.5), not 1/12.84 ms (77.9).
# The page used to say the opposite, from a pair implying 4.9 tokens a step, above the 1+2 ceiling the launch
# can reach. The fixture below is that shape: a 40 ms step turning out two accepted tokens.
BOTH = METRICS2 + ('\nvllm:inter_token_latency_seconds_sum{model_name="Qwen3.8"} 1.6\n'
                   'vllm:inter_token_latency_seconds_count{model_name="Qwen3.8"} 40.0\n')
bcur, bcap, binfo = W.parse_metrics(BOTH)
b = W.derive(bcur, prev, 10.0, bcap, binfo, "observe", 0, [])["rate"]
ck("the step family and the per-token family stay apart",
   abs(b["itl_ms"] - 40.0) < 1e-9 and abs(b["tpot_ms"] - 20.0) < 1e-9, f"{b['itl_ms']} / {b['tpot_ms']}")
ck("a stream's tok/s follows the per-token family, not the step one",
   abs(b["stream_tok_s"] - 50.0) < 1e-9, str(b["stream_tok_s"]))
ck("tokens per step reconciles the two (40 ms a step, 20 ms a token = 2)",
   abs(b["tokens_per_step"] - 2.0) < 1e-9, str(b.get("tokens_per_step")))

# The per-poll decode fields, on the SAME basis as the spans block: the denominator is the ITL family's sum, which
# is stream-seconds (one observation per request x step), so the rate it gives is a per-stream rate and the field
# is named for that. Here 600 tokens over 1.6 s of stream-decode-seconds is 375 tok/s a stream, and 1.6 s of
# stream-seconds inside a 10 s window says 0.16 streams were decoding -- 375 x 0.16 = 60, the summed figure. That
# multiplication is the card's whole basis, so it is pinned here and again over a span below.
_dv = W.derive(bcur, prev, 10.0, bcap, binfo, "observe", 0, [])["rate"]
ck("a poll's decode rate names its denominator: tokens over STREAM-seconds, plus the stream count that closes it",
   abs(_dv["decode_stream_tok_s"] - 600.0 / 1.6) < 1e-9 and abs(_dv["decode_time_s"] - 1.6) < 1e-9
   and abs(_dv["decode_streams"] - 0.16) < 1e-9
   and abs(_dv["decode_stream_tok_s"] * _dv["decode_streams"] - _dv["generation_tok_s"]) < 1e-9,
   str({k: _dv.get(k) for k in ("decode_stream_tok_s", "decode_time_s", "decode_streams", "generation_tok_s")}))
ck("the old field names are gone rather than kept as aliases, because the alias is what gets read as the truth",
   "decode_tok_s" not in open(os.path.join(ROOT, "serve", "webui.py")).read()
   and "decode_time_pct" not in open(os.path.join(ROOT, "serve", "webui.py")).read())
ck("per-poll streams per record come from the two counters that mean it (ITL observations over engine records)",
   abs(_dv["streams_per_record"] - 40.0 / 4.0) < 1e-9, str(_dv.get("streams_per_record")))

# The names vLLM 0.32.0+rocm723 actually publishes on this box (captured from a live native launch,
# 2026-11-02): kv_cache_usage_perc instead of gpu_cache_usage_perc, request_time_per_output_token_seconds,
# no num_requests_swapped at all, `_created` stamps beside every counter, and a hybrid GDN model whose real
# KV pool (497,588 tokens) is NOT num_gpu_blocks x block_size (1,230 x 448 = 551,040).
METRICS32 = """
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen3.8"} 0.25
vllm:num_requests_running{engine="0",model_name="Qwen3.8"} 2.0
vllm:num_requests_waiting{engine="0",model_name="Qwen3.8"} 1.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="Qwen3.8",reason="capacity"} 1.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="Qwen3.8",reason="deferred"} 0.0
vllm:cache_config_info{block_size="448",cache_dtype="auto",engine="0",gpu_memory_utilization="0.97",\
    kv_cache_size_tokens="497588",model_name="Qwen3.8",num_gpu_blocks="1230"} 1.0
vllm:generation_tokens_total{engine="0",model_name="Qwen3.8"} 100.0
vllm:generation_tokens_created{engine="0",model_name="Qwen3.8"} 1762000000.0
vllm:inter_token_latency_seconds_sum{engine="0",model_name="Qwen3.8"} 3.0
vllm:inter_token_latency_seconds_count{engine="0",model_name="Qwen3.8"} 150.0
vllm:prefix_cache_queries_total{engine="0",model_name="Qwen3.8"} 0.0
vllm:prefix_cache_hits_total{engine="0",model_name="Qwen3.8"} 0.0
vllm:num_preemptions_total{engine="0",model_name="Qwen3.8"} 0.0
vllm:num_preemptions_created{engine="0",model_name="Qwen3.8"} 1762000000.0
"""
cur32, cap32, info32 = W.parse_metrics(METRICS32)
prev32, _, _ = W.parse_metrics(METRICS32.replace('model_name="Qwen3.8"} 100.0', 'model_name="Qwen3.8"} 40.0')
                 .replace("inter_token_latency_seconds_sum{engine=\"0\",model_name=\"Qwen3.8\"} 3.0",
                          "inter_token_latency_seconds_sum{engine=\"0\",model_name=\"Qwen3.8\"} 1.0")
                 .replace("inter_token_latency_seconds_count{engine=\"0\",model_name=\"Qwen3.8\"} 150.0",
                          "inter_token_latency_seconds_count{engine=\"0\",model_name=\"Qwen3.8\"} 50.0"))
st32 = W.derive(cur32, prev32, 2.0, cap32, info32, "observe", 0, [])
ck("the 0.32 KV gauge name is read (kv_cache_usage_perc)", abs(st32["live"]["kv_used_pct"] - 25.0) < 1e-9,
   str(st32["live"]["kv_used_pct"]))
ck("the 0.32 step family is read (inter_token_latency_seconds)", abs(st32["rate"]["itl_ms"] - 20.0) < 1e-9,
   str(st32["rate"]["itl_ms"]))
ck("a build with no per-token family reports it absent, not equal", st32["rate"]["tpot_ms"] is None,
   str(st32["rate"]["tpot_ms"]))

# The two inter-token families are NOT the same quantity, and the gap is speculation: one observation per
# engine step against one per request of that request's mean per ACCEPTED token. This fixture's pair (a 15 ms
# step and 300 ms per accepted token) is deliberately unphysical -- per-token time cannot exceed the step that
# produced it -- because it exists only to prove the two families are never conflated. The physical shape, and
# which one is a stream's token rate, is the BOTH fixture above: measured on the live launch 2026-11-02, one
# stream in one window gave a 12.84 ms step against 6.27 ms per accepted token while generation_tokens_total
# moved 155 tokens a second, so the token rate follows the per-token family (1/6.27 = 159.5), not the step
# family (1/12.84 = 77.9). An earlier revision of this file asserted the opposite, off a pair that implied 4.9
# tokens a step where the launch's ceiling is 1 + 2.
STEPF = ('vllm:inter_token_latency_seconds_sum{model_name="Qwen3.8"} 30.0\n'
         'vllm:inter_token_latency_seconds_count{model_name="Qwen3.8"} 2000.0\n'
         'vllm:request_time_per_output_token_seconds_sum{model_name="Qwen3.8"} 6.0\n'
         'vllm:request_time_per_output_token_seconds_count{model_name="Qwen3.8"} 20.0\n')
STEPF0 = (STEPF.replace("} 30.0", "} 15.0").replace("} 2000.0", "} 1000.0")
          .replace("} 6.0", "} 3.0").replace("seconds_count{model_name=\"Qwen3.8\"} 20.0",
                                             "seconds_count{model_name=\"Qwen3.8\"} 10.0"))
scur, scam, sinfo = W.parse_metrics(STEPF)
sp, _, _ = W.parse_metrics(STEPF0)
ss = W.derive(scur, sp, 1.0, scam, sinfo, "observe", 0, [])
ck("a step family and a per-accepted-token family stay apart",
   abs(ss["rate"]["itl_ms"] - 15.0) < 1e-9 and abs(ss["rate"]["tpot_ms"] - 300.0) < 1e-9,
   str((ss["rate"]["itl_ms"], ss["rate"]["tpot_ms"])))
ck("a stream's tok/s follows the per-token family even when the step family is present",
   abs(ss["rate"]["stream_tok_s"] - 1e3 / 300.0) < 1e-9, str(ss["rate"]["stream_tok_s"]))
ck("and the unphysical pair is reported as 0.05 tokens a step rather than smoothed away",
   abs(ss["rate"]["tokens_per_step"] - 0.05) < 1e-9, str(ss["rate"].get("tokens_per_step")))
ck("a hybrid model's KV pool is kv_cache_size_tokens, not blocks x block_size", cap32 == 497588, str(cap32))
ck("a gauge the build does not have reads absent, not zero", st32["live"]["swapped"] is None,
   str(st32["live"]["swapped"]))
ck("_created stamps are not mistaken for series", "generation_tokens_created" not in cur32, str(sorted(cur32)))
ck("labels the newer build carries are harvested", info32.get("cache_dtype") == "auto"
   and info32.get("gpu_memory_utilization") == "0.97", str(sorted(info32)))
# The waiting queue arrives twice on 0.32: once whole, once by reason. Its own HELP text: "'capacity' = waiting for
# scheduling capacity; 'deferred' = deferred by transient constraints (LoRA budget, KV transfer, blocked status).
# Sum of all reasons equals vllm:num_requests_waiting." The split matters because the total alone misleads: measured
# on the live 256k launch, 8 x 30k queued with the KV pool 11.7% full -- scheduling capacity, not blocks.
ck("a labelled gauge is kept per label value too", cur32["num_requests_waiting_by_reason;capacity"][1] == 1.0
   and cur32["num_requests_waiting_by_reason;deferred"][1] == 0.0, str(sorted(cur32)))
ck("the queue split reaches the page, and a real 0 stays a 0",
   st32["live"]["waiting_capacity"] == 1.0 and st32["live"]["waiting_deferred"] == 0.0,
   str(st32["live"]))
ck("a build that publishes no reason labels reports it absent, not zero",
   st["live"]["waiting_capacity"] is None and st["live"]["waiting_deferred"] is None, str(st["live"]))
# Preemptions are the counter that says a long-context load has gone past what the KV pool can hold: 540,202 pool
# tokens against 160k prompts is 3.4 contexts, and the first two preemptions on this box came from exactly that.
ck("preemptions since launch ride the payload, and never-preempted reads as a real 0, not as unknown",
   st32["live"]["preemptions_total"] == 0.0, str(st32["live"]["preemptions_total"]))
_cur_noprem, _cap_n, _info_n = W.parse_metrics(METRICS32.replace(
    'vllm:num_preemptions_total{engine="0",model_name="Qwen3.8"} 0.0\n', ""))
ck("a build that does not publish the preempt counter leaves it unknown rather than claiming 0",
   W.derive(_cur_noprem, _cur_noprem, 2.0, _cap_n, _info_n, "observe", 0, [])["live"]["preemptions_total"]
   is None)

# A histogram is observed when a request FINISHES, so the window a long request spans holds no observation
# at all. The page falls back to the cumulative mean and says so; the first poll, which has no window, still
# gets the cumulative one.
first = W.derive(cur, {}, None, cap, info, "observe", 0, [])
ck("with no window the rates are None and the cumulative means are not",
   first["rate"]["ttft_ms"] is None and abs(first["since"]["ttft_ms"] - 500.0) < 1e-9,
   f"{first['rate']['ttft_ms']} {first['since']['ttft_ms']}")
ck("cumulative acceptance is over the whole run", abs(first["since"]["accept_pct"] - 75.0) < 1e-9,
   str(first["since"]["accept_pct"]))
ck("cumulative steps per request", abs(first["since"]["iters_per_req"] - 16.0) < 1e-9,
   str(first["since"]["iters_per_req"]))
ck("requests finished since the engine started", first["since"]["requests"] == 8.0)

# ...and the scaling bug that only a live engine shows: request_prompt_tokens counts TOKENS. Scaling it
# like a seconds family made the first real /api/status report a mean prompt of 2,028,442 tokens.
TOKF = ('vllm:request_prompt_tokens_sum{model_name="Qwen3.8"} 4000.0\n'
        'vllm:request_prompt_tokens_count{model_name="Qwen3.8"} 8.0\n'
        'vllm:request_generation_tokens_sum{model_name="Qwen3.8"} 400.0\n'
        'vllm:request_generation_tokens_count{model_name="Qwen3.8"} 8.0\n'
        'vllm:e2e_request_latency_seconds_sum{model_name="Qwen3.8"} 16.0\n'
        'vllm:e2e_request_latency_seconds_count{model_name="Qwen3.8"} 8.0\n')
TOKF0 = (TOKF.replace("} 4000.0", "} 2000.0").replace("} 400.0", "} 200.0")
        .replace("} 16.0", "} 8.0").replace("count{model_name=\"Qwen3.8\"} 8.0",
                                            "count{model_name=\"Qwen3.8\"} 4.0"))
tcur, tcap, tinfo = W.parse_metrics(TOKF)
tp, _, _ = W.parse_metrics(TOKF0)
ts = W.derive(tcur, tp, 10.0, tcap, tinfo, "observe", 0, [])
ck("a token family is not scaled like a seconds family",
   ts["rate"]["prompt_tokens_mean"] == 500.0 and ts["rate"]["generation_tokens_mean"] == 50.0
   and ts["since"]["prompt_tokens_mean"] == 500.0, str((ts["rate"]["prompt_tokens_mean"],
                                                        ts["since"]["prompt_tokens_mean"])))
ck("a seconds family still is", abs(ts["rate"]["e2e_ms"] - 2000.0) < 1e-9, str(ts["rate"]["e2e_ms"]))


# ------------------------------------------------------------------ (2) the request ring ---------
ring = W.Records(keep=3)
recs = [ring.start("/v1/chat/completions", "Qwen3.8", json.dumps({"model": "Qwen3.8", "stream": True}), True)
        for _ in range(5)]
for r in recs:
    ring.note(r, "hello")
    ring.finish(r, "completed", status=200)
ck("ring evicts at --keep", len(ring.items) == 3, f"{len(ring.items)} of 5")
ck("newest first", ring.listing()[0]["started_at"] >= ring.listing()[-1]["started_at"])
big = ring.start("/v1/completions", "Qwen3.8", "x" * (W.CAP + 10), False)
ring.note(big, "y" * (W.CAP + 10))
ring.finish(big, "completed", status=200)
d = ring.get(f"req-{big['seq']}")
ck("detail found by generated id", d is not None)
ck("input marked truncated", d["input"].endswith("[truncated]") and len(d["input"]) < W.CAP + 64)
ck("output capped at 256 KiB", d["output_truncated"] and len(d["output"]) == W.CAP)
ck("listing carries no bodies", "input" not in ring.listing()[0])
# ... but it does carry what the cards and rows read. A field that lives only in the detail makes a card
# fall back to something else while its label still describes the field it lost (see ROW_KEYS).
ck("a row carries the token counts and the timings the cards read",
   all(k in ring.listing()[0] for k in ("usage", "timings", "queue_s", "load_s")), str(sorted(ring.listing()[0])))
src = (Path(ROOT) / "serve" / "webui.py").read_text()
ck("both row builders list from one key list, so the page cannot lose a field on one backend",
   src.count("for k in ROW_KEYS") >= 2 and "usage" in W.ROW_KEYS and "timings" in W.ROW_KEYS
   and "boot" in W.ROW_KEYS, str(W.ROW_KEYS))
use = ring.start("/v1/chat/completions", "Qwen3.8", "{}", True)
use["usage"] = {"prompt_tokens": 11, "completion_tokens": 20}
use["first_token_s"] = 0.0
time.sleep(0.05)
ring.finish(use, "completed", status=200)
d = ring.get(f"req-{use['seq']}")
ck("decode speed from usage", (d["timings"]["predicted_per_second"] or 0) > 100, str(d["timings"]))
ck("estimate flagged only when it is one", d["timings"]["tokens_are_estimate"] is False
   and ring.get(f"req-{recs[-1]['seq']}")["timings"]["tokens_are_estimate"] is True)
# The same per-request prefill mean the engine ring computes, built from what a relay can time.
pre = ring.start("/v1/completions", "Qwen3.8", "{}", False)
pre["usage"], pre["first_token_s"], pre["queue_s"] = {"prompt_tokens": 1000, "completion_tokens": 4}, 0.5, 0.1
ring.finish(pre, "completed", status=200)
pt = ring.get(f"req-{pre['seq']}")["timings"]
ck("a relay record computes its prefill speed and names what it timed",
   abs((pt["prefill_tok_s"] or 0) - 2500) < 1 and "through this page" in pt["prefill_basis"], str(pt))
ck("no prefill speed is claimed when the first token was never seen",
   ring.get(f"req-{use['seq']}")["timings"]["prefill_tok_s"] is None, str(d["timings"]))


# ---------------------------------------------------------------- (2b) the request journal -------
# The point is the box, not the feature: this machine hard resets without ever writing a shutdown record, and
# the engine's request list dies with the launch. The rows describing what it was doing at the moment of death
# are worth more than the disk they sit on.
class Fin:                                                    # a FinishedRequestStats stand-in
    def __init__(s, i, prompt=50000, gen=8):
        s.request_id, s.num_prompt_tokens, s.num_generation_tokens = f"chatcmpl-{i}", prompt, gen
        s.num_cached_tokens, s.num_preemptions, s.max_tokens_param = 0, 0, 1024
        s.queued_time, s.prefill_time, s.inference_time, s.decode_time = 0.02, 5.0, 5.2, 0.2
        # vLLM computes this itself (v1/metrics/stats.py:606-610): decode_time / (gen - 1), because decode_time
        # spans first token -> last token and the first token came out of the prefill step. The Monitor's row
        # rate is 1/this, so the stand-in has to carry it or the test is checking the fallback, not the engine's
        # own number.
        s.mean_time_per_output_token = s.decode_time / (s.num_generation_tokens - 1)
        s.finish_reason = "stop"


# (one run at a time: these journal paths are fixed names, so two suites in flight at once read each
# other's half-written files and report a journal test failing that is not)
jpath = Path("/tmp/r9700-webui-journal.jsonl")
jpath.unlink(missing_ok=True)
j1 = W.Journal(jpath, keep=5)
e1 = W.EngineRecords(keep=5, journal=j1)
for i in range(7):
    e1.add(Fin(i))
ck("finished requests are journalled, one line each",
   len(jpath.read_text().splitlines()) == 7, str(len(jpath.read_text().splitlines())))
ck("the journal holds rows, not bodies", "input" not in jpath.read_text() and "_in" not in jpath.read_text())
# The per-request decode rate, on the ENGINE's denominator. gen 8 over a 0.2 s first-to-last span: the engine's
# own mean is 0.2/7 = 28.6 ms a token, so the row must read 35 tok/s. Dividing gen by decode_time -- what this
# line used to do while calling its result "the engine's own mean" -- charges the prefill's first token to the
# decode span: 40 tok/s here, i.e. 14% too fast, and a 2-token request came out at double its real rate. Its own
# ring, no journal: the replay checks below count the rows that went to that file.
_er = W.EngineRecords(keep=3)
_own = _er.add(Fin(1))["timings"]
ck("a request row's decode rate is 1 / the engine's mean time per output token, not gen over the whole span",
   abs(_own["predicted_per_second"] - 35.0) < 1e-9 and abs(_own["tpot_ms"] - 1000.0 * 0.2 / 7) < 1e-6
   and "mean 28.6 ms" in _own["speed_basis"], str(_own)[:220])
_nomp = Fin(99)                                               # a build that does not hand the mean over
del _nomp.mean_time_per_output_token
_fallback = _er.add(_nomp)
ck("without the engine's field the fallback is its formula (gen-1 over the span), not gen over the span",
   abs(_fallback["timings"]["predicted_per_second"] - 35.0) < 1e-9, str(_fallback["timings"]["speed_basis"]))
_two = Fin(98, gen=2)
_two.mean_time_per_output_token = 0.1 / 1
_two.decode_time = 0.1
_short = _er.add(_two)
ck("a 2-token request reads 10 tok/s, not the 20 tok/s that counts its first token twice",
   abs(_short["timings"]["predicted_per_second"] - 10.0) < 1e-9, str(_short["timings"]))
j2 = W.Journal(jpath, keep=5)
# A boot is `<seconds>-<pid>`, so two Journals opened inside the same second of ONE process share a boot -- the
# same collision that mislabelled every live row as "restored" on the live box. This check is about which launch
# wrote which row, so the test declares the boots apart instead of passing only when the clock happened to tick.
j2.boot = j1.boot + "-b"
e2 = W.EngineRecords(keep=5, journal=j2)
ck("a new process replays the last rows, newest first",
   [r["id"] for r in e2.listing()] == [f"chatcmpl-{i}" for i in (6, 5, 4, 3, 2)],
   str([r["id"] for r in e2.listing()]))
ck("replay is capped at --keep, so the file can outgrow the page without the page growing", len(e2) == 5, str(len(e2)))
ck("seq continues past the restored rows instead of colliding with them",
   e2.add(Fin(99)).get("seq") == 8, str(e2.listing()[0]["seq"]))
ck("a restored row carries the launch it came from, and a row this process watched carries THIS one -- the "
   "check used to assert the newest row's boot was the old launch's, which was only true because the live row "
   "added above happened to share a boot with it",
   jpath.read_text().splitlines()[-1].find('"boot"') > 0
   and e2.listing()[0]["boot"] == j2.boot
   and [r for r in e2.listing() if r["id"] == "chatcmpl-6"][0]["boot"] == j1.boot,
   str([(r["id"], r["boot"]) for r in e2.listing()[:3]])[:180])
ck("the reader's mark and the writer's mark are different facts: replayed rows carry _restored, a watched row "
   "does not, and neither is journalled",
   any(x.get("_restored") for x in e2.items if x["id"] == "chatcmpl-6")
   and not any(x.get("_restored") for x in e2.items if x["id"] == "chatcmpl-99")
   and all("boot" in json.loads(l) for l in jpath.read_text().splitlines() if l.strip().endswith("}")),
   str([(x["id"], bool(x.get("_restored"))) for x in list(e2.items)[:3]])[:150])
jpath.write_text(jpath.read_text() + '{"seq": 4242, "state": "compl')      # the write a reset cut in half
ck("a torn trailing line is dropped, not rendered as a request",
   len(W.Journal(jpath, keep=5).replay()) == 5 and all(r["seq"] != 4242 for r in W.Journal(jpath, keep=5).replay()),
   str([r["seq"] for r in W.Journal(jpath, keep=5).replay()]))
# A relay row restored from the journal has no captured bodies -- the detail pane must say so instead of
# raising on the missing keys, which is what the first version of this did.
j3 = W.Journal("/tmp/r9700-webui-journal-relay.jsonl", keep=5)
r1 = W.Records(keep=5, journal=j3)
c1 = r1.start("/v1/chat/completions", "Qwen3.8", '{"hello": 1}', True)
c1["usage"] = {"prompt_tokens": 11, "completion_tokens": 20}
r1.finish(c1, "completed", status=200)
r2 = W.Records(keep=5, journal=W.Journal("/tmp/r9700-webui-journal-relay.jsonl", keep=5))
det = r2.get(f"req-{c1['seq']}")
ck("a relay row restored from the journal still opens, and says its text did not survive",
   det is not None and det["input"] is None and "journal" in (det.get("input_note") or ""), str(det)[:160])
# The row must arrive on disk COMPLETE. Journal.append serialises ROW_KEYS the moment it is called, so an append
# placed before wallclock_s/timings were computed wrote nulls for both: the live list looked right, and after a
# hard reset every restored relay row had no wall, no decode rate and no span for shared_decode to count. This is
# the check that the old ordering failed.
_line = json.loads(Path("/tmp/r9700-webui-journal-relay.jsonl").read_text().splitlines()[-1])
ck("a journalled relay row carries the timings and the wall it computed at finish, not nulls",
   _line["wallclock_s"] is not None and _line["timings"]
   and _line["timings"]["predicted_per_second"] is not None, str(_line)[:220])
ck("so a restored relay row can still be shared-counted (a null wall would drop it out of the decode spans)",
   r2.listing()[0]["shared_decode"] is not None, str(r2.listing()[0])[:160])
# When the client did not ask for usage, a streamed relay row's ONLY token count is the number of SSE deltas --
# and vLLM sends one delta per scheduled step, which with MTP carries 1 + accepted draft tokens (2.05 a stream-step
# live). So that count is a floor, and the row has to say so instead of putting a ~ on the number.
_rs = W.Records(keep=2)
_r = _rs.start("/v1/chat/completions", "m", "{}", True)
_r["first_token_s"], _r["tokens_est"], _r["stream_chars"] = 0.1, 2, 11     # what _sse accumulates per delta
_r["usage"] = {"prompt_tokens": 5, "completion_tokens": None}
_rs.finish(_r, "completed", 200)
ck("a usage-less stream says its token count is a floor on deltas, with the characters beside it",
   _r["timings"]["tokens_are_estimate"] and "floor" in (_r["timings"].get("gen_basis") or "")
   and "2 streamed deltas over 11 characters" in _r["timings"]["gen_basis"], str(_r["timings"]))
_tr = []
for _ in range(3):
    t0 = time.perf_counter()
    for i in range(20):
        r1.finish(r1.start("/v1/chat/completions", "Qwen3.8", "{}", True), "completed", status=200)
    _tr.append((time.perf_counter() - t0) / 20 * 1e3)
app_ms = min(_tr)          # best of three: a latency floor, so interference is noise that only ever pushes UP
# 2.0 ms measured on this box per journalled request. The bound is loose on purpose -- it is here to catch the
# journal becoming a per-token cost or a stall, not to police disk jitter. Requests finish seconds apart; the
# fsync is what makes the row survive a hard reset, which is the whole reason the file exists.
# Best-of-three is not decoration: on 2026-11-05 this failed at 26.58 ms against the 25 ms bound with nothing in the
# journal path changed, because a serve was booting next to it. A single sample measures the box, not the code.
ck("journal cost stays one fsync per finished request, not per token", app_ms < 25.0,
   f"{app_ms:.2f} ms each (three trials: {', '.join(f'{x:.1f}' for x in _tr)})")
bad = W.Journal("/proc/definitely-not-writable/journal.jsonl", keep=5)
ck("a journal that cannot be opened degrades to memory and says why, rather than breaking the serve",
   bad.f is None and bad.error and bad.append({"seq": 1}) is False and bad.replay() == [], str(bad.error))
_web = Path(__file__).resolve().parent.parent / "serve" / "web"
ck("the page is told about the journal, so a restored list is not mistaken for this launch's work",
   all(x in (_web / "monitor.js").read_text()
       for x in ("request journal", "carried over", "journal FAILED", "this launch only"))
   and 'id="journal-line"' in (_web / "monitor.html").read_text())
# The launch and the plugin meet only through this variable's name, so a rename on one side is a silent
# memory-only Monitor -- the kind of break that shows up weeks later when someone asks what died.
ck("the launch and the plugin agree on the journal's env var name",
   "R9700_WEBUI_JOURNAL" in (Path(ROOT) / "serve/native.sh").read_text()
   and "R9700_WEBUI_JOURNAL" in (Path(ROOT) / "serve/plugin/r9700_webui/__init__.py").read_text())


# ------------------------------------------------------- (2c) shared_decode: what a decode rate means --
# Measured off 1,400 real requests: a stream runs 158 tok/s alone, 119 at two in flight, 23 at three or four
# (notes/context-256k.md). A decode number printed without the concurrency beside it is unreadable -- the reader
# cannot tell a slow request from a busy box -- so the listing carries the concurrency, computed rather than
# guessed. These are the windows that computation has to get right.
def _rq(s, w, dec=None, first=None, q=None):
    t = {} if dec is None and q is None else {"decode_s": dec, "queue_s": q}
    return {"started_at": s, "wallclock_s": w, "first_token_s": first, "timings": t or None}


ck("a request alone in the engine shares with itself only", W.shared_decode([_rq(0, 10, dec=4.0)])[0] == 1.0,
   str(W.shared_decode([_rq(0, 10, dec=4.0)])))
ck("two requests with identical decode spans each report x2",
   W.shared_decode([_rq(0, 10, dec=4.0), _rq(0, 10, dec=4.0)]) == [2.0, 2.0],
   str(W.shared_decode([_rq(0, 10, dec=4.0), _rq(0, 10, dec=4.0)])))
_v = W.shared_decode([_rq(0, 10, dec=4.0), _rq(0, 14, dec=8.0)])
ck("a partial overlap reports the mean across its own span, not the peak it touched", _v == [2.0, 1.5], str(_v))
# The clock-basis trap, from a real row: an engine row's wallclock_s is vLLM's inference_time (queue NOT
# included) while its first_token_s is queue + prefill -- first token 21.8 s against a 10.8 s wallclock, because
# it queued 12.3 s before the engine started. A window built as [start + first_token, start + wallclock] is
# inverted there, which is why the span is anchored at the END minus decode_s instead.
_q = [{"started_at": 100.0, "wallclock_s": 10.8, "first_token_s": 21.8,
       "timings": {"decode_s": 1.25, "queue_s": 12.3, "prefill_s": 9.55}},
      {"started_at": 100.0, "wallclock_s": 11.0, "first_token_s": 5.0, "timings": {"decode_s": 10.0}}]
_qv = W.shared_decode(_q)
ck("a queue longer than the wallclock cannot invert an engine row's decode window",
   abs(_qv[0] - 2.0) < 1e-9 and abs(_qv[1] - 1.12) < 0.02, str(_qv))
# (these seven fixture rows all land within the same second, so they really do share: the check is that the
# field is there and at least counts the row itself, not that it reads 1.0)
ck("the listing carries the derived field, and the journal does not write it to disk",
   isinstance(e1.listing()[0].get("shared_decode"), float) and e1.listing()[0]["shared_decode"] >= 1.0
   and "shared_decode" not in jpath.read_text(), str(e1.listing()[0])[:160])
ck("so does the proxy path's listing, which is the other way a row arrives",
   r1.listing()[0].get("shared_decode") is not None, str(r1.listing()[0])[:120])

# --------------------------------------- (2d) length_stats: what a context cost, cache included -------
# The serve imposes no length policy, so the client's cap is the only knob -- and a client cannot pick one from
# "how many tokens did I send". Measured on this box 2026-11-16: the SAME 186,739-token context cost 26.3 s cold
# and 0.69 s warm; three cold ~165k prefills serialized (last first-token 22 s, 47 s, 70 s for one, two, three of
# them) and put short requests behind them at 0.8 s, 23 s, 45 s -- with the pool never past 18% and
# num_preemptions_total never moving. So the quantity to print is prompt_tokens MINUS cached_tokens, and these
# are the judgements that print makes.
def _sz(prompt, cached="gone", prefill=None, started=None, rid=None, seq=1):
    u = {"prompt_tokens": prompt, "completion_tokens": 5}
    if cached != "gone":
        u["prompt_tokens_details"] = ({"cached_tokens": cached} if cached is not None else {})
    return {"id": rid, "seq": seq, "usage": u, "started_at": started,
            "timings": ({"prefill_s": prefill} if prefill else None), "wallclock_s": 3.0}


_szrows = [_sz(500, 0, started=100.0), _sz(5000, 4000, started=200.0), _sz(100000, 2000, started=700.0),
           _sz(40000, 0, started=710.0)]
_szst = W.length_stats(_szrows)
ck("bands are the ones this box has argued over (GDN bound, one step, the old 32k recipe, the 128k client cap, "
   "the 256k window) and are labelled so a chip can say which is which",
   [b["label"] for b in _szst["bands"]] == ["under 1k", "1k-8k", "8k-32k", "32k-64k", "64k-128k", "128k-256k",
                                            "over 256k"], str([b["label"] for b in _szst["bands"]]))
ck("prompt bands count the traffic", _szst["prompt"]["bands"][:4] == [1, 1, 0, 1]
   and _szst["prompt"]["bands"][4] == 1 and sum(_szst["prompt"]["bands"]) == 4, str(_szst["prompt"]))
ck("uncached bands count the WORK, and a cached 100k prompt lands where its 98k of real work lands, not where "
   "the 100k it sent lands",
   _szst["uncached"]["bands"][:5] == [2, 0, 0, 1, 1] and _szst["uncached"]["max"] == 98000,
   str(_szst["uncached"]))
ck("sums carry both, so the gap between them (the cache) is aritable on the page",
   _szst["prompt"]["sum"] == 145500 and _szst["uncached"]["sum"] == 139500
   and _szst["uncached"]["cached_tokens"] == 6000, str(_szst["prompt"]["sum"]) + " " + str(_szst["uncached"]))
ck("the same bands are also summed in TOKENS, because a row count is a shape and the tokens are the cost: these "
   "four rows put one row in 1k-8k (a 5,000-token prompt) and one in 64k-128k (100,000), and the mass column is "
   "what says the second is 20x the first",
   _szst["prompt"]["band_tok"] == [500, 5000, 0, 40000, 100000, 0, 0]
   and _szst["uncached"]["band_tok"] == [1500, 0, 0, 40000, 98000, 0, 0],
   str(_szst["prompt"]["band_tok"]) + " " + str(_szst["uncached"]["band_tok"]))
ck("the per-band masses add up to the total the card prints above them -- a breakdown that does not sum to its "
   "own total is a decoration",
   sum(_szst["prompt"]["band_tok"]) == _szst["prompt"]["sum"]
   and sum(_szst["uncached"]["band_tok"]) == _szst["uncached"]["sum"],
   f"{sum(_szst['uncached']['band_tok'])} vs {_szst['uncached']['sum']}")
ck("over_step names the rows whose prefill cannot hide inside one 8192-token step",
   _szst["uncached"]["over_step"] == 2, str(_szst["uncached"]["over_step"]))
ck("the distributions carry p90 beside p95/p99, because the card's HEADLINE reads p50/p90/max and a missing "
   "percentile there prints a dash",
   _szst["prompt"].get("p90") is not None and _szst["uncached"].get("p90") is not None,
   str({k: _szst["prompt"].get(k) for k in ("median", "p90", "p95", "max")}))
ck("no window in means no window claimed: window/near_window/over_window stay None, so the page hides its bar "
   "rather than drawing it to a remembered scale",
   _szst["window"] is None and _szst["near_window"] is None and _szst["over_window"] is None,
   str({k: _szst.get(k) for k in ("window", "near_window", "over_window")}))
_szwin = W.length_stats(_szrows, window=32768)
ck("given the engine's window, the card can say what the traffic reaches: two of these four rows sit at 90% of "
   "32,768 or more and two are past it entirely",
   _szwin["window"] == 32768 and _szwin["near_window"] == 2 and _szwin["over_window"] == 2,
   str({k: _szwin.get(k) for k in ("window", "near_window", "over_window")}))
ck("the window is read from the engine's own /v1/models card, and a missing card says None rather than borrowing "
   "the launch record's number (a page can be holding rows from a launch that is gone)",
   W._window_from_models([{"id": "m", "max_model_len": 32768}]) == 32768
   and W._window_from_models([]) is None and W._window_from_models(None) is None
   and W._window_from_models([{"id": "m"}]) is None and W._window_from_models([{}]) is None)
ck("the sample's span is stated, because "
   "100 rows over six hours is not 100 rows over six minutes",
   _szst["span_s"] == 610.0, str(_szst["span_s"]))
ck("the biggest cold context is named, id and all -- so a client can find itself in the list",
   _szst["biggest"]["uncached"] == 98000 and _szst["biggest"]["prompt"] == 100000
   and _szst["biggest"]["started_at"] == 700.0, str(_szst["biggest"]))
# A missing cached count is NOT a cache miss. Rows written by this engine always carry it; a foreign or older
# journal may not. Reading absent as zero would report a 100k-token miss that may never have happened, which is
# the direction a "should I cap my context?" decision goes wrong.
_unk = W.length_stats([_sz(150000, "gone"), _sz(150000, None), _sz(500, 0)])
ck("a row with no prompt_tokens_details is excluded from the uncached histogram and COUNTED as unknown, "
   "not read as a miss",
   _unk["cached_unknown"] == 2 and _unk["uncached"]["n"] == 1 and _unk["uncached"]["sum"] == 500
   and _unk["prompt"]["n"] == 3, str(_unk["uncached"]) + " " + str(_unk["cached_unknown"]))
_cl = W.length_stats([_sz(1000, 4000)])
ck("cached > prompt is clamped to zero uncached and the clamp is reported rather than hidden",
   _cl["clamp"] == 1 and _cl["uncached"]["max"] == 0 and _cl["uncached"]["sum"] == 0, str(_cl["uncached"]))
ck("a row still in flight (no usage) is counted in no_usage and kept out of both histograms",
   (lambda r: r["no_usage"] == 1 and r["prompt"]["n"] == 1)(
       W.length_stats([{"id": "x", "seq": 1, "usage": None, "started_at": 1.0}, _sz(500, 0)])),
   str(W.length_stats([{"id": "x", "seq": 1, "usage": None}, _sz(500, 0)])["no_usage"]))
# The seconds estimate has to be MEASURED, and measured over the rows that are throughput-bound. Over every row
# the same division reads 1,600-3,050 tok/s on this box's journals (a 300-token prompt's prefill_s is scheduling,
# not computing); over the rows at or above one step it reads 7,220-8,314 tok/s, which matches the 7,238 tok/s
# notes/context-256k.md measured independently above 160k. Estimate on the all-rows number and the card overstates
# what a cold context costs by 2-5x.
_rate = W.length_stats([_sz(500, 0, prefill=0.5), _sz(40000, 0, prefill=0.4), _sz(3000, 0, prefill=0.02)])
ck("the prefill rate is taken over the rows big enough to be throughput-bound, and says how many rows that was",
   _rate["rate_tok_s"] == 100000.0 and _rate["rate_rows"] == 1, str((_rate["rate_tok_s"], _rate["rate_rows"])))
ck("read_s is that measured rate applied to the sample's cold tokens",
   _rate["read_s"] == round(43500 / 100000.0, 1), str(_rate["read_s"]))
ck("no prefill_s anywhere means no seconds line and no invented constant",
   (lambda r: r["rate_tok_s"] is None and r["read_s"] is None)(W.length_stats([_sz(40000, 0)])),
   str(W.length_stats([_sz(40000, 0)])["rate_tok_s"]))
ck("an empty sample yields an empty block, not a zero-filled one a card would happily print",
   (lambda r: r["rows"] == 0 and r["prompt"]["median"] is None and r["biggest"] is None)(W.length_stats([])),
   str(W.length_stats([])["prompt"]))
ck("the 262,144-token window edge lands in the overflow band (a request that used the whole window is visible "
   "as one)", W._band(262144) == len(W.LEN_BANDS) and W._band(262143) == len(W.LEN_BANDS) - 1
   and W._band(0) == 0, str([W._band(0), W._band(262143), W._band(262144)]))

# --------------------------- (2e) an ATTACHED journal has to be FOLLOWED, not only replayed -------------
# The bug this covers, found 2026-11-16: the standalone Monitor attaches the merged monitor's journal read-only,
# replayed it ONCE at startup, and never looked again. The front door's request list was showing rows 8.9 hours
# old while every number above it updated every second (the engine's own journal tail was 1.2 s old at that same
# moment). Anything DERIVED from the list -- shared_decode, length_stats -- inherits that freeze, so a card can
# describe a launch that is not running while the gauges next to it are live.
_JF = Path("/tmp/r9700-webui-follow.jsonl")
_JF.unlink(missing_ok=True)


def _jrow(seq, model="Qwen3.8", prompt=500):
    return json.dumps({"seq": seq, "id": f"r{seq}", "path": "/v1/chat/completions", "model": model,
                       "state": "completed", "started_at": 1000.0 + seq, "wallclock_s": 1.0,
                       "usage": {"prompt_tokens": prompt, "completion_tokens": 2,
                                 "prompt_tokens_details": {"cached_tokens": 0}}, "boot": "owner-1"}) + "\n"


_JF.write_text(_jrow(1) + _jrow(2))
_J = W.Journal(_JF, keep=6, readonly=True)
_R = W.Records(keep=6, journal=_J)
ck("an attached journal replays at startup and reports itself read-only", len(_R.items) == 2 and _J.readonly,
   str(len(_R.items)))
_JF.open("a").write(_jrow(3))
_f1 = _J.follow()
ck("a row another process appended shows up on the next beat", [r["seq"] for r in _f1] == [3], str(_f1)[:120])
_R.absorb(_f1)
ck("absorbed rows land newest-first, like every other row on the page",
   [r["seq"] for r in _R.listing()][:2] == [3, 2], str([r["seq"] for r in _R.listing()]))
ck("feeding the same rows back adds nothing (follow() re-anchors after a rotation, so overlap is normal)",
   _R.absorb(_f1) == 0 and len(_R.items) == 3, str(len(_R.items)))
# A half-written line is the one being written now, or the one a hard reset cut in half. Waiting one beat is
# better than inventing a request from it -- and the row is still delivered once it is complete.
_JF.open("a").write('{"seq": 4, "id": "r4", "boot": "owner-1", "started_at": 1004.0, '
                    '"usage": {"prompt_tokens": 10')
_torn = _J.follow()
ck("a line with no trailing newline is not returned, so a torn write cannot become a request",
   _torn == [], str(_torn)[:120])
_JF.open("a").write(', "completion_tokens": 1}}\n')
_fixed = _J.follow()
ck("once that line is complete it is returned -- the beat is waited out, the request is not dropped",
   [r["seq"] for r in _fixed] == [4], str([r.get("seq") for r in _fixed]))
_JF.unlink(missing_ok=True)
_JF.write_text(_jrow(10) + _jrow(11, model="中文模型名"))
_J = W.Journal(_JF, keep=6, readonly=True)
_R = W.Records(keep=6, journal=_J)
_JF.open("a").write(_jrow(12, model="中文模型名"))   # text mode: the writer emits UTF-8 BYTES, which is what
                                                       # the offset has to be counted in
_f2 = _J.follow()
ck("the follow offset counts BYTES (a non-ASCII model name must not drift it into re-reading or skipping rows)",
   [r["seq"] for r in _f2] == [12], str([r.get("seq") for r in _f2]))
# Rotation: the owner rewrote the file keeping only its last rows, so the bytes this reader had already counted
# no longer exist. Re-anchor near the tail; the (boot, seq) dedupe sorts the overlap out.
_JF.write_text(_jrow(13) + _jrow(14))
_f3 = _J.follow()
_R.absorb(_f3)
ck("a journal that got SMALLER (rotate/compact) is re-anchored, and the overlap is deduped rather than doubled",
   len(_f3) >= 1 and len([r for r in _R.items if r["seq"] == 13]) == 1
   and len([r for r in _R.items if r["seq"] == 14]) == 1, str(sorted(r["seq"] for r in _R.items)))
ck("a row with no seq cannot be placed or deduped, and is dropped",
   _R.absorb([{"id": "nope", "usage": {}}]) == 0, str(len(_R.items)))
ck("the journal's own info() says how many rows arrived live, so "
   "is this list live? is answerable from the payload", _J.info()["followed"] >= 3, str(_J.info()))
_OWN = Path("/tmp/r9700-webui-follow-owned.jsonl")
_OWN.unlink(missing_ok=True)
_OW = W.Journal(_OWN, keep=5)
ck("an OWNED journal is never followed (it has no other writer, and following would replay our own appends)",
   _OW.follow() == [], str(_OW.follow()))
ck("and following does not turn an attached journal into a writer (no append handle, no rotation)",
   _J.f is None and _J.append({"seq": 99, "boot": "x"}) is False, str(_J.f))


# --------------------------------------- (2e) who kept the body, and what the pane is allowed to say ----
# A row with timings and no text is the honest shape here: the engine's FinishedRequestStats (read the dataclass in
# the installed wheel, not the docs) carries request_id, token counts and the timing breakdown -- no body, no path,
# no model. What must never happen is a pane that prints "No input." under the heading "The request body as it
# arrived.", because that reads as a lookup that found an empty body. Three arms, three sentences:
def _stats(rid="chatcmpl-e1", gen=5, prompt=100, cached=40):
    return types.SimpleNamespace(request_id=rid, e2e_latency=1.0, num_prompt_tokens=prompt,
                                 num_cached_tokens=cached, num_generation_tokens=gen, queued_time=0.0,
                                 prefill_time=0.2, inference_time=0.6, decode_time=0.4,
                                 mean_time_per_output_token=0.1, finish_reason=types.SimpleNamespace(name="stop"))


_h = W.EngineRecords(keep=8)
_h.add(_stats())
_d = _h.get("chatcmpl-e1")
ck("a row read out of the engine's own stats says that is where it came from, and names what that record does NOT "
   "carry, instead of printing an empty pane under a confident heading",
   _d["source"] == "engine" and _d["input"] is None and "FinishedRequestStats" in _d["input_note"]
   and "no path" not in _d["input_note"], str(_d.get("input_note"))[:200])
_jd2 = tempfile.mkdtemp(prefix="r9700-attach-")
_rr = W.Records(keep=8, journal=W.Journal(Path(_jd2) / "own.jsonl"))
_rr.absorb([{"id": "chatcmpl-j1", "seq": 4, "boot": "prevboot", "state": "completed", "started_at": 1.0,
             "usage": {"prompt_tokens": 10}}])
_d2 = _rr.get("chatcmpl-j1")
_rr.start("/v1/chat/completions", "Qwen3.8", '{"hello": 1}', False)   # a live row, so the file has a line to read
# boot is not enough to tell the arms apart: a LIVE row carries its own launch's boot too (so the list can say
# which launch a row belongs to after a restart), and on the live box that mislabelled every live row as
# "restored from the journal" the first time this was checked.
_jd = tempfile.mkdtemp(prefix="r9700-boot-")
_jj = W.Journal(Path(_jd) / "live.jsonl")
_ee = W.EngineRecords(keep=6, journal=_jj)
_ee.add(_stats(rid="chatcmpl-live1"))
_dl = _ee.get("chatcmpl-live1")
ck("a live row that carries THIS launch's boot is an engine row, not a row carried over -- boot alone cannot be "
   "the test, and the live box found it labelled every live row 'restored from the journal'",
   _dl["source"] == "engine" and "request journal" not in _dl["input_note"],
   str(_dl.get("source")) + " " + str(_dl.get("input_note"))[:120])
ck("the mark is the one only the reader can make: replay and absorb stamp _restored, and boot is NOT the test "
   "(a boot is <seconds>-<pid>, so two journals opened in the same second of one process share it -- and a live "
   "row carries its own launch's boot on purpose)",
   W.restored_row({"_restored": "1795000000-1"}) is True and W.restored_row({"boot": "1795000000-1"}) is False,
   "stamped, not inferred")
ck("a row folded in from an ATTACHED journal is marked restored too -- nobody watched that request go through",
   any(x.get("_restored") for x in _rr.items if x.get("boot") == "prevboot"),
   str([x.get("_restored") for x in _rr.items])[:120])
ck("and the mark stays in memory: it is not in the listing the page reads, and it is not a journalled key, so a "
   "restart does not inherit a claim about who watched the request",
   all("_restored" not in r for r in _rr.listing()) and "_restored" not in W.ROW_KEYS,
   str([k for k in (_rr.listing()[0] if _rr.listing() else {}) if k.startswith("_")])[:120])
ck("a row this process only READ (attached journal, or replayed at startup) says who wrote the file, and makes no "
   "claim about whether that launch is still up -- on this box the writer is the LIVE serve, and 'restored from an "
   "earlier launch' was wrong for every row folded in while the engine keeps running",
   _d2["source"] == "journal" and "does not write" in _d2["input_note"]
   and "read-only" in _d2["input_note"] and "earlier launch" not in _d2["input_note"],
   str(_d2.get("input_note"))[:220])
_ro = W.Records(keep=6, journal=W.Journal("/tmp/r9700-webui-readonly-none.jsonl", keep=6, readonly=True))
_ro.absorb([{"id": "chatcmpl-att1", "seq": 7, "boot": "1795002184-2159531", "state": "completed",
             "started_at": 5.0}])
_d6 = _ro.get("chatcmpl-att1")
ck("the same sentence comes from the store's own journal being read-only, not from a per-row guess",
   _d6["source"] == "journal" and "the serve journals" in _d6["input_note"], str(_d6.get("input_note"))[:160])
_jd3 = tempfile.mkdtemp(prefix="r9700-replay-")
_jp3 = Path(_jd3) / "own.jsonl"
_j3 = W.Journal(_jp3, keep=6)
_r3 = W.Records(keep=6, journal=_j3)
_c3 = _r3.start("/v1/chat/completions", "Qwen3.8", '{"hello": 1}', False)
_c3["usage"] = {"prompt_tokens": 11, "completion_tokens": 3}
_r3.finish(_c3, "completed", status=200)
_r4 = W.Records(keep=6, journal=W.Journal(_jp3, keep=6))
_d5 = _r4.get(f"req-{_c3['seq']}")
ck("a row replayed at startup from the journal of a launch that is gone gets THAT sentence -- the reader is being "
   "told which process wrote the row, not that the box has amnesia",
   _d5["source"] == "journal" and "earlier launch" in _d5["input_note"], str(_d5.get("input_note"))[:200])
_r = _rr.start("/v1/chat/completions", "Qwen3.8", b'{"model":"Qwen3.8","messages":[]}', False)
_rr.note(_r, "hello there")
_rr.note_resp(_r, b'{"choices":[{"message":{"content":"hello there"}}]}')
_d3 = _rr.get(f"req-{_r['seq']}")
ck("a row this sidecar carried itself (WEBUI_MODE=proxy) has the bodies and says it carried them",
   _d3["source"] == "proxy" and _d3["input"].startswith('{"model"') and _d3["output"] == "hello there"
   and "choices" in _d3["response"], str({k: str(_d3.get(k))[:40] for k in ("source", "input", "output")}))

ck("the extraction reads a JSON answer, an SSE stream of deltas, and reasoning_content when the model separates "
   "it -- and returns nothing rather than inventing an answer when the copy is truncated mid-chunk",
   W.captured_text('{"choices":[{"message":{"content":"hi","reasoning_content":"think"}}]}') == ("hi", "think")
   and W.captured_text('data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: '
                       '{"choices":[{"delta":{"content":"b"}}]}\n\ndata: [DONE]\n') == ("ab", None)
   and W.captured_text('data: {"choices":[{"del') == (None, None)
   and W.captured_text("") == (None, None), str(W.captured_text('data: {"choices":[{"del'))[:80])

import http.server as _hs                                                              # noqa: E402


class _Capd(_hs.BaseHTTPRequestHandler):
    rows = {"chatcmpl-c1": {"at": 1.0, "path": "/v1/chat/completions", "model": "Qwen3.8", "state": "completed",
                            "bytes_in": 30, "bytes_out": 60, "input_truncated": False,
                            "response_truncated": False,
                            "input": '{"model":"Qwen3.8","messages":[{"role":"user","content":"x"}]}',
                            "response": '{"id":"chatcmpl-c1","choices":[{"message":{"content":"the answer"}}]}'},
            "chatcmpl-c2": {"at": 2.0, "path": "/v1/chat/completions", "model": "Qwen3.8", "state": "completed",
                            "bytes_in": 30, "bytes_out": 4096, "input_truncated": False,
                            "response_truncated": True,
                            "input": '{"model":"Qwen3.8","messages":[{"role":"user","content":"y"}]}',
                            "response": '{"id":"chatcmpl-c2","choices":[{"message":{"content":"a long answer tha'}}

    def do_GET(self):                                                            # noqa: N802
        rid = self.path.split("id=")[1] if "id=" in self.path else ""
        body = json.dumps({"id": rid, "found": rid in self.rows, "row": self.rows.get(rid)}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


_cps = _hs.HTTPServer(("127.0.0.1", 0), _Capd)
threading.Thread(target=_cps.serve_forever, daemon=True).start()
W.CAPTURE_URL = f"http://127.0.0.1:{_cps.server_address[1]}/api/capture"
_m = W.gateway_capture("chatcmpl-c1")
ck("a capture held by the front door is merged into the row: the body, the answer's text, and the PATH the engine "
   "never reported (the door saw the request line)",
   _m["input"].startswith('{"model"') and _m["output"] == "the answer"
   and _m["path"] == "/v1/chat/completions" and _m["model"] == "Qwen3.8"
   and _m["model"] == "Qwen3.8" and _m["capture"]["response_truncated"] is False
   and _m["capture"]["bytes_out"] == 60, str({k: str(_m.get(k))[:40] for k in _m})[:240])
_m2 = W.gateway_capture("chatcmpl-c2")
ck("a capture whose copy was cut mid-answer keeps the raw bytes and does NOT invent the missing text: the panes "
   "show what was captured and say it stopped",
   "a long answer" in _m2["response"] and "output" not in _m2 and _m2["capture"]["response_truncated"] is True,
   str({k: str(_m2.get(k))[:50] for k in _m2})[:220])
ck("no capture for this id is an empty merge -- the row keeps its own explanation, and the sidecar says it asked",
   W.gateway_capture("chatcmpl-nope") == {}, str(W.gateway_capture("chatcmpl-nope"))[:80])
_ck = W.EngineRecords(keep=4)
_ck.add(_stats(rid="chatcmpl-e2"))
W.CAPTURE_URL = f"http://127.0.0.1:{_cps.server_address[1]}/api/capture"
_d4 = _ck.get("chatcmpl-e2")
ck("and the engine arm gains a sentence about the door when a capture URL is configured: asking found nothing, "
   "which is a different fact from never having asked",
   "X-R9K-Capture" in _d4["input_note"], str(_d4["input_note"])[-160:])
ck("and it says in a FIELD that its own sentence named the recipe, so the pane does not print the same instruction "
   "twice under an empty pane -- which is what the live box showed after the first version of this shipped",
   _d4.get("says_capture") is True, str(sorted(k for k in _d4 if k.startswith("says")))[:60])
_rr.absorb([{"id": "chatcmpl-c1", "seq": 91, "boot": "prevboot", "state": "completed", "started_at": 7.0}])
_d7 = _rr.get("chatcmpl-c1")
ck("a row the door DID copy does not claim that -- the recipe sentence would sit under a pane that is full",
   _d7.get("input") is not None and not _d7.get("says_capture") and "front door" in _d7["input_note"],
   str({k: str(_d7.get(k))[:36] for k in ("input", "says_capture", "input_note")})[:160])
_mjsays = open(os.path.join(ROOT, "serve/web/monitor.js")).read()
ck("the page branches on that field rather than re-reading the prose for a substring, which would break the "
   "moment somebody rewords the sentence",
   "detail.says_capture" in _mjsays and '.includes("X-R9K-Capture")' not in _mjsays,
   f"{_mjsays.count('says_capture')} references in the page")
W.CAPTURE_URL = ""
_ck2 = W.EngineRecords(keep=4)
_ck2.add(_stats(rid="chatcmpl-e3"))
ck("with no capture URL configured the sentence stays out of the note -- the page is not told about a door nobody "
   "pointed it at", "X-R9K-Capture" not in (_ck2.get("chatcmpl-e3") or {}).get("input_note", ""),
   str((_ck2.get("chatcmpl-e3") or {}).get("input_note", ""))[-120:])
_ck2h = _ck2.get("chatcmpl-e3")
ck("(the row still describes itself honestly with no door in the picture)",
   _ck2h["source"] == "engine" and "FinishedRequestStats" in _ck2h["input_note"], "")
_cps.shutdown()

# and the page: the pane must never show a "nothing here" string under a heading that claims it looked.
_mj = open(os.path.join(ROOT, "serve/web/monitor.js")).read()
ck("the detail pane takes its apology from the payload (input_note) and only falls back to its own sentence when "
   "the payload gave none -- the sidecar is the process that knows which arm a bodyless row belongs to",
   "const why = detail.input_note" in _mj
   and "if (!detail.input && !detail.response && !detail.output) {" in _mj
   and "text(\"content\", why)" in _mj, "the payload speaks")
ck("and it names the way to get a body on THIS topology -- the door's opt-in tap -- not just the older relay "
   "sidecar answer, which is the topology this box stopped running",
   "GATEWAY_CAPTURE" in _mj and "X-R9K-Capture: 1" in _mj and "WEBUI_MODE=proxy" in _mj, "both knobs, named")
ck("the panel heading never prints the word null: an engine-stats row has no path and no model, and the earlier "
   "code interpolated it straight into the title",
   "[value.id, value.path, value.model].filter(Boolean).join(" in _mj, "filter(Boolean)")
ck("a row whose text came from the door's tap says so, with the sizes and the truncation -- a truncated copy and "
   "a complete answer look identical otherwise",
   "capNote" in _mj and "Copied by the front door at" in _mj and "bytes in" in _mj, "provenance")


# ------------------------------------------------------------------ (3) the sysfs read -----------
fake = Path("/tmp/r9700-webui-sysfs")
shutil.rmtree(fake, ignore_errors=True)                       # built from scratch every run
for card, (busy, used, total, temp, bus) in {"card0": (87, 31 * 2**30, 32 * 2**30, 61000, "c3:00.0"),
                                             "card3": (0, 2 * 2**30, 32 * 2**30, 33000, "06:00.0")}.items():
    dev = fake / card / "device"
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME=0000:{bus}\nMAJOR=226\n")
    (dev / "gpu_busy_percent").write_text(f"{busy}\n")
    (dev / "mem_busy_percent").write_text("41\n")
    (dev / "mem_info_vram_used").write_text(f"{used}\n")
    (dev / "mem_info_vram_total").write_text(f"{total}\n")
    (dev / "product_name").write_text("Radeon AI PRO R9700\n")
    if card != "card0":
        continue                                            # card3's sensors: the nested layout, below
    hm = dev / "hwmon0"                                      # card0: the older device/hwmonN layout
    hm.mkdir(exist_ok=True)
    (hm / "name").write_text("amdgpu\n")
    (hm / "temp1_input").write_text(f"{temp}\n")
    (hm / "power1_average").write_text("199870000\n")            # this kernel: average, not input
    (hm / "freq1_label").write_text("sclk\n")
    (hm / "freq1_input").write_text("1180000000\n")
    (hm / "freq2_label").write_text("mclk\n")
    (hm / "freq2_input").write_text("2520000000\n")
(fake / "card1").mkdir(parents=True, exist_ok=True)          # a DRM node with no amdgpu counters
# card3's sensors live in the OTHER layout this box actually runs: device/hwmon/hwmonN, not device/hwmonN.
# Globbing only the flat form is how the Monitor showed a blank temperature, power and clock for weeks on a
# machine whose files read fine (found 2026-11-02: temp1_input 65000, power1_average 205000000 sitting there
# under hwmon/hwmon2 while the page drew "—").
deep = fake / "card3" / "device" / "hwmon" / "hwmon2"
deep.mkdir(parents=True, exist_ok=True)
(deep / "name").write_text("amdgpu\n")
(deep / "temp1_input").write_text("33000\n")
# ...and labelled, because this box's kernel labels all three of its temperature sensors (edge / junction /
# mem), and the headline sensor has to be the junction: measured on the live box, one card's edge ran 9-11 C
# above its neighbours while its junction matched theirs and its GDDR7 ran 10-13 C hotter. temp1 alone cannot
# see that at all.
(deep / "temp1_label").write_text("edge\n")
(deep / "temp2_label").write_text("junction\n")
(deep / "temp2_input").write_text("45000\n")
(deep / "temp2_crit").write_text("110000\n")
(deep / "temp3_label").write_text("mem\n")
(deep / "temp3_input").write_text("41000\n")
(deep / "temp3_crit").write_text("108000\n")
(deep / "temp3_emergency").write_text("113000\n")
(deep / "fan1_input").write_text("4400\n")
(deep / "pwm1").write_text("186\n")
(deep / "power1_average").write_text("199870000\n")
(deep / "power1_cap").write_text("205000000\n")
(deep / "freq1_label").write_text("sclk\n")
(deep / "freq1_input").write_text("1180000000\n")
# and one that refuses to answer: on this box gpu_busy_percent and the whole hwmon set come back EBUSY
# -- with no compute context open as well as with one -- so that is a state the reader has to survive.
# It must read as "not readable", never as "0% busy".
stub = fake / "card5" / "device"
stub.mkdir(parents=True, exist_ok=True)
stub.joinpath("uevent").write_text("DRIVER=amdgpu\nPCI_SLOT_NAME=0000:08:00.0\n")
(stub / "gpu_busy_percent").mkdir()                          # reading it raises, like EBUSY does
(stub / "mem_info_vram_total").write_text(f"{32 * 2**30}\n")

# ------------------------------------------------------------------ the PCI tree the link card reads
# Built the way sysfs actually looks: the devices live in a physical topology under devices/pciNNNN:BB and
# /sys/bus/pci/devices/<bdf> is a symlink into it -- that is how the chain of bridges above a card is found
# without parsing lspci. The fixture carries a four-level chain (endpoint, downstream port, upstream port, root
# port), a second chain that came up x8 on an x16 link, and a root port with no AER files at all.
fakepci = Path("/tmp/r9700-webui-sysfs-pci")
shutil.rmtree(fakepci, ignore_errors=True)
pnodevs = fakepci / "bus" / "pci" / "devices"
pnodevs.mkdir(parents=True)


def pci_dev(parent, bdf, driver="pcieport", speed="32.0 GT/s PCIe", width="16",
            max_speed="32.0 GT/s PCIe", max_width="16", aer=None, state="D0"):
    d = parent / bdf
    d.mkdir(parents=True, exist_ok=True)
    (d / "uevent").write_text(f"DRIVER={driver}\nPCI_SLOT_NAME=0000:{bdf}\n")
    (d / "current_link_speed").write_text(speed + "\n")
    (d / "current_link_width").write_text(width + "\n")
    (d / "max_link_speed").write_text(max_speed + "\n")
    (d / "max_link_width").write_text(max_width + "\n")
    (d / "power_state").write_text(state + "\n")
    for name, rows in (aer or {}).items():
        (d / name).write_text("".join(f"{k} {v}\n" for k, v in rows))
    (pnodevs / bdf).symlink_to(d, target_is_directory=True)     # sysfs links the same way, absolute here
    return d


AER_COR = [("RxErr", 0), ("BadTLP", 0), ("BadDLLP", 0), ("TOTAL_ERR_COR", 0)]
AER_NF = [("DLP", 0), ("TOTAL_ERR_NONFATAL", 0)]
AER_FT = [("DLP", 0), ("TOTAL_ERR_FATAL", 0)]
root_a = pci_dev(fakepci / "devices" / "pci0000:c0", "0000:c0:03.1")          # root port, no AER files here
# chain A idles: the endpoint is runtime-suspended (D3hot) and its upstream port has dropped to Gen1, which
# is what every chain on this box reads between launches (measured 2026-11-03 03:00, nothing running).
up_a = pci_dev(root_a, "0000:c4:00.0", speed="2.5 GT/s PCIe", aer={"aer_dev_correctable":
                                            [("RxErr", 0), ("BadTLP", 24), ("NonFatalErr", 1),
                                             ("TOTAL_ERR_COR", 24)],
                                            "aer_dev_nonfatal": AER_NF, "aer_dev_fatal": AER_FT})
down_a = pci_dev(up_a, "0000:c5:00.0", aer={"aer_dev_correctable":
                                            [("BadTLP", 7), ("TOTAL_ERR_COR", 7)],
                                            "aer_dev_nonfatal": AER_NF, "aer_dev_fatal": AER_FT})
endpoint_a = pci_dev(down_a, "0000:c6:00.0", driver="amdgpu", state="D3hot", aer={"aer_dev_correctable":
                                                                   [("BadTLP", 1), ("TOTAL_ERR_COR", 1)],
                                                                   "aer_dev_nonfatal": AER_NF,
                                                                   "aer_dev_fatal": AER_FT})
root_b = pci_dev(fakepci / "devices" / "pci0000:00", "0000:00:03.1", aer={"aer_dev_correctable": AER_COR,
                                                                          "aer_dev_nonfatal": AER_NF,
                                                                          "aer_dev_fatal": AER_FT})
up_b = pci_dev(root_b, "0000:04:00.0", aer={"aer_dev_correctable": AER_COR,
                                            "aer_dev_nonfatal": AER_NF, "aer_dev_fatal": AER_FT})
down_b = pci_dev(up_b, "0000:05:00.0", aer={"aer_dev_correctable": AER_COR,
                                            "aer_dev_nonfatal": AER_NF, "aer_dev_fatal": AER_FT})
# The firmware's slot table, as this box lays it out: the slot is named at the card's SWITCH UPSTREAM port
# (slot 6 -> 0000:c4:00, slot 8 -> 0000:04:00), never at the GPU endpoint -- so "which slot is this card in" is
# a question about the chain, and answering it from the endpoint's own BDF would find nothing.
slotsroot = fakepci / "bus" / "pci" / "slots"
for slotname, addr in (("6", "0000:c4:00"), ("8", "0000:04:00")):
    sd = slotsroot / slotname
    sd.mkdir(parents=True)
    (sd / "address").write_text(addr + "\n")

endpoint_b = pci_dev(down_b, "0000:06:00.0", driver="amdgpu", width="8",      # came up x8 on an x16 link
                     aer={"aer_dev_correctable": AER_COR, "aer_dev_nonfatal": AER_NF,
                          "aer_dev_fatal": AER_FT})
pci_dev(fakepci / "devices" / "pci0000:02", "0000:07:00.0", driver="nvme")     # not a GPU chain, ignore it
gpus = W.read_gpus(fake)
ck("both hwmon layouts are read (the kernel here uses device/hwmon/hwmonN)",
   any(g["card"] == "card3" and g["temp_c"] == 45.0 and g["power_w"] == 199.87 and g["power_cap_w"] == 205.0
       for g in gpus), str([(g["card"], g["temp_c"], g["power_w"], g.get("power_cap_w")) for g in gpus]))
# The three temperature sensors are read by label, and the headline is the junction -- the limit-bearing,
# fan-relevant one. card0's fixture has no labels at all, which is what an older kernel looks like, and keeps
# temp1 as the headline rather than reporting nothing.
_c3 = next(g for g in gpus if g["card"] == "card3")
ck("temperatures are read by label: junction is temp_c, edge and mem ride along, and the crit limit comes with them",
   _c3["temp_c"] == 45.0 and _c3["temp_edge_c"] == 33.0 and _c3["temp_mem_c"] == 41.0
   and _c3["temp_crit_c"] == 110.0 and _c3["temp_mem_crit_c"] == 108.0
   and _c3["temp_mem_emerg_c"] == 113.0, str(_c3))
ck("an unlabelled kernel still gets its temp1 as the headline",
   gpus[0]["temp_c"] == 61.0 and gpus[0]["temp_junction_c"] is None, str(gpus[0]))
ck("fan rpm and duty ride the payload, because the fan map follows the junction and can be calm while the "
   "memory is the hottest thing on the box",
   _c3["fan_rpm"] == 4400.0 and _c3["pwm"] == 186.0, str(_c3))
ck("only cards with amdgpu counters", [g["card"] for g in gpus] == ["card0", "card3", "card5"],
   str([g["card"] for g in gpus]))
ck("busy, VRAM and temperature read", gpus[0]["busy_pct"] == 87 and gpus[0]["vram_total"] == 32 * 2**30
   and gpus[0]["temp_c"] == 61.0)
ck("card name", gpus[0]["name"] == "Radeon AI PRO R9700")
ck("power read from power1_average", abs(gpus[0]["power_w"] - 199.87) < 1e-6, str(gpus[0]["power_w"]))
ck("sclk and mclk by label, not by index", gpus[0]["sclk_mhz"] == 1180 and gpus[0]["mclk_mhz"] == 2520,
   f"{gpus[0]['sclk_mhz']} / {gpus[0]['mclk_mhz']}")
ck("an unreadable attribute is named, not zeroed", "busy_pct" not in gpus[2]
   and gpus[2]["unread"] == ["gpu_busy_percent"], str(gpus[2].get("unread")))
ck("a card that answers some things still shows", gpus[2]["vram_total"] == 32 * 2**30)
ck("real sysfs is readable without raising", isinstance(W.read_gpus("/sys/class/drm"), list))
ck("the PCI bus id is carried for joining", next(g for g in gpus if g["card"] == "card0")["bus"] == "c3:00.0",
   str(next(g for g in gpus if g["card"] == "card0")["bus"]))

# ---- rocm-smi as the fallback, joined by PCI bus id (opt-in: it opens /dev/kfd, so never automatic) --
smi = fake / "smi"
smi.mkdir(exist_ok=True)
(smi / "rocm-smi").write_text("""#!/bin/sh
cat <<'EOF'
==================== the banner rocm-smi prints before the JSON ====================
{"card0": {"Device Name": "Radeon AI PRO R9700", "PCI Bus": "0000:C3:00.0", "GPU use (%)": "55",
           "VRAM Total Memory (B)": "34208743424", "VRAM Total Used Memory (B)": "7000000000",
           "Temperature (sensor 'edge' 0) (C)": "66", "Average Graphics Package Power (W)": "N/A",
           "Current Clock Frequency (sclk)": "1200", "Current Clock Frequency (mclk)": "2520"},
 "card7": {"Device Name": "Radeon AI PRO R9700", "PCI Bus": "0000:05:00.0", "GPU use (%)": "12",
           "VRAM Total Used Memory (B)": "1000", "Average Graphics Package Power (W)": "43"},
 "card8": {"PCI Bus": "0000:08:00.0", "GPU use (%)": "77"}}
EOF
""")
os.chmod(smi / "rocm-smi", 0o755)
by_bus, err = W.read_smi([str(smi / "rocm-smi")])
ck("rocm-smi JSON read out through its banner", by_bus and err is None, str(err))
ck("joined by PCI bus, not by index", "c3:00.0" in by_bus and "05:00.0" in by_bus, str(sorted(by_bus)))
ck("an N/A answer is dropped, not zeroed", by_bus["c3:00.0"].get("power_w") is None)
ck("an unknown command is an error string, not a crash", W.read_smi([str(smi / "nope")])[1] is not None)
sys_cards = W.read_gpus(fake)
W.merge_smi(sys_cards, by_bus)
c0 = next(g for g in sys_cards if g["card"] == "card0")
ck("the sysfs answer wins where it answered", c0["busy_pct"] == 87 and c0["temp_c"] == 61.0
   and c0["sclk_mhz"] == 1180.0, str({k: c0.get(k) for k in ("busy_pct", "temp_c", "sclk_mhz")}))
ck("rocm-smi fills only the gaps", c0["from_smi"] == [], str(c0["from_smi"]))
stub0 = next(g for g in sys_cards if g["card"] == "card5")
ck("rocm-smi answers what the sysfs refused", stub0["busy_pct"] == 77.0 and stub0["from_smi"] == ["busy_pct"],
   f"{stub0.get('busy_pct')} {stub0.get('from_smi')}")
ck("a card only rocm-smi knows about turns up as its own row",
   any(g["card"] == "card7" and g["busy_pct"] == 12 and "busy_pct" in g["from_smi"] for g in sys_cards),
   str([g["card"] for g in sys_cards]))


# ------------------------------------ (3d) which rank owns which card, and what the driver has faulted on -----
# The 2026-11-15 hunt came down to two questions this page could not answer, and both changed the conclusion:
# is the fault following the RANK or the CARD (answer: the card -- under GPUS=3,0,1,2 the driver still named
# c3:00.0, and the pid it named belonged to Worker_TP1), and has the driver faulted at all this boot (answer: six
# times, and the only place that is written is the kernel journal). Both reads here run against fakes: the test
# must not touch a card, and it must not depend on this machine's journal.
_tmp = Path(tempfile.mkdtemp())
_kfd = _tmp / "kfd"
for _n, _gid, _loc in (("1", 0, 768), ("2", 1, 49920), ("3", 2, 50688)):            # 03:00.0, c3:00.0, c6:00.0
    (_kfd / "topology" / "nodes" / _n).mkdir(parents=True)
    (_kfd / "topology" / "nodes" / _n / "gpu_id").write_text(f"{_gid}\n")
    (_kfd / "topology" / "nodes" / _n / "properties").write_text(
        f"cpu_cores_count 0\npci_class 0x030000\nlocation_id {_loc}\nmax_wavefront_size 32\n")
(_kfd / "topology" / "nodes" / "0").mkdir(parents=True)                       # the CPU node: must be skipped
(_kfd / "topology" / "nodes" / "0" / "properties").write_text("cpu_cores_count 96\nlocation_id 0\n")
for _pid, _gid, _gib in (("591141", 1, 30.9e9), ("591142", 0, 30.9e9), ("591143", 2, 30.9e9)):
    (_kfd / "proc" / _pid).mkdir(parents=True)
    (_kfd / "proc" / _pid / f"vram_{_gid}").write_text(f"{_gib:.0f}\n")
    (_kfd / "proc" / _pid / f"vram_{(_gid + 1) % 3}").write_text("8388608\n")   # P2P scratch on the others
    (_tmp / "proc" / _pid).mkdir(parents=True)
    (_tmp / "proc" / _pid / "cmdline").write_bytes(f"VLLM::Worker_TP{_gid}\x00--arg\x00".encode())
(_tmp / "proc" / "4242").mkdir(parents=True)
(_tmp / "proc" / "4242" / "cmdline").write_bytes(b"/usr/bin/python3\x00tools/soak-mixed-step.py\x00")
ck("a GPU node is its PCI function, and the CPU node is not a card",
   {v["bus"] for v in W.kfd_cards(_kfd).values()} == {"03:00.0", "c3:00.0", "c6:00.0"},
   str([v["bus"] for v in sorted(W.kfd_cards(_kfd).values(), key=lambda x: x["bus"])]))
_h = W.rank_holds(_kfd, proc_root=_tmp / "proc")
ck("rank -> card comes from the record that shows the big VRAM holding, not from the fd list",
   _h and _h[591142]["rank"] == "VLLM::Worker_TP0" and _h[591142]["bus"] == "03:00.0"
   and abs(_h[591142]["gib"] - 28.8) < 0.2, str(sorted((k, v["bus"]) for k, v in (_h or {}).items())))
ck("a process that is not a rank is not reported as one", 4242 not in (_h or {}), str(sorted(_h or {})))
ck("an unreadable KFD tree is None, not an empty 'no ranks'", W.rank_holds(_tmp / "nothing") is None)

# The journal read. Three cases, and the second one is the bug this function shipped with: journalctl's `-A` is
# `--after-boot`, not "lines after the match", so passing it makes journalctl print a usage line and NOTHING on
# stdout. A caller that does not check the exit status then reports a clean zero on a box that faulted six times.
_jr = _tmp / "fakejournal.py"
_jr.write_text(
    "print('''2026-11-15T09:25:56+00:00 h kernel: amdgpu 0000:c3:00.0: [gfxhub] page fault (src_id:0 ring:24)\n"
    "2026-11-15T09:25:56+00:00 h kernel: amdgpu 0000:c3:00.0: [gfxhub] page fault (src_id:0 ring:24)\n"
    "2026-11-15T09:25:56+00:00 h kernel: amdgpu 0000:c3:00.0:  Process python3 pid 565881 thread python3 pid 565881"
    "\n2026-11-15T09:52:00+00:00 h kernel: amdgpu 0000:c6:00.0: [gfxhub] page fault (src_id:0 ring:24)\n"
    "2026-11-15T09:52:00+00:00 h kernel: amdgpu 0000:c6:00.0:  Process python3 pid 591142 thread python3 pid 591142"
    "''')")
_fl = W.kernel_faults((sys.executable, str(_jr)))
ck("faults counted per PCI function, and the pid line that follows is paired with its fault",
   _fl["total"] == 3 and _fl["by_card"] == {"c3:00.0": 2, "c6:00.0": 1}
   and _fl["last"]["pid"] == 591142 and _fl["last"]["card"] == "c6:00.0", str(_fl))
ck("lines and events are both reported: one crash can log several faults, and neither number alone is honest "
   "(measured on the box: 11 lines across 8 events since boot)",
   _fl["events"] == 2, str(_fl))
# The ledger in setup.py and the page in webui.py read the SAME journal. Two parsers over one text is exactly how
# a "the page says 0 and the ledger says 8" argument starts, so they are held against each other on one fixture
# rather than trusted to drift together quietly.
import importlib.util as _ilu                                        # noqa: E402
_sspec = _ilu.spec_from_file_location("r9700_setup_ledger", str(Path(ROOT) / "setup.py"))
_SL = _ilu.module_from_spec(_sspec)
_sspec.loader.exec_module(_SL)                                       # defs and constants only
_fl2 = _SL.kernel_fault_events(command=(sys.executable, str(_jr)))
ck("the ledger's fault parser and the Monitor's fault parser agree on one journal: same line count, same "
   "per-card counts, same distinct events",
   _fl2["total"] == _fl["total"] and _fl2["by_card"] == _fl["by_card"]
   and len({(e["at"], e["card"]) for e in _fl2["events"]}) == _fl["events"],
   f'page {_fl["total"]}/{_fl["by_card"]} vs ledger {_fl2["total"]}/{_fl2["by_card"]}')
ck("and a failed journal read is an error in both, so neither side can render 'cannot look' as 'nothing wrong'",
   _SL.kernel_fault_events(command=("sh", "-c", "exit 1"))["total"] is None
   and _SL.hw_verdict(_SL.kernel_fault_events(command=("sh", "-c", "exit 1"))) is None,
   str(_SL.kernel_fault_events(command=("sh", "-c", "exit 1")))[:80])

# The standing hardware alert, read from where setup.py writes it. Three states, and the middle one is the one
# that has burned this box before: no file is genuinely "no alert", while an unreadable file is NOT "no alert".
_acase = _tmp / "alert"
_acase.mkdir()
(_acase / "ALERT.json").write_text(json.dumps({
    "at": time.time() - 3600, "card": "c3:00.0", "count": 6, "window_s": 7 * 86400,
    "what": "6 driver page faults on 0000:c3:00.0 within 7 d", "do": "swap the card and watch the faults"}))
_a = W.live_alert(str(_acase / "ALERT.json"))
ck("a standing alert arrives with its card, its count and its AGE -- 'raised 6 times' and 'raised 6 times in the "
   "last hour' are different sentences",
   _a["card"] == "c3:00.0" and _a["count"] == 6 and 3500 < _a["age_s"] < 3700, str(_a)[:120])
ck("no alert file is 'no alert', not an error -- the normal state must not look like a fault in the reader",
   W.live_alert(str(_tmp / "nothing-here")) is None)
(_acase / "broken.json").write_text("{not json")
ck("an alert file that cannot be parsed is None PLUS an error, never a bare None",
   (lambda r: r is None or (r.get("error") and "cannot read" in r["error"]))(W.live_alert(str(_acase / "broken.json"))),
   str(W.live_alert(str(_acase / "broken.json")))[:90])
ck("and the page gets both fields, so 'no alert' and 'the alert could not be read' are distinguishable there too",
   '"alert"' in src and "payload[\"alert\"]" in src and "alert_error" in src,
   "payload fields for the standing alert")
# -- the alert channel: a webhook set from the About page, and the robot's own answer -------------------
# The card and the sender share one implementation (serve/notify.py) because the alert is RAISED by the supervisor
# and CONFIGURED/TESTED in the page process. What these checks hold apart: no channel, an unreadable channel file,
# a robot that took the POST and refused it, and a robot that accepted it. "Configured" is not "working", and only
# the robot's errcode tells them apart.
N = W.NOTIFY
ck("the notifier is one importable file (serve/notify.py), not a copy in each program",
   N is not None and all(hasattr(N, k) for k in ("validate", "save", "load", "mask", "build", "post", "remember",
                                                 "last", "KEYWORD")), str(N))
ck("a webhook is refused BEFORE it is sent when it is not https, not a DingTalk robot, or has no access_token -- "
   "half a URL pasted out of a chat window is an everyday accident, and POSTing a secret in the clear is not a "
   "thing a typo should be allowed to do",
   N.validate("https://oapi.dingtalk.com/robot/send?access_token=abc")[0] is True
   and "clear" in N.validate("http://oapi.dingtalk.com/robot/send?access_token=abc")[1]
   and "not a DingTalk robot" in N.validate("https://example.com/robot/send?access_token=abc")[1]
   and "access_token" in N.validate("https://oapi.dingtalk.com/robot/send")[1]
   and N.validate("")[0] is False)
ck("loopback is the one exempt host, and only because that POST crosses no wire -- it is what lets this suite run "
   "a fake robot and read the body it was handed instead of trusting a mock",
   N.validate("http://127.0.0.1:9/robot/send?access_token=x")[0] is True)
_npath = _tmp / "notify" / "notify.json"
_mode = N.save(_npath, {"webhook": "https://oapi.dingtalk.com/robot/send?access_token=SECRETV",
                        "keyword": "R9700", "at_users": ["u1"], "at_mobiles": ["18000000000"], "is_at_all": False})
_cfg, _err = N.load(_npath)
ck("the channel file is 0600: it is a bearer credential for a group, so a readable repo would be the right to post "
   "to that group",
   _mode == 0o600 and _err is None and _cfg["webhook"].endswith("SECRETV"), oct(_mode))
ck("mask() is the only form a page may see: host and path, the token withheld, and MOBILES COUNTED rather than "
   "listed -- a phone number on a status page is a second leak",
   (lambda m: m["host"] == "oapi.dingtalk.com" and m["token"] == "withheld" and "SECRETV" not in json.dumps(m)
    and "18000000000" not in json.dumps(m) and m["at_mobiles_n"] == 1 and m["at_users_n"] == 1)(N.mask(_cfg)))
(_tmp / "notify" / "broken.json").write_text("{not json")
(_tmp / "notify" / "noweb.json").write_text(json.dumps({"keyword": "R9700"}))
ck("load() keeps the states apart: no file is 'not configured' (no error), while an unparseable file and a file "
   "with no webhook in it are both errors -- an operator who just clicked Save deserves to be told the save did "
   "not land where the sender reads",
   N.load(_tmp / "notify" / "none.json") == (None, None)
   and N.load(_tmp / "notify" / "broken.json")[0] is None and "not JSON" in N.load(_tmp / "notify"
                                                                                  / "broken.json")[1]
   and N.load(_tmp / "notify" / "noweb.json")[0] is None and "no webhook" in N.load(_tmp / "notify"
                                                                                   / "noweb.json")[1])
_t, _body = N.build({"card": "c3:00.0", "count": 6, "window_s": 7 * 86400,
                     "what": "6 driver page faults on 0000:c3:00.0 within 7 d",
                     "do": "swap this card with a neighbour and see whether the faults move with it",
                     "cards": {"c3:00.0": 6}, "families": {"read / SQC (data) / ring 24": 6},
                     "session": "r9700-native", "log": "/home/jiulu/logs/setup-132052.log"})
ck("every message carries the robot's keyword in the TITLE and in the BODY: the filter drops anything without it "
   "and answers with a JSON errcode that reads like a network hiccup unless someone made it a rule",
   N.KEYWORD in _t and _body.startswith(f"### {N.KEYWORD}"), _t)
ck("the phone says what the page says: the two sentences (what was counted, and the physical action), the "
   "per-card counts and the fault shapes -- not just the word 'alert'",
   "0000:c3:00.0" in _body and "swap this card" in _body and "read / SQC (data) / ring 24" in _body
   and "r9700-native" in _body, _body[:200])
_big = N.build({"card": "c3:00.0", "count": 6, "what": "x" * 4000, "do": "swap"})[1]
ck("a body the robot would truncate is truncated OUT LOUD, with the pointer to the full claim on the box",
   len(_big) <= N.BODY_LIMIT and "truncated" in _big and "ALERT.json" in _big, f"{len(_big)} chars")
ck("a test message says it is a test -- a channel check at 03:00 must not read as a new incident",
   "not a new fault" in N.build({"card": "c3:00.0", "count": 0}, test=True)[1])


class FakeRobot(BaseHTTPRequestHandler):
    """A DingTalk robot on loopback, so the send path is tested with bytes rather than a mock: it records the body
    it was given and answers with the errcode the case is about. 310000 is the real code for "the security keyword
    is not in the message", and a notifier that treats HTTP 200 as success would call that a delivery."""
    errcode, errmsg, got, hits = 0, "ok", None, 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        FakeRobot.got = json.loads(self.rfile.read(n) or b"{}")
        FakeRobot.hits += 1
        FakeRobot.path = self.path
        out = json.dumps({"errcode": FakeRobot.errcode, "errmsg": FakeRobot.errmsg}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


_rv = ThreadingHTTPServer(("127.0.0.1", 0), FakeRobot)
threading.Thread(target=_rv.serve_forever, daemon=True).start()
ROBOT_URL = f"http://127.0.0.1:{_rv.server_address[1]}/robot/send?access_token=SECRETV"
_res = N.post({"webhook": ROBOT_URL, "keyword": "R9700", "at_users": ["u1"], "at_mobiles": ["180x"]},
              {"card": "c3:00.0", "count": 6, "what": "6 faults", "do": "swap the card"})
ck("a send the robot accepted is reported as sent, with the robot's own answer attached",
   _res["sent"] is True and _res["errcode"] == 0, json.dumps(_res)[:160])
ck("the body it was handed is what the card shows: markdown, the keyword in title and text, and the @ lists the "
   "operator typed",
   FakeRobot.got["msgtype"] == "markdown" and N.KEYWORD in FakeRobot.got["markdown"]["title"]
   and N.KEYWORD in FakeRobot.got["markdown"]["text"] and FakeRobot.got["at"]["atUserIds"] == ["u1"]
   and FakeRobot.got["at"]["atMobiles"] == ["180x"] and FakeRobot.got["at"]["isAtAll"] is False,
   json.dumps(FakeRobot.got)[:220])
FakeRobot.errcode, FakeRobot.errmsg = 310000, "keywords not in content"
_res2 = N.post({"webhook": ROBOT_URL, "keyword": "wrong"}, {"card": "c3:00.0", "count": 6, "what": "x", "do": "y"})
ck("HTTP 200 with a non-zero errcode is NOT a delivery -- the keyword filter answers this way, and a ledger line "
   "saying 'sent' would record a ping nobody got",
   _res2["sent"] is False and _res2["errcode"] == 310000 and "keyword" in _res2["error"].lower(),
   json.dumps(_res2)[:200])
FakeRobot.errcode, FakeRobot.errmsg = 0, "ok"
_res3 = N.post({"webhook": "http://127.0.0.1:1/robot/send?access_token=x"}, {"card": "c3", "count": 1})
ck("a robot that is not there is an error naming its type, not a silent None",
   _res3["sent"] is False and bool(_res3["error"]), json.dumps(_res3)[:160])
ck("and no send result ever carries the webhook: these rows go into alerts.jsonl and onto a page",
   "SECRETV" not in json.dumps(_res) and "SECRETV" not in json.dumps(_res2), json.dumps(_res)[:120])
_res_at = N.remember(_tmp / "notify" / "notify-last.json", _res, N.mask(_cfg))
ck("the last attempt is recorded where a page can read it, masked -- 'is this channel working?' is answered by an "
   "attempt, not by the channel file being present",
   _res_at["result"]["sent"] is True and _res_at["channel"]["token"] == "withheld"
   and N.last(_tmp / "notify" / "notify-last.json")["result"]["errcode"] == 0
   and N.last(_tmp / "notify" / "nothing-here.json") is None, json.dumps(_res_at)[:160])
ck("a channel with no webhook is refused before the POST rather than reporting a send that never happened",
   (lambda r: r["sent"] is False and "webhook" in r["error"])(N.post({}, {"card": "c3", "count": 1})))
ck("the channel and its last-attempt file are configurable per process (--notify / --notify-last), so the suite "
   "and any second box can point them somewhere else without editing the sender",
   "--notify" in src and "R9K_NOTIFY" in src and '"notify": a.notify' in src and '"notify_last": a.notify_last'
   in src, "the notify paths are cfg, not constants")
ck("a journalctl that failed is an error, never a zero (the -A mistake read as 'no faults today')",
   (lambda r: r["total"] is None and "exited 1" in r["error"])(
       W.kernel_faults(("sh", "-c", "echo 'journalctl: invalid option -- A' >&2; exit 1"))),
   str(W.kernel_faults(("sh", "-c", "echo 'journalctl: invalid option -- A' >&2; exit 1"))))
ck("a journal that cannot be run at all is an error too", (lambda r: r["total"] is None and r["error"])(
    W.kernel_faults((str(_tmp / "no-such-journalctl"),))))
ck("an empty journal is a real zero", W.kernel_faults((sys.executable, "-c", "pass"))["total"] == 0)
ck("each event carries a parseable epoch and a stamp that is only the stamp (journalctl's -o short-iso puts the "
   "host on the same line, and an unparseable stamp cannot be attributed to a launch)",
   all(e["epoch"] is not None for e in _fl["list"]) and not any(" " in e["at"] for e in _fl["list"]),
   str([e["at"] for e in _fl["list"]]))
# Whose faults are these? A [gfxhub] page fault is a rank dying, so the faults of a launch that is over describe
# a machine that no longer exists -- counting them forever on the card is how a badge gets ignored. The split is
# against the launch's start, taken as the EARLIEST evidence there is (launch_anchor).
from datetime import datetime  # noqa: E402
_anchor = datetime.fromisoformat("2026-11-15T09:30:00+00:00").timestamp()
_w = W.fault_window(_fl, _anchor)
ck("faults split into this launch and earlier this boot, per card",
   _w["now"]["events"] == 1 and _w["now"]["by_card"] == {"c6:00.0": 1}
   and _w["earlier"]["total"] == 2 and _w["earlier"]["events"] == 1
   and _w["earlier"]["by_card"] == {"c3:00.0": 2}, str(_w))
ck("no anchor means no split, and no split must never be rendered as a clean launch",
   W.fault_window(_fl, None)["now"] is None and W.fault_window(_fl, None)["earlier"] is None)
_jr2 = _tmp / "fakewriter.py"
_jr2.write_text("print('Nov 15 09:52:00 kernel: amdgpu 0000:c3:00.0: [gfxhub] page fault')")  # short form, no ISO
_w2 = W.fault_window(W.kernel_faults((sys.executable, str(_jr2))), _anchor)
ck("a stamp this build cannot parse is counted as unattributed rather than filed on one side",
   _w2["unattributed"] == 1 and _w2["now"]["events"] == 0 and _w2["earlier"]["total"] == 0, str(_w2))
_log = _tmp / "setup-132052.log"
_log.write_text("x")
_log_ctime = os.stat(_log).st_ctime
ck("the launch anchor is the earliest evidence there is: the launch's own log file wins over a page that started "
   "in the middle of it (st_ctime of a log the recipe just created IS its start)",
   W.launch_anchor({"log": str(_log)}, _log_ctime + 3600) == _log_ctime, str(W.launch_anchor({"log": str(_log)}, _log_ctime + 3600)))
ck("and with no log named, the page's own start is the anchor", W.launch_anchor({}, _anchor) == _anchor)
ck("a missing log file does not become a zero-length anchor", W.launch_anchor({"log": "/no/such"}, _anchor) == _anchor)

# The four-way state, from the two facts the sidecar can see without the engine answering. "Wedged" is the one
# that was missing: on 2026-11-15 the launch died, three ranks went on holding ~32 GiB each, and the record and
# the page both described a healthy machine for 26 minutes.
_holds = {1: {"gib": 28.8}, 2: {"gib": 28.8}, 3: {"gib": None}}
ck("alive", W.engine_state(200, _holds) == ("alive", 2))
ck("a launch that has never answered is loading, not dead",
   W.engine_state(None, {}) == ("loading", 0))
ck("silent with ranks still holding is wedged", W.engine_state(503, _holds) == ("wedged", 2))
ck("silent with nothing left holding is over", W.engine_state(503, {}) == ("dead", 0))


# ------------------------------------------------------------------ (4) end to end ---------------
class FakeVLLM(BaseHTTPRequestHandler):
    """A stand-in serve: /health, /v1/models, /metrics with moving counters, and a streaming and a
    non-streaming completion."""
    n_metrics = 0
    n_version = 0

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, "")
        elif self.path == "/v1/models":
            self._send(200, json.dumps({"object": "list", "data": [
                {"id": "Qwen3.8", "object": "model", "max_model_len": 32768}]}))
        elif self.path == "/metrics":
            FakeVLLM.n_metrics += 1
            self._send(200, METRICS if FakeVLLM.n_metrics == 1 else METRICS2, "text/plain")
        elif self.path == "/version":
            FakeVLLM.n_version += 1
            self._send(200, json.dumps({"version": "0.99.99"}), "application/json")
        else:
            self._send(404, json.dumps({"error": {"message": "no " + self.path}}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if body.get("boom"):
            self._send(500, json.dumps({"error": {"message": "engine is gone"}}))
        elif body.get("slow"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(4):
                self.wfile.write(("data: " + json.dumps({"id": "chatcmpl-slow",
                                                          "choices": [{"index": 0, "delta": {"content": f" s{i}"}}]})
                                  + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.12)                      # a stream that arrives over time, on purpose
            self.wfile.write(('data: ' + json.dumps({"id": "chatcmpl-slow", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4}}) + "\n\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()
            self.close_connection = True              # no length, no chunking: the body ends at the socket
        elif body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, tok in enumerate(["Hello", " there", "!"]):
                self.wfile.write(("data: " + json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk",
                                                         "choices": [{"index": 0, "delta": {"content": tok}}]})
                                  + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.02)
            self.wfile.write(('data: ' + json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk",
                                                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                                     "usage": {"prompt_tokens": 12, "completion_tokens": 3}})
                              + "\n\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()
        else:
            self._send(200, json.dumps({"id": "chatcmpl-2", "object": "chat.completion",
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"},
                                                     "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 7, "completion_tokens": 1}}))


up = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
up_port = up.server_address[1]
threading.Thread(target=up.serve_forever, daemon=True).start()


_jsid = iter(range(1000))


def sidecar(mode="proxy", key="", keep=50, journal=None, notify=None, notify_last=None):
    # Each instance gets its own journal file: two sidecars sharing one path would replay each other's rows,
    # which is the confusion the launch avoids by naming the file after the port it serves.
    _nid = next(_jsid)
    jp = journal or f"/tmp/r9700-webui-journal-{mode}-{_nid}.jsonl"
    if journal is None:
        Path(jp).unlink(missing_ok=True)                    # a named journal is reused on purpose
    cfg = {"port": 0, "bind": "127.0.0.1", "upstream": f"http://127.0.0.1:{up_port}", "mode": mode, "key": key, "poll": 0.2,
           "keep": keep, "meta": "", "gpus": str(fake), "pci": str(pnodevs), "journal": jp, "smi": None,
           # The two watchdog reads point at fakes here: the test holds no card and must not depend on this
           # machine's kernel journal. journal_cmd False is also the state the page has to render honestly --
           # "unknown", not "0 faults".
           "kfd": str(_kfd), "journal_cmd": False,
           # The alert channel is a file the page WRITES. Left at its default it would be this repo's real
           # .r9700-state/notify.json -- a test run would overwrite the box's live webhook -- so every instance
           # gets its own pair under /tmp.
           "notify": notify or f"/tmp/r9700-webui-notify-{mode}-{_nid}.json",
           "notify_last": notify_last or f"/tmp/r9700-webui-notify-last-{mode}-{_nid}.json",
           "timeout": 10.0, "verbose": False, "version": "test"}
    hub, srv = W.build(cfg)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return hub, srv, srv.server_address[1]


def call(port, path, body=None, key=None, raw_stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {key}"} if key else {})})
    with urllib.request.urlopen(req, timeout=15) as r:
        data = r.read()
        return r.status, (data if raw_stream else json.loads(data or b"null"))


# A fresh journal for the running sidecar, or every run of this file would replay the last run's rows and the
# counts below would be about a launch that happened an hour ago.
MAIN_JOURNAL = "/tmp/r9700-webui-journal-main.jsonl"
Path(MAIN_JOURNAL).unlink(missing_ok=True)
hub, srv, port = sidecar("proxy", journal=MAIN_JOURNAL)
time.sleep(0.6)                                            # let the poll threads land a window

status, body = call(port, "/healthz")
ck("healthz", status == 200 and body["ok"] and body["upstream_reachable"], str(body))

status, s = call(port, "/api/status")
ck("the header's version: a typed --version wins and says so; with nothing typed the number comes from the "
   "ENGINE's /version -- a sidecar can outlive the venv it was started against, and a version it remembered is "
   "how 'is this the new build' gets answered wrong",
   W.engine_version("test", '') == {"vllm_version": "test", "version_src": "cmdline"}
   and W.engine_version("", '{"version": "0.99.99"}') == {"vllm_version": "0.99.99",
                                                          "version_src": "engine /version"}
   and (s.get("engine") or {}).get("version_src") == "cmdline", str(s.get("engine")))
ck("and an engine with no /version route at all (older vLLM: a 404 with an error body) gives no version rather "
   "than a version made out of the error message",
   W.engine_version("", '{"detail":"Not Found"}') == {} and W.engine_version("", "") == {})
ck("status reads the engine", s["reachable"] and s["model_name"] == "Qwen3.8", str(s)[:120])
ck("the status payload carries the context-size block beside the rates, over the rows THIS list holds -- the "
   "engine enforces no length policy, so the client's own cap is the knob, and it can only be picked from what "
   "each size costs",
   isinstance(s.get("lengths"), dict) and sum(s["lengths"]["prompt"]["bands"]) == s["lengths"]["prompt"]["n"]
   and s["lengths"]["prompt"]["n"] + s["lengths"]["no_usage"] == s["lengths"]["rows"],
   str(s.get("lengths"))[:200])
ck("and the uncached half never silently includes rows whose cached count is missing: they are counted apart",
   (lambda L: L["uncached"]["n"] + L["cached_unknown"] == L["rows"])(s["lengths"]), str(s["lengths"])[:200])
ck("status carries config labels", s["config"].get("block_size") == "1088")
# -- the alert-channel endpoint: what the About page's form writes, and what it must never write back ----
_npath_ep = "/tmp/r9700-webui-notify-endpoint.json"
_nlast_ep = "/tmp/r9700-webui-notify-endpoint-last.json"
for _p in (_npath_ep, _nlast_ep):
    Path(_p).unlink(missing_ok=True)
_hubn, _srvn, portN = sidecar("observe", notify=_npath_ep, notify_last=_nlast_ep)
time.sleep(0.4)
_ntv = call(portN, "/api/notify")[1]
ck("GET /api/notify answers the masked channel, the last attempt, and the token the form must echo",
   _ntv["configured"] is False and _ntv["token"] and _ntv["last"] is None and _ntv["error"] is None,
   str(_ntv)[:180])
ck("the status payload carries the same masked view, so the Monitor can say whether a standing claim has a "
   "channel at all (a red card with no channel is a claim nobody was told about)",
   (call(portN, "/api/status")[1].get("notify") or {}).get("configured") is False
   and "token" not in json.dumps(call(portN, "/api/status")[1].get("notify") or {}),
   str(call(portN, "/api/status")[1].get("notify"))[:180])
try:
    call(portN, "/api/notify", {"webhook": ROBOT_URL})
    ck("POST without the page's write token is refused", False, "the request was accepted")
except urllib.error.HTTPError as e:
    ck("POST without the page's write token is refused -- the token is not authentication (anyone who can load the "
       "page can read it); it is what stops a form posted by some OTHER page in the same browser",
       e.code == 403, f"HTTP {e.code}")
try:
    call(portN, "/api/notify", {"token": _ntv["token"], "webhook": "https://example.com/robot/send?access_token=x"})
    ck("a webhook that fails validation is refused", False, "the request was accepted")
except urllib.error.HTTPError as e:
    _eb = json.loads(e.read() or b"{}")
    ck("and the refusal says WHY in words an operator can act on, because the form is the only feedback they get",
       e.code == 400 and "dingtalk" in (_eb.get("error") or {}).get("message", "").lower(), str(_eb)[:180])
# Two live hubs in one process. This used to be a silent trap: `hub` is a CLASS attribute on the handler, so the
# LAST build() answered on every socket -- the observe instance below would have served the proxy's port with its
# own (empty) request list, its own key and its own journal.
call(port, "/v1/chat/completions", {"model": "Qwen3.8", "messages": [{"role": "user", "content": "hub split"}]})
_pr = call(port, "/api/requests")[1]
_ob = call(portN, "/api/requests")[1]
ck("a hub built later does not take over an earlier hub's socket: each port answers with ITS OWN records",
   _pr["mode"] == "proxy" and _ob["mode"] == "observe" and len(_pr["requests"]) >= 1 and not _ob["requests"],
   f"proxy {_pr['mode']}/{len(_pr['requests'])} rows, notify port {_ob['mode']}/{len(_ob['requests'])} rows")
_hits0 = FakeRobot.hits
_st, _r = call(portN, "/api/notify", {"token": _ntv["token"], "webhook": ROBOT_URL, "keyword": "R9700",
                                      "at_users": "u1, u2", "at_mobiles": ["180x"], "test": True})
ck("Save and Send test writes the channel 0600 and reports the robot's OWN answer -- not the file's existence",
   _st == 200 and _r["mode"] == "0o600" and (_r.get("sent") or {}).get("sent") is True
   and FakeRobot.hits == _hits0 + 1 and oct(os.stat(_npath_ep).st_mode & 0o777) == "0o600", str(_r)[:220])
ck("the @ lists come from a comma string as well as a list: a form field is a string and the robot wants a list",
   FakeRobot.got["at"]["atUserIds"] == ["u1", "u2"] and FakeRobot.got["at"]["atMobiles"] == ["180x"],
   json.dumps(FakeRobot.got["at"]))
ck("the response and the page view are masked while the file on disk keeps the credential: a saved secret must "
   "not be readable back out of an endpoint",
   "SECRETV" not in json.dumps(_r) and "SECRETV" not in json.dumps(call(portN, "/api/notify")[1])
   and json.loads(Path(_npath_ep).read_text())["webhook"].endswith("SECRETV"), str(_r)[:180])
_ntv2 = call(portN, "/api/notify")[1]
ck("after a send the page can answer 'does the channel work?' from the recorded attempt",
   _ntv2["configured"] is True and (_ntv2["last"] or {}).get("result", {}).get("sent") is True
   and str(_ntv2["channel"]["host"]).startswith("127.0.0.1"), str(_ntv2)[:200])
FakeRobot.errcode, FakeRobot.errmsg = 310000, "keywords not in content"
_st2, _r2 = call(portN, "/api/notify", {"token": _ntv2["token"], "test": True})
ck("a test with the webhook field EMPTY re-checks the STORED channel -- an operator should not have to paste the "
   "secret out of a chat window to find out it is broken",
   _st2 == 200 and (_r2.get("sent") or {}).get("sent") is False
   and "keyword" in (_r2["sent"]["error"] or "").lower(), str(_r2)[:220])
ck("and the refusal is what the page will keep showing, in the recorded attempt",
   (call(portN, "/api/notify")[1]["last"] or {}).get("result", {}).get("errcode") == 310000,
   str(call(portN, "/api/notify")[1]["last"])[:200])
FakeRobot.errcode, FakeRobot.errmsg = 0, "ok"
_st3, _r3 = call(portN, "/api/notify", {"token": _ntv2["token"], "clear": True})
ck("Clear removes the channel, and the alert stays on the page and in the ledger either way",
   _st3 == 200 and _r3.get("cleared") is True and not Path(_npath_ep).exists()
   and call(portN, "/api/notify")[1]["configured"] is False, str(_r3)[:160])
try:
    call(portN, "/api/notify", {"token": _ntv2["token"], "test": True})
    ck("testing a channel that was just cleared is refused rather than reported as sent", False, "accepted")
except urllib.error.HTTPError as e:
    _eb2 = json.loads(e.read() or b"{}")
    ck("testing a channel that does not exist is a 400 that says so",
       e.code == 400 and "webhook" in (_eb2.get("error") or {}).get("message", "").lower(), str(_eb2)[:160])
ck("the write endpoint is this process's own and is never relayed to the serve (a POST of a webhook to the "
   "inference port would be a 404 nobody reads)",
   'if path == "/api/notify":' in src and "return self.notify_write()" in src
   and src.index("return self.notify_write()") < src.index("def forward(self, method)"),
   "do_POST routes /api/notify locally")
# The watchdog row's inputs, in the payload the page reads. The engine is answering here, so the state is alive;
# the fault read is switched off, and it has to arrive as an error rather than as a zero -- "no faults" is a
# claim about the hardware and this build made no measurement.
ck("the payload answers the engine-state question", s.get("engine_state") == "alive", str(s.get("engine_state")))
ck("and a switched-off journal read arrives as unknown, not as zero faults",
   s.get("faults") and s["faults"]["total"] is None and bool(s["faults"]["error"]), str(s.get("faults")))
ck("ranks the driver reports as holding the GPUs are counted, not assumed",
   s.get("ranks_holding") == 0, str(s.get("ranks_holding")))
# The card badges read `faults_launch` (the launch being described), never `faults` (the boot). With the journal
# read switched off both are None, and None is what lets the page say "unknown" instead of lighting up nothing.
ck("cards carry both fault numbers, boot-level and launch-level, so the page can choose which to be loud about",
   all("faults" in g and "faults_launch" in g for g in s["gpus"]),
   str([(g.get("faults"), g.get("faults_launch")) for g in s["gpus"]]))
ck("status carries cards, delivered in chassis order and numbered",
   len(s["gpus"]) == 3 and any(g["card"] == "card0" and g["busy_pct"] == 87 for g in s["gpus"])
   and [g["pos"] for g in s["gpus"]] == [1, 2, 3]          # 1-based, and the delivered order IS slot order
   and s["gpus"] == sorted(s["gpus"], key=lambda g: W.slot_key(g.get("slot"), g.get("bus"))),
   str([(g.get("pos"), g.get("slot"), g.get("card")) for g in s.get("gpus", [])])[:160])
# Was `s["gpus"][0]["busy_pct"] == 87`: position-dependent, and the order is no longer enumeration order.
# A card's identity is its bus/card name -- which is also how the history ring is aligned.
ck("the payload carries the chassis mapping the page prints (slot, driver name, GPU bus, chain)",
   [(m["pos"], m["slot"], m["bus"]) for m in s.get("slot_map", [])] == [(1, "6", "c6:00.0"), (2, "8", "06:00.0")]
   and all(m["chain"] for m in s["slot_map"])
   and s["slot_map"][0]["slot_at"] == "0000:c4:00.0"
   # `card` may be None when the DRM tree and the PCI tree do not overlap (as in these fixtures): the page
   # prints "unnamed" rather than inventing a driver name for a chain it cannot match.
   and all(m["card"] is None or isinstance(m["card"], str) for m in s["slot_map"]),
   str(s.get("slot_map"))[:200])
# The on-demand perception layer (diarize / asr / tts) owns no port between files, so its live numbers ARE its
# run ledger, and this payload is the only way the Monitor on the engine's port can show them. What has to stay
# true: the summary rides /api/status (the page already polls that), it is aggregated by the same module
# serve/percept-watch.py uses (two aggregations of one file are two claims), and the engine being unreachable
# does not take it away -- the CPU layer does not depend on the GPU one.
ck("the payload carries the perception layer's 24 h ledger summary",
   isinstance(s.get("perception"), dict)
   and all(k in s["perception"] for k in ("runs_24h", "fail_24h", "per_engine", "escalated_24h",
                                          "vad_24h", "langs_24h", "journal")),
   str(s.get("perception"))[:200])
import tempfile as _tfp
with _tfp.TemporaryDirectory() as _d:
    _led = os.path.join(_d, "percept-runs.jsonl")
    with open(_led, "w", encoding="utf-8") as _fh:
        _fh.write(json.dumps({"ts": time.time(), "task": "asr", "rc": 0, "rt": 2.0, "audio_s": 10.0,
                              "wall_s": 5.0, "engine": "auto", "engine_final": "aed", "escalated": 1,
                              "vad": "0", "langs": "yue"}) + "\n")
    _keepj = W.PERCEPT_JOURNAL
    W.PERCEPT_JOURNAL = _led
    try:
        _pv = W.perception_view()
    finally:
        W.PERCEPT_JOURNAL = _keepj
    ck("and it reads THAT ledger: the engine that answered, the escalation, the VAD choice, the tags",
       _pv["runs_24h"] == 1 and _pv["per_engine"]["aed"]["runs"] == 1
       and _pv["escalated_24h"] == 1 and _pv["vad_24h"] == {"0": 1}
       and list(_pv["langs_24h"]) == [("yue", 1)],      # Counter.most_common gives tuples; JSON gives lists
       str(_pv)[:220])
    W.PERCEPT_JOURNAL = os.path.join(_d, "never-written.jsonl")
    try:
        _p0 = W.perception_view()
    finally:
        W.PERCEPT_JOURNAL = _keepj
    ck("a box that has never run the layer gets zero and a path, not a card of dashes",
       _p0["runs_24h"] == 0 and "stats_error" not in _p0 and _p0["journal"].endswith("never-written.jsonl"),
       str(_p0)[:200])
# Per-card history, so a card's busy% and VRAM are waveforms like everything else. Two things the test
# insists on: the ring is capped (a page open for a day must not grow the payload), and a card that refuses
# to answer (the fixture's card5, standing in for EBUSY on a live box) is a null in the ring, not a 0 --
# otherwise a card that stops answering plots as a card that went idle.
_gh = s["gpus_history"]
ck("per-card history rides along, capped at the same ring",
   _gh and all(len(e["cards"]) == 3 for e in _gh) and len(_gh) <= W.HIST,
   f"{len(_gh)} samples x {len(_gh[0]['cards']) if _gh else 0} cards (HIST={W.HIST})")
ck("a card that refuses sysfs reads is a gap in its own waveform, not a zero",
   all(c["busy_pct"] is None for e in _gh for c in e["cards"] if c["card"] == "card5")
   and any(c["busy_pct"] == 87 for e in _gh for c in e["cards"] if c["card"] == "card0"),
   str(_gh[-1]["cards"]) if _gh else "no history")
ck("the slot carries the leak question too (vram_used, and the card's own total)",
   all(k in _gh[-1]["cards"][0] for k in ("vram_used", "vram_total", "bus", "sclk_mhz")), str(_gh[-1]["cards"][0]))
# The thermal sensors ride the ring too, which is what the per-card W and °C waves are drawn from.
ck("temperature, power and the card's power cap ride the ring",
   all(k in _gh[-1]["cards"][0] for k in ("temp_c", "power_w", "power_cap_w")), str(_gh[-1]["cards"][0]))

# ---- PCIe: the link the cards hang off. Byte counters answer N/A on these cards, so what is collected is
# negotiated link state and the kernel's AER error counters -- and the incident's evidence.
_pc = W.read_pcie(pnodevs)
_ck_ch = {c["bus"]: c for c in _pc}
ck("PCIe chains walk the sysfs topology: endpoint, downstream port, upstream port, root port",
   len(_pc) == 2 and [d["bdf"] for d in _ck_ch["c6:00.0"]["devices"]]
   == ["0000:c6:00.0", "0000:c5:00.0", "0000:c4:00.0", "0000:c0:03.1"],
   str([(c["bus"], [d["bdf"] for d in c["devices"]]) for c in _pc]))
ck("only GPU endpoints start a chain (an nvme on the box is not one)",
   set(_ck_ch) == {"c6:00.0", "06:00.0"}, str(sorted(_ck_ch)))
ck("multi-digit AER counts parse -- 24 BadTLP is exactly the number that matters on the live box",
   _ck_ch["c6:00.0"]["devices"][2]["cor"] == 24
   and _ck_ch["c6:00.0"]["devices"][2]["notable"].get("BadTLP") == 24,
   str(_ck_ch["c6:00.0"]["devices"][2]))
ck("a bridge whose AER files are missing reads as unknown, never as zero",
   _ck_ch["c6:00.0"]["devices"][3]["cor"] is None, str(_ck_ch["c6:00.0"]["devices"][3]))
ck("a link that came up x8 on an x16 lane is flagged, and the chain reports its weakest link",
   _ck_ch["06:00.0"]["degraded"] and _ck_ch["06:00.0"]["width"] == 8 and not _ck_ch["06:00.0"]["parked"],
   str([(c["bus"], c["width"], c["degraded"]) for c in _pc]))
# Parked is not damaged. With the GPUs runtime-suspended the switch links drop to Gen1 and EVERY chain reads
# "below maximum" -- the panel alarming on all four at an idle box is how a warning stops being read at all.
ck("a suspended card is reported as parked, so an idle Gen1 link is not painted as a fault",
   _ck_ch["c6:00.0"]["degraded"] and _ck_ch["c6:00.0"]["parked"] and not _ck_ch["06:00.0"]["parked"]
   and _ck_ch["c6:00.0"]["devices"][0]["power_state"] == "D3hot",
   str([(c["bus"], c["degraded"], c["parked"]) for c in _pc]))
_d1, _last = W.aer_deltas(_pc, {})
ck("the parked flag rides the panel rows, which is where the colour decision is made",
   all("parked" in d for d in _d1), str([(d["bus"], d.get("parked")) for d in _d1]))
ck("the first window has no delta to show, which is a gap rather than a zero",
   all(d["cor_d"] is None for d in _d1), str([(d["bus"], d["cor_d"]) for d in _d1]))
(down_a / "aer_dev_correctable").write_text("BadTLP 12\nTOTAL_ERR_COR 12\n")      # five more, one bridge
_d2, _last2 = W.aer_deltas(W.read_pcie(pnodevs), _last)
ck("the AER wave is the per-window delta, not the cumulative counter",
   [d for d in _d2 if d["bus"] == "c6:00.0"][0]["cor_d"] == 5,
   str([(d["bus"], d["cor_d"]) for d in _d2]))
(down_a / "aer_dev_correctable").write_text("BadTLP 1\nTOTAL_ERR_COR 1\n")        # kernel zeroed it
_d3, _ = W.aer_deltas(W.read_pcie(pnodevs), _last2)
ck("a counter that went down is a reset: a gap and a flag, never a bar of -11",
   [d for d in _d3 if d["bus"] == "c6:00.0"][0]["cor_d"] is None
   and [d for d in _d3 if d["bus"] == "c6:00.0"][0]["reset"],
   str([(d["bus"], d["cor_d"], d["reset"]) for d in _d3]))
_named, _ev = {}, []
W.aer_deltas(W.read_pcie(pnodevs), {}, _named, _ev, 100.0)
ck("a counter already non-zero when we start watching sets a baseline, it is not an event we witnessed",
   not _ev, str(_ev[:3]))
(down_a / "aer_dev_correctable").write_text("BadTLP 4\nBadDLLP 1\nTOTAL_ERR_COR 5\n")
W.aer_deltas(W.read_pcie(pnodevs), {}, _named, _ev, 137.0)
ck("an AER event carries its time, its device and which counter moved",
   len(_ev) == 2 and {e["kind"] for e in _ev} == {"BadTLP", "BadDLLP"}
   and all(e["bdf"] == "0000:c5:00.0" and e["at"] == 137.0 and e["bus"] == "c6:00.0" for e in _ev),
   str(_ev))
ck("PCIe chain state, its ring and its event list ride the payload, the ring capped at the same HIST",
   "pcie_events" in s and s.get("pcie") and s.get("pcie_history")
   and len(s["pcie_history"]) <= W.HIST
   and all(len(h["chains"]) == len(s["pcie"]) for h in s["pcie_history"]),
   f"{len(s.get('pcie_history') or [])} samples x {len(s.get('pcie') or [])} chains")
# The link now rides on the card (the Monitor's own PCIe panel was removed 2026-11-05), and the page's rule --
# one word, and no error numbers unless the link is short -- needs two facts the browser cannot invent: what
# generation a negotiated speed means, and which chain belongs to which card. Both are made here.
ck("a negotiated speed becomes a generation: 2.5 is Gen1, 32.0 is Gen5, and a rate the table does not name is "
   "derived by doubling rather than answered as no generation",
   [W.pci_gen(v) for v in (2.5, 5.0, 8.0, 16.0, 32.0)] == [1, 2, 3, 4, 5]
   and W.pci_gen(64.0) == 6 and W.pci_gen(0.0) is None and W.pci_gen(None) is None, str(
       [(v, W.pci_gen(v)) for v in (2.5, 5, 8, 16, 32, 64, 0, None)]))
_lf = W.link_facts(_pc)
ck("a parked chain reads as what it is: Gen1 against a Gen5 rating, short AND parked -- so the page colours "
   "nothing but names the reason",
   _lf["c6:00.0"]["gen"] == 1 and _lf["c6:00.0"]["max_gen"] == 5 and _lf["c6:00.0"]["short"]
   and _lf["c6:00.0"]["parked"], str(_lf["c6:00.0"]))
ck("an x8 link on an x16 slot is short at full speed: Gen5 and short together, which is the case a GT/s "
   "reading hid",
   _lf["06:00.0"]["gen"] == 5 and _lf["06:00.0"]["max_gen"] == 5 and _lf["06:00.0"]["short"]
   and _lf["06:00.0"]["width"] == 8 and _lf["06:00.0"]["max_width"] == 16 and not _lf["06:00.0"]["parked"],
   str(_lf["06:00.0"]))
ck("the counts travel with the link and carry no weight of their own: the page reads them only under short",
   isinstance(_lf["c6:00.0"]["corr"], int) and _lf["c6:00.0"]["corr"] >= 25
   and all(_lf[b]["uncorr"] == 0 for b in _lf), str({b: (v["corr"], v["uncorr"]) for b, v in _lf.items()}))
_lk = {(g.get("bus") or "").replace("0000:", "").lower(): g.get("link") for g in s.get("gpus") or []}
ck("a card carries its own link, joined by chain (its slot is named at the switch upstream port, not at the "
   "endpoint's bus id)",
   _lk.get("06:00.0") and _lk["06:00.0"]["gen"] == 5 and _lk["06:00.0"]["short"]
   and _lk["06:00.0"]["slot"] == "8" and _lk["06:00.0"]["chain"][0] == "0000:06:00.0"
   and len(_lk["06:00.0"]["chain"]) == 4, str(_lk.get("06:00.0")))
ck("a card with no chain in this payload carries no link at all: the page prints no badge rather than a dash "
   "it cannot justify",
   all(_lk[b] is None for b in _lk if b not in _lf), str(sorted(_lk)))
ck("the chassis line gets the same one-word facts, so it cannot drift from the cards it labels",
   s.get("slot_map") and all(all(k in m for k in ("gen", "max_gen", "short", "parked")) for m in s["slot_map"]),
   str((s.get("slot_map") or [{}])[0]))
ck("the payload names the journal so the page can say where a restored row came from",
   bool(s.get("journal")) and s["journal"]["ok"] and s["journal"]["path"].endswith("journal-main.jsonl"),
   str(s.get("journal")))
ck("status carries models", s["models"][0]["id"] == "Qwen3.8")
ck("status engine version", s["engine"]["vllm_version"] == "test")
ck("the sparkline ring carries the live rates too",
   s["history"] and all(k in s["history"][-1] for k in ("gen_tok_s", "stream_tok_s", "kv_tok_s", "running")),
   str(s["history"][-1] if s["history"] else "no history"))
ck("the payload says how often it is polled",
   isinstance(s.get("poll_s"), float) and s["poll_s"] == 0.2, str(s.get("poll_s")))

status, r = call(port, "/v1/chat/completions", {"model": "Qwen3.8", "stream": True,
                                                "messages": [{"role": "user", "content": "hi"}]}, raw_stream=True)
sse = r.decode()
ck("stream relayed byte for byte", "data: [DONE]" in sse and sse.count("delta") == 4, f"{len(sse)} bytes")
time.sleep(0.1)
status, lst = call(port, "/api/requests")
rec = lst["requests"][0]
ck("stream recorded", rec["state"] == "completed" and rec["id"] == "chatcmpl-1" and rec["http_status"] == 200, str(rec))
ck("first token stamped", isinstance(rec["first_token_s"], float) and 0.0 <= rec["first_token_s"] <= rec["wallclock_s"])
ck("wall-clock closed", isinstance(rec["wallclock_s"], float) and rec["wallclock_s"] >= rec["first_token_s"])
status, det = call(port, f"/api/requests?id={rec['id']}")
ck("detail: input kept", json.loads(det["input"])["messages"][0]["content"] == "hi")
ck("detail: streamed text concatenated", det["output"] == "Hello there!")
ck("detail: usage from the final chunk", det["usage"] == {"prompt_tokens": 12, "completion_tokens": 3})
ck("detail: response body kept", "chatcmpl-1" in det["response"])
ck("detail: decode speed computed", det["timings"]["predicted_per_second"] > 0 and not det["timings"]["tokens_are_estimate"])

call(port, "/v1/chat/completions", {"model": "Qwen3.8", "messages": []})
time.sleep(0.1)
status, det = call(port, "/api/requests?id=chatcmpl-2")
ck("non-stream recorded", det["state"] == "completed" and det["output"] == "Hi")
ck("non-stream usage read", det["usage"]["completion_tokens"] == 1)

try:
    status, err = call(port, "/v1/chat/completions", {"model": "Qwen3.8", "boom": True})
except urllib.error.HTTPError as e:
    status, err = e.code, json.loads(e.read() or b"{}")
ck("a 500 relayed as it was", status == 500 and err["error"]["message"] == "engine is gone", str(status))
time.sleep(0.1)
bad = [r for r in call(port, "/api/requests")[1]["requests"] if r["state"] == "error"]
ck("a 500 recorded as an error", len(bad) == 1 and bad[0]["http_status"] == 500, str(bad))
with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
    ck("a non-API GET is relayed", r.status == 200 and r.read().startswith(b"# HELP vllm:"))
ck("and not recorded", len([x for x in call(port, "/api/requests")[1]["requests"]
                            if x["path"] == "/metrics"]) == 0)

# The end the journal exists for: restart the process and the rows come back. This box does it on its own -- a
# hard reset, no shutdown record, and a Monitor that used to come back claiming nothing had ever run.
_, _srv_j, _port_j = sidecar("proxy", journal=MAIN_JOURNAL)
time.sleep(0.6)
_j = call(_port_j, "/api/status")[1]["journal"]
_restored = call(_port_j, "/api/requests")[1]["requests"]
ck("a restarted process comes back with the previous launch's rows",
   len(_restored) >= 3 and all(r.get("boot") for r in _restored) and _j["restored"] == len(_restored),
   f"{len(_restored)} rows restored, journal says {_j['restored']}")
ck("restored rows name the launch they came from, which is not this one",
   _restored[0]["boot"] != _j["boot"], str([_restored[0]["boot"], _j["boot"]]))
_srv_j.shutdown()

# the stream must be pumped as it arrives, not buffered to the end: if the first bytes reach the client
# only when the upstream finishes, every first-token number on the page -- and the page's whole reason
# for sitting in the path -- is wrong
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
conn.request("POST", "/v1/chat/completions",
             body=json.dumps({"model": "Qwen3.8", "slow": True,
                              "messages": [{"role": "user", "content": "hi"}], "stream": True}),
             headers={"Content-Type": "application/json"})
resp = conn.getresponse()
t0, first = time.time(), None
while True:
    piece = resp.read1(4096)
    if not piece:
        break
    if first is None:
        first = time.time() - t0
whole = time.time() - t0
conn.close()
ck("a stream is relayed as it arrives, not buffered to the end",
   first is not None and first < whole - 0.15, f"first bytes at {first:.2f}s of {whole:.2f}s")

hub2, srv2, port2 = sidecar("observe")
time.sleep(0.3)
status, body = call(port2, "/v1/chat/completions", {"model": "Qwen3.8", "stream": True, "messages": []},
                     raw_stream=True)
ck("observe mode still relays", "data: [DONE]" in body.decode())
ck("observe mode records nothing", call(port2, "/api/requests")[1]["requests"] == [])
ck("observe mode says so", call(port2, "/api/status")[1]["mode"] == "observe")

hub3, srv3, port3 = sidecar("proxy", key="sekret")
try:
    call(port3, "/api/status")
    ck("keyed sidecar refuses unkeyed /api", False)
except urllib.error.HTTPError as e:
    ck("keyed sidecar refuses unkeyed /api", e.code == 401, str(e.code))
try:
    call(port3, "/v1/models")
    ck("keyed sidecar refuses an unkeyed relay", False)
except urllib.error.HTTPError as e:
    ck("keyed sidecar refuses an unkeyed relay", e.code == 401, str(e.code))
ck("keyed sidecar answers with the key", call(port3, "/api/status", key="sekret")[0] == 200)
with urllib.request.urlopen(f"http://127.0.0.1:{port3}/monitor", timeout=5) as r:
    page = r.read().decode()
ck("/monitor is the Monitor", r.status == 200 and "<h1>Monitor</h1>" in page and "/web/monitor.js" in page)
with urllib.request.urlopen(f"http://127.0.0.1:{port3}/", timeout=5) as r:
    ck("/ shows the Monitor", r.status == 200 and "<h1>Monitor</h1>" in r.read().decode())
with urllib.request.urlopen(f"http://127.0.0.1:{port3}/about", timeout=5) as r:
    ck("/about is the About page", r.status == 200 and "<h1>About</h1>" in r.read().decode())
for asset, ctype in (("monitor.js", "text/javascript"), ("web.css", "text/css"), ("tokens.css", "text/css"),
                     ("favicon.svg", "image/svg+xml"), ("fonts/outfit-latin-wght.woff2", "font/woff2")):
    with urllib.request.urlopen(f"http://127.0.0.1:{port3}/web/{asset}", timeout=5) as r:
        ck(f"/web/{asset}", r.status == 200 and r.headers["Content-Type"].startswith(ctype.split(";")[0]),
           r.headers["Content-Type"])
try:
    urllib.request.urlopen(f"http://127.0.0.1:{port3}/web/%2e%2e/webui.py", timeout=5)
    ck("no traversal above serve/web", False)
except urllib.error.HTTPError as e:
    ck("no traversal above serve/web", e.code == 404, str(e.code))
for a, b in (("/monitor", "Monitor"), ("/about", "About")):
    with urllib.request.urlopen(f"http://127.0.0.1:{port3}{a}", timeout=5) as r:
        t = r.read().decode()
    ck(f"{a} links tokens.css and web.css", "/web/tokens.css" in t and "/web/web.css" in t)
    ck(f"{a} sets a theme", 'data-theme="dark"' in t)

# ------------------------------------------------------------------ (5) the pages themselves -----
# A duplicated `const` in a page script kills every card on the page, silently, in the browser only: no
# server error, no failed request, just a Monitor that stops updating. There is no bundler here, so when
# node is on the box, use it as a parser. This caught a real duplicate on 2026-11-02 -- the rates row
# introduced a second `const inflight` in the same function.
import subprocess                                        # noqa: E402
_node = shutil.which("node")
for _js in sorted(p.name for p in (Path(ROOT) / "serve" / "web").glob("*.js")):
    if _node:
        _r = subprocess.run([_node, "--check", str((Path(ROOT) / "serve" / "web" / _js))],
                            capture_output=True, text=True)
        ck(f"{_js} parses as JavaScript", _r.returncode == 0, (_r.stderr or "").strip()[:200])
    else:
        ck(f"{_js} parses as JavaScript (no node on this box - skipped)", True)
# Static pages rot quietly: a text("kv_pct") that no longer matches an id in the HTML renders a blank
# card forever with no error anywhere. These three checks are the cheapest way to keep that from being
# discovered by eye.
WEB = Path(WEB_DIR := os.path.join(ROOT, "serve", "web"))
for js, html in (("monitor.js", "monitor.html"), ("about.js", "about.html")):
    src, page = (WEB / js).read_text(), (WEB / html).read_text()
    used = set(re.findall(r'\$\("([a-zA-Z0-9_-]+)"\)', src)) | set(re.findall(r'\btext\("([a-zA-Z0-9_-]+)"', src))
    have = set(re.findall(r'\bid="([a-zA-Z0-9_-]+)"', page))
    ck(f"{js} only touches ids {html} has", not (used - have), f"missing: {sorted(used - have)}")
    ck(f"{html} links assets that exist", all((WEB / a).is_file() for a in
       re.findall(r'(?:href|src)="/web/([^"]+)"', page)), str(re.findall(r'(?:href|src)="/web/([^"]+)"', page)))

# --- is the page you are looking at the one on disk? -------------------------------------------------
# There is no build step here, so "did the change land?" used to be answered with a reload and a hunch. Three
# answers now, and each is checked against a live serve rather than against this file's own hopes: a content ETag
# (a page load that changed nothing costs a 304, not 139 KB of monitor.js), a fingerprint on every /web/ reference
# (a changed asset is a different URL, so it cannot come back from cache), and the pairing between the stamp the
# page was loaded with and the files the serve holds right now (a tab older than the files says so out loud).
_A = f"http://127.0.0.1:{port3}/web/monitor.js"
with urllib.request.urlopen(_A, timeout=5) as r:
    _etag, _cc, _n = r.headers.get("ETag"), r.headers.get("Cache-Control"), len(r.read())
ck("an asset carries a content ETag and a must-revalidate cache",
   bool(_etag) and _cc == "no-cache" and _n > 1000, f"etag={_etag!r} cache={_cc!r} bytes={_n}")
_req = urllib.request.Request(_A, headers={"If-None-Match": _etag or ""})
try:
    urllib.request.urlopen(_req, timeout=5)
    _304 = 200
except urllib.error.HTTPError as e:
    _304 = e.code
ck("and If-None-Match gets a 304 (a validator that exists but is not honoured buys nothing)", _304 == 304, str(_304))
with urllib.request.urlopen(f"http://127.0.0.1:{port3}/monitor", timeout=5) as r:
    _html = r.read().decode()
_refs = re.findall(r'(?:href|src)="(/web/[^"]+)"', _html)
ck("every /web/ reference the page was served carries the fingerprint of the bytes it names",
   _refs and all("?v=" in u for u in _refs), str(_refs)[:200])
_ver = re.search(r"/web/monitor\.js\?v=([0-9a-f]{12})", _html)
with urllib.request.urlopen(f"{_A}?v={_ver.group(1) if _ver else 'x'}", timeout=5) as r:
    _cc2 = r.headers.get("Cache-Control")
ck("a versioned URL may be cached forever, because the URL changes the moment the bytes do",
   "immutable" in (_cc2 or ""), str(_cc2))
with urllib.request.urlopen(f"{_A}?v=deadbeefcafe", timeout=5) as r:
    _cc3 = r.headers.get("Cache-Control")
ck("a ?v= that does not match the file is not believed (the version is checked, not trusted)",
   _cc3 == "no-cache", str(_cc3))
_head = urllib.request.Request(f"http://127.0.0.1:{port3}/about", method="HEAD")
with urllib.request.urlopen(_head, timeout=5) as r:
    _cl, _body = r.headers.get("Content-Length"), r.read()
ck("HEAD answers on the page routes -- curl -I is how an operator asks whether an asset is fresh, and a 501 "
   "there answers nothing", _cl and int(_cl) > 1000 and _body == b"", f"len={_cl!r} body={len(_body)}")
# /api/* is keyed on this sidecar (see the Bearer rule in serve/webui.py's want_key), the pages and assets are not
_st = urllib.request.Request(f"http://127.0.0.1:{port3}/api/status", headers={"Authorization": "Bearer sekret"})
with urllib.request.urlopen(_st, timeout=5) as r:
    _fp = (json.load(r).get("assets") or {}).get("fingerprint")
_stamp = re.search(r'data-assets="([0-9a-f]+)"', _html)
ck("the page is stamped with the fingerprint it loaded with, and /api/status reports the one on disk right now",
   bool(_fp) and bool(_stamp) and _fp == _stamp.group(1), f"page={(_stamp and _stamp.group(1))!r} serve={_fp!r}")
ck("and both pages actually compare them (a stamp nobody reads is a stamp that lies silently)",
   "assetsStale((s.assets || {}).fingerprint)" in (WEB / "monitor.js").read_text()
   and "assetsStale((s.assets || {}).fingerprint)" in (WEB / "about.js").read_text()
   and "function assetsStale" in (WEB / "common.js").read_text())
# The helpers, off the network: a missing file stays unversioned (the 404 after it is the honest signal, not a
# hash of nothing), and the fingerprint follows the BYTES rather than the name.
import tempfile as _tfw
with _tfw.TemporaryDirectory() as _wd:
    _wdir = Path(_wd)
    (_wdir / "a.js").write_text("const x = 1;")
    _h0 = W.version_assets(b'<html><head><script src="/web/a.js"></script>'
                           b'<script src="/web/gone.js"></script></head></html>', web=_wdir).decode()
    ck("a reference to a file that is not there is left unversioned, so the 404 that follows says what is missing",
       re.search(r'src="/web/a\.js\?v=[0-9a-f]{12}"', _h0) is not None
       and 'src="/web/gone.js"' in _h0, _h0[:180])
    _v0, _fp0 = re.search(r'/web/a\.js\?v=([0-9a-f]{12})', _h0).group(1), W.assets_fingerprint(_wdir)
    (_wdir / "a.js").write_text("const x = 2;")      # same byte COUNT, different content: the fingerprint is of
    _h1 = W.version_assets(b'<html><head><script src="/web/a.js"></script></head></html>', web=_wdir).decode()
    _v1 = re.search(r'/web/a\.js\?v=([0-9a-f]{12})', _h1).group(1)
    ck("and the version is a fingerprint of the BYTES: editing an asset changes the URL a page asks for (same size, "
       "different content)", _v0 != _v1 and W.assets_fingerprint(_wdir) != _fp0, f"{_v0} vs {_v1}")
# The pages poll themselves, and how they poll is load-bearing: a fetch that never returns used to leave the
# tab showing its last render forever (the loop was `await refresh(); setTimeout(poll, 1000)`, so the tick that
# stalled was the last tick there ever was), and a background tab throttled to one tick a minute looked exactly
# like a quiet machine. All three JS files are syntax-checked when node is present, and the loop shape is
# asserted, because every one of those failures is silent on screen.
# A correctable count that stopped moving must stop being painted as if it were moving. The clock for that is
# aer_deltas' quiet_s: this box's c6 chain carried 42 correctables from a load window that ended at 09:00:03 and
# then sat at exactly 42 for 42 minutes at 32 GT/s. Pure function, so no server and no GPU needed.
def _ch(cor, notable):
    return {"bus": "c6:00.0", "card": "card2", "speed": 32.0, "width": 16, "degraded": False, "parked": False,
            "devices": [{"bdf": "0000:c4:00.0", "role": "upstream port", "cor": cor, "nonfatal": 0, "fatal": 0,
                         "notable": dict(notable)}]}
_l, _n, _e, _q = {}, {}, [], {}
_d, _l = W.aer_deltas([_ch(42, {"BadTLP": 27})], _l, _n, _e, 1000.0, _q)
ck("a chain found with counters already raised gets a watch clock starting now, and no invented events",
   _d[0]["quiet_s"] == 0.0 and _e == [], str(_e))
_d, _l = W.aer_deltas([_ch(43, {"BadTLP": 28})], _l, _n, _e, 1060.0, _q)
ck("when a counter moves the clock resets and the event is dated",
   _d[0]["quiet_s"] == 0.0 and _d[0]["cor_d"] == 1 and _e and _e[-1]["kind"] == "BadTLP"
   and _e[-1]["n"] == 1, str(_e[-1:]))
_d, _l = W.aer_deltas([_ch(43, {"BadTLP": 28})], _l, _n, _e, 3600.0, _q)
ck("nothing moving for 42 minutes reads as 42 minutes, not as calm-by-default",
   _d[0]["quiet_s"] == 2540.0 and _d[0]["cor_d"] == 0, str(_d[0]))
_d, _l = W.aer_deltas([_ch(1, {"BadTLP": 1})], _l, _n, _e, 3660.0, _q)
ck("the kernel zeroing a counter is an event, not a long quiet spell (the delta is unknowable)",
   _d[0]["reset"] and _d[0]["quiet_s"] == 0.0 and _d[0]["cor_d"] is None, str(_d[0]))
_rq, _rr, _rn = {}, {}, {}
_rl, _rw = {}, {}
_d1, _rl = W.aer_deltas([_ch(1, {"BadTLP": 1})], _rl, _rn, [], 1000.0, _rq, _rr, watch=_rw)   # baseline poll
_d2, _rl = W.aer_deltas([_ch(46, {"BadTLP": 46})], _rl, _rn, [], 1030.0, _rq, _rr, watch=_rw)  # +45 in 30 s
# The window is the 60 s floor, not the nominal 300 s: the watcher has only seen 30 s of this chain, and dividing
# 45 counters by five minutes reports 9/min for a link that is doing 90/min. The page keys its colouring off this
# number, so an understated rate dims a storm; it may dilute, it must never invent calm.
ck("45 counters inside the first 30 s of watching average 45/min over the 60 s floor, and the page is told the span",
   _d2[0]["rate_per_min"] == 45.0 and _d2[0]["window_s"] == 60.0 and _d2[0]["watched_s"] == 30.0,
   str(_d2[0]))
_wo2, _wq2, _wn2, _wr2, _wl2 = {}, {}, {}, {}, {}          # watch / quiet / named / recent / last
_o1, _wl2 = W.aer_deltas([_ch(2, {"BadTLP": 2})], _wl2, _wn2, [], 5000.0, _wq2, _wr2, watch=_wo2)
_o2, _wl2 = W.aer_deltas([_ch(6, {"BadTLP": 6})], _wl2, _wn2, [], 5020.0, _wq2, _wr2, watch=_wo2)
ck("a chain that raises 4 counters in its first 20 s reads 4.0/min, not the diluted 0.8/min a flat 300 s divisor "
   "gives -- 0.8 is what put the quiet glyph over a real storm",
   _o2[0]["rate_per_min"] == 4.0 and _o2[0]["window_s"] == 60.0 and _o2[0]["watched_s"] == 20.0, str(_o2[0]))
_d3, _rl = W.aer_deltas([_ch(46, {"BadTLP": 46})], _rl, _rn, [], 4700.0, _rq, _rr, watch=_rw)  # an hour later
ck("an hour later the burst has aged out and the rate is 0 -- a trailing rate relaxes, a lifetime average never does",
   _d3[0]["rate_per_min"] == 0.0 and _d3[0]["quiet_s"] == 3670.0 and _d3[0]["window_s"] == 300.0, str(_d3[0]))
ck("quiet_s is asked for by the hub, not just defined (the running serve must actually fill it in)",
   "self.aer_quiet" in open(os.path.join(ROOT, "serve", "webui.py")).read())
_js = {p.name: p.read_text() for p in WEB.glob("*.js")}
ck("every api() call carries a deadline (a stalled request must become one visible error and the next tick)",
   all(x in _js["common.js"] for x in ("AbortController", "signal: ctl.signal", "clearTimeout", "FETCH_MS",
                                       "did not answer within")),
   sorted(x for x in ("AbortController", "signal: ctl.signal", "clearTimeout", "FETCH_MS",
                      "did not answer within") if x not in _js["common.js"]))
_m = _js["monitor.js"]
ck("the poll loop reschedules in a finally, so no tick can be the last one",
   bool(re.search(r"finally\s*\{.*setTimeout\(poll", _m, re.S)) and "await refresh(); setTimeout(poll" not in _m)
ck("a page with no answer for 5 s says how old its numbers are (short in the slot, the sentence in the title), "
   "and stays quiet while deliberately paused",
   bool(re.search(r"!paused.*s stale", _m, re.S)) and "has not had an answer for" in _m)
ck("returning to a throttled background tab refetches at once instead of waiting for the timer",
   all("visibilitychange" in _js[f] for f in ("monitor.js", "about.js")))
# The second de-emphasis (2026-11-05): a chain that holds its rated speed prints no error numbers at all.
# Measured on this box, a weight load raises 11.3-45.7 correctables a MINUTE with every port keeping its full
# 32.0 GT/s -- colour that fires on that rate stops being read, and it fired on the same state as the one thing
# worth colouring: a link that negotiated below what the ports above the card are rated for. The counters are
# still read every poll and still ride the payload, the journal and tools/journal-pcie.py. Only the page went
# quiet, and what it says instead is one word per card: the generation.
_m2 = _js["monitor.js"]
_ckc = _js["common.js"]                          # the card, shared by the Monitor and the About page
ck("a card at its rating paints nothing: no tone, no count, one word",
   'const tone = !lk.short || lk.parked ? "" : busyCard ? "danger" : "warn"' in _ckc
   and "const errs = lk.short && (lk.corr || lk.uncorr)" in _ckc
   and '<span title="${esc(tip)}">${txt}</span>' in _ckc,
   "the whole panel's error column collapsed into `Gen5`")
ck("a short link names the rating it fell short of, and the tone is tied to work: parked never colours, a card "
   "that is working is the danger",
   "of Gen${rated}" in _ckc and 'busyCard ? "danger" : "warn"' in _ckc and "g.busy_pct >= 25" in _ckc
   and "parked (D3hot)" in _ckc)
ck("what a healthy card does not print, its tooltip names -- including where the numbers still live",
   "correctable /" in _ckc and "tools/journal-pcie.py" in _ckc and "not shown: a link at" in _ckc)
ck("no chain in the payload means no badge at all: the page never invents a link an older sidecar never read",
   "const lk = g.link || null" in _ckc and "if (lk) {" in _ckc)
_sr = open(os.path.join(ROOT, "serve", "webui.py")).read()
ck("the pump counts characters as well as deltas, so a usage-less stream can call its token count a floor",
   'rec["stream_chars"] += len(txt)' in _sr and '"stream_chars": 0' in _sr)
ck("the sidecar publishes a trailing-window per-minute rate, pruned as events age out, over the span it watched",
   "self.aer_recent" in _sr and 'd["rate_per_min"]' in _sr and "window_s=300.0" in _sr
   and 'd["window_s"] = round(span, 1)' in _sr and "self.aer_watch" in _sr)
ck("the account a short link opens still holds the counters by name, the window's deltas and the quiet span",
   'put("since boot", `${cor} correctable' in _m2 and 'put("rate",' in _m2
   and 'put("correctable", cn.join' in _m2 and 'put("quiet", quiet === null' in _m2
   and "function pcieDetailLines" in _m2)
ck("a sidecar too old to report events says so inside the account, rather than the page claiming nothing moved",
   "status.pcie_events === undefined" in _m2 and "does not report events" in _m2)
_mc = open(os.path.join(ROOT, "serve", "web", "monitor.css")).read()
ck("the badge and the account have styles, built from tokens this page defines",
   ".gpu-link{" in _mc and '.gpu-link[data-tone="danger"]' in _mc and '.gpu-link[data-tone="warn"]' in _mc
   and ".pcie-detail{" in _mc and "var(--st-r-sm)" in _mc)
ck("the About page loop cannot die on one bad tick either",
   bool(re.search(r"finally\s*\{.*setTimeout\(loop", _js["about.js"], re.S)))
tokens = (WEB / "tokens.css").read_text() + "".join(p.read_text() for p in WEB.glob("*.css") if p.name != "tokens.css")
used = set()
for p in list(WEB.glob("*.css")) + [WEB / "monitor.html", WEB / "about.html", WEB / "monitor.js", WEB / "about.js"]:
    used |= set(re.findall(r"var\((--[a-z0-9-]+)", p.read_text()))
defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", tokens))
ck("no CSS variable is used without being defined", not (used - defined), f"{sorted(used - defined)}")
ck("every page carries a theme switch and an API key control",
   all('data-theme-toggle' in (WEB / h).read_text() and 'id="key-btn"' in (WEB / h).read_text()
       for h in ("monitor.html", "about.html")))
# ------------------------------------------------- (3c) what ended the PREVIOUS boot (ACPI BERT / MCE)
# A hard reset on this box leaves almost nothing, but not nothing: the firmware keeps one record in ACPI BERT
# and the kernel replays it at the start of the next boot. These lines are verbatim from this machine's own
# journal at 2026-11-03 02:50:38 -- the death that ended the 15.7 h launch. All 18 deaths the journal holds
# have this shape, and every one names the same bank and the same physical core.
DEATH_LOG = [
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: BERT: Error records from previous boot:",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: [Hardware Error]: event severity: fatal",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: [Hardware Error]:  Error 0, type: fatal",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: [Hardware Error]:  fru_text: ProcessorError",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: mce: [Hardware Error]: Machine check events logged",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: mce: [Hardware Error]: CPU 17: Machine Check: 0 Bank 5:"
    " aea0000001000108",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: TSC 0 ",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: ADDR 142d6f3 ",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: MISC d0140ff600000000 ",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: PPIN 2b61290dcb2002b SYND 4d000000 IPID 500b024029a00 ",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: mce: [Hardware Error]: PROCESSOR 2:a10f11 TIME 1793674220"
    " SOCKET 0 APIC 82 microcode a101158",
    "2026-11-03T02:50:38+00:00 jiulu-9700 kernel: BERT: Total records found: 1",
]
_death = W.parse_death(DEATH_LOG)
ck("the record the firmware kept is parsed: severity, uncorrectable, bank, CPU, time, fru_text",
   _death and _death["severity"] == "fatal" and _death["uncorrectable"] and _death["bank"] == 5
   and _death["cpu"] == 17 and _death["at"] == 1793674220 and _death["fru"] == "ProcessorError"
   and _death["bert_records"] == 1, str(_death))
ck("the IPID is resolved to the block it names, the way the kernel's own smca table does",
   _death["bank_name"] == "execution unit", str(_death))
ck("a memory-controller IPID is named as one, so the page cannot call a UMC fault a core fault",
   W.smca_bank(0x00000096 << 32) == "memory controller" and W.smca_bank(0x00000046 << 32) == "PCIe")
ck("an unknown IPID says so with its numbers instead of guessing",
   W.smca_bank(0x00001234 << 32).startswith("bank hwid"), W.smca_bank(0x00001234 << 32))
ck("MCi_STATUS bit 61 is what makes a record uncorrectable, and a record without it is not",
   W.parse_death([l.replace("aea0000001000108", "8ea0000001000108") for l in DEATH_LOG])["uncorrectable"]
   is False)
ck("a torn record is not invented into a death",
   W.parse_death(["kernel: mce: [Hardware Error]: TSC 0 ", "kernel: PPIN x SYND y IPID 500b024029a00"]) is None)
# The CPU number is only half the story: 17 and 113 are the two SMT threads of ONE physical core, and that is
# what turns "two CPUs failed" into "one core failed 18 times". Read from sysfs, so fixture it.
cpu = Path("/tmp/r9700-webui-cpu")
shutil.rmtree(cpu, ignore_errors=True)
(cpu / "cpu17" / "topology").mkdir(parents=True)
(cpu / "cpu17" / "topology" / "thread_siblings_list").write_text("17,113\n")
(cpu / "cpu17" / "topology" / "core_id").write_text("65\n")
ck("a CPU number resolves to its physical core and SMT siblings",
   W.core_of(17, root=str(cpu)) == {"cpu": 17, "siblings": "17,113", "core_id": "65"},
   str(W.core_of(17, root=str(cpu))))
ck("a CPU with no topology node still returns, with nothing claimed",
   W.core_of(999, root=str(cpu)) == {"cpu": 999, "siblings": None, "core_id": None})
_hist = W.death_history(lines=DEATH_LOG)
ck("the count, the span and the block every record blames are derived for the page",
   _hist and _hist["records"] == 1 and _hist["named"] == {"execution unit": 1}
   and _hist["severities"] == {"fatal": 1} and _hist["first_at"] == _hist["last_at"] == 1793674220,
   str(_hist))
ck("the expensive scan is per boot, not `-b all`: the boot list is what bounds the work",
   "journalctl" in open(os.path.join(ROOT, "serve", "webui.py")).read()
   and '"-b", "all"' not in open(os.path.join(ROOT, "serve", "webui.py")).read())

monjs = (WEB / "monitor.js").read_text()
common_js = (WEB / "common.js").read_text()
# A request row is scanned, not read, so its order is the design: the request's own prefill and decode speeds
# first and largest, the supporting detail after them, and the things that never carried information gone.
_i_pre, _i_dec = monjs.find('rqSpeed("prefill"'), monjs.find('rqSpeed("decode"')
_i_supp = monjs.find("first token ${seconds(")
ck("a request row leads with its own prefill and decode speeds and puts the supporting detail after them",
   0 < _i_pre < _i_dec < _i_supp and "b.append(row, sp, size, meta)" in monjs
   and ".rq-speed b{" in (WEB / "monitor.css").read_text(), f"{_i_pre} {_i_dec} {_i_supp}")
ck("both speeds are labelled as this request's own, with the basis in the tooltip",
   "this request's own prompt tokens over its own prefill span" in monjs
   and "queueing and prefill excluded" in monjs)
# Absence claims are checked against the CODE, not the prose: the comment above the row renderer names the
# strings it dropped, which is exactly what a naive substring check would then find and call a bug.
moncode = "\n".join(l for l in monjs.split("\n") if not l.strip().startswith("//"))
ck("the clutter is gone: no endpoint apology, no note about how the monitor obtained the row",
   "no endpoint in its stats" not in moncode and '"engine record"' not in moncode
   and moncode.count("tag tag--${") == 1, f"{moncode.count('tag tag--${')} state tags")
ck("and an ordinary row carries no state tag -- 1,429 of 1,429 engine rows on this box read completed",
   'if (r.state && r.state !== "completed")' in monjs
   and "hit max_tokens" in monjs and "preempted ${t.preemptions}" in monjs)
# The concurrency a decode rate has to be read against: derived, one decimal, and titled with the measurement
# that makes it meaningful.
ck("a row shows how many requests shared its decode window, and the tooltip says what the number is for",
   "shared ×${fmt(r.shared_decode, 1)}" in monjs and "158 tok/s alone" in monjs
   and "isnum(r.shared_decode)" in monjs)
# The clock basis, spelled out on the page instead of assumed: an engine row's wallclock excludes the queue, so
# a queued request used to print a first token LATER than its whole wall-clock, and the note claimed the opposite
# of what the number held.
# The page's own poll wraps its render in try/catch, so a broken section reads as an empty one, and a
# const used above its declaration (temporal dead zone) is exactly that class of break: string checks pass
# and the section never renders. Order is therefore asserted, not just presence.
mon_note = monjs[monjs.index('function renderStatus'):]
ck("the cards are filled after the payload they read is bound, and the account they open is painted after them "
   "(a section that dies on a temporal dead zone reads as an empty one)",
   mon_note.index("const gpus = s.gpus") < mon_note.index('$("gpus").replaceChildren')
   and mon_note.index('$("gpus").replaceChildren') < mon_note.index("paintPcieDetail(s);"),
   "the panel's old home in renderStatus is now the cards' link badge plus the account below them")
ck("idle link states are named, not alarmed: a parked card (D3hot) is called parked and never takes the tone a "
   "short link takes",
   'lk.parked ? "parked (D3hot)' in _js["common.js"] and '!lk.short || lk.parked ? ""' in _js["common.js"]
   and "parked, max" not in monjs,
   "measured 2026-11-03 03:00: with the GPUs runtime-suspended every chain on this box reads 2.5 GT/s x16")
ck("wall-clock is summed per path, and the note says which sum it is",
   "of it queue" in monjs and "all in ${seconds(total)}" in monjs
   and "plus the queue wait before them" in monjs
   and "From the engine: queue, prefill and decode together" not in monjs
   and "Wall-clock (queue included)" in (WEB / "monitor.html").read_text())
# The fixture tool renders the page over real journal rows -- including while the box is down, which is when
# those rows matter most. It observes: journal file plus a GET.
_fx = (Path(__file__).resolve().parent.parent / "tools" / "monitor-fixture.py").read_text()
compile(_fx, "tools/monitor-fixture.py", "exec")
ck("tools/monitor-fixture.py reads the journal and a GET, sends nothing, and survives a dead serve",
   "urlopen(" in _fx and "data=" not in _fx and "POST" not in _fx
   and "no live serve" in _fx and "shared_decode" in _fx)
# The queue line says WHY requests wait when the engine says why, and says nothing invented when it does not.
ck("the queue line splits waiting into scheduling capacity and deferred when the engine publishes it",
   "for scheduling capacity" in monjs and "deferred" in monjs
   and 'live.waiting_capacity' in monjs and 'live.waiting_deferred' in monjs
   and 'live.preemptions_total' in monjs and "preempted" in monjs
   # 2026-12-07: the split, the since-launch total and the swapped count measured 55 characters against a
   # 24-character card, so they moved to the tooltip. The WINDOW qualifier moved with them and must still be
   # stated somewhere a reader can get it -- a preempt count with no window is a cumulative mean wearing a
   # window's clothes, which is the mistake this check was written to catch.
   and "OVER THE SELECTED WINDOW" in (WEB / "monitor.html").read_text()
   and 'title="The engine' in (WEB / "monitor.html").read_text())
ck("preemptions since launch are shown next to the window count, because a preempt costs a whole re-prefill",
   "live.preemptions_total" in monjs and "re-prefills" in monjs)
# vllm:iteration_tokens_total calls itself "tokens per engine step" and is not one on 0.32.0: a whole chunked
# prefill arrives in a single record (measured: a 29,969-token prompt produced records 29,969 / 4 / 1). The page
# has to name the counter's unit, not a chunk size it cannot verify -- and the measurement goes in the tooltip.
ck("the iteration line names the counter's unit instead of claiming a step size",
   "iteration record" in monjs and "prompt whole, decode per step" in monjs
   and "tokens per engine step" not in monjs and "steps per request" not in monjs)
ck("and the tooltip carries the measurement that made the wording change",
   "29,969" in (WEB / "monitor.html").read_text()
   and "max-num-batched-tokens" in (WEB / "monitor.html").read_text())
ck("a cumulative mean is labelled as one on the page",
   monjs.count("(since launch)") >= 2 and "const pick = (k) =>" in monjs,
   f"{monjs.count('(since launch)')} labels")
# the pane used to open empty on a serve doing 100 tok/s: an empty panel next to a busy engine is the one
# UI lie nobody notices. It follows the newest visible row -- active first, since that is the one moving --
# until you click a row, and the button that gets it back is in the bar, not hidden in a keyboard shortcut.
ck("the request list follows the newest row until you click one",
   'follow = true' in monjs and 'id="follow"' in (WEB / "monitor.html").read_text()
   and "rows.find(active) || rows[0]" in monjs and 'aria-pressed="true"' in (WEB / "monitor.css").read_text(),
   monjs[monjs.find("follow = true") - 40:monjs.find("follow = true") + 20])
# Two ways the per-request numbers misled on the live merged page. (a) The "Last decode speed ... One stream"
# card substituted the engine-wide 1/step when the record's own speed was missing: 27.4 tok/s next to a
# request that decoded at 87.8. (b) A request's prefill was not shown per request at all, so a 250k-token
# prompt looked indistinguishable from a 22-token one, and the only prefill on the page was a 2 s mean.
ck("the Last decode speed card shows that request's own speed, or says it has none",
   "lt.predicted_per_second" in monjs and "1e3 / rate.itl_ms : null" not in monjs
   and "no speed for that record" in monjs, monjs[monjs.find('text("speed-note"') - 200:monjs.find('text("speed-note"')])
# What a row carries (2026-11-15): the token counts -- a 250k prompt must not look like a 22-token one -- its own
# prefill and decode SPEEDS, what it cost the user (first token, whole request), and its id. The spans in seconds
# used to be printed there as well, which stated a fact twice: the two tok/s figures one line above are computed
# FROM those spans. They stay in the detail pane and in the wall-clock split, where there is room to say what they
# include. The harness (tests/render-monitor.mjs) rejects a rendered row that prints a span, prints "HTTP 200" on
# a healthy request, wears a crowding chip below 1.5 streams, or omits its id.
ck("a row names its token counts, its own prefill speed, and what it cost the user -- and not the spans the "
   "speeds are computed from",
   'rqSpeed("prefill", t.prefill_tok_s' in monjs and "fmt(u.prompt_tokens ?? 0, 0)} → " in monjs
   and "`first token ${seconds(r.first_token_s)}`" in monjs and "`all in ${seconds(total)}" in monjs
   and "${seconds(t.prefill_s)}" not in monjs and "${seconds(t.decode_s)}" not in monjs
   and "${seconds(t.queue_s)}" in monjs, "queue stays: it is the part of first token the user could not see")
ck("a status is printed on a row only when it is not what it should be, and crowding only when it can explain "
   "a rate (a chip on every row outvotes the chips that mean something)",
   "const bad = r.http_status && (r.http_status < 200 || r.http_status >= 300)" in monjs
   and "bad ? `HTTP ${r.http_status}`" in monjs and "r.shared_decode >= 1.5" in monjs,
   monjs[monjs.find("const bad = r.http_status") - 120:monjs.find("const bad = r.http_status") + 60])
ck("the wall-clock card splits that one request into queue, prefill and decode",
   'id="wall-split"' in (WEB / "monitor.html").read_text() and "queue ${seconds(lt.queue_s)}" in monjs)
# vLLM credits prompt_tokens_total at request END: a 180,066-token prefill read 0 tok/s for its whole duration
# and then 89,580 in one 2 s poll. The line has to say that rather than look live.
# The caveat lives in the MARKUP now, not in JS: the line measured 45 characters on a 24-character card, so
# "(credited at request end)" was past the clip -- and a caveat about WHEN a counter is credited is exactly the
# kind a reader needs before believing it, which is what a tooltip is for. tip() captures the markup's own title as
# its base, so the durable sentence and whatever a poll appends (cache share, req/min) both survive.
_pt = monjs.split('text("prompt-toks"')[1][:200] if 'text("prompt-toks"' in monjs else ""
_monhtml = (WEB / "monitor.html").read_text()          # monhtml is bound further down this file; not yet
ck("the prompt tok/s line says it is credited at request end, not measured live",
   "credited at request end" in _monhtml.lower() and "180,066" in _monhtml
   and "credited at request end" not in _pt)
ck("and the tails a poll appends are reachable instead of clipped",
   'tip("waiting"' in monjs and 'tip("prompt-toks"' in monjs and "function tip(id, tail)" in common_js
   and "preempted since launch" in monjs and "dataset.tipBase" in common_js)
# The rates people ask the page for -- single-stream and aggregate decode, prefill -- lead it, at display
# size, and each one says what it is computed from. Row 0 comes before the per-request cards.
monhtml = (WEB / "monitor.html").read_text()
ck("the four rates lead the Monitor, before the per-request cards",
   monhtml.index("grid--rates") < monhtml.index('id="speed"'), "rates row is not first")
ck("the page says what ended the previous boot, in the firmware record's own terms",
   'id="death-line"' in monhtml and "machine check in the" in monjs and "who they blame" in monjs
   and "the boot before this one ended with a" in monjs
   and '#death-line[data-tone="danger"]' in (WEB / "monitor.css").read_text())
ck("they are rendered at display size",
   'class="value value--xl"' in monhtml and ".value--xl{font-size:var(--st-fs-display)}" in (WEB / "web.css").read_text())
ck("all four rate slots exist and are written",
   all(f'id="{i}"' in monhtml and f'("{i}"' in monjs
       for i in ("rate-gentot", "rate-gen", "rate-prefill", "rate-step")))
# The per-stream mean used to be the first headline on this page. It is not any more, and the reason is on the
# record rather than in a design note: it divides the summed rate by the running gauge, which counts a request
# in the middle of a chunked prefill as running, and it invited the comparison "why is the aggregate smaller
# than one stream" that the step census in notes/context-256k.md answers (47.6% of wall seconds hold no request,
# 5.9% of records carry a ~1 s prefill chunk, 1.62 streams decode per record). A count cannot be misread that way.
ck("the decode headline row shows COUNTS, not a per-stream average",
   'big("rate-gentot", sn.generation_tokens_total, "tok out")' in monjs
   and "generation_tokens_total" in (monhtml + monjs) and 'id="rate-gentot"' in monhtml
   and 'id="rate-stream"' not in monhtml)
# Two generations of the same mistake have lived in this one slot, so both are named here. `tok/s` (a per-stream
# mean, killed because it divided by the running gauge, which counts a request sitting in a chunked prefill as
# decoding), and `decode_tok_s` (2026-11-04: generated tokens over the ITL family's sum, labelled "summed, decode
# time" when that sum is STREAM-seconds -- a per-stream rate in a summed card's clothes, 17.3 tok/s where the same
# span summed to 45.1 over wall seconds). The payload keeps the per-stream figures for the request rows and the
# titles; they must never reach a card's value, slot list or waveform. The prefill card is the deliberate
# exception: its headline IS a per-prefill-second rate, and its label and note line say so.
ck("the decode card's headline is the SUMMED figure -- output per WALL second -- and its label names that denominator",
   'big("rate-gen", wallV, "tok/s")' in monjs
   and "A.generation_tok_s : rate.generation_tok_s" in monjs
   and "Decode · summed, wall second" in monhtml
   and "Decode · summed, decode time" not in monhtml
   and '"decode_tok_s"' not in monjs and '"stream_tok_s"' not in monjs
   and "decode_time_pct" not in monjs and "prefill_tok_s_credited" not in monjs
   and "decode_tok_s" not in monhtml)
ck("the per-stream reading is NOT dropped: it sits on the note line with its unit spelled, and the fan-out is the "
   "multiplier that reaches the headline from it",
   'slot("note-gen", isnum(perS) && isnum(streamsV)' in monjs
   and "A.decode_stream_tok_s : rate.decode_stream_tok_s" in monjs
   and "tok/stream-s" in monjs and "\\u00d7${fanS(streamsV)}" in monjs and "% dec" not in monjs
   and "no decode step" in monjs,
   "with no decode step in the window that pair has no denominator, so the slot says which case it is; the headline "
   "keeps its denominator (wall seconds always exist), a measured 0 included")
ck("a small fan-out prints with enough digits to check by hand: the harness multiplies the printed pair against the "
   "headline, and two decimals made 0.0168 into x0.02 (168 x 0.02 = 3.4 against a headline of 2.8)",
   "const fanS = (v) => v < 0.1 ? v.toFixed(3) : (v < 10 ? v.toFixed(2) : dnum(v, 1));" in monjs
   and "${fanS(streamsV)}" in monjs
   and "streamsV < 10 ? streamsV.toFixed(2) : dnum(streamsV, 1)}" not in monjs)
ck("the card's spans line and poll line stay on the headline's basis (no silent switch to the per-stream figure "
   "mid-card), and the note line says when a window has no decode step",
   'spanList("generation_tok_s")' in monjs and 'spanList("decode_stream_tok_s")' not in monjs
   and "poll \\u00b7 no window" in monjs and '"poll \\u00b7 no decode step"' not in monjs)
# The summed headline IS upstream's own basis -- vLLM's stat line divides the same generated tokens by the same
# interval. Verified against the engine's own printed lines on 2026-11-04: the lines imply 228,295 tokens since
# boot, the counter says 228,333 (0.02%). What readers compare the card to is the LOG, and the log is a different
# statistic: vLLM writes the line at DEBUG level when the engine is idle, so the lines an operator tails are an
# unweighted mean over the busy 10 s intervals -- over one 903 s span the printed lines averaged 42.4 tok/s while
# the same tokens over all 903 s were 19.7, 2.15x apart, and the missing factor is the duty cycle. The card answers
# that objection with the two factors the span measured, and the waveform labels its own busy count.
ck("the card states what the fan-out is made of, in figures the span itself measured (busy x streams while busy)",
   "A.busy_frac" in monjs and "A.streams_while_busy" in monjs and "busy x " in monjs
   and "logger.debug if" in monjs and "self.engine_is_idle" in monjs
   and "A.busy_frac * A.streams_while_busy" not in monjs,
   "the sentence has to be built from the span's own fields; nothing on the page multiplies factors it did not read")
ck("the summed waveform names its busy count instead of leaving `20/90` to be guessed",
   'keptWord: "busy"' in monjs and '${keptWord ? keptWord + " " : ""}' in monjs)
ck("a cumulative counter's delta line carries no sign -- it cannot go negative without a restart, and the same slot "
   "says `reset` when one happened -- because the character is what the six-digit case needs",
   'parts.push(`${name} ${dnum(v)}`)' in monjs and "`${name} +${dnum(v)}`" not in monjs,
   "measured on the live launch: `15m +79,766 · 14m +79,766` is 25 characters, and the tightest 4-up column is 24")
ck("the trends waveform keeps the summed-wall basis and says why (a per-stream denominator does not exist in a "
   "window that was all prefill)",
   "hist.map((h) => h.gen_tok_s)" in monjs and "summed over WALL seconds" in monjs
   and "Decode · summed, trend" in monhtml)
ck("the payload keeps the per-record figures the new card and its waveform read",
   "hist.map((h) => h.gen_per_step)" in monjs
   and open(os.path.join(ROOT, "serve/webui.py")).read().count("gen_per_step") >= 4)
ck("the step card reconciles the step rate with the token rate (xN tokens a step, five characters in a slot)",
   "rate.tokens_per_step" in monjs and "\\u00d7${tps.toFixed(2)}" in monjs and "tokens a step" in monjs)
ck("one poll's read rate subtracts the cached prefix tokens too",
   abs(st["rate"]["prompt_read_tok_s"]
       - ((cur2["prompt_tokens_total"][0] - prev["prompt_tokens_total"][0])
          - (cur2["prefix_cache_hits_total"][0] - prev["prefix_cache_hits_total"][0])) / 10.0) < 1e-9,
   str(st["rate"]["prompt_read_tok_s"]))
ck("and the page says so when the cache is serving: `N% cache` in the prefill card's note slot",
   # 2026-12-07: the "read" that used to trail this label was 5 characters on a 24-character card; the caveat
   # about WHEN the counter is credited is in the markup's own title now, and this slot carries the number alone.
   "% cache`" in monjs and "prompt_read_tok_s" in monjs and "prompt tok/s" in monjs
   and "prompt tok/s read" not in monjs)
ck("the prefill rate names which of its two numbers is showing",
   "from KV growth" in monjs and "exact \\u00b7 credits at end" in monjs)
ck("the page says how old its numbers are (the sentence is the slot's title, in the markup and in what the page "
   "writes into it)", 'id="fresh"' in monhtml and " ago" in monjs
   and "How old these numbers are" in (monhtml + monjs))
ck("the page refetches on the engine's beat", "setTimeout(poll, 1000)" in monjs)
# The waveforms belong in one row, not sprinkled through the value cards: four series over the same span,
# each with last/peak/avg attached. (The aggregate series used to be drawn twice -- once big, once small.)
_trend = monhtml.split('grid--trends')[1].split("</section>")[0]
_rates = monhtml.split('grid--rates')[1].split("</section>")[0]
ck("every activity waveform is in the one trends row",
   all(f'id="{i}"' in _trend for i in ("perstep-spark", "gen-spark", "prefill-spark", "running-spark")))
ck("no waveform is left behind in the value cards",
   'class="sparkline' not in _rates
   and monhtml.split('grid grid--4 engine')[1].split("</section>")[0]
       .count('id="gen-spark"') == 0)
ck("the KV pool draws a waveform on a 0-100 axis, and the progress bar is gone",
   'id="kv-spark"' in monhtml and 'id="kv-bar"' not in monhtml
   and "{ baseLo: 0, baseHi: 100 }" in monjs
   and ".sparkline[data-tone=warn] .spark{color:var(--st-warn)}" in (WEB / "web.css").read_text())
ck("sparklines take an axis from the caller instead of always autoscaling",
   "baseLo = null" in (WEB / "common.js").read_text()
   and 'lo: 0, hi: "peak"' in monjs)
# An anchored series with no samples drew nothing at all: an empty box reads as a broken page, when the truth is
# "nothing is running". The axis's zero now gets drawn (faint, dashed, under the data) so a series at zero reads
# as a line lying on the axis and a series with no samples still shows where nothing-happening is. For the
# autoscaled series the line goes where zero is, because crossing it (the pool draining) is the event there.
ck("the axis zero is drawn, under the data, and styled faint",
   'class: "spark-base"' in (WEB / "common.js").read_text()
   and ".spark .spark-base{stroke:var(--st-ink-muted);opacity:.5}" in (WEB / "web.css").read_text())
ck("a series with no samples keeps its axis line instead of an empty box",
   "if (xs.length < 2) { el.replaceChildren(svg); return; }"
   in (WEB / "common.js").read_text())
# "no series yet" made the reader guess between nothing-running, counter-dead and page-broken. Each waveform now
# says which, in its own words, and names the axis the flat line sits on.
ck("an empty waveform says why in the series' own terms, not 'no series yet'",
   '"no series yet"' not in monjs
   and "no records this window" in monjs and "0 streams" in monjs and "did not grow" in monjs
   and "nothing generated" in monjs
   and "drawn on a ${dnum(lo)}..${dnum(top)} axis" in monjs)
ck("a peak axis is never computed as Math.max() of nothing (which is -Infinity)",
   'Math.max(...xs, 0)' in monjs and "isFinite(lo) || !isFinite(hi)" in (WEB / "common.js").read_text())
# The per-card cards: busy and VRAM as waveforms on honest axes (0..100, and 0..the card's own VRAM), and
# aligned by bus id / card name so a card vanishing from sysfs cannot plot its neighbour's numbers.
_ck2 = (WEB / "common.js").read_text()
ck("a caveat on a headline number is note-sized, not headline-sized",
   'function qual(t) {' in _ck2 and '.qual{font-size:var(--st-fs-xs)' in (WEB / "web.css").read_text())
# "(since launch)" sat inside value--sm elements, set in the headline's own size -- three words louder than
# the measurement they qualify, which is backwards. The qualifier helper carries them instead.
ck("the tokens-per-step clause falls back to the since-launch ratio, labelled, when the window has none",
   "sn.itl_ms / sn.tpot_ms" in monjs and "Since launch - this window holds no" in monjs)
ck("the since-launch caveats on the headline stats ride the qualifier",
   monjs.count("qualText(") >= 2 and '"since launch"' in monjs
   and 'text(id, ms(pick(k)) + (isnum(rate[k])' not in monjs)

ck("a GPU card draws one labelled wave per sensor, and no busy bar",
   _ck2.count('spark--gpu') >= 1 and 'class="bar"' not in _ck2
   and all(f'["{lab}"' in _ck2 for lab in ("busy", "VRAM", "sclk", "W", "mem"))
   and "rows.push([tlab," in _ck2 and "{ baseLo: 0, baseHi: ceils[j] }" in _ck2 and "/ 2 ** 30" in _ck2)
ck("edge is text only, and each sensor row says what file it comes from",
   "const rows = [[\"busy\", \"gpu_busy_percent\"]" in _ck2 and "GDDR7" in _ck2
   and "temp*_crit" in _ck2)
ck("each wave gets its own ceiling, not an autoscaled one, and the temperature axis comes from the card's own "
   "published limit",
   "ceils = [100, vramCeil, sclkPeak, powerCeil]" in _ck2 and "ceils.push(tempCeil)" in _ck2
   and "const tempCeil = g.temp_crit_c || 110;" in _ck2
   and "Math.max(g.power_cap_w || 0, powerPeak)" in _ck2)
ck("each temperature wave is graded against its own sensor's published crit, and power never gets coloured",
   "g[kt] > 0.98 * kc" in _ck2 and "g[kt] > 0.95 * kc" in _ck2
   and "j === memIdx ? \"temp_mem_c\" : \"temp_c\"" in _ck2
   and "memCeil = g.temp_mem_crit_c || tempCeil" in _ck2)
# A page newer than the serve it reads must not name a sensor that build never took: an in-serve Monitor started
# before the three-sensor read reports temp1 only, so the headline row is labelled from the payload and the mem
# row is drawn only when there is a mem number behind it.
ck("the headline temperature row is labelled by what the payload carries, and the mem row appears only when the "
   "build reports mem",
   'isnum(g.temp_junction_c) ? "junction"' in _ck2 and 'isnum(g.temp_edge_c) ? "edge"' in _ck2
   and "const hasMem = isnum(g.temp_mem_c) || ghist.some" in _ck2 and "if (hasMem)" in _ck2)
ck("each card's waveform is matched by bus/card id, not by position",
   "c.bus === g.bus" in _ck2 and "c.card === g.card" in _ck2)
ck("both pages feed the card history to it",
   "gpuCard(g, s.gpus_history || [])" in monjs and "gpuCard(g, s.gpus_history || [])" in (WEB / "about.js").read_text())
ck("a card's caption carries the thermal trio and busy, each as peak and average, with the span named",
   all(x in _ck2 for x in ('"temp_c"', '"temp_mem_c"', '"power_w"', '"sclk_mhz"', "busy avg", "pts over",
                           "crit")))
# The PCIe panel is gone (2026-11-05). What it printed either fits in one word on the card -- the generation --
# or stays in the account that a short link opens. What must not come back is the panel's alarm: its rows
# coloured and its spark moved through a normal weight load at a full 32.0 GT/s, which is the state nobody acts
# on, and the one state worth colouring (a link under its rating) read the same as all the rest.
ck("no PCIe panel is left on the page: no section, no per-chain row, no AER waveform",
   'id="pcie"' not in monhtml and 'id="pcie-spark"' not in monhtml and 'class="pcie-rows"' not in monhtml
   and 'class="card pcie-card"' not in monhtml and "pcieRow(" not in monjs and "perPoll" not in monjs)
ck("the account moved under the cards rather than vanishing with the panel, and stays inside the hardware screen",
   monhtml.index('id="gpus"') < monhtml.index('id="pcie-detail"') < monhtml.index('id="watchdog"')
   and monhtml.index('id="pcie-detail"') > monhtml.index('id="band-hardware"')
   and "paintPcieDetail(s);" in monjs)
ck("a card states its link as a generation, not a GT/s string -- the string nobody reads as one generation short",
   "Gen${v}" in _js["common.js"] and "${gt(lk.gen)}" in _js["common.js"]
   and "${lk.width ||" in _js["common.js"]
   and "GT/s" not in "\n".join(l for l in _js["common.js"].splitlines() if not l.strip().startswith("//")),
   sorted({l.strip() for l in _js["common.js"].splitlines() if "GT/s" in l and not l.strip().startswith("//")})[:2])
ck("an AER counter name still carries its kind wherever it is printed (a correctable NonFatalErr is not the "
   "same fact as an uncorrectable one)",
   "function aerKind(" in monjs and "/#(nf|ft)$/.test(k)" in monjs
   and 'put("uncorrectable", un.join' in monjs and 'put("correctable", cn.join' in monjs)
ck("an event keeps its wall-clock time, device and counter in the account, and says when the page saw none",
   'put("last event", ev ?' in monjs and "no counter moved while this page has been open" in monjs)
# tools/watch-live.py is the page's questions asked from a terminal. Its one hard property is that it observes:
# measuring someone else's concurrency by adding your own requests would contaminate exactly what is being read.
_wl = open(os.path.join(ROOT, "tools", "watch-live.py")).read()
compile(_wl, "watch-live.py", "exec")            # syntax only -- running it would sample and print
ck("the live watcher only reads: it never builds a request or sends a body to the serve it is watching",
   "urlopen(" in _wl and "Request(" not in _wl and "data=" not in _wl and "POST" not in _wl)
# tools/probe-load-link.py is the opposite instrument: it sends exactly one request, on purpose, to watch
# whether a PCIe link renegotiates around real card work. Its honesty line matters as much as its action: a short
# request cannot show whether a hop is marginal under a heavy transfer, and a reader who forgets that will
# over-read a clean result.
_pl = open(os.path.join(ROOT, "tools", "probe-load-link.py")).read()
compile(_pl, "probe-load-link.py", "exec")        # syntax only -- running it would load the serving box
ck("the link probe sends exactly one request, samples at a stated rate, and states what it cannot show",
   _pl.count("urllib.request.Request(") == 1 and "max_tokens" in _pl and "HZ = 10.0" in _pl
   and "what it cannot show is whether the hop is marginal under a heavy" in _pl)
# tools/prefix-replay.py answers "would a prefix cache pay for itself" by replaying the box's own conversation
# records. It is a GPU-free, read-only instrument: the one thing that would make its answer worthless is it putting
# load on the serve it is judging, so the checks are: no requests sent, the pool/block geometry taken from the live
# serve rather than remembered, and the recorded decision carrying the numbers it produced.
_pr = open(os.path.join(ROOT, "tools", "prefix-replay.py")).read()
compile(_pr, "prefix-replay.py", "exec")            # syntax only -- running it tokenizes four days of transcripts
ck("the replay only reads: one GET (/api/status for the pool), no POST, no request bodies, nothing sent to /v1",
   _pr.count("urlopen(") == 1 and "Request(" not in _pr and "POST" not in _pr and "/v1/" not in _pr)
ck("its geometry comes from the live serve, so the simulation cannot drift from the machine it is judging",
   "num_gpu_blocks" in _pr and "effective_attention_block_size" in _pr and "block_size" in _pr
   and "1175" in _pr.split("def main")[-1], "the 1175/880 pair may appear only as the fallback, not as the source")
_nd = open(os.path.join(ROOT, "notes", "prefix-cache-decision.md")).read()
ck("the recorded verdict states the numbers, the cost, and the two things that would reverse it",
   "98.1%" in _nd and "571,078,640" in _nd and "99.1%" in _nd and "num_preemptions_total" in _nd
   and "977,726" in _nd and "3.2%" in _nd and "4,992" in _nd and "538" in _nd)
ck("and it records the short-prompt re-measurement that could have reversed it, with the mechanism number",
   "1.00" in _nd and "188 ms" in _nd and "3,323" in _nd and "5056943" in _nd
   and "955,136" in _nd and "83.0%" in _nd,
   [k for k in ("1.00", "188 ms", "3,323") if k not in _nd])
ck("and the README points at it instead of quietly asserting the old default forever",
   "prefix-cache-decision.md" in open(os.path.join(ROOT, "README.md")).read())
# serve/native.sh now carries two kinds of default, and the difference between them is the point: a knob
# that changes what a measured number means lives in the launcher next to its measurement, while a fact about THIS
# machine lives in a machine-local file the launcher sources and names in the log
# (notes/launch-methodology.md section 10). Checked by running the launcher's own preview, not by reading for a
# string: the recipe of a running serve was overwritten by a DRY run on 2026-11-04, and the About page of a cache-off
# engine then described a cache-on launch for 20 minutes.
lfsrc = open(ROOT + "/serve/native.sh").read()
ck("the repo's own bind default is loopback, which is also upstream's (`args.host or \"127.0.0.1\"`)",
   ': ${HOST:=127.0.0.1}' in lfsrc and '--host "$HOST"' in lfsrc and "--host 0.0.0.0" not in lfsrc)
ck("the prefix cache is ON by default, which is upstream's default, and PREFIX_CACHE=0 still turns it off",
   ': ${PREFIX_CACHE:=1}' in lfsrc and '[ "$PREFIX_CACHE" = 0 ]' in lfsrc,
   [l.strip() for l in lfsrc.splitlines() if "PREFIX_CACHE" in l and not l.startswith("#")][:3])
ck("and the new default cites the measurement that argued the other way, so the next person inherits the argument",
   "5056943" in lfsrc and "ttft_breakdown.py" in lfsrc and "2.8k" in lfsrc,
   "this is how PREFIX_CACHE ended up off on one launcher and on on the other: the default outlived the reason")


def _dry(extra):
    env = {**os.environ, "DRY": "1", "FORCE": "1", "MAXLEN": "262144", "NSEQ": "32", "NBT": "8192"}
    env.update(extra)
    r = subprocess.run(["bash", ROOT + "/serve/native.sh"], env=env,
                       capture_output=True, text=True, timeout=180)
    txt = r.stdout + r.stderr
    return txt, next((l for l in txt.splitlines() if l.startswith("launch:")), "")


def _dry_rc(extra):
    """Same preview, keeping the exit code: the bind rule below is a refusal, and a refusal that only shows up in
    a line of output while still exiting 0 is a warning, not a rule."""
    env = {**os.environ, "DRY": "1", "FORCE": "1", "MAXLEN": "262144", "NSEQ": "32", "NBT": "8192"}
    env.update(extra)
    r = subprocess.run(["bash", ROOT + "/serve/native.sh"], env=env,
                       capture_output=True, text=True, timeout=180)
    return r.returncode, r.stdout + r.stderr


with tempfile.TemporaryDirectory() as td:
    _out, line = _dry({"LOCAL_ENV": str(Path(td) / "absent.env")})
    ck("with no machine-local env the launch binds loopback, and the cache stays on",
       "--host 127.0.0.1" in line and "--no-enable-prefix-caching" not in line, line[:220])
    _le = Path(td) / "box.env"
    # 127.0.1.1 is this host's own name, on lo. Legal under the bind rule below, and it proves the rule is about
    # the loopback NET rather than one spelling -- a check that used 10.20.30.40 here was asserting, until
    # 2026-11-19, that a machine-local file could put the engine on a routable address.
    _le.write_text("HOST=127.0.1.1\n")
    _out2, line2 = _dry({"LOCAL_ENV": str(_le)})
    ck("a machine-local env beats the repo default and names itself in the log",
       "--host 127.0.1.1" in line2 and "local env: " + str(_le) in _out2, line2[:180])
    _out3, line3 = _dry({"LOCAL_ENV": str(_le), "PREFIX_CACHE": "0"})
    ck("PREFIX_CACHE=0 remains the escape hatch, and is the only thing that re-adds the flag",
       "--no-enable-prefix-caching" in line3, line3[-200:])
    # The bind rule. serve/gateway.py is the only socket this box puts on a LAN address, and it is where the
    # decisions live: it refuses the 23-path engine control plane (vLLM's --api-key guards four prefixes: /v1 /v2
    # /inference /cohere -- and not /tokenize, /classify, or any of the control plane), and its own key is asked
    # of remote peers. An engine bound to a routable address walks past both. Until 2026-11-19 the box's own env
    # carried HOST=0.0.0.0, kept from ever applying only because a LATER line set HOST again.
    _bad = Path(td) / "lan.env"
    _bad.write_text("HOST=10.20.30.40\n")
    _rc, _txt = _dry_rc({"LOCAL_ENV": str(_bad)})
    ck("a machine-local env can no longer put the ENGINE on a routable address: the launcher refuses",
       _rc != 0 and "FATAL" in _txt and "serve/gateway.py" in _txt, _txt[-300:])
    ck("and refusing means exiting nonzero, not printing and launching anyway",
       not any(l.startswith("launch:") for l in _txt.splitlines()), _txt[-200:])
    _rc2, _txt2 = _dry_rc({"LOCAL_ENV": str(_bad), "ALLOW_LAN_ENGINE": "1"})
    ck("the operator can still say it out loud -- and is told, in the same breath, what they are walking past",
       _rc2 == 0 and any(l.startswith("launch:") for l in _txt2.splitlines())
       and "WARN" in _txt2 and "control plane" in _txt2, _txt2[:200])
    _meta = Path(td) / "meta.json"
    _side = subprocess.run(["pgrep", "-cf", "webui[.]py"], capture_output=True, text=True).stdout.strip()
    _out4, _l4 = _dry({"LOCAL_ENV": str(_le), "WEBUI": "1", "WEBUI_META": str(_meta)})
    _side2 = subprocess.run(["pgrep", "-cf", "webui[.]py"], capture_output=True, text=True).stdout.strip()
    ck("a preview touches no state: DRY writes no recipe file and starts no sidecar",
       not _meta.exists() and "NOT written (preview)" in _out4 and _side == _side2,
       f"sidecars {_side} -> {_side2}; recipe file written: {_meta.exists()}")
    _env = {**os.environ, "METAONLY": "1", "FORCE": "1", "MAXLEN": "262144", "NSEQ": "32", "NBT": "8192",
            "LOCAL_ENV": str(_le), "WEBUI": "same", "WEBUI_META": str(_meta)}
    _r = subprocess.run(["bash", ROOT + "/serve/native.sh"], env=_env,
                        capture_output=True, text=True, timeout=180)
    _m = json.loads(_meta.read_text()) if _meta.exists() else {}
    ck("METAONLY=1 refreshes the recipe file of a launch that is already up, and records the address it bound",
       _r.returncode == 0 and _meta.exists() and _m.get("host") == "127.0.1.1"
       and _m.get("prefix_cache") == "1" and "nothing started" in (_r.stdout + _r.stderr),
       str(_m)[:240])


def _localenv():
    return Path.home() / ".config/r9700-stack/native.env"


# 2026-11-19: this check used to demand "HOST=0.0.0.0" in the box file, which stopped being true the day a gateway
# took the LAN-facing port -- and it had been PASSING only because a SECOND HOST= line later in the file overrode
# the first. That is the failure class this file keeps running into: a fact stated twice, with the meaning carried
# by ordering. So the rule is now what the box actually is: ONE address on the LAN (the door), everything behind it
# loopback, and no line in the file that would re-expose the engine if someone tidied the file.
_lenv = _localenv().read_text()
ck("this box's machine-local env exists, exposes exactly one address (the door), and lives outside the repo",
   _localenv().exists() and not str(_localenv()).startswith(ROOT)
   and _lenv.count("HOST=0.0.0.0") == 0
   and [l.split("=")[1].split()[0] for l in _lenv.splitlines() if l.startswith("HOST=")] == ["127.0.0.1"]
   and "GATEWAY_BIND=0.0.0.0" in _lenv and "R9K_WEB_BIND=127.0.0.1" in _lenv,
   str(_localenv()) + " " + str([l for l in _lenv.splitlines() if l.startswith("HOST=")])[:80])
# The Monitor's sidecar binds loopback for the same reason the engine does now: the repo default is loopback
# (0f64838 -- /api/* carries the engine config and the request records), and the page is READ from other machines
# through the door (http://<box>:8080/monitor routes /monitor /about /web/* /api/* to PAGES). A page bound to
# every interface is a page that answers POSTs from anyone on the network, so the box's file says 127.0.0.1 and the
# operator's direct route to :8181 is an ssh tunnel. Both launchers read that file the same way.
_wsh = open(os.path.join(ROOT, "serve/webui.sh")).read()
_libenv = open(os.path.join(ROOT, "serve/lib/localenv.sh")).read()
ck("the sidecar's bind is resolved flag -> machine-local file -> repo default, and passed explicitly on the "
   "command line so the running process states its own bind (the file's PATH default lives in the helper now, and "
   "webui.py still reads R9K_WEB_BIND from the environment)",
   ': "${LOCAL_ENV:=$HOME/.config/r9700-stack/native.env}"' in _libenv and "lib/localenv.sh" in _wsh
   and 'BIND=${WEBUI_BIND:-${R9K_WEB_BIND:-127.0.0.1}}' in _wsh and 'ARGS+=(--bind "$BIND")' in _wsh
   and "bind $BIND" in _wsh)
ck("a fact meant for a child process is sourced with set -a, in the one place every launcher now sources",
   # Sourcing alone only makes shell variables. Measured the same day: a sidecar restarted from a hand-typed
   # command that sourced the file came up on 127.0.0.1:8099 while the file said 0.0.0.0, because webui.py reads
   # R9K_WEB_BIND out of the ENVIRONMENT as its --bind default. Since 2026-11-15 the sourcing itself lives in
   # serve/lib/localenv.sh -- which also keeps the file a DEFAULT, so an exported value from the caller wins.
   'set -a; . "$LOCAL_ENV"; set +a' in _libenv
   and all("lib/localenv.sh" in open(os.path.join(ROOT, "serve/" + n)).read()
           for n in ("webui.sh", "native.sh", "gateway.sh", "embed.sh", "embed-watch.sh")),
   "the helper or a launcher went back to sourcing the file inline")
ck("this box's file states the bind addresses -- the gateway that faces the LAN, and the engine behind it",
   all(k in _localenv().read_text() for k in ("HOST=127.0.0.1", "PORT=8180", "GATEWAY_BIND=0.0.0.0",
                                              "GATEWAY_PORT=8080", "EMBED_BIND=127.0.0.1")), str(_localenv()))
_dr = subprocess.run(["bash", os.path.join(ROOT, "serve/webui.sh")], capture_output=True, text=True, timeout=120,
                     env={**os.environ, "DRY": "1", "WEBUI_PORT": "8099"})
ck("DRY=1 previews the sidecar command line bound loopback (the door fronts it), and starts and kills nothing",
   _dr.returncode == 0 and "--bind 127.0.0.1" in _dr.stdout and "--bind 0.0.0.0" not in _dr.stdout
   and "nothing started, nothing stopped" in _dr.stdout,
   (_dr.stdout + _dr.stderr)[:240])
_dr2 = subprocess.run(["bash", os.path.join(ROOT, "serve/webui.sh")], capture_output=True, text=True, timeout=120,
                      env={**os.environ, "DRY": "1", "WEBUI_PORT": "8099", "LOCAL_ENV": "/nonexistent-box.env"})
ck("with no machine-local file the preview falls back to the repo default, loopback",
   "--bind 127.0.0.1" in _dr2.stdout and "--bind 0.0.0.0" not in _dr2.stdout, (_dr2.stdout)[:240])
# Which bind a live process proves. The two DRY checks above prove what webui.sh WOULD start; this one proves what
# the box is actually answering on. Changed on 2026-11-05: it used to demand `0.0.0.0:8099`, which was a sidecar
# someone had started by hand -- so the test decided the box's launch, and failed the moment that hand-started
# process was stopped. This box's standing Monitor is the one INSIDE the serve (WEBUI=same, on the engine's own
# port); a standalone sidecar is opt-in. So: the engine's port must be bound the way the file says, and any
# sidecar that happens to be running is checked too -- running none is the configuration, not a failure.
# Which bind a live process proves. Changed on 2026-11-15, when a gateway took the port this box answers on
# (serve/gateway.py, port: routes one port to vLLM + the two llama.cpp CPU serves) and the engine moved to
# loopback 127.0.0.1:8180. The old form demanded that the ENGINE reach the LAN ("0.0.0.0:8080" in ss). It still
# passes -- but now it passes because of the gateway, so saying "the engine reaches the LAN" would be a lie the
# test would keep telling after the truth changed. State both halves of what is true now.
_ss = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=30).stdout
ck("the port this box stands on is the gateway, bound for the LAN as the machine-local file says",
   "0.0.0.0:8080" in _ss, "ss -ltn | grep 8080")
ck("and the engine behind it is loopback-only: reachable on 127.0.0.1:8180, absent from 0.0.0.0:8180",
   "127.0.0.1:8180" in _ss and "0.0.0.0:8180" not in _ss,
   [l.split()[-1] for l in _ss.splitlines() if ":818" in l or ":808" in l])
_ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=30).stdout
_side = sorted({m.group(1) for m in re.finditer(r"serve/webui\.py --port (\d+)", _ps)})
ck("and every standalone sidecar that IS running is bound loopback, with the door the only way to it from the "
   "network (running none is fine: the standing Monitor is the plugin inside the serve, not a second port)",
   all(f"127.0.0.1:{p}" in _ss and f"0.0.0.0:{p}" not in _ss for p in _side),
   f"sidecars up: {_side or 'none'}; sockets: {[l.split()[-1] for l in _ss.splitlines() if ':81' in l][:4]}")
# The same proof for the ONE address the box does expose. GATEWAY_ADMIN is not set on this box, and the path asked
# for here is a read-only one, so the check is safe even if that changes -- what it must never become is a test
# that puts the running model to sleep in order to prove it is not reachable.
try:
    import urllib.request as _ur
    with _ur.urlopen(_ur.Request("http://127.0.0.1:8080/get_world_size", data=b"", method="POST"), timeout=5) as _r:
        _live_admin = (_r.status, _r.read()[:120].decode("latin-1"))
except urllib.error.HTTPError as _e:
    _live_admin = (_e.code, _e.read()[:120].decode("latin-1"))
except OSError as _e:
    _live_admin = (None, str(_e))
ck("the live door refuses to hand the engine's control plane to whatever can reach it -- vLLM's --api-key guards "
   "only /v1 /v2 /inference /cohere, so the door is the one deciding",
   _live_admin[0] == 404 and "gateway_admin" in _live_admin[1], str(_live_admin)[:140])
ck("the decision note answers the measurement that turned the cache off instead of ignoring it",
   all(k in _nd for k in ("5056943", "285 ms", "ITEMS=0,66,152", "How it landed")),
   [k for k in ("5056943", "285 ms", "ITEMS=0,66,152", "How it landed") if k not in _nd])
ck("the measurement series says which recipe its numbers were taken on",
   "cache-off numbers" in open(os.path.join(ROOT, "notes/context-256k.md")).read()
   and "cache-off number" in open(os.path.join(ROOT, "README.md")).read())
ck("the local-env rule is written down, including the preview rule it came out of",
   all(k in open(os.path.join(ROOT, "notes/launch-methodology.md")).read()
       for k in ("LOCAL_ENV", "A box fact is not a repo fact", "a preview must not touch state")))

# tools/recipe-check.py exists because measuring things here needs config changes, and a test config left running
# silently changes the meaning of every number the Monitor shows. So: get "production" from the launcher itself (a
# copied default goes stale the day native.sh changes), and answer "改回来没有" in one command.
_rcs = open(os.path.join(ROOT, "tools", "recipe-check.py")).read()
import importlib.util as _ilu                                                   # noqa: E402
_spec = _ilu.spec_from_file_location("recipe_check", os.path.join(ROOT, "tools", "recipe-check.py"))
rc = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(rc)
_PROD_CMD = ("/venv/bin/vllm serve /models/M --served-model-name Qwen3.8 --host 0.0.0.0 --port 8080 "
             "--tensor-parallel-size 4 --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 8192 "
             "--gpu-memory-utilization 0.97 --kv-cache-dtype fp8_e4m3 --no-enable-prefix-caching "
             '--speculative-config {"method": "mtp", "num_speculative_tokens": 2} '
             '--compilation-config {"cudagraph_capture_sizes": [1,2,4], "max_cudagraph_capture_size": 256}')
_META = {"maxlen": "262144", "nseq": "32", "nbt": "8192", "kvdtype": "fp8_e4m3", "prefix_cache": "0", "mtp": "2"}
_CFG = {"enable_prefix_caching": "False", "cache_dtype": "fp8_e4m3"}
ck("the recipe check keeps no copy of the recipe: it asks the launcher (DRY=1) and reads the live serve",
   '"DRY": "1"' in _rcs and "FORCE" in _rcs
   and not any(n in _rcs for n in ("262144", "8192", "fp8_e4m3")),          # no copied defaults, anywhere
   "a default hardcoded outside TRUTH goes stale the day native.sh changes")
# what the box shows the network. The whole front-door design rests on one claim that lives in a file OUTSIDE
# this repo ("the engine, the sidecars and the page are loopback-only; the door is the only LAN socket"), so the
# recipe check reads it rather than trusting it.
_lan, _door, _eng = rc.exposure(8080, 8180)
ck("the exposure read finds exactly one of our sockets on a non-loopback address, and it is the door",
   len(_lan) == 1 and _lan[0].endswith(":8080"), str(_lan)[:140])
ck("and it lists OUR ports, not the box: ss here shows sshd, resolved and the engine's own rank sockets, and a "
   "report that sweeps them in hides the one fact that matters",
   not any(x.endswith((":22", ":53", ":8180", ":8181")) for x in _lan), str(_lan)[:140])
ck("it reports the door's key state rather than assuming it",
   isinstance(_door, dict) or _door in ("old", "down"), str(_door)[:140])
ck("the engine behind the door is asked what IT does with an uncredentialed model request",
   "credential" in _eng, _eng)
ck("the production launch, taken from this tree's own launcher, passes the check",
   rc.compare(_PROD_CMD, _CFG, _META) == [], str(rc.compare(_PROD_CMD, _CFG, _META)))
ck("a PREFIX_CACHE=1 test config left running is caught and named (the launcher says off, the box says on)",
   [d["key"] for d in rc.compare(_PROD_CMD, {**_CFG, "enable_prefix_caching": "True"},
                                 {**_META, "prefix_cache": "1"})] == ["enable_prefix_caching"])
ck("an NBT left at a probe value is caught, even though the engine publishes no such field (the meta carries it)",
   [d["key"] for d in rc.compare(_PROD_CMD, _CFG, {**_META, "nbt": "4096"})] == ["max_num_batched_tokens"])
ck("MTP raised for a probe is caught, and so is a KV dtype the box ended up running without asking for",
   [d["key"] for d in rc.compare(_PROD_CMD, _CFG, {**_META, "mtp": "3"})] == ["num_speculative_tokens"]
   and [d["key"] for d in rc.compare(_PROD_CMD, {**_CFG, "cache_dtype": "auto"},
                                      {**_META, "kvdtype": "auto"})] == ["kv_cache_dtype"])
# What a request may COMMIT is the fourth face, and the one the engine's measured config says least about: the
# knob becomes --override-generation-config, which reaches a min() inside vLLM's get_max_tokens, so a serve left
# running from a probe of it answers every request that sends no max_tokens at the probe's length while every knob
# the engine publishes still reads production. The production value comes off this tree's launcher -- the rule two
# cks above.
def _cfg_of(cmd):
    """An engine-config block consistent with a launch line's prefix-cache flag, so the ONLY thing that can differ
    in a compare() of a real launcher line is the knob under test."""
    return {**_CFG, "enable_prefix_caching": "False" if "--no-enable-prefix-caching" in cmd else "True"}


def _meta_of(cmd):
    """The same trick on the recipe side: every knob the fixture shares with a REAL launcher line is re-derived
    from that line, so the only thing left to differ in a compare() of one is the knob under test. The fixture's
    values belong to the hand-written _PROD_CMD above -- nseq 32 / mtp 2 was this box's shape when they were
    written, and the day NSEQ went to 16 and MTP to 1 the hardcoded copy made every real-line compare report two
    deviations no operator could act on (the ck below failed for exactly that reason, on knobs it never meant to
    touch). A flag the line does not carry keeps the fixture's value: those cks test absence-vs-recorded states."""
    args, _ = rc.parse_args(cmd)
    m = dict(_META)
    m["prefix_cache"] = "0" if "--no-enable-prefix-caching" in cmd else "1"
    for metakey, key in (("maxlen", "max_model_len"), ("nseq", "max_num_seqs"),
                         ("nbt", "max_num_batched_tokens"), ("kvdtype", "kv_cache_dtype")):
        flag = rc.TRUTH[key][0]
        if flag in args:
            m[metakey] = str(args[flag])
    sc = args.get("--speculative-config")
    if sc:
        try:
            n = json.loads(sc).get("num_speculative_tokens")
            if n is not None:
                m["mtp"] = str(n)
        except ValueError:
            pass
    return m


_PCMD = rc.production_args()
_CAP = json.loads((rc.parse_args(_PCMD)[0].get("--override-generation-config") or "{}")).get("max_new_tokens") or 0
ck("the launcher's production line carries the committed-token cap, so the gate has something to hold a live serve to",
   "--override-generation-config" in _PCMD and _CAP and "MAX_NEW_TOKENS" in rc.OPERATOR_KNOBS, _PCMD)
_CAP_CMD = _PROD_CMD + f' --override-generation-config {{"max_new_tokens": {_CAP}}}'
ck("an MAX_NEW_TOKENS left at a probe value is caught, and so is a recipe file that records no cap while the "
   "launcher passes one (a serve started by hand, or by a tree from before the clamp)",
   [d["key"] for d in rc.compare(_CAP_CMD, _CFG, {**_META, "max_new_tokens": str(_CAP - 1)})] == ["max_new_tokens"]
   and [d["key"] for d in rc.compare(_CAP_CMD, _CFG, _META)] == ["max_new_tokens"]
   and rc.compare(_CAP_CMD, _CFG, {**_META, "max_new_tokens": str(_CAP)}) == [],
   str(rc.compare(_CAP_CMD, _CFG, {**_META, "max_new_tokens": str(_CAP - 1)})))
# ... and 0 is the launcher's own word for "no clamp", so the flag's ABSENCE and a recorded 0 are the same state. A
# compare that treated them as two different recipes would name a deviation no operator could act on -- and would do
# it on every serve started with the stock behaviour deliberately restored.
_z = subprocess.run(["bash", str(rc.LAUNCHER)],
                    env=rc.clean_env({"DRY": "1", "FORCE": "1", "MAX_NEW_TOKENS": "0"}),
                    capture_output=True, text=True, timeout=120)
_ZCMD = next((l for l in (_z.stdout + _z.stderr).splitlines() if l.startswith("launch:")), "")[len("launch:"):].strip()
ck("MAX_NEW_TOKENS=0 sends no flag and records no cap: the two spellings of stock behaviour AGREE instead of "
   "diverging, and a cap the launcher does not pass against a meta that still carries one is a deviation",
   "--override-generation-config" not in _ZCMD
   and rc.compare(_ZCMD, _cfg_of(_ZCMD), {**_meta_of(_ZCMD), "max_new_tokens": "0"}) == []
   and rc.compare(_ZCMD, _cfg_of(_ZCMD), {k: v for k, v in _meta_of(_ZCMD).items() if k != "max_new_tokens"}) == []
   and [d["key"] for d in rc.compare(_ZCMD, _cfg_of(_ZCMD), {**_meta_of(_ZCMD), "max_new_tokens": str(_CAP)})]
   == ["max_new_tokens"], str(rc.compare(_ZCMD, _cfg_of(_ZCMD), {**_meta_of(_ZCMD), "max_new_tokens": "0"})))
ck("a live serve launched with a DIFFERENT committed-token cap is caught flag by flag, not only through the recipe",
   [(f, x, y) for f, x, y in rc.compare_flags(_PCMD, _PCMD.replace(f'"max_new_tokens": {_CAP}',
                                                                  f'"max_new_tokens": {_CAP - 1}'))]
   == [("--override-generation-config", f'{{"max_new_tokens": {_CAP}}}', f'{{"max_new_tokens": {_CAP - 1}}}')],
   str(rc.compare_flags(_PCMD, _PCMD.replace(f'"max_new_tokens": {_CAP}', f'"max_new_tokens": {_CAP - 1}')))[:200])
ck("a launch line's JSON-valued flags survive parsing (the launcher echoes ARGS unquoted, so the braces arrive "
   "spread across words)",
   rc.parse_args(_PROD_CMD)[0]["--speculative-config"].startswith('{"method"')
   and "num_speculative_tokens" in rc.parse_args(_PROD_CMD)[0]["--speculative-config"]
   and rc.parse_args(_PROD_CMD)[1] == {"--no-enable-prefix-caching"})
# ... and it now reads the ENVIRONMENT as well. Measured on 2026-11-04: this tool said "PRODUCTION recipe" about a
# launch whose gate kernel had been switched by R9K_ROUTER_MAX_M=4. Correct -- a flag the engine's config never
# publishes is invisible to a config-only comparison -- and useless, because half of this stack's switches are env
# names that decide which kernel runs, so they change what every number on the Monitor means.
_PE = {"R9K_FOLD": "1", "R9K_HC_FP8": "r9k", "R9K_QSA_KVF8": "1", "R9K_LIB": "/x/libr9k.so"}
ck("an env knob that picks the kernel is caught and named, because the engine's measured config never shows it",
   [d["key"] for d in rc.compare_env(_PE, {**_PE, "R9K_ROUTER_MAX_M": "4"}, {})] == ["env:R9K_ROUTER_MAX_M"],
   str(rc.compare_env(_PE, {**_PE, "R9K_ROUTER_MAX_M": "4"}, {})))
ck("a name the launcher exports that the process does not have is caught as well (a different tree, or a wrapper "
   "that dropped the environment)",
   [d["key"] for d in rc.compare_env(_PE, {k: v for k, v in _PE.items() if k != "R9K_QSA_KVF8"}, {})]
   == ["env:R9K_QSA_KVF8"])
ck("the Monitor's own plumbing is not a measurement knob: R9K_WEB_* / R9700_WEBUI_* are excluded on both sides",
   rc.compare_env({**_PE, "R9K_WEB_BIND": "0.0.0.0"}, {**_PE, "R9700_WEBUI_JOURNAL": "/x.jsonl"}, {}) == [],
   str(rc.compare_env({**_PE, "R9K_WEB_BIND": "0.0.0.0"}, {**_PE, "R9700_WEBUI_JOURNAL": "/x.jsonl"}, {})))
# ... and two more names one script over. Measured on a healthy box, 2026-12-12: the env of the process that
# ANSWERED /api/status is the pages sidecar's (webui.py --port 8181), whose launcher (serve/webui.sh:60-61) sets
# R9K_FLEET and R9K_GATE_URL from this box's port map. No launcher sets them, so the gate reported a deviation
# between two SCRIPTS -- "2 environment knob(s) differ ... this tree says None" -- and rc=1 out of a box that was
# fine. Neither name decides which kernel runs, which is the test the other four pass.
ck("the page's own sidecar plumbing is not a measurement knob either: R9K_FLEET / R9K_GATE_URL, set by serve/webui.sh\n"
   "   from the port map, are excluded on the live side too",
   rc.compare_env(_PE, {**_PE, "R9K_FLEET": "/v1/embeddings=http://127.0.0.1:8091/state.json",
                        "R9K_GATE_URL": "http://127.0.0.1:8080/api/gate"}, {}) == [],
   str(rc.compare_env(_PE, {**_PE, "R9K_FLEET": "/x", "R9K_GATE_URL": "http://y"}, {})))
ck("...while the names beside them are still compared (the exclusion is per name, and an anchored alternation with a\n"
   "   bare prefix stops matching R9K_WEB_BIND -- measured: it traded two false deviations for a third)",
   [d["key"] for d in rc.compare_env(_PE, {**_PE, "R9K_FLEET_TTL": "3"}, {})] == ["env:R9K_FLEET_TTL"]
   and rc.ENV_PAGE.match("R9K_WEB_BIND") and rc.ENV_PAGE.match("R9700_WEBUI_JOURNAL")
   and rc.ENV_PAGE.match("R9K_FLEET") and rc.ENV_PAGE.match("R9K_GATE_URL")
   and not rc.ENV_PAGE.match("R9K_FLEET_TTL") and not rc.ENV_PAGE.match("R9K_GATE_URLS")
   and not rc.ENV_PAGE.match("R9K_FP8_MOE_TO_MXFP4"),
   "the shapes each way")
ck("...and serve/webui.sh really does set the two it excludes (the exclusion is a claim about that script, not a\n"
   "   list this file remembers)",
   'export R9K_FLEET=${R9K_FLEET:-$(r9k_sidecar_state)}' in (Path(ROOT) / "serve" / "webui.sh").read_text()
   and 'export R9K_GATE_URL=${R9K_GATE_URL:-http://127.0.0.1:$(r9k_port DOOR)/api/gate}'
   in (Path(ROOT) / "serve" / "webui.sh").read_text(),
   "webui.sh:60-61")
ck("a credential is compared for presence only and its value never reaches the report",
   rc.compare_env({**_PE, "R9K_TOKEN": "s3cr3t"}, {**_PE, "~R9K_TOKEN": ""}, {}) == []
   and "s3cr3t" not in json.dumps(rc.compare_env({**_PE, "R9K_TOKEN": "s3cr3t"},
                                                 {k: v for k, v in _PE.items() if k != "R9K_LIB"}, {})))
ck("a recipe file that disagrees with the running process is named, even when the launcher agrees with the process",
   [d["key"] for d in rc.compare_env(_PE, _PE, {**_PE, "R9K_FOLD": "0"})] == ["env:R9K_FOLD"])
ck("a serve that publishes no environment block is reported as unprovable, never as matching",
   [d["key"] for d in rc.compare_env(_PE, None, {})] == ["environment"]
   and [d["key"] for d in rc.compare_env(None, _PE, {})] == ["env"])
ck("the production answer does not depend on the shell that asked it: an exported MAXLEN or R9K_ name is stripped",
   "MAXLEN" in rc.OPERATOR_KNOBS and bool(rc.ENV_NS.match("R9K_ROUTER_MAX_M")))
for _k, _v in (("MAXLEN", "999"), ("NBT", "1"), ("R9K_FOLD", "zzz"), ("R9K_ROUTER_MAX_M", "7"), ("MM", "0")):
    os.environ[_k] = _v
try:
    _ce = rc.clean_env({"ENVRECIPE": "1"})
    _pe_polluted, _cmd_polluted = rc.production_env(), rc.production_args()
finally:
    for _k in ("MAXLEN", "NBT", "R9K_FOLD", "R9K_ROUTER_MAX_M", "MM"):
        del os.environ[_k]
ck("an exported knob cannot move the PRODUCTION answer: the launcher is asked with a stripped environment, so the "
   "line and the env block come back as the tree has them",
   "MAXLEN" not in _ce and "R9K_ROUTER_MAX_M" not in _ce and "R9K_FOLD" not in _ce
   and _pe_polluted.get("R9K_FOLD") != "zzz"
   and _pe_polluted.get("R9K_ROUTER_MAX_M") == "4"
   and _pe_polluted.get("R9K_MM_LAST_TURN") == "1"
   and f"--max-model-len 999" not in _cmd_polluted and "--max-num-batched-tokens 1 " not in _cmd_polluted
   and "--limit-mm-per-prompt" in _cmd_polluted and "--language-model-only" not in _cmd_polluted,
   f"{sorted(_ce)[:4]} / {sorted(_pe_polluted)[:6]} / {len(_cmd_polluted)}")
_LAU = os.path.join(ROOT, "serve", "native.sh")
_metabefore = os.stat(os.path.expanduser("~/r9700-web-meta-8080.json")).st_mtime if \
    os.path.exists(os.path.expanduser("~/r9700-web-meta-8080.json")) else 0
_er = subprocess.run(["bash", _LAU], env=rc.clean_env({"ENVRECIPE": "1"}), capture_output=True, text=True,
                     timeout=120)
_envmap = json.loads(next(l for l in (_er.stdout + _er.stderr).splitlines()
                          if l.startswith("env recipe:"))[len("env recipe:"):])
ck("the launcher prints its own env block (ENVRECIPE=1) after every default it sets, writing and starting nothing",
   _er.returncode == 0 and _envmap.get("R9K_FOLD") == "1" and _envmap.get("R9K_QSA_KVF8") == "1"
   # the launcher OWNS these two defaults now (the router cap was baked in on 2026-11-08 after four device faults,
   # the last-turn image rule on 2026-11-09), so "not in the block" was the old truth and the new one is stronger:
   # an ambient value in the shell is stripped, and what the block reports is the launcher's own answer. R9K_MM_LAST_TURN
   # is asserted here because it is set above the ENVRECIPE print -- a knob exported below it would be missing from
   # the tree's own answer while the recipe file had it, which is exactly the drift tools/recipe-check.py reports.
   and _envmap.get("R9K_ROUTER_MAX_M") == "4" and _envmap.get("R9K_MM_LAST_TURN") == "1"
   and os.stat(os.path.expanduser("~/r9700-web-meta-8080.json")).st_mtime == _metabefore
   and "launch:" not in _er.stdout,
   _er.stdout[:200])
ck("a knob the operator sets on the launch line shows up in that block (that is how a test config is visible)",
   json.loads(next(l for l in subprocess.run(["bash", _LAU], env=rc.clean_env({"ENVRECIPE": "1",
                                                                              "R9K_ROUTER_MAX_M": "4"}),
                                                capture_output=True, text=True, timeout=120).stdout.splitlines()
                   if l.startswith("env recipe:"))[len("env recipe:"):])["R9K_ROUTER_MAX_M"] == "4")
_mj = "/tmp/r9700-recipe-env-test.json"
Path(_mj).unlink(missing_ok=True)
subprocess.run(["bash", _LAU], env=rc.clean_env({"METAONLY": "1", "FORCE": "1", "WEBUI": "same",
                                                 "WEBUI_META": _mj}), capture_output=True, text=True, timeout=120)
_mjv = json.loads(Path(_mj).read_text()) if Path(_mj).exists() else {}
ck("the recipe file records that block as an object, so the About page shows the switches and the gate can diff them",
   isinstance(_mjv.get("env"), dict) and _mjv["env"].get("R9K_FOLD") == "1"
   and _mjv["env"].get("R9K_ROUTER_MAX_M") == "4", str(_mjv.get("env"))[:200])
Path(_mj).unlink(missing_ok=True)
# The FLAGS are the third face of the recipe, and they are how the multimodal question gets answered: no vllm:*
# label says whether the serve came up --language-model-only, and that flag decides what the box can be asked at
# all. Measured 2026-11-04: an image request to this box answers 400 "At most 0 image(s) may be provided in one
# prompt", the checkpoint carries vision_config + preprocessor_config.json + video_preprocessor_config.json, and
# the boot log says "All limits of multimodal modalities supported by the model are set to 0, running in text-only
# mode". So text-only is a flag we chose, not a limit of the weights -- and a gate that cannot see flags cannot see
# that choice.
# `_PROD_CMD` above is a hand-written fixture; the flag tests need the line this tree's launcher ACTUALLY echoes,
# because the fixture predates the mm flag and a substring replace on a string that lacks the flag is a no-op that
# would have made the "caught in both directions" check pass on equality.
_REAL_CMD = rc.production_args()
# These mm numbers belong to the Flash-Next family: `--mm-processor-kwargs {"size": ...}` is what that
# checkpoint's processor accepts (its own default would be 16,777,216 px; the launcher narrows it to the band the
# model reads in -- see the MM=1 checks below), while the Nemotron-H omni processor refuses the `size` kwarg (its budget is min/max
# patches in its own preprocessor_config.json). The launcher picks the family by grepping the checkpoint's
# config.json, so the family-dependent runs below pin a MODEL whose config.json is not there -- missing means the
# Flash-Next defaults -- and whichever checkpoint this box currently serves cannot change what these assertions see.
# The size-cap assertion itself lives below, on the family-pinned line, for exactly that reason.
# LOCAL_ENV pointed at a file that does not exist, for the same reason MODEL is pinned here, and it was missing
# until 2026-12-08: native.sh sources
# serve/lib/localenv.sh, which fills every name the caller did NOT export from ~/.config/r9700-stack/native.env --
# so rc.clean_env() (which strips R9K_/R9700_ names and operator knobs) still let this box's own facts into a run
# that is supposed to show what the TREE defaults to. This box sets MM_VIDEO=1 in that file, documented there as
# "2026-12-06: video ON (was MM_VIDEO:=0 default)", while native.sh's default is MM_VIDEO:=0 -- so every assertion
# below about image/video counts was comparing a tree default against a box override and failing HERE only. Ten of
# them, all one cause.
#
# The value matters and the obvious one does not work: localenv.sh opens with `: "${LOCAL_ENV:=...}"`, and `:=`
# replaces an EMPTY value too, so LOCAL_ENV="" is silently rewritten back to this box's file -- measured, it still
# printed video 1. A path that is not a regular file does work (`[ -f "$LOCAL_ENV" ]` is false for /dev/null), which
# is the same trick line 2660 of this file already uses with "/nonexistent-box.env": no machine-local facts, only
# the repo's.
_FAM = {"MODEL": "/nonexistent/flashnext-checkpoint", "LOCAL_ENV": "/dev/null"}
# The tree's default line, from a run with no box facts in it -- NOT rc.production_args(), which is deliberately
# this BOX's command (box facts included) because recipe comparison against the live process needs those.
_TREE_CMD = next((l for l in subprocess.run(["bash", _LAU], env=rc.clean_env({"DRY": "1", "FORCE": "1", **_FAM}),
                                            capture_output=True, text=True, timeout=120).stdout.splitlines()
                  if l.startswith("launch:")), "launch:")[len("launch:"):]
ck("images are ON by default in this tree (2026-11-05): the launch carries a per-prompt count cap and no "
   "--language-model-only, whatever family this box is serving",
   '--limit-mm-per-prompt {"image": 4, "video": 0}' in _TREE_CMD and "--language-model-only" not in _TREE_CMD,
   _TREE_CMD[-200:])
# MM=0 has to be a real state, not a comment: the default flipped, and the way back must be as checkable as the way
# in -- one env name and a restart.
_mmoff = subprocess.run(["bash", _LAU], env=rc.clean_env({"MM": "0", "DRY": "1", "FORCE": "1", "PORT": "18099",
                                                          **_FAM}),
                        capture_output=True, text=True, timeout=120).stdout
_mmoffcmd = next((l for l in _mmoff.splitlines() if l.startswith("launch:")), "")[len("launch:"):]
ck("MM=0 puts --language-model-only back and passes no mm flags at all (an unused size cap would be a knob that silently does nothing)",
   "--language-model-only" in _mmoff and "--limit-mm-per-prompt" not in _mmoff
   and "--mm-processor-kwargs" not in _mmoff, _mmoff[-160:])
_mml = subprocess.run(["bash", _LAU],
                      env=rc.clean_env({"MM": "1", "DRY": "1", "FORCE": "1", "PORT": "18099", **_FAM}),
                      capture_output=True, text=True, timeout=120).stdout
_mml2 = subprocess.run(["bash", _LAU],
                       env=rc.clean_env({"MM": "1", "MM_IMAGE": "2", "DRY": "1", "FORCE": "1", "PORT": "18099",
                                         **_FAM}),
                       capture_output=True, text=True, timeout=120).stdout
_mml3 = subprocess.run(["bash", _LAU],
                       env=rc.clean_env({"MM": "1", "MM_MAX_PIX": "1048576", "DRY": "1", "FORCE": "1",
                                         "PORT": "18099", **_FAM}),
                       capture_output=True, text=True, timeout=120).stdout
_mmcmd = next((l for l in _mml.splitlines() if l.startswith("launch:")), "")[len("launch:"):]
_mmcmd3 = next((l for l in _mml3.splitlines() if l.startswith("launch:")), "")[len("launch:"):]
ck("MM=1 swaps the text-only flag for real per-prompt limits, and MM_IMAGE is not decorative",
   "--language-model-only" not in _mml and '--limit-mm-per-prompt {"image": 4, "video": 0}' in _mml
   and '--limit-mm-per-prompt {"image": 2, "video": 0}' in _mml2, _mml[-120:])
# --limit-mm-per-prompt caps HOW MANY images, not what they cost. The checkpoint's own size default is
# longest_edge = 16,777,216 pixels = 16,384 image tokens (patch 16 x merge 2 -> 1,024 px per token), but the
# launcher does NOT take that default: measured 2026-11-21, the band the model reads in is 1,024 to 4,096 image
# tokens -- below ~1,024 a picture arrives as stroke soup (765 tokens read `i il i il i il i` where 3,062 read
# 机器学习模型识别) and above ~4,096 it starts repeating what it already wrote -- so the launcher passes
# longest_edge 4,194,304 (the same number the other engine serving this base model uses) and shortest_edge
# 1,048,576. The cap still bounds what the pictures of ONE turn cost TOGETHER, and mm_last_turn shares it ~1/k at
# k oversized ones, which lands k=4 exactly on the floor rather than under it.
# Compared as PARSED JSON, not as a substring of the echoed line. The launcher's ARGS array is unquoted, so these
# values used to be matched literally -- and the day it grew `videos_kwargs` inside the same flag (2026-12-06) both
# assertions below stopped matching a line that was still correct. Parsing says what the flag MEANS; a substring says
# only that some spacing survived.
_mm_kw = json.loads(rc.parse_flags(_mml).get("--mm-processor-kwargs") or "{}")
ck("MM=1 caps the pixels one turn's images cost together AND puts a floor under each one (the model's band, not the checkpoint's default)",
   _mm_kw.get("size") == {"longest_edge": 4194304, "shortest_edge": 1048576}, str(_mm_kw)[:200])
_mm_kw3 = json.loads(rc.parse_flags(_mml3).get("--mm-processor-kwargs") or "{}")
ck("MM_MAX_PIX moves the ceiling and MM_MIN_PIX the floor (both are knobs, neither a constant to remember)",
   _mm_kw3.get("size") == {"longest_edge": 1048576, "shortest_edge": 1048576}, str(_mm_kw3)[:200])
ck("a changed size cap is a recipe deviation the gate names (it changes what every prompt token count means)",
   [f for f, _, _ in rc.compare_flags(_mmcmd, _mmcmd3)] == ["--mm-processor-kwargs"],
   str([f for f, _, _ in rc.compare_flags(_mmcmd, _mmcmd3)]))
ck("and no size cap is passed when mm is off: an unused knob in the line is a knob that silently does nothing",
   "--mm-processor-kwargs" not in _mmoff)
ck("the launcher writes mm and mm_limits into the recipe file (the next two checks read what it actually wrote)",
   'mm="$MM"' in open(_LAU).read() and "mm_limits=" in open(_LAU).read())
# and records it HONESTLY: with mm off, the limits are zero, not "image 4" -- a page that prints the limits the
# launcher would have used while the flag keeps them at nothing is a page that lies about what the box accepts.
_mmdef_m = re.search(r": \$\{MM_DEFAULT:=([^}]*)\}", Path(_LAU).read_text())
_mmdef_src = _mmdef_m.group(1) if _mmdef_m else None
ck("the launcher gives MM a NAMED default, because the About page quotes this tree's default out of the recipe and a "
   "page that hardcodes one goes stale the day the default flips (it did, 2026-11-05)",
   _mmdef_src is not None, str(_mmdef_m))


def _dryline(extra):
    return next((l for l in subprocess.run(["bash", _LAU], env=rc.clean_env({"DRY": "1", "FORCE": "1", "PORT": "18098",
                                                                            **_FAM, **extra}),
                                            capture_output=True, text=True, timeout=120).stdout.splitlines()
                 if l.startswith("launch:")), "")


_ck_unset = _dryline({})
_ck_expl = _dryline({"MM": _mmdef_src or "0"})
ck("an unset MM means exactly MM=<the default the recipe records> -- one source of truth, not two places to drift",
   _ck_unset != "" and _ck_unset == _ck_expl, _ck_unset[-120:])
for _mm, _want in (("0", "image 0, video 0 (--language-model-only)"),
                   (None, "image 2, video 0, 4194304 px (~4096 tokens) shared by one turn, each picture at least 1048576 px (~1024 tokens)"),
                   ("1", "image 2, video 0, 4194304 px (~4096 tokens) shared by one turn, each picture at least 1048576 px (~1024 tokens)")):
    _mp = "/tmp/r9700-mm-meta-honest.json"
    Path(_mp).unlink(missing_ok=True)
    # LOCAL_ENV out for the same reason as _FAM above: without it this box's MM_VIDEO=1 lands in the recipe file and
    # the expected strings below (which describe the TREE) ask for video 0 against a run that says video 1.
    _e = {"METAONLY": "1", "FORCE": "1", "WEBUI": "same", "WEBUI_META": _mp, "MM_IMAGE": "2",
          "LOCAL_ENV": "/dev/null", **_FAM}
    if _mm:
        _e["MM"] = _mm
    subprocess.run(["bash", _LAU], env=rc.clean_env(_e), capture_output=True, text=True, timeout=180)
    _mv = json.loads(Path(_mp).read_text()) if Path(_mp).exists() else {}
    _on = _mm != "0"                      # the default is ON now, so "no MM set" belongs with "MM=1"
    ck(f"the recipe file states the mm limits the serve actually has (MM={_mm or 'default'})",
       str(_mv.get("mm")) == (_mm or "1") and _mv.get("mm_limits") == _want, str(_mv.get("mm_limits")))
    # Granular, and EFFECTIVE rather than nominal: mm_image=4 while the flag keeps the limit at 0 is the same class
    # of lie as the old mm_limits string, and the About page renders whatever the recipe says.
    ck(f"and it records the mm knobs separately, as effective values (MM={_mm or 'default'})",
       _mv.get("mm_effective") == ("on" if _on else "off")
       and _mv.get("mm_default") == _mmdef_src
       and _mv.get("mm_image") == ("2" if _on else "0") and _mv.get("mm_video") == "0"
       and _mv.get("mm_max_pix") == ("4194304" if _on else "0")
       and _mv.get("mm_max_tok") == ("4096" if _on else "0")
       and "MM_IMAGE=2" in (_mv.get("mm_if_on") or "") and "MM_MAX_PIX=4194304" in (_mv.get("mm_if_on") or ""),
       str({k: _mv.get(k) for k in ("mm_effective", "mm_image", "mm_max_pix", "mm_max_tok", "mm_if_on")}))
    Path(_mp).unlink(missing_ok=True)
ck("a launch line's flags parse with their JSON values intact, and a bare flag is present with value None",
   rc.parse_flags(_REAL_CMD).get("--speculative-config", "").startswith('{"method"')
   and "--language-model-only" not in rc.parse_flags(_REAL_CMD)
   and rc.parse_flags(_mmoffcmd).get("--language-model-only") is None,
   str(rc.parse_flags(_PROD_CMD).get("--speculative-config"))[:60])
ck("an unchanged launch line deviates nowhere", rc.compare_flags(_REAL_CMD, _REAL_CMD) == [])
ck("and the fixture line parses too (the gate runs on whatever line it is handed)",
   rc.compare_flags(_PROD_CMD, _PROD_CMD) == []
   and rc.parse_flags(_PROD_CMD).get("--no-enable-prefix-caching") is None)
# Multimodal can be written into a launch line two ways, and the default flipped on 2026-11-05 -- so a literal
# `.replace("--language-model-only", ...)` would now match nothing and quietly make every check below vacuous. That
# is the exact failure the guard under this block was written for, so the flip is a function instead.
def _mm_line(n_img=4, pix=4194304):
    return ('--limit-mm-per-prompt {"image": %d, "video": 0} '
            '--mm-processor-kwargs {"size": {"longest_edge": %d, "shortest_edge": 65536}}' % (n_img, pix))


def _drop_flag(line, flag):
    """Remove `--flag {json}` from an echoed launch line, braces balanced.

    This replaced a regex (`--limit-mm-per-prompt \{[^}]*\} --mm-processor-kwargs \{[^}]*\}\}`) that hardcoded the
    shape of the JSON. When the launcher grew `videos_kwargs` inside --mm-processor-kwargs (2026-12-06, video ON),
    the trailing `}}` no longer matched, the substitution silently removed NOTHING, and every flip built on it became
    a line that carried both forms at once -- so "a multimodal flip is caught in BOTH directions" saw only
    --language-model-only change and failed. A silent no-op in a fixture is worse than a loud failure: the check
    above it still passed, because flipping DID add the text-only flag.
    """
    out, i = [], 0
    while True:
        j = line.find(flag + " ", i)
        if j < 0:
            out.append(line[i:])
            break
        out.append(line[i:j])
        k = line.find("{", j)
        if k < 0:                                     # a bare flag, no value
            i = j + len(flag) + 1
            continue
        depth = 0
        while k < len(line):
            if line[k] == "{":
                depth += 1
            elif line[k] == "}":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        i = k
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


def _mm_set(line, on, n_img=4, pix=4194304):
    """The same launch line, with multimodal decided the given way: exactly one of the two forms is present."""
    line = _drop_flag(_drop_flag(line.replace("--language-model-only", ""), "--limit-mm-per-prompt"),
                      "--mm-processor-kwargs")
    return f"{line} {_mm_line(n_img, pix)}" if on else f"{line} --language-model-only"


# The flip fixtures speak the Flash-Next family's mm form (`_mm_line` emits a `size` kwarg), so the base line here is
# the family-pinned DRY line, not whatever checkpoint this box happens to serve: an omni checkpoint's mm form is
# `--mm-processor-kwargs {}`, which the regex above does not strip, and the flip would then look like a no-op.
_mm_live = "--language-model-only" not in _mmcmd
_flipped = _mm_set(_mmcmd, not _mm_live)
ck("flipping the multimodal default really changes the line (a no-op flip would make the next checks vacuous)",
   _flipped != _mmcmd and ("--language-model-only" in _flipped) != ("--language-model-only" in _mmcmd),
   _flipped[-160:])
_fg = {f: (x, y) for f, x, y in rc.compare_flags(_mmcmd, _flipped)}
ck("a multimodal flip is caught in BOTH directions: the flag removed and the flags added",
   {"--language-model-only", "--limit-mm-per-prompt", "--mm-processor-kwargs"} <= set(_fg), sorted(_fg))
ck("a bare flag that is absent is not 'the same as' a bare flag whose value is None -- presence is the comparison "
   "(this is the bug that would have hidden the mm flip)",
   _fg.get("--language-model-only") in [(None, "not passed"), ("not passed", None)],
   str(_fg.get("--language-model-only")))
ck("box facts are not recipe deviations (host and port live in the machine-local env file)",
   rc.compare_flags(_REAL_CMD, _REAL_CMD.replace("--port 8080", "--port 9090")) == [])
ck("a flag only the live process has is named (someone added --swap-space by hand)",
   [f for f, _, _ in rc.compare_flags(_REAL_CMD, _REAL_CMD + " --swap-space 16")] == ["--swap-space"])
try:
    import urllib.request as _ur
    _live_st = json.loads(_ur.urlopen("http://127.0.0.1:8080/api/status", timeout=10).read())
except Exception:
    _live_st = None


def _envv(name, dflt):
    """A value from this box's machine-local env file, because the ports are box facts, not repo facts."""
    try:
        for ln in _localenv().read_text().splitlines():
            if ln.strip().startswith(name + "="):
                return ln.split("=", 1)[1].split("#")[0].strip().strip('"')
    except OSError:
        pass
    return dflt


# The payload the mm fixture is built from is the MERGED page's, not whatever the front door happens to serve.
# Since 2026-11-15 the front door's pages come from a standalone sidecar (the page has to survive the engine), and
# a sidecar cannot read the engine's RESOLVED config over HTTP -- vLLM serves no /api/config -- so its image card
# legitimately prints "0 label(s) in the config block mention multimodal: the engine is silent about this" where
# the merged page prints "2 image(s), 0 video(s) per prompt". Both are honest; the fixture is testing the merged
# shape, so it is built from the merged payload, and the sidecar shape gets its own check below.
_mm_st = _live_st
if _live_st is not None:
    try:
        _mm_st = json.loads(_ur.urlopen(f"http://127.0.0.1:{_envv('PORT', '8180')}/api/status", timeout=10).read())
        ck("the merged page (the engine's own port) is still up alongside the sidecar, and it is the only one "
           "that can show the engine's resolved config -- which is why the About page keeps pointing at it",
           bool(_mm_st.get("merged")), str(_mm_st.get("merged")))
    except Exception:
        _mm_st = _live_st
if _live_st is None:
    ck("gate end-to-end on the live payload (no live serve right now - skipped)", True)
else:
    _fmm = "/tmp/r9700-recipe-flags-mm.json"
    _s = dict(_mm_st)
    # The live serve matches this tree (that is what a green gate means), so the deviation has to be manufactured by
    # deciding multimodal the OTHER way than the tree does -- whichever way that is now.
    _s["argv"] = _mm_set(_s.get("argv") or "", not _mm_live)
    Path(_fmm).write_text(json.dumps(_s))
    _r = subprocess.run([sys.executable, f"{ROOT}/tools/recipe-check.py", _fmm],
                        capture_output=True, text=True, timeout=180)
    ck("gate: a live serve launched with multimodal the other way gets flagged and exits 1",
       _r.returncode == 1 and "launch flag(s) differ" in _r.stdout
       and ("--limit-mm-per-prompt" in _r.stdout or "--language-model-only" in _r.stdout), _r.stdout[:180])
    _fna = "/tmp/r9700-recipe-flags-noargv.json"
    Path(_fna).write_text(json.dumps({k: v for k, v in _mm_st.items() if k != "argv"}))
    _r = subprocess.run([sys.executable, f"{ROOT}/tools/recipe-check.py", _fna],
                        capture_output=True, text=True, timeout=180)
    ck("gate: a payload with no argv says the FLAGS ARE UNPROVABLE instead of claiming they match "
       "(unprovable is not matching)",
       "UNPROVABLE" in _r.stdout and "every launch flag" not in _r.stdout, _r.stdout[:200])
    ck("a saved payload gets NO exposure claim: a file proves nothing about which sockets this box has open, so "
       "the tool says NOT ASKED instead of reassuring anyone that nothing is exposed",
       "NOT ASKED" in _r.stdout and "no socket of ours on a non-loopback address" not in _r.stdout,
       _r.stdout[-220:])
    ck("a MONITOR's own argv is never compared to the launcher: a sidecar's command line carries --port/--upstream "
       "and none of the serve's flags, and comparing it invented 17 deviations on 2026-11-15 ("'"'"--compilation-config: "
       "the live process was launched with nothing"'"'"') on a box whose engine was exactly as configured",
       rc.looks_like_monitor("/x/serve/webui.py --port 8181 --upstream http://127.0.0.1:8180") is True
       and rc.looks_like_monitor("/home/jiulu/venv-r9700/bin/vllm serve /models/M --port 8180") is False
       and rc.looks_like_monitor("") is False)
    _fsc = "/tmp/r9700-recipe-sidecar-payload.json"
    Path(_fsc).write_text(json.dumps(_live_st))
    _rs = subprocess.run([sys.executable, f"{ROOT}/tools/recipe-check.py", _fsc],
                         capture_output=True, text=True, timeout=180)
    ck("the front door's payload is a sidecar's right now, and the check still says something true: it either "
       "reaches the engine's own page for the argv (saying so) or calls the flags unprovable -- it never reports "
       "flags the serve passes as missing",
       "--compilation-config" not in _rs.stdout and "--kv-cache-dtype" not in _rs.stdout
       and ("PRODUCTION recipe" in _rs.stdout or "UNPROVABLE" in _rs.stdout), _rs.stdout[:300])
    Path(_fsc).unlink(missing_ok=True)
    Path(_fmm).unlink(missing_ok=True)
    Path(_fna).unlink(missing_ok=True)
    # The mm-ON state of this page has never been read by a human, because reaching it means launching mm. So build
    # the payload that state produces and run the real page against it -- the harness is the only thing that catches
    # a ReferenceError leaving the card blank.
    # Every fixture below is stamped with THIS TREE's perception blocks, because the payload it starts from was
    # sampled off a live port and a live process only picks up serve/lib changes at START. Measured 2026-12-08: the
    # engine on :8180 had been up since before `2bd211a` landed, so its in-process plugin still served a 27-line
    # litellm block while the sidecar on :8181 (restarted after the pull) served 35 -- and four render-about arms
    # failed with "the litellm block omits a proxy-calling rule" against a page that was rendering correctly.
    # What these arms test is the PAGE plus the MODULE; whether one long-running process has reloaded is a deployment
    # fact, and charging it to them sent me looking for a page bug that did not exist. The Python-side check further
    # down still asserts the module's own text, so nothing about the blocks goes untested.
    def _tree_usage(base):
        pu = getattr(W, "PERCEPT_USAGE", None)
        if pu is None or getattr(pu, "MODELS", None) is None:
            return base
        inv = pu.MODELS.model_inventory(pu.MODELS.launcher_defaults(os.path.join(ROOT, "serve", "percept.sh")))
        blocks = [{"id": i, "caption": c, "cmd": t} for i, c, t in pu.blocks(inv)]
        return {**(base or {}), "usage": blocks}

    _mfp = "/tmp/r9700-mm-page-payload.json"
    _mmfix = dict(_mm_st)
    _mmfix["argv"] = _mm_set(_mm_st.get("argv") or "", True, n_img=2)
    _mmfix["meta"] = {**(_mm_st.get("meta") or {}), "mm": "1", "mm_effective": "on", "mm_default": _mmdef_src,
                      "mm_image": "2",
                      "mm_video": "0", "mm_max_pix": "4194304", "mm_min_pix": "65536", "mm_max_tok": "4096",
                      "mm_if_on": "MM_IMAGE=2 MM_VIDEO=0 MM_MAX_PIX=4194304 MM_MIN_PIX=65536"}
    _mmfix["perception"] = _tree_usage(_mm_st.get("perception"))
    Path(_mfp).write_text(json.dumps(_mmfix))
    if __import__("shutil").which("node"):
        _nr = subprocess.run(["node", f"{ROOT}/tests/render-about.mjs", _mfp],
                             capture_output=True, text=True, timeout=300)
        ck("the About page run for real against an mm-ON payload says both caps: how many images and what one may cost",
           "2 image(s), 0 video(s) per prompt" in _nr.stdout and "4,194,304 px" in _nr.stdout
           and "4,096 tokens" in _nr.stdout and _nr.returncode == 0, (_nr.stdout or _nr.stderr)[-300:])
        ck("and it does not claim text-only once the flag is gone",
           "no images, no video" not in _nr.stdout, _nr.stdout[-200:])
        ck("and it states the tree's default as the recipe records it, not as this file remembers it",
           f"this tree's default is MM={_mmdef_src}" in _nr.stdout, _nr.stdout[-200:])
        # A recipe written before the default was recorded must not make the page guess. That is the state the live
        # box is in right now: the card is honest about not knowing.
        _mf3 = "/tmp/r9700-mm-page-nodefault.json"
        _mmfix3 = dict(_mm_st)
        _mmfix3["meta"] = {k: v for k, v in (_mm_st.get("meta") or {}).items() if k != "mm_default"}
        _mmfix3["perception"] = _tree_usage(_mm_st.get("perception"))
        Path(_mf3).write_text(json.dumps(_mmfix3))
        _nr3 = subprocess.run(["node", f"{ROOT}/tests/render-about.mjs", _mf3],
                              capture_output=True, text=True, timeout=300)
        ck("a recipe that does not record the tree's default: the page says it will not state one, and states no "
           "default of its own (the old hardcoded \"MM=0 is this tree's default\" outlived the flip it described)",
           "does not record" in _nr3.stdout and "is this tree's default" not in _nr3.stdout
           and _nr3.returncode == 0, _nr3.stdout[-240:])
        Path(_mf3).unlink(missing_ok=True)
        # ...and the OTHER shape: a SIDECAR's payload. What a sidecar can learn about the engine is a property of
        # the code the sidecar is RUNNING, not of being a sidecar -- the version on this box until 2026-11-18 was a
        # two-day-old process that had never seen this engine's config, and the test wrote that stale process down
        # as a rule ("a sidecar cannot know, so the page must declare the engine silent"). Both arms are guarded
        # now: a sidecar that HAS an answer prints it and says where it came from; a payload with no answer declares
        # the silence and prints no cap. A page's honesty is about the answer it holds, not about which port it is on.
        if _live_st is not None and not _live_st.get("merged"):
            _mfs = "/tmp/r9700-mm-page-sidecar.json"
            _mmfs = dict(_live_st)
            _mmfs["argv"] = _mm_set(_live_st.get("argv") or "", True, n_img=2)
            _mmfs["meta"] = {**(_live_st.get("meta") or {}), "mm": "1", "mm_effective": "on",
                             "mm_default": _mmdef_src, "mm_image": "2", "mm_video": "0",
                             "mm_max_pix": "4194304", "mm_min_pix": "65536", "mm_max_tok": "4096"}
            _mmfs["perception"] = _tree_usage(_live_st.get("perception"))
            Path(_mfs).write_text(json.dumps(_mmfs))
            _nrs = subprocess.run(["node", f"{ROOT}/tests/render-about.mjs", _mfs],
                                  capture_output=True, text=True, timeout=300)
            _cfg = _live_st.get("config") or {}
            # These arms assert their own claim (a cap only where something answered it), NOT the whole About
            # render's exit code: the About endpoint grid has an open problem of its own -- embed (:8091) and rerank
            # (:8092) are listening and the door routes /reranking to one of them, yet the status payload carries no
            # fleet block, so the grid leaves those rows unfilled without marking the columns no-embed/no-rerank. That
            # is what the long-standing mm-ON About failure is made of, recorded in PROGRESS; folding the exit code in
            # here would charge that bug to these arms as well.
            #
            # The predicate is not "does the payload carry a config block" but "does that block ANSWER the multimodal
            # caps". Measured on this box: the sidecar's config block holds block sizes, dtypes and scheduler knobs
            # and no limit_mm_per_prompt, so the page prints no cap and declares the engine silent on that row -- the
            # behaviour the original assertion defended, and it still holds. The other arm is the page that CAN answer
            # (the merged page reads the config in-process). Neither arm is chosen by which port the page sits on.
            _answers = any("limit_mm" in str(k).lower() or "mm_per_prompt" in str(k).lower() for k in _cfg)
            if _answers:
                ck("a page whose payload really does answer the multimodal caps prints them and drops the silence "
                   "claim for that row",
                   "2 image(s), 0 video(s) per prompt" in _nrs.stdout
                   and "the engine is silent about this" not in _nrs.stdout, (_nrs.stdout or _nrs.stderr)[-300:])
            else:
                ck("a sidecar-served About page whose config block does not answer the multimodal caps declares the "
                   "silence and prints no cap it did not get from anywhere",
                   "the engine is silent about this" in _nrs.stdout
                   and "2 image(s), 0 video(s) per prompt" not in _nrs.stdout, (_nrs.stdout or _nrs.stderr)[-300:])
            # The silent arm, producible on command regardless of what this sidecar happens to know.
            _mfs2 = "/tmp/r9700-mm-page-sidecar-silent.json"
            _mmfs2 = dict(_mmfs)
            _mmfs2["config"] = None
            Path(_mfs2).write_text(json.dumps(_mmfs2))
            _nrs2 = subprocess.run(["node", f"{ROOT}/tests/render-about.mjs", _mfs2],
                                   capture_output=True, text=True, timeout=300)
            ck("strip the answer from the same payload and the caps disappear with it: a cap printed without an "
               "answer is the failure mode this card was built to avoid",
               "the engine is silent about this" in _nrs2.stdout
               and "2 image(s), 0 video(s) per prompt" not in _nrs2.stdout, (_nrs2.stdout or _nrs2.stderr)[-300:])
            Path(_mfs).unlink(missing_ok=True)
            Path(_mfs2).unlink(missing_ok=True)
        else:
            ck("sidecar-shape About page (the front door is serving a merged payload right now - skipped)", True)
        # The state nobody can produce on command without a second launch: a recipe that says images and a process
        # that was started without them. The page must say the sentence rather than show two rows and hope.
        _mf2 = "/tmp/r9700-mm-page-disagree.json"
        _mmfix2 = dict(_mmfix)
        _mmfix2["argv"] = _mm_set(_mmfix["argv"], False)     # recipe says images, process was started without them
        _mmfix2["meta_mtime"] = __import__("time").time()
        Path(_mf2).write_text(json.dumps(_mmfix2))
        _nr2 = subprocess.run(["node", f"{ROOT}/tests/render-about.mjs", _mf2],
                              capture_output=True, text=True, timeout=300)
        ck("recipe says images, process says text-only: the card says they disagree and names the gate",
           "Recipe vs process" in _nr2.stdout and _nr2.returncode == 0, (_nr2.stdout or "")[-260:])
        ck("and the launch card says WHEN the recipe was written, so a stale page is a stale page out loud",
           "written" in _nr2.stdout, _nr2.stdout[-160:])
        Path(_mf2).unlink(missing_ok=True)
    else:
        ck("mm-ON page render (no node on this box - skipped)", True)
    Path(_mfp).unlink(missing_ok=True)
# The recipe file used to be read once, at startup. A sidecar that outlives a relaunch therefore kept answering
# with the PREVIOUS launch's recipe -- measured on 2026-11-05: :8080 reported 33 recipe keys including the
# multimodal ones, :8099 reading the same path reported 30 and no mm facts, because it had started earlier. A page
# that reports a recipe has to notice the recipe changing, and a failed read must not look like an empty recipe.
_rp = "/tmp/r9700-recipe-refresh.json"
_ns = types.SimpleNamespace(cfg={"meta": _rp}, meta={}, meta_mtime=None, meta_error=None,
                            lock=threading.Lock(), launch=None)
_ns.refresh_meta = W.Hub.refresh_meta.__get__(_ns)
Path(_rp).write_text(json.dumps({"maxlen": "262144", "nseq": "32", "mm": "1", "mm_effective": "on",
                                 "mm_if_on": "MM_IMAGE=2 MM_VIDEO=0 MM_MAX_PIX=4194304 MM_MIN_PIX=65536"}))
_ns.refresh_meta()
_before, _hint_on = dict(_ns.meta), _ns.launch
Path(_rp).write_text(json.dumps({"maxlen": "262144", "nseq": "32", "mm": "0", "mm_effective": "off"}))
os.utime(_rp, (time.time() + 2, time.time() + 2))
_ns.refresh_meta()
ck("a page notices the recipe file changed under it, instead of answering with the launch that was current at its startup",
   _before.get("mm_effective") == "on" and _ns.meta.get("mm_effective") == "off" and _ns.meta_error is None
   and bool(_ns.meta_mtime), f"{_before} -> {_ns.meta}")
# The restart command is the dangerous one: a page describing an image-enabled launch that hands out a command
# without MM=1 restores a different serve than the one it is talking about.
ck("and the restart command it hands out replays the multimodal knobs, then drops them when the recipe does",
   "MM=1 MM_IMAGE=2 MM_VIDEO=0 MM_MAX_PIX=4194304 MM_MIN_PIX=65536" in (_hint_on or "")
   and "MM=1" not in (_ns.launch or "") and "MAXLEN=262144" in (_ns.launch or ""),
   f"on: {_hint_on} | off: {_ns.launch}")
_ns.cfg["meta"] = "/proc/definitely-not-a-recipe.json"
_ns.refresh_meta()
ck("a recipe that cannot be read is reported as an error, never as an empty recipe",
   _ns.meta_error and _ns.meta.get("mm_effective") == "off", str(_ns.meta_error))
Path(_rp).unlink(missing_ok=True)
ck("the payload carries when the recipe was written, so the page can say WHICH launch it is describing",
   'payload["meta_mtime"]' in open(os.path.join(ROOT, "serve/webui.py")).read()
   and 'payload["meta_error"]' in open(os.path.join(ROOT, "serve/webui.py")).read())
ck("the page publishes its own R9K_ namespace so a stale serve cannot hide the switch (the gate falls back to it "
   "when /proc is not its own process)",
   '"R9K_"' in open(os.path.join(ROOT, "serve/webui.py")).read()
   and 'ENV_PREFIX = ("VLLM_", "R9K_", "R9700_", "WEBUI_")' in open(os.path.join(ROOT, "serve/webui.py")).read())
# tools/journal-pcie.py asks the page's questions from a terminal, per boot: AER by port and name, and the
# crash record the firmware kept. Read-only, and it must stay that way -- a tool that pokes the box while
# diagnosing it changes what it diagnoses.
_jp = open(os.path.join(ROOT, "tools", "journal-pcie.py")).read()
compile(_jp, "journal-pcie.py", "exec")            # syntax only -- running it reads the whole journal
ck("the journal tool reads the log and the kernel's read-only sysfs: it sends no requests, and its only writes "
   "are its own archive and topology snapshot -- never a control file (the reason it exists is to not poke the "
   "box it is diagnosing)",
   "journalctl" in _jp and "subprocess.run" in _jp
   and "urlopen(" not in _jp and "Request(" not in _jp
   and "w" not in re.findall(r'open\([^)]*["\'](\w*)["\']\)', _jp)      # no open(..., 'w') on anything
   and "echo" not in _jp and "sudo" not in _jp                          # nothing echoed into /sys, no privileges
   and "online" in _jp and (".read_text()" in _jp)                      # sysfs read, not written
   and 'p.write_text' in _jp and "cpu-topology" in _jp)   # the only two writes it makes, both its own
# tools/brief.py is the one-line-per-call state log (the series that outlives any one conversation). Same
# property as the other watchers: it observes, it does not participate.
_bf = open(os.path.join(ROOT, "tools", "brief.py")).read()
compile(_bf, "brief.py", "exec")
ck("the brief line only reads: one /health GET, no request bodies, nothing echoed into /sys",
   "/health" in _bf and "Request(" not in _bf and "data=" not in _bf and "POST" not in _bf
   and "sudo" not in _bf and "write_text" in _bf and "series.log" in _bf)
# gpu_busy_percent on this box is coarse, not finely readable: refused with nothing running, 0 stopped, 24-29
# idle, 46-100 under load, 95-99 through long decode. The page says so, because otherwise a flat 99 reads as
# "fully loaded" and a 0 as "healthy idle" when either could also mean "the launch let go".
ck("the cards line says busy % is coarse here, with the observed spread",
   "busy % is coarse here" in monjs and "amdgpu sysfs" in monjs)
ck("each waveform carries the level and the spread, in two slots that never wrap",
   'avg ${dnum' in monjs and 'peak ${dnum' in monjs
   and all(f'id="{i}"' in monhtml for i in ("perstep-note1", "perstep-note2", "gen-note1", "gen-note2",
                                             "prefill-note1", "prefill-note2", "running-note1", "running-note2",
                                             "kv-note1", "kv-note2")))
# A null is "no sample in this window", not "the series was at zero": the line has to break, and the filled
# area under it has to stop, or the gap reads as a measurement at the baseline.
_ck = (WEB / "common.js").read_text()
ck("a gap in a series is drawn as a gap, and its fill is dropped",
   "if (!isnum(v)) { if (pen) gaps++; pen = false; return; }" in _ck and "if (fill && !gaps)" in _ck)
ck("the span is named in points and seconds, since the ring counts points",
   "pts over" in monjs and "s.history" in monjs)
ck("a rate waveform averages only the windows that carried a rate, and the estimate only the growing ones",
   'keep = (v) => v !== 0' in monjs and 'keep: (v) => v > 0' in monjs
   and "count only the windows where the pool grew" in monjs)
ck("the pool's own waveform is plotted straight, with no sample filtering",
   'spark($("kv-spark"), hist.map((h) => h.kv_used_pct)' in monjs)
ck("the sidecar polls the engine at 1 s by default, both modes",
   'os.environ.get("R9K_WEB_POLL", 1.0)' in (Path(ROOT) / "serve" / "webui.py").read_text()
   and 'os.environ.get("R9700_WEBUI_POLL", "1")'
       in (Path(ROOT) / "serve" / "plugin" / "r9700_webui" / "__init__.py").read_text())
ck("a record shows its own prefill speed with the basis it was computed from, and the row leads with it",
   'id="detail-prefill-speed"' in (WEB / "monitor.html").read_text() and "t.prefill_tok_s" in monjs
   and "t.prefill_basis" in monjs and "${fmt(t.prefill_tok_s, 0)} tok/s" in monjs
   and 'rqSpeed("prefill", t.prefill_tok_s' in monjs)
# About exists so a client can be configured off it. Two things made that fail before: the base URL printed was
# the sidecar's own upstream (127.0.0.1 on the serve's box -- dead wrong pasted anywhere else, and this box is
# reached over the network), and it had no /v1, which is what LiteLLM and the OpenAI SDK need. Both blocks are
# generated from location.origin, and the key is named, never inlined.
abjs, abhtml = (WEB / "about.js").read_text(), (WEB / "about.html").read_text()
ck("About carries a pasteable LiteLLM proxy config and a direct call",
   'id="litellm-yaml"' in abhtml and 'id="litellm-py"' in abhtml
   and "model: openai/" in abjs and 'api_base: ${apiBase}' in abjs and 'api_base="${apiBase}"' in abjs)
ck("the base a client gets is the address that answered this page, with /v1; the internal one is labelled",
   "const origin = (location.origin" in abjs and 'const apiBase = `${origin}/v1`' in abjs
   and 'text("ep-chat-base", apiBase || null)' in abjs and 'const apiBase = `${origin}/v1`' in abjs
   and 'text("ep-embed-model"' in abjs and 'text("ep-rerank-model"' in abjs and "OPENAI_BASE_URL=${apiBase}" in abjs
   and '["Dials upstream", s.upstream' in abjs)
# The About grid is two columns and a grid row is as tall as its tallest card, so WHICH CARD SITS NEXT TO WHICH
# is the page's layout. Left to DOM order, a ~1,700 px card shared a row with a ~150 px one and the column beside
# it was blank. The pairing lives in about.css as an `order` per card class; this check is what stops a new card
# from landing unplaced (it would take whatever hole the DOM leaves, which is how the waste got there).
_acss = open(os.path.join(ROOT, "serve/web/about.css")).read()
_cards = {m.group(1) for m in re.finditer(r'<section class="card\s+([a-z-]+)"', abhtml) if m.group(1).startswith("c-")}
_placed = set(re.findall(r"\.about \.(c-[a-z]+)\{order:", _acss))
# Placed is not the same as whole: a grid row that ends with one half-width card leaves a 661x806 hole, which is
# exactly how the Alerts card landed (a `#` comment ate its placement rule, so it ran at order:0 and one column
# wide). The packing below is the same arithmetic the browser does: full-width cards start and end a row, half
# cards pair, and a half-width card left over at the end means a hole.
_ords = {m.group(1): int(m.group(2)) for m in
         re.finditer(r"\.about\s+\.(c-[a-z]+)\{[^}]*order:(\d+)", _acss)}
_spans = {c: ("full" if re.search(r"\.about\s+\.%s\{[^}]*grid-column:1/-1" % re.escape(c), _acss) else "half")
          for c in _ords}
ck("and the order/space rule leaves no half-empty row (a leftover half card IS the hole readers complain about)",
   len(_ords) == len(_cards) and not [c for c in _cards if c not in _ords],
   {"missing from the rule": [c for c in _cards if c not in _ords], "orders": _ords})
_row, _holes, _plan = 0, [], []
for _c in sorted(_ords, key=lambda c: _ords[c]):
    if _spans[_c] == "full":
        if _row:
            _holes.append(_c)
        _row = 0
        _plan.append("[full]")
    else:
        _row ^= 1
        _plan.append("[half]" if _row else "[pair]")
ck("packing the cards by that rule closes every row", not _holes and _row == 0,
   f"{'/'.join(_plan)} holes={_holes}")
ck("the state+controls cards are two columns by rule, not by luck (and collapse at the same 76rem the facts pairs do)",
   ".ctl-cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr)" in _acss
   and "@media (max-width:76rem){.ctl-cols{grid-template-columns:minmax(0,1fr)}}" in _acss,
   [l for l in _acss.splitlines() if ".ctl-cols" in l][:2])
ck("both form cards actually carry that structure in markup (a CSS rule with no markup to bite is a claim)",
   'class="ctl-cols"' in abhtml and abhtml.count('class="ctl-form"') >= 2
   and abhtml.count('id="facts-alert"') == 1 and abhtml.count('id="facts-self"') == 1,
   [abhtml.count('class="ctl-cols"'), abhtml.count('class="ctl-form"')])
ck("one label track for every facts list on the page, declared once and read by the generic rule",
   "--facts-label:124px" in (WEB / "tokens.css").read_text()
   and "grid-template-columns:var(--facts-label,170px) minmax(0,1fr)" in (WEB / "web.css").read_text(),
   [l for l in (WEB / "web.css").read_text().splitlines() if "dl.facts{" in l][:1])
ck("every About card is placed by the layout rule, and the rule places no card the markup dropped",
   _cards == _placed and len(_cards) >= 6, f"markup: {sorted(_cards)}; placed: {sorted(_placed)}")
ck("no API key is ever written into a pasteable block; the block names where one lives instead",
   all(k in abjs for k in ('const kp = s.key_needed ? "os.environ/LITELLM_API_KEY" : "none"', "api_key: ${kp}"))
   and not re.search(r"api_key[=:]\s*\$?\{?\s*(s\.key\b|cfg\[.key.\]|s\.api_key\b)", abjs),
   [m.group(0) for m in re.finditer(r"api_key.{0,40}", abjs)][:2])
ck("the checkpoint path is on the page but says it is not a model name",
   'Weights live at' in abjs and "not a name a client can ask for" in abjs)
# "What is this box configured to?" has three answers, and the About page has to show all three: the recipe the
# launcher recorded, the config the engine resolved, and the environment these processes actually hold. Listing
# them under one heading would hide the disagreement `tools/recipe-check.py` exists to turn into an exit code.
# The environment part is a whitelist by construction: a running serve's os.environ is hundreds of names, one of
# which may be a credential, and this page is served on every interface of this box.
_ev = W.env_vars({"VLLM_LOG_STATS_INTERVAL": "10", "R9K_WEB_BIND": "0.0.0.0", "WEBUI_PORT": "8099",
                  "VLLM_ROCM_USE_AITER": "1", "PYTHONPATH": "/x", "PATH": "/bin",
                  "R9K_WEB_KEY": "sup3rs3cr3t"})
ck("the env block lists the knobs that change the page's numbers or reach the box, and none of the rest",
   _ev.get("VLLM_LOG_STATS_INTERVAL") == "10" and _ev.get("R9K_WEB_BIND") == "0.0.0.0"
   and _ev.get("WEBUI_PORT") == "8099" and _ev.get("VLLM_ROCM_USE_AITER") == "1"
   and "PYTHONPATH" not in _ev and "PATH" not in _ev,
   str(sorted(_ev))[:200])
ck("a credential is listed as set with its value withheld, and its value appears nowhere in the block",
   "~R9K_WEB_KEY" in _ev and _ev["~R9K_WEB_KEY"] == "" and "sup3rs3cr3t" not in json.dumps(_ev), str(_ev)[:200])
with tempfile.TemporaryDirectory() as _td:
    _fp = Path(_td) / "native.env"
    _fp.write_text("# a comment\nHOST=0.0.0.0\nR9K_WEB_BIND=0.0.0.0\nR9K_WEB_KEY=hush\nnot-a-line\n")
    _ef = W.env_file(str(_fp))
    ck("the machine-local env file is parsed: comments dropped, credential masked, value never leaked",
       _ef["exists"] and _ef["vars"].get("HOST") == "0.0.0.0" and _ef["vars"].get("~R9K_WEB_KEY") == ""
       and "not-a-line" not in _ef["vars"] and "hush" not in json.dumps(_ef), str(_ef)[:200])
    _ef2 = W.env_file(str(Path(_td) / "absent.env"))
    ck("a missing env file says so, rather than an empty list that reads as a file with nothing in it",
       _ef2["exists"] is False and bool(_ef2["error"]) and _ef2["vars"] == {}, str(_ef2)[:160])
ck("a printed command line keeps a key's FLAG and withholds only its value, in both spellings",
   W.argv_line(["vllm", "serve", "--api-key", "hunter2", "--key=abc", "m"])
   == "vllm serve --api-key <withheld> --key=<withheld> m", W.argv_line(["vllm", "--key", "x"]))
_st2 = hub.api("/api/status")                        # the Hub's own payload, not an HTTP round trip
ck("the payload carries the env block, the process's own command line, and the address it listens on",
   "env" in _st2 and "argv" in _st2 and "file" in _st2["env"] and _st2["env"]["mode"] == "proxy"
   and _st2.get("bind") == "127.0.0.1" and "port" in _st2, str(_st2.get("env"))[:200])
_lbl = ('vllm:cache_config_info{model_name="Qwen3.8",block_size="832",num_gpu_blocks="1242",'
        'a_fork_label_nobody_reads="yes",kv_cache_size_tokens="977726"} 1.0\n')
_c2, _k2, _i2 = W.parse_metrics(METRICS2 + _lbl)
ck("a label this build publishes that no card reads still reaches the page, and the curated config stays "
   "WANT-filtered (a page that reads whatever label appears is a page whose meaning moves when vLLM renames one)",
   _i2["_all"].get("a_fork_label_nobody_reads") == "yes"
   and "a_fork_label_nobody_reads" not in _i2
   and _i2.get("block_size") == _i2["_all"].get("block_size"), str(_i2)[:220])
ck("the About page lists all three sources, says which is which, and never prints a withheld value",
   all(i in abhtml for i in ('id="facts-config"', "facts-cfgall", "facts-env", "facts-envfile",
                             "env-file-note", "config-card"))
   and "what the launcher asked for" in abjs and "value withheld" in abjs
   and "set -a" in abjs and "no machine-local env file" in abjs)
# The two absences have to be two sentences. A payload with no env block at all (an in-process plugin started
# before the card existed) used to render as "there is no machine-local env file at undefined", which sent someone
# looking for a file that was never missing -- the build was old, not the box unconfigured.
ck("an absent env block and an absent env file are different sentences on the About page",
   "predates the card" in abjs and "no machine-local env file at" in abjs and "!env.pid && !efile.path" in abjs)
ck("About has a render harness of its own, so a ReferenceError in one section is not discovered by eye",
   (Path(ROOT) / "tests" / "render-about.mjs").is_file()
   and "facts-cfgall" in (Path(ROOT) / "tests" / "render-about.mjs").read_text()
   and "predates the card" in (Path(ROOT) / "tests" / "render-about.mjs").read_text())
# Measured with litellm 1.106.6 against this serve: the pasted snippet as first written returned
# content=None, because every one of max_tokens went into reasoning. The snippet reads both fields, and the
# parser name only reaches the page through the recipe file -- so the ARGS line and the meta line have to
# name the same variable, or About describes a serve that is not running.
ck("the LiteLLM snippet reads reasoning where this serve puts it",
   "reasoning_content" in abjs and "max_tokens=128" in abjs and "reasoning" in abhtml)
for shl in ("serve/native.sh", "serve/serve.sh"):
    src = open(ROOT + "/" + shl).read()
    ck(f"{shl} passes and reports the same reasoning parser",
       '--reasoning-parser "${REASONING:-qwen3}"' in src or "--reasoning-parser ${REASONING:-qwen3}" in src,
       [m.group(0) for m in re.finditer(r"reasoning-parser.{0,24}", src)][:1])
    ck(f"{shl} records that parser in the recipe file About reads",
       'reasoning="${REASONING:-qwen3}"' in src)

# VLLM_PLUGINS is a STRICT allowlist, not an "also load these" list. Writing VLLM_PLUGINS=r9700_webui by
# hand (the first version) turned "load everything discoverable" into "load exactly this", which silently
# disabled this repo's own r9700 plugin -- the compressed-tensors scheme for this checkpoint -- and the
# engine died four minutes into the load with NotImplementedError on ...in_proj_qkvz. So the value is
# built from discovery, and a test says the plugin that must survive does.
import importlib.util                                     # noqa: E402
import subprocess                                         # noqa: E402
spec = importlib.util.spec_from_file_location("webui_plugins", ROOT + "/serve/webui-plugins.py")
WP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WP)
ck("an existing allowlist survives being added to",
   {"r9700", "r9700_webui"} <= set(WP.allowlist(["r9700"]).split(",")), WP.allowlist(["r9700"]))
ck("and the monitor's own name is always there", "r9700_webui" in WP.allowlist([]).split(","))
native = Path.home() / "venv-r9700" / "bin" / "python"
if native.exists():
    got = subprocess.run([str(native), ROOT + "/serve/webui-plugins.py", "--quiet"],
                         capture_output=True, text=True).stdout.strip()
    ck("discovered in the venv that runs the serve: this repo's r9700 plugin is NOT dropped",
       "r9700" in got.split(",") and "r9700_webui" in got.split(","), got)
else:
    ck("native venv absent here: discovery not checked", True)

# The recipe file is the About page's only source for "how this box was launched", and it is named after the
# port the PAGES are on. WEBUI=same has no second port; naming the file after PORT+1 anyway wrote it to
# -8081.json while the plugin read -8080.json, so the card vanished and nothing anywhere reported an error.
lf = (ROOT + "/serve/native.sh")
nf = open(lf).read()
ck("the launcher names the recipe file in exactly one place, and merged mode names it after its own port",
   nf.count("r9700-web-meta-") == 1 and 'if [ "${WEBUI:-}" = same ]; then' in nf and "WPORT=${PORT:-8080}" in nf,
   f"{nf.count('r9700-web-meta-')} default meta paths in {lf}; merged branch forcing WPORT=PORT: "
   f"{'WPORT=${PORT:-8080}' in nf}")

for srvx in (srv, srv2, srv3):
    srvx.shutdown()
up.shutdown()


# ------------------------------------------------- slots, attached journals, the serve-down page
ck("slots come from the firmware's table and are named on the chain, not the endpoint",
   (lambda ch: ch["c6:00.0"]["slot"] == "6" and ch["c6:00.0"]["slot_at"] == "0000:c4:00.0"
    and ch["c6:00.0"]["slot_role"] == "upstream port" and ch["06:00.0"]["slot"] == "8")(
       {c["bus"]: c for c in W.read_pcie(fakepci / "bus" / "pci" / "devices")}))
ck("a board with no slot table is not an error, it just has no slot to show",
   W.read_slots(fakepci / "bus" / "pci" / "nosuch") == {}
   and W.slot_of([], {}) == (None, None, None))

with tempfile.TemporaryDirectory() as td:
    jpath = Path(td) / "requests-8080.jsonl"
    owner = W.Journal(jpath, keep=10)
    for i in range(4):
        owner.append({"seq": i, "started_at": time.time(), "path": "/v1/chat/completions",
                      "prompt_tokens": 10, "completion_tokens": 2, "ok": True,
                      "wallclock_s": 0.5, "finished_at": time.time()})
    before = jpath.read_bytes()
    att = W.Journal(jpath, keep=10, readonly=True)
    ck("an ATTACHED journal replays the owner's rows and writes not one byte back",
       att.info()["readonly"] is True and att.info()["ok"] is True
       and [r["seq"] for r in att.replay()] == [3, 2, 1, 0]
       and att.append({"seq": 99, "started_at": time.time(), "path": "/x", "prompt_tokens": 1,
                       "completion_tokens": 1, "ok": True, "wallclock_s": 1.0,
                       "finished_at": time.time()}) is False
       and jpath.read_bytes() == before)
    missing = W.Journal(Path(td) / "nope.jsonl", keep=5, readonly=True)
    ck("an attached journal that cannot be read says so instead of reading as empty",
       missing.info()["ok"] is False and bool(missing.info()["error"]))

mjs = open(os.path.join(ROOT, "serve/web/monitor.js")).read()
ck("the page says what to do when the serve behind it stops answering",
   all(k in mjs for k in ("down-line", "the serve behind this page is not answering",
                          "attached read-only", "their links and slots")),
   "the cards, their links and the last boot's record all come from sysfs, not from the serve")
wsrc = open(os.path.join(ROOT, "serve/webui.py")).read()
ck("the launch hint is built after the meta file is read (before it, the page showed launch: None)",
   wsrc.index("self.meta = json.loads(") < wsrc.index("self.launch = launch_hint(self.meta)"))
ck("the hint reproduces the standing recipe from the launch's own parameters",
   W.launch_hint({}) is None
   and W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "0"})
   == "MAXLEN=262144 NSEQ=32 NBT=8192 PREFIX_CACHE=0 WEBUI=same bash serve/native.sh")
# The hint must follow the recorded recipe, not a remembered default: the same code on a cache-on launch says
# PREFIX_CACHE=1, and the box's bind address stays out of it (it comes from the machine-local env the launcher
# sources, so a page that outlives the box does not hand out an address as if it were the recipe).
ck("and it follows what the launch recorded rather than what the defaults are today",
   W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "1", "host": "0.0.0.0"})
   == "MAXLEN=262144 NSEQ=32 NBT=8192 PREFIX_CACHE=1 WEBUI=same bash serve/native.sh",
   W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "1", "host": "0.0.0.0"}))
# MAX_NEW_TOKENS is in the tuple for the reason the two above are: it is a clamp on what every request without a
# max_tokens may COMMIT, so a hint that omits it quietly restores the 2026-11-16 shape (four requests at 261,612
# tokens apiece, serve/gateway.py:136-143) on whoever clicks restart, while the page still describes a clamped
# launch. MAX_NEW_TOKENS=0 is recorded and replayed as 0, which is the launcher's word for stock behaviour; a
# recipe from before the key existed says nothing and inherits the launcher's default, which is the honest answer.
ck("and it replays the committed-token cap, including the recipe that turned it off (a hint that dropped it would "
   "restart the serve UNCLAMPED)",
   W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "1", "max_new_tokens": "8192"})
   == "MAXLEN=262144 NSEQ=32 NBT=8192 PREFIX_CACHE=1 MAX_NEW_TOKENS=8192 WEBUI=same bash serve/native.sh"
   and W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "1", "max_new_tokens": "0"})
   == "MAXLEN=262144 NSEQ=32 NBT=8192 PREFIX_CACHE=1 MAX_NEW_TOKENS=0 WEBUI=same bash serve/native.sh"
   and "MAX_NEW_TOKENS" not in (W.launch_hint({"maxlen": "262144"}) or ""),
   W.launch_hint({"maxlen": "262144", "nseq": "32", "nbt": "8192", "prefix_cache": "1", "max_new_tokens": "8192"}))
cjs = open(os.path.join(ROOT, "serve/web/common.js")).read()
ck("card rows carry the identity a person at the machine needs (BDF and slot), and every one of them is escaped",
   "PCI ${esc(g.bus)}" in cjs and "slot ${esc(g.slot)}" in cjs and "[g.card && esc(g.card), where]" in cjs
   and "const at = (s) =>" in cjs)                    # history alignment still by bus/card id
sh = open(os.path.join(ROOT, "tools/restart-sidecar.sh")).read()
ck("the sidecar -- the page that survives the serve -- gets the meta file and the journal attached",
   all(k in sh for k in ("--meta", "--journal-attach", "requests-${UP##*:}.jsonl")))
rsrc = open(os.path.join(ROOT, "tools/reseat-check.py")).read()
compile(rsrc, "tools/reseat-check.py", "exec")
ck("the reseat check reads sysfs only (no requests to the serve) and carries its own caveats",
   "urlopen(" not in rsrc
   and all(k in rsrc for k in ("--save", "--diff", "read_pcie", "MISSING after", "per boot",
                                 "different physical slot")))

# --------------------------------------------- chassis order: the panel's order is the machine's order
ck("slot ordering is numeric and handles sub-slots, where string order would put slot 10 second",
   sorted(["10", "2", "1-1", "1", "3"], key=lambda x: W.slot_key(x, "")) == ["1", "1-1", "2", "3", "10"])
ck("a card the firmware names no slot for sorts last, never into the middle of chassis order",
   [x["slot"] for x in sorted([{"slot": None, "bus": "99:00.0"}, {"slot": "10", "bus": "a:0"},
                               {"slot": "2", "bus": "c:0"}], key=lambda x: W.slot_key(x["slot"], x["bus"]))]
   == ["2", "10", None])

_g = [{"card": "card1", "bus": "c3:00.0", "slot": "3"}, {"card": "card2", "bus": "c6:00.0", "slot": "6"},
      {"card": "card3", "bus": "03:00.0", "slot": "1"}, {"card": "card4", "bus": "06:00.0", "slot": "8"}]
_c = [{"bus": x["bus"], "card": x["card"], "slot": x["slot"], "devices": [{"bdf": "0000:x", "max_speed": 32.0,
       "cor": 0, "nonfatal": 0, "fatal": 0}]} for x in _g]
W.order_by_slot(_g, _c)
ck("order_by_slot numbers the cards in chassis order and keeps the driver name as the key",
   [(x["pos"], x["slot"], x["card"]) for x in _g] == [(1, "1", "card3"), (2, "3", "card1"),
                                                      (3, "6", "card2"), (4, "8", "card4")]
   and [(x["pos"], x["slot"]) for x in _c] == [(1, "1"), (2, "3"), (3, "6"), (4, "8")])
ck("the chain ceiling is a speed, not the truthiness helper's bool (the page prints it as a number)",
   all(isinstance(x["devices"][0]["max_speed"], float) for x in _c)
   and max([(d.get("max_speed") or 0) for d in _c[0]["devices"]]) == 32.0)
ck("gpu_poll orders both lists and publishes the mapping, and both pages read the same order",
   "order_by_slot(self.gpus, chains)" in wsrc and 'payload["slot_map"] = self.slotmap' in wsrc
   and "slot_map=self.slotmap" in wsrc)
ck("the page leads with the slot and says which numbering it is using",
   all(k in mjs for k in ("slot-map", "chassis order", "firmware slot numbers, not driver names",
                          "Gen${m.gen}"))
   and all(k in open(os.path.join(ROOT, "serve/web/common.js")).read()
           for k in ("slot ${esc(g.slot)}", "#${g.pos} in slot order")))

# ---- the link badge on the card, and the account that opens under the cards
# The panel's grid arithmetic (seven named tracks sized from the longest live string) went with the panel: the
# card's link is one short string inside a card that is already sized, so there is no column promise left to
# keep. What is still worth pinning is the affordance: which state is a button, where its output lands, and that
# the output is real text a person can select and paste into a report.
_css = open(os.path.join(ROOT, "serve/web/monitor.css")).read()
_mjs2 = open(os.path.join(ROOT, "serve/web/monitor.js")).read()
_ckjs = open(os.path.join(ROOT, "serve/web/common.js")).read()
_ckcode = "\n".join(l for l in _ckjs.splitlines() if not l.strip().startswith("//"))
ck("a rendered card says Gen5 and never a GT/s string -- the string that made 'one generation short' something "
   "you had to read a datasheet to notice",
   "GT/s" not in _ckcode and "${gt(lk.gen)}" in _ckcode, sorted(
       {l.strip() for l in _ckcode.splitlines() if "GT/s" in l})[:2])
ck("only the short link is an affordance: a healthy one is text, not a button inviting a click with nothing to open",
   'class="lk-btn" data-bus="${esc(lk.bus)}"' in _ckjs and "<span title=" in _ckjs)
ck("no trace of the row grid is left in the stylesheet (a deleted panel that keeps its CSS keeps its rules alive)",
   "pcie-row" not in _css and "pcie-head" not in _css and "spark--pcie" not in _css
   and ".gpu-link{" in _css and '.gpu-link[data-tone="warn"]' in _css
   and '.gpu-link[data-tone="danger"]' in _css and "button.lk-btn" in _css)
# The account has to be DOM text, not a `title` tooltip. A tooltip cannot be selected, cannot be copied, and
# vanishes when the pointer leaves -- and the whole reason these numbers get printed at all is that someone is
# about to paste them next to a stall they are trying to explain.
ck("a chain's account opens as real text: the badge is a button, the box sits outside the rebuilt card grid",
   'class="lk-btn" data-bus="${esc(lk.bus)}"' in _ckjs and "pcie-detail" in _mjs2
   and 'id="pcie-detail"' in monhtml and "paintPcieDetail(s);" in _mjs2,
   "the badge, the container outside #gpus, and the call that keeps a pinned account live each tick")
ck("the click is delegated to the card grid, and Esc closes what opened",
   '$("gpus").onclick = (e) =>' in _mjs2 and 'closest("[data-bus]")' in _mjs2
   and 'e.key === "Escape" && detailBus' in _mjs2,
   "#gpus is replaced wholesale every second: a handler on a card would be garbage within the tick")
ck("the account is selectable, monospace-aligned text (pre-wrap, so what is seen is what is copied)",
   ".pcie-detail{" in _css and "white-space:pre-wrap" in _css and "user-select:text" in _css
   and ".pcie-detail[hidden]{display:none}" in _css and "k.padEnd(14," in _mjs2,
   "[hidden] needs the display:none guard because .pcie-detail sets display itself")
ck("a pinned account only writes the lines that changed (re-writing them would destroy the selection)",
   "if (el.textContent !== t) el.textContent = t;" in _mjs2)
ck("the render harness stubs the globals the page has started to use (a missing one silences every row)",
   "AbortController" in open(os.path.join(ROOT, "tests", "render-monitor.mjs")).read())

# The page's body font ships a Latin subset (serve/web/fonts/outfit-latin-wght.woff2), so a code point outside
# that subset falls back to a system font -- and when nothing has it, the browser draws a missing-glyph box.
# That is exactly how the sparse-state icon arrived: U+24D8 (ⓘ) rendered as a "?"-looking box, which reads as
# "what is this?" rather than "there is information here". Nothing on the card may depend on a glyph the subset
# lacks, and the multiplication sign in "Gen5 ×16" is not one of them.
_weball = "".join(open(os.path.join(ROOT, "serve", "web", f), encoding="utf-8").read()
                  for f in ("common.js", "monitor.js", "about.js", "monitor.html", "about.html",
                            "monitor.css", "web.css", "tokens.css"))
_cps = {int(m.group(1), 16) for m in re.finditer(r"\\u([0-9a-fA-F]{4})", _weball)} | {ord(c) for c in _weball
                                                                                       if ord(c) > 127}
# Everything below U+0100 is in the subset; the rest are the characters the pages have been rendering for weeks
# (em dash, curly quotes, ellipsis, arrow, almost-equal) -- present in every system fallback on this box.
_SAFE = {cp for cp in _cps if cp <= 0x00FF} | {0x2014, 0x201C, 0x201D, 0x2026, 0x2192, 0x2248}
ck("every glyph the pages emit is one their fonts actually have (U+24D8 came back as a missing-glyph box)",
   _cps <= _SAFE, sorted("U+%04X" % cp for cp in _cps - _SAFE))

# --- what the About page may say about the family that has no port ---------------------------------------
# The perception layer takes a launcher, not a request, so the About page's answer is a set of commands. Those
# strings arrive at runtime from serve/lib/percept-usage.py, which means the static glyph check above cannot see
# them -- it scans the asset files, not the payload. So the same rule is applied to the strings themselves, and the
# direction of the wiring is pinned: the page renders the module's blocks and does not type its own commands.
ck("the perception commands are the module's, not typed into the page (a command typed here is a second claim "
   "about what serve/percept.sh takes)",
   getattr(W, "PERCEPT_USAGE", None) is not None and "TASK=diarize" not in abjs and "ASR_ENGINE=" not in abjs,
   sorted(x for x in ("TASK=diarize", "ASR_ENGINE=") if x in abjs))
_pb = W.PERCEPT_USAGE.blocks() if getattr(W, "PERCEPT_USAGE", None) else []
# the facts values come from the same inventory the page renders, so this measures the real box rather than a
# stand-in that could be shorter than what actually ships
_pinv = (W.PERCEPT_USAGE.MODELS.model_inventory(
    W.PERCEPT_USAGE.MODELS.launcher_defaults(os.path.join(ROOT, "serve", "percept.sh")))
    if getattr(W, "PERCEPT_USAGE", None) else {})
_prows2 = [r for r in (W.PERCEPT_USAGE.model_rows(_pinv) if getattr(W, "PERCEPT_USAGE", None) else [])]
ck("every block the module emits has a column, a caption and a Copy button in the markup",
   bool(_pb) and all(f'id="{i}"' in abhtml and f'data-copy-target="{i}"' in abhtml and f'id="cap-{i}"' in abhtml
                     for i, _c, _t in _pb), str([b[0] for b in _pb]))
# The rule the check above encodes: everything below U+0100 is in the shipped subset, and the handful above it
# (em dash, curly quotes, ellipsis, arrow, almost-equal) is what the pages already render. _SAFE cannot be reused
# here -- it is the set the ASSET files happen to contain, not the set the font has, and a runtime string is
# allowed to use an ASCII letter that no asset happens to use.
_EXTRA = {0x2014, 0x201C, 0x201D, 0x2026, 0x2192, 0x2248}
_pglyph = {ord(c) for _, cap, cmd in _pb for c in cap + cmd}
ck("and every one of those runtime strings is a glyph the page's Latin subset can draw",
   all(cp <= 0x00FF or cp in _EXTRA for cp in _pglyph),
   sorted("U+%04X" % cp for cp in _pglyph if cp > 0x00FF and cp not in _EXTRA))
ck("the module reads its flags from the same constants the Chinese recipe is built from",
   (getattr(W, "PERCEPT_USAGE", None) and getattr(W.PERCEPT_USAGE, "ASR_AUTO", None) is not None)
   and all(W.PERCEPT_USAGE.ASR_AUTO.MEETING_ASR_ENGINE in cmd and W.PERCEPT_USAGE.ASR_AUTO.MEETING_DIAR_EXTRA in cmd
           for i, _c, cmd in _pb if i == "sh-meeting"), str([b[2][:60] for b in _pb if b[0] == "sh-meeting"]))
ck("the About markup carries the facts list the layer's identity lives in (weights, ledger, cores)",
   'id="facts-percept"' in abhtml and 'facts($("facts-percept")' in abjs, "no facts-percept row wired")

# --- the layout of those blocks, pinned by its arithmetic -----------------------------------------------
# The first cut put six blocks in one auto-fit row at a 26rem floor. That floor leaves ~54 mono characters
# (416px - 28px padding = 388px at ~7.2px/glyph), and 40 of the 44 lines were longer than that -- up to 104
# characters -- so commands wrapped, some inside a filename, because pre.code is `pre-wrap` with
# `overflow-wrap:anywhere`. The fix pairs a text cap with a column floor, and a cap without the floor (or the
# floor without the cap) is half a claim, so both are checked here.
_ck_len = 68
# --- the two HTTP panes: markers, the SUBSTITUTED length, and being open by default -----------------
# The HTTP blocks carry {{BASE}}/{{FRONT}}/{{KEY}} in place of addresses: an origin belongs to the reader who
# loaded the page, and a key is never printed. Two consequences, both silent if lost. An unknown marker renders as
# literal braces in the pane, so every marker a block carries must have a join in about.js. And the cap above is
# a layout number measured on RENDERED text, while {{BASE}} is 8 characters that expand to 27 -- so the same cap
# is measured again here on each line with every marker replaced by the widest thing it can become on any box: an
# IPv4 literal with a 5-digit port for the origin, the env-reference spelling for the key.
_r = subprocess.run(["bash", "-c", '. serve/lib/localenv.sh; . serve/lib/ports.sh; r9k_port PERCEPT'],
                    cwd=ROOT, capture_output=True, text=True, timeout=60)
_pport = _r.stdout.strip()
_front_url = f"http://127.0.0.1:{_pport}" if _pport.isdigit() else ""
ck("the front's own URL comes from the port map read the way serve/webui.sh reads it (no port typed here)",
   _pport.isdigit() and 'PERCEPT_API_URL=${PERCEPT_API_URL:-http://127.0.0.1:$PAP}' in _wsh
   and 'PAP=$(r9k_port PERCEPT)' in _wsh, (_pport,))
_pb2 = (W.PERCEPT_USAGE.blocks(_pinv, _front_url) if getattr(W, "PERCEPT_USAGE", None) else [])
_pf_http = (W.PERCEPT_USAGE.http_facts(_front_url) if getattr(W, "PERCEPT_USAGE", None) else None)
_markers = {m for _i, _c, _t in _pb2 for m in re.findall(r"\{\{[A-Z]+\}\}", _t)}
ck("the HTTP blocks' markers are exactly the three the page knows how to substitute",
   bool(_pb2) and _markers == ({"{{BASE}}", "{{FRONT}}", "{{KEY}}"} if _front_url
                               else {"{{BASE}}", "{{KEY}}"}), sorted(_markers))
ck("and about.js substitutes every marker the blocks actually carry (one it does not know renders as braces)",
   all(f'.split("{m}")' in abjs for m in _markers), sorted(_markers))
ck("the front's own address is in the audio pane only, and only when the page was told it: a page may not invent "
   "an address the box never declared",
   not any("{{FRONT}}" in _t for _i, _c, _t in _pb)
   and any("{{FRONT}}" in _t for _i, _c, _t in _pb2 if _i == "http-audio") == bool(_front_url)
   and not any("{{FRONT}}" in _t for _i, _c, _t in _pb2 if _i == "http-litellm"),
   sorted({(_i, m) for _i, _c, _t in _pb2 for m in re.findall(r"\{\{[A-Z]+\}\}", _t)}))
# The yaml a caller pastes is not how a call ends: litellm's audio paths inject a default of their own, and this
# front 400s or ignores exactly two of them. Measured on 192.168.1.130:4000, 2026-12-08, with both rows live.
ck("the litellm pane names the two fields a caller through a proxy must send by hand (voice, and response_format "
   "=json instead of the verbose_json default) and says where the measurement came from",
   all("voice" in _t and "response_format" in _t and "192.168.1.130:4000" in _t
       for _i, _c, _t in _pb2 if _i == "http-litellm"),
   [(_i, _t[-160:]) for _i, _c, _t in _pb2 if _i == "http-litellm"])
_worst = {"{{BASE}}": "http://255.255.255.255:65535/v1", "{{FRONT}}": _front_url,
          "{{KEY}}": "os.environ/LITELLM_API_KEY"}
ck(f"and no line is longer than {_ck_len} characters once the markers are substituted (the template clearing the "
   f"cap proves nothing: {{{{BASE}}}} is 8 characters that expand to 27)",
   all(max(len(l.replace(m, v)) for m, v in _worst.items()) <= _ck_len
       for _i, _c, _t in _pb2 for l in _t.split("\n")),
   sorted({(len(l.replace(m, v)), _i, l[:24]) for _i, _c, _t in _pb2 for l in _t.split("\n")
           for m, v in _worst.items()}, reverse=True)[:3])
# Placement, not existence: an endpoint a reader has to open a details to find is the thing this card was added
# to stop being. The split mirrors the sh-* claim below -- the open half of the card, not the whole file.
_aperc_http = abhtml.split('id="percept-card"')[1].split('<details id="percept-more">', 1)[0]
ck("and both HTTP panes are in the part of the card that is open by default (an endpoint nobody can paste is "
   "the failure this card exists to fix)",
   all(f'id="http-{k}"' in _aperc_http for k in ("audio", "litellm")),
   [k for k in ("audio", "litellm") if f'id="http-{k}"' not in _aperc_http])
ck(f"no usage line exceeds {_ck_len} characters (the pane must be able to show a line whole)",
   all(len(l) <= _ck_len for _i, _c, cmd in _pb for l in cmd.split("\n")),
   sorted({len(l) for _i, _c, cmd in _pb for l in cmd.split("\n") if len(l) > _ck_len})[:6])
_acss = (WEB / "about.css").read_text()
ck("and the column floor that claim needs is declared (34rem = 544px - 28px padding = ~71 mono glyphs at the "
   "measured 7.22px advance)",
   "minmax(34rem" in _acss and ".code-grid{" in _acss,
   [l for l in _acss.splitlines() if ".code-grid{" in l][:2])
ck("ONE pane rule for the whole page (two floors is exactly how a 111-character line survived a 68-character cap)",
   _acss.count(".code-grid{") == 1 and ".code-grid--percept" not in _acss
   and "code-grid--percept" not in abhtml,
   [_acss.count(".code-grid{"), abhtml.count("code-grid--percept")])
ck("panes in a row are forced to end at the same y (296.6 vs 315.8 px measured in a browser was the step)",
   "grid-auto-rows:1fr" in _acss and ".code-grid .code-block{flex:1 1 auto;display:flex}" in _acss,
   [l for l in _acss.splitlines() if "grid-auto-rows" in l or ".code-grid .code-block" in l][:3])
ck("the facts list shares the panes' two column edges instead of running one value to the card edge",
   "@media (min-width:76rem){.about .c-percept dl.facts{grid-template-columns:var(--facts-label) minmax(0,1fr) "
   "var(--facts-label) minmax(0,1fr)}" in " ".join(_acss.split()),
   [l for l in _acss.splitlines() if "c-percept dl.facts" in l][:2])
# The facts grid gives a value column of 496px at the narrowest two-pair layout, the mono face advances 7.22px,
# and an inline Copy button costs ~40px of that column. So: 68 characters, or 62 for a value that carries a Copy
# button. A value that wraps makes that row taller than its neighbour, which is the raggedness the two-pair layout
# exists to remove -- and 124px of label track fits 18 characters at this face (the widest real label, "asr-aed
# (optional)", measures 104.1px). All four limits come from the same measurement (tests/measure-about.mjs).
_psum = W.PERCEPT_USAGE.summary(journal=os.path.join(ROOT, ".r9700-state", "percept-runs.jsonl"), models=_pinv)
_pfacts = [("Weights", _psum.get("model_dir") or "", True),
           ("Absent", "nothing: every group is present", False),
           ("Cores", _psum.get("cores") or "", False),
           ("Runtime", _psum.get("sherpa_home") or "", True),
           ("Ledger", _psum.get("journal") or "", True),
           ("Its own page", "http://127.0.0.1:8094/monitor", True),
           # The two HTTP rows, mirrored in the order about.js lists them: the front's own URL (the only address
           # that answers /v1/models with the audio ids) and the id list that page prints.
           ("HTTP front", (_pf_http or {}).get("front") or "", True),
           ("HTTP models", (_pf_http or {}).get("models_label") or "", False)]
_pfacts += [(r[0], r[1], False) for r in _prows2]
_pfacts.append(("On disk", f"{_psum.get('model_mb_total')} MB across {len(_prows2)} groups", False))
ck("no facts value is longer than its column can show (496px / 7.22px = 68 chars, 62 once a Copy button is inline)",
   all(len(v) <= (62 if cp else 68) for _l, v, cp in _pfacts),
   sorted([(len(v), l) for l, v, cp in _pfacts if len(v) > (62 if cp else 68)], reverse=True)[:3])
ck("and no facts label is wider than its 124px track (18 characters at this face)",
   all(len(l) <= 18 for l, _v, _c in _pfacts),
   sorted([(len(l), l) for l, _v, _c in _pfacts if len(l) > 18], reverse=True)[:3])
ck("and the pair grid gets an even number of rows (an odd count leaves a hole in the card's bottom right)",
   '["On disk"' in abjs and "across ${prows.length} groups" in abjs and len(_pfacts) % 2 == 0,
   [len(_pfacts), [l for l, _v, _c in _pfacts]])
_apercept = abhtml.split('id="percept-card"')[1]
_open, _folded = _apercept.split('<details id="percept-more">', 1)
ck("two recipes are open by default (the default ASR row and the meeting recipe), and the other four are behind "
   "one details whose summary counts them",
   'id="sh-asr"' in _open and 'id="sh-meeting"' in _open
   and not any(f'id="sh-{k}"' in _open for k in ("diar", "aed", "tts", "flags"))
   and all(f'id="sh-{k}"' in _folded for k in ("diar", "aed", "tts", "flags"))
   and "diarize" in _folded.split("</summary>")[0],
   f"open={[b for b in ('sh-diar','sh-asr','sh-aed','sh-tts','sh-meeting','sh-flags') if f'id="{b}"' in _open]}")
# A `#` at the start of a CSS line is prose written in the wrong language: CSS reads it as the beginning of a
# selector, and the rule that follows is dropped silently. Real id selectors are fine -- they carry the `{`.
for _cf in ("about.css", "monitor.css", "web.css", "tokens.css"):
    _bad = [l for l in (WEB / _cf).read_text().splitlines()
            if l.lstrip().startswith("#") and "{" not in l]
    ck(f"{_cf}: no comment written with `#` (the parser reads it as a selector and drops the rule)",
       not _bad, _bad[:2])
ck("and the Alerts card's placement rule survived it (order and a full-width span are what keep the row whole)",
   ".about .c-alert{order:9;grid-column:1/-1}" in _acss,
   [l for l in _acss.splitlines() if "c-alert" in l][:2])
ck("a Copy button in a family cell sits in the corner that .ep-cell's padding reserved (it used to fall into flow)",
   ".code-block .st-btn,.ep-cell .st-btn{position:absolute" in _acss,
   [l for l in _acss.splitlines() if "ep-cell .st-btn" in l][:2])
ck("the shared 180px pre min-height is dropped inside this card (empty height in panes this tall WAS the layout)",
   ".code-grid .code-block pre.code{flex:1 1 auto;min-height:0" in _acss,
   [l for l in _acss.splitlines() if "c-percept pre.code" in l][:2])
ck("every block still has its Copy button, open or folded (a details is not an excuse for a dead button)",
   len(set(re.findall(r'data-copy-target="(sh-[a-z]+)"', abhtml))) == 6
   and all(f'[data-copy-target=sh-{k}]' in abjs for k in ("diar", "asr", "aed", "tts", "meeting", "flags")),
   sorted(set(re.findall(r'data-copy-target="(sh-[a-z]+)"', abhtml))))

# --- which build is this page? ---------------------------------------------------------------------------
# "Is the live serve the new one?" used to cost an ssh and a look at the launch log. The header answers it, and
# About lists it as a fact, so the answer survives into a screenshot and into a bug report.
st = W.stack_info()
try:
    import r9700_vllm
    want = r9700_vllm.__version__
except Exception:
    want = None
ck("the pages can name the plugin build they are talking to", bool(st.get("plugin")), str(st)[:140])
ck("and it is the version this tree declares", want is None or st.get("plugin") == want,
   f"page {st.get('plugin')!r} vs tree {want!r}")
ck("and the commit, whenever the code came from a checkout rather than an install",
   bool(st.get("commit")) or not (Path(ROOT) / ".git").is_dir(), str(st)[:140])
ck("a dirty checkout is told, because a bare commit would claim a build the repository does not contain",
   'out["dirty"]' in (Path(ROOT) / "serve" / "webui.py").read_text()
   and 'stack.dirty' in (Path(ROOT) / "serve" / "web" / "common.js").read_text()
   and '(dirty)' in (Path(ROOT) / "serve" / "web" / "about.js").read_text())
for _pg in ("monitor", "about"):
    ck(f"the {_pg} header carries the id the build line is written into",
       'id="brand-line"' in (Path(ROOT) / "serve" / "web" / f"{_pg}.html").read_text())
ck("and both pages call it, from one shared helper that remembers the header's base text so a per-second "
   "repaint cannot append the version again",
   "function brandStack" in (Path(ROOT) / "serve" / "web" / "common.js").read_text()
   and all("brandStack(s);" in (Path(ROOT) / "serve" / "web" / f"{_pg}.js").read_text()
           for _pg in ("monitor", "about")))
ck("About lists the stack as a fact, not only in the header",
   '["Stack", s.stack?.plugin' in (Path(ROOT) / "serve" / "web" / "about.js").read_text())

# --- the trailing averages --------------------------------------------------------------------------
# The poll window is 1 s and since() is the whole run, and the question people actually ask sits between them:
# "what has this box been doing for the last quarter of an hour?" A span mean must be a delta of the engine's
# cumulative counters, not an average of the 1 s samples -- that would weight an idle second the same as a second
# with six streams running, which on this launch is most seconds.
def _cur(t, run=6):
    ser = lambda v: [v, v, 1]
    # SELF-CONSISTENT on purpose, because the decode denominators get checked against the token rate rather than
    # just for being present. The shape: 50 engine records a second at 20 ms each (which fills the second), 2
    # streams decoding in every one of them -> 100 ITL observations a second summing to 2.0 s of STREAM-seconds,
    # and request_decode_time_seconds carries the same 2.0 s once per request (that equality is the identity
    # vLLM's two families have -- see the ITL_STEP note). 2 accepted tokens per stream-step = 200 generated
    # tokens a second; 0.05 requests a second finishing owns 4,000 of those tokens over a 40 s decode span and a
    # 140,000-token prompt over a 20 s prefill span (7,000 prompt tok/s), with 0.8 s of queue in front.
    return {"generation_tokens_total": ser(200.0 * t), "prompt_tokens_total": ser(7000.0 * t),
            "e2e_request_latency_seconds_count": ser(0.05 * t),
            "e2e_request_latency_seconds_sum": ser(0.05 * 60.8 * t),       # queue .8 + prefill 20 + decode 40
            "request_prefill_time_seconds_sum": ser(1.0 * t), "request_prefill_time_seconds_count": ser(0.05 * t),
            "request_decode_time_seconds_sum": ser(2.0 * t), "request_decode_time_seconds_count": ser(0.05 * t),
            "request_prompt_tokens_sum": ser(7000.0 * t), "request_prompt_tokens_count": ser(0.05 * t),
            "request_generation_tokens_sum": ser(200.0 * t), "request_generation_tokens_count": ser(0.05 * t),
            # 10 ms per ACCEPTED token: a 20 ms step turning out 2 tokens, so tokens_per_step reconciles to 2
            "request_time_per_output_token_seconds_sum": ser(0.05 * 0.01 * t),
            "request_time_per_output_token_seconds_count": ser(0.05 * t),
            # ONE OBSERVATION PER (REQUEST x STEP): 100 a second at 20 ms = 2.0 s of stream-seconds a second, i.e.
            # TWO streams in their decode phase at an average moment. Deliberately above 1: a fixture that decodes
            # one stream at a time cannot tell a per-stream denominator from a share of the span, and that
            # confusion is exactly the bug this block exists to keep out of the page.
            "inter_token_latency_seconds_sum": ser(2.0 * t), "inter_token_latency_seconds_count": ser(100.0 * t),
            "time_to_first_token_seconds_sum": ser(0.05 * 20.8 * t), "time_to_first_token_seconds_count": ser(0.05 * t),
            "request_queue_time_seconds_sum": ser(0.05 * 0.8 * t), "request_queue_time_seconds_count": ser(0.05 * t),
            "spec_decode_num_drafts_total": ser(100.0 * t),
            "spec_decode_num_accepted_tokens_total": ser(100.0 * t),
            "spec_decode_num_draft_tokens_total": ser(200.0 * t),
            # a cache that hits on 10% of the prompt tokens. The EXACT skipped count (prompt_tokens_cached_total,
            # which also covers an external KV transfer) is 800 a second while the local prefix-cache counter says
            # 700, and the read rate must follow the exact one: read is 6,200 a second, not 6,300.
            "prefix_cache_queries_total": ser(7000.0 * t), "prefix_cache_hits_total": ser(700.0 * t),
            "prompt_tokens_cached_total": ser(800.0 * t),
            # the iteration RECORD counter: 50 records a second, each carrying 144 tokens (7,000 prompt + 200
            # generated over 50 records) -- the fixture's own version of a prefill-heavy launch
            "iteration_tokens_total_count": ser(50.0 * t), "iteration_tokens_total_sum": ser(144.0 * t),
            "num_requests_running": ser(float(run)), "num_requests_waiting": ser(0.0),
            # two series 40% full each, exactly as parse_metrics would report them: sum 0.8, max 0.4, count 2.
            # The ring's means must be 40%, never the 80% the sum gives.
            "gpu_cache_usage_perc": [0.8, 0.4, 2]}

# 13 snapshots at the ring's own spacing, with running alternating 6 / 2 so a mean of 4 is the right answer and
# a single poll's running is provably the wrong one.
_snaps = [W.avg_sample(_cur(t, 6 if (t // 5) % 2 == 0 else 2), float(t)) for t in range(60, 125, 5)]
_avg = W.trailing(_snaps, _cur(124.0), 124.0)["1m"]
ck("a span rate is the delta of the cumulative counter over the span",
   abs(_avg["generation_tok_s"] - 200.0) < 1e-9 and abs(_avg["prompt_tok_s"] - 7000.0) < 1e-6, str(_avg)[:200])
ck("the two speeds the box is judged on, token-weighted from the engine's own seconds, both on a STREAM basis",
   abs(_avg["prefill_stream_tok_s"] - 6200.0) < 1e-6 and abs(_avg["decode_stream_tok_s"] - 100.0) < 1e-9,
   f"prefill-read {_avg['prefill_stream_tok_s']} decode-per-stream {_avg['decode_stream_tok_s']}")
# The prefill rate counts what was READ. vLLM credits cached prefix tokens to prompt_tokens_total, so a rate over
# credited tokens is not a read speed -- it is high by the hit rate. Strata's run average subtracts `reused` for
# the same reason (serve/web/app.js), and both numbers are kept here so the difference is visible, not implied.
# The subtraction uses prompt_tokens_cached_total (the exact skipped count, local hit + external transfer) when the
# build publishes it; the local prefix_cache_hits counter alone would have said 6,300 and left an external hit
# inside the numerator looking like read work.
ck("the prefill rate's numerator is read tokens (credited minus SKIPPED, preferring the exact counter), with the "
   "credited version alongside",
   abs(_avg["prompt_read_tokens"] - 6200.0 * 64.0) < 1e-6
   and abs(_avg["prefill_stream_tok_s_credited"] - 7000.0) < 1e-6
   and abs(_avg["prefix_hit_pct"] - 10.0) < 1e-9,
   f"read {_avg['prompt_read_tokens']} credited/s {_avg['prefill_stream_tok_s_credited']} hit {_avg['prefix_hit_pct']}%")
# The decode denominator is the ITL family's sum, which is STREAM-seconds -- one observation per request per step,
# so a step with two streams decoding accrues twice. Tokens over stream-seconds is therefore a PER-STREAM rate,
# and stream-seconds over the span is a STREAM COUNT (2.0 here), not a share of the span and not capped at 100.
# The identity the page prints -- summed = per-stream x streams -- is what this pins.
ck("decode time from the per-(request x step) family is STREAM-seconds: 2.0 s a second means 2.0 streams decoding, "
   "not 200% of the span and not a share",
   abs(_avg["decode_time_s"] - 2.0 * 64.0) < 1e-9 and abs(_avg["decode_streams"] - 2.0) < 1e-9
   and abs(_avg["decode_stream_tok_s"] * _avg["decode_streams"] - _avg["generation_tok_s"]) < 1e-9,
   f"{_avg['decode_time_s']} s over {_avg['span_s']} s = x{_avg['decode_streams']}, "
   f"{_avg['decode_stream_tok_s']} tok/stream-s")
ck("the per-record fan-out comes from the two counters that mean it (100 ITL observations over 50 records = 2 streams a step)",
   abs(_avg["streams_per_record"] - 2.0) < 1e-9, str(_avg["streams_per_record"]))
ck("the request-end family reports the SAME stream-seconds (the two families are one sum), so both denominators agree",
   abs(_avg["decode_time_req_s"] - 100.0) < 1e-9, str(_avg["decode_time_req_s"]))
# One poll, same rule: the divisor is stream-seconds, and a window with no decode step in it has no denominator.
# The poll block's own derive(), kept under a name: the same 1 s window is what three of the checks below read.
_pt = W.derive(_cur(200.0), _cur(199.0), 1.0, 1_000_000, {}, "observe", 0, [])["rate"]
# A rate of 0 there would claim a measured throughput of nothing when the truth is "this second was prefill, or
# idle" -- which is a fact about the window, not a number to average with the others.
ck("a poll's per-stream decode rate is its tokens over its stream-seconds, with the stream count beside it",
   abs(_pt["decode_stream_tok_s"] - 100.0) < 1e-9 and abs(_pt["decode_streams"] - 2.0) < 1e-9
   and abs(_pt["generation_tok_s"] - 200.0) < 1e-9,
   str(_pt)[:200])
ck("counters that did not move give no per-stream decode rate rather than a rate of zero",
   W.derive(_cur(200.0), _cur(200.0), 1.0, 1_000_000, {}, "observe", 0, [])
   ["rate"]["decode_stream_tok_s"] is None)
_nostep = dict(_cur(200.0)); _nostep.pop("inter_token_latency_seconds_sum")
_nostep_b = dict(_cur(199.0)); _nostep_b.pop("inter_token_latency_seconds_sum")
ck("without the per-step family the request family stands in (2.0 s of stream-seconds -> 100 tok/s)",
   abs(W.derive(_nostep, _nostep_b, 1.0, 1_000_000, {}, "observe", 0, [])
      ["rate"]["decode_stream_tok_s"] - 100.0) < 1e-9,
   str(W.derive(_nostep, _nostep_b, 1.0, 1_000_000, {}, "observe", 0, [])["rate"]["decode_stream_tok_s"]))
ck("a per-stream average over a span divides by the MEAN concurrency of the span, not by this poll's running",
   abs(_avg["running_mean"] - 4.0) < 1e-9 and abs(_avg["stream_tok_s"] - 50.0) < 1e-9,
   f"running_mean {_avg['running_mean']} stream (gauge-divided) {_avg['stream_tok_s']}")
# Two per-stream means live in the payload and only one of them is right. `stream_tok_s(_live)` divides the summed
# rate by the RUNNING gauge, which counts a request sitting in the middle of a chunked prefill as a producer; the
# 1,284 s step census (notes/context-256k.md: 5.9% of records carry a prefill chunk, 47.6% of wall seconds hold no
# request at all) is what makes that wrong. `decode_stream_tok_s` divides by STREAM-SECONDS, which only a request
# that actually got a token in a step accrues. Same payload, 33.3 (200 tok/s over a 6-request gauge) against 100.
ck("the running-gauge mean and the stream-seconds mean are different numbers, and the second is the one with a "
   "checked multiplier",
   abs(_pt["stream_tok_s_live"] - 200.0 / 6) < 1e-9 and abs(_pt["decode_stream_tok_s"] - 100.0) < 1e-9,
   f"gauge {_pt['stream_tok_s_live']} stream-seconds {_pt['decode_stream_tok_s']}")
ck("span latencies are delta(sum)/delta(count) of the histogram families",
   abs(_avg["itl_ms"] - 20.0) < 1e-9 and abs(_avg["ttft_ms"] - 20800.0) < 1e-9
   and abs(_avg["queue_ms"] - 800.0) < 1e-9 and abs(_avg["prompt_tokens_mean"] - 140000.0) < 1e-6
   and abs(_avg["accepted_per_draft"] - 1.0) < 1e-9 and abs(_avg["tokens_per_step"] - 2.0) < 1e-9,
   str(_avg)[:240])
ck("a span can answer in COUNTS as well as rates, and per record as well as per second -- the decode headline "
   "row shows these because a count cannot be misread as an average",
   abs(_avg["generation_tokens"] - 12800.0) < 1e-6 and abs(_avg["prompt_tokens"] - 448000.0) < 1e-3
   and abs(_avg["records"] - 3200.0) < 1e-6 and abs(_avg["gen_per_step"] - 4.0) < 1e-9
   and abs(_avg["drafts_per_step"] - 2.0) < 1e-9, str(_avg)[:300])
ck("and the pool's mean over the span comes from the same gauge the sparkline draws -- a MEAN over its series "
   "(two ranks 40% full is a 40% pool, not an 80% one)",
   abs(_avg["kv_used_pct_mean"] - 40.0) < 1e-9 and abs(_avg["requests_per_min"] - 3.0) < 1e-9, str(_avg)[:240])
ck("every field the span is asked to report is fed by a name the ring actually stores",
   all(_avg.get(k) is not None for k in
       ("generation_tok_s", "prompt_tok_s", "prefill_stream_tok_s", "decode_stream_tok_s", "stream_tok_s",
        "requests_per_min", "itl_ms", "tpot_ms", "stream_tok_s_hist", "ttft_ms", "queue_ms", "e2e_ms",
        "prefill_ms", "decode_ms", "prompt_tokens_mean", "generation_tokens_mean", "tokens_per_step",
        "accept_pct", "accepted_per_draft", "running_mean", "waiting_mean", "kv_used_pct_mean",
        "generation_tokens", "prompt_tokens", "records", "gen_per_step", "drafts_per_step", "decode_time_s",
        "decode_streams", "streams_per_record", "decode_time_req_s", "prefill_streams", "prompt_read_tokens",
        "prefill_stream_tok_s_credited", "prefix_hit_pct", "busy_s", "busy_frac", "streams_while_busy")),
   str({k: _avg.get(k) for k in _avg if _avg.get(k) is None})[:220])
# How many prefills are in flight, as its own field: prefill_tok_s and prompt_tok_s agreed to 4% on this launch
# because long prefills serialize, and a reader cannot tell that coincidence from a law without the factor.
ck("the prefill span reports its own stream factor (1.0 prefill-second a second = prefills serialize here)",
   abs(_avg["prefill_streams"] - 1.0) < 1e-9, str(_avg["prefill_streams"]))

# The fan-out has two causes and a span cannot tell them apart by itself: seconds with nothing in flight, and
# seconds with several streams sharing the step. This matters because of where readers compare the card to: vLLM
# writes its stat line at DEBUG level when the engine is idle (v1/metrics/loggers.py, `log_fn = logger.debug if
# self.engine_is_idle`), so the lines an operator tails are an unweighted mean over the BUSY 10 s intervals.
# Measured 2026-11-04 over one 903 s span: the log printed 420 s of it, those printed lines average 42.4 tok/s,
# and the same tokens over all 903 s -- the card's summed figure, which is upstream's own basis -- is 19.7. 2.15x
# apart, and the missing factor is this field. (The 42.4 figure is the mean of the PRINTED intervals, which is what
# a human reading the log believes; it is not a throughput and the card must not be compared with it.)
_allbusy = W.trailing(_snaps, _cur(124.0), 124.0)["1m"]
ck("a span with work in every sample is busy for all of it, and the fan-out is then all streams",
   abs(_allbusy["busy_frac"] - 1.0) < 1e-9 and abs(_allbusy["busy_s"] - _allbusy["span_s"]) < 1e-6
   and abs(_allbusy["streams_while_busy"] - _allbusy["decode_streams"]) < 1e-9,
   f"busy {_allbusy['busy_frac']} of {_allbusy['span_s']} s, streams_while_busy {_allbusy['streams_while_busy']}")
# Traffic that STOPS mid-span is the case a gauge read at instants gets wrong: a 5 s instant can fall in a gap and
# call a worked second idle. The engine's own RECORD counter cannot: a step ran in a gap exactly when that counter
# moved across it, so this fixture freezes every counter the moment the last request leaves (60 s of work, then 40
# s of nothing inside a 64 s span).
_cold = [W.avg_sample(_cur(min(float(t), 90.0), 6 if t <= 90 else 0), float(t)) for t in range(60, 125, 5)]
_c = W.trailing(_cold, _cur(90.0), 124.0)["1m"]
ck("traffic that stops mid-span halves the duty while the streams that WERE running keep their count",
   0.45 < _c["busy_frac"] < 0.68 and _c["busy_frac"] < _allbusy["busy_frac"] - 0.3
   and abs(_c["busy_frac"] * _c["streams_while_busy"] - _c["decode_streams"]) < 1e-9
   and 1.4 < _c["streams_while_busy"] <= 2.0,
   f"busy_frac {_c['busy_frac']} x streams_while_busy {_c['streams_while_busy']} = decode_streams {_c['decode_streams']}")
_nobody = [W.avg_sample(_cur(60.0, 0), float(t)) for t in range(60, 125, 5)]
_nb = W.trailing(_nobody, _cur(60.0), 124.0)["1m"]
ck("a span with nothing in flight has no streams-while-busy -- 0/0 is not a measurement of concurrency",
   _nb["busy_frac"] == 0.0 and _nb["busy_s"] == 0.0 and _nb["streams_while_busy"] is None, str(_nb)[:200])

_bad = _cur(124.0); _bad["generation_tokens_total"] = [10.0, 10.0, 1]      # the engine restarted inside the span
_r = W.trailing(_snaps, _bad, 124.0)["1m"]
ck("a counter that went DOWN is reported as a restart, not as a large negative rate",
   _r["reset"] and _r["generation_tok_s"] is None and _r["decode_stream_tok_s"] is None
   # ...and the duty goes with them: the gauge samples in that span straddle two processes, so a busy share of it
   # would be a share of nothing.
   and _r["busy_s"] is None and _r["busy_frac"] is None
   and _r["accept_pct"] is None, str(_r)[:200])
# The families the page never SHOWED are where a negative used to leak out: a restart that leaves the generated
# token counter ahead but the request count behind produced a `requests_per_min` of -8.4 and means built on a
# negative observation count.
_rn2 = _cur(124.0)
_rn2["e2e_request_latency_seconds_count"] = [0.0, 0.0, 1]
_r2 = W.trailing(_snaps, _rn2, 124.0)["1m"]
ck("a request-count decrease is a restart too: no negative requests_per_min, no negative means",
   _r2["reset"] and _r2["requests_per_min"] is None and _r2["ttft_ms"] is None, str(_r2)[:200])
_rn3 = _cur(124.0)
_rn3["request_prefill_time_seconds_count"] = [0.0, 0.0, 1]
_rn3["request_prefill_time_seconds_sum"] = [-40.0, -40.0, 1]
_r3 = W.trailing(_snaps, _rn3, 124.0)["1m"]
ck("a negative OBSERVATION count never divides (a negative latency in ms is not a measurement)",
   _r3["prefill_ms"] is None, str(_r3["prefill_ms"]))

_tiny = [W.avg_sample(_cur(t), float(t)) for t in (120, 122, 124)]
_t = W.trailing(_tiny, _cur(124.0), 124.0)
ck("a ring younger than the span says what it averaged instead of lending the span its name",
   _t["1h"]["span_s"] < 20 and _t["1h"]["generation_tok_s"] is None
   and _t["15m"]["span_s"] == _t["1m"]["span_s"], str(_t["1h"])[:160])

_mid = [W.avg_sample(_cur(t), float(t)) for t in range(40, 125, 5)]
_m = W.trailing(_mid, _cur(124.0), 124.0)
ck("duty is a share and never reads above 100% (the first sample in a span is charged the nominal ring spacing)",
   all(0.0 <= x["busy_frac"] <= 1.0 for x in _m.values() if "busy_frac" in x)
   and all(0.0 <= x["busy_frac"] <= 1.0 for x in W.trailing(_snaps, _cur(124.0), 124.0).values()
       if "busy_frac" in x),
   str({k: v.get("busy_frac") for k, v in _m.items()})[:200])
ck("and the same page at the same moment can have a real 1 m and a still-labelled 15 m",
   abs(_m["1m"]["span_s"] - 64.0) < 1e-6 and _m["15m"]["generation_tok_s"] is not None
   and _m["15m"]["span_s"] < 900 and _m["1h"]["span_s"] < 90,
   f"1m {_m['1m']['span_s']} 15m {_m['15m']['span_s']} 1h {_m['1h']['span_s']}")

_partial = {k: v for k, v in _cur(60.0).items() if not k.startswith("inter_token_latency")}
_p = W.trailing([W.avg_sample(_partial, 60.0)], _cur(124.0), 124.0)["1m"]
ck("a family the base snapshot does not have is a dash, not a division by the whole cumulative counter",
   _p["itl_ms"] is None and abs(_p["generation_tok_s"] - 200.0) < 1e-9,
   f"itl {_p['itl_ms']} gen {_p['generation_tok_s']}")
ck("the payload carries all three spans so the page can label what it has and wait for the rest",
   sorted(s.get("avg", {})) == ["15m", "1h", "1m"], str(sorted(s.get("avg", {}))))

# --- the hour-long waveforms -----------------------------------------------------------------------
# A point every 15 s, each holding the rate OVER that interval. Sampling a 1 s window once every 15 s would draw a
# heartbeat and miss the work between the beats -- which is the same mistake the trailing averages exist to fix.
class _Slow:
    slowhist, hist = deque(maxlen=W.SLOW_KEEP), []
    slow_point = W.Hub.slow_point

_sh = _Slow()
_p1 = _sh.slow_point(_cur(200.0), 1_000_000, 200.0)
ck("the first point has no rate to report (there is no interval yet)",
   _p1["gen_tok_s"] is None and _p1["running"] == 6.0 and _p1["c"]["gen"] == 40000.0, str(_p1)[:160])
_sh.slowhist.append(_p1)
_sh.hist = [{"at": 188.0, "running": 4.0}, {"at": 199.0, "running": 8.0}]      # 4 and 8 running in the interval
_p2 = _sh.slow_point(_cur(215.0), 1_000_000, 215.0)
ck("a point's rate is the interval's delta, not a sample of one poll",
   abs(_p2["gen_tok_s"] - 200.0) < 1e-9 and abs(_p2["prompt_tok_s"] - 7000.0) < 1e-6, str(_p2)[:200])
ck("and its per-stream rate divides by the mean running ACROSS the interval (4 and 8 running -> 6)",
   abs(_p2["running"] - 6.0) < 1e-9 and abs(_p2["stream_tok_s"] - 200.0 / 6.0) < 1e-9,
   f"running {_p2['running']} stream {_p2['stream_tok_s']}")
ck("the KV-growth series is the same interval difference of the gauge",
   abs(_p2["kv_tok_s"] - 0.0) < 1e-6 and abs(_p2["kv_used_pct"] - 40.0) < 1e-9, str(_p2)[:200])
ck("the per-record series is a ratio of two deltas (3,000 generated over 750 records), not a rate",
   abs(_p2["gen_per_step"] - 4.0) < 1e-9 and _p2["c"]["iter"] == 10750.0, str(_p2)[:220])
_sh.slowhist.clear()
_sh.slowhist.append({"at": 300.0, "gen_tok_s": 1.0, "prompt_tok_s": 1.0, "kv_tok_s": 1.0, "kv_used_pct": 1.0,
                     "running": 1.0, "c": {"gen": 9e9, "prompt": 9e9, "kv": 9e9}})   # a counter ahead of now
_back = _sh.slow_point(_cur(315.0), 1_000_000, 315.0)
ck("counters that went backwards (an engine restart inside the interval) read None, not a negative rate",
   _back["gen_tok_s"] is None and _back["stream_tok_s"] is None and _back["prompt_tok_s"] is None,
   str(_back)[:200])
ck("but the KV-growth series is not guarded that way: a negative there is the pool draining, which is its use",
   _back["kv_tok_s"] is not None and _back["kv_tok_s"] < 0, str(_back["kv_tok_s"]))
ck("a slow point taken before the record counter existed reports no ratio rather than dividing by nothing",
   _back["gen_per_step"] is None, str(_back)[:160])
ck("the payload carries the slow ring and says how far apart its points are, capped like every other ring",
   len(s.get("history_slow", [])) <= W.SLOW_KEEP and s.get("slow_step_s") == W.SLOW_STEP,
   f"{len(s.get('history_slow', []))} pts, step {s.get('slow_step_s')}")

# --- the layout cannot move when a number changes width -----------------------------------------
# Every number line in the rate and trend rows is a SLOT: one line, ellipsized, full text in the title. The
# reason is arithmetic: these lines carry numbers whose width changes every poll ("2.0" then "8,481" then
# "16.2k"), a line that re-wraps changes its card's height, the card's height changes the grid row, and the row
# moves everything below it. The checks below keep the mechanism honest; tests/render-monitor.mjs enforces the
# character budget on what the live page actually renders.
_wh = open(os.path.join(ROOT, "serve/web/monitor.html")).read()
_wc = open(os.path.join(ROOT, "serve/web/web.css")).read()
_mcss = open(os.path.join(ROOT, "serve/web/monitor.css")).read()
# The CPU-sidecar row went 4-up (two cards, a quarter of the row empty -- which reads as two serves missing rather
# than as a box that runs two) to auto-fit (two 661 px tracks at a 1400 px viewport, about two thirds of each one
# holding nothing) to ONE LINE PER SIDECAR on 2026-12-03: one column, each card laid out as a baseline flex row.
# Pinned in source because a rendered page shows the lines and nothing else says WHY (and because the auto-fit
# this replaced was itself a fix pinned here).
ck("the sidecar row is one line per sidecar: one column, each card a baseline flex row",
   "section.sidecars{grid-template-columns:minmax(0,1fr)" in _mcss
   and "section.sidecars .card{display:flex;align-items:baseline" in _mcss, str(
       [l for l in _mcss.splitlines() if "section.sidecars{" in l][:2]))
_side_html = re.search(r'<section class="grid[^"]*sidecars[^"]*"[^>]*>(.*?)</section>', _wh, re.S)
ck("and the row's card count is the number of sidecars the page builds cards for",
   _side_html is not None and _side_html.group(1).count('<div class="card"') == 2
   and len(re.findall(r'"(embed|rerank)-card"', _wh)) >= 2,
   str(_side_html.group(1).count('<div class="card"') if _side_html else None))
# The line's parts are separated by a middle dot printed in CSS, not by slot--lead's border-top: that border is
# the idiom for the FIRST line under a card's headline, and a one-line row has no first line under anything.
# Pinned because slot--lead creeping back onto a line's first slot would draw a rule through the middle of it.
ck("the sidecar line separates its parts with a middle dot, not with slot--lead's border-top",
   _side_html is not None and "slot--lead" not in _side_html.group(1)
   and "section.sidecars .slot::before{content:" in _mcss,
   str([x for x in _mcss.splitlines() if "section.sidecars .slot::before" in x][:1]))
# The hole rule, stated once for the whole page: a fixed 4-up section holding two cards leaves half a row empty,
# and on this page an empty cell reads as a serve missing rather than as a row that does not divide by four. Two
# honest shapes for a short row: tracks sized by the row's CONTENTS (auto-fit) or ONE LINE PER ITEM (a single
# column, which is what the sidecar row chose on 2026-12-03). Pinned as a rule because every future row is a
# chance to put a hole back -- the gate row and the sidecar row both did.
_holes = []
for _m in re.finditer(r'<section class="grid grid--4([^"]*)"[^>]*>(.*?)</section>', _wh, re.S):
    _cls, _body = _m.group(1).split(), _m.group(2)
    _n = len(re.findall(r'<div class="card"', _body))
    if _n and _n % 4:
        _decls = [(_mcss.split(f"section.{c}{{", 1)[1] if f"section.{c}{{" in _mcss
                  else _mcss.split(f".{c}{{", 1)[1]).split("}")[0]
                  for c in _cls if f"section.{c}{{" in _mcss or f".{c}{{" in _mcss]
        _sized = any("auto-fit" in d or "grid-template-columns:minmax(0,1fr)" in d for d in _decls)
        if not _sized:
            _holes.append((" ".join(_cls) or "(no class)", _n))
ck("no fixed 4-up row is left with empty cells: a short row is sized by its contents in CSS",
   not _holes, str(_holes))
# The four screens (2026-11-15, at the operator's request): Now / Recent / Requests / Hardware. Each section
# carries its screen as a class, and a band names the screen in the markup, so the plan is readable in the file
# and checkable here rather than being an order that only exists until someone inserts a row.
_bands = re.findall(r'<div class="band" id="band-([a-z]+)">', _wh)
ck("the page is divided into four named screens, in order: now, recent, requests, hardware",
   _bands == ["now", "recent", "requests", "hardware"], str(_bands))
_scr = re.findall(r'<section class="[^"]*\bscr-([a-z]+)\b', _wh)
ck("and every section belongs to one of them -- an unclassified row is a row that will drift",
   all(x in ("now", "recent", "requests", "hardware") for x in _scr)
   and _scr == [x for x in _scr if x == "now"] + [x for x in _scr if x == "recent"]
   + [x for x in _scr if x == "requests"] + [x for x in _scr if x == "hardware"] and len(_scr) >= 8, str(_scr))
# The operator's ask, verbatim: "the hardware error information, below, after the cards". So the hardware screen
# reads cards -> what the driver faulted on, and nothing else is on it: the CPU sidecars moved up to the end of
# the first screen on 2026-11-16 ("is the embedder answering, how fast" is a now question, asked in the same
# breath as the four rates), which left the alarm row as the tail of Hardware rather than the third of four.
ck("the hardware screen carries the fault information BELOW the cards it describes, and nothing else is on it",
   _scr[-2:] == ["hardware", "hardware"]
   and _wh.index('id="gpus"') < _wh.index('id="watchdog"')
   and _wh.index('id="death-line"') > _wh.index('id="gpus"')
   and _wh.index('id="sidecars"') < _wh.index('id="band-hardware"'), str(_scr))
# ...and the CPU serves sit as the SECOND row of the first screen: under the engine's own counters, above the
# four rates (asked 2026-11-16, one minute after they left the fourth screen -- they are read with the vitals, not
# with the inference throughput). Row 1 and row 3 are pinned too, so "second" means second: they are not promoted
# into the four headline rate cards, and they do not slide back below the rates.
ck("the CPU sidecar row is the SECOND row of the first screen -- under the engine counters, above the rates",
   _scr[:3] == ["now", "now", "now"]
   and _wh.index('class="grid grid--4 engine scr-now"') < _wh.index('id="sidecars"')
   < _wh.index('class="grid grid--4 grid--rates scr-now"'), str(_scr[:4]))
# What did NOT move down: one state read stays beside the rates, on the first screen. Measured, not preferred --
# on 2026-11-15 the four headline rates kept printing plausible numbers for 26 minutes while /health was silent
# and three ranks held ~29 GiB each.
# Exactly two state reads stay on the first screen, both in the rates' own window bar: is the engine answering,
# and is the door holding. Both are asked in the same second as "is it fast"; both have a whole row of history
# further down the page, and neither needs one up here.
ck("the first screen carries two one-line states -- the engine's and the door's -- in the rates' own window bar",
   _wh.index('id="live-state"') < _wh.index('id="band-recent"')
   and _wh.index('id="door-state"') < _wh.index('id="band-recent"')
   and "paintLiveState(s)" in _mjs2 and 'text("live-word"' in _mjs2 and 'box.title =' in _mjs2
   and 'text("door-word"' in _mjs2,
   str([l.strip() for l in _wh.splitlines() if 'class="live"' in l]))
ck("the gate's ROW (15-minute history, counters, pool in tokens) is on the Recent screen: a window is not a "
   "first-screen fact, and the two rows the rates need are",
   _wh.index('id="gate"') > _wh.index('id="band-recent"')
   and 'grid--4 gate scr-recent' in _wh and 'grid grid--4 grid--rates scr-now' in _wh,
   str(_wh.index('id="gate"')))
ck("and a port with no gateway (--proxy-less engine page) hides the door strip instead of inventing a state",
   'const box = $("door-state");' in _mjs2 and "if (box) box.hidden = true;" in _mjs2, "no /api/gate, no strip")
ck("and the row it comes from is on the hardware screen, so the two cannot disagree about who is describing what",
   _wh.index('id="live-state"') < _wh.index('id="watchdog"'), "strip first, alarm row later")
ck("the serve-down banner is above the first screen, not inside the request list at the bottom (on 2026-11-03 the "
   "sentence 'the serve is not answering, here is the command to bring it back' was three screens down)",
   _wh.index('id="down-line"') < _wh.index('id="band-now"'), str(_wh.index('id="down-line"')))
# An id that appears twice is a bug getElementById never reports: the second element is unreachable. The page
# carried two id="down-line" for exactly that long -- the banner was written into the first and the second stayed
# an empty div forever.
_ids = re.findall(r'\bid="([^"]+)"', re.sub(r"<!--.*?-->", "", _wh, flags=re.S))   # ids named in prose are not ids
_dups = sorted({i for i in _ids if _ids.count(i) > 1})
ck("no id appears twice in the markup (getElementById answers the first, so a duplicate is an unreachable element, "
   "not a second one)", not _dups, str(_dups))
ck("the serve's identity sits beside the request list it describes, not on the first screen",
   _wh.index('id="model-state"') > _wh.index('id="band-requests"')
   and _wh.count('id="model-state"') == 1 and "panel-model" in _wh, str(_wh.index('id="model-state"')))
# Context size moved on 2026-11-18 to OPEN the Recent screen. It used to sit at the bottom of the Requests screen,
# under the waveforms and above a 100-row list, and the complaint about it was the right one: the card answers
# "what came in and how much of it had to be computed", which is the question the Recent band exists to answer, and
# its numbers were being read as small print under chip rows. It still prints the same honest quantities; what
# changed is that p50 / p90 / max / cache-share are now numerals and the worst context in view is drawn against the
# window the ENGINE reports.
ck("the context-size card opens the Recent screen, above the trends it belongs with",
   _wh.index('id="band-recent"') < _wh.index('id="lengths"') < _wh.index('id="band-requests"')
   and "scr-recent" in _wh.split('id="lengths"')[0].rsplit("<section", 1)[-1],
   str(_wh.index('id="lengths"')))
ck("the headline is four numerals and the window bar, and the page paints them from the payload's own fields",
   all(f'id="{i}"' in _wh for i in ("len-p50", "len-p90", "len-max", "len-cache", "len-window",
                                    "len-window-fill", "len-window-step"))
   and all(f'text("{i}"' in _mjs2 for i in ("len-p50", "len-p90", "len-max", "len-cache"))
   and 'len-window-fill' in _mjs2 and 'lenTick(' in _mjs2)
ck("it prints prompt sent AND uncached, with the two sharing their bands -- prompt_tokens is traffic and the "
   "difference is what the engine had to compute (same 186,739-token context: 26.3 s cold, 0.69 s warm)",
   'id="len-bars-p"' in _wh and 'id="len-bars-u"' in _wh and 'lenBars("len-bars-p"' in _mjs2
   and 'lenBars("len-bars-u"' in _mjs2 and len(_wh.split('id="len-bars-p"')) == 2)
ck("the two histograms are drawn on ONE scale, so a full bar means the same number of rows in each card -- each "
   "one scaling to its own maximum made two full-width bars mean different things a few pixels apart, and the "
   "comparison between the cards is the whole point of printing them together",
   "const scale = Math.max(1, ...(p.bands || []), ...(u.bands || []))" in _mjs2
   and 'lenBars("len-bars-p", bands, p.bands || [], p.band_tok || [], scale' in _mjs2
   and 'lenBars("len-bars-u", bands, u.bands || [], u.band_tok || [], scale' in _mjs2,
   "one scale, passed to both cards")
ck("every band row carries its rows, its share, its tokens and the tokens' share, and the axis labels line up "
   "because the axis and the rows share one grid template",
   'data-mass="' in _mjs2 and 'class="track"' in _mjs2 and _wh.count('<div class="len-axis">') == 2
   and _mcss.count("--len-grid:") == 1
   and re.search(r"\.len-axis,\.len-bar\{[^}]*grid-template-columns:var\(--len-grid\)", _mcss) is not None
   and re.search(r"display:\s*contents\s*;", _mcss) is None,
   "one template, read by both the axis and the rows; display:contents would drop the row's tooltip")
ck("a payload that publishes no per-band tokens gets em-dashes, not zeros: 'this band holds 0 tokens' and 'this "
   "sidecar does not say' are different claims, and the merged page on an engine older than the field is the case",
   "const hasMass = Array.isArray(mass)" in _mjs2 and 'data-mass="${tok === null ? \"none\" : tok}"' in _mjs2
   and 'if (!isnum(n) || !n) return "\\u2014"' in _mjs2, "none, not zero")
ck("the token column is compact (5.6M, not 5,642,819) and says so where the exact numbers live -- the total line "
   "above the card and the tooltip keep the exact values",
   "function lenTok(n)" in _mjs2 and "M`" in _mjs2 and 'fmt(n / 1e6, 1)' in _mjs2, "compact on purpose")
ck("and the card says in words what the reader has to know to use the bars: one scale, what amber means, and that "
   "the right-hand pair is tokens not rows",
   'text("len-scale"' in _mjs2 and 'id="len-scale"' in _wh and "cannot hide inside a single step" in _mjs2,
   "the scale claim is printed, not implied")
ck("a sidecar with no lengths block hides the card rather than printing zeros into it",
   'if (!L || !L.rows) {\n    sec.hidden = true;' in _mjs2, "hidden, not zeroed")
ck("the cold-token total, the rate it was measured at and the seconds it cost are three separate facts, so the "
   "estimate cannot be read as a measurement of latency anyone felt",
   all(f'id="{i}"' in _wh for i in ("len-read", "len-rate", "len-cost"))
   and 'L.rate_tok_s ? `${fmt(L.rate_tok_s)} tok/s`' in _mjs2 and "not measurable here" in _mjs2)
ck("and the cost row is sized by its contents, so three facts on it do not leave a hole in a fixed grid",
   ".len-cost{display:grid;grid-template-columns:repeat(auto-fit,minmax(" in _mcss,
   "auto-fit on .len-cost")
ck("the recent screen carries a recent-set fact about the list (how many retained rows did not finish), and the "
   "active streams are not folded into it",
   'id="err-count"' in _wh and 'qualText("err-count"' in _mjs2 and '!active(r)' in _mjs2, "err-count")
_slot_html = {m.group(2) for m in re.finditer(r'class="([^"]*)"[^>]*?\bid="([^"]+)"', _wh)
              if "slot" in m.group(1).split()}
_slot_js = set(re.findall(r'slot\("([^"]+)"', _mjs2)) | {
    x for pair in re.findall(r'trend\("[^"]+", "([^"]+)", "([^"]+)"', _mjs2) for x in pair}
# text() counts as writing a slot: the engine row's four slot lines (waiting, prompt-toks, step-size, drafts,
# per-draft) were marked up as .small WITHOUT the slot class, so the row had three fixed lines and two that could
# wrap -- and at 1100px "Generation" came out two lines tall. Making them .slot is what makes the page's own rule
# ("a slot is a fixed line that never wraps: it ellipsizes") true for every card in a 4-up row; these lines were
# always written, just by text() rather than slot().
# The sidecar cards are filled from a literal table of ids rather than from top-level slot("id") calls, because
# one row of the table is one card and the payload entries arrive in order. The table is still literal text in
# the JS, so this check keeps its teeth: a slot in the markup that no table row names is still "never written".
_tab = re.search(r"const SIDECAR_CARDS = \[(.*?)\];", _mjs2, re.S)
if _tab:
    # only the slot ids from the table: the row also names its card, dot and value, which are not slots
    _slot_js |= {x for x in re.findall(r'"([a-z0-9-]+)"', _tab.group(1)) if x in _slot_html}
ck("every slot the page writes is declared in the markup (an undeclared one silently stops rendering)",
   _slot_js <= _slot_html, f"missing from HTML: {sorted(_slot_js - _slot_html)}")
# text() counts as writing a slot too. The engine row's four slot lines (waiting, prompt-toks, step-size, drafts,
# per-draft) were marked up as .small WITHOUT the slot class, so that row had three fixed lines and two that could
# wrap -- and at 1100px "Generation" came out two lines tall, breaking the ladder of the whole row. Marking them
# .slot makes the page's own rule ("a slot is a fixed line that never wraps: it ellipsizes") true for every card in
# a 4-up row; they were always written, just by text() rather than slot(). The declared-in-markup check above stays
# narrow on purpose: a text() target is usually a value, not a slot.
_slot_written = _slot_js | set(re.findall(r'text\("([^"]+)"', _mjs2))
ck("and every slot in the markup is written (a stale one shows a dash forever)",
   _slot_html <= _slot_written, f"never written: {sorted(_slot_html - _slot_written)}")
ck("a slot is one line: nowrap, ellipsis, tabular digits",
   ".slot{" in _wc and all(x in _wc.split(".slot{")[1][:260]
                           for x in ("white-space:nowrap", "text-overflow:ellipsis",
                                     "font-variant-numeric:tabular-nums")),
   _wc.split(".slot{")[1][:180] if ".slot{" in _wc else "no .slot rule in web.css")
# Every Copy button on the About page: the markup declares the button, the JS hands it the string. A button whose
# wiring is built from a template literal is a button the checker cannot see, so the wiring is written one line
# per target and this check is the reason it stays that way. (A dead Copy button is invisible on screen: the
# click does nothing and no error appears.)
_ab = open(os.path.join(ROOT, "serve/web/about.html")).read()
_ajs = open(os.path.join(ROOT, "serve/web/about.js")).read()
_ct = set(re.findall(r'data-copy-target="([a-z0-9-]+)"', _ab))
_cw = set(re.findall(r'\[data-copy-target=([a-z0-9-]+)\].{0,6}?\.dataset\.copy', _ajs, re.S))
ck("every Copy button in the About markup has its payload wired, and nothing is wired to a button not in the markup",
   _ct == _cw and _ct, f"markup: {sorted(_ct)}; wired: {sorted(_cw)}")
# Size and colour of a Copy button come from one shared rule (.st-btn--copy in web.css); position comes from the
# page. A button that forgets the class silently inherits the chunky 38px default, and the inconsistency is only
# obvious when someone puts two of them side by side -- so it is pinned here instead.
_btn = re.findall(r'<button class="([^"]*)"[^>]*data-copy-target', abhtml)
ck("every Copy button on the About page carries the class its styling hangs on",
   _btn and all("st-btn--copy" in c for c in _btn), sorted(set(_btn))[:4])
# One column per model family, one row per config field. The alignment is the point of the card, so the shape is
# counted here: every field row must carry a cell for each of the three families, named in markup (data-f = row,
# data-ep = column). Hiding a family this port does not answer is then a CSS class over cells that already exist,
# not JS rebuilding the grid at render time.
_rows = {}
for _f, _e in re.findall(r'data-f="([a-z]+)" data-ep="([a-z]+)"', abhtml):
    _rows.setdefault(_f, set()).add(_e)
ck("the Connect card is a field x family grid: three families on every field row, declared in markup",
   len(_rows) >= 5 and all(v == {"chat", "embed", "rerank"} for v in _rows.values()),
   {k: sorted(v) for k, v in _rows.items()})
ck("the Connect card names each family's endpoint path in the markup",
   all(p in abhtml for p in ("POST /v1/chat/completions", "POST /v1/embeddings", "POST /v1/rerank")), [])
ck("the rate row is three slots per card and the trend row two, so the two rows are the same shape",
   len(re.findall(r'id="note-[a-z]+"', _wh)) == 4 and len(re.findall(r'id="spans-[a-z]+"', _wh)) == 4
   and len(re.findall(r'id="poll-[a-z]+"', _wh)) == 4
   and len(re.findall(r'id="(perstep|gen|prefill|running)-note[12]"', _wh)) == 8,
   f"{len(re.findall(chr(34) + 'id=' + chr(34) + 'note-', _wh))} note slots")
_cjs2 = open(os.path.join(ROOT, "serve/web/common.js")).read()
ck("numbers in those slots are printed as DIGITS (dnum): grouped by thousands, no kilo or mega anywhere",
   "const dnum = " in _cjs2 and "knum" not in _cjs2 and _mjs2.count("dnum(") >= 12 and "knum(" not in _mjs2
   and "1e6)" not in _cjs2.split("const pct")[0] and "10000 ?" not in _cjs2,
   f"{_mjs2.count('dnum(')} uses in monitor.js; a k/M branch in common.js would put 16.2k back")
ck("an integer prints as an integer, so a measured 0 is 0 and two streams are 2 (not 0.0 and 2.0)",
   "Number.isInteger(n) ? fmt(n)" in _cjs2)
ck("the width discipline moved from the formatter into the copy, and the harness measures the copy: no slot may "
   "abbreviate, and no slot may print a bare signed number",
   '/\\d(?:[.,]\\d+)?[kM]\\b/' in open(os.path.join(ROOT, "tests/render-monitor.mjs")).read()
   and 'shows a bare signed number' in open(os.path.join(ROOT, "tests/render-monitor.mjs")).read())
ck("the pool-draining case is named in words instead of a signed rate under a prefill label",
   'now draining ${dnum(-last, d)}' in monjs and 'const drain = last < 0 && !keep(last)' in monjs)
ck("a unit on a spans line belongs to each number, so a span that has reset does not inherit one",
   'spanAll("kv_used_pct_mean", ["1m"], "%")' in monjs and "${dnum(v)}${unit}" in monjs
   and ") %`" not in monjs)
ck("whether the prefix cache is ON is stated, from the engine's own config -- not left to the reader to infer "
   "from a clause that may or may not appear",
   'const pcState = String(((s.config || {}).enable_prefix_caching ?? "")).toLowerCase()' in monjs
   and 'const pcOff = pcState === "false" || pcState === "0"' in monjs
   and "` cache off`" not in monjs and "cache off" in monjs
   and "This launch runs with the prefix cache OFF" in monjs
   and '["Prefix caching", cachestate(c)]' in (WEB / "about.js").read_text())
# yes/no could not tell "off" from "on, and structurally unable to hit": a hit needs a whole block, which this build
# publishes as hash_block_size=None -> the physical block size. So the row states the granularity, and the labels the
# granularity comes from have to be in the list the reader pulls out of vLLM's cache_config_info.
_ab = (WEB / "about.js").read_text()
ck("the cache row says where a hit can land, and reads it from the engine's labels",
   "a hit lands on a" in _ab and "hash_block_size" in _ab and "enable_mamba_shared_prefix_checkpoint" in _ab
   and "toLowerCase() !== \"true\"" in _ab, [l.strip() for l in _ab.splitlines() if "hit lands" in l])
ck("and the payload keeps the two labels that answer it, with the mamba_block_size trap labelled in the source",
   all(k in wsrc for k in ('"hash_block_size"', '"enable_mamba_shared_prefix_checkpoint"', "ordering artifact")),
   [k for k in ("hash_block_size", "enable_mamba_shared_prefix_checkpoint") if k not in wsrc])
ck("and the state is only claimed when the engine published it: an unknown config keeps the silence, not an "
   "invention",
   monjs.count("pcOff") == 3 and "pcState === \"unknown\"" not in monjs)
ck("a poll window with nothing credited says so in words, not as a bare duration like `poll 1s`",
   'nothing in ${Math.round((rate.window_s || 0) * 10) / 10}s' in monjs)
ck("and the old always-wraps note class is gone, so nothing outside the slot mechanism re-wraps",
   "small--avg" not in _wc and "small--avg" not in _wh)

# -- the socket and the key: what the pages promise, the server keeps ------------------------------------
# The audit of 2026-11-04: the sidecar listened on every interface while every URL it prints says
# 127.0.0.1, and both guards compared the key with ==. The socket address is checked on the live
# sidecar of this run, not on the source text: a promise the source makes and the socket breaks is
# exactly the bug being pinned.
ck("the sidecar binds the loopback every URL it prints promises; 0.0.0.0 stays an operator's choice",
   srv.server_address[0] == "127.0.0.1"
   and 'cfg.get("bind", "127.0.0.1")' in wsrc and "--bind" in wsrc and "R9K_WEB_BIND" in wsrc,
   str(srv.server_address))
ck("both guards compare the key in constant time: a plain == answers with the first differing byte",
   "hmac.compare_digest" in wsrc and 'got == self.hub.cfg["key"]' not in wsrc
   and "hmac.compare_digest" in (Path(ROOT) / "serve/plugin/r9700_webui/__init__.py").read_text())
ck("the card head escapes what it interpolates, like the file's own rule says (sysfs labels are not markup)",
   "slot ${esc(g.slot)}" in (_web / "common.js").read_text()
   and "esc(g.name || g.card)" in (_web / "common.js").read_text())

# ---------------------------------------------------------------------------- boot-time patch state (patches/)
# The box carries upstream fixes in a frozen venv, and a launch that started before a patch does not carry it.
# So the engine has to SAY what it holds, and something has to check that it says the truth.
PLG = (Path(ROOT) / "serve" / "plugin" / "r9700_webui" / "__init__.py").read_text()
sys.path.insert(0, str(Path(ROOT) / "serve" / "plugin"))
try:
    import r9700_webui as PL                                        # imports with no vLLM: the plugin's own shim
    booted, pairs = getattr(PL, "_R9700_MSG", ""), [(rel, mk) for rel, mk, _ in PL._PATCHES]
except Exception as e:                                              # noqa: BLE001
    booted, pairs = f"import failed: {type(e).__name__}", []
import importlib.util as _ilu                                       # noqa: E402
_sspec = _ilu.spec_from_file_location("r9700_setup_boot_check", str(Path(ROOT) / "setup.py"))
ST = _ilu.module_from_spec(_sspec)
_saved, sys.argv = sys.argv[:], sys.argv[:1]                        # setup.py parses argv at import
try:
    _sspec.loader.exec_module(ST)
finally:
    sys.argv = _saved
ck("the plugin announces at load which carried patches THIS process holds -- a clean soak has to be attributed "
   "to the engine's own words, not to a file's mtime (patches/README.md)",
   "venv patch state" in booted and hasattr(PL, "patch_text"), booted[:70])
ck("and the list it announces is setup.py's list, marker for marker: two copies of a fact are only safe if a "
   "test compares them", pairs == [(rel, mk) for _, rel, mk, _ in ST.VPATCHES], str(pairs))
ck("the marker is read from the package's own file instead of by importing worker modules into the API server, "
   "and a missing marker is reported rather than raised",
   "vllm.__file__" in PLG and "ABSENT" in PLG and "_PATCHES" in PLG)
ck("it goes out on fd 2 as well as through a logger, and the logger is bound on the SUCCESS arm -- the first "
   "version bound it only in the `except` arm, so the report printed nothing at all for an hour",
   "_os.write(2," in PLG and "_R9700_LOG.info(_R9700_MSG)" in PLG
   and sum(1 for ln in PLG.splitlines() if ln.strip().startswith("_R9700_LOG = ")) == 2)


# --------------------------------------------------------------------------------  the fleet routes
# /api/sidecars and /api/gate used to be answered by the door ONLY. Measured on this box: a Monitor opened on the
# webui port asked for both every tick, took a 404 from each (six in three polls), and hid the "CPU serves" band on
# the machine where those serves are running. So the sidecar answers them too -- and the read has to stay ONE
# implementation, shared with the door.
import http.server, importlib.util as _ilu
_gw_src = (Path(ROOT) / "serve" / "gateway.py").read_text(encoding="utf-8")
_fleet_spec = _ilu.spec_from_file_location("fleet_under_test", Path(ROOT) / "serve" / "lib" / "fleet.py")
FL = _ilu.module_from_spec(_fleet_spec)
_fleet_spec.loader.exec_module(FL)

ck("the entry grammar is one function, not a copy per port (name before the ://, bare urls numbered)",
   FL.state_pairs(["embed=http://127.0.0.1:1/x", "http://127.0.0.1:2/y", ""])
   == [("embed", "http://127.0.0.1:1/x"), ("sidecar2", "http://127.0.0.1:2/y")],
   FL.state_pairs(["embed=http://127.0.0.1:1/x", "http://127.0.0.1:2/y", ""]))
ck("a url carrying a query string still splits on the FIRST = before the ://",
   FL.state_pairs(["a=b=http://127.0.0.1:1/s?x=1"]) == [("a", "b=http://127.0.0.1:1/s?x=1")],
   FL.state_pairs(["a=b=http://127.0.0.1:1/s?x=1"]))


class _Watcher(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_a):
        pass

    def do_GET(self):
        body = ({"health": 200, "rates": {"rate": 12.0}, "serve": {"threads": 16}, "host": {"embed_rss_kb": 4096}}
                if self.path.endswith("/state.json") else {"closed": False, "config": {"policy": "observe"}})
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


_wsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Watcher)
threading.Thread(target=_wsrv.serve_forever, daemon=True).start()
_wp = _wsrv.server_address[1]
ck("a watcher that is down becomes an ENTRY in the blob, not an exception and not a missing card",
   json.loads(FL.fetch_states_sync([f"dead=http://127.0.0.1:1/nope"])).get("sidecars", [{}])[0].get("error"),
   "the row still renders, with the failure inside it")
_d = json.loads(FL.fetch_states_sync([f"embed=http://127.0.0.1:{_wp}/state.json",
                                      f"dead=http://127.0.0.1:1/nope"]))
ck("and one live watcher beside a dead one still reports its own numbers",
   len(_d["sidecars"]) == 2 and _d["sidecars"][0]["health"] == 200 and "error" in _d["sidecars"][1],
   [x.get("name") for x in _d["sidecars"]])
ck("mirror_url answers None for a door that is not there -- a port that does not run the gate does not invent one",
   FL.mirror_url(f"http://127.0.0.1:1/api/gate") is None, "None, not a synthesized gate")
_calls = []
_c = FL.SyncCache(0.05)
for _ in range(3):
    _b = _c.get(lambda: (_calls.append(1) or b"x"))
ck("the TTL cache collapses three polls into one fan-out (N tabs must not buy N watcher fetches)",
   len(_calls) == 1 and _b == b"x", f"{len(_calls)} refreshes")

W.FLEET_SPEC = [f"embed=http://127.0.0.1:{_wp}/state.json", "dead=http://127.0.0.1:1/nope"]
W.FLEET_CACHE = FL.SyncCache(0.0)
ck("the webui sidecar now answers /api/sidecars, naming each entry after the route it fronts",
   (lambda r: r is not None and len(r.get("sidecars") or []) == 2
    and r["sidecars"][0]["name"] == "embed" and "error" in r["sidecars"][1])(hub3.api("/api/sidecars")),
   "one route, one shape, whichever port answers")
W.GATE_URL = f"http://127.0.0.1:{_wp}/api/gate"
W.GATE_CACHE = FL.SyncCache(0.0)
ck("and /api/gate as a MIRROR of the door: the door's own bytes, not a gate modelled from the engine's metrics",
   (hub3.api("/api/gate") or {}).get("config", {}).get("policy") == "observe",
   "the payload the page already knows how to render")
W.FLEET_SPEC, W.GATE_URL = [], ""
ck("with no fleet configured the routes stay UNANSWERED: an empty list and no route look the same to a card and "
   "mean opposite things to an operator",
   hub3.api("/api/sidecars") is None and hub3.api("/api/gate") is None, "404, not []")

ck("the door uses the SAME read (two fan-outs of the watchers would be two claims about the CPU serves)",
   "fleet.state_pairs(SIDECAR_STATE)" in _gw_src and "fleet.Cache(SC_TTL)" in _gw_src
   and "urllib.request.urlopen(url, timeout=4)" not in _gw_src,
   [l for l in _gw_src.splitlines() if "fleet." in l][:4])
ck("the page stops hammering a route that does not exist: back off after an absent route, ask again in 30 s",
   "const ROUTE_BACKOFF = new Map()" in _mjs2 and "routeBackedOff(\"/api/sidecars\")" in _mjs2
   and "routeBackedOff(\"/api/gate\")" in _mjs2, "a 404 per tick is a console nobody reads")
ck("and a row that is missing says WHY, in the band above where it would have been",
   all(f'id="{i}"' in _wh for i in ("band-now-side", "band-recent-gate"))
   and 'note.textContent = "no sidecar row here' in _mjs2 and 'gnote.textContent = "no gate row here' in _mjs2,
   "hidden with no reason is indistinguishable from nothing to watch")

# ---- the Monitor's four-up idiom, measured in a browser (tests/measure-monitor.mjs) and pinned here ----
ck("the perception row is four cards, not one card stretched across the grid (measured tracks were [1336,0,0,0])",
   all(f'id="{i}"' in _wh for i in ("percept-speed-card", "percept-engine-card", "percept-rules-card"))
   and not re.search(r"section\.perception\{[^}]*grid-template-columns", _mcss),
   [l for l in _mcss.splitlines() if "section.perception" in l][:2])
ck("its four cards read only fields /api/status already carries (no new endpoint, no second aggregation)",
   all(f'text("{i}"' in _mjs2 or f'slot("{i}"' in _mjs2 for i in
       ("percept-rt", "percept-tasks", "percept-engines", "percept-vad", "percept-langs", "percept-fail")),
   "the ledger split is a layout of data the page already had")
# A class the JS emits and the stylesheet never defines is not a colour: the element keeps the base rule and the
# page quietly paints something nobody chose. This is not hypothetical -- `dot--warn` shipped for the ledger state
# with no rule anywhere, and the "amber" measured rgb(142,151,159): .dot's neutral grey. One check for every dot on
# both pages, from the emitted class names to the token behind them.
_dot_srcs = [_mjs2, _wh,
             open(os.path.join(ROOT, "serve/web/about.js")).read(),
             open(os.path.join(ROOT, "serve/web/about.html")).read()]
_dot_used = set()
for _src in _dot_srcs:
    _dot_used |= set(re.findall(r"dot--([a-z]+)", _src))
_webcss = open(os.path.join(ROOT, "serve/web/web.css")).read()
_dot_defined = set(re.findall(r"\.dot--([a-z]+)\{", _webcss + _mcss
                              + open(os.path.join(ROOT, "serve/web/about.css")).read()))
ck("every dot class the pages emit has a rule in the stylesheet (an undefined one is not a colour, it is the base "
   "dot someone never chose)",
   _dot_used <= _dot_defined, f"emitted but undefined: {sorted(_dot_used - _dot_defined)}")
ck("and the four ledger states map onto defined paint: off/danger, live/accent, warn/warn, idle gets NO modifier "
   "(the plain dot IS 'nothing to report')",
   'st === "off" ? " dot--off"' in _mjs2 and 'st === "warn" ? " dot--warn"' in _mjs2
   and '.dot--warn{background:var(--st-warn)' in _webcss,
   [l for l in _webcss.splitlines() if "dot--" in l][:5])

ck("the perception dot is the LEDGER's state (computed once in serve/lib/percept-stats.py), not a rule the page"
   " invents -- 'something failed 7 h ago' must not be the same red as 'the last run failed'",
   "const st = per.state ||" in _mjs2 and 'st === "off" ? " dot--off"' in _mjs2
   and 'st === "warn" ? " dot--warn"' in _mjs2 and 'st === "live" ? " dot--live"' in _mjs2
   and 'percept-dot").title = `ledger state:' in _mjs2,
   [l for l in _mjs2.splitlines() if "per.state" in l][:2])
ck("and a payload that predates `state` says so instead of asserting a state it never reported (the engine's own"
   " port imported the stats module hours before the change landed: same ledger, two import times)",
   "const stKnown = !!per.state" in _mjs2
   and "conservative reading: this payload reports no ledger state" in _mjs2, "fallback is labelled, not silent")
ck("the failure slot carries the recency the dot is based on, and names an unusable wall_s rather than summing it",
   "per.fail_newest_age_h" in _mjs2 and "per.wall_invalid_24h" in _mjs2
   and "dropped from every sum, named here" in _mjs2, "the number behind the colour is on screen")

ck("every card in the Now row carries a waveform, so the KV card's waveform no longer leaves three cards 62% empty",
   all(f'id="{i}"' in _wh for i in ("run-spark", "nowgen-spark", "spec-spark"))
   and all(f'spark($("{i}"' in _mjs2 for i in ("run-spark", "nowgen-spark", "spec-spark")),
   "series come from the same history ring; each anchored at 0")
ck("the Now row's slot lines are all .slot (the page's own rule: a fixed line that ellipsizes, never wraps)",
   all(re.search(rf'class="small slot"[^>]*id="{i}"', _wh) for i in
       ("waiting", "prompt-toks", "step-size", "drafts", "per-draft")), "a wrapping slot shifts one card's ladder")
ck("the sidecar row matches entries by the route they front, not by position in the payload",
   'const byRoute = (want)' in _mjs2 and 'byRoute(want)' in _mjs2,
   "an index turns the row into a claim about ORDER")
ck("an entry the row has no line for is NAMED, not dropped -- and the note sits outside the row it describes "
   "(under the row's old auto-fit tracks a grid child changed the column count; with one track per sidecar it "
   "would take a line among the sidecars, which is not what it is)",
   'id="sidecars-extra"' in _wh and "watcher reported and is not drawn here" in _mjs2
   and _wh.index('id="sidecars-extra"') > _wh.index('id="rerank-mem"')
   and _wh.index('id="sidecars-extra"') > _wh.rindex("</section>", 0, _wh.index('id="perception"')),
   "measured inside the old auto-fit grid: the row went 661/661 to 323.5x4 with two columns empty")
ck("the requests panel's odd last fact spans its row (ten facts in three columns left a 248px row in a 765px area)",
   "#req-facts>:last-child:nth-child(3n+1){grid-column:1/-1}" in _mcss, "no half-empty row at the end of a list")

print("PASS" if fail == 0 else "FAIL", f"({fail} failing)")
sys.exit(1 if fail else 0)
