#!/usr/bin/env python3
"""serve/webui.py - the Monitor and About pages for a running serve/ launch; the pages live in serve/web.

Stdlib only, and it runs on the HOST next to the container (the launch is --network=host, so the
upstream is just 127.0.0.1:PORT). Two modes, and the difference matters on a box where every
millisecond is a measurement:

  observe (default)  poll the upstream's /health, /v1/models and /metrics every POLL_S and read the
                     amdgpu sysfs for per-card busy% / VRAM. Nothing of ours sits in the inference
                     path; the request list stays empty, because stock vLLM has no per-request API.
  --proxy            additionally forward API traffic through this process. That is where the
                     per-request records come from - input, output, wall-clock, first token, token
                     counts - the part of Strata's monitor that needs the server's cooperation
                     (Strata's own server keeps those records; here they can only be taken by a
                     hop). Costs: one extra TCP hop and one thread per concurrent request; the SSE
                     bytes are forwarded as they arrive, never buffered. Opt-in for that reason.

What stock vLLM cannot answer per request (queue wait, prefill/decode split) is reported as the
engine-wide mean from /metrics instead, and the page says so. For the per-request breakdown of
those use bench/ttft_breakdown.py.

usage: python3 serve/webui.py [--port 8081] [--upstream http://127.0.0.1:8080] [--proxy] [--key K]
                              [--bind 127.0.0.1] [--poll 1.0] [--keep 100] [--meta launch.json]
                              [--gpus /sys/class/drm]
env:   R9K_WEB_PORT R9K_WEB_UPSTREAM R9K_WEB_PROXY R9K_WEB_KEY R9K_WEB_BIND R9K_WEB_POLL R9K_WEB_KEEP
       R9K_WEB_META R9K_WEB_GPUS  (flags win; serve/webui.sh is the usual entry point)
"""
import argparse
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
KIND = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json",
        ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8", ".png": "image/png"}

# --- how fresh is the page you are looking at? -------------------------------------------------------------
# The pages and their assets are read from disk on every request, so the SERVER is never stale. The browser can
# be: a tab opened before an update keeps running the script it loaded, and nothing on screen says so. Two answers,
# both content-derived, no build step:
#   * every /web/ reference in a page carries ?v=<fingerprint of those bytes>, so a changed asset is a different
#     URL and cannot come back from cache; and a versioned URL may then be cached forever, because the URL changes
#     the moment the bytes do.
#   * the page's own <html> tag carries the fingerprint it was loaded with, and /api/status carries the fingerprint
#     of the files on disk right now. When those differ, the page says "reload" instead of letting the operator
#     wonder -- which is the question "is the live page the new one?" actually asks.
_ASSET_STAMP = {}


def asset_stamp(path):
    """sha256 of one asset's bytes, keyed by (mtime_ns, size) so an unchanged file is not re-hashed per request.
    '-' when the file cannot be read: an unversioned URL is then emitted, and the request 404s honestly rather
    than being stamped with a hash of nothing."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return "-"
    hit = _ASSET_STAMP.get(str(p))
    if hit and hit[0] == (st.st_mtime_ns, st.st_size):
        return hit[1]
    try:
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    except OSError:
        return "-"
    _ASSET_STAMP[str(p)] = ((st.st_mtime_ns, st.st_size), h)
    return h


def assets_fingerprint(web=None):
    """One value over every file the pages load, so a page can be TOLD that the files behind it changed while it
    was open rather than having it guessed."""
    root = Path(web or WEB)
    parts = [f"{q.relative_to(root)}:{asset_stamp(q)}" for q in sorted(root.rglob("*")) if q.is_file()]
    return hashlib.sha256(" ".join(parts).encode()).hexdigest()[:12]


_ASSET_REF = re.compile(r'(src|href)="(/web/[A-Za-z0-9._/-]+)"')


def version_assets(html_bytes, web=None):
    """Stamp a page's /web/ references and its <html> tag. Only exact-attribute references are touched, and a
    file that is not there is left unversioned -- the 404 that follows is the honest signal, not a hash of nothing."""
    root = Path(web or WEB)
    fp = assets_fingerprint(root)

    def sub(m):
        rel, p = m.group(2)[5:], root / m.group(2)[5:]
        st = asset_stamp(p)
        return f'{m.group(1)}="{m.group(2)}{"?v=" + st if st != "-" else ""}"'

    text = _ASSET_REF.sub(sub, html_bytes.decode("utf-8"))
    text = re.sub(r"<html\b", f'<html data-assets="{fp}"', text, count=1)
    return text.encode("utf-8")


def asset_response(path, asked_v=None, html=True):
    """(body, etag, cache_control) for one static file. One function because the sidecar (`serve/webui.py`) and
    the in-serve plugin (`serve/plugin/r9700_webui`) serve the SAME files, and a page that is content-versioned on
    one port and not on the other is a page whose freshness depends on which port you typed."""
    p = Path(path)
    body = p.read_bytes()
    if html and p.suffix == ".html":
        body = version_assets(body)
    etag = '"' + hashlib.sha256(body).hexdigest()[:20] + '"'
    # immutable only for a versioned URL whose version still matches THIS file: that is the only case where the
    # URL cannot outlive the bytes it names. Hand-typed URLs, favons and fonts inside CSS stay revalidating.
    if p.suffix in (".js", ".css") and asked_v and asked_v == asset_stamp(p):
        cache = "public, max-age=31536000, immutable"
    else:
        cache = "no-cache"
    return body, etag, cache
# 256 KiB of retained input/output per request, like Strata's monitor: the API response is never
# shortened, only our copy of it, and the page says so when it happened.
CAP = 256 * 1024
# Below this a JSON body is sent as it is: the Content-Encoding and Vary headers cost more than compressing a few
# hundred bytes saves, and an error body stays readable in whatever log sits between here and the reader.
MIN_GZIP = 1024
HIST = 90                                   # sparkline points kept (poll_s * HIST of history)
# The same four waveforms over an hour, one point every SLOW_STEP seconds. The rates in it are taken OVER THE
# INTERVAL (deltas of the cumulative counters), not sampled at that instant: sampling a 1 s window once every 15 s
# would draw a heartbeat, not a trend, and it would miss the work that happened between the beats.
SLOW_STEP = 15.0
SLOW_KEEP = 240                              # 240 x 15 s = an hour of trend, ~40 KB of dicts
# The kernel journal is read this often (seconds). Slower than the cards on purpose: a page fault is a minutes-
# wide event, and the read is a journalctl per call. Set to False via cfg journal_cmd to skip it (tests).
KERNEL_FAULT_S = 30.0
# How many fault events the sidecar keeps from the journal read. Eight took this box down over six days; a
# hundred is more history than a page can attribute and still be honest about (fault_window).
FAULT_KEEP = 120
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "transfer-encoding", "upgrade", "content-length", "date", "server", "host"}
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_:]*")
KVLBL = re.compile(r'num_gpu_blocks="(\d+)"')
BSLBL = re.compile(r'block_size="(\d+)"')
# vLLM has no "what am I configured as" endpoint; the geometry it does publish sits in the labels of
# its own counters, and which labels exist moves between releases. Harvest whatever is there.
LBL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')
# vLLM 0.32 publishes the waiting queue twice, once whole and once by reason. Its HELP text says "'capacity' =
# waiting for scheduling capacity; 'deferred' = deferred by transient constraints (LoRA budget, KV transfer,
# blocked status). Sum of all reasons equals vllm:num_requests_waiting"; what the code assigns
# (v1/metrics/loggers.py:1150-1159, v1/core/sched/scheduler.py:2947-2948) is capacity = num_waiting_reqs (the
# ordinary queue) and deferred = num_skipped_waiting_reqs. "capacity" is therefore a name for the queue, not a
# claim about KV blocks -- measured on the live 256k launch: 8 x 30k prompts held running 2 / waiting 6 /
# capacity 6 / deferred 0 with the pool 8.8-10.2% full, because long prefills take the 8,192-token step one at
# a time. Showing the split is what makes that readable without reading the source.
REASON = re.compile(r'reason="([^"]*)"')
WANT = ("model_name", "model_compiler", "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
        "max_model_len", "block_size", "num_gpu_blocks", "num_cpu_blocks", "kv_cache_dtype", "cache_format",
        "speculative_config", "enable_prefix_caching", "enable_chunked_prefill", "scheduler_policy",
        "num_lookahead_tokens", "num_speculative_tokens", "method", "version",
        # the labels the native build (vllm 0.32.0+rocm723, measured 2026-11-02) actually carries on
        # cache_config_info -- and kv_cache_size_tokens is the one that matters on a hybrid GDN model:
        # 1230 blocks x 448 = 551,040 is the attention geometry, the pool holds 497,588 tokens
        "kv_cache_size_tokens", "cache_dtype", "effective_attention_block_size", "gpu_memory_utilization",
        "mamba_block_size", "mamba_cache_dtype", "kv_offloading_backend", "num_gpu_blocks_override",
        # Measured 2026-11-04 on the cache-on launch: these two labels are what answer "which cache knobs are live"
        # without reading the launch line. `hash_block_size` is `prefix_match_unit` -- None means a hit can only land
        # on a whole physical block (832 tokens here), which is also why a 538-token prompt cannot hit at all. Note
        # that `mamba_block_size` reads 16 while the pool's block is 832: vLLM's hybrid hook copies
        # cache_config.block_size into it before the platform raises the attention block (the boot log's "Setting
        # attention block size to 832 tokens"), so 16 is an ordering artifact and NOT something to divide 832 by.
        "hash_block_size", "enable_mamba_shared_prefix_checkpoint")

# --------------------------------------------------------------------------------- configuration, as listed
# What the About page prints as "the configuration this box runs in". A whitelist, not os.environ: the question
# the card answers is "which settings change the numbers on this page, and how is the box reached", and a full
# dump buries those under PYTHONPATH, VIRTUAL_ENV and whatever the last shell exported -- and it is exactly the
# shape of thing that leaks a credential into a page that is served on every interface here.
ENV_PREFIX = ("VLLM_", "R9K_", "R9700_", "WEBUI_")
# `R9K_` is listed as a whole namespace rather than name by name because it is ours, and half of the switches in
# it decide WHICH KERNEL RUNS -- so they change what a measured number means while staying invisible to a gate
# that reads only the engine's measured config. On 2026-11-04 that blind spot was not hypothetical: two launches
# died inside r9k_router_gemm_kernel and the follow-up experiment was one env name (R9K_ROUTER_MAX_M=4), which
# recipe-check reported nothing about. tools/recipe-check.py now compares this block against the launcher's own.
ENV_NAMES = ("LOCAL_ENV", "HOST", "PORT", "MODEL", "DEVICES", "GPUS", "TP", "MAXLEN", "NSEQ", "NBT", "UTIL",
             "KVDTYPE", "MTP", "PREFIX_CACHE", "CG_SIZES", "EAGER", "OFFLOAD_GB", "ATTN", "REASONING",
             "TOOLCALL", "FOLD", "AR_QUANT", "HC_FP8", "HC_FP8_DECODE", "FP8_BLOCK", "FP8_QA",
             "TARGET_LMHEAD", "DRAFT_LMHEAD", "MTP_QUANT_ROWS", "EXTRA", "LOG", "JOURNAL", "JOURNAL_ATTACH",
             "META", "POLL_S", "KEEP", "SMI", "PCI", "OPENMPI", "LD_LIBRARY_PATH", "HF_HOME",
             "TORCHINDUCTOR_CACHE_DIR", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
# A name that looks like a credential is listed as set, with its value withheld -- so "not printed" is never
# mistaken for "not set". The tilt prefix on the key is the page's marker for "present, value withheld".
ENV_SECRET = re.compile(r"KEY|TOKEN|SECRET|PASS|CRED|AUTH", re.I)


def env_vars(src):
    """The whitelisted part of one environment, as {name: value}, with credential names marked `~name`: """
    out = {}
    for k, v in src.items():
        if ENV_SECRET.search(k):
            out["~" + k] = ""
        elif k in ENV_NAMES or str(k).startswith(ENV_PREFIX):
            out[k] = v
    return dict(sorted(out.items()))


def env_file(path):
    """The machine-local env file the launchers source (notes/launch-methodology.md section 10), parsed. It is
    read when the payload is built, so an operator who edits it sees the page agree with the file on the next
    poll. Same masking rule as the process environment; a file that is not there says so rather than showing
    an empty list, because "no such file" and "file with nothing in it" are different answers."""
    try:
        raw = Path(path).read_text()
    except OSError as e:
        return {"path": path, "exists": False, "error": e.strerror or str(e), "vars": {}}
    out = {}
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or "=" not in ln:
            continue
        k, _, v = ln.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if ENV_SECRET.search(k):
            out["~" + k] = ""
        else:
            out[k] = v
    return {"path": path, "exists": True, "error": None, "vars": dict(sorted(out.items()))}


def env_block(mode):
    """Everything the About page is allowed to say about configuration, and where each part came from.

    The distinction the block exists to keep: on the merged page (`mode == "merged"`) the process environment IS
    the serve's environment, while on a sidecar page it is the sidecar's -- and `MAXLEN` sitting in a sidecar's
    env proves nothing about the engine. The recipe block (`meta`) is what the launcher recorded for the engine,
    and the labels block (`config._all`) is what the engine says it resolved. All three are listed, labelled,
    and allowed to disagree: `tools/recipe-check.py` is the tool that turns a disagreement into an exit code.
    Nothing measured or decided lives here -- this block reports, it does not define.
    """
    return {"pid": os.getpid(), "mode": mode, "vars": env_vars(os.environ),
            "file": env_file(os.environ.get("LOCAL_ENV")
                             or str(Path.home() / ".config" / "r9700-stack" / "native.env"))}


def argv_line(argv=None):
    """This process's own command line, safe to print. The key FLAG stays visible with its value withheld: a
    restart line that silently drops --key starts a serve the operator cannot reach, and a line that prints the
    key puts it on a page served on every interface of this box."""
    out, masked = [], False
    for a in (sys.argv if argv is None else argv):
        if masked:
            out.append("<withheld>")
            masked = False
            continue
        for flag in ("--key", "--api-key"):
            if a.startswith(flag + "="):
                a = f"{flag}=<withheld>"
                break
            if a == flag:
                masked = True
                break
        out.append(a)
    return " ".join(out)
# The metric names move between vLLM releases: 0.32 renamed gpu_cache_usage_perc to kv_cache_usage_perc and
# carries the per-output-token histogram as request_time_per_output_token_seconds (inter_token_latency_seconds
# alongside it). Read whichever of the build publishes -- and say null when it publishes none.
KV_USED = ("kv_cache_usage_perc", "gpu_cache_usage_perc")
# NOT the same quantity, and the difference is speculation:
#   inter_token_latency_seconds            one observation per (REQUEST x STEP that gave it a token) -- the
#                                          interval a client feels between two of ITS OWN deltas. Summed over a
#                                          span this is stream-seconds, not engine-seconds: two streams decoding
#                                          in one 30 ms step accrue 60 ms. Measured here (2026-11-04): 1,598
#                                          observations against 917 engine records in one 60 s window = 1.74 a
#                                          record, and request_decode_time_seconds_sum rose 93.07 s inside those
#                                          60 s of wall. The identity that nails it is v1/metrics/stats.py:551
#                                          (`itl = engine_core_timestamp - req_stats.last_token_ts`) against
#                                          stats.py:601 (`decode_time = last_token_ts - first_token_ts`): the two
#                                          families are the same sum, sampled per step and per request.
#   request_time_per_output_token_seconds  one observation per REQUEST, that request's own mean per ACCEPTED
#                                          token, so MTP's accepted drafts divide it.
# Which one is "a stream's tok/s" was written backwards here until 2026-11-02: it claimed 1/step, from a pair
# (15.6 ms a step vs 3.19 ms per accepted token) that implies 4.9 tokens a step -- impossible with
# num_speculative_tokens: 2, whose ceiling is 1 + 2 = 3. Measured on one stream on this launch, one window:
# step 12.84 ms, per accepted token 6.27 ms, generation_tokens_total moving 155 tokens a second. 1/6.27 ms =
# 159.5 tok/s matches the counter; 1/12.84 ms = 77.9 is the STEP rate and undercounts by the tokens a step
# produces (12.84 / 6.27 = 2.05, i.e. 1 + ~1.05 accepted of the 2 drafted). So stream_tok_s follows the
# per-output-token family and only falls back to the step family when that is all the build publishes, and the
# page carries tokens_per_step so the two can be reconciled by eye. One more measured wrinkle: at 0.32 the
# per-output-token family carries ONE observation per REQUEST, so while a request is in flight the window has no
# observation of it at all (itl 12.8-13.0 ms with tpot None, then tpot 6.3 ms the moment the request lands). The
# fallback therefore shows the step rate mid-request -- 77 instead of 155, off by exactly the tokens a step
# produces -- which is why the summed rate the page puts in its headline comes from the counters
# (generation_tokens_total over wall seconds) and this family only answers the per-stream question. In the
# spans block the same rule holds: `generation_tok_s` is summed over wall seconds and
# `decode_stream_tok_s` is per stream-second, with `decode_streams` as the multiplier between them.
ITL_STEP = ("inter_token_latency_seconds",)
TPOT = ("request_time_per_output_token_seconds", "time_per_output_token_seconds")


# -------------------------------------------------------------------------------- upstream metrics
def parse_metrics(text):
    """Every vllm:* series, collapsed by name: name -> (sum, max, series_count).

    Counters want the sum (the ranks each count their part); gauges want the mean, and the max too
    because "one rank's KV pool is full" is the sentence that matters. Buckets are skipped: _sum and
    _count are the two numbers any mean we want comes out of. Also returned: the KV pool geometry,
    which in vLLM is only readable as metric labels, and the model name from those same labels."""
    out, cap, info, allb = {}, None, {}, {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        m = NAME.match(line)
        if not m:
            continue
        name = m.group(0)[5:]
        if name.endswith("_created"):
            continue
        rest = line[m.end():].strip()
        labels = ""
        if rest.startswith("{"):
            end = rest.index("}")
            labels, rest = rest[:end], rest[end + 1:].strip()
        try:
            value = float(rest.split()[0])
        except (IndexError, ValueError):
            continue
        if name.endswith("_bucket"):
            # Histogram buckets, kept under `family;le=<bound>` -- the same sub-key convention the labelled
            # gauges use, so nothing downstream has to change. They were dropped before, and that made one
            # question unanswerable from /metrics: how much of the traffic is BIG. With the GDN routing knob at
            # 1 024 prefill tokens, the share of requests whose prompt clears it is the exposure gauge for the
            # mitigation (notes/…-oob.md §17): "no faults for three days" means nothing without knowing
            # whether the step that used to trip the card is still being built. The `le="inf"` bucket is
            # skipped -- it is the count again, and differencing it against `_count` would report 0.
            stem = name[:-len("_bucket")]
            lem = re.search(r'le="([0-9.]+)"', labels)
            if not lem:
                continue
            key = f"{stem};le={lem.group(1)}"
            s = out.get(key)
            if s is None:
                out[key] = [value, value, 1]
            else:
                s[0] += value
                s[1] = max(s[1], value)
                s[2] += 1
            continue
        s = out.get(name)
        if s is None:
            out[name] = [value, value, 1]
        else:
            s[0] += value
            s[1] = max(s[1], value)
            s[2] += 1
        rsn = REASON.search(labels)
        if rsn:                               # a labelled gauge, kept per label value as well
            sub = out.get(f"{name};{rsn.group(1)}")
            if sub is None:
                out[f"{name};{rsn.group(1)}"] = [value, value, 1]
            else:
                sub[0] += value
                sub[1] = max(sub[1], value)
                sub[2] += 1
        if cap is None and "num_gpu_blocks" in labels:
            b, bs = KVLBL.search(labels), BSLBL.search(labels)
            if b and bs:
                cap = int(b.group(1)) * int(bs.group(1))
                kvn = re.search(r'kv_cache_size_tokens="(\d+)"', labels)
                if kvn:                       # the pool's real capacity, which on a hybrid model is not
                    cap = int(kvn.group(1))   # blocks x block_size
        for k, v in LBL.findall(labels):
            # Every label the build publishes goes into `_all` so the About page can list what exists, not only
            # what these pages read; the WANT filter stays, because the cards and the checks are written against
            # the curated set and a page that reads whatever label happens to appear is a page that changes
            # meaning when vLLM renames something.
            allb.setdefault(k, v)
            if k in WANT and info.get(k) in (None, ""):
                info[k] = v
    info["_all"] = allb
    return out, cap, info


def since(s, g):
    """The same means over the engine's WHOLE run, from the cumulative counters.

    Every histogram in vLLM is observed when a request FINISHES, so a window mean is undefined for the
    whole time a long request is in flight -- a 2 s poll of a 600-token generation would read "no data"
    for TTFT, queue, prefill and decode the entire time. The cumulative ratio is not a window mean and is
    labelled as such on the page ("since launch"), which is what the panel falls back to. The engine's
    counters are cumulative from its own start, so that is exactly the span they describe."""
    am = lambda h: (g(h + "_sum") / g(h + "_count") * 1e3) if g(h + "_count") > 0 else None
    ac = lambda h: (g(h + "_sum") / g(h + "_count")) if g(h + "_count") > 0 else None
    ma = lambda fam: next((m for m in (am(h) for h in fam) if m is not None), None)
    dgrams = g("spec_decode_num_draft_tokens_total")
    return {"ttft_ms": am("time_to_first_token_seconds"), "itl_ms": ma(ITL_STEP) or ma(TPOT),
            "tpot_ms": ma(TPOT),
            "e2e_ms": am("e2e_request_latency_seconds"), "queue_ms": am("request_queue_time_seconds"),
            "prefill_ms": am("request_prefill_time_seconds"), "decode_ms": am("request_decode_time_seconds"),
            # NOT x1e3: these families count tokens, not seconds. The live run caught it -- the first
            # /api/status of a real engine reported a mean prompt of 2,028,442 tokens because the time
            # scaling was applied to a token count (it is 2,028).
            "prompt_tokens_mean": ac("request_prompt_tokens"),
            "generation_tokens_mean": ac("request_generation_tokens"),
            # Cumulative counts, not means: the Monitor's decode total card shows these, because a count cannot be
            # misread as an average. This launch is at ~124 million prompt tokens against ~1 million generated,
            # which is the single most useful fact about its decode rate (notes/context-256k.md).
            "generation_tokens_total": g("generation_tokens_total"),
            "prompt_tokens_total": g("prompt_tokens_total"),
            "iterations": g("iteration_tokens_total_count"),
            # iteration_tokens_total is labelled "tokens per engine_step" and is not one: at 0.32.0 the observation
            # is computed prompt tokens + generation tokens (v1/metrics/loggers.py:1273), and a chunked prefill is
            # credited in a single record holding the whole prompt -- measured: a 4,893-token prompt produced
            # records 4,893 and 4; a 29,969-token one produced 29,969, 4 and 1, while decode steps record
            # individually. So this ratio tracks prompt size, can exceed max-num-batched-tokens, and
            # iters_per_req below is records per request rather than steps. The page says so on the line.
            "tokens_per_iter": (g("iteration_tokens_total_sum") / g("iteration_tokens_total_count"))
                                if g("iteration_tokens_total_count") > 0 else None,
            "accept_pct": (100.0 * g("spec_decode_num_accepted_tokens_total") / dgrams) if dgrams > 0 else None,
            # accepted tokens per DRAFT, from the two counters that mean exactly that
            # (v1/spec_decode/metrics.py: observe_draft adds one to num_drafts and <= num_spec_tokens to
            # num_accepted_tokens). The ceiling is num_speculative_tokens of the running launch (MTP=2 -> 2.0;
            # a DMTP draft under R9K_DMTP_DRAFT=1 drafts further and raises it), which is the sanity check the
            # page has been missing -- and it is a number that belongs nowhere near the iteration-record ratio above, which is
            # four orders of magnitude larger on a prefill-heavy launch and reads as a speculation figure if put
            # under that heading.
            "accepted_per_draft": (g("spec_decode_num_accepted_tokens_total")
                                   / g("spec_decode_num_drafts_total"))
                                  if g("spec_decode_num_drafts_total") > 0 else None,
            "iters_per_req": (g("iteration_tokens_total_count") / g("e2e_request_latency_seconds_count"))
                             if g("e2e_request_latency_seconds_count") > 0 else None,
            "requests": g("e2e_request_latency_seconds_count") if s.get("e2e_request_latency_seconds_count") else 0}


# -------------------------------------------------------------------------------------- trailing averages
# The poll window is 1 s, and on a busy launch one poll is a coin toss. Measured on this box (2026-11-04, six
# streams in flight): one poll read 9.9 tok/s of generation and no prefill at all, while the ten minutes around it,
# from the engine's own counters, were 41 tok/s of generation, 6,900 tok/s of prefill and ~19 tok/s per stream.
# The window is the right instrument for "what is it doing right now" and the wrong one for "what has it been
# doing". The page had the window and the whole-run since() block, and the gap between those two is where the
# question actually gets asked -- a since-launch mean over a day with quiet hours in it is not an average level.
AVG_SPANS = (("1m", 60.0), ("15m", 900.0), ("1h", 3600.0))
AVG_STEP = 5.0                                      # snapshot spacing: this ring is for minutes, not seconds
AVG_KEEP = int(max(s for _, s in AVG_SPANS) / AVG_STEP) + 8
AVG_MIN = 15.0                                      # shorter than this and it is a poll, not an average

# Deliberately a name list rather than the whole parsed dict: the ring would otherwise carry every family vLLM
# happens to publish, for an hour, at 5 s spacing, to average a dozen of them. _sum and _count pairs are listed
# explicitly, because a mean over a span needs both halves of the histogram family.
AVG_COUNTERS = ("generation_tokens_total", "prompt_tokens_total", "e2e_request_latency_seconds_count",
                "e2e_request_latency_seconds_sum",
                "request_prefill_time_seconds_sum", "request_prefill_time_seconds_count",
                "request_decode_time_seconds_sum", "request_decode_time_seconds_count",
                "request_prompt_tokens_sum", "request_prompt_tokens_count",
                "request_generation_tokens_sum", "request_generation_tokens_count",
                "request_time_per_output_token_seconds_sum", "request_time_per_output_token_seconds_count",
                "inter_token_latency_seconds_sum", "inter_token_latency_seconds_count",
                "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count",
                "request_queue_time_seconds_sum", "request_queue_time_seconds_count",
                "e2e_request_latency_seconds_sum",
                "spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total",
                "spec_decode_num_draft_tokens_total", "prefix_cache_queries_total", "prefix_cache_hits_total",
                # the exact skipped-token count (local + external), which the read-rate numerator prefers
                "prompt_tokens_cached_total",
                # the record counter: what the decode cards divide by to say "tokens a step" over a span instead
                # of a second. Records, not steps, at 0.32 -- see the note in since() -- which the titles say.
                "iteration_tokens_total_count", "iteration_tokens_total_sum")


def avg_sample(cur, t0):
    """One point of the trailing-average ring: the cumulative counters, plus the gauges whose mean is wanted."""
    kvn = next((n for n in KV_USED if cur.get(n)), None)
    # [0] is the sum over series, [1] the max (see parse_metrics). Request COUNTS are summed across engines, pool
    # FULLNESS is the max of them -- the same split derive()'s `live` block uses, so the ring's means and this
    # poll's live gauges cannot disagree about which of the two a gauge means.
    s = {"at": t0,
         "run": (cur.get("num_requests_running") or [0, 0.0, 0])[0],
         "wait": (cur.get("num_requests_waiting") or [0, 0.0, 0])[0],
         "kv": (cur[kvn] or [0, 0.0, 0])[1] if kvn else None}
    for n in AVG_COUNTERS:
        v = cur.get(n)
        if v:
            s[n] = v[0]
    return s


def trailing(snaps, cur, t0, spans=AVG_SPANS):
    """The window's means, recomputed over the last minute, quarter hour and hour.

    A rate over a span is the delta of a cumulative counter over the delta of time, and a mean latency is
    delta(sum)/delta(count) of the engine's own histogram family: both exact over the span, because the counters
    are cumulative. What would be wrong here is averaging the 1 s samples the sparkline keeps -- that weights a
    second with nothing running the same as a second with six streams running, and on a launch like this one most
    seconds have a gap in them.

    Two conditions make a span weaker than it asks for, and both are reported rather than papered over. The ring
    is younger than the span, so `span_s` carries what was actually averaged. And a counter that went DOWN means
    the engine restarted inside the span, which would otherwise come out as a large negative rate -- the whole
    span is then None, with `reset` saying why. A span younger than AVG_MIN reports None fields too: a dash costs
    the reader nothing, while a 12 s window wearing an hour's label costs the argument built on it.
    """
    out = {}
    for label, span in spans:
        base = None
        for s in snaps:                              # the newest snapshot at or before the far edge
            if s["at"] <= t0 - span and (base is None or s["at"] > base["at"]):
                base = s
        if base is None and snaps:
            base = min(snaps, key=lambda s: s["at"])  # the ring is younger than the span asked for
        if base is None or (t0 - base["at"]) < AVG_MIN:
            out[label] = {"span_s": (t0 - base["at"]) if base else None, "generation_tok_s": None}
            continue
        span_s = t0 - base["at"]
        miss = lambda n: n not in base                # a family that appeared after the base snapshot
        dn = lambda n: None if miss(n) else (cur.get(n) or [0.0, 0.0, 0])[0] - base[n]
        # `> 0`, not truthy: after a restart the ring's base can hold a BIGGER counter than the current read, and
        # a negative observation count would happily divide and print a negative latency in ms.
        cnt = lambda fam: (dn(fam + "_count") or 0) > 0
        msk = lambda fam: (1e3 * dn(fam + "_sum") / dn(fam + "_count")) if cnt(fam) else None
        mtk = lambda fam: (dn(fam + "_sum") / dn(fam + "_count")) if cnt(fam) else None
        first = lambda fams: next((msk(h) for h in fams if cnt(h)), None)
        gen, pre = dn("generation_tokens_total"), dn("prompt_tokens_total")
        pt, dtm = dn("request_prefill_time_seconds_sum"), dn("request_decode_time_seconds_sum")
        nrec = dn("e2e_request_latency_seconds_count")
        # DECODE SECONDS, and the two families vLLM offers are the SAME sum, not two ways of measuring the box.
        # vLLM records one inter_token_latency per (request x the step that gave it a token) --
        # v1/metrics/stats.py:551-552 `itl = engine_core_timestamp - req_stats.last_token_ts` -- so the family's
        # sum is, request by request, exactly `last token - first token`, which is what
        # request_decode_time_seconds measures once at request end. Measured here (2026-11-04, one launch):
        # 430,954 observations summing to 24,236.14 s against 1,812 request observations summing to 24,216.27 s,
        # 0.08% apart -- that agreement is the PROOF that both are STREAM-seconds (a step with two streams
        # decoding accrues twice), not evidence that either is "seconds the box spent in the decode phase".
        # Measured straight off /metrics to be sure (60 s window): 1,598 ITL observations against 917 engine
        # records = 1.74 per record, and request_decode_time_seconds_sum rose by 93.07 s inside 60 s of wall.
        # Consequences, both of them lived into: tokens over stream-seconds is a PER-STREAM rate, and
        # stream-seconds over the span is a STREAM COUNT with no 100% ceiling (the first version of this printed
        # `286% dec` for a span in which 2.9 streams decoded at an average moment). The step family is still the
        # one to divide by, because it grows on every decode step while the request family moves only when a
        # request finishes -- over a 60 s span in which no request finished, the request family has no denominator.
        dtl = dn("inter_token_latency_seconds_sum")
        itlc = dn("inter_token_latency_seconds_count")
        seq = [x for x in snaps if x["at"] > base["at"]]
        run = [x["run"] for x in seq]
        wait = [x["wait"] for x in seq]
        kvv = [x["kv"] for x in seq if x["kv"] is not None]
        drafts, acc = dn("spec_decode_num_drafts_total"), dn("spec_decode_num_accepted_tokens_total")
        iters = dn("iteration_tokens_total_count")
        dgrams = dn("spec_decode_num_draft_tokens_total")
        hitq, hits = dn("prefix_cache_queries_total"), dn("prefix_cache_hits_total")
        # See derive()'s `_cached`: the exact skipped count when the build publishes it, the local prefix-cache
        # counter when it does not.
        cached = dn("prompt_tokens_cached_total") if "prompt_tokens_cached_total" in cur else hits
        # What the engine READ, not what the prompt was called. vLLM credits cached prefix tokens to
        # prompt_tokens_total, so with the prefix cache on, prompt_tokens / prefill_seconds is not a read speed:
        # it counts tokens that were never read and overstates it by the hit rate. Strata's run average uses
        # `prompt_tokens - reused` for exactly this reason (serve/web/app.js), and says so on the card. This recipe
        # ran with the cache OFF (inherited from serve/flashnext.sh) until 2026-11-04, when it was aligned with
        # upstream's ON default (notes/prefix-cache-decision.md) -- so from that day read != credited HERE, the
        # subtraction is load-bearing, and a replay of this box's own conversations says 98.2% of the prompt tokens
        # the engine credits were already resident.
        read = None if pre is None else pre - (cached if cached is not None else 0.0)
        # Every counter in the span that can only grow is checked: a restart that lands in the middle of a span
        # shows up as a DECREASE, and the families the page never showed (the request count, the cache counters)
        # are exactly where a negative used to leak out -- a `requests_per_min` of -8.4, or a mean latency built
        # on a negative observation count. An engine that restarted and has already counted PAST its old totals
        # cannot be caught this way, and no counter says "process started"; that residual case stays unguarded.
        reset = any(v is not None and v < 0 for v in (gen, pre, drafts, iters, dtm, dtl, hits, hitq, nrec, itlc,
                                                      cached))
        itl, tpot = first(ITL_STEP), first(TPOT)
        genps = gen / span_s if gen is not None else None
        # Duty: how much of the span was covered by gaps in which the engine did something. It is a statement
        # about GAPS at the ring's 5 s spacing, not about seconds, and it is an upper bound: a gap counts as
        # worked when the engine's RECORD counter moved across it (a step ran -- the RECORD counter cannot miss
        # one), or when a request was in flight at either end of it. Measured 2026-11-04 on a 62 s span holding
        # four 0.45 s requests: this says 0.33 of the span, the engine's own log says 0.65 of it, and both are
        # upper bounds at their own resolution (5 s gaps here, 10 s stat intervals there -- vLLM prints a line for
        # any interval whose prompt or generation throughput was nonzero, which marks ten seconds for a request
        # that took half a second). What is NOT granular is `decode_streams`: it comes from counters and is exact.
        # The split is published because the fan-out invites the question "idle or sharing?", and the answer to
        # that is a ratio, not a precision. Each sample stands for the gap that follows it, and the first is
        # charged back to the span's far edge: charged only backwards instead, a span busy from its first sample
        # to its last reads 0.9375 rather than 1.0 (the fixture proves that specific error).
        itc = "iteration_tokens_total_count"
        busy = 0.0
        for i, x in enumerate(seq):
            nxt = seq[i + 1] if i + 1 < len(seq) else None
            after = (nxt.get(itc) or 0.0) if nxt else (cur.get(itc) or [0.0])[0]
            held = (x["run"] + x["wait"]) > 0 or (nxt is not None and (nxt["run"] + nxt["wait"]) > 0)
            if (x.get(itc) or 0.0) < after or held:
                busy += (nxt["at"] if nxt else t0) - x["at"]
        if seq and ((base.get(itc) or 0.0) < (seq[0].get(itc) or 0.0)
                    or (seq[0]["run"] + seq[0]["wait"]) > 0):
            busy += seq[0]["at"] - base["at"]
        # A reset span has no duty: its gauge samples straddle two processes, and a share of a span whose counters
        # cannot be differenced is a share of nothing. The clamp is a guard, not a fix: attributed this way the
        # samples cover the span exactly, so a duty over 100% would mean the ring lied about its spacing.
        busy = None if reset else min(busy, span_s or 0.0)
        runmean = (sum(run) / len(run)) if run else None
        out[label] = {
            "span_s": span_s, "reset": reset, "samples": len(run),
            "generation_tok_s": None if reset else genps,
            # The same span answered with COUNTS instead of rates: what actually went in and out of the box in
            # it, and how many of its records were decode work. A count cannot be mistaken for an average.
            "generation_tokens": None if reset else gen,
            "prompt_tokens": None if reset else pre,
            "records": None if reset else iters,
            "gen_per_step": (gen / iters) if (gen is not None and iters) else None,
            "drafts_per_step": (drafts / iters) if (drafts is not None and iters) else None,
            "prompt_tok_s": None if reset or pre is None else pre / span_s,
            "requests_per_min": None if reset or nrec is None else 60.0 * nrec / span_s,
            # aggregate over the MEAN concurrency of the span, which is the honest long-window version of the
            # window's aggregate-over-running figure: running moves, and dividing by this poll's count would be
            # wrong by whatever it moved by.
            "stream_tok_s": (genps / runmean) if (genps is not None and runmean) else None,
            # The two speeds the box is judged on, token-weighted and exact over the span, and both on a STREAM
            # denominator: read prompt tokens per second of request-prefill time, generated tokens per second of
            # request-decode time. `request_prefill_time_seconds` is SCHEDULED -> first token for one request, so
            # its sum is stream-seconds too: with two prefills in flight the rate is per stream, not the box's,
            # and `prefill_streams` says how many. Today that factor is 1.04 on this launch (long prefills take
            # the 8,192-token step one at a time, so they serialize), which is why 7,222 and the wall 7,036 look
            # like the same number; the field is here so the day they do not is a factor and not a mystery.
            # It is NOT the engine's chewing speed either: under chunked prefill a request's prefill span contains
            # the steps in which the engine was decoding other requests.
            # READ tokens per second of prefill time. The credited version stays alongside it so a reader (or a
            # future us) can see what the cache took out, the same way the decode rate reports both families.
            "prefill_stream_tok_s": (read / pt) if (read is not None and pt) else None,
            "prefill_stream_tok_s_credited": (pre / pt) if (pre is not None and pt) else None,
            "prefill_streams": (pt / span_s) if (pt is not None and span_s) else None,
            "prompt_read_tokens": None if reset else read,
            # Generated tokens over STREAM-seconds: a per-stream rate, so the name says stream. Over the live
            # 15 min it reads 17.4 tok/s while the same span sums to 45.1 over wall seconds -- the pair is not a
            # contradiction and the factor between them is the next field, exactly:
            # 17.4 x 2.60 = 45.1. (The first version of this divided the summed numerator by these stream-seconds
            # and put the result in the page's largest type under the words "summed, decode time"; it read BELOW
            # the wall figure, which is what a summed number can never do.)
            "decode_stream_tok_s": (gen / dtl) if (gen is not None and dtl) else None,
            "decode_time_s": None if reset else dtl,
            "decode_time_req_s": (gen / dtm) if (gen is not None and dtm) else None,
            # Streams in their decode phase, averaged over the span: stream-seconds per wall second. A COUNT, not
            # a share -- it is 2.6 live and has no ceiling, which is why it replaced the impossible 260%. It is
            # the exact multiplier between the per-stream rate and the summed one, so the page can print both and
            # the reader can check the arithmetic.
            "decode_streams": (dtl / span_s) if (dtl is not None and span_s) else None,
            # The fan-out has two causes and the span cannot tell them apart by itself: seconds with nothing in
            # flight (the engine waits for the next request), and seconds with several streams sharing the step.
            # `busy_frac` is the first: the share of the span covered by gaps in which the engine did something,
            # judged at the ring's 5 s spacing (see the loop above -- an upper bound at that resolution, not a
            # count of busy seconds). Dividing the fan-out by it leaves `streams_while_busy`, the second: streams
            # per active gap-second. Measured on live traffic 2026-11-04 (a 903 s span, notes/webui.md): fan-out
            # 0.12, log-derived duty 0.47, mean running 0.31, 0.47 x 0.31 = 0.14 -- the paths agree in shape, and
            # none of them is an identity, which is why the page keeps the split in the tooltip and never in the
            # arithmetic it prints next to the big number. The exact one is `decode_streams`.
            # Why this field exists at all: vLLM writes its stat line at DEBUG level when the engine is idle
            # (v1/metrics/loggers.py, `log_fn = logger.debug if self.engine_is_idle`), so the lines an operator
            # tails are an unweighted mean over the BUSY 10 s intervals -- over that same span the printed lines
            # average 42.4 tok/s while the tokens over all 903 s is 19.7, 2.15x, and the reader concludes the card
            # is wrong. It is not: the card is upstream's own basis, and this fraction is the missing factor.
            "busy_s": busy,
            "busy_frac": (busy / span_s) if (busy is not None and span_s) else None,
            "streams_while_busy": ((dtl / span_s) / (busy / span_s))
            if (dtl is not None and busy and span_s) else None,
            # The same fan-out per engine RECORD instead of per wall second (a step advances every decoding
            # stream once). It relates to gen_per_step the way decode_streams relates to the two rates: 16,419 ITL
            # observations over 5,753 records = 2.85 streams a record, and 7.05 generated tokens a record at 2.47
            # tokens a stream-step. `decode_streams` weights by time, this one by step, hence 2.85 vs 2.60.
            "streams_per_record": (itlc / iters) if (itlc is not None and iters) else None,
            "itl_ms": itl, "tpot_ms": tpot,
            "stream_tok_s_hist": (1e3 / tpot) if tpot else ((1e3 / itl) if itl else None),
            "ttft_ms": msk("time_to_first_token_seconds"), "queue_ms": msk("request_queue_time_seconds"),
            "e2e_ms": msk("e2e_request_latency_seconds"),
            "prefill_ms": msk("request_prefill_time_seconds"), "decode_ms": msk("request_decode_time_seconds"),
            "prompt_tokens_mean": mtk("request_prompt_tokens"), "generation_tokens_mean": mtk("request_generation_tokens"),
            "tokens_per_step": (itl / tpot) if (itl and tpot) else None,
            "accept_pct": (100.0 * acc / dgrams) if (dgrams and acc is not None) else None,
            "accepted_per_draft": (acc / drafts) if (drafts and acc is not None) else None,
            "prefix_hit_pct": (100.0 * hits / hitq) if (hitq and hits is not None) else None,
            "running_mean": runmean, "waiting_mean": (sum(wait) / len(wait)) if wait else None,
            "kv_used_pct_mean": (100.0 * sum(kvv) / len(kvv)) if kvv else None}
        if reset:
            for k in list(out[label]):
                if k not in ("span_s", "reset", "samples"):
                    out[label][k] = None
    return out


def derive(cur, prev, dt, cap, info, mode, kept, hist):
    """One /api/status payload out of two metric snapshots dt seconds apart.

    dt is None on the very first read, before any window exists: the gauges and the configuration are
    reportable then, a rate is not. Reporting 600 tok/s because we divided the whole run's counter by
    0.001 s is the kind of number this box generates enough of already."""
    have = bool(prev) and dt is not None and dt > 0
    g = lambda n, i=0: (cur.get(n) or [0.0, 0.0, 0])[i]                    # summed value of a series
    d = lambda n: (g(n) - ((prev.get(n) or [0.0, 0.0, 0])[0])) if have else 0.0
    per = lambda v: v / dt if have else None
    nrec = max(d("e2e_request_latency_seconds_count"), 0.0)
    mean = lambda h: (d(h + "_sum") / d(h + "_count") * 1e3) if d(h + "_count") > 0 else None
    meanc = lambda h: (d(h + "_sum") / d(h + "_count")) if d(h + "_count") > 0 else None   # token families
    drafts, accepted = d("spec_decode_num_drafts_total"), d("spec_decode_num_accepted_tokens_total")
    dgrams = d("spec_decode_num_draft_tokens_total")          # tokens drafted (0.31+ name)
    hitq, hits = (d("prefix_cache_queries_total"), d("prefix_cache_hits_total")) if have \
        else (g("prefix_cache_queries_total"), g("prefix_cache_hits_total"))
    # Tokens the engine SKIPPED because a cache already held them. `prompt_tokens_cached_total` is the exact
    # per-request count (v1/metrics/loggers.py: counter_prompt_tokens_cached.inc(pts.cached_tokens), and
    # PromptTokenStats' invariant makes cached = local hit + external transfer). `prefix_cache_hits_total` is
    # only the LOCAL prefix cache and only what the scheduler looked up at admission, so on a build with a KV
    # connector the old subtraction left external hits inside the numerator and called them a read speed.
    # Prefer the exact counter, keep the old one as the fallback for builds that do not publish it.
    _cached = (d("prompt_tokens_cached_total") if cur.get("prompt_tokens_cached_total")
               else d("prefix_cache_hits_total"))
    mean_any = lambda fam: next((m for m in (mean(h) for h in fam) if m is not None), None)
    itl = mean_any(ITL_STEP) or mean_any(TPOT)          # per-stream step interval; older builds only have
    tpot = mean_any(TPOT)                               # the per-token family, which then stands in for both
    kv_used = next((n for n in KV_USED if cur.get(n)), None)
    swapped = cur.get("num_requests_swapped")
    # GAUGES, and which of parse_metrics' three numbers each one wants. COUNTS of requests want the SUM over
    # series: with more than one engine (DP, or a second model) the running gauge is per engine, and the max is
    # "the busiest engine", not "how many requests are running" -- the same trap as summing a percentage. Today
    # this launch is TP4 with a single engine series, so sum and max agree and the choice is invisible; it is
    # written down because the day it stops being invisible the page must not have to change. POOL FULLNESS wants
    # the MAX ("one rank's KV pool is full" is the sentence that matters, see parse_metrics) and its mean over the
    # series is sum/series_count -- NOT the sum, which is what this line used to be and which reads as a 160%
    # full pool the moment two series exist.
    nser = lambda n: (cur.get(n) or [0.0, 0.0, 0])[2] or 1
    wr = lambda r: (cur.get(f"num_requests_waiting_by_reason;{r}") or [None, None, 0])[0]
    prem_tot = cur.get("num_preemptions_total")
    # How much of the traffic is BIG, which is the exposure gauge for the GDN routing knob. Production runs
    # R9K_GDN_PREFILL_MAX=1024: a step whose prefill tokens clear that still goes to stock's chunked core, i.e.
    # still builds the step shape that carried six device faults. Without this number, "no faults since the
    # change" is uninterpretable -- it can mean the trigger is gone or that the traffic never got near it
    # (notes/bug-causal-conv1d-oob.md §17). The bound is the nearest PUBLISHED bucket (1 000, not 1 024), and
    # the payload carries it so the page can name it instead of implying a precision the build does not have.
    # Requests, not steps: /metrics has no per-step prefill-token series, and a big prompt is what puts a big
    # prefill into a step. Say which of the two the number is, on the page as well as here.
    pbnd = next((b for b in ("1000.0", "500.0", "2000.0") if cur.get(f"request_prompt_tokens;le={b}")), None)
    pn, ple = d("request_prompt_tokens_count"), (d(f"request_prompt_tokens;le={pbnd}") if pbnd else None)
    an, ale = g("request_prompt_tokens_count"), (g(f"request_prompt_tokens;le={pbnd}") if pbnd else None)
    big = (pn - ple) if (pbnd and have and pn - ple >= 0) else None
    big_all = (an - ale) if (pbnd and ale is not None and an - ale >= 0) else None
    live = {"running": g("num_requests_running"), "waiting": g("num_requests_waiting"),
            "waiting_capacity": wr("capacity"), "waiting_deferred": wr("deferred"),
            "swapped": (swapped[0] if swapped else None), "preempting": g("num_preemptions_total") > 0,
            # Cumulative since launch, not just "is it happening" -- a preempt costs the victim a whole re-prefill,
            # so the count over a session is the number that predicts the pain (measured: two 160k-token requests
            # at a 100%-full pool, first token 20.9 s / 30.2 s, their own decode 14.8 / 3.4 tok/s). Read the
            # series' presence rather than g(), so "never preempted" is a real 0 and an older build that does not
            # publish the counter stays unknown.
            "preemptions_total": (prem_tot[0] if prem_tot else None),
            "kv_used_pct": 100.0 * g(kv_used, 1) if kv_used else None,
            "kv_used_pct_mean": (100.0 * g(kv_used) / nser(kv_used)) if kv_used else None,
            "kv_series": nser(kv_used) if kv_used else None,
            "kv_tokens": cap,
            "prefix_hit_pct": (100.0 * hits / hitq) if hitq > 0 else None,
            # Big-prefill exposure (see above): counts over this window and since launch, with the bucket bound
            # the numbers were taken at. None, not 0, when the build publishes no such histogram.
            "prompt_bound": float(pbnd) if pbnd else None,
            "prompt_big": big, "prompt_n": (pn if have else None),
            "prompt_big_pct": (100.0 * big / pn) if (big is not None and pn > 0) else None,
            "prompt_big_all": big_all, "prompt_n_all": (an or None),
            "prompt_big_all_pct": (100.0 * big_all / an) if (big_all is not None and an > 0) else None}
    # What is live WHILE a request runs, measured on this box against 0.32.0+rocm723 (2026-11-02, the
    # traces are in notes/webui.md): generation_tokens_total advances every engine step (one 900-token
    # stream moved it ~120 tokens per 0.5 s sample), and so does the KV gauge (0.036 -> 0.1007 across a
    # 51,859-token prefill). prompt_tokens_total and iteration_tokens_total_* do NOT: the same prefill
    # held prompt_tokens_total flat for 10 s and then jumped 129 -> 51,988 in one step. Every latency
    # histogram is observed at request end too. So the two rates the page puts in its headline are the two
    # that can be computed from what moves per step; the prefill card shows both its live estimate and the
    # exact figure, and says which is which.
    gen_rate = per(d("generation_tokens_total"))
    run_now = g("num_requests_running")
    kv_now = (cap or 0) * g(kv_used, 1) if (kv_used and cap) else None
    kv_was = (cap or 0) * ((prev.get(kv_used) or [0.0, 0.0, 0])[1]) if (kv_used and cap and have) else None
    rate = {"window_s": dt, "requests": nrec if have else None, "requests_per_min": per(nrec),
            "generation_tokens": d("generation_tokens_total") if have else None,
            "generation_tok_s": gen_rate, "prompt_tok_s": per(d("prompt_tokens_total")),
            # the same correction for one poll: cached tokens were not read (see trailing(), and `_cached`).
            "prompt_read_tok_s": per(d("prompt_tokens_total") - _cached),
            "prompt_read_tokens": (d("prompt_tokens_total") - _cached) if have else None,
            # Per poll: generated tokens per STREAM-second in this window -- a per-stream rate, name included.
            # d(ITL_sum) is 0 when no decode step ran (a window that was all prefill, or idle) -- then there is no
            # denominator, which is a fact about the window rather than a rate of 0. `decode_streams` is the
            # multiplier that turns it back into the summed figure on the card (x window seconds).
            "decode_stream_tok_s": ((d("generation_tokens_total") / (d("inter_token_latency_seconds_sum")
                                                                     or d("request_decode_time_seconds_sum")))
                                    if (d("inter_token_latency_seconds_sum")
                                        or d("request_decode_time_seconds_sum")) > 0
                                    else None),
            "decode_time_s": (d("inter_token_latency_seconds_sum")
                              or d("request_decode_time_seconds_sum")) or None,
            "decode_streams": ((d("inter_token_latency_seconds_sum") / dt)
                               if (have and dt and d("inter_token_latency_seconds_sum") > 0) else None),
            "streams_per_record": (d("inter_token_latency_seconds_count") / d("iteration_tokens_total_count"))
                                  if d("iteration_tokens_total_count") > 0 else None,
            # aggregate / running: a rate for the stream you are watching, available while it runs (1/itl
            # is not -- see the block above). Exact only when the streams run at the same rate.
            "stream_tok_s_live": (gen_rate / run_now) if (gen_rate is not None and run_now >= 1) else None,
            # tokens of context added per second, from the live gauge. An estimate: it counts blocks, so it
            # tracks prefill work within a few percent (measured: 5,787 tok/s against a true 5,459 over the
            # same 51,859-token prefill) and goes NEGATIVE when requests finish and free blocks.
            "kv_tok_s": per(kv_now - kv_was) if (kv_now is not None and kv_was is not None) else None,
            "ttft_ms": mean("time_to_first_token_seconds"), "itl_ms": itl, "tpot_ms": tpot,
            "stream_tok_s": (1e3 / tpot) if tpot else ((1e3 / itl) if itl else None),
            # tokens a step turns into, from the two families' means: 1.0 without speculation, up to
            # 1 + num_speculative_tokens with it. This is the factor that makes the step rate and the token
            # rate differ, so the page can put both on one line instead of choosing between them.
            "tokens_per_step": (itl / tpot) if (itl and tpot) else None,
            "e2e_ms": mean("e2e_request_latency_seconds"), "queue_ms": mean("request_queue_time_seconds"),
            "prefill_ms": mean("request_prefill_time_seconds"), "decode_ms": mean("request_decode_time_seconds"),
            "prompt_tokens_mean": meanc("request_prompt_tokens"),
            "generation_tokens_mean": meanc("request_generation_tokens"),
            # generated tokens per iteration RECORD in this window -- a total across streams, deliberately not a
            # per-stream mean: on a prefill-heavy launch this is ~2-4 while a lone stream reaches ~2.3 tokens a
            # step of its own, and the difference is fan-out and step time, not a per-stream average (the census
            # is in notes/context-256k.md). Records, not steps, at 0.32: a whole chunked prefill lands in one.
            "gen_per_step": (d("generation_tokens_total") / d("iteration_tokens_total_count"))
                            if d("iteration_tokens_total_count") > 0 else None,
            "iters_per_req": (d("iteration_tokens_total_count") / nrec) if nrec else None,
            "tokens_per_iter": (d("iteration_tokens_total_sum") / d("iteration_tokens_total_count"))
                               if d("iteration_tokens_total_count") > 0 else None,
            "drafts_per_req": (drafts / nrec) if nrec else None,
            "accept_pct": (100.0 * accepted / dgrams) if dgrams > 0 else None,
            "accepted_per_draft": (accepted / drafts) if drafts > 0 else None,
            "preemptions": d("num_preemptions_total") if have else None}
    return {"mode": mode, "at": time.time(), "model_name": info.get("model_name"), "config": info,
            "live": live, "rate": rate, "since": since(cur, g),
            "history": hist, "requests_kept": kept, "metrics_seen": len(cur)}


# -------------------------------------------------------------------------------------- gpu sysfs
def _f(s):
    try:
        return float(str(s).split()[0])
    except (IndexError, ValueError):
        return None


SMI_DEFAULT = ["rocm-smi", "--showbus", "--showuse", "--showmeminfo", "vram", "--showtemp",
               "--showpower", "--showclocks", "--showproductname", "--json"]


def read_smi(command, timeout=8.0):
    """busy% / VRAM / temperature / power / clocks from `rocm-smi --json`, keyed by PCI bus id so the
    numbers land on the card the sysfs describes instead of next to it.

    Opt-in (--smi), and deliberately not the default: rocm-smi opens /dev/kfd on every call, which on a
    box you are measuring is a perturbation, not a read. It is worth having where the sysfs answers
    EBUSY, which on this box is most of it. Key names move between ROCm versions, so this matches on
    substrings and drops "N/A" instead of expecting a schema. Units: degrees C, watts, MHz -- as
    rocm-smi prints them, unlike the sysfs' millidegrees.
    """
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
        data = json.loads(out[out.index("{"): out.rindex("}") + 1])
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return None, f"{type(e).__name__}: {str(e)[:200]}"
    keys = (("gpu use", "busy_pct"), ("vram total used", "vram_used"), ("vram total memory", "vram_total"),
            ("total visible vram", "vis_vram_used"), ("edge", "temp_c"), ("junction", "temp_c"),
            ("graphics temperature", "temp_c"), ("package power", "power_w"), ("device name", "name"),
            ("product name", "name"), ("pci bus", "bus"))
    by_bus = {}
    for card, vals in (data or {}).items():
        row = {}
        for k, v in (vals or {}).items():
            v = str(v).strip()
            if not v or v.upper() in ("N/A", "NULL", "0X0"):
                continue
            kl = k.lower()
            for pat, key in keys:
                if pat in kl:
                    if row.get(key) is None:
                        row[key] = v if key in ("name", "bus") else _f(v)
                    break
            else:
                if "frequency" in kl and ("mhz" in kl or "clock" in kl):
                    if "sclk" in kl and row.get("sclk_mhz") is None:
                        row["sclk_mhz"] = _f(v)
                    elif "mclk" in kl and row.get("mclk_mhz") is None:
                        row["mclk_mhz"] = _f(v)
        if not row:
            continue
        row["smi_card"] = card
        row["bus"] = (row.get("bus") or "").lower().replace("0000:", "")
        by_bus[row["bus"] or card] = row
    return by_bus, None


def merge_smi(gpus, by_bus):
    """Fill only what the sysfs refused to answer, and say which number came from where."""
    seen = set()
    for g in gpus:
        row = by_bus.get(g.get("bus") or "")
        if not row:
            continue
        seen.add(g.get("bus"))
        g.setdefault("from_smi", [])
        for k, v in row.items():
            if k in ("bus", "smi_card") or v is None:
                continue
            if g.get(k) is None:
                g[k] = v
                g["from_smi"].append(k)
    for bus, row in by_bus.items():                     # a card the sysfs root does not describe at all
        if bus in seen:
            continue
        g = {"card": row.get("smi_card", bus), "name": row.get("name") or "amdgpu", "bus": bus,
             "unread": [], "from_smi": [], "vram_used": None, "vram_total": None}
        for k in ("busy_pct", "mem_busy_pct", "vram_used", "vram_total", "temp_c", "power_w",
                  "sclk_mhz", "mclk_mhz", "name"):
            if row.get(k) is not None:
                g[k] = row[k]
                g["from_smi"].append(k)
        gpus.append(g)
    return gpus


def read_host():
    """The box the launch runs on: CPU model, thread count, RAM, kernel, uptime - all from procfs."""
    def cat(p):
        try:
            return Path(p).read_text()
        except OSError:
            return ""

    cpu = ""
    for line in cat("/proc/cpuinfo").splitlines():
        if line.lower().startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    mem = 0
    for line in cat("/proc/meminfo").splitlines():
        if line.startswith("MemTotal:"):
            mem = int(line.split()[1]) * 1024
            break
    try:
        up = float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError):
        up = None
    u = os.uname()
    return {"cpu": cpu, "threads": os.cpu_count(), "ram": mem, "kernel": f"{u.sysname} {u.release}",
            "hostname": u.nodename, "uptime_s": up}


def _num_file(p):
    try:
        return float(p.read_text().strip())
    except (OSError, ValueError):
        return None


def kfd_cards(root="/sys/class/kfd/kfd"):
    """gpu_id -> {'node': <kfd node number>, 'bus': 'c3:00.0'} for every GPU node the driver knows.

    The node NUMBER is the order `HIP_VISIBLE_DEVICES` indexes into, and `location_id` in the node's properties is
    the PCI devfn in hex (49920 = 0xc300 -> c3:00.0). Read from here rather than asked of HIP because the page has
    to be able to say which card a rank holds WITHOUT trusting the enumeration order the operator may have just
    shuffled on purpose (`GPUS=3,0,1,2`, notes/bug-causal-conv1d-oob.md §15: the fault followed the CARD, and that
    sentence is only available if rank->card is measured). Same ground truth as tools/gpu-rank-map.py."""
    out = {}
    for n in sorted(Path(root).glob("topology/nodes/*")):
        try:
            props = (n / "properties").read_text()
        except OSError:
            continue
        if not props.startswith("cpu_cores_count 0"):        # a GPU node carries no CPU cores
            continue
        try:
            gid = int((n / "gpu_id").read_text().strip())
        except (OSError, ValueError):
            continue
        loc = [l.split()[1] for l in props.splitlines() if l.startswith("location_id")]
        if not loc:
            continue
        d = int(loc[0])
        out[gid] = {"node": int(n.name.split("/")[-1]) if "/" in str(n) else int(str(n).rsplit("/", 1)[-1]),
                    "bus": "%02x:%02x.0" % (d >> 8, d & 0xFF)}
    return out


def rank_holds(root="/sys/class/kfd/kfd", want=("VLLM::Worker",), proc_root="/proc"):
    """{pid: {'rank': 'VLLM::Worker_TP1', 'bus': 'c3:00.0', 'gib': 28.8}} -- which card each rank OWNS.

    Not `/proc/<pid>/fd`, which is the obvious guess and identifies nothing: every rank keeps all four
    `/dev/dri/renderD*` open for P2P, so the fd list printed all four for all four (measured 2026-11-15 while
    trying to tell rank from card). KFD keeps a per-process, per-GPU record instead, and the owning rank is the
    one showing ~28.8 GiB where the others show scratch -- which is also, on its own, the answer to "are any
    ranks still holding the GPUs after the engine died" (see engine_state).

    Empty dict means no such process, which is a fact worth reporting; None means the records could not be read.
    `proc_root` exists so a test can hand in a fake /proc: the test must be able to ask "which rank owns which
    card" without holding a card, and a fake KFD tree alone would find no cmdline to match.
    """
    try:
        procs = list(Path(root, "proc").iterdir())
    except OSError:
        return None
    byid = {gid: v["bus"] for gid, v in kfd_cards(root).items()}
    out = {}
    for p in procs:
        pid = p.name
        if not pid.isdigit():
            continue
        try:
            title = Path(proc_root, pid, "cmdline").read_bytes().split(b"\0")[0].decode("utf-8", "replace")
        except OSError:
            continue
        if not any(title.startswith(w) for w in want):
            continue
        best = None
        for f in p.glob("vram_*"):
            gid = int(f.name.rsplit("_", 1)[1]) if f.name.rsplit("_", 1)[-1].isdigit() else None
            if gid is None:
                continue
            vals = [x for x in (_num_file(f),) if x is not None]
            if not vals:
                continue
            if best is None or vals[0] > best[0]:
                best = (vals[0], gid)
        out[int(pid)] = {"rank": title, "pid": int(pid),
                         "bus": byid.get(best[1]) if best else None,
                         "gib": round(best[0] / 2**30, 1) if best and best[0] > 2**30 else None}
    return out


FAULT_RE = re.compile(r"amdgpu (?:[0-9a-f]{4}:)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]):\s*\[gfxhub\] page fault")
FAULT_PID_RE = re.compile(r"pid (\d+)")
JOURNAL_CMD = ("journalctl", "-k", "--boot", "--no-pager", "-o", "short-iso", "-g",
               "gfxhub|Process .* pid")


def kernel_faults(command=None, timeout=8.0):
    """The driver's own page-fault lines, counted per card and timed -- the only record of this box's faults.

    Six `[gfxhub] page fault` events this hunt turned on were visible nowhere else: the engine's log shows the
    symptom (`illegal memory access`) at whatever kernel op was next, and the driver names the PCI function and
    the pid, which is what made §15's card-vs-rank answer possible. `-g` filters inside the journal, so the read
    stays small whatever the journal's size; `-A` is NOT a journalctl option (it is `--after-boot`), and a
    mistyped flag makes journalctl print a usage line to stderr and NOTHING to stdout -- which is how this read
    first reported "0 faults" on a box that had had six today. So the exit status is checked, and a failed read
    is reported as an error, never as a zero.

    Returns a dict, always: {'total', 'by_card', 'last', 'error'} -- `error` non-None (and total None) when the
    journal cannot be read, because "no faults" and "cannot see the kernel log" are different claims and only
    one of them is evidence about the card."""
    # `or`, not a default argument: cfg.get("journal_cmd") hands in None for "not set", and a None that reaches
    # list() is a TypeError in a daemon thread -- a dead thread and a row that silently never fills. That is how
    # this first shipped: the thread died at startup and the row stayed empty.
    command = command or JOURNAL_CMD
    try:
        r = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"total": None, "events": None, "by_card": {}, "last": None, "list": [],
                "error": f"{type(exc).__name__}: {exc}"}
    if r.returncode != 0:
        first = ((r.stderr or r.stdout or "").strip().splitlines() or [""])[0]
        return {"total": None, "events": None, "by_card": {}, "last": None, "list": [],
                "error": f"journalctl exited {r.returncode}: {first}"}
    per, last, pend, log = {}, None, None, []
    for line in r.stdout.splitlines():
        m = FAULT_RE.search(line)
        if m:
            bus = m.group(1).lower()
            per[bus] = per.get(bus, 0) + 1
            stamp = (line.split(" kernel:")[0].strip().split() or [""])[0]
            ev = {"at": stamp, "epoch": _epoch(stamp), "card": bus, "pid": None}
            log.append(ev)
            last = ev
            pend = bus
            continue
        if pend is not None and last is not None and last.get("pid") is None:
            pm = FAULT_PID_RE.search(line)
            if pm:
                last["pid"] = int(pm.group(1))
                pend = None
    # `total` counts the lines the driver wrote; `events` counts distinct (stamp, card) pairs, because ONE crash
    # can write several -- measured on this box: 11 lines across 8 events since boot, three of them at the same
    # second on 11-06 07:45:03. Only the line count overstates how many times the machine died; only the event
    # count hides that the driver reported more than one fault for one of them. So both are carried, and `list`
    # carries each event with its epoch so the page can ask WHICH of them belong to the launch it is looking at
    # (fault_window) instead of reporting since-boot forever.
    return {"total": sum(per.values()), "events": len({(e["at"], e["card"]) for e in log}), "by_card": per,
            "last": last, "list": log[-FAULT_KEEP:], "error": None, "at": time.time()}


def _epoch(stamp):
    """An ISO stamp from `journalctl -o short-iso` -> epoch seconds, or None if this kernel prints another form.

    None is carried rather than guessed at: an event whose stamp cannot be read cannot be attributed to a launch,
    and the page has to be able to say that instead of picking a side.
    """
    try:
        return datetime.fromisoformat(stamp).timestamp()
    except (ValueError, TypeError):
        return None


ALERT_DEFAULT = str(Path(__file__).resolve().parent.parent / ".r9700-state" / "ALERT.json")
NOTIFY_DEFAULT = str(Path(__file__).resolve().parent.parent / ".r9700-state" / "notify.json")
NOTIFY_LAST_DEFAULT = str(Path(__file__).resolve().parent.parent / ".r9700-state" / "notify-last.json")
# The perception layer (serve/percept.sh) is on demand and publishes no port, so its live numbers are its run
# ledger. The Monitor on the engine's port reads the ledger itself rather than fanning out to a page it does not
# own -- and it reads it through the SAME aggregation serve/percept-watch.py uses, because two aggregations of
# one file are two claims. PERCEPT_JOURNAL moves the file; PERCEPT_PAGE is the link target for the page that
# does own that ledger (serve/percept-watch.py, on PERCEPT_WATCH in the port map).
PERCEPT_JOURNAL = os.environ.get("PERCEPT_JOURNAL",
                                 str(Path(__file__).resolve().parent.parent
                                     / ".r9700-state" / "percept-runs.jsonl"))
PERCEPT_PAGE = os.environ.get("PERCEPT_PAGE", "").strip()
# The perception layer's HTTP front (serve/percept-api.py, PERCEPT in the port map). webui.sh hands the URL over
# from the map for the same reason it hands PERCEPT_PAGE over: this file does not own port numbers, and a page
# that guessed one would advertise an address nothing is listening on.
PERCEPT_API_URL = os.environ.get("PERCEPT_API_URL", "").strip()


def _load_percept_stats():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "percept_stats", Path(__file__).resolve().parent / "lib" / "percept-stats.py")
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:                                             # noqa: BLE001 -- a page degrades, it does not die
        return None


PERCEPT_STATS = _load_percept_stats()


def _load_fleet():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fleet", Path(__file__).resolve().parent / "lib" / "fleet.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FLEET = _load_fleet()
# Who the CPU serves are, as "name=url" entries pointing at each watcher's own state.json. The shell owns the port
# map (serve/lib/ports.sh), so webui.sh hands this over rather than this file guessing numbers: an unset spec means
# this port has nothing to say about sidecars, and /api/sidecars stays unanswered (404) rather than answering an
# empty list -- an empty list and no route look the same to a card and mean opposite things to an operator.
FLEET_SPEC = [e for e in os.environ.get("R9K_FLEET", "").replace(",", " ").split() if e]
# The admission gate's counters live in the door's process (serve/gateway.py). A port that does not run the gate
# mirrors the door's answer or says nothing; it does not reconstruct a gate it is not running.
GATE_URL = os.environ.get("R9K_GATE_URL", "").strip()
FLEET_CACHE = FLEET.SyncCache(float(os.environ.get("R9K_FLEET_TTL", "1.5")))
GATE_CACHE = FLEET.SyncCache(float(os.environ.get("R9K_GATE_TTL", "1.5")))

# The usage strings (serve/lib/percept-usage.py) answer the question the About page used to leave unanswered: the
# engine, the embedder and the reranker all take curl, and the perception layer takes a launcher. The commands and
# the measured costs live in that file, so the page cannot drift from them, and they are Latin because the web
# assets ship a Latin font subset (tests/test_webui.py checks the glyphs the pages emit).
PERCEPT_USAGE = None
PERCEPT_SH = Path(__file__).resolve().parent / "percept.sh"
_PERCEPT_DEF = {"mtime": None, "meta": {}}


def _load_percept_usage():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "percept_usage", Path(__file__).resolve().parent / "lib" / "percept-usage.py")
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:                                             # noqa: BLE001
        return None


PERCEPT_USAGE = _load_percept_usage()


def _load_sibling(name, rel):
    """A dash-named sibling module, or None. The shape _load_percept_usage() already uses; a file name with a dash
    in it is not importable by name, and the alternative -- copying the parser into this file -- leaves two of them.
    Measured on this box 2026-12-12: loading serve/percept-api.py costs 0.049 s and 57 module globals, and its
    module level is stdlib only (email, wave, http.server, subprocess), so the cost is the stat and nothing more.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / rel)
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:                                             # noqa: BLE001
        return None


# The upload's rules (serve/lib/lora-store.py) and its form parser (serve/percept-api.py's parse_multipart, the
# stdlib MIME parser behind /v1/audio/transcriptions). Both are loaded, never copied, so a change to either reaches
# the endpoint -- and so the endpoint and tools/lora_check.py cannot drift apart on what a valid adapter is.
LORA_STORE = _load_sibling("lora_store", "lib/lora-store.py")
PERCEPT_API = _load_sibling("percept_api", "percept-api.py")
_LORA_PACK = {"at": 0.0, "engine": None, "pack": None, "leaves": None}


def lora_cfg(engine=None, ttl=60.0):
    """The store's knobs, pointed at THIS serve: the engine is the upstream this monitor relays to, and the pack is
    $LORA_PACK or else the root the engine's own /v1/models reports -- checked against the model actually being
    served, not against a path written down in a note. Cached for ttl seconds because every listing would
    otherwise ask the engine.
    """
    if LORA_STORE is None:
        return None
    c = LORA_STORE.cfg()
    if engine:
        c["engine"] = engine.rstrip("/")
    now = time.time()
    if c["pack"] is None and now - _LORA_PACK["at"] > ttl:
        pack, _ = LORA_STORE.pack_from_engine(c["engine"], timeout=min(c["timeout"], 10.0))
        _LORA_PACK.update(at=now, engine=c["engine"], pack=pack, leaves=LORA_STORE.pack_leaves(pack) if pack else None)
        # No engine-equality precondition here. The first version required _LORA_PACK["engine"] == c["engine"], and
        # the record starts at None, so the one comparison that mattered -- the first -- was always false and the
        # pack was never fetched: GET /api/lora reported pack=None and the target check answered "NOT CHECKED" on a
        # box whose engine names its root in /v1/models. Found on this box 2026-12-12.
    if c["pack"] is not None:
        _LORA_PACK.update(at=now, engine=c["engine"], pack=c["pack"], leaves=LORA_STORE.pack_leaves(c["pack"]))
    c["pack"] = _LORA_PACK["pack"]
    c["leaves"] = _LORA_PACK["leaves"]
    return c


def lora_listing(engine=None):
    c = lora_cfg(engine)
    if c is None:
        return {"error": {"message": "serve/lib/lora-store.py did not load", "type": "server"}}
    out = LORA_STORE.listing(c["root"], leaves=c["leaves"], max_rank=c["max_rank"], pack=c["pack"])
    out["engine"] = c["engine"]
    out["pack"] = str(c["pack"]) if c["pack"] else None
    out["max_rank"] = c["max_rank"]
    return out


def percept_defaults():
    """serve/percept.sh's own defaults, re-read when the launcher changes, with the machine-local file's values
    laid on top -- the launcher sources that file at run time, and SHERPA_HOME lives there, so a page that read
    only the launcher's fallbacks would say the runtime is missing on a box that has it."""
    if PERCEPT_USAGE is None or getattr(PERCEPT_USAGE, "MODELS", None) is None:
        return {}
    try:
        mt = PERCEPT_SH.stat().st_mtime
    except OSError:
        mt = None
    if mt != _PERCEPT_DEF["mtime"] or not _PERCEPT_DEF["meta"]:
        _PERCEPT_DEF.update(mtime=mt, meta=PERCEPT_USAGE.MODELS.launcher_defaults(PERCEPT_SH))
    meta = dict(_PERCEPT_DEF["meta"])
    local = env_file(os.environ.get("LOCAL_ENV")
                     or str(Path.home() / ".config" / "r9700-stack" / "native.env"))
    for k in ("SHERPA_HOME", "SHERPA_BIN", "MODEL_DIR", "MEM_FLOOR"):
        if local["vars"].get(k):
            meta[k] = local["vars"][k]
    return meta


def perception_view(now=None):
    """The perception layer's ledger, summarized for the Monitor. Empty-with-a-reason beats a card of em-dashes:
    a missing ledger means this box has never run the layer, and the page should be able to say that."""
    if PERCEPT_STATS is None:
        return {"stats_error": "serve/lib/percept-stats.py did not load", "journal": PERCEPT_JOURNAL,
                "page": PERCEPT_PAGE or None}
    view = PERCEPT_STATS.summarize(PERCEPT_STATS.read_journal(PERCEPT_JOURNAL, 200), now)
    view["journal"] = PERCEPT_JOURNAL
    view["page"] = PERCEPT_PAGE or None
    # The call instructions ride the same payload the About page already fetches. Model sizes come from stat()
    # through the shared file table, so a model fetched after this serve started changes the page instead of
    # turning it into a stale claim; a group that is absent is stated inside its own command block, because a
    # command that would refuse, printed without a word, reads as a broken box rather than a missing capability.
    if PERCEPT_USAGE is not None and getattr(PERCEPT_USAGE, "MODELS", None) is not None:
        meta = percept_defaults()
        inv = PERCEPT_USAGE.MODELS.model_inventory(meta)
        view["usage"] = [{"id": i, "caption": c, "cmd": t}
                         for i, c, t in PERCEPT_USAGE.blocks(inv, PERCEPT_API_URL)]
        view["model_rows"] = [{"label": l, "value": v} for l, v in PERCEPT_USAGE.model_rows(inv)]
        view["summary"] = PERCEPT_USAGE.summary(PERCEPT_JOURNAL, inv, meta)
        # The HTTP half, read from the front's own tables through the same module: the ids a reader pastes and
        # the ids the front answers with have to be one fact. `front` is the URL serve/webui.sh handed over from
        # the port map; unset means this process does not know it, and the page then shows one address (the
        # door's) rather than guessing a second.
        if getattr(PERCEPT_USAGE, "http_facts", None) is not None:
            view["http"] = PERCEPT_USAGE.http_facts(PERCEPT_API_URL)
    return view

# The webhook's wire format is not reimplemented here: setup.py raises the alert and this process configures and
# tests the channel, and two implementations of one POST is how an alert ends up silently refused by the robot's
# keyword filter while both programs believe they sent it. The import is guarded, not fatal: a serve whose pages
# cannot reach the notifier still alerts on the page and in the ledger, and says why the ping did not go out.
try:
    import notify as NOTIFY                        # serve/notify.py -- same directory as this file
    NOTIFY_ERROR = None
except ImportError as exc:                         # pragma: no cover - the file ships with the repo
    NOTIFY, NOTIFY_ERROR = None, f"serve/notify.py is not importable: {exc}"


def notify_view(cfg_path=NOTIFY_DEFAULT, last_path=NOTIFY_LAST_DEFAULT, token=None):
    """What a page may know about the alert channel: where it points, whether it WORKED, and never the token.

    Read on demand rather than cached: an operator saving a webhook from the About page expects the page to agree
    with the file they just changed, and two small local files per poll is nothing next to the /metrics read.
    """
    out = {"path": str(cfg_path), "configured": False, "channel": None, "error": None,
           "keyword_default": (getattr(NOTIFY, "KEYWORD", "R9700")), "last": None,
           "notifier_error": NOTIFY_ERROR}
    if NOTIFY is None:
        out["error"] = NOTIFY_ERROR
        return out
    cfg, err = NOTIFY.load(cfg_path)
    out["error"] = err
    if cfg:
        out["configured"] = True
        out["channel"] = NOTIFY.mask(cfg)
    out["last"] = NOTIFY.last(last_path)
    if token:
        out["token"] = token                       # the write token; see H.notify_write
    return out


def live_alert(path=None, now=None):
    """The hardware alert setup.py raised, if one is standing -- with its age, because a week-old claim and a
    claim made a minute ago are different sentences.

    setup.py writes `.r9700-state/ALERT.json` when one PCI function takes `HW_ALERT_N` driver page-fault events
    inside `HW_ALERT_WINDOW_S` -- the point at which the honest action stops being `./setup.sh` and starts being
    opening the case and swapping slots (notes §20: six read faults by `SQC (data)` on ring 24 on `c3:00.0` in
    one day, on a card the fault was already shown to follow). The page has to carry it, because a box that
    restarts itself is exactly a box that can make a hardware problem invisible: the restart keeps the engine
    online, the alert is what says the card still needs looking at.

    None when there is no such file -- the normal state, and reported as no alert rather than as an error. A
    file that exists but cannot be read or parsed arrives as None PLUS an error string, never as "no alert":
    on this box a failed read has already once been mistaken for a zero.
    """
    path = path or ALERT_DEFAULT
    try:
        row = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"error": f"cannot read {path}"}
    if not isinstance(row, dict):
        return {"error": f"{path} is not an object"}
    out = dict(row)
    if isinstance(row.get("at"), (int, float)):
        out["age_s"] = max(0.0, (time.time() if now is None else now) - row["at"])
    return out


def fault_window(faults, launch_at):
    """Split one journal read into 'this launch' and 'earlier this boot', against the launch's start epoch.

    A `[gfxhub] page fault` is not a transient blip -- it is a rank dying, and the launch that took it is over. So
    a badge counting since boot shouts forever about a launch that no longer exists. This splits the same read so
    the card can be loud about the engine it is describing and quiet about the history, while the row keeps both.

    `launch_at` None, or a journal read that failed, returns now/earlier None: the page then prints the since-boot
    numbers with the anchor named, because "cannot attribute" must never be rendered as "this launch is clean".
    """
    if not faults or faults.get("total") is None or launch_at is None:
        return {"now": None, "earlier": None, "anchor": launch_at}
    evs = faults.get("list") or []
    now = [e for e in evs if e.get("epoch") is not None and e["epoch"] >= launch_at]
    unknown = [e for e in evs if e.get("epoch") is None]
    now_by_card, boot_by_card = _per_card(now), (faults.get("by_card") or {})
    earlier_by_card = {b: n - now_by_card.get(b, 0) for b, n in boot_by_card.items()
                       if n - now_by_card.get(b, 0) > 0}
    return {"anchor": launch_at,
            "now": {"total": len(now), "events": len({(e["at"], e["card"]) for e in now}), "by_card": now_by_card},
            # An unparseable stamp is counted neither here nor there; `unattributed` says how many, so the two
            # numbers adding up short is explainable rather than a quiet arithmetic hole.
            "unattributed": len(unknown),
            "earlier": {"total": max(0, faults["total"] - len(now) - len(unknown)),
                        "events": max(0, (faults.get("events") or 0)
                                      - len({(e["at"], e["card"]) for e in now})),
                        "by_card": earlier_by_card}}


def _per_card(events):
    out = {}
    for e in events:
        out[e["card"]] = out.get(e["card"], 0) + 1
    return out


def engine_state(health, holds):
    """'alive' | 'loading' | 'dead' | 'wedged', from the sidecar's own two facts.

    The distinction that was missing on 2026-11-15: the engine died, its three surviving ranks went on holding
    ~32 GiB each, the tmux session stayed up, and both the record and the page described a healthy box for 26
    minutes. `health` is the last /health code the sidecar saw (None: never answered, so LOADING, not dead: a
    launch that has never answered is a launch that is still coming up); `holds` is the count of ranks KFD still
    reports as holding the GPUs. Ranks alive with no health answer is the wedged state -- and it is actionable,
    because clearing it is the recipe's own STOP."""
    n = len([h for h in (holds or {}).values() if h.get("gib")])
    if health == 200:
        return "alive", n
    if health is None:
        return "loading", n
    return ("wedged" if n else "dead"), n


def launch_anchor(meta=None, hub_started=None):
    """The earliest evidence this box has of WHEN the launch being described started, or None.

    Needed because a fault count has to say whose faults they are: the launch on screen or one of the earlier ones
    this boot. Candidates, and the reason for each -- the launch's own log file, created by the recipe at the
    moment of launch (`.r9700-state/launch.json`'s `log`, e.g. `setup-132052.log`), which works even for a sidecar
    that started in the middle of a launch; and this Hub's own start, which in the merged page IS the serve's
    start. The MINIMUM, deliberately: an anchor that is too late would file a fault of the current launch under
    "earlier", and that is the one mistake this split must not make. Too early only ever over-attributes, which
    the page shows as history it says it is unsure about.
    """
    cands = []
    if hub_started:
        cands.append(float(hub_started))
    for p in ((meta or {}).get("log"),):
        try:
            cands.append(os.stat(p).st_ctime)
        except (OSError, TypeError, ValueError):
            continue
    return min(cands) if cands else None


def read_gpus(root):
    """Per-card state from the amdgpu sysfs: no ROCm runtime, no container, nothing started on the card.

    Read tolerantly and say what could not be read: which attributes answer depends on the state of the card,
    and on this box it has flipped within a day. With nothing running, all four answered EBUSY and only the VRAM
    files replied (57 MiB); with the serve holding a context on each, gpu_busy_percent (99), temp1_input (61-72
    C), power1_average (232-440 W) and the labelled sclk (2.7-3.3 GHz) all answer. So "refused" and "zero" are
    different states and the page must not confuse them: a card that answers nothing is unreadable, never busy 0%."""
    gpus = []
    for card in sorted(Path(root).glob("card[0-9]*")):
        dev = card / "device"
        if not dev.is_dir():
            continue

        def num(p):
            try:
                return float(p.read_text().strip())
            except (OSError, ValueError):
                return None

        vals, unread = {}, []
        for key, name in (("busy_pct", "gpu_busy_percent"), ("mem_busy_pct", "mem_busy_percent"),
                          ("vram_used", "mem_info_vram_used"), ("vram_total", "mem_info_vram_total"),
                          ("gtt_used", "mem_info_gtt_used")):
            p = dev / name
            if p.exists():                              # exists but unreadable is the interesting case
                v = num(p)
                if v is None:
                    unread.append(name)
                else:
                    vals[key] = v
        if not vals:                                      # not a GPU (or no readable counters at all)
            continue
        # hwmon: names move between kernels -- power1_input / power1_average, and the clock files are
        # labelled sclk and mclk, which is the SM clock the load-time mysteries are always about. The sensor
        # directory itself moves too: on the stack this box runs it is device/hwmon/hwmonN, and it used to be
        # device/hwmonN. Globbing only the second form is how the Monitor showed a blank temperature and power
        # for months on a box whose files read perfectly well (measured 2026-11-02: temp1_input 65000,
        # power1_average 205000000, freq1_label "sclk" -> 3311000000, and `unread` empty the whole time).
        # ...and temperatures are read BY LABEL, because there are three of them and the first is the least
        # interesting: edge / junction / mem. Reading temp1 (edge) is what made one card look 10 C hotter than
        # its neighbours while its die sat at everyone else's temperature and its GDDR7 sat at 96 C (measured
        # 2026-11-02, 180 s at 1 Hz, four cards at 291-293 W each): the anomaly was in the board and memory,
        # which temp1 cannot see. Junction is the headline because it is the sensor with a published limit
        # (temp*_crit = 110 C) and the one the fan map follows; mem has no published threshold on these cards,
        # so it is shown and never coloured.
        temps, crit, crits, fan, pwm = {}, None, {}, None, None
        power = sclk = mclk = cap = None
        for hm in sorted(dev.glob("hwmon*")) + sorted(dev.glob("hwmon*/hwmon*")):
            for f in hm.glob("temp*_label"):
                try:
                    lab = f.read_text().strip().lower()
                except OSError:
                    continue
                stem = f.name[:-len("_label")]
                got = num(hm / (stem + "_input"))
                if got is None:
                    continue
                temps.setdefault(lab, got / 1e3)
                e = num(hm / (stem + "_emergency"))
                if e is not None:
                    crits.setdefault(lab + "_emergency", e / 1e3)
                c = num(hm / (stem + "_crit"))
                if c is not None:
                    crits.setdefault(lab, c / 1e3)      # every sensor carries its OWN limit and its own
                    if crit is None:                    # emergency point: junction 110/115, mem 108/113
                        crit = c / 1e3
            t1 = num(hm / "temp1_input")                # a kernel with no labels still gets what it had
            if t1 is not None:
                temps.setdefault("edge", t1 / 1e3)
            power = power if power is not None else (num(hm / "power1_input") or num(hm / "power1_average"))
            cap = cap if cap is not None else (num(hm / "power1_cap") or num(hm / "power1_cap_max"))
            fan = fan if fan is not None else num(hm / "fan1_input")
            pwm = pwm if pwm is not None else num(hm / "pwm1")
            for f in hm.glob("freq*_label"):
                try:
                    lab = f.read_text().strip()
                except OSError:
                    continue
                got = num(hm / (f.name[: -len("_label")] + "_input"))
                if got is None:
                    continue
                if lab == "sclk" and sclk is None:
                    sclk = got
                elif lab == "mclk" and mclk is None:
                    mclk = got
        try:
            name = (dev / "product_name").read_text().strip()
        except OSError:
            name = "amdgpu"
        bus = None                                        # the join key for rocm-smi, whose card indices
        try:                                              # are its own
            m = re.search(r"PCI_SLOT_NAME=(\S+)", (dev / "uevent").read_text())
            bus = m.group(1).lower().replace("0000:", "") if m else None
        except OSError:
            pass
        vals.update({"card": card.name, "name": name, "bus": bus,
                     # temp_c is the headline sensor: junction where the card publishes it (limit-bearing and
                     # fan-relevant), edge only as the fallback an unlabelled kernel leaves us with.
                     "temp_c": temps.get("junction") or temps.get("edge"),
                     "temp_junction_c": temps.get("junction"), "temp_edge_c": temps.get("edge"),
                     "temp_mem_c": temps.get("mem"), "temp_crit_c": crits.get("junction") or crit,
                     "temp_mem_crit_c": crits.get("mem"),
                     "temp_mem_emerg_c": crits.get("mem_emergency"),
                     # Fan duty belongs in the thermal story: the loop follows the junction, so a card can run a
                     # lower duty than its neighbours while its memory is the hottest thing on the box.
                     "fan_rpm": fan, "pwm": pwm,
                     "power_w": (power / 1e6) if power else None,
                     # The power ceiling is what makes a power waveform mean anything: a card pinned at its cap
                     # and one idling at 205 of 500 W look identical on an autoscaled axis.
                     "power_cap_w": (cap / 1e6) if cap else None,
                     "sclk_mhz": (sclk / 1e6) if sclk else None, "mclk_mhz": (mclk / 1e6) if mclk else None,
                     "unread": unread})
        gpus.append(vals)
    return gpus


# --------------------------------------------------------------------------------------- pcie sysfs
# PCIe: what is actually collectable here, measured rather than assumed.
#
# Not throughput. The counters that would answer "how many bytes crossed the link" -- BANDWIDTH,
# CURRENT_BANDWIDTH_SENT / _RECEIVED, MAX_PACKET_SIZE, REPLAY_COUNT -- all answer N/A on these RDNA4 cards for
# every GPU (one amd-smi probe each), and the kernel exposes no byte counter either. What CAN be watched, for
# free, is the link layer: the speed and width every link negotiated, and the AER error counters the kernel keeps
# for each device and for every bridge above it. Ordinary user, no root, no /dev/kfd, a few dozen file reads.
#
# That is exactly the evidence the reset storm was missing. Measured on this box since the 11:07 boot: upstream
# port 0000:c4:00.0 holding 24 correctable (all BadTLP), 0000:c1:00.0 holding 3, the switch downstream ports
# 0000:c5:00.0 and 0000:05:00.0 one each, the GPU endpoints 0000:c6:00.0 and 0000:06:00.0 one each, and every
# link still at its maximum 32.0 GT/s x16 -- the reassuring half of that picture.

PCI_BDF = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-f]$")
AER_FILES = {"cor": "aer_dev_correctable", "nonfatal": "aer_dev_nonfatal", "fatal": "aer_dev_fatal"}
AER_TOTAL = {"cor": "TOTAL_ERR_COR", "nonfatal": "TOTAL_ERR_NONFATAL", "fatal": "TOTAL_ERR_FATAL"}


def _num(v):
    """A counter that answered is a number; one that did not is None, never 0 -- "the file refused" and
    "the link is at zero" have to stay different all the way to the waveform."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pci_num(path):
    try:
        return int((path).read_text().strip())
    except (OSError, ValueError):
        return None


def _pci_speed(path):
    try:
        return float(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _read_str(path):
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def pci_gen(speed):
    """Which PCIe generation a negotiated speed means: 32.0 GT/s is Gen5, so a card rated Gen5 that
    negotiated 16.0 is running Gen4. The Cards panel prints this one number per card instead of the panel's
    old "32.0 GT/s x16": a person deciding whether to reseat a card reads "Gen4 (max Gen5)", and does not
    read "16.0" as "short by a generation" without a datasheet open. Rates the table does not name (a 64.0
    Gen6 part, an odd training speed) are derived by doubling from Gen1 rather than answered as no generation
    -- the page prints this word, and a missing word reads as a missing sensor. A zero or unreadable rate is
    no generation at all: 0 GT/s is a sysfs read that failed, not Gen1."""
    if not _num(speed) or not float(speed) > 0:
        return None
    g = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}.get(float(speed))
    if g:
        return g
    n, rate = 1, 2.5
    while rate < float(speed) and n < 8:
        n, rate = n + 1, rate * 2
    return n


def _aer(path):
    """An aer_dev_* file: 'BadTLP 24' one per line. Totals split out, the rest kept only if non-zero --
    the full list is 23 counters wide and the ones that matter are the ones that moved.

    Two tokens per line, and the value parsed as a whole number: an earlier version of this tested the value
    string's length instead of the row's, so every count of 10 or more failed to parse -- on this box that
    silently dropped the single most interesting number, 24 correctable BadTLP on 0000:c4:00.0."""
    try:
        rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    except OSError:
        return None, {}
    vals = {row[0]: int(row[1]) for row in rows
            if len(row) == 2 and re.fullmatch(r"-?\d+", row[1])}
    return vals, {n: v for n, v in vals.items() if v and not n.startswith("TOTAL")}


def read_slots(root):
    """`/sys/bus/pci/slots/`: the machine's own answer to "which physical slot is this card in".

    Why this is worth a read of its own: `card2` is a name the driver assigned this boot, and it says nothing
    about the chassis. The thing a person at the machine can act on is the BDF and, through the BIOS's slot
    table, the slot number. Measured on this box (2026-11-03), the four GPUs sit in slots 1, 3, 6 and 8, and the
    addresses are the CARDS' switch upstream ports, not the GPU endpoints -- so the join has to be against the
    chain, not against the GPU's own bus id:

        slot 1 -> 0000:01:00 (card3)   slot 3 -> 0000:c1:00 (card1)
        slot 6 -> 0000:c4:00 (card2)   slot 8 -> 0000:04:00 (card4)

    Readable without root here. Absent on boards whose firmware does not describe slots, in which case the page
    simply has no slot to show.
    """
    out = {}
    try:
        entries = sorted(Path(root).iterdir())
    except OSError:
        return out
    for d in entries:
        addr = _read_str(d / "address")
        if addr:
            out[addr.lower().strip()] = d.name           # '0000:c4:00' -> '6'
    return out


def slot_of(devs, slots):
    """The first node on a chain that the BIOS names a slot for, and which node it was."""
    for d in devs:
        bdf = (d.get("bdf") or "").lower()
        base = bdf.rsplit(".", 1)[0]                     # 0000:c4:00.0 -> 0000:c4:00
        if base in slots:
            return slots[base], d.get("bdf"), d.get("role")
    return None, None, None


def slot_key(slot, bus):
    """Sort key that means *chassis order*, not string order.

    Firmware slot names are not zero-padded and can carry a sub-slot: this box's table reads
    `1, 1-1, 2, 3, 3-1, 4, 6, 8, 10`. Plain `sorted()` puts slot 10 second, which is exactly the kind of
    quietly-wrong ordering a panel can carry for months. A card whose firmware names no slot sorts last, by
    BDF, so an unnamed card never jumps ahead of the chassis order a person is reading off the machine.
    """
    name = str(slot if slot is not None else "")
    m = re.match(r"(\d+)(?:[-.](\d+))?", name)
    if not m:
        return (1, 10 ** 9, 10 ** 9, name, str(bus or ""))
    return (0, int(m.group(1)), int(m.group(2) or 0), name, str(bus or ""))


def order_by_slot(gpus, chains):
    """Put the cards and their PCIe chains in physical-slot order and number them (1-based `pos`).

    Both identities stay on screen: `cardN` is the driver's name and the key that aligns sensor history with
    the chain rows, so it cannot simply be replaced; `pos` is the position in chassis order, which lets the
    page say "chassis #3" without inventing a third name for the same card. Sorting here rather than in the
    page means the API and every consumer (Cards panel, PCIe rows, About page) agree on one order.
    """
    gpus.sort(key=lambda g: slot_key(g.get("slot"), g.get("bus")))
    for i, g in enumerate(gpus, 1):
        g["pos"] = i
    chains.sort(key=lambda c: slot_key(c.get("slot"), c.get("bus")))
    for i, ch in enumerate(chains, 1):
        ch["pos"] = i
    return gpus, chains


def link_facts(chains):
    """What each card needs to state its own link: the generation it negotiated, the rating of the ports above
    it, whether it came up short, and the counters that are printed only when it did. Out of the poll loop on
    purpose, so the parked / x8 / Gen1 cases are checkable against the fake sysfs tree without a poll thread."""
    out = {}
    for ch in chains:
        devs = ch["devices"]
        mxs = max([(d.get("max_speed") or 0) for d in devs]) or None
        mxw = max([(d.get("max_width") or 0) for d in devs]) or None
        out[ch["bus"]] = {
            "gen": pci_gen(ch.get("speed")), "max_gen": pci_gen(mxs),
            "speed": ch.get("speed"), "max_speed": mxs,
            "width": ch.get("width"), "max_width": mxw,
            # `short` is the only trigger for showing anything about errors: negotiated below what the ports
            # here are rated for, in speed or in width (an x8 link on an x16 slot is the same class of fault
            # as a dropped generation, and gets the same fix).
            "short": bool(ch.get("degraded")), "parked": bool(ch.get("parked")),
            "corr": sum((d.get("cor") or 0) for d in devs),
            "uncorr": sum((d.get("nonfatal") or 0) + (d.get("fatal") or 0) for d in devs),
            "bus": ch["bus"], "slot": ch.get("slot"), "chain": [d["bdf"] for d in devs]}
    return out


def read_pcie(root):
    """One chain per GPU endpoint: the card, then each bridge above it, with link state and AER counters."""
    # /sys/bus/pci/slots and /sys/bus/pci/devices are siblings, so the cfg's devices root gives us both.
    slots = read_slots(Path(root).parent / "slots")
    root = Path(root)
    chains = []
    for dev in sorted(root.glob("*")):
        if not PCI_BDF.match(dev.name):
            continue
        try:
            if "amdgpu" not in (dev / "uevent").read_text():
                continue
        except OSError:
            continue
        # sysfs resolves a PCI device into its physical topology, so the parent of the resolved path is the
        # bridge the link hangs off -- walking it gives the whole chain without parsing lspci.
        chain = []
        real = Path(os.path.realpath(dev))
        while True:
            chain.append(_pci_node(root / real.name, real.name, len(chain)))
            if not PCI_BDF.match(real.parent.name):
                break
            real = real.parent
        lows = {k: [d[k] for d in chain if _num(d[k])] for k in ("speed", "width")}
        # Which physical slot this card is in, per the firmware's slot table. The name a person reads at the
        # machine, so it belongs on the row: "card2, slot 6" is something an operator can act on, "card2" is not.
        slot, slot_at, slot_role = slot_of(chain, slots)
        chains.append({"bus": dev.name.replace("0000:", ""), "card": None, "slot": slot,
                       "slot_at": slot_at, "slot_role": slot_role,
                       "devices": chain,
                       "speed": min(lows["speed"]) if lows["speed"] else None,
                       "width": min(lows["width"]) if lows["width"] else None,
                       "degraded": any(_num(d["speed"]) and _num(d["max_speed"]) and d["speed"] < d["max_speed"]
                                       or _num(d["width"]) and _num(d["max_width"]) and d["width"] < d["max_width"]
                                       for d in chain),
                       # A parked card explains a slow link without anything being wrong: with the GPUs runtime-
                       # power-suspended (D3hot -- the state this box sits in between launches) the switch
                       # upstream and root-port links drop to Gen1, all four chains read "below maximum", and
                       # the panel would scream danger at an idle box. Measured 2026-11-03 03:00: every chain
                       # 2.5 GT/s x16 at the upstream port, endpoints in D3hot, nothing running.
                       "parked": any((d.get("power_state") or "").upper().startswith("D3")
                                     for d in chain if d["role"] == "endpoint")})
    return chains


def _pci_node(path, bdf, depth):
    role = {0: "endpoint", 1: "downstream port", 2: "upstream port"}.get(depth, "bridge")
    cor, cor_named = _aer(path / AER_FILES["cor"])
    nf, nf_named = _aer(path / AER_FILES["nonfatal"])
    ft, ft_named = _aer(path / AER_FILES["fatal"])
    return {"bdf": bdf, "role": role,
            "speed": _pci_speed(path / "current_link_speed"), "max_speed": _pci_speed(path / "max_link_speed"),
            "width": _pci_num(path / "current_link_width"), "max_width": _pci_num(path / "max_link_width"),
            "power_state": _read_str(path / "power_state"),
            "cor": (cor or {}).get(AER_TOTAL["cor"]), "nonfatal": (nf or {}).get(AER_TOTAL["nonfatal"]),
            "fatal": (ft or {}).get(AER_TOTAL["fatal"]),
            "notable": {**cor_named, **{f"{k}#nf": v for k, v in nf_named.items()},
                        **{f"{k}#ft": v for k, v in ft_named.items()}}}


def aer_deltas(chains, last, named=None, events=None, at=None, last_err=None, recent=None, window_s=300.0,
               watch=None):
    """Per-poll AER deltas per chain, from counters that are cumulative since boot.

    A counter that went DOWN is not negative traffic: the kernel zeroes these on a link recovery or a driver
    reload, so the window's delta is unknown (None) and the chain is flagged as reset -- drawing -24 as a bar
    would be worse than drawing a gap.

    When `named` and `events` are given, each individual counter that moved is also recorded as an event
    (`c4:00.0 BadTLP +3`, with the time). These counters are eventual, not continuous -- measured: 0 events in
    90 idle samples and 0 through an eight-stream burst, ~12 clustered around two serve restarts -- so a
    waveform of them is flat 99.9% of the time and an event with a timestamp is the whole point of watching.
    Diffing the non-zero counter names is enough: these counts only grow (apart from the zeroing above), so a
    change always lands in the non-zero set.

    `last_err` gives each chain a `quiet_s`: seconds since this watcher last saw a counter move. It is a watch
    clock, not the fault's clock -- a chain that already had counters when we started watching is seeded at the
    first sighting (the same reason the first sighting does not emit events: those errors happened before we
    were watching, so they are not ours to date). Measured on this box the distinction is the whole point: the
    c6 chain carried 42 correctables from a load window that ended at 09:00:03, and then sat at exactly 42 for
    the next 42 minutes with the link holding 32 GT/s -- a number that never moves should stop being painted as
    if it were happening now.

    `recent` adds `rate_per_min`: counter **events per minute averaged over the trailing `window_s`** (default
    300 s, the same span `quiet_s` uses to decide something just happened). A trailing average and not a
    lifetime one, because a lifetime average never relaxes. It is what lets a chain adding up to one counter a
    minute collapse to an info glyph while one adding tens a minute keeps its number: measured here a
    weight-load window put 34 counters on the c6 chain in 3.0 min = 11.3/min (digits, coloured), while the
    trickle this chain shows during real traffic -- one BadTLP per few minutes of large prefills -- is ~0.2/min
    (glyph). `window_s` travels with it so a page can name the span.

    `watch` (chain bus -> the poll this watcher first saw that chain) is what makes that span honest: a window
    younger than `window_s` is divided by what it actually is, floored at one minute. Dividing by a flat 300 s
    from the very first poll diluted everything the sidecar saw while starting up -- 4 counters raised in the
    first 20 s reported 0.8/min, which the page dims to the "quiet" glyph: an event storm turned into calm, the
    one thing the page's own rule ("never invent calm") forbids. Over the span actually watched the same burst
    reads 12.0/min and keeps its digits.
    """
    out, nxt = [], {}
    for ch in chains:
        d = {"bus": ch["bus"], "speed": ch["speed"], "width": ch["width"], "degraded": ch["degraded"],
             "parked": ch.get("parked")}
        reset = False
        for k in ("cor", "nonfatal", "fatal"):
            tot, acc = 0, 0
            for dev in ch["devices"]:
                v, prev = dev.get(k), last.get((dev["bdf"], k))
                nxt[(dev["bdf"], k)] = v
                if named is not None and events is not None:
                    cur = dev.get("notable") or {}
                    if dev["bdf"] in named:            # first sighting only sets a baseline: those events happened
                        was = named[dev["bdf"]]       # before we were watching, so they are not ours to report
                        for nm, nv in cur.items():
                            if nv > was.get(nm, 0):
                                events.append({"at": at, "bus": ch["bus"], "card": ch.get("card"),
                                               "bdf": dev["bdf"], "role": dev["role"],
                                               "kind": nm, "n": nv - was.get(nm, 0)})
                                if recent is not None:
                                    recent.setdefault(ch["bus"], deque()).append((at, nv - was.get(nm, 0)))
                    named[dev["bdf"]] = dict(cur)
                if v is None:
                    continue
                if prev is None:
                    acc = None if acc == 0 else acc          # first sighting: no delta for this window
                    continue
                if v < prev:
                    reset = True
                    acc = None
                    continue
                if acc is not None:
                    acc += v - prev
            d[f"{k}_d"] = acc
        d["reset"] = reset
        if last_err is not None:
            moved = reset or any(isinstance(d.get(f"{k}_d"), int) and d[f"{k}_d"] > 0
                                 for k in ("cor", "nonfatal", "fatal"))
            if moved or ch["bus"] not in last_err:
                last_err[ch["bus"]] = at or time.time()
            d["quiet_s"] = round((at or time.time()) - last_err[ch["bus"]], 1)
        if recent is not None:
            seen = recent.setdefault(ch["bus"], deque())
            now = at or time.time()
            if watch is not None:
                watch.setdefault(ch["bus"], now)      # the first poll that saw this chain: the rate's zero mark
            while seen and now - seen[0][0] > window_s:
                seen.popleft()
            # Denominator = the span actually watched, not the nominal window (see the docstring).
            started = (watch or {}).get(ch["bus"]) or now
            span = min(window_s, max(60.0, now - started))
            d["rate_per_min"] = round(sum(n for _, n in seen) / (span / 60.0), 3)
            d["window_s"] = round(span, 1)
            d["watched_s"] = round(now - started, 1)
        out.append(d)
    return out, nxt


# --------------------------------------------------------------------------------- the previous death
# A hard reset leaves almost nothing behind on this box, but not nothing: the firmware keeps one record from
# the crash in ACPI **BERT**, and the kernel replays it into the log at the START of the next boot. Measured
# across every boot in this machine's journal -- 18 deaths from 2026-11-01 20:36 to 2026-11-03 02:50 -- each
# boot carries exactly one `BERT: Total records found: 1`, and each record's own TIME lands 17-18 s before
# that boot, which is the BMC's reset-and-POST latency. So the deaths are not silent and not unrecorded: they
# are CPU machine checks. Every one of the 18 is Bank 5 with IPID 0x500b024029a00 (or ...b00), which the
# kernel's own table resolves to SMCA_EX, `execution_unit`; the CPU number is 17 or 113, and sysfs says
# 17 and 113 are SMT siblings of ONE physical core (core_id 65, package 0). That is the strongest clue this
# box has produced: one core's execution unit, 18 times, at both ends of the machine's idle and load range.
#
# The Monitor shows it because the alternative is worse: after a reboot the page comes back with a healthy
# green look and no memory of what killed the last launch.
SMCA_IPID_HWID = 0xFFF
SMCA_IPID_MCATYPE = 0xFFFF0000

# From arch/x86/kernel/cpu/mce/amd.c, smca_hwid_mcatypes: (hwid, mcatype) -> bank name. Only the blocks a
# machine-check record can plausibly name here are listed, and the point of listing them is that the page can
# say "execution unit" or "memory controller" instead of leaving the reader with a hex number.
SMCA_NAMES = {
    (0xB0, 0x00): "load-store unit", (0xB0, 0x01): "instruction fetch", (0xB0, 0x02): "L2 cache",
    (0xB0, 0x03): "decode", (0xB0, 0x05): "execution unit", (0xB0, 0x06): "floating point",
    (0xB0, 0x07): "L3 cache", (0xB0, 0x10): "load-store unit",
    (0x96, 0x00): "memory controller", (0x96, 0x01): "memory controller",
    (0x46, 0x00): "PCIe", (0x46, 0x01): "PCIe", (0x18, 0x00): "NBIO", (0x6C, 0x00): "NBIF",
    (0x80, 0x00): "system fabric", (0x50, 0x00): "xGMI PCS", (0x259, 0x00): "xGMI PHY",
    (0x01, 0x00): "SMU", (0xFF, 0x00): "PSP", (0xAA, 0x00): "USB", (0xA8, 0x00): "SATA",
}

MC_LINE = re.compile(r"Machine check: (\d+) Bank (\d+): ([0-9a-f]+)", re.I)
MC_CPU = re.compile(r"CPU (\d+):", re.I)
MC_IPID = re.compile(r"IPID ([0-9a-f]+)", re.I)
MC_PPIN = re.compile(r"PPIN ([0-9a-f]+) SYND ([0-9a-f]+)", re.I)
MC_PROC = re.compile(r"PROCESSOR (\S+) TIME (\d+) SOCKET (\d+) APIC (\d+)", re.I)
MC_ADDR = re.compile(r"ADDR ([0-9a-f]+)", re.I)
MC_BERT = re.compile(r"BERT: Total records found: (\d+)", re.I)
# The CPER header lines carry the human-level answer -- this box's records say `event severity: fatal` and
# `fru_text: ProcessorError`, which is a stronger statement than any decoded bit and comes straight from the
# firmware that saw it.
MC_SEV = re.compile(r"event severity:\s*(\w+)", re.I)
MC_FRU = re.compile(r"fru_text:\s*(\S+)", re.I)
MC_STATUS_UC = 1 << 61          # MCi_STATUS bit 61: uncorrectable


def smca_bank(ipid):
    """Name the SMCA bank an MCA_IPID points at, the way the kernel does."""
    hi = (ipid >> 32) & 0xFFFFFFFF
    key = (hi & SMCA_IPID_HWID, (hi & SMCA_IPID_MCATYPE) >> 16)
    return SMCA_NAMES.get(key) or f"bank hwid 0x{key[0]:x} type 0x{key[1]:x}"


def core_of(cpu, root="/sys/devices/system/cpu"):
    """Which physical core a logical CPU belongs to: SMT siblings plus the core id.

    This is what turns "CPU 17" and "CPU 113" into one suspect: sysfs says both are siblings of core_id 65,
    so 18 records over two days point at one physical core rather than at two, or at the platform.
    """
    try:
        sib = _read_str(Path(f"{root}/cpu{cpu}/topology/thread_siblings_list"))
        cid = _read_str(Path(f"{root}/cpu{cpu}/topology/core_id"))
    except OSError:
        sib = cid = None
    return {"cpu": cpu, "siblings": sib, "core_id": cid}


def parse_death(lines):
    """Pull the boot-replayed error record out of kernel log lines (oldest fields win)."""
    out = {}
    for line in lines:
        # The record arrives as a block of separate lines with no common prefix: `mce:` for the CPU line,
        # `[Hardware Error]:` for the CPER fields, bare `PPIN ... IPID ...` for the identity of the failing
        # block. Gating on `mce:` alone silently loses the IPID, which is the whole decode.
        if not any(k in line for k in ("mce:", "Hardware Error", "BERT", "IPID", "PPIN", "fru_text")):
            continue
        m = MC_BERT.search(line)
        if m:
            out["bert_records"] = int(m.group(1))
            continue
        m = MC_SEV.search(line)
        if m and "severity" not in out:
            out["severity"] = m.group(1)
            continue
        m = MC_FRU.search(line)
        if m and "fru" not in out:
            out["fru"] = m.group(1)
            continue
        m = MC_LINE.search(line)
        if m and "status" not in out:
            out["bank"] = int(m.group(2))
            out["status"] = int(m.group(3), 16)
            out["uncorrectable"] = bool(out["status"] & MC_STATUS_UC)
            c = MC_CPU.search(line)
            if c:
                out["cpu"] = int(c.group(1))
            continue
        m = MC_IPID.search(line)
        if m and "ipid" not in out:
            out["ipid"] = int(m.group(1), 16)
            out["bank_name"] = smca_bank(out["ipid"])
            continue
        m = MC_PPIN.search(line)
        if m:
            out["ppin"] = m.group(1)
            out["synd"] = m.group(2)
            a = MC_ADDR.search(line)
            if a:
                out["addr"] = a.group(1)
            continue
        m = MC_PROC.search(line)
        if m:
            out["at"] = int(m.group(2))
            out["socket"] = int(m.group(3))
            out["apic"] = int(m.group(4))
            out["cpuid"] = m.group(1)
            mc = re.search(r"microcode (\S+)", line)
            if mc:
                out["microcode"] = mc.group(1)
            continue
        m = MC_ADDR.search(line)
        if m and "addr" not in out:
            out["addr"] = m.group(1)
    if "at" not in out:
        return None
    if out.get("cpu") is not None:
        out["core"] = core_of(out["cpu"])
    return out


def launch_hint(meta):
    """The launch command for THIS launch, from the meta file the launch itself writes.

    The Monitor is the thing still standing when the serve is not, so it is where the command should be. Built
    from the recorded parameters rather than a hardcoded recipe, because the recipe is what the launch actually
    used: maxlen / nseq / nbt / prefix_cache / max_new_tokens come from the meta, and the shell script is the entry
    point people are meant to use (it is the one that checks for leftover ranks holding the GPUs).
    """
    if not meta:
        return None
    parts = []
    for key, env in (("maxlen", "MAXLEN"), ("nseq", "NSEQ"), ("nbt", "NBT"),
                     ("prefix_cache", "PREFIX_CACHE"), ("max_new_tokens", "MAX_NEW_TOKENS")):
        if meta.get(key) not in (None, ""):
            parts.append(f"{env}={meta[key]}")
    # Multimodal is a launch choice too, and a restart command that drops it silently restores a text-only serve
    # while the page is describing an image-enabled one. The recipe records the knobs in exactly the env form the
    # launcher reads (`MM_IMAGE=… MM_VIDEO=… MM_MAX_PIX=… MM_MIN_PIX=…`), so the hint replays them. MAX_NEW_TOKENS
    # is in the tuple above for the same reason and not left to the launcher's default: a hint that omits it
    # restores an UNCAPPED commitment for whoever clicks restart -- the 2026-11-16 shape, four requests at 261,612
    # tokens apiece (serve/gateway.py:136-143) -- while the page still describes a clamped launch.
    if str(meta.get("mm")) == "1":
        parts.append("MM=1")
        if meta.get("mm_if_on"):
            parts.append(meta["mm_if_on"])
    # `host` is deliberately NOT part of the hint even though the recipe file records it. The bind address is a
    # fact about the box, not about the launch, and it comes from the machine-local env the launcher sources
    # (~/.config/r9700-stack/native.env). A page that outlives the box must not hand out a hard-coded address as
    # if it were the recipe.
    return " ".join(parts + ["WEBUI=same", "bash", "serve/native.sh"]) or None


def boot_ids(limit=12):
    """The boots the journal still holds, newest last, capped: `-b all` is not an option here -- measured on
    this box it scans 517 MB of journal and takes 55 s, while one boot reads in 0.4 s."""
    try:
        out = subprocess.run(["journalctl", "--list-boots", "--no-pager"],
                             capture_output=True, text=True, timeout=10.0).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    ids = [l.split()[0] for l in out.splitlines() if l.split() and l.split()[0].lstrip("-").isdigit()]
    return ids[-limit:]


def boot_log(bid):
    try:
        out = subprocess.run(["journalctl", "-k", "-b", bid, "--no-pager", "-o", "short-iso"],
                             capture_output=True, text=True, timeout=10.0).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    return out.splitlines()


def split_records(lines):
    """Cut a kernel log into its boot-error record blocks (one per previous death)."""
    chunks, cur = [], []
    for line in lines:
        if "Error records from previous boot" in line:
            if cur:
                chunks.append(cur)
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        chunks.append(cur)
    return chunks


def death_history(lines=None, boots=12):
    """Every previous death the journal can still name, as a count plus who each one blamed.

    Worth one pass at startup (in a thread, ~0.3 s per boot): on this box the answer is the whole argument --
    18 records across the boots the journal holds (2026-11-01 20:36 to 2026-11-03 02:50), and every one of
    them names the same bank and the same physical core. A count with the named block beside it is what
    separates a box that dies of the platform from a box that dies of one bad core.
    """
    logs = [lines] if lines is not None else [boot_log(b) for b in boot_ids(boots)]
    recs = [r for log in logs for r in (parse_death(c) for c in split_records(log)) if r]
    if not recs:
        return None
    named, cores = {}, {}
    for r in recs:
        named[r.get("bank_name") or f"bank {r.get('bank')}"] = named.get(r.get("bank_name") or
                                                                        f"bank {r.get('bank')}", 0) + 1
        c = (r.get("core") or {}).get("core_id")
        if c is not None:
            cores[f"core {c}"] = cores.get(f"core {c}", 0) + 1
    return {"records": len(recs), "first_at": min(r["at"] for r in recs),
            "last_at": max(r["at"] for r in recs), "named": named, "cores": cores,
            "severities": {s: sum(1 for r in recs if r.get("severity") == s)
                           for s in {r.get("severity") for r in recs} if s},
            "boots_scanned": len(logs)}


def read_death(lines=None):
    """The record the firmware kept from the crash that ended the PREVIOUS boot.

    Read from the CURRENT boot's kernel log, because that is where the replay lands. `journalctl -k` is
    readable without root here (verified 2026-11-03); where it is not, this returns None and the page simply
    has no death line.
    """
    if lines is None:
        try:
            out = subprocess.run(["journalctl", "-k", "-b", "0", "--no-pager", "-o", "short-iso"],
                                 capture_output=True, text=True, timeout=6.0).stdout
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        if not out:
            return None
        lines = out.splitlines()
    try:
        return parse_death(lines)
    except Exception:                                    # noqa: BLE001 - a page must not die on a log
        return None


# --------------------------------------------------------------------------------- request record
# What a row in the request list carries, in one place because two different backends build rows: the
# relay (`Records`, which sees bytes) and the engine's own stat logger (`EngineRecords`, which sees the
# queue/prefill/decode split). If a field the cards read lives only in the detail, the card silently falls
# back to something else while its label still describes the field it lost: measured on the live merged
# page, "Last decode speed ... One stream" showed 27.4 tok/s -- the engine-wide 1/step from an 36.4 ms
# inter-token interval -- where that request's own 87.8 tok/s belonged. Same for prefill: the row and the
# cards had no per-request prefill to show, only the window mean.
ROW_KEYS = ("id", "seq", "path", "model", "state", "started_at", "wallclock_s", "first_token_s",
            "load_s", "queue_s", "stream", "http_status", "response_format", "usage", "timings", "boot")


def shared_decode(rows):
    """Mean number of requests in their DECODE PHASE across each row's OWN decode window, itself included.

    "in decode phase", not "in flight", and the difference is the whole point of the number: a request sitting in
    this request's window in the middle of a 160k-token chunked prefill shares the STEP with it but is not a
    second decoding stream, and the row's tag would say x2 where the engine ran one decoding stream. The spans
    intersected here are first token -> last token, which is the quantity the decode rate is read against; the
    running gauge is the one that counts a prefilling request as a producer (see derive()'s stream_tok_s_live).

    Why this rides the payload: measured off 1,400 real requests, a stream's decode rate is 158 tok/s
    alone, 119 at two in flight and 23 at three or four ([notes/context-256k.md](../notes/context-256k.md)). A
    decode number with no concurrency beside it is therefore unreadable -- the reader cannot tell a slow
    request from a busy box. It is derived, so it is computed at read time and never journalled: ROW_KEYS
    decides what reaches disk, and this is not in them.

    Mean over the window, not the value at its midpoint. Midpoint sampling calls a request "alone" whenever
    nothing happened to be in flight at that instant, which on this journal reported 361 alone requests at 137
    tok/s where never-shared gives 158.

    The window is the request's decode span, anchored at its END minus `decode_s` -- see the comment in the
    loop for why the two monitor paths do not share a clock origin.

    A row with no timings yet (a proxy row still in flight) has no span to place and contributes nothing: the
    merged path only ever reports finished requests, and guessing an end for a running one is how a live count
    starts to lie.
    """
    span = []
    for r in rows:
        s, w = r.get("started_at"), r.get("wallclock_s")
        if not isinstance(s, (int, float)) or not isinstance(w, (int, float)):
            span.append(None)
            continue
        d1 = s + w
        # End-anchored on purpose: the two paths do not share a clock origin. A merged (engine) row starts at
        # the moment INFERENCE began and its wallclock_s is inference_time, while its first_token_s counts
        # queued_time + prefill_time -- so `started_at + first_token_s` can land AFTER `started_at +
        # wallclock_s` (a real row: first token 21.8 s, wallclock 10.8 s, because it queued 12.3 s before the
        # engine began). decode_s is a duration, so subtracting it from the end is right on both paths; a
        # proxy row's started_at is the arrival and its wallclock_s is the whole connection.
        dec = (r.get("timings") or {}).get("decode_s")
        d0 = (d1 - dec) if isinstance(dec, (int, float)) and 0 < dec <= w \
            else s + (r.get("first_token_s") or 0)
        span.append((min(d0, d1), d1))
    timed = [x for x in span if x is not None]             # a row still in flight has no timings to place
    ev = sorted([(d0, 1) for d0, _ in timed] + [(d1, -1) for _, d1 in timed])
    out = []
    for pair in span:
        if pair is None:
            out.append(None)
            continue
        d0, d1 = pair
        acc, cur, prev = 0.0, 0, None
        for t, delta in ev:
            if prev is not None and t > prev:                 # `cur` is the count across (prev, t)
                a, b = max(prev, d0), min(t, d1)
                if b > a:
                    acc += cur * (b - a)
            cur += delta
            prev = t
            if t >= d1:
                break
        out.append(round(acc / (d1 - d0), 2) if d1 > d0 else 1.0)
    return out


# The bands the context-size card prints. Chosen from the numbers this box has actually argued over, not from
# round decades: 1k is the GDN short-prefill bound (R9K_GDN_PREFILL_MAX=1024) and also the median request on a
# data-processing day; 8k is --max-num-batched-tokens, so above it a prefill costs more than one step; 32k was
# this recipe's --max-model-len until 2026-11-15; 128k is the client-side cap discussed on 2026-11-16; 256k is
# the launch's own ceiling (262,144), so a request in the last band is one that used the whole window.
LEN_BANDS = ((1024, "1k"), (8192, "8k"), (32768, "32k"), (65536, "64k"), (131072, "128k"), (262144, "256k"))


def _window_from_models(models):
    """The context window the ENGINE reports, from its own /v1/models card (None if there is no card).

    Read from the process rather than from the launch record on purpose: the record says what a launch meant to
    open, and a page can be holding rows from a launch that is gone. A window bar drawn against the wrong window is
    a percentage that looks precise and means nothing."""
    for m in models or []:
        if isinstance(m, dict):
            v = m.get("max_model_len")
            if isinstance(v, int) and v > 0:
                return v
    return None


def length_stats(rows, window=None):
    """How big the requests were, and -- the part that costs anyone anything -- how much of that was NOT cached.

    `window` is the engine's own `max_model_len`, read from its `/v1/models` card at the call site (not from the
    launch record, which is a claim about a launch rather than an answer from the process). It exists so the card can
    say the one thing a client can act on -- how much of THIS window the requests in view reach -- and it stays None
    when the engine did not answer, in which case the page hides the window bar instead of drawing it to an invented
    scale. `near_window` counts rows at 90% of the window or more, which is where a client's own cap starts to bite;
    `over_window` counts rows at or past it, which should be zero on a healthy serve and is reported rather than
    hidden when it is not (it means the window the engine reports and the rows in view disagree -- e.g. a page
    following a journal that outlived its launch).

    Why this is a card and not a limit. This serve deliberately imposes no length policy: one port, one pool,
    every request may declare up to --max-model-len, and the front door's only length-adjacent rule is a header
    read (Content-Length <= 8 KiB passes a shut door). The knob that decides how big a context gets is the
    CLIENT's, so the useful move is to print what each size costs and let the client choose. This card is that
    print-out.

    prompt_tokens is not the quantity that costs the box; prompt_tokens - cached_tokens is. Measured on this
    box on 2026-11-16: one 186,739-token context cost 26.3 s cold and 0.69 s warm, and running cold prefills of
    ~165k put a wall in front of everything else -- the last dev request's first token came at 22 s, 47 s, 70 s
    for one, two and three of them (they serialize; aggregate decode barely moved, 17 -> 19 -> 22 tok/s), while
    short requests alongside waited 0.8 s, 23 s and 45 s for theirs. Over the whole storm the pool peaked at
    18% and `num_preemptions_total` never moved. So "how many tokens did you send" is the wrong question and
    "how many did the engine have to compute" is the right one; on this launch 79% of queried prompt tokens
    were already cached, which is why the two histograms are printed side by side and the gap between them is
    the cache doing its job.

    The seconds estimate is measured, not a constant: `rate_tok_s` is the rows' own uncached tokens divided by
    their own `timings.prefill_s`, taken over the rows big enough to be throughput-bound (uncached >= 8192, one
    step at this recipe's --max-num-batched-tokens). It lands at 7.2-8.3k tok/s on this box, matching
    notes/context-256k.md's independently measured 7,238 tok/s above 160k. If the rows carry no prefill_s, the
    seconds line is dropped rather than computed from a remembered constant.

    What is refused rather than guessed:
    - a row with no `usage` (still in flight, or a row the engine never finished) is counted in `no_usage` and
      kept out of the histograms -- an unfinished request has no size yet;
    - a row whose `cached_tokens` is absent goes to `cached_unknown` and out of the uncached histogram. A
      missing count is NOT a zero: reading it as zero would report a cache miss that may never have happened,
      which is exactly the direction a "should I cap my context?" decision goes wrong. (Rows written by this
      box's engine always carry it; a foreign or older journal may not.)
    - `cached_tokens > prompt_tokens` is clamped to 0 uncached and counted in `clamp` instead of going negative.
    - percentiles are over THIS sample and say so (`rows` beside them): with 100 rows and 3 long requests, p99 is
      one request, and a card that implied an afternoon would be selling a smoother story than the sample gives.
    """
    prompt, uncached = [], []
    counts_p = [0] * (len(LEN_BANDS) + 1)
    counts_u = [0] * (len(LEN_BANDS) + 1)
    # The same bands, counted in TOKENS instead of rows. A count says "48 rows landed in 64k-128k"; the tokens say
    # "those 48 rows are 77% of everything this box computed", and it is the second sentence that decides whether a
    # client should cap its context. Both histograms are per-row counts of DIFFERENT row sets (a 100k prompt that
    # came in warm is a 64k-128k row by prompt and an under-1k row by work), so the two cannot be stacked into one
    # bar without lying -- the mass per band is what makes them comparable instead.
    mass_p = [0] * (len(LEN_BANDS) + 1)
    mass_u = [0] * (len(LEN_BANDS) + 1)
    no_usage = unknown = clamped = 0
    sum_p = sum_c = sum_u = 0
    pre_tok = pre_s = 0.0
    pre_n = 0
    big = None
    t0 = t1 = None
    for r in rows:
        st = r.get("started_at")
        if isinstance(st, (int, float)):
            t0 = st if t0 is None else min(t0, st)
            t1 = st if t1 is None else max(t1, st)
        u = r.get("usage")
        p = u.get("prompt_tokens") if isinstance(u, dict) else None
        if not isinstance(p, int) or p < 0:
            no_usage += 1
            continue
        counts_p[_band(p)] += 1
        mass_p[_band(p)] += p
        prompt.append(p)
        sum_p += p
        det = u.get("prompt_tokens_details")
        c = det.get("cached_tokens") if isinstance(det, dict) else None
        un = None
        if isinstance(c, (int, float)):
            c = int(c)
            if c > p:
                clamped += 1
                c = p
            un = p - c
            counts_u[_band(un)] += 1
            mass_u[_band(un)] += un
            uncached.append(un)
            sum_c += c
            sum_u += un
            ts = (r.get("timings") or {}).get("prefill_s")
            if un >= LEN_BANDS[1][0] and isinstance(ts, (int, float)) and ts > 0:
                # The rate is measured over the rows whose prefill is long enough to be THROUGHPUT-bound. Over
                # every row the same arithmetic reads 1,600-3,050 tok/s on this journal, because a 300-token
                # prompt's prefill_s is dominated by scheduling, not by computing prompt tokens; over the rows
                # at or above one step (8192 = --max-num-batched-tokens, the same edge as the "8k" band) it reads
                # 7,220-8,314 tok/s, which is the same number notes/context-256k.md measured independently
                # (7,238 tok/s above 160k). A seconds estimate built on the all-rows number would overstate the
                # cost of a cold context by 2-5x.
                pre_tok += un                      # the tokens that row actually had to compute, against the
                pre_s += ts                        # seconds the engine says computing them took
                pre_n += 1
        else:
            unknown += 1
        if un is not None and (big is None or un > big["uncached"]):
            big = {"id": r.get("id") or f"req-{r.get('seq')}", "prompt": p, "cached": c, "uncached": un,
                   "started_at": st}
    out = {"rows": len(prompt), "no_usage": no_usage, "cached_unknown": unknown, "clamp": clamped,
           "at": time.time(),
           "span_s": round(t1 - t0, 1) if (t0 is not None and t1 is not None and t1 > t0) else None,
           "bands": [{"label": _band_label(i), "lo": (0 if i == 0 else LEN_BANDS[i - 1][0]),
                      "hi": (LEN_BANDS[i][0] if i < len(LEN_BANDS) else None)}
                     for i in range(len(LEN_BANDS) + 1)],
           "prompt": _dist(prompt, counts_p, sum_p, mass_p),
           "uncached": _dist(uncached, counts_u, sum_u, mass_u)}
    out["uncached"]["cached_tokens"] = sum_c
    out["uncached"]["over_step"] = sum(1 for v in uncached if v >= 8192)   # >= NBT: more than one step of prefill
    out["window"] = window if isinstance(window, int) and window > 0 else None
    if out["window"]:
        out["near_window"] = sum(1 for v in prompt if v >= 0.9 * out["window"])
        out["over_window"] = sum(1 for v in prompt if v >= out["window"])
    else:
        out["near_window"] = out["over_window"] = None
    out["rate_tok_s"] = round(pre_tok / pre_s, 1) if pre_n and pre_s > 0 else None
    out["rate_rows"] = pre_n
    out["read_s"] = round(sum_u / out["rate_tok_s"], 1) if out["rate_tok_s"] and sum_u else None
    out["biggest"] = big
    return out


def _band(v):
    for i, (edge, _) in enumerate(LEN_BANDS):
        if v < edge:
            return i
    return len(LEN_BANDS)


def _band_label(i):
    if i == 0:
        return "under 1k"
    if i >= len(LEN_BANDS):
        return f"over {LEN_BANDS[-1][1]}"
    return f"{LEN_BANDS[i - 1][1]}-{LEN_BANDS[i][1]}"


def _dist(vals, counts, total, band_tok=None):
    """The distribution of one quantity over the rows in view: counts per band, and -- because a count of rows is
    a SHAPE and not a cost -- the same bands summed in tokens (`band_tok`)."""
    def pct(f):
        if not vals:
            return None
        s = sorted(vals)
        return s[min(len(s) - 1, int(len(s) * f))]
    return {"n": len(vals), "bands": counts, "band_tok": list(band_tok or [0] * len(counts)),
            "sum": total, "mean": round(total / len(vals)) if vals else None,
            "median": pct(0.5), "p90": pct(0.90), "p95": pct(0.95), "p99": pct(0.99),
            "max": (max(vals) if vals else None)}


class Journal:
    """Append-only JSONL of finished request rows, so the list survives what this box does.

    The request list lives in the serve's memory, and this box dies without writing a shutdown record -- 15
    boots on 2026-11-02, several of them mid-request -- so after a hard reset the Monitor came back showing
    nothing, and "what was it doing when it died" had to be answered from side logs written by hand. One line
    per finished request closes that: the page can carry a dead launch's last rows across the reset.

    Three choices worth their reasons:

    - **fsync per row.** A write to the page cache survives a crash but not a hard reset, and surviving hard
      resets is the entire purpose. The cost is one fsync per finished request -- requests end on the scale of
      seconds apart, and it is measured in tests/webui rather than assumed.
    - **No bodies.** The engine records never had text, the relay's are capped and large, and the incident
      question is about timing and tokens, not content. Only ROW_KEYS go to disk.
    - **A boot id per process.** A list that spans a reset is two launches, and it should read that way rather
      than as one afternoon with strange gaps in it.
    """

    MAX_BYTES = 8 << 20                                     # rotate well before a page read gets slow

    def __init__(self, path, keep=100, readonly=False):
        self.path, self.keep, self.readonly = Path(path), keep, readonly
        self.lock = threading.Lock()
        self.boot = f"{int(time.time())}-{os.getpid()}"
        self.f, self.error, self.rows_in = None, None, 0
        # Where the last read of an ATTACHED journal stopped, and how many rows were folded in from it after
        # startup. None means "not positioned yet": the first follow() anchors near the tail and the caller's
        # dedupe sorts out the overlap with what replay() already handed over.
        self._off, self.followed = None, 0
        self.start()

    def start(self):
        if self.readonly:
            # Attached, not owned: this Monitor reads a journal another process writes. No append handle, no
            # fsync, no rotation -- two writers in one file is how two Monitors end up replaying each other's
            # rows, which is the reason the journal is one-per-port in the first place. What attaching buys is
            # the case that matters: the serve is dead, and its request history is still worth looking at.
            self.f = None
            try:
                self.path.open(encoding="utf-8").close()
                # Anchor the follow cursor at the end of what is already on disk: replay() above has just handed
                # over the newest `keep` rows, so everything currently in the file is history this reader has
                # already accounted for, and follow() should start at whatever appears NEXT.
                self._off = self.path.stat().st_size
            except OSError as e:
                self.error = f"{type(e).__name__}: {e}"
            return self
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.f = self.path.open("a", encoding="utf-8")
        except OSError as e:
            # A journal that cannot be written is a degraded Monitor, never a broken serve.
            self.f, self.error = None, f"{type(e).__name__}: {e}"
        return self

    def append(self, row):
        if self.f is None or self.readonly:
            return False
        try:
            with self.lock:
                row["boot"] = self.boot                     # the row in memory knows its launch too, so a list
                self.f.write(json.dumps({k: row.get(k) for k in ROW_KEYS},
                                        ensure_ascii=False, default=str) + "\n")
                self.f.flush()
                os.fsync(self.f.fileno())
                if self.f.tell() > self.MAX_BYTES:
                    self._compact()
            return True
        except OSError as e:
            self.error = f"{type(e).__name__}: {e}"
            return False

    def _compact(self):
        """Rewrite the file keeping only the last `keep` rows (caller holds the lock)."""
        rows, path = self.replay(), self.path
        self.f.close()
        try:
            with path.open("w", encoding="utf-8") as f:
                for r in reversed(rows):                    # oldest first on disk, newest at the tail
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            self.error = f"compact {type(e).__name__}: {e}"
        self.f = path.open("a", encoding="utf-8")

    def replay(self):
        """Rows from earlier launches, newest first, at most `keep` of them.

        Read from the tail backwards: a hard reset can cut the last write in half, and a line that does not
        parse is dropped rather than trusted -- a half-row that renders as a request is worse than no row."""
        try:
            raw = self.path.read_text(errors="replace").splitlines()
        except OSError:
            return []
        rows = []
        for ln in reversed(raw[-(self.keep + 8) * 4:]):
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue                                    # the torn line
            if isinstance(r, dict) and r.get("seq") is not None:
                rows.append(r)
                if len(rows) >= self.keep:
                    break
        return rows

    def follow(self):
        """Rows appended to an ATTACHED journal since the last call, oldest first. Empty for an owned journal.

        An attached journal used to be read exactly once, at startup, and the bug that bought: a sidecar pointed
        at the merged monitor's journal replayed its 100 rows and never looked again, so on 2026-11-16 the front
        door's request list was showing rows 8.9 hours old while every number above it moved each second (the
        engine's own journal tail was 1.2 s old at the same moment). Anything DERIVED from the request list --
        shared_decode, length_stats -- inherits that freeze, so following is a prerequisite for those cards, not
        a nicety.

        Three rules, all about not inventing a request:
        - only WHOLE lines come back. A line with no trailing newline is the one being written now, or the one a
          hard reset cut in half; it stays at the offset and is re-read next beat (replay() drops such lines,
          and for the live path waiting one beat is better than dropping it).
        - a file that got SMALLER was rotated or rewritten by _compact. Re-anchor near the tail instead of
          reading a byte range that no longer means what it meant; absorb() dedupes on (boot, seq).
        - read in binary and seek in bytes. Text-mode offsets are characters, and this journal is full of non-ASCII
          request paths and model names; a character offset drifts and either re-reads rows or skips them.
        """
        if not self.readonly:
            return []
        try:
            size = self.path.stat().st_size
        except OSError as e:
            self.error = f"{type(e).__name__}: {e}"
            return []
        if self._off is None or size < self._off:
            self._off = max(0, size - (1 << 20))
        if size <= self._off:
            return []
        try:
            with self.path.open("rb") as f:
                f.seek(self._off)
                blob = f.read()
        except OSError as e:
            self.error = f"{type(e).__name__}: {e}"
            return []
        cut = blob.rfind(b"\n")
        if cut < 0:
            return []                                    # a partial line, and nothing else
        self._off += cut + 1
        rows = []
        for ln in blob[:cut + 1].split(b"\n"):
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln.decode("utf-8", "replace"))
            except ValueError:
                continue                                 # the torn line, same judgement as replay()
            if isinstance(r, dict) and r.get("seq") is not None:
                rows.append(r)
        self.followed += len(rows)
        return rows

    def info(self):
        return {"path": str(self.path), "ok": self.error is None if self.readonly else self.f is not None,
                "error": self.error, "restored": self.rows_in, "boot": self.boot,
                # How many rows arrived AFTER startup, so "is this list live?" is answerable from the payload
                # instead of from whether the page happens to be moving.
                "followed": self.followed,
                # Attached rows belong to another process's launch list: the page says so rather than letting
                # them read as this Monitor's own record of a live launch.
                "readonly": self.readonly}


class EngineRecords:
    """Per-request records taken from the engine itself, not from a relay.

    vLLM 0.32 hands a stat logger (`vllm.stat_logger_plugins`) an `IterationStats` whose
    `finished_requests` list carries, per request: prompt / generation tokens, queued, prefill,
    inference and decode seconds, mean time per output token, cached tokens, max_tokens and the finish
    reason (vllm/v1/metrics/stats.py:288-306). That is a BETTER record than the relay can build -- the
    queue/prefill/decode split is what the engine measured, where the proxy can only see bytes and infer
    -- with two gaps it cannot close: it has no request text, and it only sees a request when it FINISHES,
    so the list has no in-flight rows (the counts above it do, from the gauges).

    Keys are the ones the page already reads from `Records`, so one renderer serves both.
    """

    def __init__(self, keep=100, journal=None):
        self.keep, self.items, self.n, self.lock = keep, deque(), 0, threading.Lock()
        # Carried over from the launches before this one, if a journal is configured: on a box that hard resets
        # without a shutdown record, the rows that died are the ones worth still being able to read.
        self.journal = journal
        if journal is not None:
            rows = journal.replay()
            journal.rows_in = len(rows)
            for r in rows:
                r["_restored"] = r.get("boot") or "unknown"    # in-memory only: not in ROW_KEYS, never written
            self.items.extend(rows)                       # newest first, which is how replay returns them
            self.n = max([r.get("seq") or 0 for r in rows], default=0)

    def add(self, f, now=None):
        """One FinishedRequestStats (duck-typed: this file must import without vllm installed)."""
        now = now if now is not None else time.time()
        q, pre, inf, dec = (float(getattr(f, "queued_time", 0) or 0), float(getattr(f, "prefill_time", 0) or 0),
                            float(getattr(f, "inference_time", 0) or 0), float(getattr(f, "decode_time", 0) or 0))
        gen = int(getattr(f, "num_generation_tokens", 0) or 0)
        prompt, cached = int(getattr(f, "num_prompt_tokens", 0) or 0), int(getattr(f, "num_cached_tokens", 0) or 0)
        # Prefill speed for THIS request, computed at the moment the record is made. The engine hands over both
        # the tokens and the seconds, so unlike the "prompt tok/s" card (a counter credited at request end, read
        # as a rate) this is a measured per-request mean. Two numerators matter: with a prefix-cache hit the
        # engine computed `prompt - cached`, so prompt/prefill would report a speed it never earned.
        computed = prompt - cached
        pre_all = (prompt / pre) if prompt and pre > 0 else None
        pre_comp = (computed / pre) if computed > 0 and pre > 0 else None
        pre_rate, pre_basis = ((pre_comp, f"{computed} computed tokens / prefill time ({cached} cached, not read)")
                               if cached > 0 and pre_comp else
                               (pre_all, "prompt tokens / prefill time"))
        e2e = inf if inf > 0 else (q + pre + dec)
        # This request's own decode rate, on the engine's OWN denominator. decode_time spans first token -> last
        # token, so the tokens it pays for are gen - 1: the first token came out of the prefill step, and vLLM's
        # own mean_time_per_output_token is decode_time / (gen - 1) (v1/metrics/stats.py:606-610). Dividing gen
        # by decode_time instead -- what this line did, while labelling itself "the engine's own mean" -- charges
        # the first token twice: 0.17% at 600 tokens, 17% at 6, and it is why a 2-token request read 2x its real
        # rate. Prefer the engine's field; compute its formula when the build does not hand one over.
        tpot = getattr(f, "mean_time_per_output_token", None)
        tpot = float(tpot) if isinstance(tpot, (int, float)) and not isinstance(tpot, bool) and tpot > 0 else None
        own_rate = (1.0 / tpot) if tpot and tpot > 0 else ((gen - 1) / dec if gen > 1 and dec > 0 else None)
        own_basis = (f"1 / the engine's mean {tpot * 1e3:.1f} ms per output token ({gen - 1} tokens after the "
                     f"first, over {dec:.2f} s)" if tpot and tpot > 0 else
                     (f"{gen - 1} tokens after the first over its {dec:.2f} s decode span" if own_rate else None))
        with self.lock:
            self.n += 1
            r = {"id": getattr(f, "request_id", None) or f"eng-{self.n}", "seq": self.n, "path": None,
                 "model": None, "state": "completed",
                 "started_at": now - e2e, "finished_at": now,
                 "wallclock_s": e2e, "first_token_s": q + pre, "queue_s": q,
                 "stream": None, "response_format": "engine", "http_status": None,
                 "usage": {"prompt_tokens": prompt,
                           "completion_tokens": gen,
                           "prompt_tokens_details": {"cached_tokens": cached}},
                 "timings": {"predicted_per_second": own_rate,
                             "speed_basis": own_basis,
                             "tpot_ms": (tpot * 1e3) if tpot and tpot > 0 else None,
                             "tokens_are_estimate": False,
                             "prefill_tok_s": pre_rate, "prefill_basis": pre_basis,
                             "queue_s": q, "prefill_s": pre, "decode_s": dec,
                             "preemptions": int(getattr(f, "num_preemptions", 0) or 0),
                             "max_tokens_param": getattr(f, "max_tokens_param", None),
                             "finish_reason": getattr(f, "finish_reason", None)},
                 "error": None}
            self.items.appendleft(r)
            while len(self.items) > self.keep:
                self.items.pop()
            if self.journal is not None:
                self.journal.append(r)
            return r

    def listing(self):
        with self.lock:
            rows = [{k: r.get(k) for k in ROW_KEYS} for r in self.items]
        for r, n in zip(rows, shared_decode(rows)):          # derived, so never journalled
            r["shared_decode"] = n
        return rows

    def get(self, rid):
        with self.lock:
            for r in self.items:
                if rid in (r["id"], f"req-{r['seq']}"):
                    return bodyless_detail(dict(r, input=None, output=None, response=None, reasoning=None), r,
                                           attached=getattr(self.journal, "readonly", False))
        return None

    def __len__(self):
        with self.lock:
            return len(self.items)


def web_asset(web, rel):
    """Resolve a /web/<rel> request to a file under `web`, or None. A path COMPONENT check, not a prefix one:
    serve/webui.py starts with "serve/web", so a plain startswith() would happily serve the sidecar's own
    source to anyone who asks. Shared by the sidecar and the in-serve plugin so the guard is one function."""
    p = (Path(web) / rel).resolve()
    root = Path(web).resolve()
    if p != root and not str(p).startswith(str(root) + os.sep):
        return None
    return p if p.is_file() else None


class Records:
    """The last --keep requests, newest first, kept in a lock so the poll thread and the page can
    read them while a request is still filling its own entry in."""

    def __init__(self, keep=100, journal=None):
        self.keep, self.items, self.n, self.lock = keep, deque(), 0, threading.Lock()
        self.journal = journal
        if journal is not None:
            rows = journal.replay()
            journal.rows_in = len(rows)
            for r in rows:
                r["_restored"] = r.get("boot") or "unknown"    # in-memory only: not in ROW_KEYS, never written
            self.items.extend(rows)
            self.n = max([r.get("seq") or 0 for r in rows], default=0)

    def absorb(self, rows):
        """Fold rows from an ATTACHED (foreign, read-only) journal into the live list. Rows are oldest-first.

        Deduped on (boot, seq), which is what makes follow() safe to re-anchor after a rotation: overlap is
        expected, duplicates are not. A row with no seq cannot be placed or deduped and is dropped -- replay()
        applies the same judgement to a line it cannot trust.

        `self.n` only has to not go backwards: in this mode the Monitor is not the relay, so it never assigns a
        seq itself, but a counter that jumps back would make a later relay row claim a number already on screen.
        """
        if not rows:
            return 0
        with self.lock:
            seen = {(r.get("boot"), r.get("seq")) for r in self.items}
            added = 0
            for r in sorted(rows, key=lambda x: -int(x.get("seq") or 0)):     # newest first, like self.items
                if r.get("seq") is None:
                    continue
                r["_restored"] = "attached"                 # folded in from another journal, not watched here
                key = (r.get("boot"), r.get("seq"))
                if key in seen:
                    continue
                self.items.appendleft(r)
                seen.add(key)
                added += 1
                while len(self.items) > self.keep:
                    self.items.pop()
            self.n = max([self.n] + [int(r.get("seq") or 0) for r in rows])
            return added

    def start(self, path, model, body, stream):
        # Normalised here rather than trusted from the caller: `get` concatenates this with a str marker, so a
        # bytes body from a future caller would be a 500 in the detail pane rather than a row with a body.
        if isinstance(body, (bytes, bytearray)):
            body = bytes(body).decode("utf-8", "replace")
        with self.lock:
            self.n += 1
            r = {"id": None, "seq": self.n, "path": path, "model": model, "state": "queued",
                 "started_at": time.time(), "wallclock_s": None, "first_token_s": None, "load_s": None,
                 "queue_s": None, "stream": stream, "response_format": "stream" if stream else "json",
                 "http_status": None, "usage": None, "timings": None, "error": None,
                 "_in": body[:CAP], "_in_truncated": len(body) > CAP, "_out": [], "_out_len": 0,
                 "_resp": [], "_reason": [], "tokens_est": 0, "stream_chars": 0}
            self.items.appendleft(r)
            while len(self.items) > self.keep:
                self.items.pop()
            return r

    def finish(self, r, state, status=None, error=None):
        if status is not None:
            r["http_status"] = status
        if error and not r["error"]:
            r["error"] = {"message": str(error)[:2000]}
        if r.get("_closed"):                            # the pump closed it; the relay has nothing to add
            return
        r["state"] = state
        if state in ("completed", "error", "disconnected"):
            r["_closed"] = True
            r["wallclock_s"] = time.time() - r["started_at"]
            gen = (r["usage"] or {}).get("completion_tokens") or r["tokens_est"] or None
            est = not bool((r["usage"] or {}).get("completion_tokens"))
            span = max(r["wallclock_s"] - (r["first_token_s"] or 0.0), 0.0) or r["wallclock_s"]
            r["timings"] = {"predicted_per_second": (gen / span) if gen and span > 0 else None,
                            "tokens_are_estimate": est,
                            # A streamed delta is not a token. vLLM emits one delta per SCHEDULED step per stream,
                            # and a step carries 1 + accepted draft tokens with MTP on (2.05 tokens a stream-step
                            # live), so counting deltas understates the tokens by up to that factor -- and the
                            # decode rate built on it is a FLOOR, not an approximation with a ~ on it. Said in the
                            # row, because this path is the only token count a plain relay ever gets.
                            "gen_basis": (f"{r['tokens_est']} streamed deltas over {r['stream_chars']} characters "
                                          "-- a delta is a step, not a token, so this token count is a floor"
                                          if est and r["tokens_est"] else None)}
            # Same per-request prefill mean as the engine-side record, built from what a relay can see: the
            # prompt token count the response reports and the wait for the first token. Labelled as this page's
            # own measurement (it includes anything the engine queued before starting), never presented as the
            # engine's.
            ptok = (r["usage"] or {}).get("prompt_tokens")
            pspan = (r["first_token_s"] - (r.get("queue_s") or 0.0)) if r.get("first_token_s") else None
            r["timings"]["prefill_tok_s"] = (ptok / pspan) if ptok and pspan and pspan > 0 else None
            r["timings"]["prefill_basis"] = ("prompt tokens over first-token latency, timed through this page"
                                             if r["timings"]["prefill_tok_s"] else None)
            # Journal LAST, once every ROW_KEYS field exists. Journal.append serialises the row immediately, so
            # appending before wallclock_s and timings were set wrote nulls for both to disk on every relay row:
            # the list looked right in memory and every restored row lost its wall, its decode rate, and its
            # span (shared_decode answers None for a row with no timings). The engine-side path
            # (EngineRecords.add) already builds the row first and appends last.
            if self.journal is not None:
                self.journal.append(r)

    def note(self, r, text):
        if r["_out_len"] < CAP:
            r["_out"].append(text[:CAP - r["_out_len"]])
            r["_out_len"] += len(text)

    def note_reason(self, r, text):
        if len(r["_reason"]) < CAP:
            r["_reason"].append(text[:CAP - len(r["_reason"])])

    def note_resp(self, r, chunk):
        if sum(map(len, r["_resp"])) < CAP:
            r["_resp"].append(chunk[:CAP - sum(map(len, r["_resp"]))])

    def listing(self):
        with self.lock:
            rows = [{k: r.get(k) for k in ROW_KEYS}
                    | {"id": r["id"] or f"req-{r['seq']}"} for r in self.items]
        for r, n in zip(rows, shared_decode(rows)):          # derived, so never journalled
            r["shared_decode"] = n
        return rows

    def get(self, rid):
        with self.lock:
            for r in self.items:
                if rid in (r["id"], f"req-{r['seq']}"):
                    if "_in" not in r:                    # no body was kept for this row by THIS process. Three
                        # different reasons end up here and they need three different sentences: a journal row, a
                        # row read out of the engine's own finished-request stats, and (rarely) a relay row from a
                        # sidecar that has since been restarted. Printing "No input." over any of them is the page
                        # claiming it looked and found nothing.
                        out = {k: r.get(k) for k in ("id", "seq", "path", "model", "state", "started_at",
                                                     "wallclock_s", "first_token_s", "load_s", "queue_s",
                                                     "stream", "http_status", "response_format", "usage",
                                                     "timings", "error")}
                        out["id"] = r["id"] or f"req-{r['seq']}"
                        out["input"] = out["output"] = out["response"] = out["reasoning"] = None
                        return bodyless_detail(out, r, attached=getattr(self.journal, "readonly", False))
                    out = {k: r.get(k) for k in ("id", "seq", "path", "model", "state", "started_at",
                                                 "wallclock_s", "first_token_s", "load_s", "queue_s",
                                                 "stream", "http_status", "response_format", "usage",
                                                 "timings", "error")}
                    out["id"] = r["id"] or f"req-{r['seq']}"
                    out["input"] = r["_in"] + ("…[truncated]" if r["_in_truncated"] else "")
                    out["output"] = "".join(r["_out"])
                    out["reasoning"] = "".join(r["_reason"]) or None
                    out["response"] = b"".join(r["_resp"]).decode("utf-8", "replace")
                    out["output_truncated"] = r["_out_len"] >= CAP
                    out["source"] = "proxy"
                    return out
        return None


# ---------------------------------------------------------------------------------------- the sidecar
def stack_info():
    """Which code the serve behind these pages is running: the plugin's version and the commit of the tree it was
    loaded from.

    Read once at startup rather than on every poll: it is a fact about this process, and a header that says
    "vLLM 0.32 - plugin 0.4.0 - b85a496" answers "is the live one the new one?" from a screenshot, which is the
    question that otherwise costs an ssh and a look at the launch log. Fields are simply absent when the plugin is
    not importable (a sidecar running outside the serve's venv) or the code was installed rather than checked out
    (site-packages has no .git); the pages print what is there and drop what is not.

    One wrinkle worth naming: the static files are read per request, so a CSS or JS edit lands in the page before
    this line moves. `stack` describes the tree the process IMPORTED when it started -- a watcher of the tree would
    be a different fact, and a cheaper but less useful one.
    """
    out = {}
    try:
        import r9700_vllm
        out["plugin"] = getattr(r9700_vllm, "__version__", "") or ""
        root = Path(getattr(r9700_vllm, "__file__", "")).resolve().parents[1]
    except Exception:
        return out
    git = root / ".git"
    if not git.is_dir():
        return out
    try:
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            out["branch"] = head[5:].split("/")[-1]         # refs/heads/master -> master: the page shows it
            ref = git / head[5:]
            commit = ref.read_text().strip() if ref.exists() else ""
        else:
            commit = head                                   # detached HEAD: the sha is in the file
        if not commit:                                      # packed refs
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True, timeout=5).stdout.strip()
        if commit:
            out["commit"] = commit[:8]
            out["dirty"] = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                               capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception as e:
        out["commit_error"] = str(e)[:120]
    return out


def engine_version(cfg_ver, body):
    """The version the HEADER prints, and where the number came from.

    A --version typed by whoever started the monitor wins (an engine that does not serve /version is not an
    error), but otherwise the engine is asked: a sidecar can outlive the venv it was started against, and a
    version the monitor remembered is how "is this the new build?" gets answered from a stale number. The source
    travels in the payload so the page can be asked which it is.
    """
    if cfg_ver:
        return {"vllm_version": cfg_ver, "version_src": "cmdline"}
    try:
        ver = str(json.loads(body).get("version") or "")
    except (ValueError, AttributeError, TypeError):
        ver = ""
    return {"vllm_version": ver, "version_src": "engine /version"} if ver else {}



# ------------------------------------------------------------------ the front door's byte tap, read back
# The pipe (serve/gateway.py) is the only process on this topology that ever holds both a request and its answer,
# and it keeps a copy only when asked (GATEWAY_CAPTURE + the X-R9K-Capture: 1 header). This sidecar reads that
# copy over loopback and merges it into the row it is showing -- so the extraction below parses bodies in a page
# process, which is exactly where parsing belongs and the door refuses it.
CAPTURE_URL = os.environ.get("R9K_CAPTURE_URL", "").strip()


def gateway_capture(rid):
    """The door's capture of this id, as fields the detail panes already understand. None on any failure: a door
    that is down or has no capture leaves the row describing itself, which the panes already say."""
    if not CAPTURE_URL or not rid:
        return {}
    try:
        with urllib.request.urlopen(f"{CAPTURE_URL}?id={urllib.parse.quote(str(rid))}", timeout=3) as f:
            got = json.load(f)
    except (urllib.error.URLError, OSError, ValueError):
        return {}
    row = got.get("row") if got.get("found") else None
    if not row:
        return {}
    out = {"capture": {"at": row.get("at"), "cap": None, "state": row.get("state"),
                       "bytes_in": row.get("bytes_in"), "bytes_out": row.get("bytes_out"),
                       "input_truncated": row.get("input_truncated"),
                       "response_truncated": row.get("response_truncated")}}
    if row.get("input"):
        out["input"] = row["input"]
    if row.get("response"):
        out["response"] = row["response"]
        ans, rsn = captured_text(row["response"])
        if ans:
            out["output"] = ans
        if rsn:
            out["reasoning"] = rsn
    # The door saw the request LINE, which the engine's stats do not carry (FinishedRequestStats has no path and
    # no model field -- read the dataclass, not the docs): this is where a row gets its path back.
    if row.get("path"):
        out["path"] = row["path"]
    if row.get("model"):
        out["model"] = row["model"]
    return out


def restored_row(r):
    """True when this process READ the row (off the journal, or out of an attached one) rather than watched the
    request go through.

    `boot` cannot be the test: a live row carries its own launch's boot too -- the list has to say which launch a
    row belongs to after a restart -- and a boot is only `<seconds>-<pid>`, so two journals opened in the same
    second of one process share it. The live box showed what that meant: every live row was labelled "restored
    from the journal". The honest mark is the one only the reader can make, so the replay and the absorb stamp it.
    """
    return bool(r.get("_restored"))


def bodyless_detail(out, r, attached=False):
    """Say, for a row whose body nobody kept, WHICH process handled it and what it keeps -- then merge in the front
    door's copy if it has one.

    The sentence matters more than it looks. "No input." printed under the heading "The request body as it arrived."
    reads as a lookup that found an empty body; it is really the page claiming a fact it never measured. Three arms
    end up here and they are three different claims: a row restored from the journal, a row read out of the
    engine's own stats, and a relay row whose sidecar was restarted.
    """
    if restored_row(r):
        out["source"] = "journal"
        if attached or r.get("_restored") == "attached":
            # No claim about whether that launch is still up -- the boot is <seconds>-<pid> of the process that
            # WROTE the row, and on this box that process is the live serve. "Restored from an earlier launch" was
            # the old sentence and it was wrong for every row the Monitor folds in while the engine keeps running.
            note = ("This row was read out of a request journal this process does not write: the serve journals "
                    f"its own finished requests and the Monitor follows that file read-only (written by launch "
                    f"{r.get('boot')}). That file keeps timings and token counts and never the text.")
        else:
            note = (f"This row was restored from the request journal of an earlier launch ({r.get('boot')}), "
                    "which keeps timings and token counts but never the text.")
    else:
        out["source"] = "engine"
        note = ("This row came from the engine's own finished-request stats. Read the record, not the docs: "
                "vllm/v1/metrics/stats.py FinishedRequestStats carries request_id, the token counts and the timing "
                "breakdown -- no text, and not even a path or a model name. Nothing downstream of the engine can "
                "recover a body from it.")
    merged = gateway_capture(out.get("id") or "")
    if merged:
        note = ("The body below was copied by the front door (serve/gateway.py) -- the only process on this box "
                "that sees both the request and the answer -- matched by the id in the engine's own answer.")
    elif CAPTURE_URL:
        note += (" The front door was asked for this id and has no capture of it: it keeps a copy only of requests "
                 "that send the header X-R9K-Capture: 1 while GATEWAY_CAPTURE is on.")
        # Said ONCE. The pane keeps its own fuller fallback for boxes where nothing wired the two together, and
        # printing the same recipe twice under an empty pane leaves a reader guessing which sentence is current.
        # So the payload states that its own sentence covered it -- rather than the page hunting for a substring
        # in prose and hoping nobody rewords it.
        out["says_capture"] = True
    out["input_note"] = note
    out.update(merged)
    return out


def captured_text(raw):
    """(answer text, reasoning text) out of a captured response body -- one JSON answer or one SSE stream of
    deltas. Best effort on purpose: it reads what the panes show, and returns (None, None) rather than inventing
    an answer when the copy is truncated mid-chunk. The raw bytes stay available as the "API response" pane."""
    if not raw:
        return None, None
    try:
        obj = json.loads(raw)
        ch = (obj.get("choices") or [{}])[0]
        msg = ch.get("message") or ch.get("delta") or {}
        return (msg.get("content"), msg.get("reasoning_content") or msg.get("reasoning"))
    except ValueError:
        pass
    out, reason, ok = [], [], False
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        try:
            obj = json.loads(line[5:].strip())
        except ValueError:
            continue
        ch = (obj.get("choices") or [{}])[0]
        d = ch.get("delta") or ch.get("message") or {}
        if d.get("content"):
            out.append(d["content"])
            ok = True
        r = d.get("reasoning_content") or d.get("reasoning")
        if r:
            reason.append(r)
    return ("".join(out) if ok else None, "".join(reason) or None)


class Hub:
    def __init__(self, cfg):
        self.cfg = cfg
        cfg.setdefault("stack", stack_info())
        # The request journal: a JSONL file of finished rows, replayed at startup, so the list survives what
        # this box does to a process (see Journal). Off unless a path is configured.
        # A sidecar may ATTACH the merged monitor's journal read-only instead of owning one: that is what keeps
        # the dead launch's rows on screen while the serve itself is down (the incident case).
        jpath = cfg.get("journal") or cfg.get("journal_attach")
        self.journal = Journal(jpath, cfg["keep"], readonly=not cfg.get("journal")) if jpath else None
        self.rec = Records(cfg["keep"], journal=self.journal)
        # When the monitor runs INSIDE the serve (serve/plugin), the per-request records come from the
        # engine's own stat logger instead of a relay, and /metrics is read from the process's Prometheus
        # registry instead of over a socket it happens to be serving itself.
        self.eng = cfg.get("engine_records")
        self.status = {"mode": cfg["mode"], "at": 0.0, "reachable": False, "upstream": cfg["upstream"],
                       "live": {}, "rate": {}, "history": [], "requests_kept": 0, "models": []}
        self.gpus, self.models, self.meta = [], [], {}
        self.prev, self.prev_t, self.hist = {}, 0.0, deque(maxlen=HIST)
        # The trailing-average ring: cumulative counters sampled every AVG_STEP seconds, so a 1 h mean can be an
        # exact delta of two cumulative reads instead of an average of 3,600 one-second guesses.
        self.avgring = deque(maxlen=AVG_KEEP)
        # The hour-long version of the four waveforms (see SLOW_STEP): a point per interval, each holding the
        # counters it needs to difference against for the next one.
        self.slowhist = deque(maxlen=SLOW_KEEP)
        # Per-card history, sampled by gpu_poll: one entry per gpu poll with one slot per card, aligned by
        # index (read_gpus sorts by card name, and the card set does not change under us). VRAM in particular
        # is a number people ask us to prove by hand -- the soak runs log it to a side file to show a leak is
        # not happening -- and a ring on the page is the same evidence, continuously, with no script.
        self.gpuhist = deque(maxlen=HIST)
        # PCIe chain state and its ring, same beat as the cards. The waves are per-poll deltas of counters that
        # are cumulative since boot, which is why the sidecar keeps the last totals to difference against.
        self.pcie, self.pciehist, self.aer_last = [], deque(maxlen=HIST), {}
        # AER events with timestamps: the counters are eventual, so the interesting object is the event, not
        # the curve. Kept newest-first for the page, and bounded -- a day of a misbehaving link must not grow
        # the payload.
        self.aer_named, self.pcie_events = {}, deque(maxlen=60)
        self.aer_quiet = {}            # chain bus -> when a counter last moved (drives quiet_s)
        self.aer_recent = {}           # chain bus -> (time, n) events in the trailing window (drives rate_per_min)
        self.aer_watch = {}            # chain bus -> the first poll that saw it (rate_per_min's denominator)
        self.health, self.engine, self.host = None, {}, read_host()
        # Which rank owns which card (KFD) and what the driver has faulted on (kernel journal). The first is
        # read with the cards, the second on its own beat inside gpu_poll; both exist because the 2026-11-15
        # fault hunt could not answer "which card, which rank" from anything the page already carried
        # (notes/bug-causal-conv1d-oob.md §15).
        # `started` is one half of the anchor that decides whose faults those counts are (launch_anchor); in the
        # merged page it is the serve's own start, because this object is built when the plugin loads.
        self.started = time.time()
        self.ranks, self.faults, self.faults_error, self.faults_t = {}, None, None, 0.0
        # What ended the PREVIOUS boot (ACPI BERT, replayed by the kernel at startup) and how many such
        # records the journal still holds. Read once: neither can change while this process is alive.
        self.slotmap = []
        self.death, self.deaths = read_death(), None
        # The standing hardware alert (setup.py raises it; nothing here raises it). Read by mtime like the recipe:
        # the file an operator is waiting on is a file that changes while the page is up.
        self.alert, self.alert_error, self.alert_mtime = None, None, None
        # The write token for the alert-channel form (`POST /api/notify`). It is NOT authentication -- anyone who can
        # load this page can read it from GET /api/notify. What it stops is a POST from a page that is not this one:
        # another site in the same browser can send the request but cannot read the token to echo it back. On a
        # monitor started with --key, every /api/* including this one needs the key on top.
        self.notify_token = secrets.token_urlsafe(24)
        self.launch = None                                  # set below, once the meta file has been read
        self.meta_mtime, self.meta_error = None, None
        self.key_needed, self.smi_error = False, None
        self.lock = threading.Lock()
        if self.death is not None:
            # The count costs one kernel-log read per boot the journal holds, so it runs in a thread: the page
            # comes up at once and gains "18 deaths, all naming the same block" a second or two later.
            threading.Thread(target=self._read_deaths, name="r9700-webui-deaths", daemon=True).start()
        # Same reason for the driver's fault lines, on a beat of its own (see _fault_poll).
        if self.cfg.get("journal_cmd", None) is not False:
            threading.Thread(target=self._fault_poll, name="r9700-webui-faults", daemon=True).start()
        else:
            self.faults = {"total": None, "events": None, "by_card": {}, "last": None, "list": [],
                           "error": "journal read disabled (cfg journal_cmd=False)"}
        if cfg["meta"]:
            try:
                self.meta = json.loads(Path(cfg["meta"]).read_text())
                self.meta_mtime = os.stat(cfg["meta"]).st_mtime
            except (OSError, ValueError) as e:
                self.meta_error = f"{cfg['meta']}: {e}"
                print(f"webui: --meta {cfg['meta']} not read: {e}", file=sys.stderr)
        if self.meta:
            # The command that would bring THIS launch back, assembled from the parameters the launch recorded
            # for itself rather than retyped by whoever is standing at the machine at 03:00. It has to be built
            # after the meta read: built before it, the dict was empty and the page had no command to show
            # (measured: `launch: None` on the sidecar's first run with --meta passed).
            self.launch = launch_hint(self.meta)

    def refresh_meta(self):
        """Re-read the recipe file when it changes.

        It used to be read once at startup, which outlived itself: a sidecar that survives a relaunch keeps
        answering with the PREVIOUS launch's recipe. Measured on 2026-11-05 -- the merged page on :8080 reported 33
        recipe keys including the multimodal ones, while the sidecar on :8099, reading the same path, reported 30
        keys and no mm facts at all, because it had started before that launch. A page that reports a recipe has to
        notice when the recipe is no longer the one on disk, and it has to say when the read fails.
        """
        p = self.cfg.get("meta")
        if not p:
            return
        try:
            m = os.stat(p).st_mtime
            if m == self.meta_mtime:
                return
            meta = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            self.meta_error = f"{p}: {e}"
            return
        with self.lock:
            self.meta, self.meta_mtime, self.meta_error = meta, m, None
            self.launch = launch_hint(meta)

    def _read_deaths(self):
        """The death count, off the startup path (see Hub.__init__)."""
        hist = death_history()
        with self.lock:
            self.deaths = hist

    def _read_alert(self):
        """The standing hardware alert, by mtime -- cheap, and it has to be fresh: an alert raised while the page
        is open is the whole point of having one."""
        path = self.cfg.get("alert") or ALERT_DEFAULT
        try:
            m = os.stat(path).st_mtime
        except OSError:
            with self.lock:
                self.alert, self.alert_error = None, None      # no file: no alert, the normal state
            return
        if m == self.alert_mtime:
            return
        row = live_alert(path)
        with self.lock:
            if isinstance(row, dict) and row.get("error"):
                self.alert, self.alert_error = None, row["error"]
            else:
                self.alert, self.alert_error, self.alert_mtime = row, None, m

    # ---- upstream reads (observe mode's whole footprint) -----------------------------------------
    def get(self, path, timeout=4.0):
        hdrs = {"Authorization": f"Bearer {self.cfg['key']}"} if self.cfg["key"] else {}
        req = urllib.request.Request(self.cfg["upstream"] + path, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()

    def metrics_text(self):
        fn = self.cfg.get("metrics_fn")
        if fn:
            return fn()
        return self.get("/metrics")[1].decode("utf-8", "replace")

    def rows(self):
        """The request list the page shows: engine records when running inside the serve, relay rows otherwise.

        One method because three callers now want the same thing (the payload, /api/requests, and the derived
        context-size block), and a fourth that reads `self.rec.listing()` directly would be a fourth that
        reports a different launch in merged mode.
        """
        return self.eng.listing() if self.eng is not None else self.rec.listing()

    def kept(self):
        return len(self.eng) if self.eng is not None else len(self.rec.items)

    def record_detail(self, rid):
        """One request's detail, engine records first: in merged mode there are no relay records."""
        if self.eng is not None:
            return self.eng.get(rid)
        return self.rec.get(rid)

    def slow_point(self, cur, cap, t0):
        """One point of the hour-long waveforms.

        The rate is the interval's, not the instant's: generated and prompt tokens differenced against the
        previous point, KV growth the same way. A 1 s window sampled once every 15 s would show the gaps between
        the beats instead of the trend -- which is the exact complaint this whole change is about. The per-stream
        rate divides by the mean running across the interval, taken from the fast ring (which has a sample every
        poll), not by whatever this poll happened to see.
        """
        base = self.slowhist[-1] if self.slowhist else None
        dt = (t0 - base["at"]) if base and t0 > base["at"] else None
        kvn = next((n for n in KV_USED if cur.get(n)), None)
        gnow = (cur.get("generation_tokens_total") or [0.0, 0.0, 0])[0]
        pnow = (cur.get("prompt_tokens_total") or [0.0, 0.0, 0])[0]
        kvnow = (cap * cur[kvn][1]) if (cap and kvn) else None
        inow = (cur.get("iteration_tokens_total_count") or [0.0, 0.0, 0])[0]
        runs = [h.get("running") for h in self.hist if h.get("at", 0) > (base["at"] if base else 0)]
        runs = [r for r in runs if isinstance(r, (int, float))]
        runm = (sum(runs) / len(runs)) if runs else (cur.get("num_requests_running") or [0, 0.0, 0])[0]
        gen = (gnow - base["c"]["gen"]) / dt if (base and dt) else None
        prompt = (pnow - base["c"]["prompt"]) / dt if (base and dt) else None
        kvrate = ((kvnow - base["c"]["kv"]) / dt) if (base and dt and kvnow is not None
                                                     and base["c"]["kv"] is not None) else None
        # A counter that went backwards is an engine restart inside the interval: the difference is not a rate,
        # and a rate of -100 million tok/s is a number nobody can act on. None, so the waveform draws a gap.
        # The KV-growth series is NOT guarded that way: a negative there is the pool draining as requests
        # finish, which is what that series is for.
        gen = None if (gen is not None and gen < 0) else gen
        prompt = None if (prompt is not None and prompt < 0) else prompt
        return {"at": t0,
                "gen_tok_s": gen,
                "prompt_tok_s": prompt,
                "stream_tok_s": (gen / runm) if (gen is not None and runm) else None,
                "kv_tok_s": kvrate,
                # generated tokens per iteration record over the interval -- a count ratio, so it survives a
                # restart-free interval the way the rates do not, and it is a total, not a per-stream mean
                "gen_per_step": ((gnow - base["c"]["gen"]) / (inow - base["c"]["iter"]))
                                if (base and base["c"].get("iter") is not None
                                    and (inow - base["c"]["iter"]) > 0) else None,
                "kv_used_pct": (100.0 * cur[kvn][1]) if kvn else None,
                "running": runm,
                "c": {"gen": gnow, "prompt": pnow, "kv": kvnow, "iter": inow}}

    def _fault_poll(self):
        """Read the kernel journal every KERNEL_FAULT_S seconds, off the card path.

        Its own thread because journalctl's cost is unpredictable (it walks the boot's journal) and the Cards
        panel must not wait for it. A failed read stores the error and keeps trying; the page shows "unknown",
        never a zero (see kernel_faults)."""
        while True:
            try:
                got = kernel_faults(self.cfg.get("journal_cmd"))
            except Exception as exc:                    # a read that raises must not take the thread with it
                got = {"total": None, "events": None, "by_card": {}, "last": None, "list": [],
                       "error": f"{type(exc).__name__}: {exc}"}
            # Whose faults are these? The launch on screen, or one of the earlier ones this boot? A [gfxhub] page
            # fault is a rank dying, so the faults of a launch that is over describe a machine that no longer
            # exists -- the card must not shout about them forever (fault_window).
            with self.lock:
                meta = dict(self.meta or {})
            got.update(fault_window(got, launch_anchor(meta, self.started)))
            self.faults = got
            self.faults_t = time.time()
            time.sleep(KERNEL_FAULT_S)

    def poll(self):
        while True:
            t0 = time.time()
            try:
                # Before the metrics work, and outside the lock: the recipe file is one stat in the common case, and
                # a page describing yesterday's recipe is the failure this prevents.
                self._read_alert()
                self.refresh_meta()
                # An ATTACHED journal is another process's file, and it keeps growing while this page is up.
                # Outside the lock and before the metrics work: the rows it yields are what the request list, the
                # crowding chips and the context-size card are all derived from, so a list that stopped following
                # quietly turns every one of those into a description of the past (measured 2026-11-16: 8.9 h stale).
                if self.journal is not None and self.journal.readonly and self.eng is None:
                    new = self.journal.follow()
                    if new:
                        self.rec.absorb(new)
                cur, cap, info = parse_metrics(self.metrics_text())
                dt = (t0 - self.prev_t) if self.prev_t else None
                with self.lock:
                    payload = derive(cur, self.prev, dt, cap, info, self.cfg["mode"],
                                     self.kept(), list(self.hist))
                    # Means over 1 min / 15 min / 1 h next to the 1 s window's rate: the window answers "right
                    # now", and on a launch with six streams and 90 k-token prompts one poll is a coin toss.
                    # Sampled on its own beat, not per poll -- these spans are minutes wide, and a 1 s ring for
                    # an hour is 720 points of noise to average.
                    if not self.avgring or t0 - self.avgring[-1]["at"] >= AVG_STEP:
                        self.avgring.append(avg_sample(cur, t0))
                    payload["avg"] = trailing(list(self.avgring), cur, t0)
                    if not self.slowhist or t0 - self.slowhist[-1]["at"] >= SLOW_STEP:
                        self.slowhist.append(self.slow_point(cur, cap, t0))
                    payload["history_slow"] = list(self.slowhist)
                    payload["slow_step_s"] = SLOW_STEP
                    payload["upstream"] = self.cfg["upstream"]
                    payload["reachable"] = True
                    payload["health"] = self.health
                    payload["models"] = self.models
                    payload["engine"] = self.engine
                    # The per-card fault count rides on the card row, because the card is what a reader looks at.
                    # Two numbers on purpose: `faults` is every line the driver wrote against that card this boot
                    # (history, muted on the page), `faults_launch` is the ones belonging to the launch being
                    # described (the only ones a card should raise its voice about).
                    # (self.faults is written by _fault_poll; by_card is keyed by short bus id, as KFD reports it.)
                    fby = (self.faults or {}).get("by_card") or {}
                    fnw = ((self.faults or {}).get("now") or {}).get("by_card") or {}
                    payload["gpus"] = [dict(g,
                                            faults=fby.get((g.get("bus") or "").replace("0000:", "").lower()),
                                            faults_launch=fnw.get((g.get("bus") or "").replace("0000:", "")
                                                                   .lower()))
                                      for g in self.gpus]
                    payload["gpus_history"] = list(self.gpuhist)
                    payload["pcie"] = self.pcie
                    payload["pcie_history"] = list(self.pciehist)
                    payload["pcie_events"] = list(self.pcie_events)
                    payload["smi"] = bool(self.cfg["smi"])
                    payload["smi_error"] = self.smi_error
                    # Which rank owns which card, and what the driver has page-faulted on. Both are read with the
                    # cards (rank_holds / kernel_faults), and both exist because of the 2026-11-15 fault hunt:
                    # the card under every fault and the rank that held it turned out to be two different facts
                    # (notes/bug-causal-conv1d-oob.md §15), and neither was answerable from the page.
                    # engine_state is the four-way judgement setup.py's watcher makes -- including "wedged", the
                    # state that left a dead launch looking healthy for 26 minutes.
                    payload["ranks"] = list(self.ranks.values())
                    payload["faults"] = self.faults
                    payload["engine_state"], payload["ranks_holding"] = engine_state(self.health, self.ranks)
                    payload["meta"] = self.meta
                    payload["meta_src"] = self.cfg["meta"] or None
                    # When the recipe was written, and what went wrong reading it. A sidecar can outlive the launch
                    # its recipe describes; the page has to be able to say WHICH launch it is describing, and a
                    # failed read must not look like an empty recipe.
                    payload["meta_mtime"] = self.meta_mtime
                    payload["meta_error"] = self.meta_error
                    # Rebuilt every poll on purpose: the machine-local env file is a file an operator edits while
                    # the box is up, and a page that cached it at start would be a page that disagrees with the
                    # file it names.
                    payload["env"] = env_block(self.cfg["mode"])
                    payload["argv"] = argv_line()
                    # The address the process is actually listening on, from its own config rather than from a
                    # guess: on this box the bind is a machine-local fact, and a page that prints a URL it hopes
                    # is the one that answers is the page that sends people to a port nothing is on.
                    payload["bind"] = self.cfg.get("bind")
                    payload["port"] = self.cfg.get("port")
                    payload["poll_s"] = self.cfg["poll"]
                    payload["key_needed"] = self.key_needed or bool(self.cfg["key"])
                    payload["merged"] = self.eng is not None     # `is not None`, not bool(): an empty
                                                                  # EngineRecords is falsy by __len__
                    # Whether the list in front of the reader extends back past this process, and where that
                    # came from -- after a hard reset, the rows on screen are evidence from the dead launch.
                    j = getattr(self.eng, "journal", None) or self.journal
                    payload["journal"] = j.info() if j else None
                    # Context size, prompt vs UNCACHED, over the rows this list holds. It rides the status payload
                    # rather than only /api/requests because it is a derived summary of the same rows, and the
                    # reader needs it beside the rates: the measured fact on this box is that cold prefill -- not
                    # pool pressure -- is what puts seconds in front of everyone else's first token.
                    payload["lengths"] = length_stats(self.rows(), window=_window_from_models(self.models))
                    # The last thing the firmware recorded about the death that precedes this launch.
                    payload["last_death"] = self.death
                    payload["deaths"] = self.deaths
                    # The card-level hardware claim, and why there is none if the file could not be read. Kept out
                    # of the fault COUNT on purpose: the count says how often, the alert says when "restart it
                    # again" stopped being the answer.
                    # The on-demand perception layer: which ASR profile answered in the last 24 h, how often auto
                    # paid twice, which way the VAD rule went. It rides /api/status rather than a new endpoint
                    # because the page already polls this one every tick, and because it must keep answering when
                    # the engine itself is down -- the CPU layer does not depend on the GPU one.
                    payload["perception"] = perception_view()
                    payload["alert"] = self.alert
                    payload["alert_error"] = self.alert_error
                    # Whether that claim has a CHANNEL, and whether the channel has ever delivered. Masked -- host,
                    # path, keyword and the last errcode, never the token. A red card with no channel is a claim
                    # nobody was told about, and the page should say so instead of letting the colour imply a ping.
                    payload["notify"] = notify_view(self.cfg.get("notify") or NOTIFY_DEFAULT,
                                                    self.cfg.get("notify_last") or NOTIFY_LAST_DEFAULT)
                    payload["port"] = self.cfg.get("port")
                    payload["slot_map"] = self.slotmap
                    payload["launch"] = self.launch
                    payload["stack"] = self.cfg.get("stack") or {}
                    self.prev, self.prev_t, self.status = cur, t0, payload
                self.hist.append({"at": t0, "gen_tok_s": payload["rate"].get("generation_tok_s"),
                          "gen_per_step": payload["rate"].get("gen_per_step"),
                                  "stream_tok_s": payload["rate"].get("stream_tok_s_live"),
                                  "kv_tok_s": payload["rate"].get("kv_tok_s"),
                                  "kv_used_pct": payload["live"].get("kv_used_pct"),
                                  "running": payload["live"].get("running")})
            except Exception as e:                                # a stopped launch is normal state
                if isinstance(e, urllib.error.HTTPError):
                    self.key_needed = e.code == 401                 # a keyed serve answers 401 to our GETs
                with self.lock:
                    self.status = dict(self.status, reachable=False, at=time.time(),
                                       perception=perception_view(),
                                       upstream=self.cfg["upstream"], error=str(e)[:300],
                                       key_needed=self.key_needed or bool(self.cfg["key"]),
                                       gpus=self.gpus, gpus_history=list(self.gpuhist),
                                       pcie=self.pcie, pcie_history=list(self.pciehist),
                                       slot_map=self.slotmap,
                                       pcie_events=list(self.pcie_events),
                                       models=self.models, engine=self.engine,
                                       meta=self.meta, requests_kept=self.kept(),
                                       stack=self.cfg.get("stack") or {})
            time.sleep(self.cfg["poll"])

    def slow_poll(self):
        """/health and /v1/models do not need 2 s freshness; /metrics is the one that carries rates."""
        while True:
            try:
                code, _ = self.get("/health")
                self.health = code
                _, body = self.get("/v1/models")
                self.models = json.loads(body).get("data", [])
                # The version the HEADER prints has to come from the engine, not from whoever started the
                # monitor -- see engine_version().
                try:
                    vbody = self.get("/version")[1]
                except (urllib.error.URLError, OSError):
                    vbody = ""
                self.engine = engine_version(self.cfg.get("version"), vbody)
            except Exception:
                self.health = None
            time.sleep(min(15.0, max(2.0, self.cfg["poll"] * 5)))

    def gpu_poll(self):
        while True:
            self.gpus = read_gpus(self.cfg["gpus"])
            if self.cfg["smi"]:
                by_bus, err = read_smi(self.cfg["smi"])
                self.smi_error = err
                if by_bus:
                    self.gpus = merge_smi(self.gpus, by_bus)
            # What a card refuses to answer (EBUSY while a compute context holds it) is stored as a null, not
            # a 0: the gap is drawn as a gap, and a card that stops answering does not look like a card that
            # went idle.
            self.gpuhist.append({"at": time.time(), "cards": [
                {"card": g.get("card"), "bus": g.get("bus"), "busy_pct": g.get("busy_pct"),
                 "vram_used": g.get("vram_used"), "vram_total": g.get("vram_total"),
                 "sclk_mhz": g.get("sclk_mhz"), "power_w": g.get("power_w"),
                 "power_cap_w": g.get("power_cap_w"), "temp_c": g.get("temp_c"),
                 # mem gets its own slot because on this box it is the sensor that separates the cards at all
                 # (card4 95.7 C against 82.7-86.0 for the rest, with junction equal); edge stays out of the
                 # ring, since three temperature waves per card is where a panel starts being unreadable.
                 "temp_mem_c": g.get("temp_mem_c")}
                for g in self.gpus]})
            self.host = read_host()
            # Which rank owns which card, from KFD, joined onto the card rows by bus id. This is the only
            # honest way to print "the card under rank 0": HIP's index order is exactly what an operator
            # permutes when they are testing whether a fault follows the rank or the card.
            holds = rank_holds(self.cfg.get("kfd", "/sys/class/kfd/kfd"))
            if holds is not None:
                self.ranks = holds
                for g in self.gpus:
                    b = (g.get("bus") or "").replace("0000:", "").lower()
                    for h in holds.values():
                        if h.get("bus") and h["bus"].lower() == b:
                            g["rank"] = h["rank"].replace("VLLM::", "")     # "Worker_TP1": what the engine calls it
                            g["rank_pid"] = h["pid"]
                            g["rank_gib"] = h["gib"]
            # The kernel journal is NOT read here. It used to be, and a 1-2 s journalctl at the head of the first
            # gpu_poll iteration delayed the slot join and the card ring badly enough to fail both page tests --
            # and on a box whose journal is slow, it would freeze the Cards panel. It gets its own thread
            # (_fault_poll), on its own beat.
            # .get, not []: a cfg built by the other entry point (serve/plugin) is not guaranteed to carry the
            # newest keys, and a KeyError here kills the poll thread silently -- the Cards panel keeps its last
            # frame and looks alive. That is exactly what happened when the PCIe key shipped without the plugin
            # cfg knowing it: the merged page had one card sample and no PCIe, and the serve log held a dead thread.
            if self.cfg.get("pci"):
                chains = read_pcie(self.cfg["pci"])
                # Normalise the domain: read_gpus reports "0000:c3:00.0" and the chain summary strips it to
                # "c3:00.0", and an unnormalised join left every chain row labelled by BDF with no card name
                # (visible on the live page: "06:00.0 32.0 GT/s" instead of "card4").
                by_bus = {(g.get("bus") or "").replace("0000:", ""): g.get("card") for g in self.gpus}
                for ch in chains:
                    ch["card"] = by_bus.get(ch["bus"])
                # And the other direction: the card rows carry the slot their chain sits in. The join is by
                # chain, not by bus id, because the BIOS names the slot at the card's switch upstream port
                # (0000:c4:00), which is not the GPU endpoint's own bus id (c6:00.0).
                slot_by_ep = {ch["bus"]: ch.get("slot") for ch in chains if ch.get("slot")}
                for g in self.gpus:
                    g["slot"] = slot_by_ep.get((g.get("bus") or "").replace("0000:", "").lower())
                # And the link itself, on the card. The Monitor used to answer the link question in its own
                # panel; it is one number per card (Gen5, or the generation it actually negotiated) and it
                # belongs where the card is. The AER counters still ride the payload, the journal and
                # tools/journal-pcie.py -- what stopped surfacing on the page is the error COUNT by itself:
                # this box carries dozens of correctables a minute through a weight load with every link at
                # its full 32.0 GT/s, and a number that never means anything you would act on is noise that
                # costs the one colour that does mean something. The badge only speaks when the link is below
                # its rating (see monitor.css/.gpu-link), which is the state someone acts on.
                link_by_ep = link_facts(chains)
                for g in self.gpus:
                    lk = link_by_ep.get((g.get("bus") or "").replace("0000:", "").lower())
                    if lk:
                        g["link"] = lk
                # Chassis order, and the one-line answer to "which GPU is which PCIe address in which slot".
                order_by_slot(self.gpus, chains)
                self.slotmap = [{"pos": ch.get("pos"), "slot": ch.get("slot"), "card": ch.get("card"),
                                 "bus": ch["bus"], "speed": ch.get("speed"), "width": ch.get("width"),
                                 # The ceiling this chain could run at, so the line can say "Gen4 of Gen5".
                                 # Not `_num(...)`: that helper answers "is this a number" (a bool), and using it
                                 # here put `True` in the field the page prints as a speed.
                                 "max_speed": max([(d.get("max_speed") or 0) for d in ch["devices"]]) or None,
                                 # The generation names, and the one flag the page colours on: the chassis line
                                 # used to print "32.0 GT/s x16 0 corr" per slot, which is four near-identical
                                 # strings a reader has to decode every tick. It prints Gen5 now, and says more
                                 # only when `short` is true -- same rule as the card's badge (see .gpu-link).
                                 "gen": pci_gen(ch.get("speed")), "max_gen": pci_gen(max(
                                     [(d.get("max_speed") or 0) for d in ch["devices"]]) or None),
                                 "short": bool(ch.get("degraded")), "parked": bool(ch.get("parked")),
                                 "chain": [d["bdf"] for d in ch["devices"]],
                                 "slot_at": ch.get("slot_at"),
                                 "corr": sum((d.get("cor") or 0) for d in ch["devices"]),
                                 "uncorr": sum((d.get("nonfatal") or 0) + (d.get("fatal") or 0)
                                               for d in ch["devices"])}
                                for ch in chains]
                new_events = []
                deltas, self.aer_last = aer_deltas(chains, self.aer_last, self.aer_named, new_events,
                                                   time.time(), self.aer_quiet, self.aer_recent,
                                                   watch=self.aer_watch)
                for e in reversed(new_events):
                    self.pcie_events.appendleft(e)
                self.pcie = chains
                self.pciehist.append({"at": time.time(), "chains": deltas})
            time.sleep(max(1.0, self.cfg["poll"]))

    # ---- the API the pages read -------------------------------------------------------------------
    def api(self, path):
        if path == "/api/status":
            with self.lock:
                # the fingerprint of the assets on disk RIGHT NOW, so the page can compare it against the stamp it
                # was loaded with. A fact about this serve's own files, read here rather than in the poll loop:
                # it stays true when the engine is unreachable, and the page can then still say "reload me".
                return dict(self.status, requests_kept=self.kept(), assets={"fingerprint": assets_fingerprint()})
        if path == "/api/requests":
            return {"requests": self.rows(),
                    "kept": self.cfg["keep"], "mode": self.cfg["mode"],
                    "source": "engine" if self.eng is not None else "relay"}
        if path == "/api/host":
            return self.host
        if path == "/api/sidecars":
            # The row the page calls "the CPU serves sharing the port". Measured on this box before this branch
            # existed: a Monitor on the webui port polled /api/sidecars and /api/gate three times and took SIX 404s,
            # so the band stayed hidden on the one machine where embed, rerank and the door are all running. One
            # authority for the read (serve/lib/fleet.py, which the door uses too), cached behind a TTL so N tabs do
            # not buy N watcher fan-outs.
            if not FLEET_SPEC:
                return None
            body = FLEET_CACHE.get(lambda: FLEET.fetch_states_sync(FLEET_SPEC))
            return json.loads(body.decode("utf-8", "replace")) if body else None
        if path == "/api/gate":
            if not GATE_URL:
                return None
            body = GATE_CACHE.get(lambda: FLEET.mirror_url(GATE_URL))
            if body is None:
                return None                                      # no door answering: the strip hides, it does not guess
            return json.loads(body.decode("utf-8", "replace"))
        if path == "/api/notify":
            # The masked channel, the last send attempt, and the token the About page's form must echo. The token is
            # handed to any client that can load the page on purpose (see H.notify_write for what it does and does
            # not guard).
            return notify_view(self.cfg.get("notify") or NOTIFY_DEFAULT,
                               self.cfg.get("notify_last") or NOTIFY_LAST_DEFAULT, token=self.notify_token)
        return None


# -------------------------------------------------------------------------------------- proxy mode
class H(BaseHTTPRequestHandler):
    hub = None
    protocol_version = "HTTP/1.1"
    server_version = "r9700-webui/1"

    def log_message(self, fmt, *args):
        if self.hub.cfg["verbose"]:
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers
    def json(self, code, obj):
        body = json.dumps(obj).encode()
        # Compressed when the client asked for it. Measured on this box 2026-12-08: /api/status is 284 KiB of which
        # 79.7% is trend rings (pcie_history 82, gpus_history 75, history_slow 67) that gain at most one point per
        # poll -- and the Monitor re-fetches all of it every second against a 4 s client deadline. gzip -6 takes the
        # same payload to 35 KiB (88% smaller) because those field names repeat thousands of times, which is what
        # was pushing a page load past its own timeout on anything slower than loopback.
        #
        # Only above MIN_GZIP: below it the header costs more than it saves, and a 401/404 body stays uncompressed
        # so an error stays readable in a proxy log. Vary is required -- this response now depends on a request
        # header, and a shared cache that stored one version would serve it to a client that cannot decode it.
        enc = (self.headers.get("Accept-Encoding") or "").lower()
        if len(body) >= MIN_GZIP and "gzip" in enc and "identity" not in enc.replace("gzip", ""):
            import gzip
            body = gzip.compress(body, 6)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def page(self, name):
        p = WEB / name
        ctype = KIND.get(p.suffix)
        if ctype is None or not p.is_file():
            return self.json(404, {"error": {"message": f"{name} not found"}})
        asked_v = (urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("v") or [""])[0]
        body, etag, cache = asset_response(p, asked_v)
        if (self.headers.get("If-None-Match") or "").strip() == etag:
            # 304, not a re-send: the browser already holds monitor.js (139 KB) and about.js (40 KB), and a page
            # load that refetches all of them because nothing was ever validated is the cost being paid here.
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def want_key(self):
        """Our own key (--key) guards the API and the relay, not the pages: the HTML has no secrets
        in it, and an open relay to a keyed upstream is the thing worth stopping."""
        if not self.hub.cfg["key"]:
            return True
        got = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        # compare_digest, not ==: a plain == returns at the first differing byte, which across
        # attempts is a per-byte oracle on the key. encode() because compare_digest wants equal
        # types and a header can carry bytes the key does not.
        if got and hmac.compare_digest(got.encode("utf-8", "surrogateescape"),
                                       self.hub.cfg["key"].encode("utf-8", "surrogateescape")):
            return True
        self.json(401, {"error": {"message": "this monitor needs its API key", "type": "auth"}})
        return False

    def read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            while True:
                size = int(self.rfile.readline().split(b";")[0] or b"0", 16)
                if size == 0:
                    self.rfile.readline()
                    break
                raw += self.rfile.read(size)
                self.rfile.readline()
        return raw

    # -- the LoRA upload: the one place a body arrives as FILES, and the de-duplicated store behind it
    def lora_write(self, path):
        """POST /api/lora/upload | /api/lora/unload.

        Why the endpoint exists at all rather than an operator scp-ing a directory: the path vLLM wants is on THIS
        box, and the adapter is produced on another one (notes/lora-injection.md §1: the training box, the dev
        Mac). Someone with the door's key and no ssh account can therefore deliver an adapter, which is the whole
        delivery problem -- and the door already groups this path KEYED (serve/gateway.py's auth_group: a path it
        does not know is keyed, so a new route is protected by being unknown rather than by a new rule).

        Why the check runs here and not only in tools/lora_check.py: the same adapter, the same rules, and the
        answer arrives with the upload. An invalid one is STORED but NOT LOADED -- see serve/lib/lora-store.py for
        why a failed check is kept rather than discarded.

        Status: 200 stored and (asked-for) loaded, 422 stored and the check failed, 502 stored, valid, and the
        engine did not load it, 413 over the cap, 400 the name or the parts. The split is the point: an upload
        that reached the disk and not the model must not answer like one that reached both.
        """
        if not self.want_key():
            return
        if LORA_STORE is None:
            return self.json(500, {"error": {"message": "serve/lib/lora-store.py did not load; the upload cannot "
                                                        "run its rules", "type": "server"}})
        c = lora_cfg(self.hub.cfg["upstream"])
        raw = self.read_body()
        declared = int(self.headers.get("Content-Length") or 0)
        if declared and declared > c["max_bytes"]:
            return self.json(413, {"error": {"message": f"{declared} bytes is over the "
                                                         f"{c['max_bytes'] // 1048576} MiB cap (LORA_MAX_MB)"}})
        try:
            fields, parts = PERCEPT_API.parse_multipart(self.headers.get("Content-Type") or "", raw)
        except Exception as e:                                            # noqa: BLE001 -- ApiError or the MIME parser
            code = getattr(e, "status", 400)
            return self.json(code, {"error": {"message": str(e), "type": getattr(e, "typ", "invalid_request_error"),
                                              "param": getattr(e, "param", None)}})

        name = (fields.get("name") or "").strip()
        if path.endswith("/unload"):
            bad = LORA_STORE.bad_name(name)
            if bad:
                return self.json(400, {"error": {"message": bad}})
            rep = LORA_STORE.engine_unload(c["engine"], name, timeout=c["timeout"])
            pruned, disk = [], False
            if (fields.get("disk") or "").strip() in ("1", "true", "yes"):
                link = c["root"] / name
                if link.is_symlink():
                    link.unlink()
                    disk = True
                pruned = LORA_STORE.prune(c["root"])
            return self.json(200, {"name": name, "engine": rep["code"], "engine_body": rep["body"][:400],
                                   "disk": disk, "pruned": pruned})

        bad = LORA_STORE.bad_name(name)
        if bad:
            return self.json(400, {"error": {"message": bad}})
        if not parts:
            return self.json(400, {"error": {"message": "no file= part; send the adapter as one .zip/.tar.gz, or as "
                                                         "adapter_config.json and adapter_model.safetensors in two "
                                                         "parts. curl -F name=course -F file=@course.zip"}})
        files, notes = {}, []
        try:
            if len(parts) == 1:
                fn, data = next(iter(parts.values()))
                files, note = LORA_STORE.unpack(fn, data, c["max_bytes"])
                if note:
                    notes.append(note)
            else:
                for fn, data in parts.values():
                    files[Path(fn).name] = data
                total = sum(len(v) for v in files.values())
                if total > c["max_bytes"]:
                    return self.json(413, {"error": {"message": f"{total} bytes is over the "
                                                                 f"{c['max_bytes'] // 1048576} MiB cap (LORA_MAX_MB)"}})
        except (ValueError, zipfile.Error, tarfile.Error) as e:
            return self.json(400, {"error": {"message": f"{type(e).__name__}: {e}"}})

        load = (fields.get("load") or "1").strip().lower() not in ("0", "false", "no")
        row = LORA_STORE.put(c["root"], name, files, leaves=c["leaves"], max_rank=c["max_rank"], pack=c["pack"],
                             engine=c["engine"], load=load, timeout=c["timeout"], ledger=c["ledger"],
                             note="; ".join(notes) or "")
        code = 200 if (row["valid"] and (row["loaded"] or not load)) else (422 if not row["valid"] else 502)
        return self.json(code, {"name": name, "sha256": row["sha256"], "bytes": row["bytes"],
                                "files": row["files"], "published": row["published"], "deduped": row["deduped"], "shared": row["shared"],
                                "replaced": row["replaced"], "pruned": row["pruned"], "valid": row["valid"],
                                "checks": row["checks"], "loaded": row["loaded"], "engine": row["engine"],
                                "engine_body": row["engine_body"], "why": row["why"],
                                "ledger": str(c["ledger"])})

    # -- routing
    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        if path in ("/", "/monitor", "/about"):
            return self.page("about.html" if path == "/about" else "monitor.html")
        if path.startswith("/web/"):
            p = web_asset(WEB, urllib.parse.unquote(path[5:]))
            if p is None:
                return self.json(404, {"error": {"message": f"{path[5:]} not found"}})
            return self.page(str(p.relative_to(WEB.resolve())))   # the validated RELATIVE path, not p.name:
                                                                  # the fonts live in serve/web/fonts/
        if path == "/favicon.svg":
            return self.page("favicon.svg")
        if path.startswith("/api/"):
            if not self.want_key():
                return
            if path == "/api/lora":
                return self.json(200, lora_listing())
            r = q.get("id", [None])[0]
            if path == "/api/requests" and r:
                d = self.hub.record_detail(r)
                return self.json(404 if not d else 200, d or {"error": {"message": r + " not kept"}})
            out = self.hub.api(path)
            return self.json(404 if out is None else 200, out if out is not None
                             else {"error": {"message": path + " not an endpoint"}})
        if path == "/healthz":
            with self.hub.lock:
                st = self.hub.status
            return self.json(200, {"ok": True, "upstream_reachable": st.get("reachable"),
                                   "mode": self.hub.cfg["mode"], "records": len(self.hub.rec.items)})
        return self.forward("GET")

    def do_HEAD(self):
        """Static routes answer HEAD (same headers, no body), because "is this asset fresh?" is a question an
        operator reaches for with `curl -I`, and a 501 there answers nothing. Everything else is relayed."""
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/monitor", "/about") or path.startswith("/web/") or path == "/favicon.svg":
            return self.do_GET()
        return self.forward("HEAD")

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/notify":
            return self.notify_write()          # our own endpoint, never relayed to the serve
        if path == "/api/lora/upload" or path == "/api/lora/unload":
            return self.lora_write(path)        # ditto: the one place a body arrives as FILES, not tokens
        return self.forward("POST")

    def do_DELETE(self):
        return self.forward("DELETE")

    def do_PUT(self):
        return self.forward("PUT")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- the alert channel (About page's form): save, clear, or send a test
    def notify_write(self):
        """Write the alert channel from the page, and answer whether it WORKS.

        Why an endpoint at all, instead of a file an operator edits: the webhook is a bearer credential for a group,
        and the person setting it needs to know that the robot will take the message. A DingTalk robot answers a
        wrong keyword or a dead token with HTTP 200 and a JSON errcode, so "configured" and "working" are different
        facts and only a send can tell them apart. The send result -- and the errcode -- is recorded in
        notify-last.json so the answer survives the page that asked.

        What the token guards, stated plainly: it is NOT authentication (anyone who can load this page can read it
        from GET /api/notify). It stops a POST from a page that is not this one: another site in the same browser
        can fire the request but cannot read the token to echo it back. On a monitor started with --key, every
        /api/* here needs the key on top, including this one. What is never echoed back is the webhook: the response
        carries the masked channel, so a saved credential cannot be read out of this endpoint by anything that can
        GET it.
        """
        if NOTIFY is None:
            return self.json(503, {"error": {"message": NOTIFY_ERROR or "no notifier"}})
        try:
            body = json.loads(self.read_body() or b"{}")
        except ValueError:
            return self.json(400, {"error": {"message": "the body must be JSON"}})
        if not isinstance(body, dict):
            return self.json(400, {"error": {"message": "the body must be a JSON object"}})
        want = self.hub.notify_token.encode()
        got = str(body.get("token") or "").encode("utf-8", "replace")
        if not hmac.compare_digest(got, want):
            return self.json(403, {"error": {"message": "missing or wrong write token -- GET /api/notify hands it "
                                                        "to the page that shows the form"}})
        cfgp = self.hub.cfg.get("notify") or NOTIFY_DEFAULT
        lastp = self.hub.cfg.get("notify_last") or NOTIFY_LAST_DEFAULT
        if body.get("clear"):
            try:
                os.unlink(cfgp)
                return self.json(200, {"ok": True, "cleared": True, "at": int(time.time())})
            except OSError as exc:
                return self.json(500, {"error": {"message": f"could not clear {cfgp}: {exc}"}})

        def clip(v, cap=24):
            """@-lists, trimmed and capped: the robot accepts a list, a form field accepts anything, and a 400 is
            cheaper than a robot that ignores a malformed one."""
            if isinstance(v, str):
                v = [x for x in re.split(r"[ ,;]+", v)]
            return [str(x).strip() for x in (v or []) if str(x).strip()][:cap]

        # The form is write-only: this page never shows a saved webhook back, so an EMPTY webhook field means "the
        # one already on the box". That is what makes re-checking a channel possible -- finding out your keyword is
        # wrong should not require pasting the secret out of a chat window again.
        posted = str(body.get("webhook") or "").strip()
        stored, serr = NOTIFY.load(cfgp)
        if serr:
            return self.json(500, {"error": {"message": serr}})
        if not posted:
            if stored is None:
                return self.json(400, {"error": {"message": "no webhook to test: paste the robot's webhook (this "
                                                            "page never shows a saved one back)"}})
            cfg = dict(stored)
        else:
            ok, why = NOTIFY.validate(posted)
            if not ok:
                return self.json(400, {"error": {"message": why}})
            cfg = {"webhook": posted}
        cfg.setdefault("keyword", NOTIFY.KEYWORD)
        cfg["keyword"] = str(body.get("keyword") or "").strip() or cfg["keyword"]
        for k, field in (("at_users", "at_users"), ("at_mobiles", "at_mobiles")):
            if body.get(field) is not None:
                cfg[k] = clip(body.get(field))
            else:
                cfg.setdefault(k, [])
        cfg["is_at_all"] = bool(body.get("is_at_all")) if body.get("is_at_all") is not None \
            else bool(cfg.get("is_at_all"))
        cfg["updated_at"] = int(time.time())
        cfg["updated_by"] = self.address_string()
        mode = NOTIFY.save(cfgp, cfg)
        sent = None
        if body.get("test"):
            with self.hub.lock:
                alert = self.hub.alert
            sent = NOTIFY.post(cfg, alert or {"what": "channel check -- no alert is standing",
                                              "do": "nothing: the question was whether the message arrives"},
                               test=True)
            NOTIFY.remember(lastp, sent, NOTIFY.mask(cfg))
        return self.json(200, {"ok": True, "saved": str(cfgp), "mode": oct(mode),
                               "channel": NOTIFY.mask(cfg), "sent": sent})

    # -- the relay. Non-event-stream responses are read whole (so Content-Length is honest); SSE is
    # pumped chunk-for-chunk with our own framing, and the counters are lifted off the deltas as
    # they pass without holding the bytes back.
    def forward(self, method):
        if not self.want_key():
            return
        u = urllib.parse.urlsplit(self.path)
        target = u.path + ("?" + u.query if u.query else "")
        raw = self.read_body() if method in ("POST", "PUT") else b""
        api = target.startswith("/v1/") or target.startswith("/v1beta")
        want = api and self.hub.cfg["mode"] == "proxy" and method == "POST"
        rec = None
        if want:
            try:
                parsed = json.loads(raw or b"{}")
            except ValueError:
                parsed = {}
            rec = self.hub.rec.start(target, str(parsed.get("model") or ""), raw.decode("utf-8", "replace"),
                                     bool(parsed.get("stream")))
        up = urllib.parse.urlsplit(self.hub.cfg["upstream"])
        conn = (http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection)(
            up.hostname, up.port or (443 if up.scheme == "https" else 80), timeout=self.hub.cfg["timeout"])
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if self.hub.cfg["key"] and not hdrs.get("Authorization"):
            hdrs["Authorization"] = f"Bearer {self.hub.cfg['key']}"
        try:
            conn.request(method, target, body=raw or None, headers=hdrs)
            res = conn.getresponse()
        except Exception as e:
            if rec:
                self.hub.rec.finish(rec, "error", error=f"upstream unreachable: {e}")
            return self.json(502, {"error": {"message": f"upstream {self.hub.cfg['upstream']} unreachable: {e}"}})
        ctype = res.getheader("Content-Type", "")
        streaming = "text/event-stream" in ctype
        self.send_response(res.status)
        for k, v in res.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if streaming:
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            self._pump(res, rec, streaming=True)
        else:
            body = res.read()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if rec:
                self._absorb(rec, body)
        if rec:
            self.hub.rec.finish(rec, "completed" if res.status < 400 else "error", status=res.status,
                                error=None if res.status < 400 else (rec.get("error") or {}).get("message"))

    def _pump(self, res, rec, streaming):
        buf = b""
        try:
            while True:
                # read1, not read: read(n) on a body with no Content-Length blocks until n bytes or EOF,
                # which for a slow SSE stream would deliver the first delta when the generation ends --
                # the one thing a monitor in the path must not do (bench/webui_ab.py caught it).
                chunk = res.read1(65536) if hasattr(res, "read1") else res.read(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                if rec:
                    self.hub.rec.note_resp(rec, chunk)
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        self._sse(rec, line.decode("utf-8", "replace").strip())
        except (BrokenPipeError, ConnectionResetError):
            if rec:
                return self.hub.rec.finish(rec, "disconnected", status=rec["http_status"],
                                           error="the client hung up")
        except Exception as e:
            if rec:
                return self.hub.rec.finish(rec, "error", error=str(e))
        if rec:
            self.hub.rec.finish(rec, rec["state"] if rec["state"] in ("queued",) else "completed",
                                status=rec["http_status"])

    def _sse(self, rec, line):
        """One SSE line of a vLLM stream: keep the first-token stamp, the text, the reasoning text
        and (when the client asked for it) the final usage block."""
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if payload in ("", "[DONE]"):
            return
        try:
            obj = json.loads(payload)
        except ValueError:
            return
        if obj.get("id") and not rec["id"]:
            rec["id"] = obj["id"]
        if obj.get("usage"):
            u = obj["usage"]
            rec["usage"] = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
        for ch in obj.get("choices", []):
            if rec["first_token_s"] is None and (ch.get("text") or (ch.get("delta") or {})):
                rec["first_token_s"] = time.time() - rec["started_at"]
                rec["state"] = "generating"
            txt = ch.get("text")
            d = ch.get("delta") or {}
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                self.hub.rec.note_reason(rec, rc)
            txt = txt or d.get("content")
            if txt:
                rec["tokens_est"] += 1                          # a delta per step: a floor on the tokens, see finish()
                rec["stream_chars"] += len(txt)
                self.hub.rec.note(rec, txt)
            if ch.get("finish_reason"):
                rec["finish_reason"] = ch["finish_reason"]

    def _absorb(self, rec, body):
        try:
            obj = json.loads(body.decode("utf-8", "replace"))
        except ValueError:
            self.hub.rec.note(rec, body.decode("utf-8", "replace")[:CAP])
            return
        rec["id"] = obj.get("id") or rec["id"]
        rec["usage"] = obj.get("usage") or rec["usage"]
        if rec["first_token_s"] is None:
            rec["first_token_s"] = time.time() - rec["started_at"]
        if isinstance(obj.get("error"), dict):
            rec["error"] = {"message": obj["error"].get("message", "")}
        for ch in obj.get("choices", []):
            m = ch.get("message") or {}
            self.hub.rec.note(rec, m.get("content") or ch.get("text") or "")
            self.hub.rec.note_reason(rec, m.get("reasoning_content") or "")


def build(cfg):
    """(hub, server) -- split out of main() so a test can run the whole thing against a fake upstream."""
    hub = Hub(cfg)
    for t in (threading.Thread(target=hub.poll, daemon=True),
              threading.Thread(target=hub.slow_poll, daemon=True),
              threading.Thread(target=hub.gpu_poll, daemon=True)):
        t.start()
    # A handler class PER hub. `hub` is a class attribute, so assigning it on H would hand every socket in this
    # process to the last hub built -- one port's request list, journal and key answering behind another port's
    # socket. Two monitors in one process is not a configuration anyone should be punished for running.
    class _H(H):
        pass
    _H.hub = hub
    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer.daemon_threads = True
    # Loopback by default: every URL this tool prints says 127.0.0.1, and a socket on "" answers on
    # every interface -- which would hand /api/* (the engine's config, the request records, the
    # kernel-log summary) to anyone who can route to the box. --bind 0.0.0.0 stays for the operator
    # who means that, and says so on the line it prints.
    return hub, ThreadingHTTPServer((cfg.get("bind", "127.0.0.1"), cfg["port"]), _H)


def main(argv=None):
    ap = argparse.ArgumentParser(description="the r9700 serve monitor and about pages")
    ap.add_argument("--port", type=int, default=int(os.environ.get("R9K_WEB_PORT", 8081)))
    ap.add_argument("--upstream", default=os.environ.get("R9K_WEB_UPSTREAM", "http://127.0.0.1:8080"))
    ap.add_argument("--bind", default=os.environ.get("R9K_WEB_BIND", "127.0.0.1"),
                    help="interface to listen on. Default loopback: the API carries the engine's config "
                         "and the request records. Pass 0.0.0.0 to answer on every interface on purpose.")
    ap.add_argument("--proxy", action="store_true",
                    default=os.environ.get("R9K_WEB_PROXY", "0") == "1",
                    help="relay API traffic through here, which is what fills the request list")
    ap.add_argument("--key", default=os.environ.get("R9K_WEB_KEY", ""))
    ap.add_argument("--poll", type=float, default=float(os.environ.get("R9K_WEB_POLL", 1.0)))
    ap.add_argument("--keep", type=int, default=int(os.environ.get("R9K_WEB_KEEP", 100)))
    ap.add_argument("--meta", default=os.environ.get("R9K_WEB_META", ""))
    ap.add_argument("--gpus", default=os.environ.get("R9K_WEB_GPUS", "/sys/class/drm"))
    ap.add_argument("--pci", default=os.environ.get("R9K_WEB_PCI", "/sys/bus/pci/devices"),
                    help="PCIe sysfs root for the link/AER card (empty = off). Read-only and needs no root "
                         "and no /dev/kfd, unlike the byte counters, which answer N/A on these cards.")
    ap.add_argument("--journal", default=os.environ.get("R9K_WEB_JOURNAL", ""),
                    help="append finished requests to this JSONL file and replay it at startup, so the request "
                         "list survives a restart or a hard reset of the serve (empty = memory only)")
    ap.add_argument("--journal-attach", default=os.environ.get("R9K_WEB_JOURNAL_ATTACH", ""),
                    help="read another monitor's journal READ-ONLY (no writes, no rotation): a standalone "
                         "Monitor keeps showing the dead launch's rows while its serve is down")
    ap.add_argument("--smi", default=os.environ.get("R9K_WEB_SMI", ""),
                    help="fill what the sysfs refuses from rocm-smi (empty = off; pass a command to override "
                         "the default -- opens /dev/kfd on every poll, so keep it off while measuring)")
    ap.add_argument("--version", default=os.environ.get("R9K_WEB_VERSION", ""), help="engine version to show")
    ap.add_argument("--notify", default=os.environ.get("R9K_NOTIFY", NOTIFY_DEFAULT),
                    help="where the alert channel (a webhook an operator saves from the About page) is stored; "
                         "written 0600, read by setup.py's watcher when it raises an alert")
    ap.add_argument("--notify-last", default=os.environ.get("R9K_NOTIFY_LAST", NOTIFY_LAST_DEFAULT),
                    help="where the last send attempt is recorded, so the page can answer 'does the channel work?' "
                         "from an attempt rather than from the file being present")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    cfg = {"port": a.port, "bind": a.bind, "upstream": a.upstream.rstrip("/"),
           "mode": "proxy" if a.proxy else "observe",
           "key": a.key, "poll": a.poll, "keep": a.keep, "meta": a.meta,
           "gpus": a.gpus, "pci": a.pci, "journal": a.journal, "journal_attach": a.journal_attach, "smi": (SMI_DEFAULT if a.smi == "1" else a.smi.split()) if a.smi else None,
           "timeout": 600.0, "verbose": a.verbose, "version": a.version,
           "notify": a.notify, "notify_last": a.notify_last}
    _, srv = build(cfg)
    print(f"webui: http://127.0.0.1:{cfg['port']}/monitor  bind {cfg['bind']}  upstream {cfg['upstream']}  "
          f"mode {cfg['mode']}  keep {cfg['keep']}  poll {cfg['poll']}s", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
