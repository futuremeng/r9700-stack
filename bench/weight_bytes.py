#!/usr/bin/env python3
"""Per-kernel weight bytes and bandwidth for a live Qwen4-35B-A3B serve: is the step bound by bytes or by nodes?

The 4-bit headroom A/B rests on an arithmetic claim, not a measurement: from the shipped config.json a decode
pass must stream ~3.53 GiB of weights box-wide, 79.6% of it the bf16 dense trunk (`notes/quant-headroom-research.md`).
That claim has two halves and each can be wrong in a different way -- the byte counts can be wrong because the
real TP slicing and the expert routing differ from the config, and the attribution can be wrong because a step is
not a pass, or because dense GEMMs are latency-bound rather than bandwidth-bound. This script measures both halves
in one window, against a serve that is already up:

  1. profile a few passes through vLLM's own /start_profile + /stop_profile (same plumbing as
     bench/g15_kernel_breakdown.sh, summarised the same way as profiling/torchprof-summary.py);
  2. group every GPU kernel into families this repo can name (dense linear, grouped MoE, QSA attention, GDN,
     hyper-connection, PLE gather, quant/elementwise, all-reduce, other);
  3. divide the kernel time by the number of passes inferred from the call counts of a once-per-layer kernel --
     a step is 1 target pass plus k draft passes under MTP, so reporting per pass is reporting something that
     exists whether or not acceptance is known;
  4. for each weight-reading family, report ms/pass, calls/pass, the bytes that family must read per pass from
     the config, and the GB/s that implies against the 4 x 640 GB/s the cards can move;
  5. write a JSON receipt (`WB_OUT`) and, with --compare, diff it against the other arm's receipt.

usage: weight_bytes.py [BASE=http://127.0.0.1:8180] [--depth 131072] [--conc 16] [--maxout 128]
                       [--passes 6] [--compare other.json] [--dry]

Environment:
  MODEL_DIR   the pack this serve is running (default: /v1/models' id resolved under $HOME/models). Needed for
              config.json, which is where every byte count comes from.
  MODEL       the model name to ask for (default: bench/served_model.py's lookup).
  WB_OUT      path for the JSON receipt.
  PROF_DIR    where /start_profile writes traces (default /tmp/weight_bytes_prof).
  PROFILE_STEPS  how many decode passes to profile (default 6).

--dry runs the whole byte model and the kernel-name classifier against a synthetic trace and exits: no server, no
GPU, no torch. That is the mode a laptop can run, and it is what checks the arithmetic before a window is spent.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from served_model import resolve as _resolve_model          # noqa: E402
except Exception:                                              # --dry has no server to resolve against
    def _resolve_model(base, timeout=10):
        return os.environ.get("MODEL", "default")

GIB = 2 ** 30
BYTE_FAMILIES = ("dense_linear", "moe_grouped", "qwen_head")   # the only families with a weight-bytes term
# spec sheet, not measured here: 4 x 640 GB/s. quant_preflight.py flags it as unverified.
CARDS = int(os.environ.get("WB_CARDS", 4))
CARD_GBS = float(os.environ.get("WB_CARD_GBS", 640.0))
BOX_GBS = CARDS * CARD_GBS

# ---------------------------------------------------------------------------------------- kernel families
# Ordered: first match wins. The names are the ones libr9k, aiter and rocBLAS actually emit on gfx1201, plus
# vLLM's own Triton kernels; anything unmatched is "other", which is the column to watch when a new engine
# version renames things.
FAMILIES = [
    # moe_grouped first: `r9k_moe_mxfp4a8` contains "mxfp4", and the dense pattern below claims that string,
    # so a name carrying both has to be resolved while the grouped form is still matchable.
    ("moe_grouped", r"(moe_mxfp4a8|moe_nvfp4|mxfp4_grouped|grouped_gemm|fmoe|_moe\b|moe)"),
    ("dense_linear", r"(mxfp4|gemm_fp8|fp8_gemm|wvSplitK|SplitK|linear|RocBlas|hipblaslt|Cub|Gemm)"),
    ("qsa_attn", r"(r9k_qsa|qsa|fattn|flash_attn|FlashAttention|paged_attn|attn)"),
    ("gdn", r"(gdn|gated_delta|conv1d|ssm|mamba)"),
    ("hyperconn", r"(hc_|hyper|up_mix|down_mix)"),
    ("ple_gather", r"(ple|ngram|engram|per_layer_token)"),
    ("quant", r"(quant|silu_mul|amax|e8m0|cast|convert|dequant|elementwise|vectorized)"),
    ("comm", r"(nccl|rccl|allreduce|all_reduce|CustomAllReduce|libr4d)"),
]
_FAMILIES = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in FAMILIES]


def classify(name: str) -> str:
    for fam, rx in _FAMILIES:
        if rx.search(name):
            return fam
    return "other"


# ---------------------------------------------------------------------------------------- byte model
def read_config(model_dir: str, allow_synthetic: bool = False) -> tuple[dict, str]:
    """The pack's config, or --dry on a machine with no pack -- the synthetic one tools/quant_preflight.py
    carries. Both fixes are here because both were found by tests/test_quant_ab.py: an unexpanded
    '$HOME/models/...' fails to open as a literal path, and --dry is exactly the mode that has to run somewhere
    without the pack (a laptop, before the window) so that its arithmetic can be reproduced rather than trusted.
    A synthetic config is announced on stdout: a byte model nobody can tell came from a fake is a byte model
    nobody should quote."""
    model_dir = os.path.expandvars(os.path.expanduser(model_dir))
    path = os.path.join(model_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        return cfg.get("text_config") or cfg, model_dir
    if not allow_synthetic:
        raise SystemExit(f"2: no config.json under {model_dir} (MODEL_DIR={model_dir!r}); "
                         f"set MODEL_DIR, or --dry to run the byte model from a synthetic config")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    from quant_preflight import SELFTEST
    print(f"  no pack at {model_dir}; --dry falls back to tools/quant_preflight.py's synthetic config "
          f"(H={SELFTEST['hidden_size']}, L={SELFTEST['num_hidden_layers']}, experts 256/top-8) -- "
          "figures below are the same arithmetic the pre-flight proves, not a measurement")
    return SELFTEST, model_dir


def byte_model(cfg: dict, dense_4bit: bool, expert_4bit: bool = True, head_4bit: bool = True) -> dict:
    """Bytes one forward pass must read, box-wide, per family. Derived from config, so a TP or quant change
    shows up as a diff in the receipt rather than as a mystery in the trace.

    Every term is a PARAMETER count times a dtype's bytes, never a shape times a guess: MXFP4 costs 0.53125 B
    per weight (0.5 for e2m1 plus 1/32 for the group's e8m0 scale), fp8 1, bf16 2. The dense trunk's dtype is
    per component, because it is not uniform in this checkpoint: the GDN projections and the attention
    projections are bf16, the shared expert is bf16, the router is bf16, and the hyper-connection mixers are
    the one part hc.py already runs fp8 (notes/g15-findings.md, 2026-12-07)."""
    H = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    I = cfg["moe_intermediate_size"]
    E = cfg["num_experts"]
    K = cfg["num_experts_per_tok"]
    SI = cfg.get("shared_expert_intermediate_size", I)
    V = cfg["vocab_size"]
    na = cfg.get("num_attention_heads", 16)
    hd = cfg.get("head_dim", 256)
    nkv = cfg.get("num_key_value_heads", 2)
    lkh = cfg.get("linear_num_key_heads", 16)
    lkd = cfg.get("linear_key_head_dim", 128)
    lvh = cfg.get("linear_num_value_heads", 32)
    lvd = cfg.get("linear_value_head_dim", 128)
    layer_types = cfg.get("layer_types") or []
    nfull = sum(1 for x in layer_types if x and x != "linear_attention") or max(1, L // 4)
    nlin = L - nfull

    MX4, F8, BF16 = 0.53125, 1.0, 2.0
    # in_proj for a gated-delta layer is the merged [qkv | z] the converter writes: conv'd q/k/v rows are
    # 2*key + value wide, which the checkpoint states as in_proj_qkv.weight [8192, 2048] (key 16*128 = 2048,
    # value 32*128 = 4096), plus the out projection value -> hidden.
    key = lkh * lkd
    val = lvh * lvd
    per_attn = H * na * hd + 2 * H * nkv * hd + na * hd * H
    per_gdn = H * (2 * key + val + val) + val * H
    per_shared = 3 * H * SI
    per_hc = cfg.get("hc_count", 4) * 2 * H * cfg.get("hc_lowrank", 256)
    per_router = H * E
    dense_params16 = (nfull * per_attn + nlin * per_gdn + L * per_shared + L * per_router)
    hc_params = L * per_hc
    dense = ((dense_params16 * BF16 + hc_params * (MX4 if dense_4bit else F8)) if not dense_4bit
             else (dense_params16 + hc_params) * MX4)
    experts = L * K * 3 * H * I * (MX4 if expert_4bit else F8)
    head = V * H * (MX4 if head_4bit else BF16)
    return {
        "dense_linear": dense, "moe_grouped": experts, "qwen_head": head,
        "dense_params16": dense_params16, "hc_params": hc_params,
        "per_pass_weight_bytes": dense + experts + head,
        "dense_share": dense / (dense + experts + head),
        "n_full_attn": nfull, "n_linear_attn": nlin,
        # once-per-layer kernels: the divisors used to infer how many passes a trace contains
        "calls_per_pass": {"moe_grouped": L, "dense_linear": L, "qsa_attn": nfull, "gdn": nlin, "hyperconn": L},
    }


# ---------------------------------------------------------------------------------------- trace
def latest_trace(prof_dir: str):
    cands = sorted(glob.glob(os.path.join(prof_dir, "*rank0*.json"))) or sorted(
        glob.glob(os.path.join(prof_dir, "*.json")))
    return cands[-1] if cands else None


def read_trace(path: str, passes: dict) -> dict:
    with open(path) as f:
        ev = json.load(f).get("traceEvents", [])
    t = collections.Counter()
    n = collections.Counter()
    for e in ev:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e:
            fam = classify(re.sub(r"\(.*", "", e["name"]))
            t[fam] += e["dur"] / 1e3          # us -> ms
            n[fam] += 1
    # a step is 1 target pass + k draft passes; a pass is what the per-layer kernels divide evenly into
    inferred = {}
    for fam, div in passes.items():
        if n.get(fam):
            inferred[fam] = n[fam] / div
    return {"kernels_ms": dict(t), "calls": dict(n), "passes_inferred": inferred}


# ---------------------------------------------------------------------------------------- driving the serve
def post(base: str, path: str, body: dict, timeout: int = 600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try:
        return json.loads(raw) if raw.strip() else {}
    except ValueError:
        return {}                       # a serve that answers 200 with no body is answering


def filler(tokens: int, seed: int) -> str:
    """Unique filler per worker, so no rank's prefix cache can answer for it."""
    words = ("stone water sky field iron glass root dust fog salt pine coal clay reed moss flint ember harbor "
             "ladder window curtain anchor orchard valley bridge lantern counter harvest winter meadow").split()
    rnd = __import__("random").Random(seed)
    return " ".join("{} {} {}".format(*rnd.sample(words, 3)) for _ in range(int(tokens * 0.75))) + "\n"


def medians(results) -> float | None:
    """Steady-state inter-token spacing in seconds, from a list of per-request arrival-time lists.

    It is a consecutive difference of arrival times within one request, first and last interval dropped: what
    this wants is the decode cadence, not a prefill landing or a stream teardown. tests/test_weight_bytes.py
    pins the sign -- the first cut zipped the slices backwards and reported -6 ms.
    """
    spacing = []
    for ts, _ in results:
        if len(ts) > 8:
            ts = sorted(ts)
            spacing += [y - x for x, y in zip(ts[1:-1], ts[2:])]
    spacing.sort()
    return spacing[len(spacing) // 2] if spacing else None


def run(base: str, model: str, prompt: str, maxout: int, conc: int):
    """Send `conc` streaming requests, return wall-clock and the median per-token spacing of the first."""
    t0 = time.time()
    results = []

    def one(i):
        body = {"model": model, "prompt": prompt + f"[w{i}]", "temperature": 0, "max_tokens": maxout,
                "stream": True, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        ts, usage = [], {}
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                chunk = line[6:].strip()
                if chunk == b"[DONE]":
                    break
                d = json.loads(chunk)
                if d.get("usage"):
                    usage = d["usage"]
                ch = (d.get("choices") or [{}])[0]
                if ch.get("text"):
                    ts.append(time.time())
        return ts, usage

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(one, range(conc)))
    wall = time.time() - t0
    med = medians(results)
    toks = sum(len(ts) for ts, _ in results)
    return {"wall_s": wall, "tokens": toks, "tok_s": toks / wall if wall else 0.0,
            "median_itl_ms": med * 1e3 if med else None}


# ---------------------------------------------------------------------------------------- report
def report(model_bytes: dict, trace: dict, drv: dict, receipt_path: str | None, compare: str | None):
    passes = trace["passes_inferred"]
    if not passes:
        print("no per-layer kernel counted in the trace -- cannot infer passes; is the family table stale?")
        return 3
    vals = list(passes.values())
    med = sorted(vals)[len(vals) // 2]
    spread = (max(vals) - min(vals)) / med if med else 9.9
    print(f"passes inferred: " + ", ".join(f"{k}={v:.2f}" for k, v in sorted(passes.items())))
    if spread > 0.05:
        print(f"  WARNING spread {spread:.1%} -- the per-pass divisor model and the trace disagree; "
              f"treat per-pass numbers as +- that much")
    itl = drv.get('median_itl_ms')
    print(f"\nusing {med:.2f} passes; drive {drv['tok_s']:.1f} tok/s aggregate, "
          + (f"median ITL {itl:.2f} ms" if itl else "no ITL (single token?)"))
    print(f"\n{'family':14s} {'ms/pass':>9s} {'calls/pass':>11s} {'GiB/pass':>9s} {'GB/s':>9s} {'%box':>6s}")
    rows = {}
    # only these three families carry weight bytes; the rest of model_bytes is metadata and the trace's
    # "other"/quant/comm families have no weight term at all
    for fam in sorted(set(list(trace["kernels_ms"]) + list(BYTE_FAMILIES))):
        ms = trace["kernels_ms"].get(fam, 0.0) / med
        calls = trace["calls"].get(fam, 0) / med
        byt = model_bytes.get(fam, 0)
        gbs = (byt / 2**30) / (ms / 1e3) if ms > 0 and byt else 0.0
        rows[fam] = {"ms_per_pass": round(ms, 3), "calls_per_pass": round(calls, 1),
                     "gib_per_pass": round(byt / GIB, 3), "gb_per_s": round(gbs, 1),
                     "pct_of_box": round(100 * gbs / BOX_GBS, 1) if gbs else 0.0}
        if byt and not ms:
            flag = "   (its kernel lands in dense_linear; see the total below)"
        elif byt:
            flag = ""
        else:
            flag = "   (no weight bytes: quant/comm/glue)"
        print(f"{fam:14s} {ms:9.3f} {calls:11.1f} {byt / GIB:9.3f} {gbs:9.1f} {100 * gbs / BOX_GBS:6.1f}{flag}")

    pw = model_bytes["per_pass_weight_bytes"]
    total_ms = sum(trace["kernels_ms"].values()) / med
    busy = pw / (total_ms / 1e3) / 1e9 if total_ms else 0
    dense_gbs = rows.get("dense_linear", {}).get("gb_per_s", 0)
    print(f"\nweight bytes per pass      {pw / GIB:.3f} GiB  (dense {model_bytes['dense_share']:.1%} of it)")
    print(f"GPU busy per pass          {total_ms:.3f} ms")
    print(f"aggregate weight bandwidth {busy:.0f} GB/s = {100 * busy / 1e3 / BOX_GBS:.1f}% of {BOX_GBS:.0f} GB/s")
    print(f"dense linear alone         {dense_gbs:.0f} GB/s = {100 * dense_gbs / 1e3 / BOX_GBS:.1f}% of the box")
    verdict = ("bandwidth-bound: bytes explain the step" if busy / 1e3 / BOX_GBS > 0.7 else
               "NOT bandwidth-bound: the step is dispatch/node-bound (notes/g15-findings.md)")
    print(f"verdict                    {verdict}")

    receipt = {"ts": time.time(), "model": model_bytes, "drive": drv, "trace": trace, "rows": rows,
               "weight_gib_per_pass": round(pw / GIB, 3), "aggregate_gbs": round(busy, 1),
               "dense_4bit": bool(model_bytes.get("_dense_4bit"))}
    if compare and os.path.exists(compare):
        prev = json.load(open(compare))
        print(f"\n--- vs {compare} ---")
        print(f"{'family':14s} {'ms/pass before':>15s} {'after':>9s} {'delta':>9s}")
        for fam in sorted(set(list(rows) + list(prev.get("rows", {})))):
            a = prev.get("rows", {}).get(fam, {}).get("ms_per_pass", 0.0)
            b = rows.get(fam, {}).get("ms_per_pass", 0.0)
            if a or b:
                print(f"{fam:14s} {a:15.3f} {b:9.3f} {b - a:+9.3f}")
        print(f"weight GiB/pass {prev.get('weight_gib_per_pass')} -> {receipt['weight_gib_per_pass']}")
    if receipt_path:
        with open(receipt_path, "w") as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
        print(f"\nreceipt: {receipt_path}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", nargs="?", default=os.environ.get("BASE", "http://127.0.0.1:8180"))
    ap.add_argument("--depth", type=int, default=131072)
    ap.add_argument("--conc", type=int, default=int(os.environ.get("WB_CONC", 1)))
    ap.add_argument("--maxout", type=int, default=int(os.environ.get("MAXOUT", 128)))
    ap.add_argument("--passes", type=int, default=int(os.environ.get("PROFILE_STEPS", 6)))
    ap.add_argument("--compare", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    base = a.base.rstrip("/")

    model_dir = os.environ.get("MODEL_DIR") or os.path.join("$HOME", "models", "Qwen4-35B-A3B-FP8-MXFP4")
    cfg, model_dir = read_config(model_dir, allow_synthetic=a.dry)
    dense_4bit = os.environ.get("R9K_DENSE_MXFP4", "") not in ("", "0")
    bm = byte_model(cfg, dense_4bit)
    bm["_dense_4bit"] = dense_4bit

    if a.dry:
        print(f"--dry: no server, no GPU. Byte model from {model_dir}/config.json, dense_4bit={dense_4bit}")
        for k, v in bm.items():
            print(f"  {k:26s} {v if not isinstance(v, float) else round(v, 4)}")
        # The units a note quotes, printed next to the raw bytes. A receipt that only carries 3657072640.0 makes
        # every reader re-derive the division, and a reader who derives it differently quotes a different number.
        gib = 1024 ** 3
        print(f"  {'per_pass_weight_bytes_GiB':26s} {bm['per_pass_weight_bytes'] / gib:.3f}")
        print(f"  {'dense_share_pct':26s} {bm['dense_share'] * 100:.1f}")
        print(f"  {'moe_grouped_GiB':26s} {bm['moe_grouped'] / gib:.3f}   "
              f"{'qwen_head_GiB':26s} {bm['qwen_head'] / gib:.3f}")
        sample = ["r9k_moe_mxfp4a8", "r9k_gemm_fp8_splitk", "r9k_qsa_attn_f8", "r9k_gdn_conv",
                  "r9k_hc_up_mix", "r9k_ple_gather", "r9k_silu_mul_quant_fp8", "CustomAllReduce_libr4d",
                  "EmulationMxfp4LinearKernel", "void at::vectorized_elementwise_kernel"]
        for s in sample:
            print(f"  {classify(s):14s} <- {s}")
        return 0

    prof = os.environ.get("PROF_DIR", "/tmp/weight_bytes_prof")
    os.makedirs(prof, exist_ok=True)
    for stale in glob.glob(os.path.join(prof, "*.json")):         # latest_trace must not be last week's run
        os.remove(stale)
    model = _resolve_model(base)
    profiled = True
    try:
        post(base, "/start_profile", {"output_dir": prof})
    except (urllib.error.URLError, OSError) as e:
        profiled = False
        print(f"WARNING: no /start_profile ({type(e).__name__}: {e}). The drive still measures tok/s and ITL, "
              f"but there will be no per-kernel split -- set VLLM_TORCH_PROFILER_DIR and relaunch for one.")
    # the profile has to bracket the decode: start before the request, stop after it
    drv = run(base, model, filler(a.depth, 20261207 + a.conc), a.maxout, a.conc)
    print(f"drive: {drv['tok_s']:.1f} tok/s aggregate over {drv['tokens']} tokens, "
          f"median ITL {drv['median_itl_ms']} ms")
    if profiled:
        try:
            post(base, "/stop_profile", {}, timeout=300)
        except (urllib.error.URLError, OSError) as e:
            print(f"WARNING: /stop_profile failed ({e}); the trace may be partial")
        time.sleep(3)
    path = latest_trace(prof)
    trace = read_trace(path, bm["calls_per_pass"]) if path else {"kernels_ms": {}, "calls": {},
                                                                 "passes_inferred": {}}
    if path:
        print(f"trace: {path}")
    if not trace["passes_inferred"]:
        print(f"no usable trace under {prof}; the table below is config arithmetic, not measurement")
    return report(bm, trace, drv, os.environ.get("WB_OUT", ""), a.compare)


if __name__ == "__main__":
    sys.exit(main())