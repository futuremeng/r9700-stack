#!/usr/bin/env python3
"""Pre-flight for the 4-bit headroom A/B: what the box must already be true before the GPUs are taken.

The point is to spend no GPU time on a boot that was going to fail anyway. This reads the checkpoint's own
config.json, the convert-cache directory, free /dev/shm and available RAM, and the environment each arm is
about to launch with -- and it refuses the arms whose premise does not hold. Nothing here touches a GPU, so it
runs from a laptop-sized shell while production keeps serving.

usage: quant_preflight.py --model DIR [--arms a,b,c] [--json]
       quant_preflight.py --selftest          # the five gates against a synthetic pack: no disk to speak of,
                                              # no torch, no GPU -- this is what runs from a laptop

Env, beyond the arms' own knobs:
  INSTANCES=N   how many engines the box must hold side by side (per-card replicas, not DP replicas of one engine).
                Gate 3 charges N pinned PLE tables against MemAvailable, which is the question "run four independent
                instances instead of one TP4 serve" actually turns on. Default 1, i.e. today's shape.

Arms (see notes/quant-headroom-research.md for what each one is for):
  dense      R9K_DENSE_MXFP4=1        bf16 dense trunk to 4 bit   (needs: weights present, cache writable)
  base       (no dense flag)          the production arm to compare against
  gsm8k      base + dense, MODE=answers + GSM8K-200   quality gate for either arm

Exit codes: 0 ready, 3 the request contradicts itself, 4 the box cannot hold it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r9700_vllm.utils.plebudget import GIB, dp_host_plan, ple_table_bytes       # noqa: E402


def tp_of():
    """The TP degree gate 4 checks and gate 3 needs, read once so the two cannot disagree."""
    return int(os.environ.get("TP", os.environ.get("TENSOR_PARALLEL_SIZE", "4")))


def host_ram_holds(avail: int, table: int, n: int) -> bool:
    """Whether `avail` bytes of host RAM hold `n` pinned copies of a `table`-byte PLE table.

    A function rather than an inline comparison for one reason: the interesting case is a box whose MemAvailable sits
    BETWEEN one table and n of them, and no single box visits that case twice. Measured on this box (15.9 GiB free,
    table 19.07): INSTANCES=1 and INSTANCES=4 both read BAD, so a check comparing the gate's verdict against the
    arithmetic could not tell `avail > n * table` from `avail > table` -- putting the multiplication back in the gate
    left every test green until this rule had a boundary to stand on. `table == 0` is a checkpoint with no n-gram
    table, which holds anything.

    `>=`, not the `>` the inline comparison used: dp_host_plan refuses on `worst > mem_avail`, so a plan that says an
    exact fit HOLDS and a gate that said it does not would contradict each other at exactly the boundary -- and the
    boundary is the only place the difference is visible. An exact fit is tight, not impossible; MemAvailable already
    excludes what is pinned.
    """
    return bool(table == 0 or avail >= table * max(1, n))


def dense_pattern():
    """The pass's selection pattern. This tool has to run without torch installed (that is the point of a
    pre-flight), so the import is best-effort and the environment is reported verbatim when it is not there."""
    try:
        from r9700_vllm import dense
        return dense.pattern()
    except ModuleNotFoundError as e:
        if getattr(e, "name", "") not in ("torch", "vllm", None):
            raise
        v = os.environ.get("R9K_DENSE_MXFP4", "")
        return "<no torch here; env verbatim: %r>" % v if v else ""

PRODUCTION = {
    "CTX": "262144", "R9K_FP8_MOE_TO_MXFP4": "1", "R9K_TARGET_LMHEAD": "mxfp4", "R9K_DRAFT_LMHEAD": "mxfp4",
    "R9K_MTP_MLP": "mxfp4", "R9K_QSA_KVF8": "1", "R9K_QSA_KVF4": "1", "R9K_HC_FP8": "r9k",
}
DENSE_PARAMS = 1.510e9          # from config.json: shared 0.126 B + attn 0.189 B + gdn 1.007 B + hc 0.168 B + router 0.021 B
HEAD_PARAMS = 0.509e9           # vocab 248320 x hidden 2048, served 4 bit already
BANDWIDTH_TBS = 2.56            # 4 x 640 GB/s, spec sheet -- verify on the box before quoting it


def read_config(model_dir):
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    t = cfg.get("text_config") or cfg
    need = ("hidden_size", "num_hidden_layers", "moe_intermediate_size", "num_experts", "num_experts_per_tok",
            "ngram_vocab_size_base", "ple_embed_dim", "split_ngram_parts")
    missing = [k for k in need if k not in t]
    if missing:
        raise SystemExit(f"3: config.json has no {missing} -- is --model the Qwen4-35B-A3B pack?")
    return t


def traffic_estimate(t):
    """What a decode step must stream, box-wide, from the shipped config. The number the A/B exists to test."""
    H, L = t["hidden_size"], t["num_hidden_layers"]
    experts4 = L * t["num_experts_per_tok"] * 3 * H * t["moe_intermediate_size"] * 0.5   # 4-bit, top-8 of 256
    dense_bf16 = DENSE_PARAMS * 2                                                        # 16 bit on disk today
    dense_4 = DENSE_PARAMS * 0.53125                                                     # e2m1 + 1/32 e8m0
    head4 = HEAD_PARAMS * 0.53125
    per_step = dense_bf16 + experts4 + head4
    return {
        "experts_4bit_per_token_GiB": round(experts4 / GIB, 3),
        "dense_bf16_per_token_GiB": round(dense_bf16 / GIB, 2),
        "dense_4bit_per_token_GiB": round(dense_4 / GIB, 2),
        "per_step_weight_bytes_GiB": round(per_step / GIB, 2),
        "dense_share_of_weight_traffic": round(dense_bf16 / per_step, 3),
        "single_stream_TBs_at_90_steps_s": round(per_step * 90 / 1e12, 3),
        "single_stream_utilisation": round(per_step * 90 / 1e12 / BANDWIDTH_TBS, 3),
        "concurrency_TBs_at_680_steps_s": round(per_step * 680 / 1e12, 3),
        "concurrency_utilisation": round(per_step * 680 / 1e12 / BANDWIDTH_TBS, 3),
        "if_dense_were_4bit_TBs_at_680_steps_s": round((dense_4 + experts4 + head4) * 680 / 1e12, 3),
    }


def check(model_dir, arms):
    out, code = {}, 0

    def note(key, ok, msg):
        nonlocal code
        out[key] = {"ok": bool(ok), "msg": msg}
        if not ok:
            code = 4

    cfg = read_config(model_dir)
    out["config"] = {k: cfg[k] for k in ("hidden_size", "num_hidden_layers", "moe_intermediate_size",
                                         "num_experts", "num_experts_per_tok", "split_ngram_parts")}
    out["traffic"] = traffic_estimate(cfg)

    # 1. the weights this pass converts are on disk, at a size that matches 40 layers of 256 experts
    shards = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
    total = sum(os.path.getsize(os.path.join(model_dir, f)) for f in shards)
    note("weights", bool(shards) and total > 14 * GIB,
         f"{len(shards)} safetensors shards, {total / GIB:.1f} GiB on disk")

    # 2. the conversion cache must be writable, or every boot pays the 4-bit conversion again
    cache = os.environ.get("R9K_CONVERT_CACHE") or os.path.expanduser(
        os.path.join(os.environ.get("VLLM_CACHE_ROOT", "~/.cache/vllm"), "r9700-convert"))
    cache = os.path.abspath(os.path.expanduser(cache))
    if os.environ.get("R9K_CONVERT_CACHE") == "0":
        note("convertcache", True, "R9K_CONVERT_CACHE=0 -- every boot re-converts (fine for a one-off A/B)")
    else:
        try:
            os.makedirs(cache, exist_ok=True)
            probe = os.path.join(cache, ".preflight")
            with open(probe, "w") as f:
                f.write("x")
            os.remove(probe)
            warm = sum(1 for _ in os.scandir(cache))
            note("convertcache", True, f"{cache} writable, {warm} entries")
        except OSError as e:
            note("convertcache", False, f"{cache} not writable: {e} -- boots will re-convert")

    # 3. host RAM for the pinned PLE table: this is the constraint that killed TP2 DP2 once already
    try:
        with open("/proc/meminfo") as f:
            mem = dict(line.split(":")[:2] for line in f)
        avail = int(mem["MemAvailable"].split()[0]) * 1024
        shm = shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 0
        table = ple_table_bytes(cfg) if cfg.get("ngram_vocab_size_base") else 0
        # 4 bit is not a quarter of fp8: MXFP4 pays 0.5 B/element for e2m1 plus 1/32 B/element for the e8m0
        # group scale, so 0.53125 B/element against fp8's 1.
        #
        # INSTANCES multiplies the table, and the arithmetic is dp_host_plan's rather than a second copy of it here:
        # N engines are modelled as N replicas with sharing OFF, because two engines do not map the same host pages
        # -- `dp_shared_memory` shares between co-located DP ranks of ONE engine, which is not this. Asked plainly:
        # on this box (93.85 GiB total, MemAvailable 15.4, table 19.07 fp8) one table fits today's engine and four
        # need 76.28, which is why "four independent instances" is a gate result and not a preference.
        n = max(1, int(os.environ.get("INSTANCES", "1") or 1))
        plan = dp_host_plan(table=table, dp=n, tp=tp_of(), dp_shared_memory=False,
                            shm_avail=shm, mem_avail=avail)
        need = table * n
        # Built as a string, not one f-string: the `if table` guard applied to a bare concatenation binds to the
        # WHOLE expression, so a checkpoint with no PLE table would have printed an empty message rather than the
        # MemAvailable half of it.
        msg = (f"MemAvailable {avail / GIB:.1f} GiB, /dev/shm free {shm / GIB:.1f} GiB, "
               f"PLE table {table / GIB:.2f} GiB fp8 -> {table * 0.53125 / GIB:.2f} GiB at MXFP4 "
               f"(saves {(table * (1 - 0.53125)) / GIB:.2f} GiB)") if table else \
              f"MemAvailable {avail / GIB:.1f} GiB, /dev/shm free {shm / GIB:.1f} GiB, no PLE table to budget"
        if table:
            msg += (f"; INSTANCES={n} needs {n} x that = {need / GIB:.2f} GiB fp8 / "
                    f"{need * 0.53125 / GIB:.2f} GiB MXFP4; headroom is {avail / table:.2f} tables")
            if n > 1:
                msg += f" [{plan['why']}]"
        note("host_ram", host_ram_holds(avail, table, n), msg)
    except OSError:
        note("host_ram", True, "no /proc/meminfo here (not the box) -- skipped")

    # 4. every dense width must survive the TP split, or the pass silently converts nothing
    tp = tp_of()
    widths = {"hidden": cfg["hidden_size"], "qkv": 3 * cfg["hidden_size"], "o": cfg["hidden_size"],
              "gdn_key": cfg.get("linear_num_key_heads", 16) * cfg.get("linear_key_head_dim", 128),
              "gdn_value": cfg.get("linear_num_value_heads", 32) * cfg.get("linear_value_head_dim", 128),
              "shared": cfg["moe_intermediate_size"]}
    bad = [f"{k}:{v}" for k, v in widths.items() if (v // tp) % 32 or (v // tp) % 16]
    note("tp_shapes", not bad, f"TP{tp}: all dense widths divide by 16/32" + (f" -- offenders {bad}" if bad else ""))

    # 5. the arm must actually ask for something
    if "dense" in arms:
        pat = os.environ.get("R9K_DENSE_MXFP4") or "<unset>"
        note("arm_dense", pat not in ("<unset>", "0", ""),
             f"R9K_DENSE_MXFP4={pat!r} -> pattern {(dense_pattern() or '<none>')!r}")
    for k, v in PRODUCTION.items():
        if k in os.environ and os.environ[k] != v:
            note("production_drift:" + k, False,
                 f"{k}={os.environ[k]!r} but the production arm is {v!r} -- the A/B would compare two changes")

    return out, code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="the model pack; not needed with --selftest")
    ap.add_argument("--arms", default="base,dense")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="run the same five checks against a synthetic pack, so the tool can be proved without a")
    a = ap.parse_args()
    if a.model is None and not a.selftest:
        ap.error("--model DIR is required unless --selftest")
    if a.selftest:
        return selftest()
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    out, code = check(a.model, arms)
    if a.json:
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        for k in sorted(out):
            if k in ("config", "traffic"):
                print(f"{k}:")
                for kk, vv in out[k].items():
                    print(f"    {kk:34s} {vv}")
            else:
                print(f"[{'ok ' if out[k]['ok'] else 'BAD'}] {k:24s} {out[k]['msg']}")
        print("\nboot order (each line is one boot; production stays up until the first is done):")
        print("  1  base   ./serve/native-flashnext.sh            -> depth_curve.py, probe32.sh, greedy_stability.py,")
        print("                                                     bench/weight_bytes.py --conc 1 and --conc 16")
        print("                                                     (WB_OUT=...json: the byte model vs measured bytes)")
        print("  2  dense  R9K_DENSE_MXFP4=1 <same launch>        -> same four, plus MODE=answers,")
        print("                                                     then weight_bytes.py --compare <base receipt>")
        print("  3  gsm8k  base + GSM8K-200                        -> the gate neither arm has yet")
    return code


SELFTEST = {
    "hidden_size": 2048, "num_hidden_layers": 40, "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
    "num_experts": 256, "num_experts_per_tok": 8, "ngram_vocab_size_base": 10_000_000, "ple_embed_dim": 2048,
    # ple_table_bytes() raises without it, and the real pack carries [2] -- the selftest config must be a
    # checkpoint the gates can actually budget for, not one that dies in arithmetic.
    "ple_layer_ids": [2],
    "split_ngram_parts": 128, "linear_num_key_heads": 16, "linear_key_head_dim": 128,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128, "vocab_size": 248320,
}


def selftest():
    """The five gates against a synthetic pack. This exists because a pre-flight nobody has run against a *bad*
    box is a pre-flight that has only ever been observed passing: a sparse 15 GiB shard costs no disk, so the
    weights gate has something real to weigh, and the traffic block must print the figures
    notes/quant-ab-window.md quotes -- 3.53 GiB a step box-wide, dense 79.6 % of it, 13.3 % of the box at one
    stream and 100.8 % at sixteen. A tool whose arithmetic cannot be reproduced from a laptop is arithmetic."""
    import tempfile
    d = tempfile.mkdtemp(prefix="r9k-preflight-")
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"model_type": "qwen4", "text_config": SELFTEST}, f)
    # sparse: 15 GiB of "weights" for no bytes on disk, which is the only way this runs anywhere
    with open(os.path.join(d, "model-00001-of-00008.safetensors"), "wb") as f:
        f.truncate(int(15 * GIB))
    print(f"selftest: synthetic Qwen4-35B-A3B config in {d} (sparse 15 GiB shard)")
    # A selftest that asks for the dense arm without asking for it in the environment can only report BAD and
    # exit 4 -- which is the honest answer for a real box and the wrong one for a test of the test. Set it here,
    # and say so: the flag is the only thing this run is allowed to invent.
    os.environ["R9K_DENSE_MXFP4"] = os.environ.get("R9K_DENSE_MXFP4") or "1"
    print(f"selftest: R9K_DENSE_MXFP4={os.environ['R9K_DENSE_MXFP4']} (set by the selftest itself; a real run "
          "carries it on the launch line)")
    out, code = check(d, ["base", "dense"])
    for k in sorted(out):
        if k in ("config", "traffic"):
            print(f"{k}:")
            for kk, vv in out[k].items():
                print(f"    {kk:34s} {vv}")
        else:
            print(f"[{'ok ' if out[k]['ok'] else 'BAD'}] {k:24s} {out[k]['msg']}")
    t = out["traffic"]
    want = {"per_step_weight_bytes_GiB": 3.53, "dense_share_of_weight_traffic": 0.796,
            "single_stream_utilisation": 0.133, "concurrency_utilisation": 1.008}
    bad = [f"{k}: got {t[k]} want {v}" for k, v in want.items() if abs(t[k] - v) > 0.01]
    print(("SELFTEST OK: 5 gates ran, traffic arithmetic reproduces the note" if not bad
           else "SELFTEST FAILED: " + "; ".join(bad)))
    return code if code else (0 if not bad else 3)


if __name__ == "__main__":
    sys.exit(main())