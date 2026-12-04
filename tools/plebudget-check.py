#!/usr/bin/env python3
"""Pre-flight: can this box hold the pinned PLE/Engram table for the launch you are about to ask for?

usage: plebudget-check.py --model DIR --dp N [--tp N] [--thp 0/1] [--dpsh 0/1] [--eadp 0/1]

Prints one line and exits quietly on success:

    0   the plan fits (or cannot be measured here -- a missing config is a WARN, not a refusal)
    3   the request contradicts itself (the wheel raises on it; nothing is gained by discovering that after the GPUs)
    4   the plan is coherent but this box cannot hold it

Reads nothing but the checkpoint's own config.json plus two numbers about the box (free /dev/shm, available RAM), so
it runs with stdlib and no engine. The arithmetic and the decision live in r9700_vllm/utils/plebudget.py, which is
what tests/test_plebudget.py exercises directly -- this file is only the box-reading wrapper.
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r9700_vllm.utils.plebudget import GIB, dp_host_plan, ple_table_bytes  # noqa: E402


def read_text_config(model_dir):
    """The fields this check needs, preferring the nested `text_config` (which is where this pack keeps them) but
    keeping the top level underneath it, so a pack that states `ple_layer_ids` outside `text_config` still answers."""
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)
    merged = {k: v for k, v in cfg.items() if k != "text_config"}
    merged.update(cfg.get("text_config") or {})
    return merged


def tri(s):
    """'' -> None (let the wheel decide), 0/1 -> False/True."""
    if s is None or s == "":
        return None
    return s not in ("0", "off", "no", "false")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dp", type=int, required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--thp", default="")
    ap.add_argument("--dpsh", default="")
    ap.add_argument("--eadp", default="")
    a = ap.parse_args()

    if a.dp <= 1:
        print(f"r9700: DP={a.dp}, so the PLE table is not replicated -- no host budget to check")
        return 0
    eadp_on = tri(a.eadp) is True
    # Ask the contradiction question FIRST: it needs no checkpoint, only the knobs. use_thp requires
    # dp_shared_memory=False (vllm/config/engram.py raises on the pair), and ENGRAM_THP=1 with DP>1 turns the
    # sharing default off -- so the combination is either deliberate (say ENGRAM_DPSH=0) or a mistake discovered
    # after the GPUs were taken.
    early = dp_host_plan(table=0, dp=a.dp, thp=tri(a.thp) is True, dp_shared_memory=tri(a.dpsh),
                         eadp=eadp_on, tp=a.tp)
    if early["refuse"]:
        print(f"r9700: REFUSING -- {early['why']}", file=sys.stderr)
        return 3
    try:
        tcfg = read_text_config(a.model)
    except (OSError, ValueError) as e:
        print(f"r9700: WARN cannot read {a.model}/config.json ({e}); skipping the PLE host-budget check")
        return 0
    if not tcfg.get("ple_layer_ids"):
        print("r9700: this checkpoint declares no ple_layer_ids -- no PLE table to budget for")
        return 0
    try:
        table = ple_table_bytes(tcfg)
    except (KeyError, TypeError, ValueError) as e:
        print(f"r9700: WARN config declares ple_layer_ids but not the table shape ({e}); "
              f"skipping the PLE host-budget check")
        return 0
    shm_avail = shutil.disk_usage("/dev/shm").free if os.path.isdir("/dev/shm") else 0
    mem_avail = 0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass

    eadp = eadp_on
    plan = dp_host_plan(table=table, dp=a.dp, thp=tri(a.thp) is True, dp_shared_memory=tri(a.dpsh),
                        eadp=eadp, tp=a.tp, shm_avail=shm_avail, mem_avail=mem_avail)
    shard = table // (a.tp * (a.dp if eadp else 1))
    print(f"r9700: PLE host budget for TP={a.tp} DP={a.dp}: {plan['why']} "
          f"(about {shard / GIB:.2f} GiB per rank{' spanning DP' if eadp else ''})")
    if plan["refuse"]:
        print("r9700: REFUSING -- " + plan["why"], file=sys.stderr)
        return 3
    if not plan["fits"]:
        print(f"r9700: REFUSING -- this box cannot hold it. FORCE=1 to launch anyway. {plan['why']}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
