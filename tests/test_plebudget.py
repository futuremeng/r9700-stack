#!/usr/bin/env python3
"""Gate: what the pinned PLE/Engram table costs in host RAM, and what DP does to it.

Run: python3 tests/test_plebudget.py        (stdlib only -- no engine, no card)

Why a gate exists for arithmetic: TP2 x DP=2 is the capacity arm gate G14 points at (notes/qwen4-35b-a3b.md), and the
one thing about it that can kill a downtime window is host RAM -- this checkpoint pins a ~19 GiB n-gram table, and DP
replicates it per replica unless the engine shares or re-shards it. Every number below is either read off a boot on
this box or from the pinned wheel's own source; the last section re-derives the shared-memory default from the wheel
when one is importable, so a future upgrade that changes the default cannot quietly make the launcher's pre-flight
wrong.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from r9700_vllm.utils.plebudget import GIB, dp_host_plan, ple_table_bytes, resolve_dp_shared_memory  # noqa: E402

fail = 0


def ck(name, cond, detail=""):
    global fail
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else "  " + detail))
    if not cond:
        fail += 1


CFG = {"ngram_vocab_size_base": 10_000_000, "make_ngram_vocab_size_divisible_by": 512,
       "ple_embed_dim": 2048, "ple_layer_ids": [2], "heads_per_ngram": 8}

# ------------------------------------------------------------------------------------ the table's own size
t = ple_table_bytes(CFG)
ck("the padded row count is what the embedding actually allocates (10,000,000 -> 10,000,384 by 512)",
   -(-CFG["ngram_vocab_size_base"] // 512) * 512 == 10_000_384)
ck(f"that table is the 19.07 GiB the boot prints (log said 19.08 GiB total, 4.77 GiB per rank at TP4)",
   abs(t / GIB - 19.0734) < 0.01, f"got {t / GIB:.4f} GiB")
ck("...and it divides into four TP shards at the 4.77 GiB the log reads", abs(t / 4 / GIB - 4.7684) < 0.01,
   f"{t / 4 / GIB:.4f}")
ck("heads_per_ngram does NOT multiply the table (the lookup reduces the heads) -- the boot is the referee",
   ple_table_bytes({**CFG, "heads_per_ngram": 1}) == t)
ck("two ple layers would mean two tables (this pack ships ple_layer_ids [2], so one)",
   ple_table_bytes({**CFG, "ple_layer_ids": [2, 3]}) == 2 * t)
ck("fp8 is one byte a row element; ask for bf16 and it doubles",
   ple_table_bytes(CFG, bytes_per_element=2) == 2 * t)

if os.path.isfile(os.path.expanduser("~/models/Qwen4-35B-A3B-FP8/config.json")):
    with open(os.path.expanduser("~/models/Qwen4-35B-A3B-FP8/config.json")) as f:
        real = json.load(f).get("text_config", {})
    ck("the pack on this box says the same thing the synthetic config does",
       ple_table_bytes(real) == t, f"{ple_table_bytes(real) / GIB:.4f} vs {t / GIB:.4f}")
else:
    print("  skip   no ~/models/Qwen4-35B-A3B-FP8 on this box to read the real config from")

# ------------------------------------------------------------------------- what DP does to it (the wheel's rules)
ck("DP=1 needs no sharing decision at all", resolve_dp_shared_memory(None, dp=1, thp=False) is False)
ck("DP>1 shares the table by default (vllm/config/engram.py resolve_dp_shared_memory)",
   resolve_dp_shared_memory(None, dp=2, thp=False) is True)
ck("ENGRAM_THP=1 silently takes that default away (use_thp requires dp_shared_memory=False)",
   resolve_dp_shared_memory(None, dp=2, thp=True) is False)
ck("saying it out loud wins over the default, in both directions",
   resolve_dp_shared_memory(False, dp=2, thp=False) is False and
   resolve_dp_shared_memory(True, dp=2, thp=True) is True)

p = dp_host_plan(table=t, dp=2, tp=2)     # the launcher always passes tp; per-rank sharding is unknowable without it
ck("TP2 x DP2 by default: the wheel SAYS one host table shared per node, and /dev/shm would have to hold it",
   p["copies"] == 1 and p["mode"] == "shared-per-node" and p["shm_bytes"] == t, str(p["mode"]))
ck("but the box gets the vote, not the flag: at TP2xDP2 the per-rank pinned total is 9.54 GiB x 4 = 38.15 GiB",
   p["pinned_per_rank"] == t // 2 and p["pinned_all_ranks"] == 2 * t and p["worst_bytes"] == 2 * t,
   f"{p['pinned_all_ranks'] / GIB:.2f}")
ck("...which is why the arm does NOT fit with 23 GiB free (measured: TP2xDP2 OOM-killed on this box 2026-12-04)",
   dp_host_plan(table=t, dp=2, tp=2, shm_avail=int(47 * GIB), mem_avail=int(23 * GIB))["fits"] is False)
ck("ENGRAM_EADP=1 is the way to make it fit at that much RAM: one shard a rank, 4.77 GiB, 19.07 across four",
   dp_host_plan(table=t, dp=2, tp=2, eadp=True, shm_avail=int(47 * GIB), mem_avail=int(23 * GIB))["fits"])
ck("but not if /dev/shm is smaller than the table -- then it is per-replica tables whether anyone likes it or not",
   dp_host_plan(table=t, dp=2, shm_avail=int(8 * GIB), mem_avail=int(23 * GIB))["fits"] is False)
ck("huge pages take the sharing away by THEMSELVES (the wheel resolves dp_shared_memory to False under use_thp)",
   dp_host_plan(table=t, dp=2, thp=True)["mode"] == "one table per DP replica",
   str(dp_host_plan(table=t, dp=2, thp=True)["mode"]))
ck("...and asking for huge pages AND dp_shared_memory out loud is a contradiction the wheel raises -- refuse",
   dp_host_plan(table=t, dp=2, thp=True, dp_shared_memory=True)["refuse"] is True)
p2 = dp_host_plan(table=t, dp=2, thp=True, dp_shared_memory=False)
ck("huge pages AND dp_shared_memory=0 is legal, and costs one table PER replica",
   p2["copies"] == 2 and p2["host_bytes"] == 2 * t and p2["mode"] == "one table per DP replica")
ck("...which is exactly the boot this box cannot afford at 23 GiB available (measured 2026-12-04: 38.15 vs 23.45)",
   dp_host_plan(table=t, dp=2, thp=True, dp_shared_memory=False, mem_avail=int(23 * GIB))["fits"] is False)
p3 = dp_host_plan(table=t, dp=2, eadp=True, tp=2)
ck("embedding_across_dp is the other way out: one logical table across TP and all DP ranks, no /dev/shm needed",
   p3["copies"] == 1 and p3["shm_bytes"] == 0 and "all DP ranks" in p3["mode"] and p3["pinned_per_rank"] == t // 4,
   p3["mode"])
ck("DP=1 is neither shared nor replicated", dp_host_plan(table=t, dp=1)["copies"] == 1)

# ------------------------------------------------- the two numbers the G14 decision itself rests on
kv = int(16.19 * GIB) / 2_903_905          # "Available KV cache memory" and "GPU KV cache size" from one boot
theo = 10 * 2 * 256 * 2 * 1               # 10 QSA layers x 2 KV heads x head 256 x (K,V) x fp8
ck("our own boot pays 5,986 B/token/rank, and one KV head is only 5,120 -- so TP4 holds this model's KV twice",
   5900 < kv < 6100 and kv > theo / 2 * 1.15, f"{kv:.0f} B/token/rank, single head {theo // 2}")
their = 1_050_624 * theo / GIB / 2 + 18.5  # a 1M window over 2 cards at TP2 (GiB), plus fp8 trunk+MTP per card
ck("a neighbouring box's 24.18 GiB a card for a full 1M window at TP2 is reproduced to ~0.7 GiB by that arithmetic",
   abs(their - 24.18) < 0.9, f"{their:.2f}")
print(f"       (their window costs {1_050_624 * theo / GIB:.2f} GiB of KV total = "
      f"{1_050_624 * theo / GIB / 2:.2f} a card; the ~0.7 GiB left over is what a drafter's rows, activations and "
      f"graph pools would eat -- unmeasured, and NOT a claim about their engine)")

# ------------------------------------------------------------------ drift guard against the pinned wheel
try:
    from vllm.config.engram import EngramConfig
except Exception as e:            # noqa: BLE001 - any import failure is a skip, not a failure
    print(f"  skip   the wheel is not importable here, so the shared-memory default is not re-derived: "
          f"{type(e).__name__}: {str(e)[:90]}")
else:
    class _Par:
        def __init__(self, dp):
            self.data_parallel_size = dp
            self.enable_elastic_ep = False
            self.tensor_parallel_size = 1          # so get_parallel_size() reads as DP x 1

    for dp in (1, 2, 4):
        for thp in (False, True):
            ec = EngramConfig(use_thp=thp)
            ec.resolve_dp_shared_memory(_Par(dp))
            ck(f"the wheel still decides dp_shared_memory the way this module does (DP={dp}, use_thp={thp})",
               bool(ec.dp_shared_memory) is resolve_dp_shared_memory(None, dp=dp, thp=thp),
               f"wheel {ec.dp_shared_memory}")
            ck(f"...and ETP width still comes from TP x DP only under embedding_across_dp (DP={dp})",
               ec.get_parallel_size(_Par(dp)) == (1 * dp if ec.embedding_across_dp else 1))

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
