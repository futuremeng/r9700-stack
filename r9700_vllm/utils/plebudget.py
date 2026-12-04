"""What the PLE/Engram n-gram table costs in host RAM, and what data parallelism does to that number.

Stdlib only -- no torch, no vLLM, no card -- following the same rule `scales.py` and
`tools/qwen4moe-shim.py` follow, so `tests/test_plebudget.py` runs on any box.

Why this exists: on 2026-12-04 we worked out (gate G14, notes/qwen4-35b-a3b.md) that a TP=2 x DP=2 launch is the most
promising unmeasured arm for this family -- TP=4 stores this model's KV twice across four ranks (measured 5,986
B/token/rank against 5,120 for a single KV head), and another box runs the same checkpoint at TP=2 in 24.18 GiB a card
with a full 1M window. But this checkpoint also carries a 19.07 GiB n-gram embedding table pinned in host RAM, and
**DP replicates it per replica** unless the engine is told otherwise -- on a box that reads 23 GiB available with
production up, "unless told otherwise" is the difference between a measurement and an OOM. The wheel has exactly the
knobs (vllm/config/engram.py):

    cpu_offload: bool = True                # pinned host table, looked up through UVA
    embedding_across_dp: bool = False       # shard the table across TP *and all DP ranks*
    dp_shared_memory: bool | None = None    # one copy per node, shared between co-located DP replicas
    use_thp: bool = False                   # huge pages; REQUIRES dp_shared_memory=False

`resolve_dp_shared_memory()` in that file turns the None default on whenever `cpu_offload and not use_thp and
data_parallel_size > 1 and not enable_elastic_ep` -- so DP>1 shares the table by default on this box, and `use_thp`
(our `ENGRAM_THP=1`) silently cancels that. That interaction is the whole reason to compute this before taking the
GPUs rather than after.
"""
from __future__ import annotations

GIB = 1024 ** 3


def ple_table_bytes(text_cfg: dict, bytes_per_element: int = 1) -> int:
    """Size of the pinned n-gram table this checkpoint implies, in bytes.

    `ngram_vocab_size_base` rows, padded up to a multiple of `make_ngram_vocab_size_divisible_by` (the engine passes
    that divisor as `padding_size` to the embedding), `ple_embed_dim` wide, one table per entry of `ple_layer_ids`,
    at `bytes_per_element` for the storage dtype -- fp8 e4m3 for the pack we serve, hence the 1.

    Cross-checked against the boot, not just the config: 10,000,384 x 2048 x 1 B = 19.07 GiB, and the 2026-12-04
    launch printed "19.08 GiB" total / "4.77 GiB" per rank at TP4. `heads_per_ngram = 8` does NOT multiply this: the
    lookup reduces the heads (the embedding's `reduce_results`), which is why the measured number has no factor of 8.
    """
    base = int(text_cfg["ngram_vocab_size_base"])
    divisor = int(text_cfg.get("make_ngram_vocab_size_divisible_by", 1)) or 1
    padded = -(-base // divisor) * divisor                      # ceil to the divisor
    dim = int(text_cfg["ple_embed_dim"])
    layers = text_cfg.get("ple_layer_ids") or []
    if not layers:
        raise ValueError("no ple_layer_ids: this checkpoint has no PLE/Engram table to budget for")
    return padded * dim * len(layers) * int(bytes_per_element)


def resolve_dp_shared_memory(user: bool | None, *, dp: int, thp: bool, cpu_offload: bool = True) -> bool:
    """What the wheel would decide for `dp_shared_memory` when nobody says (vllm/config/engram.py
    `resolve_dp_shared_memory`), with `enable_elastic_ep` fixed False because this launcher never turns it on.

    `use_thp` requires `dp_shared_memory=False` (the wheel raises ValueError on the combination), so asking for huge
    pages quietly takes the sharing away.
    """
    if user is not None:
        return bool(user)
    return bool(cpu_offload and not thp and dp > 1)


def dp_host_plan(*, table: int, dp: int, thp: bool = False, dp_shared_memory: bool | None = None,
                 eadp: bool = False, tp: int = 0, shm_avail: int = 0, mem_avail: int = 0) -> dict:
    """Decide how many host copies of the table a launch needs, and whether this box can hold them.

    Returns {"mode", "copies", "host_bytes", "shm_bytes", "fits", "refuse", "why"}. `refuse` is a hard
    contradiction (the wheel will raise), not a tight fit -- the launcher stops on that even with DRY=0 and no
    FORCE. `fits` is about RAM/shm headroom and is the one FORCE can override.

    Two independent ways to stop DP from replicating the table, and they are not the same thing:
    `embedding_across_dp` makes one logical table sharded across TP x DP (so a rank holds table/(TP*DP)), while
    `dp_shared_memory` keeps the TP shard per replica but maps the SAME host pages into every co-located DP rank.
    Either one keeps host RAM at roughly one table; only the second needs /dev/shm to be big enough.
    """
    shared = resolve_dp_shared_memory(dp_shared_memory, dp=dp, thp=thp)
    if thp and shared:
        return {"mode": "contradiction", "copies": None, "host_bytes": None, "shm_bytes": None,
                "fits": False, "refuse": True,
                "why": "use_thp requires dp_shared_memory=False (the wheel raises); say ENGRAM_DPSH=0 with "
                       "ENGRAM_THP=1, or drop one of them"}
    if dp > 1 and eadp:
        mode, copies, shm = "one table sharded across TP and all DP ranks", 1, 0
    elif dp > 1 and shared:
        mode, copies, shm = "shared-per-node", 1, table
    elif dp > 1:
        mode, copies, shm = "one table per DP replica", dp, 0
    else:
        mode, copies, shm = "single replica", 1, 0
    host = table * copies
    # The box measures what the flag only promises. On 2026-12-04 a TP=2 DP=2 boot with `dp_shared_memory` nominally ON
    # died during CUDA-graph capture with `VLLM::Worker_DP invoked oom-killer` (kernel summary at the kill: ~90 GB of
    # anon and ~79 GB of shmem/mapped on a 93 GB box). So the shared number is the HOPE and the per-rank number is
    # what must actually fit; the difference is table x (dp - 1).
    ranks = dp * (tp or 1) if tp else dp
    pinned_per_rank = table // (tp * dp) if (eadp and tp) else (table // tp if tp else table)
    pinned_all_ranks = pinned_per_rank * ranks
    worst = max(host, pinned_all_ranks)
    why = (f"PLE table {table / GIB:.2f} GiB x {copies} = {host / GIB:.2f} GiB pinned host "
           f"({mode}); /dev/shm needs {shm / GIB:.2f} GiB")
    if dp > 1 and tp:
        why += (f"; worst case across {ranks} ranks (sharing not proven on this box) is "
                f"{pinned_all_ranks / GIB:.2f} GiB = {pinned_per_rank / GIB:.2f} GiB a rank")
    fits = True
    if shm and shm_avail and shm > shm_avail:
        fits = False
        why += f" -- but /dev/shm has only {shm_avail / GIB:.2f} GiB free, and the wheel falls back to per-replica " \
               f"tables when shared memory cannot hold them"
    if mem_avail and worst > mem_avail:
        fits = False
        why += (f" -- but only {mem_avail / GIB:.2f} GiB is available, and the pinned table alone can reach "
                f"{worst / GIB:.2f} GiB across ranks. Try DP=1, embedding_across_dp (ENGRAM_EADP=1, one shard a rank "
                f"instead of a replica), or free host memory before launching")
    return {"mode": mode, "copies": copies, "host_bytes": host, "shm_bytes": shm,
            "pinned_per_rank": pinned_per_rank, "pinned_all_ranks": pinned_all_ranks, "worst_bytes": worst,
            "fits": fits, "refuse": False, "why": why}
