"""Version gate for the plugin's remaining monkeypatches.

Every patch that reaches into a vLLM internal (rather than an extension point) is listed here with the vLLM
commit(s) it was written and tested against. On any other vLLM it still installs if its target is present
(each patch is written to self-disable once upstream behaves), but logs a warning so a pin bump re-tests it.
tests/test_integration.py asserts each patch's target still exists.
"""
from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)

TESTED = {
    # patch name: (vLLM commits tested, upstream issue/PR that would retire it)
    "mtp_allowlist": (("dee37d891", "e97573215", "8cbd5d030", "fe4df3df0", "e4a5b5537", "0.33.0"), "vllm-project/vllm#55292 (closed unmerged 2026-10)"),
    # Qwen4Exp's spec-method allowlist refuses method=dflash (spec/dflash_allowlist.py). Written against the pin
    # S0/S1 were measured on; **BOOTED and measured 2026-12-05** (gate G22 S2 dummy, S3 real, S5 graphs at the
    # production shape): all four ranks logged the capture install, the aux layers came out (20,24,28,32,36), and the
    # serve answered. The patch's own fail-closed rule (the stock refusal must stay the LAST statement in
    # verify_and_update_config) was verified against this wheel's AST, not guessed.
    "dflash_allowlist": (("0.32.0",), "vllm-project/vllm#56295 (allow dflash/dspark) + #66787 (Qwen4Exp aux capture)"),
    # the modular MoE kernel copies its workspace into the layer output on ROCm unless aiter is on (moe/fold.py)
    "moe_output_alias": (("e97573215",), "vllm: FusedMoEKernelModularImpl._fused_experts output alias on ROCm"),
    # the runner adds the shared expert after the experts return; ours folds it into the top-k sum (moe/fold.py)
    "moe_shared_fold": (("e97573215", "e4a5b5537", "0.33.0"), "vllm: MoERunner.forward shared_output + fused_output"),
    # the decoder layer's post-attention tail as one op with the two all-reduces pipelined by row parts
    # (comm/pipe.py): Qwen4ExpDecoderLayer.forward, RowParallelLinear.reduce_results, moe_config.skip_final_all_reduce
    "layer_tail_pipe": (("e97573215",), "vllm: an all-reduce / compute overlap for row-local layer tails"),
    # GLM-5.3-Flash sparse indexer on RDNA4: is_enabled() gate + the _C top-k ops the ROCm wheel lacks (models/glm5next.py)
    "glm5next_rdna4": (("fe4df3df0", "e4a5b5537", "0.33.0"), "vllm: RDNA4 (is_rdna_aiter_enabled) support in models/glm5next/amd + ROCm top_k_per_row kernels"),
    # fp8 main KV cache for Qwen4Exp QSA: the three bf16 guards in models/qwen4_exp/amd/qsa.py (compat/qsa_kvfp8.py)
    # 0.32.0 is the native venv's own version string (this patch has run under it on this box since 2026-11-03);
    # 0.33.0 is arm B of the pin comparison, 2026-11-08: the patch logged its install line, and the full native
    # protocol (probe32, ladder, GSM8K+needles, sanity_stress to 2x, soak) passed -- notes/vllm-0.33.md.
    "qsa_kvfp8": (("e4a5b5537", "0.32.0", "0.33.0"), "vllm: an fp8 main KV cache in the ROCm QSA path (the NVIDIA reader already has one)"),
    # nvfp4 main KV cache for Qwen4Exp QSA on ROCm (compat/qsa_kvf4.py). Written against 0.32.0 and **booted once**
    # (gate G18 P2, dummy load, eager, 2026-12-04): pool 2,509,549 -> 3,742,105 (+49.1%). That boot measures
    # ALLOCATION, not attention -- there is no e2m1 writer or reader yet (P3/P4), so the patch refuses a real
    # checkpoint on purpose rather than serving garbage. Retired upstream when the ROCm QSA path takes an e2m1 KV page.
    "qsa_kvf4": (("0.32.0",), "vllm: nvfp4 (e2m1 + e4m3 block scales) main KV cache in the ROCm QSA path"),
    # stock's per-expert MoE placement batched into runs of adjacent slices (moe/h2dbatch.py): RoutedExperts._load_w13
    # and _load_w2 -- 147,912 pageable copies a rank, 15.0 GiB, 34.5 s of copy wall at 0.33-0.52 GB/s
    "moe_h2d_batch": (("0.32.0",), "vllm: batched expert weight placement in RoutedExperts"),
    # a chat request replays every earlier turn's pictures, and stock processes them all over again -- cost AND a
    # 400 from --limit-mm-per-prompt on the turn that adds a new one (compat/mm_last_turn.py).
    # 0.32.0 measured on this box 2026-11-09 (bench/mmturns.py, notes/multimodal-input.md): the same two requests
    # went 297 -> 153 prompt tokens (two replayed images no longer encoded) and 400 -> 200. The container pin is
    # NOT listed: nothing has run that target there, and an unlisted pin is a warning, not a guess.
    "mm_last_turn": (("0.32.0",), "vllm: process only the images of the last submitted turn of a chat request"),
}


def vllm_commit() -> str:
    """Short git sha of the running vLLM ('0.3.1.dev85+gdee37d891' -> 'dee37d891'), or its version string (a release
    image such as v0.33.0-rocm100 reports '0.33.0', which the TESTED tuples list as is)."""
    try:
        import vllm
        v = getattr(vllm, "__version__", "") or ""
    except Exception:
        return ""
    return v.split("+g", 1)[1].split(".", 1)[0] if "+g" in v else v


def check(name: str) -> bool:
    tested, retire = TESTED[name]
    cur = vllm_commit()
    if not any(cur and (cur.startswith(t) or t.startswith(cur)) for t in tested):
        logger.warning("r9700: patch %r untested on vLLM %s (tested: %s); retire via %s", name, cur or "?",
                       ", ".join(tested), retire)
    return True
