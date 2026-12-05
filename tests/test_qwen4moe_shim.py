#!/usr/bin/env python3
"""tests/test_qwen4moe_shim.py - the compose bridge for Qwen4-35B-A3B, exercised against a fake pack.

The bridge is the whole Phase-1 route (notes/qwen4-35b-a3b.md): the pinned wheel does not know the string
`qwen4_moe`, so tools/qwen4moe-shim.py composes a dir whose config.json names the STOCK Qwen4Exp arch and
whose every other file is a link into the original pack. What that implies and is guarded here:

  * the rewrite is a rename, not a repair: arch/model_type strings change, every other field survives byte-
    for-byte-equivalent, including nested model_type values;
  * the ORIGINAL pack is never written -- not even through a symlink that shares its config.json's name;
  * hf_quant_config.json exists at the end for fp8 packs no matter which side the pack kept it on (the MTP
    draft path reads that file -- the Super-VL lesson; gate G6);
  * composing twice changes nothing, and --check says so, then catches every way the pair can drift apart;
  * a pack that is not the family is refused rather than relabeled.

No GPU, no vllm, no ~/models: a temporary directory stands in for the pack, which is the point of doing this
in the tree instead of on the box.

Run: ./.venv/bin/python3 tests/test_qwen4moe_shim.py     (stdlib only)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

_spec = importlib.util.spec_from_file_location("qwen4moe_shim", os.path.join(ROOT, "tools", "qwen4moe-shim.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

fail = 0


def ck(name, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print(("  ok   " + name) if cond else ("  FAIL " + name + ("" if not detail else f"  {detail}")))


def pack(root: Path, *, hf_quant=False, quant=True, extra_dirs=True):
    """A fake Qwen4-35B-A3B-FP8 pack: the shapes the shim reads, nothing else."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "ple_layer_ids": [2],
        "text_config": {"model_type": "qwen4_moe", "max_position_embeddings": 1048576,
                        # the n-gram table the PLE pre-flight costs out (tools/plebudget-check.py reads exactly these,
                        # and the real pack keeps them in text_config, so the fake one does too)
                        "ple_layer_ids": [2], "ple_embed_dim": 2048, "heads_per_ngram": 8,
                        "ngram_vocab_size_base": 10_000_000, "make_ngram_vocab_size_divisible_by": 512},
        "vision_config": {"deepstack_visual_indexes": []},
    }
    if quant:
        cfg["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic",
                                      "weight_block_size": [128, 128],
                                      "modules_to_convert": ["model.layers.2.ple.ple_embedding.ngram_embedding"]}
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                 "model.safetensors.index.json", "tokenizer.json", "preprocessor_config.json"):
        (root / name).write_bytes(b"\x00" * 16)
    # The real pack ships its chat template ONLY under tokenizer-compat/ -- there is no top-level
    # chat_template.jinja. That is what makes /v1/chat/completions 400 on a serve that otherwise answers
    # /v1/completions perfectly (gate G8), so the fake pack mirrors it exactly rather than being tidier than
    # the thing it stands in for.
    (root / "tokenizer-compat").mkdir(exist_ok=True)
    (root / "tokenizer-compat" / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}")
    if hf_quant:
        (root / "hf_quant_config.json").write_text(json.dumps(
            {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}))
    if extra_dirs:
        (root / "extras").mkdir()
        (root / "extras" / "glyph.bin").write_bytes(b"\x01")
    return root


class tmpdir:
    def __enter__(self):
        self._d = tempfile.TemporaryDirectory()
        self.p = Path(self._d.name)
        return self.p

    def __exit__(self, *a):
        self._d.cleanup()


# ---- pure function: the rename itself ---------------------------------------------------------------
r = S.rewrite_config({"architectures": ["Qwen4MoeForConditionalGeneration", "SomeOtherHead"],
                      "model_type": "qwen4_moe", "hidden_size": 2048, "ple_layer_ids": [2],
                      "vision_config": {"deepstack_visual_indexes": []},
                      "text_config": {"model_type": "qwen4_moe"}})
ck("arch list: Qwen4Moe -> Qwen4Exp, names that are not the family pass through untouched",
   r["architectures"] == ["Qwen4ExpForConditionalGeneration", "SomeOtherHead"], str(r["architectures"]))
ck("model_type is rewritten at the top level AND inside text_config (one rule, not a guess about the parser)",
   r["model_type"] == "qwen4_exp" and r["text_config"]["model_type"] == "qwen4_exp")
ck("fields the wheel reads are carried byte-for-byte-equivalent, not edited",
   r["ple_layer_ids"] == [2] and r["hidden_size"] == 2048
   and r["vision_config"] == {"deepstack_visual_indexes": []})
ck("a drafter arch renames too (Qwen4MoeMTP -> Qwen4ExpMTP, the third ARCHS key)",
   S.rewrite_config({"architectures": ["Qwen4MoeMTP"]})["architectures"] == ["Qwen4ExpMTP"])

# ---- compose: the fp8 pack that lost hf_quant_config.json (the G6 shape) ----------------------------
with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    side = S.compose(src, dst)
    ck("compose returns a sidecar naming the rename and the source bytes",
       side["original"]["model_type"] == "qwen4_moe" and side["rewritten"]["model_type"] == "qwen4_exp"
       and len(side["src_config_sha256"]) == 64)
    ck("the sidecar lands under the name the launcher detects the family from",
       (dst / S.SIDECAR).is_file() and S.SIDECAR == ".r9700-qwen4moe.json")
    cfgd = json.loads((dst / "config.json").read_text())
    ck("composed config names the stock arch the pinned wheel already registers",
       cfgd["architectures"] == ["Qwen4ExpForConditionalGeneration"])
    ck("weights are relative links into the pack (the EXL3 compose precedent), not copies",
       (dst / "model-00001-of-00002.safetensors").is_symlink()
       and (dst / "model-00001-of-00002.safetensors").read_bytes() == b"\x00" * 16
       and not Path(os.readlink(dst / "model-00001-of-00002.safetensors")).is_absolute())
    ck("subdirectories compose too", (dst / "extras" / "glyph.bin").is_symlink())
    ck("hf_quant_config.json was synthesized for the fp8 pack that ships without it (G6)",
       (dst / "hf_quant_config.json").is_file()
       and json.loads((dst / "hf_quant_config.json").read_text())["weight_block_size"] == [128, 128])
    ck("check on a freshly composed dir reports no drift", S.check(src, dst) == [], str(S.check(src, dst)))

    side2 = S.compose(src, dst)
    ck("composing twice is a no-op (idempotence is the property the launcher relies on)",
       side2["_created"] == [])
    ck("and check still says nothing moved", S.check(src, dst) == [])

    # each drift class is isolated: tamper, catch, recompose back to green
    cfg = json.loads((src / "config.json").read_text())
    cfg["num_hidden_layers"] = 41
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    ck("--check catches a source config edited after composing (hash drift)",
       any("changed since composing" in d for d in S.check(src, dst)), str(S.check(src, dst)))
    S.compose(src, dst, force=True)                      # resync: exactly the repair --check points at
    ck("recomposing with --force clears the hash drift", S.check(src, dst) == [], str(S.check(src, dst)))
    dst_cfg = (dst / "config.json").read_text()
    (dst / "config.json").write_text(dst_cfg.replace(
        "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"))
    ck("--check catches a composed config edited by hand",
       any("rewrites to" in d for d in S.check(src, dst)), str(S.check(src, dst)))
    S.compose(src, dst, force=True)
    (dst / "tokenizer.json").unlink()
    ck("--check catches a weight link deleted from the bridge dir",
       any("tokenizer.json" in d for d in S.check(src, dst)), str(S.check(src, dst)))

# ---- the original pack is never written through a link ----------------------------------------------
with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    S.compose(src, dst)
    before = (src / "config.json").read_text()
    (dst / "config.json").unlink()
    os.symlink(os.path.relpath(src / "config.json", dst), dst / "config.json")   # someone replaced it with a link
    S.compose(src, dst, force=True)
    ck("a dst config.json that is a symlink into the pack is unlinked, never written through",
       (src / "config.json").read_text() == before and not (dst / "config.json").is_symlink()
       and json.loads((dst / "config.json").read_text())["model_type"] == "qwen4_exp")

# ---- the pack that already ships hf_quant_config.json -----------------------------------------------
with tmpdir() as t:
    src, dst = pack(t / "FP8q", hf_quant=True), t / "shim"
    side = S.compose(src, dst)
    ck("a pack that ships hf_quant_config.json gets it linked, not synthesized",
       (dst / "hf_quant_config.json").is_symlink() and side["hf_quant_config"] == "linked from pack")
    ck("and the dir checks clean", S.check(src, dst) == [], str(S.check(src, dst)))

# ---- refusals ---------------------------------------------------------------------------------------
with tmpdir() as t:
    other = t / "notthisfamily"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "qwen3",
                                                   "architectures": ["Qwen3ForCausalLM"]}))
    try:
        S.compose(other, t / "shim")
        ck("a foreign checkpoint is refused rather than relabeled", False, "compose accepted it!")
    except SystemExit as e:
        ck("a foreign checkpoint is refused rather than relabeled", "would mislabel" in str(e), str(e))

with tmpdir() as t:
    src = pack(t / "FP8")
    try:
        S.compose(src, src)
        ck("--dst == --src is refused", False, "compose wrote into the pack!")
    except SystemExit as e:
        ck("--dst == --src is refused", "must not" in str(e), str(e))

with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    dst.mkdir()
    (dst / "tokenizer.json").write_bytes(b"duplicate checkpoint in the way")   # a real file where a link goes
    try:
        S.compose(src, dst)
        ck("a real file shadowing a pack file in --dst is refused without --force", False)
    except SystemExit as e:
        ck("a real file shadowing a pack file in --dst is refused without --force",
           "real file" in str(e), str(e))

# --------------------------------------------------------------------------------------------- the launcher side
# The bridge is only half a route: serve/native.sh has to detect the family (from the sidecar, not from
# config.json -- rewriting those strings is what the compose step does) and then pass what THIS family needs.
# G8's whole point is that a missing chat template is silent until a client asks for /v1/chat/completions, so the
# flag being on the launch line is the guard, and a DRY run is the way to read it without a card.
def dry_launch(model_dir: Path, **extra) -> str:
    # Just the `launch:` line -- what the launcher would exec. The negative assertions (no --enforce-eager, no
    # --speculative-config) read against this alone, so it stays clean of log chatter.
    env = dict(os.environ, DRY="1", FORCE="1", MODEL=str(model_dir), **extra)
    r = subprocess.run(["bash", os.path.join(ROOT, "serve", "native.sh")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    return next((ln for ln in r.stdout.splitlines() if ln.startswith("launch:")), "")


def dry_launch_named(script: str, model_dir: Path, **extra) -> str:
    """Same DRY run, but through a recipe path chosen by name -- for the compat shim under serve/."""
    env = dict(os.environ, DRY="1", FORCE="1", MODEL=str(model_dir), **extra)
    r = subprocess.run(["bash", os.path.join(ROOT, "serve", script)],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr)


def dry_launch_all(model_dir: Path, **extra) -> str:
    # Everything the launcher printed: for assertions about what it SAYS (a pre-flight refusal) rather than what it runs.
    env = dict(os.environ, DRY="1", FORCE="1", MODEL=str(model_dir), **extra)
    r = subprocess.run(["bash", os.path.join(ROOT, "serve", "native.sh")],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    return r.stdout + r.stderr



with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    S.compose(src, dst)
    ck("the composed dir reaches the template where the pack actually keeps it (tokenizer-compat/)",
       (dst / "tokenizer-compat" / "chat_template.jinja").is_file())
    line = dry_launch(dst, EAGER="1")
    want = f"--chat-template {dst / 'tokenizer-compat' / 'chat_template.jinja'}"
    ck("a qwen4moe launch carries --chat-template at the pack's own copy (G8: without it /v1/chat/completions 400s)",
       want in line, line[-160:] if line else "no launch line")
    ck("...and the family is still detected from the sidecar, not by grepping the config it rewrote",
       "--served-model-name Qwen4-35B-A3B" in line)
    # The window is a measured choice, not a leftover: this family replaced a serve running at 262,144, and a bare
    # launch that came back at 32,768 cuts the window 8x with nothing downstream noticing until a long request is
    # truncated. Measured both arms 2026-12-04 (gate G4): graphs @256k is 3.8x eager, so neither half of the default
    # is negotiable without a re-measure.
    ck("the family default window is the measured 262,144, not the small profile",
       "--max-model-len 262144" in line, line[-160:] if line else "no launch line")
    ck("...and the default boots graphs (no --enforce-eager), which is where the 3.8x lives",
       "--enforce-eager" not in dry_launch(dst))

with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    shutil.rmtree(src / "tokenizer-compat")            # a pack that really has no template anywhere
    S.compose(src, dst)
    ck("no tokenizer-compat in the pack -> no --chat-template invented out of thin air",
       "--chat-template" not in dry_launch(dst))

# --------------------------------------------------------------------------------------- gate G11's arm switches
# Greedy reproducibility (13/48) is attributed by booting arms, and an arm that has to be hand-edited into the
# launcher at 08:40 in a downtime window is an arm that gets skipped or botched.
with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    S.compose(src, dst)
    arm = dry_launch(dst, ROUTED="1", ENGRAM_THP="1", EAGER="1")
    ck("ROUTED=1 asks the engine for per-token expert ids (the only way to compare MoE routing across repeats)",
       "--enable-return-routed-experts" in arm, arm[-180:] if arm else "no launch line")
    ck("ENGRAM_THP=1 pins the 19 GiB PLE n-gram table behind transparent huge pages",
       '--engram-config {"use_thp": true}' in arm, arm[-180:] if arm else "no launch line")
    ck("MTP=0 means no drafter at all, not num_speculative_tokens: 0 (which vLLM rejects)",
       "--speculative-config" not in dry_launch(dst, MTP="0"))
    ck("the default boot carries NO drafter (gate G11: answer stability over ~1.5x decode, decided 2026-12-04)",
       "--speculative-config" not in dry_launch(dst))
    ck("...and MTP=1 is a one-flag opt-in that still works (the pack ships ONE mtp layer; depth>1 re-runs that layer)",
       '"num_speculative_tokens": 1' in dry_launch(dst, MTP="1"))
    ck("MTP=2 is legal and reaches the depth-2 config (one MTP block, run twice -- plus SPEC_EXTRA for the QSA knob)",
       '"num_speculative_tokens": 2' in dry_launch(dst, MTP="2")
       and '"index_share_for_mtp_iteration": false' in dry_launch(
           dst, MTP="2", SPEC_EXTRA='"index_share_for_mtp_iteration": false'))
    ck("gate G19: the GDN recurrent-state dtype is one flag away, and the default line stays untouched",
       "--mamba-ssm-cache-dtype float32" in dry_launch(dst, MAMBA_SSM="float32")
       and "--mamba-ssm-cache-dtype" not in dry_launch(dst))
    # gate G22: the DFlash2 drafter arm. The plugin now carries both halves (allowlist + AMD-side aux capture), so the
    # launcher can ask for it -- but no boot has run it, so what is pinned here is the SHAPE of the request, not a result.
    ddir = t / "dflash2"
    ddir.mkdir()
    (ddir / "config.json").write_text('{"architectures": ["DFlash2DraftModel"]}')
    dline = dry_launch(dst, DFLASH=str(ddir), EAGER="1")
    dline2 = dry_launch(dst, DFLASH=str(ddir), EAGER="1",
                        SPEC_EXTRA='"attention_backend": "ROCM_ATTN"')
    ck("DFLASH=<dir> asks for method=dflash at the drafter's own block size (8 = anchor + 7 proposals)",
       '"method": "dflash"' in dline and '"num_speculative_tokens": 7' in dline and str(ddir) in dline,
       dline[-200:] if dline else "no launch line")
    ck("DFLASH carries the drafter's attention_backend=TRITON_ATTN without being told (measured: the layout "
       "intersection with QSA is empty for the drafter's default backend)",
       '"attention_backend": "TRITON_ATTN"' in dline,
       dline[-200:] if dline else "no launch line")
    ck("and an explicit attention_backend in SPEC_EXTRA is respected, not doubled",
       dline2.count("attention_backend") == 1 and "ROCM_ATTN" in dline2, dline2[-200:] if dline2 else "no launch line")
    ck("DFLASH_N=5 is the cheaper arm PixelML measured fastest (more accepted per step is not the same as faster)",
       '"num_speculative_tokens": 5' in dry_launch(dst, DFLASH=str(ddir), DFLASH_N="5", EAGER="1"))
    ck("a default boot still carries no drafter of any kind", "dflash" not in dry_launch(dst))
    ck("DFLASH and MTP together is refused rather than last-one-wins",
       "REFUSE" in dry_launch_all(dst, DFLASH=str(ddir), MTP="1"))
    ck("DFLASH at a directory with no config.json is refused before the cards are taken",
       "REFUSE" in dry_launch_all(dst, DFLASH=str(t / "nothing-here")))
    ck("DFLASH with graphs on says the first arm should be eager (the aux capture is Python state inside the compiled region)",
       "EAGER=1" in dry_launch_all(dst, DFLASH=str(ddir)))
    ck("AITER=1 says out loud that it turned the wheel's gfx12 AITER paths on (we had wrongly logged aiter as absent)",
       "VLLM_ROCM_USE_AITER=1" in dry_launch_all(dst, AITER="1")
       and "VLLM_ROCM_USE_AITER=1" not in dry_launch_all(dst))

# ------------------------------------------------------------------------------------- gate G14's TP/DP arm
# TP=2 x DP=2 is the capacity arm the KV arithmetic points at (5,986 B/token/rank against 5,120 for one KV head: TP4 holds
# this model's KV twice). It is also the arm most likely to die AFTER the GPUs are taken, because DP replicates the 19.07
# GiB pinned n-gram table per replica unless the engine shares it. So both halves get pinned here: the flags that must
# appear on the line, and the pre-flight that must refuse when the box cannot pay for them.
with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    S.compose(src, dst)
    ck("a default launch carries NO --data-parallel-size: DP=1 must keep the command line it has always had",
       "--data-parallel-size" not in dry_launch(dst))
    dp2 = dry_launch(dst, TP="2", DP="2")
    ck("TP=2 DP=2 puts both halves of the arm on the line (local DP size defaults to the global one in 0.32.0, so one flag)",
       "--data-parallel-size 2" in dp2 and "--tensor-parallel-size 2" in dp2, dp2[-180:] if dp2 else "no launch line")
    ck("TP x DP that does not match the visible cards is refused while a refusal still costs nothing",
       "ranks, but 4 card(s) are visible" in dry_launch_all(dst, TP="4", DP="2"))
    ck("ENGRAM_THP=1 with DP=2 is said out loud to the operator: that arm costs one table per replica",
       "one table per DP replica" in dry_launch_all(dst, TP="2", DP="2", ENGRAM_THP="1"))
    ck("and the pre-flight costs the table at the size the boot prints, not a guess (19.07 GiB)",
       "PLE table 19.07 GiB" in dry_launch_all(dst, TP="2", DP="2", ENGRAM_THP="1"))
    ck("DP with CUDA graphs ON is refused: it OOM-killed this box during graph capture on 2026-12-04",
       "OOM-killed this box" in dry_launch_all(dst, TP="2", DP="2"))
    ck("the retry that is still alive is graphs off (EAGER=1), and it reaches the launch line",
       "--data-parallel-size 2" in dry_launch(dst, TP="2", DP="2", EAGER="1"))
    both = dry_launch(dst, ENGRAM_THP="1", ENGRAM_DPSH="0", ENGRAM_EADP="1")
    ck("the engram knobs compose into ONE --engram-config (separate flags would each silently overwrite the last)",
       '--engram-config {"use_thp": true, "dp_shared_memory": false, "embedding_across_dp": true}' in both,
       both[-200:] if both else "no launch line")
    ck("...and one knob still reads exactly as it did before (nothing downstream parses a surprise shape)",
       '--engram-config {"use_thp": true}' in dry_launch(dst, ENGRAM_THP="1"))

# --------------------------------------------------------------------------- the launcher's own name (2026-12-04)
# The script was called native-flashnext.sh while serving Qwen4-35B-A3B, and setup.py's `--launch` list is built by
# globbing serve/*.sh and printing the file name as the claim -- so the wrong name was a wrong claim AT THE ENTRY
# POINT, in front of whoever picks a launch. The rename kept the old path as an executable shim, because every note,
# CHANGELOG line and stored launch configuration written before this date names it, and this repo's history is meant
# to stay runnable. Both halves are pinned: history still executes, and the launch list does not offer two names for
# one engine.
with tmpdir() as t:
    src, dst = pack(t / "FP8"), t / "shim"
    S.compose(src, dst)
    thru_shim = dry_launch_named("native-flashnext.sh", dst)
    ck("the old recipe path still runs (history's commands execute) and says what it is",
       "compat shim" in thru_shim and "launch:" in thru_shim, thru_shim[-160:])
    both = [dry_launch_named(s, dst, TP="2", DP="2") for s in ("native-flashnext.sh", "native.sh")]
    ck("...and it runs the SAME launcher: the launch line is identical for the same pack and knobs",
       [ln for ln in both[0].splitlines() if ln.startswith("launch:")]
       == [ln for ln in both[1].splitlines() if ln.startswith("launch:")],
       "\n".join(x for x in (both[0], both[1]) if "launch:" in x)[-200:])

print("PASS (0 failing)" if not fail else f"FAIL ({fail} failing)")
sys.exit(1 if fail else 0)
