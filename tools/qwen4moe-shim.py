#!/usr/bin/env python3
"""Compose a Qwen4-35B-A3B (`qwen4_moe`) checkpoint dir the PINNED wheel can load, without touching the engine.

Why a dir and not an engine patch: `Qwen4-35B-A3B` is the Qwen4Exp architecture tree renamed at publication --
state-dict module names and config fields match what `r9700_vllm/models/qwen4_exp.py` binds word for word
(notes/qwen4-35b-a3b.md has the evidence). The pinned vllm (0.32.0+rocm723 / image 0.33.0) has no `qwen4_moe`
registration, but it does have the stock `qwen4_exp` model the plugin already overrides. So the checkpoint gets
one sentence corrected: `config.json` is rewritten to name the stock arch/model_type, every other file is a
relative symlink to the original pack, and a provenance sidecar records what was changed and against which
bytes. Same trick as the EXL3 route's composed dir (`serve/ds41-exl3.sh` header).

The sidecar is also the DETECTION mechanism: `serve/native-flashnext.sh` cannot grep the composed config.json for
`qwen4_moe`, because rewriting those strings is exactly what this tool did.

Idempotent by construction: composing an already-composed dir is a no-op, and `--check` re-derives everything
(links resolve, config matches, source bytes unchanged) and prints the drift list instead of fixing it.

Run:  python tools/qwen4moe-shim.py --src ~/models/Qwen4-35B-A3B-FP8 --dst ~/models/Qwen4-35B-A3B-FP8-shim
      python tools/qwen4moe-shim.py --src ... --dst ... --check
      python tools/qwen4moe-shim.py --probe          # what the INSTALLED vllm/transformers already know
Stdlib only; importing this module never imports vllm or transformers (the probe does, inside the function).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SIDECAR = ".r9700-qwen4moe.json"
# the rename, in both spellings the checkpoint carries
ARCH_PREFIX_SRC, ARCH_PREFIX_STOCK = "Qwen4Moe", "Qwen4Exp"
MT_SRC, MT_STOCK = "qwen4_moe", "qwen4_exp"


def _load(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk_model_types(node, rename):
    """Rewrite every string that IS a `model_type` value anywhere in the config tree. A top-level-only rewrite
    would leave a text_config naming the old family -- one honest rule instead of a guess about which level
    vLLM's config parser happens to read."""
    if isinstance(node, dict):
        return {k: (rename(v) if k == "model_type" and isinstance(v, str) else _walk_model_types(v, rename))
                for k, v in node.items()}
    if isinstance(node, list):
        return [_walk_model_types(v, rename) for v in node]
    return node


def rewrite_config(cfg: dict) -> dict:
    """Return the composed config: architectures and every model_type string renamed Qwen4Moe -> Qwen4Exp.
    Anything that is not the family's own name is left exactly as published -- this is a rename, not a repair."""
    out = dict(cfg)
    archs = out.get("architectures")
    if isinstance(archs, list):
        out["architectures"] = [a.replace(ARCH_PREFIX_SRC, ARCH_PREFIX_STOCK) if a.startswith(ARCH_PREFIX_SRC)
                                else a for a in archs]

    def rename(v: str) -> str:
        return MT_STOCK + v[len(MT_SRC):] if v == MT_SRC or v.startswith(MT_SRC + "_") else v

    return _walk_model_types(out, rename)


def _synth_hf_quant(qcfg: dict) -> dict | None:
    """The MTP draft path reads hf_quant_config.json even when config.json carries quantization_config
    (the Super-VL lesson). Synthesize it for the fp8 method ONLY, from the pack's own fields; every other
    method must ship its own file or the pack is not what this tool was written for."""
    if qcfg.get("quant_method") != "fp8":
        return None
    out = {"quant_method": "fp8",
           "activation_scheme": qcfg.get("activation_scheme", "dynamic"),
           "fmt": qcfg.get("fmt", "e4m3")}
    if "weight_block_size" in qcfg:
        out["weight_block_size"] = qcfg["weight_block_size"]
    return out


def _entries(src: Path):
    """Every top-level entry of the pack, in sorted order, config.json last (it is written, not linked)."""
    return sorted((p for p in src.iterdir() if p.name not in ("config.json", SIDECAR)),
                  key=lambda p: p.name)


def _link_tree(src: Path, dst: Path, force: bool, created: list):
    """Relative symlinks, recursively for subdirectories (EXL3's composed dir keeps its links relative too, so
    the dir survives a mount-point move). An existing link that already points right is left alone."""
    for p in _entries(src):
        d = dst / p.name
        if p.is_dir():
            d.mkdir(exist_ok=True)
            _link_tree(p, d, force, created)
            continue
        want = os.path.relpath(p, d.parent)
        if d.is_symlink():
            if os.readlink(d) != want:
                if not force:
                    raise SystemExit(f"{d}: symlink points at {os.readlink(d)!r}, expected {want!r} (--force to relink)")
                d.unlink()
            else:
                continue
        elif d.exists():
            if not force:
                raise SystemExit(f"{d}: a real file where this tool would link (--force to replace)")
            d.unlink()
        os.symlink(want, d)
        created.append(str(d.relative_to(dst)))


def compose(src: Path, dst: Path, force: bool = False) -> dict:
    """Compose (or re-validate) the bridge dir. Returns the sidecar dict it wrote or verified."""
    src = src.resolve()
    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"{src}: no config.json -- is this an unpacked checkpoint?")
    cfg = _load(cfg_path)
    mt = cfg.get("model_type", "")
    if not mt.startswith(MT_SRC) and not force:
        raise SystemExit(f"{src}: model_type is {mt!r}, not the qwen4_moe family -- this tool would mislabel it")
    if dst.resolve() == src:
        raise SystemExit("--dst must not be --src")
    dst.mkdir(parents=True, exist_ok=True)
    # resolve BOTH roots: os.path.relpath is lexical while the kernel resolves .. physically, so one unresolved
    # side is a dangling link on every macOS (the /tmp -> /private/tmp case -- caught by this tree's own test)
    dst = dst.resolve()

    created: list = []
    _link_tree(src, dst, force, created)

    new_cfg = rewrite_config(cfg)
    cfg_out = dst / "config.json"
    want_text = json.dumps(new_cfg, indent=2, ensure_ascii=False) + "\n"
    same = cfg_out.is_file() and not cfg_out.is_symlink() and cfg_out.read_text() == want_text
    if not same or force:
        # never write through a symlink: a dst config.json that IS a link would otherwise rewrite the
        # ORIGINAL pack, the one file this tool must not touch
        if cfg_out.is_symlink() or (cfg_out.exists() and force):
            cfg_out.unlink()
        cfg_out.write_text(want_text)
        created.append("config.json")

    qcfg = cfg.get("quantization_config") or {}
    hq_dst = dst / "hf_quant_config.json"
    if (src / "hf_quant_config.json").is_file():
        quant_note = "linked from pack"               # the entry walk above linked it like every other file
    elif qcfg:
        synth = _synth_hf_quant(qcfg)
        if synth is None:
            quant_note = f"config only (quant_method {qcfg.get('quant_method')!r}: no file synthesized, G6 watch)"
        else:
            if hq_dst.is_symlink() or not hq_dst.exists() or force:
                if hq_dst.is_symlink() or hq_dst.exists():
                    hq_dst.unlink()
                hq_dst.write_text(json.dumps(synth, indent=2) + "\n")
                created.append("hf_quant_config.json")
            quant_note = "synthesized from quantization_config"
    else:
        quant_note = "unquantized pack"

    side = {
        "tool": "tools/qwen4moe-shim.py",
        "src": str(src),
        "src_config_sha256": sha256_file(cfg_path),
        "original": {"architectures": cfg.get("architectures"), "model_type": mt},
        "rewritten": {"architectures": new_cfg.get("architectures"), "model_type": new_cfg.get("model_type")},
        "quantization": qcfg.get("quant_method"),
        "hf_quant_config": quant_note,
        "why": ("Qwen4Moe is the Qwen4Exp tree renamed; the pinned wheel loads this dir through the stock "
                "arch and the r9700_vllm plugin's overrides. notes/qwen4-35b-a3b.md. Dismantle on the 0.34 "
                "engine upgrade, where the rename is native."),
    }
    (dst / SIDECAR).write_text(json.dumps(side, indent=2) + "\n")
    side["_created"] = created
    return side


def _check_tree(src: Path, dst: Path, drift: list):
    for p in _entries(src):
        d = dst / p.name
        if p.is_dir():
            if not d.is_dir():
                drift.append(f"{d}: expected a composed directory")
            else:
                _check_tree(p, d, drift)
        elif not d.is_symlink() or not d.exists():
            drift.append(f"{d}: missing or dangling link")


def check(src: Path, dst: Path) -> list:
    """Re-derive everything compose promised; return the drift list (empty == the dir is what the pack says)."""
    src, dst, drift = src.resolve(), dst.resolve(), []
    side_path = dst / SIDECAR
    if not side_path.is_file():
        return [f"{dst}: no {SIDECAR} -- never composed by this tool"]
    side = _load(side_path)
    if Path(side["src"]) != src:
        drift.append(f"sidecar names a different src: {side['src']} != {src}")
    now = sha256_file(src / "config.json")
    if now != side["src_config_sha256"]:
        drift.append("the source config.json changed since composing (hash differs) -- recompose or --force")
    want = rewrite_config(_load(src / "config.json"))
    try:
        got = _load(dst / "config.json")
    except Exception as e:
        return drift + [f"{dst}/config.json unreadable: {e!r}"]
    if got != want:
        drift.append(f"{dst}/config.json is not what this pack rewrites to -- recompose or --force")
    _check_tree(src, dst, drift)
    qcfg = _load(src / "config.json").get("quantization_config") or {}
    if qcfg.get("quant_method") == "fp8" and not (src / "hf_quant_config.json").is_file() \
            and not (dst / "hf_quant_config.json").is_file():
        drift.append("hf_quant_config.json gone -- the MTP draft path reads it (G6)")
    return drift


def probe() -> int:
    """What the INSTALLED engine and tokenizer stack already know about this family. Answers G1's first half."""
    ok = 0
    try:
        import transformers as t
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING as C
        print(f"transformers {t.__version__}: 'qwen4_moe' registered: {'qwen4_moe' in C}")
    except Exception as e:
        print(f"transformers: {e!r}")
    try:
        import vllm  # noqa: F401
        from vllm.model_executor.models.registry import ModelRegistry
        archs = [a for a in ModelRegistry.get_supported_archs() if "Qwen4" in a]
        print(f"vllm: Qwen4 archs registered: {archs}")
        if "Qwen4MoeForConditionalGeneration" in archs:
            print("  -> this wheel already knows the arch: the compose bridge is optional here")
            ok = 1
    except Exception as e:
        print(f"vllm: {e!r}")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, help="the unpacked Qwen4-35B-A3B pack")
    ap.add_argument("--dst", type=Path, help="the composed bridge dir to create/refresh")
    ap.add_argument("--check", action="store_true", help="verify an existing composed dir, change nothing")
    ap.add_argument("--force", action="store_true", help="replace real files/relink wrong links in --dst")
    ap.add_argument("--probe", action="store_true", help="ask the installed vllm/transformers what they know")
    a = ap.parse_args(argv)
    if a.probe and not a.src:
        return probe()
    if not (a.src and a.dst):
        ap.error("--src and --dst are required (or --probe alone)")
    if a.check:
        drift = check(a.src, a.dst)
        for d in drift:
            print("drift:", d)
        print("check: " + ("PASS -- the composed dir is what the pack says" if not drift else f"{len(drift)} drift(s)"))
        return 0 if not drift else 2
    side = compose(a.src, a.dst, force=a.force)
    made = side.pop("_created")
    print(f"composed {a.dst}")
    print(f"  arch:  {side['original']['architectures']} -> {side['rewritten']['architectures']}")
    print(f"  model_type: {side['original']['model_type']} -> {side['rewritten']['model_type']}")
    print(f"  quantization: {side['quantization']} ({side['hf_quant_config']})")
    print(f"  wrote/refreshed: {len(made)} entries" if made else "  already composed, nothing to do")
    return 0


if __name__ == "__main__":
    sys.exit(main())
