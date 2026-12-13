#!/usr/bin/env python3
"""serve/lib/lora-store.py -- the upload, the check, and the de-duplication, in one place.

Why a file rather than code inside serve/webui.py: the same rules have two callers. The pages sidecar answers
POST /api/lora/upload (do_POST's other non-relayed endpoint, beside /api/notify), and tools/lora_check.py runs the
check over an adapter that has not been uploaded yet -- the delivered course adapter's first look, which notes/
lora-injection.md §6 step 0 wants BEFORE the downtime clock starts. Loaded the way lib/percept-usage.py is, with
importlib, because the name has a dash in it.

WHAT IT STORES, and why it is content-addressed. The requirement was de-duplication: the same adapter arrives
twice (re-trained, re-zipped from the training box, uploaded by two people) and must not become two copies.

    $LORA_DIR/.store/<sha256>/     the files, extracted and validated, addressed by content
    $LORA_DIR/<name> -> .store/<sha256>   one symlink per name, which is what lora_path can point at

The digest is taken over the EXTRACTED set -- sorted (relative path, bytes) -- and not over the archive. That
choice is the whole point: the same adapter zipped twice, in a different member order, with different timestamps
and different zip metadata, is the same adapter, and hashing the archive would call them different. The cost of
hashing the extracted set is one pass over the bytes; the adapters are tens of megabytes.

A name is a symlink and never a copy, so two names over one adapter cost nothing, and re-pointing a name at a
new digest is an os.replace of the link -- a reader either sees the old adapter or the new one, never a half.
The digests no name points at are pruned on repoint and on unload; GET /api/lora lists what is left as orphans
rather than deleting them, because an orphan is a fact about a request somebody made.

WHY THE CHECK RUNS AFTER THE UPLOAD AND NOT INSTEAD OF IT. Every failure this stack can predict about an adapter
is visible in its config -- rank over the launch line's --max-lora-rank, a target module the served pack has no
layer for, a base_model_name_or_path that is not the served model -- while the ones it cannot predict (does this
quantised pack actually accept the LoRA path?) only answer at load. So: store, check, and LOAD ONLY IF THE CHECK
PASSES. A broken adapter is kept, because the operator has the bytes and may want to look, and the reply says
which half failed. What it must not do is hand the engine an adapter that failed its own check and then report
200 -- the same shape as a tool that reports a number it never asked the model for.

Knobs: LORA_DIR (default ~/models/lora), LORA_LEDGER (~/logs/lora-uploads.jsonl), LORA_MAX_MB (512),
LORA_MAX_RANK (64, what serve/native.sh passes as --max-lora-rank), LORA_PACK (the served model dir; when unset
the engine's /v1/models root is used, and when that fails too the target-module check reports "not checked"
rather than passing silently).
"""

import hashlib
import io
import json
import os
import re
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

STORE = ".store"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ARCHIVES = (".zip", ".tar.gz", ".tgz")
CONFIG_NAME = "adapter_config.json"
WEIGHT_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".weight", ".bias")


def cfg(env=None):
    """The knobs, read per call rather than at import: a test sets the environment between two calls."""
    e = os.environ if env is None else env
    home = Path.home()
    return {
        "root": Path(e.get("LORA_DIR") or home / "models" / "lora"),
        "ledger": Path(e.get("LORA_LEDGER") or home / "logs" / "lora-uploads.jsonl"),
        "max_bytes": int(e.get("LORA_MAX_MB") or 512) * 1024 * 1024,
        "max_rank": int(e.get("LORA_MAX_RANK") or 64),
        "pack": Path(e["LORA_PACK"]) if e.get("LORA_PACK") else None,
        "engine": (e.get("LORA_ENGINE") or "http://127.0.0.1:8180").rstrip("/"),
        "timeout": float(e.get("LORA_LOAD_TIMEOUT") or 120.0),
        "base_strict": (e.get("LORA_BASE_STRICT") or "0") not in ("", "0", "false", "False"),
    }


def store_dir(root, c=None):
    return Path(root) / STORE


def bad_name(name):
    """Why this is not a usable adapter name, or None. The name becomes a path, so it may not travel."""
    if not name:
        return "no name= field; POST /api/lora/upload takes name=<adapter> plus file=<zip or adapter files>"
    if not NAME_RE.match(name):
        return (f"name {name!r} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}} -- it becomes "
                f"{os.path.join(str(store_dir(Path('.store').parent).parent), name)}, so a slash, a dotfile or a "
                f"space is a path the caller chose")
    return None


# -- the bytes in --------------------------------------------------------------------------------------------


def unpack(filename, data, cap):
    """(files, note): {relative path -> bytes} from one upload part, or a refusal.

    An archive is unwrapped rather than merely extracted: PEFT's save_pretrained zipped up often carries the
    adapter's own directory above the two files, and the path vLLM wants is the directory holding
    adapter_config.json. When every member sits under one top-level directory AND adapter_config.json is below it,
    that directory is stripped and the note says so -- otherwise the nested layout would be published and the
    load would fail on a path nobody wrote down.
    """
    files, note = {}, ""
    fn = (filename or "").lower()
    if data is None:
        raise ValueError("empty part")
    if fn.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                files[_safe_rel(info.filename)] = z.read(info)
    elif fn.endswith(".tar.gz") or fn.endswith(".tgz"):
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            for m in t.getmembers():
                if not m.isfile():
                    continue                      # a symlink or device member is a second way to travel
                files[_safe_rel(m.name)] = t.extractfile(m).read()
    else:
        files[Path(filename or "part.bin").name] = data
    total = sum(len(v) for v in files.values())
    if total > cap:
        raise ValueError(f"{total / 1048576:.1f} MiB of files is over the {cap // 1048576} MiB cap "
                         f"(LORA_MAX_MB); nothing was stored")
    stripped = _strip_top(files)
    if stripped is not None and stripped != files:
        files, note = stripped, f"unwrapped one top-level directory"
    return files, note


def _safe_rel(name):
    """A member's relative path, refusing the two ways a member escapes: absolute, and .. segments."""
    p = Path(name)
    if p.is_absolute() or name.startswith("/"):
        raise ValueError(f"member {name!r} is absolute; refusing -- extract under a directory, not to one")
    parts = [x for x in p.parts if x not in ("", ".")]
    if any(x == ".." for x in parts):
        raise ValueError(f"member {name!r} climbs out with '..'; refusing")
    return str(Path(*parts))


def _strip_top(files):
    """The files with one shared top-level directory removed, if adapter_config.json lives below it."""
    tops = {k.split("/", 1)[0] for k in files if "/" in k}
    if len(tops) != 1 or not files:
        return files
    top = tops.pop()
    below = {k[len(top) + 1:]: v for k, v in files.items() if k.startswith(top + "/")}
    if CONFIG_NAME in below:
        return below
    return files


def digest(files):
    """sha256 over the extracted set: sorted (path, length, bytes). Length is framed in, so two files whose
    bytes abut cannot produce the digest of a third."""
    h = hashlib.sha256()
    for rel in sorted(files):
        b = files[rel]
        h.update(rel.encode("utf-8") + b"\0" + len(b).to_bytes(8, "big") + b"\0" + b)
    return h.hexdigest()


# -- the check -----------------------------------------------------------------------------------------------


def pack_leaves(model_dir):
    """The leaf names of the served pack's linears, from its safetensors index, or None.

    The index is the honest source rather than a hand-written list: it is what the weights were written under, so
    a target module absent from it is absent from the pack and not from somebody's notes. A key's leaf is the
    component before the weight/bias/scale suffix, which is what a LoRA target is matched against.
    """
    idx = Path(model_dir) / "model.safetensors.index.json"
    if not idx.exists():
        return None
    try:
        keys = json.loads(idx.read_text()).get("weight_map", {})
    except (OSError, ValueError):
        return None
    leaves = set()
    for k in keys:
        for suf in WEIGHT_SUFFIXES:
            if k.endswith(suf):
                k = k[: -len(suf)]
                break
        if k:
            leaves.add(k.rsplit(".", 1)[-1])
    return leaves or None


def safetensors_header(blob):
    """(header, reason) -- the bytes vLLM's own loader reads first: a little-endian u64 header length, then JSON.

    Measured 2026-12-12 16:56 (window q4lora4s3): tools/lora_check.py PASSed ~/models/lora/smoke_probe, whose
    adapter_model.safetensors is 128 bytes of 'ORSAKE_FAKE...' text; the window booted it and died in
    init_static_loras with "Call to add_lora method failed: Worker failed with error 'Error while deserializing
    header: header too large'". The check had looked at the FILE LIST and never at the bytes, so the only thing
    between a fake book and a dead boot was a boot. Read here, the same failure costs seconds.
    """
    import struct
    n = len(blob)
    if n < 8:
        return None, f"header too short: the file is {n} bytes, a header length alone is 8"
    hlen = struct.unpack_from("<Q", blob, 0)[0]
    if hlen > n - 8:
        return None, f"header too large: the u64 says {hlen}, the file is {n} bytes (vLLM: 'header too large')"
    try:
        hdr = json.loads(blob[8:8 + hlen].decode("utf-8", "replace"))
    except ValueError as e:
        return None, f"the header's first {min(hlen, 64)} bytes are not JSON: {e}"
    if not isinstance(hdr, dict):
        return None, f"the header is {type(hdr).__name__}, not an object"
    tensors = {k: v for k, v in hdr.items() if isinstance(v, dict) and "data_offsets" in v}
    if not tensors:
        return None, f"the header names no tensors (keys: {list(hdr)[:4]})"
    data_at, data_len = 8 + hlen, n - 8 - hlen
    over = []
    for k, v in tensors.items():
        off = v.get("data_offsets") or [0, 0]
        if off[0] < 0 or off[1] > data_len or off[0] > off[1]:
            over.append(k)
    if over:
        return None, f"{len(over)} tensor(s) reach past the data region ({data_len} bytes): {sorted(over)[:4]}"
    return tensors, None


def validate(files, leaves=None, max_rank=64, pack=None, base_strict=False):
    """(checks, valid). Every check says what it looked at, including the ones that could not look."""
    checks = []

    def add(name, ok, detail, warn=False):
        """One check. ok stays None when the check could not look, rather than becoming False: "cannot verify"
        and "failed" are different facts, and bool(None) is the first way a tool loses that distinction."""
        checks.append({"check": name, "ok": (None if ok is None else bool(ok)), "warn": bool(warn),
                       "detail": detail})
        return ok

    cfg_key = next((k for k in files if k.endswith(CONFIG_NAME)), None)
    sa = sorted(k for k in files if k.endswith(".safetensors"))
    if not sa:
        add("weights", False, f"no .safetensors among {sorted(files) or 'nothing'}; vLLM needs the deltas")
        return checks, False
    add("weights", True, f"{len(sa)} safetensors file(s): {sa[:3]}")
    bad_hdr = []
    n_ten = 0
    for k in sa:
        tensors, why = safetensors_header(files[k])
        if tensors is None:
            bad_hdr.append(f"{k}: {why}")
        else:
            n_ten += len(tensors)
    if bad_hdr:
        add("header", False, "; ".join(bad_hdr)[:300]
            + " -- vLLM reads this at boot (init_static_loras) and the boot DIES, so this is fatal, not a warning")
        return checks, False
    add("header", True, f"{len(sa)} file(s) read, {n_ten} tensor(s) inside their data region"
                        + (f": {[k for k in sa]}" if len(sa) <= 3 else ""))
    if cfg_key is None:
        add("config", False, f"no {CONFIG_NAME} among {sorted(files)}")
        return checks, False

    try:
        c = json.loads(files[cfg_key].decode("utf-8", "replace"))
    except ValueError as e:
        add("config", False, f"{cfg_key} does not parse: {e}")
        return checks, False
    add("config", True, f"{cfg_key}, peft format")

    r = c.get("r")
    ok_r = isinstance(r, int) and 0 < r <= max_rank
    add("rank", ok_r, f"r={r} against --max-lora-rank {max_rank}"
                      + ("" if ok_r else " -- boot with LORARANK=<r> or re-train; vLLM refuses the larger"))

    targets = c.get("target_modules")
    if isinstance(targets, str):
        targets = [t.strip() for t in targets.split(",") if t.strip()]
    targets = targets or []
    if not add("targets", targets, f"target_modules: {targets[:6]}{'...' if len(targets) > 6 else ''}"):
        return checks, False
    if leaves is None:
        add("pack", None, "target modules NOT CHECKED -- no pack index (set LORA_PACK, or boot the engine so "
                          "/v1/models names its root)", warn=True)
    else:
        unknown = [t for t in targets if t.rsplit(".", 1)[-1] not in leaves]
        add("pack", not unknown, f"{len(targets) - len(unknown)}/{len(targets)} targets are layers of the served "
                                 f"pack ({len(leaves)} leaves)" + (f"; UNKNOWN: {unknown[:6]}" if unknown else ""))

    # WHAT THE BASE STRING IS, MEASURED 2026-12-13 (arm lora-armreal2, ~/logs/setup-053924.log). The real q4m32
    # adapter (r=32, alpha 64, 500 tensors, sha256 43aa8748...0e4a29) names /mnt/data/models/Qwen4-35B-A3B-uncensored-bf16
    # (corrected 2026-12-13: this comment and notes §13f both quoted "Qwen4-35B-Abliterated-bf16"; the string in
    # adapter_config.json, and the one lora_check.py printed, is "Qwen4-35B-A3B-uncensored-bf16". The mismatch it
    # describes is unchanged -- the served pack is .../Qwen4-35B-A3B-FP8-Abliterated-shim.)
    # while this box serves .../Qwen4-35B-Abliterated-shim. vLLM LOADED it anyway -- "Loaded new LoRA adapter: name
    # 'q4real'" at serving.py:226 -- and it CHANGED THE OUTPUT: model=Qwen4-35B-A3B answered " Paris, and the capital
    # of Spain is Madrid..." at logprob -1.191503, model=q4real answered " Paris, a city of 2.1 million people..." at
    # -0.696975, same prompt, temperature 0. The reason is that nothing on the --lora-modules path reads the string:
    # lora/peft_helper.py:176-208 (from_local_dir, validate_legal) takes r, rank_pattern and bias only, and the one
    # place that compares it -- plugins/lora_resolvers/filesystem_resolver.py:38 -- is consulted when resolving a NAME
    # through a resolver, not when the launch line already gave name=path. So a mismatch is a PROVENANCE fact, not a
    # refusal: it warns by default and refuses only under LORA_BASE_STRICT=1, where an operator who trained against a
    # different model wants the guard back. Refusing it outright cost this stack its first real adapter.
    base = c.get("base_model_name_or_path") or ""
    if pack is not None and base.startswith("/"):
        same = Path(base).resolve() == Path(pack).resolve()
        _bdetail = (f"base_model_name_or_path={base}" + ("" if same else
                  f", served pack is {pack} -- vLLM loads it anyway (peft_helper.py:176-208 reads r/bias only; the"
                  " comparison lives in filesystem_resolver.py:38, off the --lora-modules path), so this is"
                  " provenance, not a refusal"
                  + (" -- LORA_BASE_STRICT=1 makes it one" if not base_strict else
                     " -- refused because LORA_BASE_STRICT=1")))
        add("base", same, _bdetail, warn=not (same or base_strict))
    else:
        add("base", True, f"base_model_name_or_path={base or '(unset)'}"
                          + ("" if base.startswith("/") else " -- a hub id or unset, so nothing to compare"),
            warn=not base.startswith("/"))

    alpha = c.get("lora_alpha")
    add("alpha", alpha is not None, f"lora_alpha={alpha}" + ("" if alpha is not None else " (PEFT default applies)"),
        warn=alpha is None)
    # A check that WARNS has already said what it means, so it does not also refuse: `ok` stays the fact (the base
    # strings DO differ) and `valid` reads past it. Refusing on top of the warning is how a provenance fact became
    # the refusal that cost this stack its first real adapter (see the base check above).
    valid = all(ch["ok"] for ch in checks if ch["ok"] is not None and not ch["warn"])
    return checks, valid


# -- the store -----------------------------------------------------------------------------------------------


def names(root):
    """{name -> sha256} for every name in the root, from where its symlink points.

    A symlink to a directory satisfies is_dir(), so the symlink has to be asked about FIRST: testing the directory
    case first made every name come back None, which is the de-duplication's whole claim read as false.
    """
    root = Path(root)
    out = {}
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        if p.name.startswith("."):
            continue
        if p.is_symlink():
            out[p.name] = p.resolve().name
        elif p.is_dir() and p.name != STORE:
            out[p.name] = None                  # a real directory: published by hand, not by this store
    return out


def publish(root, sha, files):
    """Extract to <root>/.store/<sha> atomically. An existing digest is left alone: same bytes, same directory."""
    root, store = Path(root), store_dir(Path(root))
    store.mkdir(parents=True, exist_ok=True)
    dest = store / sha
    if dest.exists():
        return dest, False
    tmp = store / f"{sha}.tmp-{os.getpid()}-{time.time_ns()}"
    tmp.mkdir(parents=True)
    try:
        for rel, b in files.items():
            p = tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        (tmp / ".r9700-digest").write_text(sha + "\n")
        os.replace(tmp, dest)                    # same filesystem, so the publish is a rename
    finally:
        if tmp.exists():
            for p in sorted(tmp.rglob("*"), reverse=True):
                p.rmdir() if p.is_dir() else p.unlink()
            tmp.rmdir()
    return dest, True


def link(root, name, sha):
    """Point <root>/<name> at <root>/.store/<sha>, replacing whatever it was in one rename."""
    root, store = Path(root), store_dir(Path(root))
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    tmp = root / f".{name}.link-{os.getpid()}-{time.time_ns()}"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(store / sha)
    os.replace(tmp, dest)                        # os.replace over a symlink repoints it; readers see one or the other
    return dest


def referenced(root):
    """The digests some name still points at."""
    return {sha for sha in names(root).values() if sha}


def prune(root, keep=()):
    """Delete stored digests no name points at. Returns what went, newest last."""
    root, store = Path(root), store_dir(Path(root))
    used = referenced(root) | set(keep)
    gone = []
    if not store.is_dir():
        return gone
    for p in sorted(store.iterdir()):
        if not p.is_dir() or p.name in used or p.name.endswith(".link") or ".tmp-" in p.name:
            continue
        gone.append(p.name)
        for f in sorted(p.rglob("*"), reverse=True):
            f.rmdir() if f.is_dir() else f.unlink()
        p.rmdir()
    return gone


def put(root, name, files, leaves=None, max_rank=64, pack=None, engine=None, load=True, timeout=120.0,
        ledger=None, note=""):
    """Store, check, and (when the check passes and load is asked for) hand the engine its path."""
    c = cfg()
    root = Path(root or c["root"])
    before = names(root).get(name)
    sha = digest(files)
    dest, published = publish(root, sha, files)
    link(root, name, sha)
    pruned = prune(root)                         # after the link: the digest the name left is unreferenced by now,
                                                 # and any OTHER name still on it is in referenced() already
    checks, valid = validate(files, leaves=leaves, max_rank=max_rank, pack=pack, base_strict=c["base_strict"])

    loaded, code, body, why = None, None, "", ""
    if not load:
        why = "load=0; the adapter is stored and checked but not loaded"
    elif not valid:
        bad = [ch["check"] for ch in checks if ch["ok"] is False]
        why = f"the check failed ({', '.join(bad)}), so the engine was not asked"
    else:
        rep = engine_load(engine or c["engine"], name, str(root / name), timeout)
        code, body = rep["code"], rep["body"]
        loaded = code == 200
        why = "" if loaded else (f"the engine answered {code}: {body[:200]}" if code
                                 else f"the engine did not answer: {body[:200]}")

    row = {"at": int(time.time()), "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "sha256": sha,
           "bytes": sum(len(v) for v in files.values()), "files": sorted(files), "published": published,
           "shared": (not published) and before != sha,
           "replaced": before if before != sha else None, "pruned": pruned, "deduped": before == sha,
           "valid": valid, "checks": checks, "loaded": loaded, "engine": code, "engine_body": body[:400],
           "why": why, "note": note}
    # deduped says THIS NAME already held these bytes; shared says the bytes were already stored under some other
    # name. Without the second word, a zip and a two-part upload of the same adapter both answer published=false
    # and deduped=false, which reads as "not published, not de-duplicated" -- the opposite of what happened.
    if ledger:
        ledger_append(ledger, row)
    return row


def ledger_append(path, row):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def listing(root, leaves=None, max_rank=64, pack=None):
    """What is on disk, per name, with its check re-run: the page and the operator's `ls` read the same code."""
    root = Path(root)
    c = cfg()
    out = []
    for name, sha in sorted(names(root).items()):
        row = {"name": name, "sha256": sha, "loaded_here": None}
        if sha:
            d = store_dir(root) / sha
            row["files"] = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()
                                  and not p.name.startswith(".r9700"))
            row["bytes"] = sum(p.stat().st_size for p in (d).rglob("*") if p.is_file())
            row["stored_at"] = int(d.stat().st_mtime)
            try:
                files = {k: (d / k).read_bytes() for k in row["files"]}
            except OSError:
                files = {}
            checks, valid = (validate(files, leaves=leaves, max_rank=max_rank, pack=pack,
                                      base_strict=c["base_strict"])
                             if files else ([], False))
            row["valid"], row["checks"] = valid, checks
        else:
            row["valid"], row["checks"] = None, []
            row["note"] = "a directory, not this store's symlink"
        out.append(row)
    orph = sorted(p.name for p in store_dir(root).glob("*")
                  if p.is_dir() and p.name not in referenced(root) and ".tmp-" not in p.name)
    return {"root": str(root), "names": out, "orphans": orph}


# -- the engine ----------------------------------------------------------------------------------------------


def engine_load(url, name, path, timeout=120.0):
    """POST /v1/load_lora_adapter. Returns {code, body} with code None when nothing answered.

    The route only exists when the serve was booted with --enable-lora (plus
    VLLM_ALLOW_RUNTIME_LORA_UPDATING, which serve/native.sh exports with LORA=1). Without it the engine answers
    404 {"detail":"Not Found"} -- measured on this box 2026-12-12 -- and the caller must say so rather than
    report an upload as a load.
    """
    body = json.dumps({"lora_name": name, "lora_path": path}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/load_lora_adapter", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return {"code": r.status, "body": r.read().decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        return {"code": e.code, "body": e.read().decode("utf-8", "replace")}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"code": None, "body": f"{type(e).__name__}: {e}"}


def engine_unload(url, name, timeout=120.0):
    body = json.dumps({"lora_name": name}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/v1/unload_lora_adapter", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return {"code": r.status, "body": r.read().decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        return {"code": e.code, "body": e.read().decode("utf-8", "replace")}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"code": None, "body": f"{type(e).__name__}: {e}"}


def pack_from_engine(url, timeout=10.0):
    """The served pack's root, from /v1/models -- so the check compares against the model actually being served."""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None, None
    for m in data.get("data", []):
        if m.get("root"):
            return Path(m["root"]), m.get("id")
    return None, None