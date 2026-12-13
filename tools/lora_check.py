#!/usr/bin/env python3
"""tools/lora_check.py -- the check, on an adapter that has not been uploaded yet.

    python3 tools/lora_check.py <path>            # a directory, a .zip or a .tar.gz
    python3 tools/lora_check.py <path> --json
    LORA_PACK=/path/to/pack python3 tools/lora_check.py <path>

Same rules as POST /api/lora/upload, because they are the same code (serve/lib/lora-store.py): rank against
--max-lora-rank, target modules against the served pack's own safetensors index, base_model_name_or_path against
the pack on disk, config and weights both present. Nothing is written and nothing is loaded -- this is the look
an operator takes at a delivered adapter before the downtime clock starts (notes/lora-injection.md §6 step 0), and
the reason a failure here costs seconds rather than a boot.

Exit: 0 every check passed, 1 a check failed, 4 the check could not run (no such path, no pack, unparseable
config). The split matters: "invalid" and "unverified" are different facts, and a tool that answered 0 for the
second would be reporting a result it never got.
"""

import argparse
import importlib.util
import json
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_store():
    spec = importlib.util.spec_from_file_location("lora_store", ROOT / "serve" / "lib" / "lora-store.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help="an adapter directory, .zip or .tar.gz")
    ap.add_argument("--json", action="store_true", help="the checks as JSON, for a machine to read")
    ap.add_argument("--engine", default=None, help="ask this engine for the served pack's root (default: "
                                                  "$LORA_ENGINE, else the env knobs alone)")
    a = ap.parse_args(argv)

    S = load_store()
    c = S.cfg()
    p = Path(a.path)
    if not p.exists():
        print(f"[BAD] no such path: {p}")
        return 4
    pack, pack_from = c["pack"], "$LORA_PACK"
    if a.engine:                                   # the engine names the model it is serving; prefer that
        got, _ = S.pack_from_engine(a.engine)
        if got:
            pack, pack_from = got, a.engine
    leaves = S.pack_leaves(pack) if pack else None

    try:
        if p.is_dir():
            files = {str(q.relative_to(p)): q.read_bytes() for q in sorted(p.rglob("*")) if q.is_file()}
            note = "directory"
        else:
            files, note = S.unpack(p.name, p.read_bytes(), c["max_bytes"])
    except (OSError, ValueError, zipfile.Error, tarfile.Error) as e:
        print(f"[BAD] cannot read {p}: {e}")
        return 4

    checks, valid = S.validate(files, leaves=leaves, max_rank=c["max_rank"], pack=pack,
                           base_strict=c["base_strict"])
    sha = S.digest(files)

    if a.json:
        print(json.dumps({"path": str(p), "sha256": sha, "bytes": sum(len(v) for v in files.values()),
                          "files": sorted(files), "pack": str(pack) if pack else None,
                          "pack_source": pack_from, "valid": valid, "checks": checks}, indent=2))
        return 0 if valid else 1

    print(f"{p}  {sum(len(v) for v in files.values()) / 1048576:.2f} MiB, {len(files)} file(s)"
          + (f" ({note})" if note else ""))
    print(f"  sha256 {sha}")
    print(f"  pack: {pack if pack else 'NOT CHECKED (set LORA_PACK, or pass --engine http://127.0.0.1:8180)'}")
    for ch in checks:
        # WARN FIRST. Reading `ok` first printed [BAD] for a check that had already said "this warns and does not
        # refuse", which is the same lie in a different colour: the base mismatch on the real q4m32 adapter answered
        # [BAD] ... REFUSED while validate() called it valid (measured 2026-12-13, arm lora-armreal2).
        mark = ("warn" if (ch["ok"] is None or ch["warn"]) else
                ("BAD" if ch["ok"] is False else "ok "))
        print(f"  [{mark}] {ch['check']}: {ch['detail']}")
    if not valid:
        print("REFUSED: a check failed. Booting it would fail late -- the rank, the target modules, or the bytes of "
              "a safetensors header the engine could not read.")
        return 1
    print("PASSES. Uploading it: curl -F name=<adapter> -F file=@<this> http://127.0.0.1:8080/api/lora/upload")
    return 0


if __name__ == "__main__":
    sys.exit(main())