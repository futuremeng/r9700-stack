#!/usr/bin/env python3
"""tests/test_vllm_compat_probe.py -- the plumbing of the vLLM compat probe, without needing a vLLM.

`tools/vllm-compat-probe.py` is the thing that says whether the plugin still attaches to the vLLM it is installed
against (notes/upstream-0.34-audit.md). Its whole value is that a reviewer can trust a row, so the parts that can
rot are tested here with the system python and no GPU:

  - every module the table names exists on disk (a renamed module must fail the test, not report a silent row);
  - every piece `register()` reaches for is in the table (the table cannot fall behind the plugin);
  - the probe subprocesses never see a device (HIP/CUDA made invisible by construction, not by hope);
  - the counting separates "patch declined" from "apply function has no true/false contract" -- conflating them
    would read as "upstream fixed it" when it only means the function returns None.

  python3 tests/test_vllm_compat_probe.py
"""
import importlib.util
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
FAILS = [0]


def ck(name, cond, extra=""):
    print(("  ok   " if cond else "  FAIL ") + name + ("" if cond else "  " + str(extra)[:400]))
    if not cond:
        FAILS[0] += 1


def load():
    spec = importlib.util.spec_from_file_location("probe", REPO / "tools" / "vllm-compat-probe.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def is_module_file(dotted: str) -> bool:
    """True if `dotted` (relative to r9700_vllm) is a module file or a package with __init__.py."""
    rel = dotted[len("r9700_vllm."):].replace(".", "/")
    base = REPO / "r9700_vllm"
    return (base / (rel + ".py")).exists() or (base / rel / "__init__.py").exists()


p = load()

# 1. the table must not name a module that is not there
missing = []
for name, mod, what in p.PIECES:
    if not is_module_file(mod):
        missing.append((name, mod))
ck("every piece in the table names a file that exists", not missing, missing)
ck("piece names are unique", len({n for n, _, _ in p.PIECES}) == len(p.PIECES))
ck("apply names only refer to pieces in the table", set(p.APPLY) <= {n for n, _, _ in p.PIECES},
     sorted(set(p.APPLY) - {n for n, _, _ in p.PIECES}))

# 2. the table must not fall behind register(): every real module file register() imports has to have a row
src = (REPO / "r9700_vllm" / "__init__.py").read_text(encoding="utf-8")
body = src.split("def register(", 1)[1]
wanted = set()
for m2 in re.finditer(r"^\s*from \.([\w.]*) import ([\w, ]+)", body, re.M):
    sub = m2.group(1)
    # the leaf names are the attachments; the module being imported *from* is covered by its own leaves
    # (`from .models import gdn` attaches r9700_vllm/models/gdn.py, not the r9700_vllm/models package)
    cands = []
    if sub and (REPO / "r9700_vllm" / (sub.replace(".", "/") + ".py")).exists():
        cands.append(sub)
    for nm in (x.strip() for x in m2.group(2).split(",")):
        nm = nm.split(" as ")[0].strip()
        if nm:
            cands.append((sub + "." if sub else "") + nm)
    for c in cands:
        # only paths that are actual module files count; `from .models import gdn` names the package too, and a
        # package is not something the table can attach
        if is_module_file("r9700_vllm." + c):
            wanted.add("r9700_vllm." + c)
# register() also does `from . import ops` / `platform` at the top level
for m2 in re.finditer(r"^\s*from \. import (\w+)", body, re.M):
    c = m2.group(1)
    if is_module_file("r9700_vllm." + c):
        wanted.add("r9700_vllm." + c)
have = {mod for _n, mod, _w in p.PIECES}
uncovered = sorted(wanted - have)
ck("register() cannot import a module the table does not cover", wanted and not uncovered,
   (len(wanted), uncovered))

# 3. no device may be visible to a probe, whatever the caller's environment said
env = p.probe_env({"HIP_VISIBLE_DEVICES": "0,1,2,3", "CUDA_VISIBLE_DEVICES": "2", "PATH": "/usr/bin"})
ck("the probe hides every card from its own subprocesses",
   env["HIP_VISIBLE_DEVICES"] == "" and env["CUDA_VISIBLE_DEVICES"] == "", env)

# 4. verdict plumbing, on modules that exist in any python
v_ok, d_ok, _ = p.run_one("_probe_json", "json", 120)
ck("a plain import reports ok", v_ok == "ok", (v_ok, d_ok))
v_bad, d_bad, _ = p.run_one("_probe_gone", "definitely_not_a_module_r9700", 120)
ck("a missing module reports FAIL with the last error line",
   v_bad == "FAIL" and "definitely_not_a_module_r9700" in d_bad, (v_bad, d_bad))

# 5. the counting must not read "returns None" as "this vLLM did not need the patch"
t = p.tally({
    "a": ("ok", "", 1.0),
    "b": ("ok, patch applied", "", 1.0),
    "c": ("ok, patch no-op", "", 1.0),
    "d": ("ok, patch ran, returns None", "", 1.0),
    "e": ("FAIL", "boom", 1.0),
    "f": ("timeout", ">180s", 1.0),
})
ck("tally counts imports, declines and no-contract separately",
   (t["total"], t["imported"], t["failed"], t["applied"], t["declined"], t["no_contract"])
   == (6, 4, 2, 1, 1, 1), t)

# 6. the --only path runs as a process and prints one parseable row, even with no vLLM installed here
r = subprocess.run([sys.executable, "tools/vllm-compat-probe.py", "--only", "ops", "--timeout", "60"],
                   capture_output=True, text=True, cwd=REPO, timeout=180)
line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else ""
ck("--only prints name<TAB>verdict<TAB>seconds", re.match(r"^ops\t(FAIL|ok|timeout)\t\d", line), repr(r.stdout[:200]))

print("failures:", FAILS[0])
sys.exit(1 if FAILS[0] else 0)
