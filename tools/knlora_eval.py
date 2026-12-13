#!/usr/bin/env python3
"""The KnowledgeLora eval, wired and waiting: name what is missing, or ask the harness for its own line.

Why this exists (notes/lora-injection.md §13g). The real q4m32 adapter is on this box and it moves
every generation asked of it, but the五臂 comparison -- `KnowledgeLora/eval/run_eval.py` against the
baseline `verdicts_q4.jsonl` -- cannot run here, because neither input is reachable:

    ssh jiulu@192.168.1.100            -> Permission denied (publickey,password)
    git clone https://gitea.jiulultd.com/jiulultd/KnowledgeLora.git
                                       -> gnutls_handshake() failed (the name does not resolve)
    git ls-remote git@github.com:{futuremeng,jiulultd}/KnowledgeLora.git
                                       -> ERROR: Repository not found.

So the harness's CLI is known only from what this repo recorded about it (§5: `--vllm`, `--base`, its own
题集 and语料). This tool refuses to guess that CLI. It does two things instead:

  * with the files ABSENT it names each one, where it would land, and how to get it here -- exit 2;
  * with them PRESENT it runs `run_eval.py --help` and prints the harness's own flags next to the
    engine this box serves, so the command is assembled from the product rather than from memory.

Knobs (all read per call):
  KL_EVAL_DIR   where the harness lives            default $HOME/data/knlora-eval
  KL_VLLM       the vllm entrypoint to hand it     default $HOME/venv-r9700/bin/vllm
  KL_BASE       the served pack (--base)           default $HOME/models/Qwen4-35B-Abliterated-shim
  KL_PORT       the engine to point it at          default 8180 (production's door)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def cfg() -> dict:
    home = os.environ.get("HOME") or str(Path.home())
    return {
        "dir": Path(os.environ.get("KL_EVAL_DIR") or f"{home}/data/knlora-eval"),
        "vllm": os.environ.get("KL_VLLM") or f"{home}/venv-r9700/bin/vllm",
        "base": os.environ.get("KL_BASE") or f"{home}/models/Qwen4-35B-Abliterated-shim",
        "port": os.environ.get("KL_PORT") or "8180",
    }


# (path under KL_EVAL_DIR, what it is, where it lives today)
NEED = [
    ("eval/run_eval.py", "the五臂 harness (owns the题集, the判分器, TTFT)",
     "100:/mnt/data/github/knlora-exp (KnowledgeLora repo, gitea jiulultd/KnowledgeLora)"),
    ("data/eval_questions.json", "the题集 -- do not author a second one here",
     "same repo, KnowledgeLora/data"),
    ("data/authored_items.jsonl", "the authored语料 the adapters were trained on",
     "same repo, KnowledgeLora/data"),
    ("verdicts_q4.jsonl", "the BASELINE verdicts the adapter is scored against",
     "100, wherever their q4 run wrote it"),
]


def missing(c: dict) -> list[tuple[str, str, str]]:
    out = []
    for rel, what, where in NEED:
        p = c["dir"] / rel
        if not p.is_file():
            out.append((rel, what, where))
    return out


def main(argv: list[str]) -> int:
    c = cfg()
    miss = missing(c)

    print("KL_EVAL_DIR=%s" % c["dir"])
    if miss:
        print("\nMISSING %d of %d -- the eval cannot run on this box yet:\n" % (len(miss), len(NEED)))
        for rel, what, where in miss:
            print("  [ ] %-26s %s" % (rel, what))
            print("      would land at: %s" % (c["dir"] / rel))
            print("      lives today at: %s" % where)
        print("\nAny one of these gets it here:")
        print("  a) push KnowledgeLora where this box can read it -- github.com/futuremeng works")
        print("     (this repo's own remote), gitea.jiulultd.com does not resolve from 120;")
        print("  b) scp the four paths onto 120 under KL_EVAL_DIR;")
        print("  c) give this box a key on jiulu@192.168.1.100 (ssh-copy-id) and copy from there.")
        print("\nVERDICT: eval NOT RUN -- %d input(s) absent, nothing was scored." % len(miss))
        return 2

    harness = c["dir"] / "eval/run_eval.py"
    print("\nPRESENT: all %d inputs." % len(NEED))
    for rel, what, _ in NEED:
        p = c["dir"] / rel
        print("  [x] %-26s %8d B" % (rel, p.stat().st_size))

    print("\nthe harness's own flags (asked, not remembered):")
    try:
        r = subprocess.run([sys.executable, str(harness), "--help"], capture_output=True, text=True,
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        print("  [BAD] --help never answered: %s" % e)
        return 3
    if r.returncode != 0:
        print("  [BAD] --help answered rc=%d" % r.returncode)
        for line in (r.stderr or r.stdout).strip().splitlines()[-6:]:
            print("        %s" % line)
        return 3
    for line in r.stdout.strip().splitlines():
        print("  %s" % line)

    print("\nthe engine this box serves, for the flags above to point at:")
    print("  --vllm %s" % c["vllm"])
    print("  --base %s" % c["base"])
    print("  port   http://127.0.0.1:%s   (adapter q4real is at %s)"
          % (c["port"], Path.home() / "data/knlora-adapters/q4m32"))
    print("\nVERDICT: harness present -- assemble the command from its own flags above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
