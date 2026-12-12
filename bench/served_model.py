"""Ask the serve what to call it. No bench in this tree names a model in its own source.

Why this exists: the box switched from Qwen3.8 to SuperVL on 2026-11-18, and a dozen bench tools kept posting
`"model": "Qwen3.8"` to a serve that had stopped answering that name. A stale name in a source file fails at request
time with a 404 that reads like a server bug (`The model `Qwen3.8` does not exist.` -- vLLM does not list what it
does serve), and the tool that noticed was a bench, not the serve. The serve has always published its names on
`/v1/models`; this reads them.

Resolution order:

  MODEL=<name>                       explicit override: A/B against a second engine, a LoRA, a parked checkpoint
                                     -- CHECKED against /v1/models, see resolve()
  otherwise the FIRST id on /v1/models

What the check costs and what it saved. Measured 2026-12-12: bench/probe32.sh under the LoRA window posted the
literal `<path>` 208 times -- 32x3 + 32x2 + 16x3, exactly the eight waves -- and the engine answered
"The model `<path>` does not exist. Valid aliases: Qwen4-35B-A3B." every time
(~/logs/lora-window-q4lora2r1-20261212-080154.log, serving.py:79, NotFoundError, param='model', 404), while
`POST /v1/load_lora_adapter` appears zero times in the same log. `<path>` is a help-text placeholder (serve/native.sh's
"CHAT_TEMPLATE=<path> overrides" line, tools/lora_check.py's usage) and becomes a value the moment it reaches a
command line; nothing in the run printed the name it was about to post, and the only gate that noticed was the one
that COUNTS (`idle_cost`: "0 of 8 waves produced a number"). So an override is now read off the serve's own list.

The first id is the canonical one by construction, not by luck: vLLM builds `base_model_paths` in the order
`--served-model-name` is given, and its serving layer answers `base_model_paths[0].name` as *the* model name, so
whatever name the launcher puts first is the box's name and any later names would be aliases. This box serves exactly
one name, **SuperVL**, and deliberately no `Qwen3.8` alias: a client still sending the old string believes it is
talking to a model this box does not run, which is the same lie the standing-launch work of 2026-11-18 was meant to
end (notes/nemotron-super-vl.md).

resolve() takes either the root (`http://localhost:8080`) or a chat URL (`.../v1/chat/completions`), because the
benches carry both shapes.
"""

import json
import os
import sys
import urllib.error
import urllib.request

_TAILS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/models")


def root_of(base: str) -> str:
    """http://host:port from http://host:port/v1/chat/completions (idempotent)."""
    b = (base or "").rstrip("/")
    for t in _TAILS:
        if b.endswith(t):
            b = b[: -len(t)]
            break
    return b.rstrip("/")


def served_ids(base: str, timeout: int = 10):
    """Every model id this serve advertises, in the serve's own order."""
    root = root_of(base)
    try:
        with urllib.request.urlopen(root + "/v1/models", timeout=timeout) as r:
            data = json.loads(r.read()).get("data", [])
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SystemExit(f"{root}/v1/models is not answering ({type(e).__name__}: {e}) -- refusing to post a model "
                         f"name this process did not read from the serve. MODEL=<name> overrides the lookup.")
    return [d.get("id") for d in data if isinstance(d, dict) and d.get("id")]


def resolve(base: str, timeout: int = 10) -> str:
    """The model name to ask this serve for. Fails loudly rather than guessing a name.

    MODEL= overrides the lookup, and the override is CHECKED: a name the serve does not advertise is refused here,
    naming the ids it does advertise, instead of being posted 208 times and failing 208 times. The unreachable-serve
    case is served_ids()'s own SystemExit, which is the same rule seen from the other side -- a bench that reached no
    model should not report a number.
    """
    ids = served_ids(base, timeout=timeout)
    env = os.environ.get("MODEL")
    if env:
        if ids and env not in ids:
            raise SystemExit(
                f"MODEL={env!r} is not an id this serve advertises ({', '.join(ids)}). Refusing to post a name "
                f"nobody serves -- unset MODEL to take the first id, or name one of the above.")
        return env
    if not ids:
        raise SystemExit(f"{root_of(base)}/v1/models answered with no model ids -- MODEL=<name> overrides the lookup")
    return ids[0]


def window_of(base: str, timeout: int = 10):
    """The context window the serve itself reports, or None if its ModelCard does not carry one.

    Anything that sizes a prompt has to size it against the window the serve is actually running, not the window the
    launch was imagined with: a 36,429-token calibration prompt is ordinary on a 262,144-token launch and a 400 on
    the 32,768-token one, which is what bench/capture-cards.py hit on the Super VL launch on 2026-11-18. None is a
    legitimate answer -- an older vLLM puts no max_model_len on the card -- so this returns it instead of exiting;
    the caller decides whether it can work without one.
    """
    root = root_of(base)
    try:
        with urllib.request.urlopen(root + "/v1/models", timeout=timeout) as r:
            data = json.loads(r.read()).get("data", [])
    except (urllib.error.URLError, OSError, ValueError):
        return None
    for d in data:
        if isinstance(d, dict) and isinstance(d.get("max_model_len"), int):
            return int(d["max_model_len"])
    return None


def main(argv=None):
    """One name, asked of one serve, printed: the shell's half of the same implementation.

      served_model.py --url http://127.0.0.1:8182 [--want NAME]

    No --want: prints the name a bench would post (MODEL= wins, else the first id). --want: asserts NAME is an id,
    printing the ids either way, rc=0/1. bench/lora_window.sh uses it twice -- once against production in the
    pre-flight, so a wrong name is caught before the clock starts, and once against the arm after the adapters are
    loaded, so the gate says which names the engine actually carries.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    base, want = "http://localhost:8080", None
    i = 0
    while i < len(argv):
        if argv[i] in ("--url", "--want") and i + 1 < len(argv):
            if argv[i] == "--url":
                base = argv[i + 1]
            else:
                want = argv[i + 1]
            i += 2
        else:
            i += 1
    ids = served_ids(base)
    env = os.environ.get("MODEL")
    name = env if (env and (want is None or want == env)) else (ids[0] if ids else "")
    print("MODEL=%s" % (want or name or "<none>"))
    print("  ids on %s: %s" % (root_of(base), ", ".join(ids) or "(none)"))
    if want is not None:
        if want not in ids:
            print(f"FAIL: {want!r} is not among them")
            return 1
        print(f"  ok: {want!r} is an id this serve advertises")
    elif not name:
        print("FAIL: no name to post")
        return 1
    return 0


def served_card(base: str, timeout: int = 10):
    """(id, checkpoint path) of the first model the serve advertises.

    The path matters because a tool that counts tokens has to count them against the checkpoint that is actually
    loaded: an id from one model and a tokenizer from another mis-counts every tier without an error anywhere. vLLM's
    ModelCard carries `root` for exactly this, so it is read rather than guessed.
    """
    root = root_of(base)
    try:
        with urllib.request.urlopen(root + "/v1/models", timeout=timeout) as r:
            data = json.loads(r.read()).get("data", [])
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise SystemExit(f"{root}/v1/models is not answering ({type(e).__name__}: {e}) -- refusing to guess a "
                         f"checkpoint path.")
    for d in data:
        if isinstance(d, dict) and d.get("id"):
            return d["id"], d.get("root") or ""
    raise SystemExit(f"{root}/v1/models answered with no model cards")


if __name__ == "__main__":
    raise SystemExit(main())          # the guard has to be after main()
