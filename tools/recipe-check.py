#!/usr/bin/env python3
"""Is the live serve on THIS tree's production recipe, or on a config a test changed?

    tools/recipe-check.py            # asks the live serve on :8080
    tools/recipe-check.py URL        # any serve
    tools/recipe-check.py --json     # machine-readable verdict

Why this exists. Measuring things on this box needs config changes -- today it was `PREFIX_CACHE=1` to price the
prefix cache -- and a test config left running is worse than no measurement: every number the Monitor then shows
belongs to a machine that is not the one the recipe describes. The launcher already prints the exact command it
would run (`DRY=1`), and the serve publishes what it is ACTUALLY running (`GET /api/status`: the engine's own
`config` block plus the `launch` line the wrapper wrote). This tool puts those two side by side and answers one
question in one command: 改回来没有.

It does not keep its own copy of the defaults, because a copied default goes stale the day the script changes.
The production truth is obtained by asking the launcher itself, in its no-launch mode.
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAUNCHER = HERE.parent / "serve" / "native.sh"

# The knobs that change what a measured number means. Deliberately not everything: `--host` or the model path
# being different is an operational fact, not a measurement-config fact, and this tool should stay boring enough
# to be run reflexively.
# (flag in the launcher's line, key in the recipe meta file, type, key in the engine's own config block or None).
# Which source answers which knob is not decoration: the engine publishes `cache_dtype` but NOT max_model_len or
# max_num_seqs (README records the trap where a requested context comes back silently smaller, and only the
# request-vs-usage comparison catches that), so the recipe file answers those and the engine answers what it
# really enabled. No default value appears in this file on purpose: production is whatever the launcher says.
TRUTH = {
    "max_model_len": ("--max-model-len", "maxlen", int, None),
    "max_num_seqs": ("--max-num-seqs", "nseq", int, None),
    "max_num_batched_tokens": ("--max-num-batched-tokens", "nbt", int, None),
    "kv_cache_dtype": ("--kv-cache-dtype", "kvdtype", str, "cache_dtype"),
}
BOOLS = {"enable_prefix_caching": ("--no-enable-prefix-caching", "prefix_cache")}
JSON_FLAGS = ("--speculative-config", "--compilation-config", "--override-generation-config")

# The environment is part of the recipe too. Half of this stack's switches are `R9K_*` names that decide WHICH
# KERNEL RUNS -- they change what a measured number means without appearing anywhere in the engine's measured
# config. Measured on 2026-11-04: this tool answered "PRODUCTION recipe" for a launch whose gate kernel was
# switched by `R9K_ROUTER_MAX_M=4`, correctly and uselessly. So the launcher prints its env block
# (`ENVRECIPE=1`), records it in the recipe file as `env`, the serve publishes its own (whitelisted) environment
# in `/api/status`, and the three are compared here.
ENV_NS = re.compile(r"^(R9K_|R9700_)")
# ... except the Monitor's own plumbing. R9K_WEB_* and R9700_WEBUI_* decide where a page listens and which journal
# it appends to; they do not change what the engine measures, and the launcher exports them for the page after the
# recipe file is written, so comparing them would report a difference that is only the order of the script.
# R9K_FLEET and R9K_GATE_URL are the same class one script over: serve/webui.sh:60-61 sets both from this box's
# port map (`$(r9k_sidecar_state)` and the DOOR port), no launcher sets them, and neither decides which kernel runs.
# Measured 2026-12-12 on a healthy box: the env of the process that ANSWERED /api/status is the pages sidecar's
# (pid 2510646, webui.py --port 8181), so those two names arrived on the live side only, and the gate reported
# "2 environment knob(s) differ ... env:R9K_FLEET: this tree says None, the live serve says engine=/v1/embeddings=
# http://127.0.0.1:8091/state.json,..." -- a deviation between two SCRIPTS, not between a tree and a serve, and
# rc=1 out of a box that was fine. The exclusion is per name rather than a harvest of webui.sh's env: the live side
# is whatever process answered, which on this box is the page and on an engine-only box is the engine, and a name
# the tree never sets cannot be a deviation on one and a match on the other. (The `.+` is not decoration: a bare
# `R9K_WEB_` inside an anchored alternation stopped matching R9K_WEB_BIND at all, and the very next run traded two
# false deviations for a third -- R9700_WEBUI_JOURNAL -- instead of removing them.)
ENV_PAGE = re.compile(r"^(R9K_WEB_.+|R9700_WEBUI_.+|R9K_FLEET|R9K_GATE_URL)$")
# Same rule the page uses: a name that looks like a credential is compared for presence only, and its value never
# reaches this tool's output.
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASS|CRED|AUTH", re.I)
# Names the launcher either defaults or reads from the operator's shell. Asking for the PRODUCTION truth with any
# of them still set would make "production" depend on who typed the command -- the same reason this file keeps no
# copied defaults.
OPERATOR_KNOBS = ("MAXLEN", "NSEQ", "NBT", "UTIL", "KVDTYPE", "MTP", "PREFIX_CACHE", "CGSIZES", "EXTRA",
                  "EAGER", "AITER", "HWQ", "MWAITX", "OFFLOAD_GB", "ATTN", "REASONING", "TOOLCALL", "FORCE",
                  # MM chooses a launch FLAG, so an ambient MM=1 in the shell that asks the question must not move
                  # the production answer any more than an ambient NBT would. MM_DEFAULT is on the list because it is
                  # the knob that decides what an unset MM means -- and the About page now quotes that default from
                  # the recipe, so it has to be a knob the gate can see, not a second place to drift.
                  "MM", "MM_DEFAULT", "MM_IMAGE", "MM_VIDEO", "MM_MAX_PIX", "MM_MIN_PIX", "MM_EMBEDS",
                  "MM_TP_MODE",
                  # MAX_NEW_TOKENS is on the list for the same reason NBT is: it is a clamp applied to every request
                  # that sends no max_tokens, so a serve left running from a probe of it changes the meaning of every
                  # token count the Monitor shows while its engine config looks exactly like production.
                  "MAX_NEW_TOKENS",
                  # LORA* choose launch FLAGS the same way MM does: an ambient LORA=1 in the shell that asks the
                  # question must not move the production answer.
                  "LORA", "LORA_MODULES", "LORAS", "LORARANK", "LORACPU")


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not ENV_NS.match(k) and k not in OPERATOR_KNOBS}
    env.update(extra or {})
    return env


def production_args():
    """The command the launcher in THIS checkout would run, with no test env set.

    `FORCE=1` only to get past the "GPUs are busy" guard: DRY exits before launching anything. The parent
    environment supplies HOME (the launcher derives $VENV and $LOG from it), so the printed line is the real one.
    """
    r = subprocess.run(["bash", str(LAUNCHER)],
                       env=clean_env({"DRY": "1", "FORCE": "1"}),
                       capture_output=True, text=True, timeout=60)
    line = next((l for l in (r.stdout + r.stderr).splitlines() if l.startswith("launch:")), "")
    return line[len("launch:"):].strip()


def parse_args(cmd):
    """(--flag value) pairs and bare flags of a launch line.

    The launcher echoes its ARGS array unquoted, so a JSON value arrives spread over several words: those two
    flags are read brace-balanced off the raw line instead of token by token.
    """
    out, flags = {}, set()
    for flag in JSON_FLAGS:
        m = re.search(re.escape(flag) + r"\s+(\{.*?\})", cmd)
        if m:
            out[flag] = m.group(1)
    toks = cmd.split()
    i = 0
    while i < len(toks):
        tk = toks[i]
        if tk.startswith("--"):
            if tk in out:                                     # consumed above; skip its pieces
                i += 1
                while i < len(toks) and not toks[i].startswith("--"):
                    i += 1
                continue
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt.startswith("--") or nxt == "":
                flags.add(tk)
                i += 1
            else:
                out[tk] = nxt
                i += 2
        else:
            i += 1
    return out, flags


def compare(cmd, config, meta, live_cmd=""):
    """-> [{key, production, engine, meta}] for every measured-config knob that disagrees.

    Two sources on purpose: the engine reports what it ENDED UP with (README records the trap where a requested
    context comes back silently smaller), while the recipe file says what the operator asked for. A knob either of
    them disagrees with the launcher on is a deviation.

    `live_cmd` is the RUNNING process's own argv, when something published one. It exists for the LoRA caps and for
    no other reason: those three flags can only ever appear on a launch line that was made by LORA=1 or
    LORA_MODULES=..., and both names are in OPERATOR_KNOBS -- so clean_env() strips them, production_args() never
    carries them, and comparing the recipe's caps against the tree's line compared them against nothing. Measured
    2026-12-11: a recipe recording max_loras 9 beside a serve launched with --max-loras 2 printed no cap deviation
    at all. The running process is the only face that knows what it was booted with.
    """
    args, flags = parse_args(cmd)
    largs, lflags = parse_args(live_cmd) if live_cmd else ({}, set())
    dev = []
    for key, (flag, metakey, cast, engkey) in TRUTH.items():
        want = cast(args[flag]) if flag in args else None
        got_eng = config.get(engkey) if engkey else None
        got_meta = meta.get(metakey)
        bad = want is not None and any(
            v is not None and cast(str(v)) != want for v in (got_eng, got_meta))
        if bad:
            dev.append({"key": key, "production": want, "engine": got_eng, "meta": got_meta})
    # Prefix caching is a flag of ABSENCE, which is exactly how a test config survives a revert.
    off = BOOLS["enable_prefix_caching"][0] in flags
    metakey = BOOLS["enable_prefix_caching"][1]
    want_pc = not off
    got_eng = str(config.get("enable_prefix_caching")).lower() in ("true", "1")
    got_meta = str(meta.get(metakey)) in ("1", "true")
    if got_eng != want_pc or got_meta != want_pc:
        dev.append({"key": "enable_prefix_caching", "production": want_pc,
                    "engine": got_eng, "meta": got_meta})
    mtp_prod = json.loads(args.get("--speculative-config", "{}")).get("num_speculative_tokens") if         "--speculative-config" in args else None
    if mtp_prod is not None and meta.get("mtp") is not None and str(mtp_prod) != str(meta.get("mtp")):
        dev.append({"key": "num_speculative_tokens", "production": mtp_prod, "engine": None, "meta": meta.get("mtp")})
    # LoRA (education line): the caps live nested in the recipe's `lora` object and the engine's measured config
    # hides its lora_config nested too, so no flat key answers them -- the launcher's flags and the recipe's
    # nested object are the two faces compared here. Recipes written before the lora field existed carry no
    # `lora` key, and a missing key is not a deviation: only a present, disagreeing one is.
    lora_meta = meta.get("lora")
    if isinstance(lora_meta, dict):
        want_lora = "--enable-lora" in flags
        if str(lora_meta.get("enable_lora")).lower() in ("true", "1", "false", "0") \
                and (str(lora_meta.get("enable_lora")).lower() in ("true", "1")) != want_lora:
            dev.append({"key": "enable_lora", "production": want_lora, "engine": None, "meta": lora_meta.get("enable_lora")})
        for flag, mk in (("--max-loras", "max_loras"), ("--max-lora-rank", "max_lora_rank"),
                         ("--max-cpu-loras", "max_cpu_loras")):
            # The live process first: it is the only face that can carry these flags at all (see the docstring).
            seen, src = (largs[flag], f"the live process's own {flag}") if flag in largs else \
                        ((args[flag], "this tree's launch line") if flag in args else (None, ""))
            if seen is not None and mk in lora_meta and str(lora_meta[mk]) != str(seen):
                dev.append({"key": mk, "production": seen, "engine": None, "meta": lora_meta[mk], "src": src})
    # What a request may COMMIT is the fourth face, and the one the engine publishes least: --override-generation-
    # config reaches a min() in vLLM's get_max_tokens, so a serve left running from a MAX_NEW_TOKENS probe answers
    # every uncapped request at the probe's length while every measured knob still reads production. 0 and "the flag
    # is not there" are the SAME state -- that is how the launcher spells stock behaviour -- so both sides are
    # normalised before they are compared, and a recipe that records the cap while the flag is absent is a deviation
    # in the other direction.
    def committed_cap(value):
        if value in (None, "", 0, "0"):
            return None
        try:
            return int(str(value))
        except ValueError:
            return value

    cap_prod = committed_cap(json.loads(args.get("--override-generation-config", "{}")).get("max_new_tokens"))
    cap_meta = committed_cap(meta.get("max_new_tokens"))
    if cap_prod != cap_meta:
        dev.append({"key": "max_new_tokens", "production": cap_prod, "engine": None, "meta": cap_meta})
    return dev


def production_env():
    """The environment the launcher in THIS checkout exports, as a dict -- operator shell knobs stripped."""
    r = subprocess.run(["bash", str(LAUNCHER)], env=clean_env({"DRY": "1", "FORCE": "1", "ENVRECIPE": "1"}),
                       capture_output=True, text=True, timeout=60)
    line = next((l for l in (r.stdout + r.stderr).splitlines() if l.startswith("env recipe:")), "")
    try:
        return json.loads(line[len("env recipe:"):])
    except ValueError:
        return None


def live_env(st):
    """The environment of the process that answered, as ({name: value, "~name": ""}, source).

    /proc first when this tool can read it -- the payload names the pid, and /proc shows every name, while the
    page's block is a whitelist and a whitelist can hide exactly the knob being looked for. The payload's own
    block is the fallback (a serve on another machine), and the source is printed either way so the reader knows
    how complete the answer is."""
    pid = (st.get("env") or {}).get("pid")
    if pid:
        try:
            raw = Path(f"/proc/{int(pid)}/environ").read_bytes()
        except (OSError, ValueError):
            raw = b""
        out = {}
        for kv in raw.split(b"\0"):
            if not kv:
                continue
            k, _, v = kv.decode("utf-8", "replace").partition("=")
            if not ENV_NS.match(k) or ENV_PAGE.match(k):
                continue
            if SECRET.search(k):
                out["~" + k] = ""
            else:
                out[k] = v
        if out:
            return out, f"/proc/{pid}/environ"
    vars_ = (st.get("env") or {}).get("vars")
    return (vars_, "the payload's whitelisted env block") if vars_ else (None, "nothing readable")


def compare_env(prod, live, meta):
    """Environment deviations: {key, production, engine, meta} per name that disagrees.

    `live` is the environment the SERVE publishes about itself (already whitelisted by the page; a name it treats
    as a credential arrives as `~NAME` with an empty value, and such a name is compared for presence only -- a
    gate that compared secret values would be a gate that leaks them into its own output). Anything in our own
    namespace that the recipe does not record is a deviation: an unrecorded knob is how a test config survives.
    """
    if prod is None:
        return [{"key": "env", "production": None, "engine": None, "meta": None}]
    if live is None:
        return [{"key": "environment", "production": f"{len(prod)} R9K_/R9700_ names",
                 "engine": "not published (this build's payload has no env block)", "meta": None}]
    masked = {k[1:] for k in live if k.startswith("~") and not ENV_PAGE.match(k[1:])}
    live = {k: v for k, v in live.items() if not k.startswith("~") and not ENV_PAGE.match(k)}
    meta = meta if isinstance(meta, dict) else {}
    # A credential is never printed from either side: the launcher's environment can hold one, and a report that
    # names its value would be a leak through the very tool that is supposed to be safe to run in front of others.
    prod = {k: ("set, value withheld" if SECRET.search(k) else v)
            for k, v in prod.items() if not ENV_PAGE.match(k)}
    dev = []
    for name in sorted(set(prod) | {k for k in live if ENV_NS.match(k)} | {k for k in masked if ENV_NS.match(k)}):
        want, got, m = prod.get(name), live.get(name), meta.get(name)
        if name not in prod:
            dev.append({"key": f"env:{name}", "production": None,
                        "engine": "set, value withheld" if name in masked else got,
                        "meta": "set" if name in meta else m})
        elif name not in live and name not in masked:
            dev.append({"key": f"env:{name}", "production": want, "engine": None, "meta": m})
        elif name in prod and name not in masked and str(prod[name]) != str(live[name]):
            dev.append({"key": f"env:{name}", "production": want, "engine": got, "meta": m})
        elif isinstance(meta, dict) and meta and name in meta and str(meta[name]) != str(live.get(name)):
            dev.append({"key": f"env:{name}", "production": want, "engine": got, "meta": m})
    return dev


# Launch flags are the third face of the recipe, and the one the engine's measured config cannot see. Whether the
# serve came up --language-model-only or --limit-mm-per-prompt is not in any vllm:* label; it changes what the box
# can be asked and what the vision tower costs the KV pool. The merged plugin publishes the live process's own argv
# (/api/status -> "argv"), so the launcher's line and the running process's line get compared flag by flag. Host,
# port and the served name are excluded: the first two are box facts living in ~/.config/r9700-stack/native.env,
# and the served name is a client-facing choice.
FLAG_IGNORE = {"--host", "--port", "--api-key", "--model", "--served-model-name"}


def parse_flags(s):
    """flag -> value (None for a bare flag) out of a launch line. JSON values are taken whole, because bash echoed
    `--speculative-config {"method": "mtp", "num_speculative_tokens": 2}` at us as one argument."""
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == "{":
            depth, j = 0, i
            for j in range(i, len(s)):
                if s[j] == "{":
                    depth += 1
                elif s[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
            toks.append(s[i:j + 1])
            i = j + 1
            continue
        if c == '"':
            j = s.find('"', i + 1)
            j = len(s) if j < 0 else j
            toks.append(s[i + 1:j])
            i = j + 1
            continue
        j = i
        while j < len(s) and not s[j].isspace():
            j += 1
        toks.append(s[i:j])
        i = j
    flags, k = {}, 0
    while k < len(toks):
        t = toks[k]
        if t.startswith("-"):
            v = None
            if k + 1 < len(toks) and not toks[k + 1].startswith("-"):
                v, k = toks[k + 1], k + 1
            flags[t] = v
        k += 1
    return flags


def compare_flags(prod_cmd, live_line):
    """Flag-level deviations: (flag, what this tree passes, what the live process was launched with). Presence is part
    of the comparison: a bare flag whose value is None and a flag that is absent are not the same thing, and treating
    them alike would hide exactly the mm flip this exists to catch."""
    a, b = parse_flags(prod_cmd), parse_flags(live_line)
    miss = object()
    bad = []
    for f in sorted(set(a) | set(b)):
        if f in FLAG_IGNORE:
            continue
        av, bv = a.get(f, miss), b.get(f, miss)
        if av != bv:
            bad.append((f, "not passed" if av is miss else av, "not passed" if bv is miss else bv))
    return bad


def exposure(gateway_port, engine_port):
    """What this box shows the network, read rather than assumed: which of our sockets sit on a non-loopback
    address, what the front door says about its own key, and whether the engine behind it answers a model request
    with no credential at all.

    Worth asking every time this runs, because the whole front-door design rests on one claim that lives in a file
    outside this repo -- "the engine, the sidecars and the page are loopback-only, the door is the only LAN socket"
    -- and this box spent weeks carrying `HOST=0.0.0.0` in that file (2026-11-19: removed, and the launcher now
    refuses a non-loopback HOST outright).
    """
    # Only OUR ports. `ss -ltn` on this box lists 80-odd listeners -- sshd, resolved, and the engine's own
    # intra-rank sockets on 127.0.1.1 and 192.168.1.120 -- and a report that sweeps them in is a wall of noise
    # whose one real finding is impossible to see.
    ours = {str(p) for p in (gateway_port, engine_port)}
    for name in ("WEBUI_PORT", "GATEWAY_PORT", "ENGINE_PORT", "EMBED_PORT", "RERANK_PORT", "PERCEPT_PORT"):
        if os.environ.get(name, "").isdigit():
            ours.add(os.environ[name])
    for name in ("R9K_WEB_PORT", "EMBED_PORT", "RERANK_PORT"):
        if os.environ.get(name, "").isdigit():
            ours.add(os.environ[name])
    lan = []
    try:
        out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    for line in out.splitlines():
        m = re.search(r"([\d.]+|\[?[0-9a-f:.]+\]?):(\d+)\s", line)
        if not m or m.group(2) not in ours:
            continue
        addr = m.group(1).strip("[]")
        # loopback is a NET: 127.0.1.1 is this host's own name on lo, and a rule that excludes only 127.0.0.1
        # calls it exposed
        if addr.startswith("127.") or addr in ("::1", "[::1]", "::1"):
            continue
        lan.append(f"{addr}:{m.group(2)}")
    lan = sorted(set(lan))
    door, gate = None, True
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{gateway_port}/api/gate", timeout=5) as f:
            gate = json.load(f)
            door = gate.get("auth")
    except (OSError, ValueError):
        gate = None
    if door is None and gate is None:
        door = "down"
    elif door is None:
        door = "old"
    eng = "no answer"
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{engine_port}/v1/models", timeout=5) as f:
            eng = f"answers {f.status} with NO credential"
    except urllib.error.HTTPError as e:
        eng = f"answers {e.code} with no credential"
    except OSError:
        pass
    return lan, door, eng


def looks_like_monitor(argv):
    """Is this `argv` the monitor's own command line rather than the serve's?

    Since 2026-11-15 the front door's pages come from a standalone sidecar on this box, and a sidecar's
    `/api/status` carries ITS argv -- `serve/webui.py --port 8181 ...`. Comparing that against the launcher's
    `vllm serve ...` line invented 17 deviations ("--compilation-config: the live process was launched with
    nothing") on a box whose engine was exactly as configured. A monitor's argv proves nothing about the serve;
    it must never be compared, only named.
    """
    return "webui.py" in (argv or "")


def main(argv):
    as_json = "--json" in argv
    # A URL, or a saved /api/status JSON -- the file mode is what the test suite drives, so the comparison can be
    # checked against a fabricated test config without a live serve.
    arg = next((a for a in argv if a != "--json"), "http://127.0.0.1:8080")
    url = arg if arg.startswith("http") else None
    url_mode = bool(url)
    cmd = production_args()
    if not cmd:
        print("could not get the launch line from serve/native.sh (DRY run failed)", file=sys.stderr)
        return 2
    try:
        if url:
            with urllib.request.urlopen(f"{url.rstrip('/')}/api/status", timeout=10) as f:
                st = json.load(f)
        else:
            st = json.loads(Path(arg).read_text())
    except (OSError, ValueError) as e:
        print(f"no status from {arg}: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    url = url or arg
    # ports: the door is whatever URL this tool was pointed at; the engine is what the payload says, falling back
    # to this box's convention (ENGINE_PORT, else PORT, else 8180)
    m = re.search(r"://[^/:]+:(\d+)", url)
    gw_port = int(m.group(1)) if m else 8080
    eng_port = ((st.get("meta") or {}).get("port") or (st.get("config") or {}).get("port")
                or os.environ.get("ENGINE_PORT") or os.environ.get("PORT") or 8180)
    lan, door_auth, eng_ans = (exposure(gw_port, eng_port) if url_mode else ([], None, "not asked (file payload)"))
    # Which payload the FLAG claim is resting on, said out loud, because the page that answers the front door is
    # not necessarily the process that was launched.
    flag_src, argv_note = url, ""
    if looks_like_monitor(st.get("argv")):
        port = (st.get("meta") or {}).get("port") or (st.get("config") or {}).get("port") or ""
        # Only a LIVE url gets followed to the engine's own port. A file payload is an artifact someone is
        # testing -- a fabricated deviation in it must survive, not be replaced by what the box happens to say.
        if not url_mode:
            argv_note = ("  (this payload is a standalone monitor's: its argv is its own command line and proves "
                         "nothing about the serve, so the launch FLAGS are unprovable from it)")
            st = {k: v for k, v in st.items() if k != "argv"}
        else:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=10) as f:
                    st2 = json.load(f)
            except (OSError, ValueError):
                st2 = {}
            if st2.get("argv") and not looks_like_monitor(st2.get("argv")):
                argv_note = (f"  (the page at {url} is a standalone monitor -- its own argv proves nothing about "
                             f"the serve, so the engine's own page at :{port} answered for the flags)")
                st, flag_src = st2, f"http://127.0.0.1:{port}"
            else:
                argv_note = (f"  ({url} is a standalone monitor and the engine's own page on port {port or '?'} "
                             f"did not answer with an argv: the launch FLAGS are unprovable right now, not "
                             f"mismatched)")
                st = {k: v for k, v in st.items() if k != "argv"}
    dev = compare(cmd, st.get("config") or {}, st.get("meta") or {}, st.get("argv") or "")
    livev, env_src = live_env(st)
    env_dev = compare_env(production_env(), livev, (st.get("meta") or {}).get("env"))
    # The live process's own argv comes from the merged plugin; an in-process page started before that build carries
    # no argv, and then the flags are unprovable rather than matching.
    flags = compare_flags(cmd, st.get("argv") or "") if st.get("argv") else []
    if as_json:
        print(json.dumps({"production_launch": cmd, "live_launch": st.get("launch"), "deviations": dev,
                          "env_deviations": env_dev, "flag_deviations": flags,
                          "exposure": {"lan_sockets": lan, "door_auth": door_auth, "engine": eng_ans}}))
    elif not dev and not env_dev and not flags:
        if st.get("argv"):
            print(f"PRODUCTION recipe ({flag_src}): every measured knob, every R9K_/R9700_ env name and every "
                  f"launch flag in the live argv matches this tree's launcher.")
        else:
            # Unprovable is not the same as matching, and a green line that hides which of its three claims were
            # actually checked is how a gate stops meaning anything.
            print(f"PRODUCTION recipe on the measured knobs and the environment ({flag_src}) -- but the LAUNCH "
                  f"FLAGS ARE UNPROVABLE: the payload carries no argv, so an in-process page older than the flag "
                  f"comparison (or a standalone monitor whose argv is its own) is answering. Restart the serve to "
                  f"make the flag claim provable.")
        print(f"  {cmd}")
        if argv_note:
            print(argv_note)
        print(f"  env read from {env_src}")
    else:
        if argv_note:
            print(argv_note)
        if flags:
            print(f"NOT the production recipe ({flag_src}) -- {len(flags)} launch flag(s) differ, and the "
                  f"engine's measured config cannot see these:")
            for f, x, y in flags:
                say = lambda v: 'nothing' if v == 'not passed' else ('the flag itself' if v is None else repr(v))
                print(f"  {f}: this tree passes {say(x)}, the live process was launched with {say(y)}")
        if dev:
            print(f"NOT the production recipe ({url}) -- {len(dev)} measured knob(s) differ:")
            for d in dev:
                # `src` names the face a value was READ from, and only the LoRA caps carry one: "this tree says 2"
                # is a claim about the launcher's line, which for --max-loras can never be true (LORA* are operator
                # knobs, stripped before the DRY run). Saying where it came from costs one clause.
                print(f"  {d['key']}: this tree says {d['production']}, the live serve says engine={d['engine']} "
                      f"meta={d['meta']}"
                      + (f"   [{d['src']}]" if d.get("src") else ""))
        if env_dev:
            print(f"\n{len(env_dev)} environment knob(s) differ -- these change which kernel runs, and the engine's "
                  f"config does not show them (env read from {env_src}):")
            for d in env_dev:
                print(f"  {d['key']}: this tree says {d['production']}, the live serve says engine={d['engine']} "
                      f"meta={d['meta']}")
        if not st.get("argv"):
            # Same words, same weight, whichever verdict came first: "the flags are unprovable" is a claim about
            # what was NOT checked, and it has to read identically whether or not the knobs happened to match.
            # (It did not: with a debug TEST launch live, this branch -- the only one a non-PRODUCTION box reaches --
            # printed a lowercase paraphrase and `tests/test_webui.py`'s gate check failed on the wording. Found
            # 2026-11-15 while a soak launch was live, which is the only time it was ever reachable.)
            print("\n  and the LAUNCH FLAGS ARE UNPROVABLE: the payload carries no argv, so an in-process page "
                  "older than the flag comparison is answering -- restart the serve to make that claim provable")
        print(f"\nrestore with:")
        print(f"  STOP=1 bash serve/native.sh")
        print(f"  tmux new-session -d -s r9700-native 'WEBUI=same LOG=<the launch's log> "
              f"bash $PWD/serve/native.sh 2>&1 | tee -a <log>'")
        print(f"the live box was started as: {st.get('launch')}")
    if not url_mode:
        # "no socket of ours is exposed" is a claim about measurements that were never taken. Same lesson as the
        # launch flags above: what was NOT checked has to read identically whichever verdict came first.
        print("\nexposure: NOT ASKED -- a saved payload proves nothing about which sockets this box has open")
        return 1 if (dev or env_dev or flags) else 0
    print(f"\nexposure ({url}): " + (", ".join(lan) if lan else "no socket of ours on a non-loopback address"))
    others = [x for x in lan if x.split(":")[-1] != str(gw_port)]
    if others:
        print(f"  WARN: {', '.join(others)} is on a LAN address and is NOT the front door -- a client that reaches "
              f"it directly walks past the door's key and past its refusal to forward the engine control plane")
    if isinstance(door_auth, dict):
        k = door_auth["key"]
        print(f"  the door: key {'set (' + str(k['chars']) + ' chars, from ' + k['source'] + ')' if k['set'] else 'NOT SET'}"
              f", {'ENFORCING' if door_auth['enforce'] else 'observing'}"
              f", loopback {'keyed too' if not door_auth['loopback_exempt'] else 'exempt'}"
              f", refused {door_auth['counts']['auth_401']} (would-have-been {door_auth['counts']['auth_would401']})")
    elif door_auth == "old":
        print(f"  the door: :{gw_port} answers /api/gate but carries no auth block -- a door older than this "
              f"check is running; restart it to make that claim provable")
    else:
        print(f"  the door: no /api/gate answer from :{gw_port} -- is the front door even running?")
    print(f"  the engine on :{eng_port} {eng_ans} -- expected while the door is the thing that asks, and a real "
          f"problem for anything this engine can reach without one")
    return 1 if (dev or env_dev or flags) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
