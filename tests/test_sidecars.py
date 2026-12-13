#!/usr/bin/env python3
"""tests/test_sidecars.py - the port map, the sidecar group's guards, and the ordering rule.

Three things were wrong here, and each check below is one of them:

  (a) the ports were literals in six files, and two of the files disagreed about what the SAME NAME meant:
      PORT is the engine's port to serve/webui.sh and the sidecar's own port to serve/embed.sh.
  (b) so `bash serve/embed.sh`, which sources this box's machine-local file to learn where things live,
      inherited PORT=8180 (the engine) and MODEL=~/models/<27B checkpoint dir> and asked llama-server for the
      27B weights on the engine's socket -- then, because `-f` on a directory is false, tried to `hf download`
      a 0.64 GB GGUF onto the checkpoint path. It exited 0 on the way to failing. tests/test_setup.py's rule
      applies here: a check exists because the thing it covers was once wrong.
  (c) WATCH_PORT meant 8091 to serve/embed-watch.sh and 8094 to serve/percept-watch.sh, so one typed value
      moved whichever watcher the caller had not meant.

Nothing here touches a GPU, a card, ~/models, or a live port: every launcher runs under DRY=1 against a
TEMPORARY machine-local file (LOCAL_ENV=...), and the "engine is not up" path is what the ordering-rule check
uses on purpose -- a refused bring-up is the safe one to exercise.

Run: ./.venv/bin/python3 tests/test_sidecars.py     (stdlib only)
"""
import atexit
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

fail = 0


def ck(name, cond, detail=""):
    global fail
    if not cond:
        fail += 1
    print(("  ok   " + name) if cond else ("  FAIL " + name + ("" if not detail else f"  {detail}")))


def sh(script, env=None, timeout=60):
    e = dict(os.environ)
    # start from a clean slate: the caller's own environment must not decide what a check sees
    for k in ("PORT", "MODEL", "EMBED_PORT", "EMBED_WATCH_PORT", "RERANK_PORT", "RERANK_WATCH_PORT",
              "PERCEPT_WATCH_PORT", "PERCEPT_PORT", "WATCH_PORT", "WEBUI_PORT", "GATEWAY_PORT", "ENGINE_PORT",
              "SIDECARS", "CORES", "CTX", "LLAMA_SERVER", "LOCAL_ENV", "SIDECARS_WAIT", "MEM_FLOOR", "TASK",
              "PAGES", "AFTER_UP_LABEL", "AFTER_UP_LOG", "AFTER_UP_LOCKDIR", "AFTER_UP_FOREGROUND",
              "NOSIDECARS", "AFTER_UP_DELAY", "AFTER_UP_PAGES", "AFTER_UP_SPECYIELD"):
        e.pop(k, None)
    if env:
        e.update(env)
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=e, cwd=ROOT,
                       timeout=timeout)
    return r.returncode, r.stdout + r.stderr


# A machine-local file that looks like the box this repo lives on: engine moved to 8180 so the door can own
# 8080, MODEL is the GPU launch's checkpoint, and the pages/monitors are all declared.
BOX = """
PORT=8180
HOST=127.0.0.1
GATEWAY_PORT=8080
ENGINE_PORT=8180
MODEL=/home/box/models/Qwen-27B-CheckPoint
WEBUI=same
WEBUI_PORT=8181
PAGES=http://127.0.0.1:8181
EMBED_BIND=127.0.0.1
LLAMA_SERVER=/bin/true
"""
tmp = tempfile.mkdtemp(prefix="r9k-ports-")
BOXENV = os.path.join(tmp, "native.env")
Path(BOXENV).write_text(BOX)
LOCAL = f'LOCAL_ENV={BOXENV}'

print("serve/lib/ports.sh -- the map itself")
m = """set -e
cd "$1"; . serve/lib/localenv.sh; . serve/lib/ports.sh
r9k_ports
echo "|"; r9k_sidecar_state
echo "|"; r9k_port_check && echo "check:clean" || echo "check:collide"
"""
rc, out = sh(m.replace('"$1"', f'"{ROOT}"'), env={"LOCAL_ENV": BOXENV})
ck("(1) every name resolves once, no collisions (rc=0)", rc == 0 and "check:clean" in out, out[:300])
rows = {}
for ln in out.splitlines():
    f = ln.split()
    if len(f) >= 2 and f[1].isdigit():
        rows[f[0]] = int(f[1])
ck("(2) MONITOR is derived from ENGINE (8181 from 8180)", rows.get("MONITOR") == rows.get("ENGINE", 0) + 1, str(rows))
ck("(3) EMBED_WATCH / RERANK_WATCH are derived from their serve",
   rows.get("EMBED_WATCH") == rows.get("EMBED", 0) + 1 and rows.get("RERANK_WATCH") == rows.get("RERANK", 0) + 1,
   str(rows))
ck("(4) provenance: a value the machine-local file supplied says 'file:', an undeclared one says 'repo'",
   all(f"{n} " in out and f"file:{BOXENV}" in out for n in ("DOOR", "ENGINE", "MONITOR"))
   and out.count(" repo") >= 4, out[:300])
sc = [l for l in out.split("|")]
cards = [l for l in sc if "state.json" in l]
ck("(5) the door's card list is built from the map (three cards, three ports)",
   len(cards) == 1 and cards[0].count("state.json") == 3 and "/diarize=" in cards[0], out[:400])

# (b) is the regression check: the 27B checkpoint and the engine's port must NOT reach the sidecar launcher.
print("serve/embed.sh -- what the machine-local file may NOT decide")
rc, out = sh(f'DRY=1 TASK=embed  bash serve/embed.sh')
rc2, out2 = sh(f'DRY=1 TASK=rerank bash serve/embed.sh')
env = {"LOCAL_ENV": BOXENV}
# The same box file with every sidecar port moved to a band nothing can already be using: a check about what
# WOULD start must not be answered by "something is already up on that port" on a box that is running.
FREE = dict(env)
FREE.update(EMBED_PORT="8390", EMBED_WATCH_PORT="8391", RERANK_PORT="8392", RERANK_WATCH_PORT="8393",
            PERCEPT_WATCH_PORT="8394", PERCEPT_PORT="8395", WEBUI_PORT="8381", PAGES="http://127.0.0.1:8381")

# Checks (53) and (54) run serve/lib/after-up.sh FOR REAL, and after-up's whole job is to bring this group up -- so
# one suite run leaves five residents on the free band: embed-watch 8391/8393, percept-watch 8394, percept-api 8395,
# webui 8381. They are inert until the NEXT run, because sidecars.sh decides "already up" by PROCESS PATTERN rather
# than by port: the strays answer (19)'s plan with two "would start" instead of five and take percept-api's row away
# from (32). Measured 2026-12-10 -- this suite passed once, leaked, and every run after it failed on a box that had
# not changed, which is the worst kind of red: it points at whatever you just edited.
#
# Stopping under FREE touches only the band. Every STOP pattern in these launchers carries its port --
# `llama-server.*--port $PORT` (serve/embed.sh ~112), `embed-watch.py --port $WPORT`, `percept-api.py --port $p`
# (serve/sidecars.sh ~270) -- so production's 8090/8092/8095 and the door's monitor are not in any pattern.
atexit.register(lambda: sh("STOP=1 bash serve/sidecars.sh", env=FREE))
rc, out = sh(f'DRY=1 TASK=embed  bash serve/embed.sh', env=env)
rc2, out2 = sh(f'DRY=1 TASK=rerank bash serve/embed.sh', env=env)
ck("(6) with the box file present, the embedder is on 8090 and the reranker on 8092 (not the engine's 8180)",
   "--port 8090" in out and "--port 8092" in out2, (out + out2)[:400])
ck("(7) ... and the 27B checkpoint never becomes the sidecar's -m",
   "Qwen-27B-CheckPoint" not in out and "Qwen-27B-CheckPoint" not in out2
   and out.count("-m ") == 1 and "qwen3-embedding-0.6b" in out and "qwen3-reranker-0.6b" in out2,
   out[:400])
rc, out = sh(f'DRY=1 PORT=8123 bash serve/embed.sh', env=env)
ck("(8) a PORT typed for THIS command still wins over the map (8123)", "--port 8123" in out, out[:300])
rc, out = sh(f'DRY=1 EMBED_PORT=8123 TASK=embed bash serve/embed.sh', env=env)
ck("(9) and so does the map's own knob, EMBED_PORT", "--port 8123" in out, out[:300])
rc, out = sh(f'DRY=1 EMBED_PORT=8092 TASK=embed bash serve/embed.sh', env=env)
ck("(10) EMBED_PORT=8092 (the reranker's socket) is REFUSED, naming both sides",
   rc != 0 and "collision" in out and "EMBED" in out and "RERANK" in out, out[:400])
rc, out = sh(f'DRY=1 WATCH_PORT=8100 bash serve/percept-watch.sh', env=env)
ck("(11) the legacy WATCH_PORT that moves both watchers is refused, and says why",
   rc != 0 and "WATCH_PORT" in out, out[:400])

print("the watchers and the page take their ports from the map")
rc, out = sh(f'DRY=1 bash serve/embed-watch.sh', env=FREE)
ck("(12) embed-watch's page is EMBED_WATCH (8391), over the embedder",
   "--port 8391" in out and "--embed http://127.0.0.1:8390" in out, out[:300])
rc, out = sh(f'DRY=1 WATCH_OF=rerank bash serve/embed-watch.sh', env=FREE)
ck("(13) WATCH_OF=rerank names WHICH serve the page watches, without moving a map row",
   "--port 8393" in out and "--embed http://127.0.0.1:8392" in out, out[:300])
rc, out = sh(f'DRY=1 bash serve/percept-watch.sh', env=FREE)
ck("(14) the perception page is PERCEPT_WATCH (8394)", "--port 8394" in out, out[:300])
rc, out = sh(f'DRY=1 bash serve/webui.sh', env=env)
ck("(15) the Monitor page binds MONITOR and watches ENGINE",
   "--port 8181" in out and "--upstream http://127.0.0.1:8180" in out, out[:300])
rc, out = sh(f'DRY=1 PORT=8100 bash serve/webui.sh', env=env)
ck("(16) a typed PORT says out loud when the declared page port does not follow it",
   "8101" in out and "note" in out.lower(), out[:300])


print("serve/sidecars.sh -- the group, its guards, and the ordering rule")
# No engine answers on 59999, so the ordering rule must refuse the whole bring-up (rc != 0) rather than
# start a sidecar into the cold-start window. SIDECARS_WAIT=0 keeps the check instant.
noengine = dict(env)
noengine["LOCAL_ENV"] = os.path.join(tmp, "noengine.env")
Path(noengine["LOCAL_ENV"]).write_text(BOX.replace("PORT=8180", "PORT=59999")
                                       .replace("ENGINE_PORT=8180", "ENGINE_PORT=59999")
                                       .replace("PAGES=http://127.0.0.1:8181", "PAGES=http://127.0.0.1:59999"))
rc, out = sh('SIDECARS_WAIT=0 bash serve/sidecars.sh', env=noengine)
ck("(17) nothing is started before the engine answers /health (the ordering rule, enforced)",
   rc != 0 and "/health" in out and "REFUSED" in out, out[:400])
rc, out = sh('DRY=1 MEM_FLOOR=999999 bash serve/sidecars.sh', env=FREE)
ck("(18) the memory floor skips embed and rerank, with the reason on the line",
   "skip: MemAvailable" in out and "floor" in out, out[:500])
rc, out = sh('DRY=1 bash serve/sidecars.sh', env=FREE)
ck("(19) DRY plans the residents and starts/fetches nothing",
   out.count("would start") >= 5 and "up:" not in out and "launch:" not in out, out[:700])
ck("(20) the perception layer gets an honest row even though it is not a resident process",
   "diarize" in out and ("skip" in out or "ready" in out or "no sherpa" in out), out[:700])
rc, out = sh('DRY=1 SIDECARS=embed,rerank bash serve/sidecars.sh', env=FREE)
ck("(21) SIDECARS=... narrows the group to what it names",
   "embed-watch" not in out and "percept-api" not in out
   and ("would start" in out or "skip:" in out), out[:400])
# The disjunction is not hedging: on a box with no /proc/meminfo the memory floor reads 0 and embed/rerank come
# out as skips, so "would start" is a fact about the box, while what THIS check is about is that the unnamed
# components -- including the HTTP front, which belongs to the auto group -- are not in the plan at all.
rc, out = sh('DRY=1 SIDECARS=nonsense bash serve/sidecars.sh', env=env)
ck("(22) an unknown component is refused, not ignored", rc != 0 and "unknown component" in out, out[:300])
rc, out = sh('DRY=1 SIDECARS=off bash serve/sidecars.sh', env=FREE)
ck("(23) SIDECARS=off brings up nothing and exits clean", rc == 0 and "would start" not in out, out[:300])

print("serve/gateway.sh -- the door reads the same map as what it fronts")
rc, out = sh('DRY=1 bash serve/gateway.sh', env=env)
ck("(26) the door's own line names the engine, the two 0.6B serves and the audio front from the map",
   "GATEWAY_PORT=8080" in out and "ENGINE=http://127.0.0.1:8180" in out
   and "EMBED=http://127.0.0.1:8090" in out and "RERANK=http://127.0.0.1:8092" in out
   and "PERCEPT=http://127.0.0.1:8095" in out, out[:400])
rc, out = sh('DRY=1 GATEWAY_PORT=8180 bash serve/gateway.sh', env=env)
ck("(27) a door declared onto the engine's port is refused, with the fix named",
   rc != 0 and "collision" in out and "DOOR" in out and "ENGINE" in out, out[:500])

print("serve/percept-api.sh -- the perception layer's HTTP front reads the same map")
# The front exists so a client that speaks a URL can reach the layer at all, which makes its port a fact four
# files need: the launcher that binds it, the door that routes to it, the watcher that probes it, and stop.sh
# that takes it down. Every one of them must take it from the map, because a second copy is how an About page
# ends up advertising a socket nothing listens on.
ck("(28) the map gives PERCEPT a repo default (8095), so an undeclared box still has an address to print",
   rows.get("PERCEPT") == 8095, str(rows))
rc, out = sh('DRY=1 bash serve/percept-api.sh', env=FREE)
ck("(29) the front binds the map's PERCEPT (8395 here) and hands the work to serve/percept.sh",
   rc == 0 and "--port 8395" in out and "percept-api.py" in out and "percept.sh" in out, out[:300])
# Why the last check is worth having: the first cut of this launcher said `PORT=$(r9k_port PERCEPT)`, and in this
# map PORT IS the engine's knob. Every later r9k_port ENGINE in that process then read the front's own socket, so
# the collision check compared the front against itself: a clean box got refused, and an engine actually sitting
# on the front's port got reported as nowhere. serve/webui.sh may assign PORT because there the port it asks for
# genuinely IS the engine's.
_api = (Path(ROOT) / "serve" / "percept-api.sh").read_text()
ck("(29b) and the front's launcher never assigns the bare name PORT (that knob belongs to the engine here)",
   not [l for l in _api.splitlines() if re.match(r"^\s*PORT=", l)] and "APORT=$(r9k_port PERCEPT)" in _api,
   [l for l in _api.splitlines() if re.match(r"^\s*PORT=", l)])
rc, out = sh('DRY=1 PERCEPT_PORT=8392 bash serve/percept-api.sh', env=FREE)
ck("(30) a front declared onto the reranker's port is refused, naming both sides",
   rc != 0 and "collision" in out and "PERCEPT" in out and "RERANK" in out, out[:400])
rc, out = sh('DRY=1 bash serve/percept-watch.sh', env=FREE)
ck("(31) the perception page is handed the front's URL to probe, from the map, and starts nothing itself",
   "--api-url http://127.0.0.1:8395" in out, out[:300])
rc, out = sh('DRY=1 bash serve/sidecars.sh', env=FREE)
ck("(32) the group brings the front up as a resident and names the two endpoints on its row",
   "would start" in out and "percept-api" in out and "/v1/audio/transcriptions" in out
   and "/v1/audio/speech" in out, out[:700])
_stop = (Path(ROOT) / "stop.sh").read_text()
ck("(33) stop.sh stops the front by name and counts it in its own honest tail (a resident nothing stops is a port that stays held)",
   "env STOP=1 bash serve/percept-api.sh" in _stop
   and 'a=$(count "$(pat_any serve/percept-api.sh)")' in _stop and "HTTP front" in _stop,
   [l for l in _stop.splitlines() if "percept-api" in l][:3])

print("setup.py reads the same map (no second copy of the numbers)")
os.environ["LOCAL_ENV"] = BOXENV   # the check is about the map, not about whose box this test runs on
import setup as S  # noqa: E402
pm = S.port_map()
ck("(24) setup.py's port_map() returns the map, with this box's file applied",
   isinstance(pm, dict) and pm.get("DOOR") == "8080" and pm.get("ENGINE") == "8180", str(pm))

print("everything this touches still parses")
for f in ("serve/sidecars.sh", "serve/embed.sh", "serve/embed-watch.sh", "serve/percept.sh",
          "serve/percept-watch.sh", "serve/percept-api.sh", "serve/webui.sh", "serve/gateway.sh",
          "serve/lib/ports.sh", "serve/lib/localenv.sh", "serve/lib/after-up.sh",
          "serve/lib/sidecar-count.awk", "stop.sh", "setup.py",
          "serve/percept-api.py", "serve/percept-watch.py", "serve/lib/percept-usage.py"):
    p = Path(ROOT) / f
    if f.endswith(".py"):
        import ast
        try:
            ast.parse(p.read_text())
            ok = True
        except SyntaxError as e:
            ok = False
        ck(f"(25) {f} parses", ok, str(e) if not ok else "")
    elif f.endswith(".awk"):
        rc, out = sh(f'awk -f "{p}" /dev/null')
        ck(f"(25) {f} parses", rc == 0, out[:300])
    else:
        rc, out = sh(f'bash -n "{p}"')
        ck(f"(25) {f} parses", rc == 0, out[:300])

print("serve/lib/after-up.sh -- whether a launch owes the group, and the one-waiter lock")
# This file exists because four launchers claimed the group was a default and none of them called it: only
# setup.py's step e did, so a hand launch came up with the engine and no embed/rerank/perception. The checks
# below are the two halves of that fix -- every entry point names the hook, and the hook says out loud when it
# will not bring the group up.
for f in ("serve/native.sh", "serve/serve.sh", "bench/relaunch.sh"):
    _src = open(os.path.join(ROOT, f), encoding="utf-8").read()
    ck(f"(26) {f} names the after-up hook", "lib/after-up.sh" in _src, _src[-300:])
ck("(48) the launcher that ends in `exec vllm serve` uses the detached waiter, not an ordered call",
   "AFTER_UP_FOREGROUND" not in open(os.path.join(ROOT, "serve", "native.sh"), encoding="utf-8").read())
ck("(49) relaunch.sh brings the group up in the foreground: its caller is waiting for a complete instance",
   "AFTER_UP_FOREGROUND=1" in open(os.path.join(ROOT, "bench", "relaunch.sh"), encoding="utf-8").read())
rc, out = sh('DRY=1 bash serve/lib/after-up.sh chk', env=FREE)
ck("(50) a preview brings up nothing and says why", rc == 0 and "skipped" in out and "DRY" in out, out[:300])
rc, out = sh('NOSIDECARS=1 bash serve/lib/after-up.sh chk', env=FREE)
ck("(51) NOSIDECARS=1 exits clean and prints the by-hand command", rc == 0 and "skipped" in out
   and "serve/sidecars.sh" in out, out[:300])
rc, out = sh('SIDECARS=off bash serve/lib/after-up.sh chk', env=FREE)
ck("(52) SIDECARS=off is the same refusal, from the group's own knob", rc == 0 and "skipped" in out, out[:300])
lockdir = os.path.join(tmp, "after-up-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{lockdir}" AFTER_UP_LOG="{tmp}/au.log" AFTER_UP_DELAY=0 bash serve/lib/after-up.sh same', env=FREE)
ck("(53) two waiters for one label: the second finds the lock instead of the same core ranges",
   rc == 0 and ("already running" in out or "detached" in out), out[:400])
rc, out = sh(f'AFTER_UP_LOCKDIR="{lockdir}" AFTER_UP_LOG="{tmp}/au2.log" bash serve/lib/after-up.sh other', env=FREE)
ck("(54) a different label is a different lock -- two instances on one box each owe their own group",
   rc == 0 and "detached" in out and "already running" not in out, out[:400])

print("serve/lib/after-up.sh -- the pages come along too, and a missing proof is a printed SKIP")
# A launch is the only moment a page render can be answered honestly: the pages are up, the engine is answering,
# and the payload the render reads is THIS launch's. Before 2026-12-07 tests/render-pages.sh ran by hand or when
# someone answered setup.py's prompt, so the launch -- the moment worth checking -- owed nothing. It is a tail and
# not a gate: a launch that dies because its own monitor will not render teaches people to skip the monitor.
_au = open(os.path.join(ROOT, "serve", "lib", "after-up.sh"), encoding="utf-8").read()
ck("(41) the after-up hook renders the pages after the group",
   "tests/render-pages.sh" in _au and "pages()" in _au and _au.index("pages()") < _au.index("rmdir \"$LOCK\""))
ck("(42) it runs in BOTH modes: the detached waiter and the foreground relaunch",
   _au.count("pages") >= 4 and 'AFTER_UP_FOREGROUND' in _au
   and _au.count("bash \"$ROOT/tests/render-pages.sh\"") == 1, "the call must live in pages() and be reused")
ck("(43) the header names the knob and why it is a tail rather than a gate",
   "AFTER_UP_PAGES=0" in _au and "tail" in _au and "teaches people" in _au, _au[:400])
ck("(44) a launch without the group still owes a render -- no engine is not no pages",
   "the pages still owe a render" in _au and _au.index("still owe a render") < _au.index("exit 0",
   _au.index("still owe a render")))
_lk = os.path.join(tmp, "au-pages-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk}" AFTER_UP_LOG="{tmp}/au-p.log" AFTER_UP_DELAY=0 SIDECARS=off '
             'bash serve/lib/after-up.sh pg', env=FREE)
_log = open(os.path.join(tmp, "au-p.log"), encoding="utf-8", errors="replace").read() \
    if os.path.exists(os.path.join(tmp, "au-p.log")) else ""
for _ in range(40):
    _log = open(os.path.join(tmp, "au-p.log"), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(tmp, "au-p.log")) else ""
    if "render" in _log:
        break
    time.sleep(0.5)
ck("(45) SIDECARS=off still writes the render into the same receipt",
   rc == 0 and "still owe a render" in _log and ("render" in _log), f"rc={rc} log={_log[-300:]}")
_lk2 = os.path.join(tmp, "au-pages0-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk2}" AFTER_UP_LOG="{tmp}/au-p0.log" AFTER_UP_DELAY=0 SIDECARS=off '
             'AFTER_UP_PAGES=0 bash serve/lib/after-up.sh pg0', env=FREE)
_p0 = open(os.path.join(tmp, "au-p0.log"), encoding="utf-8", errors="replace").read() \
    if os.path.exists(os.path.join(tmp, "au-p0.log")) else ""
for _ in range(20):
    _p0 = open(os.path.join(tmp, "au-p0.log"), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(tmp, "au-p0.log")) else ""
    if "AFTER_UP_PAGES" in _p0 or "render" in _p0:
        break
    time.sleep(0.5)
ck("(46) AFTER_UP_PAGES=0 prints the skip with the by-hand command instead of going quiet",
   rc == 0 and "AFTER_UP_PAGES=0" in (_p0 + out) and "tests/render-pages.sh" in (_p0 + out),
   f"rc={rc} log={_p0[-200:]}")
_lk3 = os.path.join(tmp, "au-dry-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk3}" AFTER_UP_LOG="{tmp}/au-dry.log" DRY=1 '
             'bash serve/lib/after-up.sh pgd', env=FREE)
_dry = open(os.path.join(tmp, "au-dry.log"), encoding="utf-8", errors="replace").read() \
    if os.path.exists(os.path.join(tmp, "au-dry.log")) else ""
ck("(47) a preview renders nothing: nothing came up, so there is nothing to render against",
   rc == 0 and "render" not in _dry and "tests/render-pages.sh" in out, out[:300])

print("serve/lib/after-up.sh -- and what one engine step buys, taken on THIS launch's configuration")
# A launch is also the only moment an acceptance figure can be attributed to a configuration: bench/spec_yield.py
# differs /metrics around one greedy request and prints accepted/round AND MAL, because DFlash2's published AL and
# LoopMax's tau are the latter. Same discipline as the pages: a printed SKIP, never silence, and never a gate.
_lk4 = os.path.join(tmp, "au-spec-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk4}" AFTER_UP_LOG="{tmp}/au-spec.log" AFTER_UP_DELAY=0 SIDECARS=off '
             'bash serve/lib/after-up.sh spec', env=FREE)
_spec = ""
for _ in range(40):
    _spec = open(os.path.join(tmp, "au-spec.log"), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(tmp, "au-spec.log")) else ""
    if "engine step" in _spec or "spec-yield" in _spec:
        break
    time.sleep(0.5)
ck("(55) the launch takes the yield figure too -- the measurement and the render share one receipt",
   "spec_yield()" in _au and "bench/spec_yield.py" in _au and "engine step" in _spec,
   f"rc={rc} log={_spec[-300:]}")
ck("(56) it is a tail again: a dead engine or a missing drafter cannot fail the launch",
   'case "$rc" in' in _au and "warming up is not a failure" in _au and "SKIP above says which" in _au)
_lk5 = os.path.join(tmp, "au-spec0-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk5}" AFTER_UP_LOG="{tmp}/au-spec0.log" AFTER_UP_DELAY=0 SIDECARS=off '
             'AFTER_UP_SPECYIELD=0 bash serve/lib/after-up.sh spec0', env=FREE)
_s0 = ""
for _ in range(20):
    _s0 = open(os.path.join(tmp, "au-spec0.log"), encoding="utf-8", errors="replace").read() \
        if os.path.exists(os.path.join(tmp, "au-spec0.log")) else ""
    if "AFTER_UP_SPECYIELD" in _s0 or "spec-yield" in _s0:
        break
    time.sleep(0.5)
ck("(57) AFTER_UP_SPECYIELD=0 prints the skip with the by-hand command instead of going quiet",
   rc == 0 and "AFTER_UP_SPECYIELD=0" in (_s0 + out) and "bench/spec_yield.py" in (_s0 + out),
   f"rc={rc} log={_s0[-200:]}")
_lk6 = os.path.join(tmp, "au-spec-dry-lock")
rc, out = sh(f'AFTER_UP_LOCKDIR="{_lk6}" AFTER_UP_LOG="{tmp}/au-spec-dry.log" DRY=1 '
             'bash serve/lib/after-up.sh specd', env=FREE)
ck("(58) a preview measures nothing, and says what would have produced the number",
   rc == 0 and "engine step" not in _dry and "spec_yield.py" in out, out[:400])

print("serve/lib/sidecar-count.awk -- what STATUS's own rows mean, in one place")
# bench/quant_ab.sh writes the sidecar state into its receipt: a tok/s number needs a witness for what shared the
# box while it was taken. The counting is this file's, so STATUS and the receipt cannot drift about "up".
_fx = os.path.join(tmp, "status.txt")
open(_fx, "w").write(
    "CPU sidecar group -- /x\n"
    "ports:\n  EMBED          8090\n  running:\n"
    "  embed          :8090   16-31   1 instance(s)\n"
    "  rerank         :8092   32-47   0 instance(s)\n"
    "  embed-watch    :8091   -       1 instance(s)\n"
    "  monitor        :8081   -       2 instance(s)\n")
rc, out = sh(f'awk -f "{ROOT}/serve/lib/sidecar-count.awk" "{_fx}"')
ck("(34) residents, processes and names from STATUS's own rows; a 0 row is a skip, not a resident",
   out.strip().startswith("3 4 embed embed-watch monitor"), out[:300])
rc, out = sh(f'awk -f "{ROOT}/serve/lib/sidecar-count.awk" /dev/null')
ck("(35) an empty STATUS is 0 0 and exit 0 -- a refusal to start is not a crash in the counter",
   rc == 0 and out.split()[:2] == ["0", "0"], out[:200])
_qa = open(os.path.join(ROOT, "bench", "quant_ab.sh"), encoding="utf-8").read()
ck("(36) quant_ab.sh takes the snapshot before it measures, through the shared counter, and files it with the arm",
   'serve/sidecars.sh STATUS >"$OUT/sidecars-status.txt"' in _qa
   and "lib/sidecar-count.awk" in _qa
   and _qa.index("sidecars-status.txt") < _qa.index("run depth_curve")
   and r'\"sidecars\": {' in _qa, _qa[:300])

print("serve/cpu-sidecars.md says who brings the group up -- the doc and the code are one claim")
_md = open(os.path.join(ROOT, "serve", "cpu-sidecars.md"), encoding="utf-8").read()
for _f in ("serve/native.sh", "serve/serve.sh", "bench/relaunch.sh", "setup.py"):
    ck(f"(37) cpu-sidecars.md's table has a row for {_f}", _f in _md, _md[:300])
ck("(38) it names the hook and the counter rather than restating a policy the code owns",
   "lib/after-up.sh" in _md and "lib/sidecar-count.awk" in _md, _md[:300])
ck("(39) it says out loud which skips exist, and where the waiter's output goes",
   "SIDECARS=off" in _md and "AFTER_UP_STALE" in _md and "sidecars-<label>.log" in _md, _md[:400])
ck("(40) and that a measured arm carries the witness: STATUS before the first number",
   "sidecars-status.txt" in _md and "index.json" in _md, _md[:300])

print("serve/webui.sh -- the harvest: a Monitor restarted by hand carries the ENGINE's own recipe")
# Measured 2026-12-13 01:57 (notes/lora-injection.md, the window's restore): every port 200, the Monitor
# truthful, tools/recipe-check.py rc=1 with "21 environment knob(s) differ -- these change which kernel runs",
# each row saying `engine=None meta=<the tree's own value>`. The page had simply arrived with the restart
# shell's env. Two fake engines, one of them the OLDER one, so "oldest" and "recipe carrier" are different
# processes and the choice is observable: the worker starts first and carries 2 names, `vllm serve` carries 60.
Z = " ".join("R9K_ZFAKE%02d=%d" % (i, i) for i in range(60)) + " R9700_ZFAKE=1"
def _spawn(argv0, envs):
    # The background half goes OFF THE PIPES and lives longer than the suite: a bare `sleep 40 &` inside a
    # subprocess.run holds the pipe open, so the wait blocks on it AND the fake expires before the harvest reads it.
    r = subprocess.run(["bash", "-c", "( export %s; exec -a %s sleep 400 ) >/dev/null 2>&1 & echo $!"
                        % (envs, argv0)], capture_output=True, text=True, cwd=ROOT, timeout=30)
    return r.stdout.strip().splitlines()[-1]
WORKER = _spawn('"VLLM::WorkerZ"', "R9K_ZWORK01=1 R9K_ZWORK02=2")
CARRIER = _spawn('"vllm serve --model zfake"', Z)
atexit.register(lambda: sh("kill %s %s 2>/dev/null" % (WORKER, CARRIER), env=FREE))
# The decoy is spawned FIRST, so its pid is the smaller: "the oldest vllm process" is the wrong rule, and a check
# that cannot tell the wrong rule from the right one would pass on a harvest of the real engine alone. `_hl` has to
# catch the SECOND line too -- the count is printed above the names, and a needle that only reads the count line
# never sees which names went.
_hl = lambda out: [l for l in out.splitlines() if "harvest" in l.lower() or "own recipe:" in l]
_rc, _o = sh("DRY=1 bash serve/webui.sh", env=FREE)
_names = _o.split("recipe:", 1)[1].splitlines()[0].split() if "recipe:" in _o else []
ck("(41) the harvest picks the process that CARRIES the recipe, not the oldest vllm process",
   int(WORKER) < int(CARRIER) and any("R9K_ZFAKE00" in l for l in _hl(_o))
   and not any("R9K_ZWORK01" in l for l in _hl(_o)),
   (_hl(_o)[:2] or ["no harvest line"])[0][:160])
ck("(42) all 60 of the carrier's R9K_ names go, plus the R9700_ one, named on one line",
   len([n for n in _names if n.startswith("R9K_ZFAKE")]) == 60 and "R9700_ZFAKE" in _names,
   "got %d R9K_ and %s" % (len([n for n in _names if n.startswith("R9K_ZFAKE")]),
                            "R9700_ZFAKE" in _names))
rc, out = sh("DRY=1 R9K_ZFAKE01=/tmp/mine bash serve/webui.sh", env=FREE)
_names2 = (out.split("recipe:", 1)[1].splitlines()[0].split() if "recipe:" in out else [])
ck("(43) a name the CALLER already set wins over the engine's, and is not counted as harvested",
   "R9K_ZFAKE01" not in _names2 and "R9K_ZFAKE02" in _names2
   and any("harvested %d" % (60 + 1 - 1) in l for l in _hl(out)),
   "names=%d, expect harvested %d (the carrier's %d less the one the caller set)"
   % (len(_names2), 60 + 1 - 1, 60 + 1))
rc, out = sh("STOP=1 WEBUI_PORT=8381 PAGES=http://127.0.0.1:8381 bash serve/webui.sh", env=FREE)
ck("(44) the STOP path harvests nothing: it exits above the harvest, with the port map's own page",
   not _hl(out), out[:160])
rc, out = sh("ENGINE_PID=999999 bash serve/webui.sh", env=FREE)
ck("(45) an unreadable ENGINE_PID says so rather than reporting a harvest of nothing",
   "no readable /proc/999999/environ" in out, out[:160])
rc, out = sh("WEBUI_HARVEST=0 ENGINE_PID=999999 bash serve/webui.sh", env=FREE)
ck("(46) WEBUI_HARVEST=0 says NOTHING at all -- the header promised that, so the block keeps it",
   not _hl(out), (_hl(out)[:1] or [""])[0][:160])

print("FAIL" if fail else "all checks passed")
sys.exit(1 if fail else 0)

# STATUS is a shell string, but its two measured sentences are not: both come out of serve/lib/asr-auto.py. A
# copied sentence in the shell is how STATUS, the Monitor and the docs become three claims that drift.
_sh = open(os.path.join(ROOT, "serve", "sidecars.sh"), encoding="utf-8").read()
ck("STATUS asks asr-auto.py for the scenario recommendation and the meeting recipe rather than carrying its own",
   'asr-auto.py --recommend' in _sh and 'asr-auto.py --recipe' in _sh
   and "cluster-threshold=0.9" not in _sh, _sh[-400:])
