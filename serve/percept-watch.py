#!/usr/bin/env python3
"""serve/percept-watch.py - the perception layer's Monitor: a stdlib-only observer of the run journal and of the box.

The perception layer is CLI-shaped (serve/percept.sh runs sherpa binaries per file), so there is no
:PORT to poll -- the data source is the run journal percept.sh appends (.r9700-state/percept-runs.jsonl,
one line per run) plus a live look at the same things the launcher's own guards check: the binary, the
two model files, the pinned core range, MemAvailable against MEM_FLOOR. Observe only, like embed-watch:
nothing written, nothing in any path a diarization takes.

Why it looks like embed-watch.py: the contract is the same -- a tiny page per sidecar family, webui.py's
machinery is vLLM-shaped and a sherpa binary publishes nothing. Same first card as the embedding page
carries: the memory the incident notes watch (MemAvailable, Committed_AS, swap, PSI), because the
acceptance in serve/cpu-sidecars.md is stated in exactly those numbers.

GET /health answers 200 (the gateway's liveness probe), GET /state.json the payload, GET / the page.
"""
import argparse
import collections
import importlib.util
import json
import re
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATE = {"meta": {}}


def journal_tail(path, n=200):
    # one bad line (a reader arriving mid-append) must cost that line, not the whole ledger -- the shared
    # reader skips it and keeps the rest
    if STATS is not None:
        return STATS.read_journal(path, n)
    try:
        lines = Path(path).read_text(errors="replace").splitlines()[-n:]
        return [json.loads(ln) for ln in lines if ln.strip()]
    except (OSError, ValueError):
        return []


def read_host():
    """The acceptance numbers: MemAvailable, Committed_AS, swap, PSI. Same reads as embed-watch.py's
    read_host() minus the per-serve RSS (the perception layer owns no resident RSS between runs --
    that is what CLI shape means, and it is the point)."""
    h = {}
    for kind in ("cpu", "memory", "io"):
        try:
            m = re.search(r"some_avg=(\d+\.\d+|\d+)", Path(f"/proc/pressure/{kind}").read_text())
            if m:
                h[f"psi_{kind}"] = float(m.group(1))
        except OSError:
            pass
    try:
        txt = Path("/proc/meminfo").read_text()
        for k, g in (("MemTotal", "mem_total_kb"), ("MemAvailable", "mem_avail_kb"),
                     ("SwapTotal", "swap_total_kb"), ("SwapFree", "swap_free_kb"),
                     ("Committed_AS", "committed_as_kb")):
            m = re.search(rf"^{k}:\s+(\d+)", txt, re.M)
            if m:
                h[g] = int(m.group(1))
    except OSError:
        pass
    return h


def cpus_in(rng):
    for part in re.split(r"[,\s]+", rng or ""):
        if "-" in part:
            a, _, b = part.partition("-")
            try:
                yield from range(int(a), int(b) + 1)
            except ValueError:
                pass
        elif part.isdigit():
            yield int(part)


def online_cpus():
    try:
        txt = Path("/sys/devices/system/cpu/online").read_text().strip()
        for part in txt.split(","):
            a, _, b = part.partition("-")
            try:
                yield from range(int(a), int((b or a)))
            except ValueError:
                pass
    except OSError:
        return


def expand(p, meta):
    """The launcher resolves $MODEL_DIR/$HOME in a shell at run time; the regex over its source sees the
    literal. Resolve the same two variables so the inventory card stats the file a real run would stat."""
    if "$" not in str(p):
        return str(p)
    home = str(Path.home())
    md = str(meta.get("MODEL_DIR") or "") or str(Path.home() / "models/percept")
    out = str(p).replace("$MODEL_DIR", md.replace("$HOME", home)).replace("$HOME", home)
    # per-task model dirs (ASR_MODEL_DIR, TTS_MODEL_DIR): the launcher nests them, the page has to unfold
    # them the same way or it would stat a literal "$ASR_MODEL_DIR/..." and report a file that exists as
    # missing -- the exact class of lie this page exists to avoid.
    for k in sorted([k for k in meta if k.endswith("_DIR")], key=len, reverse=True):
        out = out.replace("$" + k, str(meta[k]))
    # ... and unfold once more, because those values are themselves written as "$MODEL_DIR/...": without a
    # second pass the page stats a literal "$MODEL_DIR/..." and reports a file that exists as missing.
    for k in sorted([k for k in meta if k.endswith("_DIR")], key=len, reverse=True):
        out = out.replace("$" + k, str(meta[k]))
    out = out.replace("$MODEL_DIR", md).replace("$HOME", home)
    return out if "$" not in out else out


# Per task, the files serve/percept.sh's NEED= list refuses without. Kept here as data because the page
# must not re-derive them from a shell at run time -- it parses the launcher instead -- and because the
# L2 tasks (asr, tts) are exactly the ones a missing vocoder breaks silently.
# The scenario recommendation and the auto rule live in one file (serve/lib/asr-auto.py) so that STATUS, this
# page and the docs cannot drift into three different claims about which profile to ask for.
def _load_asr_auto():
    spec = importlib.util.spec_from_file_location("asr_auto",
                                                  Path(__file__).resolve().parent / "lib" / "asr-auto.py")
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:
        return None


ASR_AUTO = _load_asr_auto()


def _load_percept_stats():
    """The ledger arithmetic lives in one file (serve/lib/percept-stats.py) because serve/webui.py aggregates the
    same rows for the Monitor on the engine's port -- two aggregations are two claims."""
    spec = importlib.util.spec_from_file_location("percept_stats",
                                                  Path(__file__).resolve().parent / "lib" / "percept-stats.py")
    if spec is None:
        return None
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        return m
    except Exception:
        return None


STATS = _load_percept_stats()

TASK_FILES = {
    "diarize": (("SEG_MODEL", "segmentation-3.0.onnx"), ("SPK_MODEL", "campplus.onnx")),
    "asr": (("ASR_MODEL", "sense-voice-zh-en-ja-ko-yue-int8/model.int8.onnx"),
            ("ASR_TOKENS", "sense-voice-zh-en-ja-ko-yue-int8/tokens.txt")),
    # optional files: the zh accuracy profile and the punctuation pass are flags, not required state -- a
    # missing one is a capability the box does not have today, never a broken task.
    "asr?": (("FIRERED_MODEL", "fire-red-asr2-ctc-zh_en-int8/model.int8.onnx"),
             ("FIRERED_TOKENS", "fire-red-asr2-ctc-zh_en-int8/tokens.txt"),
             ("PUNCT_MODEL", "punct-ct-transformer-zh-en-vocab272727-int8/model.int8.onnx")),
    # AED is its own optional group because ASR_ENGINE=auto escalates into it: the page has to be able to say
    # "auto 会升级" or "auto 不会升级", and lumping it in with the punctuation model hides which part is absent.
    "asr-aed?": (("ASR_ENCODER", "fire-red-asr2-zh_en-int8/encoder.int8.onnx"),
                 ("ASR_DECODER", "fire-red-asr2-zh_en-int8/decoder.int8.onnx"),
                 ("AED_TOKENS", "fire-red-asr2-zh_en-int8/tokens.txt")),
    "tts": (("TTS_ACOUSTIC", "matcha-icefall-zh-baker/model-steps-3.onnx"),
            ("TTS_VOCODER", "vocos-22khz-univ.onnx"),
            ("TTS_TOKENS", "matcha-icefall-zh-baker/tokens.txt"),
            ("TTS_LEXICON", "matcha-icefall-zh-baker/lexicon.txt")),
}


def _by_task(txt):
    """`diarize 48-63 · asr 64-79 ...` back into a dict -- built once in main() from the launcher."""
    out = {}
    for part in (txt or "").split("·"):
        k, _, v = part.strip().partition(" ")
        if k and v:
            out[k] = v
    return out


def inventory(meta):
    """The same checks serve/percept.sh refuses on, per task, reported instead of enforced."""
    inv = {}
    bin_name = meta.get("SHERPA_BIN") or "sherpa-onnx-offline-speaker-diarization"
    # shutil.which covers both a bare name on PATH and an absolute path from native.env (it checks the
    # executable bit when the value contains a slash), which is what the launcher's own guard sees.
    inv["binary"] = shutil.which(expand(bin_name, meta))
    # One install, one binary per task: the machine-local file names SHERPA_HOME and every task takes its
    # own executable from $SHERPA_HOME/bin, so "is the binary there" is a per-task question.
    home = expand(meta.get("SHERPA_HOME", ""), meta) if meta.get("SHERPA_HOME") else ""
    inv["sherpa_home"] = home or None
    if not inv["binary"] and home:
        inv["binary"] = shutil.which(str(Path(home) / "bin" / bin_name))
    for key, var in (("SEG_MODEL", "segmentation"), ("SPK_MODEL", "embedding")):
        p = meta.get(key) or (Path(expand(meta.get("MODEL_DIR", ""), meta)) /
                             {"segmentation": "segmentation-3.0.onnx", "embedding": "campplus.onnx"}[var])
        p = Path(expand(p, meta))
        try:
            inv[var] = {"path": str(p), "mb": round(p.stat().st_size / 1e6, 1)}
        except OSError:
            inv[var] = {"path": str(p), "mb": None}
    # per-task inventory: same defaults the launcher falls back to, resolved through expand() the same way
    inv["tasks"] = {}
    for task, specs in TASK_FILES.items():
        rows, mb, miss = [], 0.0, 0
        for var, default in specs:
            p = Path(expand(meta.get(var) or (Path(expand(meta.get("MODEL_DIR", ""), meta)) / default), meta))
            try:
                sz = p.stat().st_size / 1e6
                mb += sz
                rows.append((p.name, round(sz, 1)))
            except OSError:
                miss += 1
                rows.append((p.name, None))
        inv["tasks"][task] = {"mb": round(mb, 1), "missing": miss, "files": rows}
    onl = set(online_cpus())
    pinned = list(cpus_in(meta.get("CORES", "48-63")))
    # None (rendered "-") where /sys has no online list -- a dev box -- rather than claiming every
    # pinned core is online; on the native box onl is populated and this is the guard's real number.
    inv["cores"] = {"range": meta.get("CORES", "48-63"),
                    "by_task": _by_task(meta.get("CORES_BY_TASK", "")),
                    "map": meta.get("CORES_BY_TASK", ""),
                    "online": len([c for c in pinned if c in onl]) if onl else None}
    h = read_host()
    floor = meta.get("MEM_FLOOR", "10")
    # None (rendered "-") when /proc has no meminfo at all, so the card cannot show a fake 0.0 next to
    # the "-" the host card shows; would_refuse stays False -- an unmeasurable floor refuses nothing.
    avail = h["mem_avail_kb"] / 1e6 if "mem_avail_kb" in h else None
    inv["guard"] = {"mem_avail_gb": (round(avail, 1) if avail is not None else None), "floor_gb": floor,
                    "would_refuse": bool(avail) and avail < float(re.sub(r"\D.*", "", floor) or 10)}
    return inv


def state_json():
    runs = journal_tail(STATE["journal"])
    if STATS is None:                       # a page that cannot load its own stats module says so, loudly
        s = {"runs_total": len(runs), "runs_24h": 0, "fail_24h": 0, "per_task": {}, "per_engine": {},
             "escalated_24h": 0, "vad_24h": {}, "langs_24h": [], "engine_field_rows_24h": 0,
             "last": runs[-1] if runs else None, "rt_last": None, "rt_mean_24h": None,
             "stats_error": "serve/lib/percept-stats.py did not load"}
    else:
        s = STATS.summarize(runs)
    s["host"] = read_host()
    s["meta"] = STATE["meta"]
    s["inventory"] = inventory(STATE["meta"])
    return s


def card(title, body, cls=""):
    return f'<div class="c {cls}"><h3>{title}</h3>{body}</div>'


def html():
    s = state_json()
    h, inv, last = s["host"], s["inventory"], s["last"]

    def f(x, n=1):
        return "-" if x is None else f"{x:,.{n}f}"

    age = "-" if not last else f'{int((time.time() - last["ts"]) / 3600)} h ago'
    lastline = ("-" if not last else
                f'{time.strftime("%m-%d %H:%M", time.localtime(last["ts"]))} · {last.get("task")} · '
                f'audio {f(last.get("audio_s"))}s in {f(last.get("wall_s"))}s · <b class="{"g" if last.get("rc") == 0 else "r"}">'
                f'rt {f(last.get("rt"), 1)}× · rc {last.get("rc")}</b>')
    # Precomputed: which profile answered in the last 24 h, how often auto escalated, and which way the VAD
    # auto rule actually went -- all three were measured facts, and all three were invisible on this page until
    # the ledger grew the fields. The sentence is built by the shared stats module, not here.
    engline = STATS.engline(s, f) if STATS is not None else "台账统计不可用"
    runs_c = card("运行台账（CLI 形态：这里就是指标源）",
                  f"<p>最近运行 {lastline}<br>距上次 {age}<br>"
                  f"24 h：{s['runs_24h']} 次，失败 {s['fail_24h']}，rt 均值 {f(s['rt_mean_24h'], 1)}×<br>"
                  f"{engline}<br>"
                  f"<small>台账 = .r9700-state/percept-runs.jsonl（percept.sh 每次运行一行）。rt < 1× 先查 §4 的线程/绑核；"
                  f"两个已知声音并成一个说话人是聚类阈值问题，不是管道坏了 —— 先试 num_clusters=2。</small></p>",
                  "" if s["runs_24h"] else "y")
    # Precomputed so no backslash lands inside an f-string expression (PEP 701 is 3.12+; the box may run 3.10).
    refuse = '<b class="r">会拒跑</b>' if inv['guard']['would_refuse'] else '放行'
    # One line per task: what its guard stats, and how fast it last actually ran. L2 holds nothing resident
    # between files, so "齐备 + 最近 rt" IS the whole answer for asr/tts, and a missing count is the page's
    # version of the launcher's printed skip.
    per = s.get("per_task", {})
    parts = []
    for t, v in inv["tasks"].items():
        cores_t = (inv["cores"].get("by_task") or {}).get(t)
        bit = f"{t}：{f(v['mb'])} MB · 绑核 {cores_t or '-'} "
        bit += f"<b class='r'>缺 {v['missing']} 件</b>" if v["missing"] else "齐备"
        if t.endswith("?"):
            parts.append(f"{t[:-1]} 可选档：{f(v['mb'])} MB "
                         + (f"<b class='y'>缺 {v['missing']} 件</b>" if v["missing"] else "就绪"))
            continue
        e = per.get(t)
        bit += f" ｜ 最近 rt {f(e['last_rt'], 1)}×（24 h {e['runs_24h']} 次）" if e else " ｜ 本机未跑过"
        parts.append(bit)
    # the aed pair is what `auto` escalates into and what the meeting recipe asks for, so its absence is a
    # capability the box lacks, not a broken task -- and its presence must not be reported as a gap either
    # (the first attempt had this condition inverted and printed the warning on a box that had the model)
    aed_grp = inv['tasks'].get('asr-aed?')
    aed_ok = bool(aed_grp) and not aed_grp['missing']
    home = inv["sherpa_home"]
    inv_c = card("运行时与模型（launcher 守卫的现场版）",
                 f"<p>binary <b>{inv['binary'] or '未找到'}</b>"
                 f"{'' if not home else ' （SHERPA_HOME ' + home + '/bin，每个任务各取自己的可执行文件）'}<br>"
                 + "<br>".join(parts) + "<br>"
                 + (f"<b>{ASR_AUTO.RECOMMEND_LONG}</b><br><b>{ASR_AUTO.RECIPE_MEETING}</b>"
                    + ("" if aed_ok else "　<b class='y'>本机缺 aed：auto 不会升级，会议/方言档不可用</b>") + "<br>")
                 if ASR_AUTO else ""
                 + "<br>"
                 f"绑核（按任务）{inv['cores']['map'] or inv['cores']['range']}｜ MEM_FLOOR 现况 {refuse} "
                 f"{f(inv['guard']['mem_avail_gb'])} / {inv['guard']['floor_gb']} GiB</p>",
                 "y" if inv['guard']['would_refuse'] or any(v['missing'] for v in inv['tasks'].values()) else "")
    meta = STATE["meta"]
    # "-" where /proc has no meminfo (dev box) instead of a fake 0.0; the real box fills all of these.
    mem = h["mem_avail_kb"] / 1e6 if "mem_avail_kb" in h else None
    mtot = h["mem_total_kb"] / 1e6 if "mem_total_kb" in h else None
    cas = h["committed_as_kb"] / 1e6 if "committed_as_kb" in h else None
    swp = ((h["swap_total_kb"] - h["swap_free_kb"]) / 1e6
           if "swap_total_kb" in h and "swap_free_kb" in h else None)
    psi_m = h.get("psi_memory")
    cls_m = "g" if (psi_m is None or psi_m < 5) else ("y" if psi_m < 20 else "r")
    mem_c = card("主机内存（验收的四项里有三项在这里）",
                 f"<p>MemAvailable <b>{f(mem)}</b> / {f(mtot)} GiB ｜ 验收线 ≥ 12 GiB<br>"
                 f"Committed_AS <b>{f(cas)}</b> / {f(mtot)} GiB（11-01 红线）<br>"
                 f"swap 已用 <b>{f(swp)}</b> GiB ｜ PSI memory some_avg {f(psi_m)}<br>"
                 f"<small>probe32 ±1% 与 pswpout 增量是 bench 协议的一部分，不在本页；本页盯常驻与红线。"
                 f"开发机（无 /proc）这几项为 - ，以真机读数为准。</small></p>",
                 cls_m)
    recipe = card("percept.sh recipe",
                  "<p>" + "<br>".join(f"{k} <b>{v}</b>" for k, v in meta.items() if v) + "</p>"
                  if meta else "<p>未读到 serve/percept.sh</p>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>r9700 perception monitor</title><style>
body{{background:#111;color:#ddd;font:14px/1.5 system-ui;margin:24px}}
h1{{font-size:18px}} h3{{margin:0 0 6px;font-size:13px;color:#8ab}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;max-width:1200px}}
.c{{background:#1c1f26;border:1px solid #2c313a;border-radius:8px;padding:12px 14px}}
b.g{{color:#6c6}} b.y{{color:#ec6}} b.r{{color:#e66}} .c.g{{border-color:#3a5}} .c.y{{border-color:#a83}} .c.r{{border-color:#a44}}
small{{color:#778}} p{{margin:6px 0}} a{{color:#8ab}}</style></head><body>
<h1>r9700 · perception layer monitor <small>observe only · <a href="/state.json">state.json</a></small></h1>
<div class="grid">{runs_c}{inv_c}{mem_c}{recipe}</div>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    KEY = None

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="text/html; charset=utf-8"):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/health", "/monitor/health"):
            return self.send(200, json.dumps({"status": "ok"}), "application/json")
        if Handler.KEY and self.headers.get("X-API-Key") != Handler.KEY:
            return self.send(401, json.dumps({"error": "bad key"}), "application/json")
        if self.path == "/state.json":
            return self.send(200, json.dumps(state_json()), "application/json")
        if self.path in ("/", "/monitor"):
            return self.send(200, html())
        self.send(404, json.dumps({"error": "not found"}), "application/json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--journal", default=None, help="percept-runs.jsonl path (default: <repo>/.r9700-state/)")
    ap.add_argument("--key", default=None)
    ap.add_argument("--launcher", default=None, help="path to serve/percept.sh for the recipe card")
    ap.add_argument("--sherpa-bin", default=None, help="what native.env says SHERPA_BIN is, if it says anything")
    ap.add_argument("--seg-model", default=None)
    ap.add_argument("--spk-model", default=None)
    ap.add_argument("--sherpa-home", default=None, help="one sherpa install; each task takes its binary from $SHERPA_HOME/bin")
    a = ap.parse_args()
    Handler.KEY = a.key
    here = Path(__file__).resolve().parent
    STATE["journal"] = a.journal or str(here.parent / ".r9700-state" / "percept-runs.jsonl")
    src = Path(a.launcher) if a.launcher else here / "percept.sh"
    try:
        meta = {}
        for k, v in re.findall(r"\$\{([A-Z_]+)(?::-|\?=)([^}]*)\}", src.read_text(errors="replace")):
            # First assignment wins: the launcher's case block gives several tasks the SAME variable name
            # (ASR_MODEL_DIR in the sensevoice branch and again in the firered one), and "last wins" made
            # the page report the default profile's models as missing because it had unfolded the accuracy
            # profile's directory.
            if k in meta:
                continue
            if k in ("TASK", "CORES", "THREADS", "MEM_FLOOR", "MODEL_DIR", "SHERPA_BIN", "SHERPA_HOME",
                     "SEG_MODEL", "SPK_MODEL", "JOURNAL", "ASR_MODEL_DIR", "ASR_MODEL", "ASR_TOKENS",
                     "VAD_MODEL", "TTS_MODEL_DIR", "TTS_ACOUSTIC", "TTS_VOCODER", "TTS_TOKENS",
                     "TTS_LEXICON", "SID", "OUT"):
                v = v.strip().strip('"')
                # THREADS defaults to the nested ${N_ONLINE:-8} form; the regex cannot finish it and the
                # real number is the online-cpu guard, so render the intent instead of the truncated text.
                if k == "THREADS" and (not v or "${" in v):
                    v = "(在线核数)"
                meta[k] = v
        # resolved at startup from --journal/default and what the server actually tails; the $( ) form in
        # the source would render as an expanded-looking literal in the recipe card.
        meta["JOURNAL"] = STATE["journal"]
        # CORES now defaults to $DEF_CORES, which the launcher sets per task inside its case block -- the
        # page reads those too, because "绑核" for this layer is a per-task question (48-63 diarize,
        # 64-79 asr/tts) and rendering the literal "$DEF_CORES" would be the page inventing a blank.
        text = src.read_text(errors="replace")
        by_task = {}
        for task in ("diarize", "asr", "tts", "align"):
            # plain search, not one greedy regex: the answer is the first DEF_CORES after THIS task's
            # label, and a `.*` in between happily walks to the next task's range and reports it.
            at = re.search(r"^\s+" + task + r"\)\s*$", text, re.M)
            if not at:
                continue
            nxt = re.search(r"\bDEF_CORES=(\S+)", text[at.end():])
            if nxt:
                by_task[task] = nxt.group(1)
        if by_task:
            meta["CORES_BY_TASK"] = " · ".join(f"{k} {v}" for k, v in by_task.items())
            meta.setdefault("CORES", by_task.get("diarize", "48-63"))
        STATE["meta"] = meta
    except OSError:
        pass
    # native.env values arrive through the wrapper, not through the regex: the file is the real-box home
    # of SHERPA_BIN/SEG_MODEL/SPK_MODEL, and the launcher would resolve them at run time.
    for k, v in (("SHERPA_BIN", a.sherpa_bin), ("SEG_MODEL", a.seg_model), ("SPK_MODEL", a.spk_model),
                 ("SHERPA_HOME", a.sherpa_home)):
        # (SHERPA_HOME and the L2 model vars come from the launcher source, which sources the machine-local
        # file itself -- the regex reads the fallbacks, and native.env's values land via --*-model flags.)
        if v:
            STATE["meta"][k] = v
    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"percept-watch: http://{a.bind}:{a.port}/  journal {STATE['journal']} (observe only)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
