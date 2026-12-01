#!/usr/bin/env python3
"""serve/lib/percept-stats.py -- the arithmetic over the perception layer's run ledger, in one file.

The perception layer is on demand: it publishes no port to poll, so its live numbers ARE
`.r9700-state/percept-runs.jsonl` (one row per `serve/percept.sh` run). Two surfaces read that ledger --
serve/percept-watch.py (its own page on PERCEPT_WATCH) and serve/webui.py (the Monitor on the engine's port,
which cannot fan out to a page it does not own) -- and an aggregation written twice is two claims. This file is
the claim; the surfaces only render it.

What the summary answers, in the order the last round of measurements made each of them worth asking:

  per_task      is anything running at all, and how fast it last was
  per_engine    which ASR profile actually answered (the profiles differ by 7-25 CER points per accent group)
  escalated     how often ASR_ENGINE=auto paid for a second decode -- measured to fire on everything here, so
                the count is a cost readout, not a feature
  vad_24h       which way the VAD auto rule went (through the VAD cost 40 points of CER on meeting slices)
  langs_24h     the language tag the recognizer claimed (a wrong tag was the diagnosis for a far-field speaker)

`engine_field_rows_24h` is reported so a page can say "this ledger predates those fields" instead of showing a
zero that is really an unknown.
"""
import json
import time

TAIL_DEFAULT = 400


def read_journal(path, tail=TAIL_DEFAULT):
    """The last `tail` rows, tolerating a truncated last line (the launcher appends with >>, and a reader that
    arrives mid-write must not turn a half row into a crash or a zero)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-tail:]
    except OSError:
        return []
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if isinstance(r, dict):
            rows.append(r)
    return rows


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def summarize(rows, now=None):
    now = now if now is not None else time.time()
    day = [r for r in rows if now - r.get("ts", 0) < 86400]
    ok = [r for r in day if r.get("rc") == 0]
    rts = [_num(r.get("rt")) for r in ok]
    rts = [x for x in rts if x]

    per_task = {}
    for r in ok:
        t = r.get("task") or "?"
        e = per_task.setdefault(t, {"last_rt": None, "runs_24h": 0})
        e["runs_24h"] += 1
        if _num(r.get("rt")):
            e["last_rt"] = r["rt"]          # the ledger is append-only, so the last one wins

    per_engine, escalated, vad_split, langs, keyed = {}, 0, {}, {}, 0
    for r in day:
        if (r.get("task") or "") != "asr":
            continue
        if "engine_final" in r:
            keyed += 1
        # an old row predates the field; saying "not recorded" beats inventing an engine name to look up
        # the data value stays language-neutral ("unknown"), because this dict is rendered by a Chinese page
        # (serve/percept-watch.py) and by a Latin-font page (serve/web/monitor.js) -- an embedded label would
        # be a glyph the web subset does not own. Each surface names it in its own language.
        eng = r.get("engine_final") or r.get("engine") or "unknown"
        e = per_engine.setdefault(eng, {"runs": 0, "fails": 0, "last_rt": None, "audio_s": 0.0, "wall_s": 0.0})
        e["runs"] += 1
        if r.get("rc") != 0:
            e["fails"] += 1
        if _num(r.get("rt")):
            e["last_rt"] = r["rt"]
        for k in ("audio_s", "wall_s"):
            v = _num(r.get(k))
            if v:
                e[k] += v
        if str(r.get("escalated", 0)) == "1":
            escalated += 1
        v = str(r.get("vad") or "?")
        vad_split[v] = vad_split.get(v, 0) + 1
        for tag in str(r.get("langs") or "").split(","):
            tag = tag.strip()
            if tag:
                langs[tag] = langs.get(tag, 0) + 1

    return {"runs_total": len(rows), "runs_24h": len(day), "fail_24h": len(day) - len(ok),
            "per_task": per_task, "per_engine": per_engine, "escalated_24h": escalated,
            "vad_24h": vad_split, "langs_24h": sorted(langs.items(), key=lambda kv: (-kv[1], kv[0]))[:3],
            "engine_field_rows_24h": keyed,
            "last": rows[-1] if rows else None,
            "rt_last": (_num(rows[-1].get("rt")) if rows else None),
            "rt_mean_24h": (sum(rts) / len(rts)) if rts else None}


def engline(s, fmt=None):
    """One line of prose over the per-engine summary, shared for the same reason the math is: a sentence written
    in two files is two sentences. `fmt` is the page's number formatter (they differ in dash-vs-zero style)."""
    f = fmt or (lambda v, n=1: "-" if v is None else f"{v:.{n}f}")
    bits = []
    for eng0, v in sorted(s.get("per_engine", {}).items(), key=lambda kv: -kv[1]["runs"]):
        eng = "未记录（旧行）" if eng0 == "unknown" else eng0
        bits.append(f"{eng} <b>{v['runs']}</b> 次（rt {f(v['last_rt'], 1)}×，音频 {f(v['audio_s'], 0)} s / "
                    f"墙钟 {f(v['wall_s'], 0)} s" + (f"，失败 {v['fails']}" if v["fails"] else "") + "）")
    out = "24 h 按引擎：" + " · ".join(bits) if bits else "24 h 内没有 asr 运行"
    esc = s.get("escalated_24h") or 0
    out += f" ｜ auto 升级 {esc} 次"
    if esc:
        out += ('<br><small>升级 = 两遍解码。本机已实测：轻档把中文音频（含干净合成普通话）一律标成 yue，'
                '所以 auto 等于永远升级 —— 它是诊断，不是省钱，见 serve/cpu-sidecars.md。</small>')
    vs = s.get("vad_24h") or {}
    if vs:
        # "<=30 s" written literally into HTML is swallowed as a tag opening -- it silently truncated this
        # sentence until the page was read back as text
        out += (f"<br>VAD 实际走法：直接解码 {vs.get('0', 0)} 次 · 过 VAD {vs.get('1', 0)} 次"
                + (f" · 未记录 {vs.get('?', 0)} 次" if vs.get("?") else "")
                + f"（auto 规则：30 s 以内视为已切好；会议切片上过 VAD 是 40 个 CER 点的代价）")
    lg = s.get("langs_24h") or []
    if lg:
        out += "<br>识别器自报语言标签：" + " · ".join(f"{t}×{n}" for t, n in lg)
    if not s.get("engine_field_rows_24h"):
        out += ('<br><small>台账里还没有 engine_final/escalated 字段（都是旧运行写的行）—— '
                '下一次 percept.sh 运行起才有数。</small>')
    return out
