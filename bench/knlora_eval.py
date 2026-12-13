#!/usr/bin/env python3
"""KnowledgeLora's 84 questions, asked of an engine that is ALREADY UP.

Why not `run_eval.py` itself (read off the clone, 2026-12-13). It serves its own engine:

    [vllm, "serve", base_model, "--served-model-name", "base", "--enable-lora", "--max-loras", "2",
     "--max-lora-rank", "64", "--max-cpu-loras", "2", "--gpu-memory-utilization", "0.85",
     "--max-model-len", "24576", "--port", ...]

-- no `--tensor-parallel-size`, so ONE card; production's pack consumes 9.07 GiB per card at TP4, so
TP1 does not fit a 31.86 GiB R9700; and it carries none of the `R9K_*` knobs this pack's family needs.
It also kills whatever holds its port (`fuser -k`) and reads the 38 corpus files unconditionally, even
when no A arm is asked for.

So this drives the engine `serve/native.sh` brought up, on the SAME题集 (`data/eval_questions.json`,
84 questions with answer keys), the SAME request shape (chat completions, streaming, temperature 0) and
the SAME judge rubric (`judge_pack.md`, strict true/false against the answer key). What it writes is
`run_eval.py`'s own artefacts, so the education line can diff them against `results2/`:

    eval_<ARM>.json     one row per question: id, q, key, doc, single, ttft_s, total_s, answer
    judge_pack.md       KEY / ANSWER per question under the rubric their pack opens with
    server_metrics.json what was asked of, and by whom

Arms are MODEL NAMES on the engine (`--arms base,q4real`), not adapter directories: an adapter is
addressed as `"model": "<name>"`, and `/v1/models` is what says whether it is there. `--arms A` adds the
长上下文 arm, whose material comes from `--root` (the OpenMAICData checkout) exactly as theirs does.

Deviation to carry into the report: their Q4 baseline (30/84) was generated with transformers on a bf16
base at max_new_tokens 512; this asks an FP8/TP4 engine through vLLM at `--max-tokens` (default 1024,
their own advice: "下轮应提高到 1024+"). Same questions, same rubric -- not the same decoder.

    bench/knlora_eval.py --dir ~/data/knlora-eval/KnowledgeLora --base http://127.0.0.1:8182 \
        --arms base,q4real --out ~/logs/knlora-eval [--root ~/data/knlora-eval/OpenMAICData]
    bench/knlora_eval.py --score ~/logs/knlora-eval/verdicts.jsonl   # 旧卷/新卷 split
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def post(url: str, payload: dict, timeout: int = 900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode().strip()
    if not body:
        return {}
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {"_text": body}


def get_json(url: str, timeout: int = 60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def stream_chat(url: str, payload: dict, timeout: int = 900):
    """(first-token seconds, content, reasoning, total seconds).

    run_eval.py reads `delta.content` alone. This engine's stream carries the thinking under a THIRD
    key -- `reasoning`, not OpenAI's `reasoning_content` (measured on arm eval-q4, 2026-12-13: the delta
    keys are ['content', 'reasoning', 'role']) -- and a reasoning-model answer that spends the whole
    budget thinking leaves `content` EMPTY: 58 of 84 questions on the base arm, 28 of 84 with q4real,
    at max_tokens=1024. Reading content alone therefore scores the DECODER's budget, not the model.
    So both halves are collected and labelled; `answered_from` says which one answered.
    """
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    parts, why = [], []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                piece = d.get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(piece)
                w = d.get("reasoning") or d.get("reasoning_content")
                if w:
                    why.append(w)
    return ttft, "".join(parts), "".join(why), time.perf_counter() - t0


def old_paper(qid: str) -> bool:
    """Their split: e01-e30 is the 旧卷 (ch04 编辑本质), n01-n54 the 新卷 (the other nine courses)."""
    return qid.startswith("e")


def score(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = {"n": len(rows), "old": [0, 0], "new": [0, 0]}
    for r in rows:
        cell = out["old"] if old_paper(r.get("id", "")) else out["new"]
        cell[1] += 1
        if r.get("verdict") == 1:
            cell[0] += 1
    out["total"] = [out["old"][0] + out["new"][0], out["old"][1] + out["new"][1]]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="KnowledgeLora checkout")
    ap.add_argument("--base", default="http://127.0.0.1:8180")
    ap.add_argument("--arms", default="base,q4real", help="model names on the engine, comma separated")
    ap.add_argument("--root", default="", help="OpenMAICData checkout -- only the A arm reads it")
    ap.add_argument("--a-arm-chars", type=int, default=14000)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="", help="where the artefacts land")
    ap.add_argument("--score", default="", help="a verdicts jsonl: print the 旧卷/新卷 split and exit")
    ap.add_argument("--limit", type=int, default=0, help="first N questions (a smoke run)")
    args = ap.parse_args(argv)

    if args.score:
        s = score(Path(args.score))
        print("n=%d  旧卷 %d/%d  新卷 %d/%d  合计 %d/%d"
              % (s["n"], s["old"][0], s["old"][1], s["new"][0], s["new"][1],
                 s["total"][0], s["total"][1]))
        return 0

    if not args.dir or not args.out:
        ap.error("--dir and --out are required unless --score is given")

    kl = Path(args.dir).resolve()
    eqs = json.loads((kl / "data" / "eval_questions.json").read_text(encoding="utf-8"))
    if args.limit:
        eqs = eqs[: args.limit]

    models = [m["id"] for m in get_json(f"{args.base}/v1/models").get("data", [])]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    # "base" is their arm name for the pack with no adapter; here it is an ALIAS for whatever this
    # engine serves as its primary name (run_eval.py forces --served-model-name base, native.sh does not).
    served = {a: (models[0] if (a == "base" and models) else a) for a in arms}
    missing = [a for a in arms if a != "A" and served[a] not in models]
    print("[models]", models)
    if missing:
        print("[BAD] arm(s) not served: %s -- an adapter is addressed as model=<name>, and /v1/models "
              "is what says it is there." % ", ".join(missing))
        return 2
    for a in arms:
        if served[a] != a:
            print("[arm] %s -> model=%s" % (a, served[a]))

    docs = {}
    if "A" in arms:
        manifest = json.loads((kl / "data" / "courses.json").read_text(encoding="utf-8"))
        root = Path(args.root).resolve() if args.root else None
        if root is None:
            print("[BAD] the A arm needs --root (the OpenMAICData checkout); its %d corpus files are "
                  "read unconditionally by run_eval.py, and here only when asked." % 38)
            return 2
        for c in manifest.values():
            if not isinstance(c, dict) or "docs" not in c:
                continue
            for dkey, spec in c["docs"].items():
                f = root / spec["file"]
                if not f.is_file():
                    print("[BAD] corpus file missing under --root: %s" % spec["file"])
                    return 2
                docs[dkey] = f.read_text(encoding="utf-8")[: args.a_arm_chars]

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = {"engine": args.base, "models": models, "arms": arms, "served": served,
               "max_tokens": args.max_tokens,
              "temperature": args.temperature, "questions": len(eqs), "hot_load": {}}
    pack = ["# 判分包：事实准确率（对照 answer-content 判分器思路）\n\n",
            "对每题：verdict 只认严格 true/false；factual = 答案覆盖 answer key 的\n",
            "核心点且无与 key 冲突的硬错误（换了措辞算对，漏核心点或说反算错）。\n"]

    for arm in arms:
        results = []
        pack.append("\n## 臂 %s (model=%s)\n" % (arm, served[arm]))
        for e in eqs:
            if arm == "A":
                messages = [{"role": "system",
                             "content": ("你是出版学课程的助教。下面是本节讲稿材料，只依据它回答学生问题。\n\n"
                                         + docs.get(e["doc"], ""))},
                            {"role": "user", "content": e["q"]}]
            else:
                messages = [{"role": "user", "content": e["q"]}]
            ttft, answer, why, total = stream_chat(f"{args.base}/v1/chat/completions", {
                "model": served[arm], "max_tokens": args.max_tokens, "temperature": args.temperature,
                "stream": True, "messages": messages})
            from_ = "content" if answer.strip() else ("reasoning" if why.strip() else "none")
            results.append({"id": e["id"], "q": e["q"], "key": e["key"], "doc": e["doc"],
                            "single": e.get("single"), "ttft_s": round(ttft, 3) if ttft else None,
                            "total_s": round(total, 2), "answer": answer, "reasoning": why,
                            "answered_from": from_})
            shown = answer if answer.strip() else why
            pack.append("### %s [%s] %s\n- KEY: %s\n- ANSWER (%s): %s\n"
                        % (e["id"], e["doc"], e["q"], e["key"], from_, shown))
            print("[%s] %s ttft=%s total=%.1fs len=%d from=%s"
                  % (arm, e["id"], ("%.2f" % ttft) if ttft else "None", total, len(shown), from_),
                  flush=True)
        (outdir / ("eval_%s.json" % arm.upper())).write_text(
            json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    (outdir / "judge_pack.md").write_text("".join(pack), encoding="utf-8")
    (outdir / "server_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
    print("[done]", outdir, "-- judge it, then: bench/knlora_eval.py --score <verdicts.jsonl>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
