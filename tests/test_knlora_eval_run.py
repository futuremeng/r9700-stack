#!/usr/bin/env python3
"""The runner: KnowledgeLora's题集 asked of an engine that is already up, in run_eval.py's own format.

A fake engine speaks enough of the OpenAI shape to be told apart from a real one: `/v1/models` lists
the arms, `/v1/chat/completions` answers as SSE. What is asserted here is the ARTEFACT contract --
the education line diffs these files against `results2/`, so a renamed key is a broken handoff -- and
the two refusals (an arm the engine does not serve, an A arm with no corpus root).

Run: LD_LIBRARY_PATH=$HOME/opt/openmpi/usr/x86_64-linux-gnu LOCAL_ENV=/dev/null \
     $HOME/venv-r9700/bin/python -m unittest tests.test_knlora_eval_run
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNNER = REPO / "bench" / "knlora_eval.py"

QUESTIONS = [
    {"id": "e01", "doc": "bianji_benzhi", "single": True, "q": "编辑的定义是什么？",
     "key": "目的性、选择整理加工、促成出版。"},
    {"id": "n01", "doc": "c02_wenhuabenzhi", "single": False, "q": "文化的九板块是什么？",
     "key": "九板块：…"},
]
COURSES = {"_note": "x", "ch04": {"title": "t", "single_doc": "bianji_benzhi",
                                  "docs": {"bianji_benzhi": {"title": "节选", "file": "src/a.md"}}}}


class FakeEngine:
    """Serves /v1/models and an SSE chat completion. Records the models it was asked for."""

    def __init__(self, models):
        self.models = models
        self.seen = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"data": [{"id": m} for m in outer.models]}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("content-length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                outer.seen.append(req.get("model"))
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                if outer.thinking_only:
                    chunk = {"choices": [{"delta": {"reasoning": "想。"}}]}
                    self.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                else:
                    for piece in ("答", "案。"):
                        chunk = {"choices": [{"delta": {"content": piece}}]}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode("utf-8") + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.thinking_only = False
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()


def kl_dir(root: Path) -> Path:
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "eval_questions.json").write_text(json.dumps(QUESTIONS, ensure_ascii=False),
                                                        encoding="utf-8")
    (root / "data" / "courses.json").write_text(json.dumps(COURSES, ensure_ascii=False), encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "a.md").write_text("讲稿正文。", encoding="utf-8")
    return root


def run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(RUNNER)] + args, capture_output=True, text=True,
                          timeout=300)


class TheRun(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.root = Path(self._t.name)
        self.kl = kl_dir(self.root / "kl")
        self.out = self.root / "out"
        self.eng = FakeEngine(["Qwen4-35B-A3B", "q4real"])

    def tearDown(self):
        self.eng.stop()
        self._t.cleanup()

    def _run(self, *extra):
        return run(["--dir", str(self.kl), "--base", "http://127.0.0.1:%d" % self.eng.port,
                    "--out", str(self.out)] + list(extra))

    def test_it_writes_run_evals_own_artefacts(self):
        r = self._run("--arms", "base,q4real")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for arm in ("BASE", "Q4REAL"):
            p = self.out / ("eval_%s.json" % arm)
            self.assertTrue(p.is_file(), "run_eval.py's file name is eval_<ARM>.json")
            rows = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(sorted(row), sorted(["id", "q", "key", "doc", "single",
                                                      "ttft_s", "total_s", "answer", "reasoning",
                                                      "answered_from"]),
                                 "the row schema is the handoff contract")
            self.assertIsNotNone(rows[0]["ttft_s"], "TTFT is measured, not remembered")
            self.assertEqual(rows[0]["answer"], "答案。")

    def test_a_thinking_only_answer_is_labelled_not_read_as_silence(self):
        """This engine streams its thinking under `reasoning`, and a budget spent there leaves content empty."""
        self.eng.thinking_only = True
        r = self._run("--arms", "q4real")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = json.loads((self.out / "eval_Q4REAL.json").read_text(encoding="utf-8"))
        self.assertEqual(rows[0]["answer"], "", "content really was empty")
        self.assertEqual(rows[0]["reasoning"], "想。", "the thinking is kept, not dropped")
        self.assertEqual(rows[0]["answered_from"], "reasoning")
        pack = (self.out / "judge_pack.md").read_text(encoding="utf-8")
        self.assertIn("- ANSWER (reasoning): 想。", pack, "the judge must see what was said")

    def test_the_judge_pack_carries_key_and_answer_under_their_rubric(self):
        self._run("--arms", "q4real")
        pack = (self.out / "judge_pack.md").read_text(encoding="utf-8")
        self.assertIn("verdict 只认严格 true/false", pack)
        self.assertIn("### e01 [bianji_benzhi] 编辑的定义是什么？", pack)
        self.assertIn("- KEY: 目的性、选择整理加工、促成出版。", pack)
        self.assertIn("- ANSWER (content): 答案。", pack)

    def test_the_engine_is_asked_by_model_name_and_only_those_names(self):
        self._run("--arms", "base,q4real")
        self.assertEqual(sorted(set(self.eng.seen)), ["Qwen4-35B-A3B", "q4real"])

    def test_an_arm_the_engine_does_not_serve_is_a_refusal_naming_v1_models(self):
        r = self._run("--arms", "base,q4real,book_b")
        self.assertEqual(r.returncode, 2)
        self.assertIn("[BAD] arm(s) not served: book_b", r.stdout)
        self.assertIn("/v1/models", r.stdout)

    def test_the_a_arm_without_a_corpus_root_is_a_refusal_not_an_empty_prompt(self):
        r = self._run("--arms", "A")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--root", r.stdout)

    def test_the_a_arm_reads_its_material_from_root_and_truncates_it(self):
        r = self._run("--arms", "A", "--root", str(self.kl), "--a-arm-chars", "3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = json.loads((self.out / "eval_A.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 2)

    def test_a_corpus_file_missing_under_root_is_named(self):
        (self.kl / "src" / "a.md").unlink()
        r = self._run("--arms", "A", "--root", str(self.kl))
        self.assertEqual(r.returncode, 2)
        self.assertIn("src/a.md", r.stdout)

    def test_metrics_record_what_was_asked_of(self):
        self._run("--arms", "q4real", "--max-tokens", "77")
        m = json.loads((self.out / "server_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(m["arms"], ["q4real"])
        self.assertEqual(m["max_tokens"], 77)
        self.assertEqual(m["questions"], 2)
        self.assertIn("q4real", m["models"])

    def test_limit_takes_the_first_n_questions(self):
        self._run("--arms", "q4real", "--limit", "1")
        rows = json.loads((self.out / "eval_Q4REAL.json").read_text(encoding="utf-8"))
        self.assertEqual([r["id"] for r in rows], ["e01"])


class TheScore(unittest.TestCase):
    """The split their report quotes: e01-e30 is the 旧卷, n01-n54 the 新卷."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.p = Path(self._t.name) / "verdicts.jsonl"

    def tearDown(self):
        self._t.cleanup()

    def test_it_reproduces_the_baseline_30_of_84(self):
        rows = ([{"id": "e%02d" % i, "verdict": 1 if i <= 18 else 0} for i in range(1, 31)] +
                [{"id": "n%02d" % i, "verdict": 1 if i <= 12 else 0} for i in range(1, 55)])
        self.p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        r = run(["--score", str(self.p)])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("旧卷 18/30", r.stdout)
        self.assertIn("新卷 12/54", r.stdout)
        self.assertIn("合计 30/84", r.stdout)

    def test_a_verdict_of_zero_is_not_counted_as_a_half(self):
        self.p.write_text(json.dumps({"id": "e01", "verdict": 0}) + "\n"
                          + json.dumps({"id": "e02", "verdict": 1}) + "\n", encoding="utf-8")
        r = run(["--score", str(self.p)])
        self.assertIn("旧卷 1/2", r.stdout)


if __name__ == "__main__":
    unittest.main()
