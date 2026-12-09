#!/usr/bin/env python3
"""bench/spec_yield.py, stdlib-only: the two columns, the engine's self-report, and three skips with three words.

Rung 0 of notes/reaching-16.md has to be right before it is run, because it is the number every later rung will be
compared against -- and because it prints a measurement that looks fine when nothing ran. So the checks are about
arithmetic and about absence, and they run on a laptop against a stub server: no torch, no GPU, no engine.

    python3 tests/test_spec_yield.py          # or pytest -q
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import spec_yield as sy                                                # noqa: E402


def metrics_text(width: int, drafts: int, draft_tokens: int, accepted: int, per_pos=None) -> str:
    """A /metrics body in the shape vLLM 0.33.0 emits for these counters, help lines and all."""
    out = ["# HELP vllm:spec_decode_num_drafts Number of spec decoding drafts.",
           "# TYPE vllm:spec_decode_num_drafts counter"]
    if width:
        out.append(f"vllm:spec_decode_num_drafts{{engine=\"0\",model_name=\"m\"}} {drafts}.0")
        out.append(f"vllm:spec_decode_num_draft_tokens{{engine=\"0\",model_name=\"m\"}} {draft_tokens}.0")
        out.append(f"vllm:spec_decode_num_accepted_tokens{{engine=\"0\",model_name=\"m\"}} {accepted}.0")
        # A per-position counter is cumulative like any other: each position's count is accepted/width per round
        # multiplied by the rounds, i.e. accepted/width in total. A constant 1.19 there would divide to 0.01.
        pos = per_pos if per_pos is not None else ([accepted / width] * width if drafts and width else [])
        for i, v in enumerate(pos):
            out.append(f'vllm:spec_decode_num_accepted_tokens_per_pos{{engine="0",position="{i}"}} {v:.3f}')
    else:
        out.append("vllm:num_requests_running{engine=\"0\"} 0.0")
    out.append("vllm:iteration_tokens_total_bucket{le=\"1.0\"} 12.0")     # must NOT be picked up
    return "\n".join(out) + "\n"


class Server(BaseHTTPRequestHandler):
    """A stub engine whose counters behave like a real engine's: cumulative, and advanced by serving.

    body=None means 'generate cumulatively from how much has been served' -- which is what makes a delta of one
    request non-zero. A fixed body is the no-drafter and zero-round cases, where the counters must NOT move.
    """

    width = 2
    body = None
    served = 0

    @classmethod
    def reset(cls):
        cls.width, cls.body, cls.served = 2, None, 0

    def log_message(self, *a):                                         # noqa: D - silence the test run's stderr
        pass

    def do_GET(self):
        if self.path == "/metrics":
            payload = self.body if self.body is not None else \
                metrics_text(self.width, 100 * self.served, 200 * self.served, 119 * self.served)
        elif self.path == "/v1/models":
            payload = json.dumps({"data": [{"id": "stub-model"}]})
        else:
            payload = "{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        Server.served += 1
        payload = json.dumps({"usage": {"completion_tokens": 201}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload.encode())


class TestArithmetic(unittest.TestCase):
    def test_mal_follows_the_engine_own_docstring_not_a_house_style(self):
        # vllm 0.33.0 metrics.py: 1 + accepted/drafts, "conventionally including bonus tokens"
        self.assertAlmostEqual(sy.yield_of({"vllm:spec_decode_num_drafts": 100.0,
                                            "vllm:spec_decode_num_accepted_tokens": 119.0})["mal"], 2.19, 3)

    def test_the_two_columns_are_never_the_same_number(self):
        y = sy.yield_of({"vllm:spec_decode_num_drafts": 100.0, "vllm:spec_decode_num_accepted_tokens": 119.0})
        self.assertAlmostEqual(y["accepted_per_round"], 1.19, 3)
        self.assertAlmostEqual(y["mal"], 2.19, 3)
        self.assertNotEqual(y["accepted_per_round"], y["mal"])

    def test_width_is_draft_tokens_over_rounds_and_is_a_report_not_an_assumption(self):
        y = sy.yield_of({"vllm:spec_decode_num_drafts": 100.0, "vllm:spec_decode_num_draft_tokens": 200.0,
                         "vllm:spec_decode_num_accepted_tokens": 119.0,
                         "vllm:spec_decode_num_accepted_tokens_per_pos[0]": 60.0,
                         "vllm:spec_decode_num_accepted_tokens_per_pos[1]": 40.0})
        self.assertAlmostEqual(y["draft_tokens_per_round"], 2.0, 3)
        self.assertEqual(y["engine_reported_width"], 2)

    def test_position_labels_are_kept_separately_and_ordered(self):
        d = {"vllm:spec_decode_num_drafts": 100.0}
        for k, v in {1: 40.0, 0: 60.0}.items():
            d[f"vllm:spec_decode_num_accepted_tokens_per_pos[{k}]"] = v
        y = sy.yield_of(d)
        self.assertEqual(list(y["per_pos"]), ["vllm:spec_decode_num_accepted_tokens_per_pos[0]",
                                              "vllm:spec_decode_num_accepted_tokens_per_pos[1]"])

    def test_a_drafter_that_never_ran_is_none_and_not_one(self):
        y = sy.yield_of({})
        for key in ("mal", "accepted_per_round", "draft_tokens_per_round"):
            self.assertIsNone(y[key], f"{key} must be None; a zero-round window is not a yield of 1.0")


class TestParser(unittest.TestCase):
    def setUp(self):
        Server.reset()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_only_the_spec_counters_survive_the_parse(self):
        Server.body = metrics_text(2, 100, 200, 119)
        m = sy.metrics(self.base)
        self.assertEqual(m["vllm:spec_decode_num_drafts"], 100.0)
        self.assertIn("vllm:spec_decode_num_accepted_tokens_per_pos[1]", m)
        self.assertNotIn("vllm:iteration_tokens_total_bucket", m)
        self.assertNotIn("vllm:num_requests_running", m)

    def test_a_drafterless_engine_exits_four_and_names_the_launch(self):
        Server.body = metrics_text(0, 0, 0, 0)
        r = subprocess.run([sys.executable, "bench/spec_yield.py", self.base, "stub-model"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
        self.assertIn("no drafter", r.stdout)
        self.assertIn("MTP=2 bash serve/native.sh", r.stdout)
        self.assertIn("Dflash2", r.stdout)
        self.assertNotIn("MAL 1.", r.stdout)                        # no 1.0 dressed up as a result

    def test_a_dead_port_exits_two_and_names_what_would_produce_one(self):
        r = subprocess.run([sys.executable, "bench/spec_yield.py", "http://127.0.0.1:1", "stub-model"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("bash serve/native.sh", r.stdout)
        self.assertIn("sidecars-launch.log", r.stdout)

    def test_zero_rounds_for_a_workload_is_a_named_skip_with_a_reason(self):
        # The engine reports a drafter, but this window counted no round: say why, do not print MAL.
        Server.body = metrics_text(2, 0, 0, 0)
        r = subprocess.run([sys.executable, "bench/spec_yield.py", self.base, "stub-model"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertIn("SKIP", r.stdout)
        self.assertIn("no verification round", r.stdout)
        self.assertNotRegex(r.stdout, r"MAL \d")            # no number dressed as a yield

    def test_the_happy_path_prints_both_columns_and_the_comparators(self):
        Server.body = None                                              # cumulative: one served request = 100 rounds
        r = subprocess.run([sys.executable, "bench/spec_yield.py", self.base, "stub-model", "201"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("accepted/round 1.190", r.stdout)
        self.assertIn("MAL 2.190", r.stdout)
        self.assertIn("num_speculative_tokens=2", r.stdout)         # the engine's own report, not our assumption
        for who in ("DFlash2", "LoopMax"):
            self.assertIn(who, r.stdout)
        self.assertIn("GB300", r.stdout)                             # a comparator without its hardware is a rumour
        self.assertIn("H200", r.stdout)
        self.assertIn("different meters", r.stdout)                  # the lesson, printed where it is needed

    def test_a_receipt_carries_both_columns_and_its_comparators(self):
        import tempfile
        Server.body = None
        out = os.path.join(tempfile.mkdtemp(), "spec-yield.json")
        r = subprocess.run([sys.executable, "bench/spec_yield.py", self.base, "stub-model", "201", "--out", out],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(out) as f:
            rec = json.load(f)
        row = rec["rows"]["prose"]
        self.assertAlmostEqual(row["accepted_per_round"], 1.19, 3)
        self.assertAlmostEqual(row["mal"], 2.19, 3)
        self.assertEqual(rec["engine_reported_width"], 2)
        self.assertEqual(len(rec["comparators"]), len(sy.COMPARATORS))
        self.assertTrue(all(c["source"] for c in rec["comparators"]))

    def test_dry_touches_nothing_and_still_says_where_the_number_would_stand(self):
        before = Server.served
        r = subprocess.run([sys.executable, "bench/spec_yield.py", self.base, "--dry"],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(Server.served, before, "--dry must not send a request")
        self.assertIn("MAL", r.stdout)
        self.assertIn("bench/results/", r.stdout)


class TestProvenance(unittest.TestCase):
    def test_the_prompts_are_the_same_ones_the_selftest_uses(self):
        # A prose AL here and an acceptance rate measured by drafter_selftest.py have to be one measurement.
        with open(os.path.join(ROOT, "bench/ds41/drafter_selftest.py")) as f:
            src = f.read()
        self.assertIn("Write a 500-word essay about the history of lighthouses", src)
        self.assertIn("Write a complete Python module implementing an LRU cache class", src)

    def test_the_counter_names_exist_in_the_vllm_pin(self):
        # Pinned by string, because a rename upstream would otherwise show up as a silently empty window.
        with open(os.path.join(ROOT, "bench/ds41/spectune.py")) as f:
            src = f.read()
        for c in sy.COUNTERS.values():
            self.assertIn(c.split(":")[1].replace("_total", ""), src)
        self.assertIn(sy.PER_POS, src)

    def test_a_comparator_that_lost_its_config_is_a_test_failure(self):
        for who, value, src in sy.COMPARATORS:
            self.assertRegex(src, r"\d", f"{who} names no number or no hardware in its source")
            self.assertTrue(src.startswith(("notes/", "RadixArk", "arXiv", "MTP=")),
                             f"{who}'s source must say where it came from, got {src!r}")

    def test_the_note_this_serves_exists_and_names_the_rung(self):
        with open(os.path.join(ROOT, "notes/reaching-16.md")) as f:
            note = f.read()
        self.assertIn("reaching 16", note.lower())
        self.assertIn("spec_yield", note)


if __name__ == "__main__":
    unittest.main()