#!/usr/bin/env python3
"""tests/test_render_pages.py -- the page renderer is called by something, and a missing prerequisite is not a BAD.

tests/render-about.mjs and tests/render-monitor.mjs have always been able to prove a page without a browser, a GPU
or a venv -- they run the asset JS under node's `vm` against a payload. They went uncalled for weeks, which is the
same gap the CPU sidecar group had (notes/2026-12-07): a capability with no owner rots, because the last hand-run
is the last time anyone knew whether the thing worked. tests/render-pages.sh is the owner and setup.py step 6 is
the caller. This file holds the two properties that make that arrangement worth having:

  1. the wiring is real -- the script exists, parses, names both harnesses and both assets, and setup.py names it;
  2. it degrades instead of failing -- no node, nothing serving, or a fixture for the wrong page are all printed
     SKIPs with the command that would have fixed them, and exit 0. A setup that dies because an optional proof is
     unavailable is a setup that teaches people to pass --yes, and a BAD that is always the same BAD is a BAD
     nobody reads.

Stdlib only, no node, no GPU, no browser: `python3 tests/test_render_pages.py`. The node-dependent checks skip
themselves when node is not on PATH rather than failing.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")
SCRIPT = os.path.join(ROOT, "tests", "render-pages.sh")


def run(*args: str, env: dict | None = None, cwd: str = ROOT) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e.pop("FIX", None)
    e.pop("BASE", None)
    e.update(env or {})
    return subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, env=e, cwd=cwd, timeout=120)


class TheWiringIsReal(unittest.TestCase):
    def test_the_script_exists_and_parses(self):
        self.assertTrue(os.path.exists(SCRIPT))
        r = subprocess.run(["bash", "-n", SCRIPT], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_it_names_both_harnesses_and_both_assets(self):
        src = open(SCRIPT, encoding="utf-8").read()
        for path in ("tests/render-about.mjs", "tests/render-monitor.mjs",
                     "serve/web/about.js", "serve/web/monitor.js"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, path)), f"{path} is gone")
            self.assertIn(path, src, "the script names a path it no longer has")

    def test_setup_asks_for_it(self):
        """The caller is the whole fix. A renderer nobody invokes proves nothing about the next page."""
        with open(os.path.join(ROOT, "setup.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("tests/render-pages.sh", src, "setup.py step 6 no longer owes the page render")
        self.assertIn("render both pages", src)

    def test_the_reason_it_skips_is_a_command_and_not_an_apology(self):
        src = open(SCRIPT, encoding="utf-8").read()
        self.assertIn("tools/monitor-fixture.py", src, "no target: it must say how to make one")
        self.assertIn("command -v node", src, "no node: it must say how to get one")


class ItDegradesInsteadOfFailing(unittest.TestCase):
    def test_dry_prints_a_plan_and_touches_nothing(self):
        r = run(env={"DRY": "1"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("render:", r.stdout)

    def test_no_node_is_a_skip_with_an_install_line(self):
        """PATH stripped of node: the box may not have it, and setup calls this before the launch exists."""
        r = run(env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SKIP", r.stdout)
        if NODE:                                     # only meaningful where node normally exists
            self.assertRegex(r.stdout, r"nodejs|install node|node 18")

    def test_nothing_serving_and_no_fixture_is_a_skip_that_names_both_fixes(self):
        r = run(env={"PATH": "/usr/bin:/bin:/usr/local/bin", "FIX": "/nonexistent/pages.json"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SKIP", r.stdout)


@unittest.skipUnless(NODE, "node is not on PATH here; this file skips the render checks rather than failing them")
class AgainstAPayload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r9k-pages-")
        # An About payload: the block the About page reads and the Monitor page does not have
        about = {"status": {"mode": "merged", "port": 8080, "bind": "127.0.0.1", "poll_s": 5,
                            "model_name": "m", "engine": "vllm", "at": 1770000000,
                            "argv": ["python3", "-m", "vllm", "--language-model-only", "--port", "8080"],
                            "env": {"file": {"path": "/x/native.env", "exists": True,
                                              "vars": {"HOST": "127.0.0.1", "PORT": "8080", "CTX": "262144"}},
                                    "vars": {"CTX": "262144", "VLLM_USE_V1": "1"}},
                            # the engine's own label list: an empty one makes three checks fail for want of data
                            # rather than for want of a page, which is the false BAD this file is about
                            "config": {"_all": {"VLLM_USE_V1": "1", "CTX": "262144", "R9K_FP8_MOE_TO_MXFP4": "1"}},
                            "meta": {"mm_effective": "off"},
                            "live": {"gpu_util": 0.9}, "gpus": [], "host": {"cpus": 192}},
                 "host": {"cpus": 192}}
        self.about = os.path.join(self.tmp, "about.json")
        with open(self.about, "w", encoding="utf-8") as f:
            json.dump(about, f)
        # A Monitor payload without the requests block: right page, wrong fixture
        self.monitorish = os.path.join(self.tmp, "mon.json")
        with open(self.monitorish, "w", encoding="utf-8") as f:
            json.dump({"status": {"mode": "fixture", "live": {}, "gpus": []}}, f)

    def test_an_about_payload_renders_about_and_skips_monitor(self):
        r = run(env={"FIX": self.about})
        out = r.stdout
        self.assertIn("render-about: ok", out)
        self.assertIn("render-monitor: SKIP", out,
                      "a fixture for the wrong page was reported as a broken page: the false BAD this file exists "
                      "to stop reporting")

    def test_a_monitor_payload_skips_about_and_does_not_invent_a_verdict(self):
        r = run(env={"FIX": self.monitorish})
        out = r.stdout
        self.assertIn("render-about: SKIP", out)
        self.assertNotIn("render-about: ok", out)
        # no live box behind it: a BAD here is a hint about the fixture, and the script says so instead of counting
        # it as a page failure
        self.assertNotIn("a claim it does not make", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)