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
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")
SCRIPT = os.path.join(ROOT, "tests", "render-pages.sh")


def run(*args: str, env: dict | None = None, cwd: str = ROOT) -> subprocess.CompletedProcess:
    e = dict(os.environ)
    e.pop("FIX", None)
    e.pop("BASE", None)
    e.update(env or {})
    # An explicit FIX in env means "render THIS payload" (the fixture tests); the script honours it over a live
    # door only when told so, because an unset FIX must keep the documented live-first order.
    if "FIX" in (env or {}):
        e["FIX_EXPLICIT"] = "1"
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
        """PATH stripped of node: the box may not have it, and setup calls this before the launch exists.

        The strip has to actually remove node: on a box where it lives in /usr/bin (a distro package),
        PATH=/usr/bin:/bin still finds it, so the test would prove nothing. Build a directory that holds
        everything the script needs before its node check except node itself, and point PATH there.
        """
        with tempfile.TemporaryDirectory(prefix="r9k-nonode-") as bindir:
            for tool in ("bash", "sh", "realpath", "dirname", "pwd", "awk", "sed", "grep", "curl",
                         "python3", "command", "printf", "cat", "test"):
                src = shutil.which(tool)
                if src:
                    os.symlink(src, os.path.join(bindir, tool))
            r = run(env={"PATH": bindir})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SKIP", r.stdout)
        if NODE:                                     # only meaningful where node normally exists
            self.assertRegex(r.stdout, r"nodejs|install node|node 18")

    def test_nothing_serving_and_no_fixture_is_a_skip_that_names_both_fixes(self):
        """The skip path needs all three sources gone: no live door, no saved fixture, no synthesiable payload.

        On a serving box the first is there by definition, and --synth can fill the other two from anywhere,
        so the honest statement of this test on such a box is that the path exists and says what it says;
        where a door answers, assert the script still exits 0 and renders rather than failing.
        """
        r = run(env={"PATH": "/usr/bin:/bin:/usr/local/bin", "FIX": "/nonexistent/pages.json",
                     "HOME": tempfile.mkdtemp(prefix="r9k-nohome-")})
        # HOME moved to an empty dir: the saved-fixture default ($HOME/logs/...) is gone with it, and so is
        # anywhere for --synth to write. What remains is the live door, if this box has one.
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # Three SKIPs exist and they are not the same SKIP: no node, nothing to render against, and a fixture
        # for the wrong page. Matching the bare word conflated the first two on 2026-12-07 -- node lives under
        # ~/.nvm on this laptop, so a stripped PATH takes the node branch and this assertion demanded a line
        # that branch never prints. A skip has to be identifiable by its own words, which is the whole rule
        # tests/render-pages.sh states about itself.
        if "nothing to render against" in r.stdout:
            self.assertIn("tools/monitor-fixture.py", r.stdout)   # it names how to make a fixture
        elif "no node on this box" in r.stdout:
            self.assertRegex(r.stdout, r"nodejs|install node|node 18")   # it names how to get one
        else:
            self.assertIn("rendering against:", r.stdout)         # or it rendered the live door, cleanly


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


def ring_constants():
    """{name: value} for the ring's own numbers, as serve/webui.py spells them, or {} when a name is gone.

    Read rather than written down: these assertions are about the product's rings, and a test carrying its own copy
    of the numbers passes while the product changes underneath it. Each constant is searched for by name and its
    absence returned as an absence, never as a default -- a default here would be the number that makes the test
    agree with itself.
    """
    import re
    src = (Path(ROOT) / "serve" / "webui.py").read_text()
    out = {}
    for name in ("HIST", "SLOW_STEP", "SLOW_KEEP"):
        m = re.search(rf"(?m)^{name} = ([0-9.]+)", src)
        if m:
            out[name] = float(m.group(1))
    return out


class ThePayloadItMakesIsACompleteProof(unittest.TestCase):
    """tools/monitor-fixture.py --synth: the four things no fallback can supply and no box may be missing."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r9k-synth-")
        self.out = os.path.join(self.tmp, "pages.json")
        r = subprocess.run(["python3", os.path.join(ROOT, "tools", "monitor-fixture.py"), "/dev/null",
                            "http://127.0.0.1:8080", self.out, "--synth"],
                           capture_output=True, text=True, cwd=ROOT, timeout=180)
        self.rc, self.r = r.returncode, r
        self.payload = json.load(open(self.out)) if os.path.exists(self.out) else None

    def test_it_writes_a_payload_with_no_journal_and_no_serve(self):
        self.assertEqual(self.rc, 0, self.r.stdout + self.r.stderr)
        self.assertTrue(self.payload)

    def test_it_carries_both_pages_blocks(self):
        st = self.payload["status"]
        for k in ("argv", "env", "meta"):
            self.assertIn(k, st, f"{k}: the About half is missing, so this payload proves one page not two")
        for k in ("gpus", "history", "history_slow"):
            self.assertIn(k, st, f"{k}: no live serve leaves this empty and the harness invents a BAD from it")

    def test_a_card_carries_the_bus_the_fault_note_names(self):
        """The harness fails a fault note whose bus no card row has -- and gpus:[] is what a downed box leaves."""
        buses = {str(g.get("bus", "")).lower() for g in self.payload["status"]["gpus"]}
        bycard = ((self.payload["status"].get("faults") or {}).get("by_card") or {})
        self.assertTrue(buses)
        for bus in bycard:
            self.assertIn(str(bus).lower(), buses, f"faults name {bus} and no card row carries it")

    def test_the_two_rings_are_different_lengths(self):
        """Pressing the 1 h button has to change something, which an empty ring cannot prove.

        The comparison used to be a point count -- len(history_slow) > len(history) -- and that inverted after a
        sidecar restart on this box: measured 2026-12-12 at 16:49, 16 minutes after the monitor came up, the rings
        read 70 slow against 90 fast and the assertion read as a regression in the page. The fast ring is HIST=90
        points one per poll_s (90 s of window); the slow ring is SLOW_KEEP=240 points one per SLOW_STEP=15 s, so
        it needs 90 x 15 s = 22.5 minutes merely to overtake the fast ring's LENGTH while already covering ten
        times its SPAN. What the 1 h button depends on is the span, not the count, so that is what is asserted:
        the slow ring must cover at least what the fast one covers, and must not be empty.
        """
        st = self.payload["status"]
        self.assertGreater(len(st["history"]), 10)
        self.assertGreater(len(st["history_slow"]), 5, "the 1 h ring is empty, so the button has nothing to show")
        k = ring_constants()
        for name in ("HIST", "SLOW_STEP", "SLOW_KEEP"):
            self.assertIn(name, k, f"serve/webui.py no longer sets {name}; this test cannot compute a span")
        poll = float(st.get("poll_s") or 1.0)
        # (a) the CONFIGURATION's claim: a full hour of trend must cover at least the default view's window.
        slow_cap, fast_cap = k["SLOW_KEEP"] * k["SLOW_STEP"], k["HIST"] * poll
        self.assertGreaterEqual(slow_cap, fast_cap,
                                f"the slow ring holds {slow_cap:.0f} s of trend and the fast one {fast_cap:.0f} s "
                                f"at poll_s={poll}: the 1 h button would show LESS than the default view")
        # (b) the LIVE claim, which is the one the restart exposed: right now, the slow ring must already cover
        # what the fast one covers. This bites for the first SLOW_STEP*HIST seconds of a monitor's life and holds
        # after that; it is kept because that window is exactly when a page is judged after a deploy.
        slow_span, fast_span = len(st["history_slow"]) * k["SLOW_STEP"], len(st["history"]) * poll
        self.assertGreaterEqual(slow_span, fast_span,
                                f"the slow ring covers {slow_span:.0f} s and the fast one {fast_span:.0f} s: the "
                                f"1 h view is SHORTER than the default one at this uptime")

    def test_it_survives_a_base_that_is_not_there(self):
        """--synth is FOR a box with nothing on it, so the dead-base path must be the one that works.

        Measured 2026-12-13 with production stopped for an eval arm: the fixture asked :8080/v1/models for the
        served name, bench/served_model.py reported the absent serve with `raise SystemExit(...)`, and
        monitor-fixture.py's `except Exception` did not catch it -- SystemExit is a BaseException. The fixture
        died rc=1 ("refusing to post a model name this process did not read from the serve") and six tests in
        this class went to ERROR with it, on a box that was merely idle. The port here is 9 (discard), so this
        test does not care whether anything is running: it asserts the FALLBACK, and that the row's name is
        "fixture" rather than a checkpoint this box was never asked about.
        """
        out = os.path.join(self.tmp, "dead.json")
        r = subprocess.run(["python3", os.path.join(ROOT, "tools", "monitor-fixture.py"), "/dev/null",
                            "http://127.0.0.1:9", out, "--synth"],
                           capture_output=True, text=True, cwd=ROOT, timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        payload = json.load(open(out))
        names = {row.get("model") for row in (payload["requests"]["requests"] or [])}
        self.assertTrue(names, "no synthetic rows: the payload is empty")
        self.assertEqual(names, {"fixture"},
                         "a dead base must name its rows 'fixture', not a model read from another box")

    def test_it_fills_gaps_only(self):
        st = self.payload["status"]
        # brandStack() takes the first dotted token from engine.vllm_version and labels it "vLLM x.y.z"; what
        # matters is that a version string is there to take. A live serve answers this itself (this box: bare
        # "0.32.0" from /version), --synth fills it only when absent, so assert the token, not the word.
        v = str(st.get("engine", {}).get("vllm_version", ""))
        self.assertRegex(v, r"\d+(?:\.\d+)+",
                         "brandStack() takes the dotted token from engine.vllm_version; without it the page cannot "
                         "name the engine and the harness says BAD rather than NOTE")


@unittest.skipUnless(NODE, "node is not on PATH here")
class BothPagesRenderClean(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="r9k-both-")
        self.out = os.path.join(self.tmp, "pages.json")
        subprocess.run(["python3", os.path.join(ROOT, "tools", "monitor-fixture.py"), "/dev/null",
                        "http://127.0.0.1:8080", self.out, "--synth"],
                       capture_output=True, text=True, cwd=ROOT, timeout=180, check=True)

    def test_the_render_harness_exits_zero_for_both(self):
        for page in ("about", "monitor"):
            r = subprocess.run([NODE, os.path.join(ROOT, "tests", f"render-{page}.mjs"), self.out],
                               capture_output=True, text=True, cwd=ROOT, timeout=180)
            self.assertEqual(r.returncode, 0, f"render-{page}:\n" + "\n".join(
                l for l in r.stdout.splitlines() if l.startswith("BAD") or "no title" in l))

    def test_no_slot_is_clipped_without_somewhere_to_say_what_was_clipped(self):
        """slot() buys a card's HEIGHT with an ellipsis. A clipped line with no title is a tail nobody can reach."""
        r = subprocess.run([NODE, os.path.join(ROOT, "tests", "render-monitor.mjs"), self.out],
                           capture_output=True, text=True, cwd=ROOT, timeout=180)
        self.assertNotIn("no title on a line that does not fit", r.stdout)
        # and the two that measured 45-55 characters on 2026-12-07 are now inside the column
        out = r.stdout
        for slot_id in ("waiting", "prompt-toks"):
            line = [l for l in out.splitlines() if l.startswith("  " + slot_id)]
            self.assertTrue(line, f"{slot_id} is not in the slot table; the markup moved")
            self.assertNotIn("BAD", line[0], f"{slot_id} still wraps: {line[0]}")


if __name__ == "__main__":
    unittest.main(verbosity=2)