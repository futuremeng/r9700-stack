#!/usr/bin/env python3
"""tests/test_lora_window.py -- bench/lora_window.sh, read rather than run.

The window's expensive half is the half that stops production, so the checks here are of the kind
tests/test_lora_injection.py makes of serve/native.sh: the plan is read off the file, the knobs are checked against
the launcher that has to accept them, and a DRY run is executed to prove the script runs at all. What the DRY run
cannot prove -- the boot, the gates, the restore -- is checked structurally, because every one of those costs a
window.

Three facts each cost a measurement on this box on 2026-12-12 and are pinned here so they are not re-learned:
  * stop.sh lives at the REPO ROOT and is mode 644, so it is run as `bash stop.sh` -- notes/lora-injection.md §6
    step 1 said `serve/stop.sh`, which does not exist, and `./stop.sh` answers "Permission denied";
  * the restore is `setup.sh --launch native`, not bench/relaunch.sh: relaunch exports eight R9K_* knobs and runs
    serve/lib/after-up.sh in that environment, so production came back reading as ten env deviations;
  * PORT=8181 collides with this box's MONITOR port, so the default has to clear it -- the port map says so and
    native.sh refuses the launch ("the port map says no").
"""

import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SH = (ROOT / "bench" / "lora_window.sh").read_text()
NATIVE = (ROOT / "serve" / "native.sh").read_text()


def knobs_in_launcher(name):
    """Every name serve/native.sh assigns or reads, so a knob the window sets can be checked against it.

    `: ${NSEQ:=...}` is the shape that matters, and a regex missing the `$` finds nothing -- which then makes EVERY
    knob the window sets look unknown, and the assertion passes for the wrong reason. So the caller also checks the
    size of what came back.
    """
    return set(re.findall(r"(?:^|[\s{])\$?\{?([A-Z][A-Z0-9_]*)[:=]", name, re.M))


class ThePlan(unittest.TestCase):
    def test_it_stops_production_the_way_that_exists(self):
        self.assertIn("bash stop.sh --engine --yes", SH)
        self.assertTrue((ROOT / "stop.sh").exists(), "stop.sh is not at the repo root any more")
        self.assertFalse((ROOT / "serve" / "stop.sh").exists(),
                         "serve/stop.sh exists now -- the note and this script should say which")

    def test_the_stop_is_asked_for(self):
        """The expensive half has to be asked for: native.sh's own refusal is the precedent.

        Both of these read the BODY (after `set -uo pipefail`), not the file: the header explains the stop in words
        that contain the very strings being asserted, so a mutation that drops `--engine` from the real invocation
        leaves the needle present and the test green. That is how it was missed the first time.
        """
        body = SH.split("set -uo pipefail", 1)[1]
        self.assertIn('STOP_ACK=${STOP_ACK:-0}', SH)
        self.assertIn('elif [ "$STOP_ACK" != 1 ]; then', body)
        self.assertIn("exit 2", body)
        # The redirect too: the DRY branch's `say` line carries the same words in prose, so a mutation that drops
        # --engine from the real invocation left the bare needle present. Caught on the second mutation run.
        self.assertIn('bash stop.sh --engine --yes >"$OUT.stop.txt"', body, "the invocation, not the comment")

    def test_the_restore_is_the_recorded_path(self):
        self.assertIn("bash setup.sh --launch native", SH)
        body = SH.split("set -uo pipefail", 1)[1]
        self.assertNotIn("bash bench/relaunch.sh", body,
                         "relaunch.sh's eight R9K_* exports and its after-up.sh make production read as deviations"
                         " (the header may explain that; the plan may not invoke it)")

    def test_the_boot_carries_the_four_lora_knobs(self):
        """Read off BOOT_ENV, the array the boot actually runs from. The preview line carries LORA=1 too, so
        `assertIn("LORA=1", SH)` stayed green while the BOOT lost it -- `LORA=0` in the array is a serve with the
        route absent, which is the whole failure this window exists to disprove."""
        boot = re.search(r"(?m)^BOOT_ENV=\(([^)]*)\)", SH, re.S).group(1)
        toks = boot.split()
        self.assertIn("LORA=1", toks, f"the boot array is {toks}")
        for k in ("LORAS", "LORARANK", "LORACPU"):
            self.assertIn(k, SH, f"{k} is never set on the boot")
        self.assertIn("LORA_MODULES=", SH, "LORA_MODULES is the boot-mounted route; without it only hot-mount is proved")

    def test_every_knob_the_window_sets_exists_in_native_sh(self):
        """A knob the launcher does not know is a knob the window thinks it set. The names are read off the BOOT_ENV
        array and off the DRY preview line -- the two places the window actually speaks to native.sh -- and checked
        against native.sh's own assignments, not against this file's opinions."""
        boot = re.search(r"(?m)^BOOT_ENV=\(([^)]*)\)", SH, re.S)
        self.assertIsNotNone(boot, "no BOOT_ENV array to read")
        # One word per element: a bare ([A-Z]+=) regex also picks up the `$NAME=` inside a VALUE, which reported
        # BOOT_ENV, PATH_IN and T_DOWN as knobs the launcher was supposed to know.
        passed = {m.group(1) for tok in boot.group(1).split() if (m := re.match(r"([A-Z][A-Z0-9_]*)=", tok))}
        # The preview statement: from the first line that STARTS with LORA=1 (the header mentions it too, inside a
        # comment) to the `bash serve/native.sh` that consumes it. A DOTALL `.*` here swallowed the whole script and
        # reported BOOT_ENV, PATH_IN and T_DOWN as launcher knobs.
        at = re.search(r"(?m)^LORA=1 ", SH)
        self.assertIsNotNone(at, "no DRY preview line to read")
        region = SH[at.start():SH.index("bash serve/native.sh", at.start())]
        passed |= {m.group(1) for tok in region.split()
                   if (m := re.match(r"([A-Z][A-Z0-9_]*)=", tok))}
        self.assertIn("LORA", passed, "the preview should be reading the same knobs as the boot")
        launcher = knobs_in_launcher(NATIVE)
        self.assertGreater(len(launcher), 40,
                           f"only {len(launcher)} names found in serve/native.sh: the regex is not reading it, and"
                           " an empty needle set would make every knob look unknown")
        unknown = sorted(passed - launcher)
        self.assertEqual(unknown, [], f"the window sets {unknown} and serve/native.sh has no such knob")

    def test_the_default_port_clears_the_box_monitor(self):
        """The default has to survive the box's OWN port map, so the check asks native.sh rather than a regex.

        PORT=8181 is this box's MONITOR (native.env's WEBUI_PORT) and native.sh refuses a launch whose engine port
        belongs to something else: measured 2026-12-12, `PORT=8181 ... DRY=1` printed "the port map says no" and no
        launch line, while 8182 printed one. A regex over `r9k_ports` was not enough -- that tool reported the REPO
        defaults when the box file was not sourced, where 8181 collides with nothing, and the assertion passed
        vacuously.
        """
        m = re.search(r"(?m)^PORT=\$\{PORT:-([0-9]+)\}", SH)
        self.assertIsNotNone(m, "PORT has no default")
        port = m.group(1)
        env = dict(os.environ, LOCAL_ENV=str(Path.home() / ".config" / "r9700-stack" / "native.env"),
                   PORT=port, TP="1", GPUS="0", CTX="32k", WEBUI="off", LORA="1", DRY="1", FORCE="1", NAME="t")
        r = subprocess.run(["bash", "serve/native.sh"], capture_output=True, text=True, cwd=ROOT, env=env, timeout=600)
        self.assertIn("launch: ", r.stdout, f"PORT={port} got no launch line against the box's own map:\n"
                                            + (r.stdout + r.stderr)[-400:])
        self.assertNotIn("the port map says no", r.stdout + r.stderr)

class TheGates(unittest.TestCase):
    def test_the_negative_gate_is_there(self):
        """base:<adapter> must 404. A window without it has proved only that something answered."""
        self.assertIn("scoped", SH)
        self.assertIn('[ "$code" = 404 ]', SH)
        self.assertIn("base:$PATH_IN -> 404", SH)

    def test_the_load_gate_expects_plain_text_and_says_the_seconds(self):
        self.assertIn("/v1/load_lora_adapter", SH)
        self.assertIn("$((t1 - t0)) s", SH)

    def test_the_recipe_is_read_off_the_launch_not_off_the_plan(self):
        self.assertIn("r9700-web-meta", SH)
        self.assertIn("$META", SH)

    def test_a_failed_gate_leaves_nonzero(self):
        self.assertIn("exit 4", SH)
        self.assertIn('[ "$2" = FAIL ] && BAD=$((BAD + 1))', SH, "gate() must count, or exit 4 never fires")

    def test_the_idle_cost_gate_exists_and_is_opt_in(self):
        self.assertIn("idle_cost", SH)
        self.assertIn('PROBE=${PROBE:-0}', SH)
        self.assertIn("probe32.sh", SH)

    def test_the_receipt_names_the_shape_the_arm_is_not(self):
        self.assertIn("production_shape", SH)
        self.assertIn("nseq 8 nbt 4096 util 0.94", SH,
                      "the arm's own defaults must be in the receipt, or its throughput reads as production's")


class TheDryRun(unittest.TestCase):
    def test_dry_runs_and_touches_nothing(self):
        env = dict(os.environ, LOCAL_ENV="/dev/null", DRY="1")
        r = subprocess.run(["bash", "bench/lora_window.sh", "unittest"], capture_output=True, text=True,
                           cwd=ROOT, env=env, timeout=600)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
        self.assertIn("DRY: nothing was touched", r.stdout)
        self.assertIn("lora_check", r.stdout)
        self.assertIn("what index.json would contain", r.stdout)
        self.assertNotIn("launch:", r.stdout.split("what index.json")[0][-200:],
                         "the boot itself should be printed as a plan, not executed")

    def test_without_stop_ack_it_refuses_after_the_pre_flight(self):
        env = dict(os.environ, LOCAL_ENV="/dev/null")
        r = subprocess.run(["bash", "bench/lora_window.sh", "unittest"], capture_output=True, text=True,
                           cwd=ROOT, env=env, timeout=600)
        self.assertEqual(r.returncode, 2, (r.stdout + r.stderr)[-400:])
        self.assertIn("STOP_ACK=1 bash bench/lora_window.sh", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)