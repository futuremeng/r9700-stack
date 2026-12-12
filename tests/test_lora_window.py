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
        self.assertIn("LORA=$LORA_FLAG", toks,
                      f"the boot array is {toks}: the arm reads the knob, so the contrast arm is the same serve")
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
        at = re.search(r"(?m)^LORA=\$LORA_FLAG ", SH)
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

class TheContrastArm(unittest.TestCase):
    """idle_cost is a claim about --enable-lora, and a claim needs the other side of it.

    Without LORA_FLAG=0 the only comparison available is production's TP4 receipt, and the difference it measures is
    TP, not the flag. And a probe that reached no model at all must not report as a measurement.
    """

    def test_the_contrast_arm_boots_the_same_serve_without_the_flag(self):
        self.assertIn("LORA_FLAG=${LORA_FLAG:-1}", SH, "the arm carries the flag unless told otherwise")
        boot = re.search(r"(?m)^BOOT_ENV=\(([^)]*)\)", SH, re.S).group(1)
        self.assertIn("LORA=$LORA_FLAG", boot.split(), "the boot reads the knob, so the contrast arm is the same arm")

    def test_the_contrast_arm_s_line_gate_demands_the_absence(self):
        m = re.search(r'elif \[ "\$LORA_FLAG" = 0 \]; then(.*?)^elif', SH, re.S | re.M)
        self.assertIsNotNone(m, "no contrast branch in the line gate")
        self.assertIn('--enable-lora', m.group(1))
        self.assertIn("gate line FAIL", m.group(1),
                      "a contrast arm that carries the flags must fail, not report the same arm twice")
        self.assertIn("none of the four flags", m.group(1), "the PASS says what was proved: absence")

    def test_the_probe_is_aimed_at_the_arm_and_counted(self):
        self.assertIn('R9K_URL="$BASE"', SH, "the probe must read this arm's port; bench.py's default is the door")
        m = re.search(r'waves=\$\(grep -c .*\$OUT.probe32.txt.*', SH)
        self.assertIsNotNone(m, "the receipt's waves are not counted")
        self.assertIn('-ge 8', SH, "eight waves: 3x@32x300, 2x@32x1200, 3x@16x300")
        self.assertIn("gate idle_cost FAIL", SH)
        self.assertNotIn('gate idle_cost PASS "probe32 on the LoRA arm', SH,
                         "the version that trusted probe32.sh's exit status, which is its cat")

    def test_bench_reads_the_same_knob(self):
        bench = (ROOT / "bench" / "bench.py").read_text()
        self.assertIn('os.environ.get("R9K_URL"', bench,
                      "bench.py hardcoded the door: during a window that fronts a stopped engine")
        self.assertIn('http://localhost:8080', bench, "the default must not move -- other tools read this file")


class TheMountKnobs(unittest.TestCase):
    """Boot-mounting and hot-mounting prove different things, and the boot-mount failure hides the hot-mount answer."""

    def test_the_mount_can_be_declined(self):
        self.assertIn("LORA_MOUNT=${LORA_MOUNT:-1}", SH)
        self.assertIn('[ "$LORA_MOUNT" = 1 ] &&', SH, "the pre-flight's mount is conditional, not automatic")

    def test_the_adapter_gates_can_be_pointed_without_mounting(self):
        self.assertIn("PATH_IN=${LORA_NAME:-", SH)
        self.assertIn("ADAPTER_PATH=${LORA_PATH:-", SH)
        self.assertIn("PATH_IN_SEEN=$PATH_IN", SH, "the receipt names what the gates were aimed at")

class TheRestoreEnvironment(unittest.TestCase):
    """The restore runs in the BOX's environment, not the arm's.

    Measured 2026-12-12, two ways in one window: the window's exported LOCAL_ENV_DROP travelled into
    `setup.sh --launch native`, the restore dropped PORT with it, native.sh fell back to its repo default 8080 --
    the door's own port -- and production died behind a running gateway with "OSError: [Errno 98] Address already
    in use"; and the arm's R9K_FP8_MOE_TO_MXFP4=0, set to make its MoE LoRA-capable, would have travelled the
    other way into production, whose record says 1. Same shape as bench/relaunch.sh's ten deviations.
    """

    def test_the_restore_scrubs_what_the_arm_set(self):
        self.assertIn("RESTORE_UNSET=$(env | sed -nE", SH, "the R9K_* names are read off the environment")
        # The named half, read off its own line: `assertIn(knob, SH + anything)` is true of every knob that
        # appears anywhere in the file, which is the vacuous shape this suite keeps having to un-learn.
        named = re.search(r'(?m)^RESTORE_UNSET="\$RESTORE_UNSET (.*)"$', SH)
        self.assertIsNotNone(named, "the named half of the scrub is not on one line")
        for knob in ("LOCAL_ENV_DROP", "PORT", "LORA", "LORAS", "LORARANK", "LORACPU", "LORA_MODULES"):
            self.assertIn("-u " + knob, named.group(1), f"the restore is not told to drop {knob}")
        self.assertIn(r"s/^(R9K_[A-Z0-9_]+)=.*/-u " + chr(92) + "1/p", SH, "and the R9K_* half is read off the environment")
        m = re.search(r"(?m)^\s*eval env \$RESTORE_UNSET bash setup.sh --launch native", SH)
        self.assertIsNotNone(m, "the restore is invoked through the scrub, not beside it")
        self.assertNotIn('\n  bash setup.sh --launch native >"$OUT.restore.txt"', SH,
                         "an unscrubbed invocation is still here")

    def test_the_window_keeps_its_own_copy_of_the_knobs(self):
        """The receipt reads os.environ at the end. If the restore's unset ran in the window's own shell, the
        receipt would record the very names it is there to record."""
        self.assertIn('"r9k_env": {k: v for k, v in sorted(os.environ.items())', SH)
        self.assertIn("eval env $RESTORE_UNSET", SH, "a subprocess, not an unset in this shell")
        body = SH.split("RESTORE_UNSET=", 1)[1]
        self.assertNotIn("unset R9K", body, "the window unsetting its own facts")

    def test_the_drop_list_returns_what_the_caller_gave(self):
        m = re.search(r"(?m)^_LORA_DROP_IN=.*$", SH)
        self.assertIsNotNone(m, "no memory of the caller's drop-list")
        self.assertIn("${_LORA_DROP_IN% PORT}", SH, "the window's own PORT comes off again")


class TheBoxEnv(unittest.TestCase):
    """The window sources the box's defaults so its receipt can record them -- and then has to hand its own port
    back, or the arm launches onto production's socket."""

    def test_the_box_defaults_are_sourced(self):
        self.assertIn('. "$ROOT/serve/lib/localenv.sh"', SH)
        self.assertIn('"r9k_env"', SH, "the receipt records the R9K_* the arm really ran with")

    def test_port_is_handed_back_to_the_window(self):
        m = re.search(r"(?m)^LOCAL_ENV_DROP=.*$", SH)
        self.assertIsNotNone(m, "no drop-list: native.env's PORT=8180 becomes the arm's own default")
        self.assertIn("PORT", m.group(0))
        self.assertIn("export LOCAL_ENV_DROP", SH, "localenv.sh reads the drop-list from the environment")
        # Positions of the STATEMENTS, not of the words: the comment above the source mentions the name twice.
        # Anchored at line starts: the comment above the source quotes BOTH names, so plain index() found the
        # comment's copy of `PORT=${PORT:-8182}` first and the ordering read backwards.
        drop = re.search(r"(?m)^LOCAL_ENV_DROP=\$\{LOCAL_ENV_DROP", SH)
        src = re.search(r'(?m)^\. "\$ROOT/serve/lib/localenv.sh"', SH)
        port = re.search(r"(?m)^PORT=\$\{PORT:-", SH)
        self.assertIsNotNone(drop and src and port, "one of the three statements is not at a line start")
        drop, src, port = drop.start(), src.start(), port.start()
        self.assertLess(drop, src, "the drop-list has to be set before the file is read")
        self.assertLess(src, port, "and the arm's own default after it, or the file's port wins")


class TheWitness(unittest.TestCase):
    """The receipt's two shapes are read from the launches' own records. The first draft typed them in, and the arm
    it described booted --max-num-seqs 16 while the text said 8."""

    def test_the_shapes_are_read_not_typed(self):
        self.assertIn("def shape(path):", SH)
        self.assertIn('shape(prod_meta)', SH)
        self.assertIn('shape(arm_meta)', SH)
        self.assertNotIn('"TP4 max-len 262144 nseq 32', SH, "the hardcoded pair is still here")
        self.assertIn("UNREADABLE", SH, "a missing record reads as missing, not as a default")

    def test_the_production_port_is_named_once_and_the_arm_s_follows(self):
        self.assertIn("PROD_META=${PROD_META:-$HOME/r9700-web-meta-8180.json}", SH)
        self.assertIn('"$PROD_META" "$META"', SH)


class TheBootArm(unittest.TestCase):
    """The arm has to be the arm that fits, and the wait has to be in the unit its knob is named after."""

    def test_the_wait_is_a_deadline_not_an_iteration_count(self):
        self.assertIn("DEADLINE=$(( $(date +%s) + READY_SECS ))", SH,
                      "READY_SECS is seconds; `seq \"$READY_SECS\"` with a 5 s sleep is 75 minutes")
        self.assertNotIn('for _ in $(seq "$READY_SECS")', SH)
        self.assertIn("sleep 5", SH)

    def test_the_boot_notices_the_launcher_dying(self):
        """An OOM at second 60 is a failure at second 60, not a serve that is still coming up. native.sh ends in
        `exec vllm serve`, so the window's own child pid IS the API server."""
        self.assertIn("PID=$!", SH)
        # Twice, and the first of them breaks the wait: `assertIn` alone stayed green when the wait's guard was
        # replaced by `sleep 0`, because the DIAGNOSIS half of the same expression still carries the needle. The
        # header-vs-body trap again, in a file whose header quotes the very lines being asserted.
        self.assertGreaterEqual(SH.count('kill -0 "$PID"'), 2, "the guard appears only where it does not matter")
        wait = SH.split("PID=$!", 1)[1].split("done", 1)[0]
        self.assertIn('kill -0 "$PID" 2>/dev/null || break', wait, "the wait does not notice the launcher dying")
        m = re.search(r'BOOT_WHY="the launcher exited', SH)
        self.assertIsNotNone(m, "the two failures are not told apart")
        self.assertIn("${BOOT_WHY:-", SH, "the gates report why, not just that")

    def test_the_default_arm_is_the_one_that_fits(self):
        """Recomputed from the numbers the comment quotes, not transcribed from it: production's own workers read
        7.85 GiB a rank at TP4, so the weights total 31.4 GiB against a 31.86 GiB card and a 29.95 GiB budget at
        util 0.94. One card cannot hold the model, which is what the first attempt of this window measured."""
        m = re.search(r"(?m)^TP=\$\{TP:-([0-9]+)\}", SH)
        g = re.search(r"(?m)^GPUS=\$\{GPUS:-([0-9,]+)\}", SH)
        self.assertIsNotNone(m and g, "TP/GPUS have no default")
        tp, gpus = int(m.group(1)), g.group(1).split(",")
        self.assertEqual(len(gpus), tp, f"TP={tp} needs TP cards, GPUS names {len(gpus)}")
        # rsplit, not split: the header says "See TP=${TP:-2} below", so the FIRST mention is a comment above the
        # arithmetic and cutting there left `head` without a single number to check.
        head = SH.rsplit("TP=${TP:-", 1)[0]
        per_rank = float(re.search(r"took ([0-9]+\.[0-9]+) GiB", head).group(1))
        card = float(re.search(r"a card of ([0-9]+\.[0-9]+) GiB", head).group(1))
        util, budget = (float(x) for x in re.search(r"a budget of ([0-9.]+) x [0-9.]+ = ([0-9.]+) GiB", head).groups())
        self.assertAlmostEqual(util * card, budget, places=2, msg="the budget the comment quotes is not util x card")
        total = per_rank * 4                       # production is TP4 and the experts shard across TP
        self.assertGreater(total, budget, "one card holds the whole model: TP1 could work, and the default says otherwise")
        self.assertLess(per_rank * tp, budget, f"this arm's own weights do not fit at TP{tp}")
        self.assertGreater(budget - per_rank * tp, 5.0, f"TP{tp} leaves under 5 GiB a card for KV at util {util}")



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
        """Both shapes are read off the records, so the receipt cannot quote a shape nobody booted."""
        self.assertIn('"production_shape": shape(prod_meta)', SH)
        self.assertIn('"arm_shape": shape(arm_meta)', SH)
        self.assertIn("not_comparable", SH, "the receipt says which numbers are comparable with which")
        self.assertNotIn("TP4 max-len 262144 nseq 32", SH, "the typed-in pair is still here")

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