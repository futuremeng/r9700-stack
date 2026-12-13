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

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SH = (ROOT / "bench" / "lora_window.sh").read_text()
NATIVE = (ROOT / "serve" / "native.sh").read_text()
SERVE = (ROOT / "serve" / "serve.sh").read_text()


def lora_load_verdict_fn():
    """The lora_load_verdict() function as it stands, for tests that assert on its words."""
    m = re.search(r"(?ms)^lora_load_verdict\(\)(.*?)^\}$", SH)
    assert m, "no lora_load_verdict() to read"
    return m.group(0)


def knobs_in_launcher(name):
    """Every name serve/native.sh assigns or reads, so a knob the window sets can be checked against it.

    `: ${NSEQ:=...}` is the shape that matters, and a regex missing the `$` finds nothing -- which then makes EVERY
    knob the window sets look unknown, and the assertion passes for the wrong reason. So the caller also checks the
    size of what came back.
    """
    return set(re.findall(r"(?:^|[\s{])\$?\{?([A-Z][A-Z0-9_]*)[:=]", name, re.M))


def default_of(text, name):
    """A knob's own default, from whichever shape the file uses: `: ${N:=x}` in a launcher, `N=${N:-x}` in a window.

    The two shapes are on different lines in the two files (serve/native.sh puts four assignments on one line, the
    window one per line), and an anchored regex found two of the four and not the others -- a needle set that is
    short by half still satisfies an assertIsNotNone.
    """
    m = re.search(r"\$\{%s:=(\d+)\}" % name, text) or re.search(r"\$\{%s:-(\d+)\}" % name, text)
    return int(m.group(1)) if m else None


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
        self.assertIn("gate line FAIL", m.group(1),
                      "a contrast arm that carries the flags must fail, not report the same arm twice")
        self.assertIn("none of the flags", m.group(1), "the PASS says what was proved: absence")
        self.assertIn("$FLAGS", m.group(1),
                      "the absence is of the flags THIS arm would carry, not of a list written out in the branch:")
        flags = re.search(r'(?m)^FLAGS="([^"]+)"', SH)
        self.assertIsNotNone(flags, "the flag list is not a variable the gate reads")
        for f in ("--enable-lora", "--max-loras", "--max-lora-rank", "--max-cpu-loras"):
            self.assertIn(f, flags.group(1), f"$FLAGS never mentions {f}")
        self.assertIn('$FLAGS', m.group(1),
                      "the absence is of the flags this arm would have carried: a hard-coded list of four lets the"
                      " fifth (--fully-sharded-loras) off the hook, measured 2026-12-12")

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
        self.assertIn('PATH_IN_SEEN="${LM_NAMES[*]}"', SH, "the receipt names what the gates were aimed at")
        self.assertIn("pick_adapter", SH)
        self.assertIsNotNone(re.search(r"(?m)^parse_lm.*\npick_adapter", SH, re.S),
                             "...and it runs in the PRE-FLIGHT, so a DRY receipt already names the adapters --"
                             " before, the name was settled inside the arm-is-up branch, and DRY recorded nothing")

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

    def test_the_scrub_reads_the_boot_line_rather_than_a_hand_list(self):
        """Measured 2026-12-12, window q4lora4s: the scrub named nine knobs, the family had grown, and the one it
        missed cost production its Monitor. META is already EXPORTED when this window assigns it (native.env:83 names
        it, localenv.sh sources under `set -a`, and a reassignment keeps the attribute), setup.py's launcher_env()
        harvests it from serve/native.sh into `tmux new-session -e`, and serve/webui.sh takes it verbatim as
        --meta, so production's door described the arm: maxlen 32768, enable_lora true, boot_modules [book_a].

        So the assertion is not "META appears somewhere" -- it is that the NAMES COME FROM BOOT_ENV, which is the only
        place that can grow without this list following it, plus the names serve/native.sh derives from them.
        """
        self.assertIn('RESTORE_NAMES=$(printf \'%s\\n\' "${BOOT_ENV[@]}"', SH,
                      "the boot line's own names are not the source of the list")
        m = re.search(r"(?m)^for n in ([A-Z0-9_ ]+); do RESTORE_NAMES=", SH)
        self.assertIsNotNone(m, "the derived names are not read off one line")
        for name in ("META", "WEBUI_META", "WEBUI_PORT"):
            # Split, not substrings: "META" is inside "WEBUI_META", so a mutant that dropped META ALONE -- the one
            # that cost production its Monitor -- still satisfied `assertIn("META", line)`.
            self.assertIn(name, m.group(1).split(), f"native.sh derives {name} from a name this window sets, unscrubbed")
        self.assertIn('for n in $RESTORE_NAMES; do RESTORE_UNSET="$RESTORE_UNSET -u $n"; done', SH,
                      "the family is folded into the scrub, not merely computed")
        # Order: BOOT_ENV is built BEFORE the scrub, or the list is built out of nothing and the assertion above is
        # satisfied by a loop over an empty array.
        self.assertLess(SH.index("BOOT_ENV=(GPUS=$GPUS"), SH.index("RESTORE_NAMES=$("),
                        "the scrub is built before the boot line it reads")

    def test_the_tmux_server_is_cleared_too(self):
        """`env -u META` fixes the RESTORE's own environment; the poison was in the tmux SERVER's, which arm_watch()
        and the next launch read. `-u` takes one name per call: `-gu META -gu LORASHARD` is "too many arguments
        (need at most 2)" -- measured 2026-12-12, clearing it by hand after the window."""
        m = re.search(r'(?m)^\s*for n in \$RESTORE_NAMES; do\s*\n\s*tmux set-environment -gu "\$n"', SH)
        self.assertIsNotNone(m, "no per-name tmux clear of the server's environment")
        self.assertIn('tmux set-environment -u "$n"', SH, "the session-level copy is not cleared either")
        self.assertNotIn("set-environment -gu [A-Z0-9_]+ -gu", SH, "two names in one call is the shape that errors")
        self.assertLess(SH.index("tmux set-environment -gu"),
                        SH.index('eval env $RESTORE_UNSET bash setup.sh --launch native >'),
                        "the server is cleared after the restore, which is too late for what it spawns")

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
        self.assertIn("base:$nm -> 404", SH)
        self.assertIn('nm=${LM_NAMES[$i]}', SH, "the name is the adapter's own, per row: one loop, N adapters")

    def test_the_load_gate_expects_plain_text_and_says_the_seconds(self):
        self.assertIn("/v1/load_lora_adapter", SH)
        self.assertIn('lora_load_verdict "$code" "$OUT.load$tag" "$OUT.load$tag.err" "$nm" "$pa" "$((t1 - t0))"', SH,
                      "the call hands the verdict function the code, the body, the stderr, the book, the path and the seconds")
        self.assertIn("in %s s", lora_load_verdict_fn(), "and the verdict says how long the POST took")

    def test_residency_is_asked_before_anything_unloads_it(self):
        """Measured 2026-12-12, window q4lora4t2: `adapters` ran after the per-book unloads and reported
        "0 of 2 resident", which was true of that moment and false of the claim -- the same receipt said
        "models PASS 200, ids: Qwen4-35B-A3B,book_a,book_b" nine rows above. The gate list is the order of the story,
        so the list and the body have to agree."""
        lst = re.search(r'(?m)^GATE_LIST="([^"]+)"$', SH)
        assert lst, "no GATE_LIST line"
        names = lst.group(1).split()
        self.assertIn("adapters", names, names)
        self.assertLess(names.index("adapters"), names.index("load"), names)
        self.assertLess(names.index("adapters"), names.index("unload"), names)
        body = SH.split('elif [ "$T_UP" = 0 ]; then', 1)[1]
        res_at, unload_at = body.index('gate adapters'), body.index('v1/unload_lora_adapter')
        self.assertLess(res_at, unload_at, "the residency block must sit above the unloads in the body, not only in the list")

    def test_the_fan_out_sits_above_the_unloads_in_the_body(self):
        """q4lora4t4, 2026-12-12: book_a's cold pair measured 211ms/122ms, book_b's reload put the host at
        meminfoShmem=76G avail=0G, VllmWorker-1 died with exit code -9 at 20:30:18, and thrash and mixed then read
        "6 requests, only 0 answered". The body's order is the claim, so the fan-out block is pinned above the
        unload in the SCRIPT, not only in GATE_LIST."""
        body = SH.split('elif [ "$T_UP" = 0 ]; then', 1)[1]
        fan, unl, cold = (body.index("# MARK:fan-begin\n"), body.index("v1/unload_lora_adapter"),
                          body.index('gate "cold$tag"'))
        self.assertLess(fan, unl, "the wide batch is fired while every book is still mounted")
        self.assertLess(unl, cold, "and the cold hit is the last thing the arm is asked")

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


class TheVerdicts(unittest.TestCase):
    """The two per-book verdicts, CALLED, against the bodies window q4lora4t2 really wrote (17:05, receipts
    bench/results/lora-window-q4lora4t2-20261212-170512). Both gates were green-ish and both were asking the wrong
    question, so the verdicts live in functions the tests can call rather than in strings the tests grep."""

    @classmethod
    def setUpClass(cls):
        m = re.search(r"(?ms)^\s*# MARK:verdicts-begin\n(.*?)^# MARK:verdicts-end", SH)
        assert m, "no verdicts block to read -- the marker moved"
        cls.fns = m.group(1)
        cls.tmp = Path(tempfile.mkdtemp(prefix="r9k-verdicts-"))

    def run_one(self, fn, *args):
        # Concatenated, not %-formatted: the tail is full of %s for printf and $'\t' for IFS, and one format string
        # holding both is how the first version of this tried to take five substitutions with one argument.
        tail = ('\nIFS=$\'\\t\' read -r a b c d <<< "$(' + fn + ' "$@")"\n'
                'printf "%s\\t%s\\t%s\\t%s\\n" "$a" "$b" "$c" "$d"\n')
        script = "set -u\nPY=" + repr(sys.executable) + "\n" + self.fns + tail
        r = subprocess.run(["bash", "-c", script, "_"] + [str(a) for a in args],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(0, r.returncode, "the function died: %s" % r.stderr[-400:])
        return r.stdout.rstrip("\n").split("\t")

    def body(self, name, text):
        p = self.tmp / name
        p.write_text(text)
        return str(p)

    def test_an_already_resident_book_passes_in_the_engine_s_own_words(self):
        """The boot line mounted book_a, so the POST's second copy arrives at a resident adapter and vLLM answers
        400 "The lora adapter 'book_a' has already been loaded." -- residency, which is the gate's claim, answered.
        Read as a failure, the receipt said the mount had failed while bench/results/.../models listed both books."""
        real = ('{"error":{"message":"The lora adapter \'book_a\' has already been loaded. If you want to load the '
                'adapter in place, set \'load_inplace\' to True.","type":"InvalidUserInput"}}')
        st, det = self.run_one("lora_load_verdict", "400", self.body("load", real),
                               self.body("load.err", ""), "book_a", "/p/a", "12")[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("already resident", det, det)
        self.assertIn("load_inplace", det, "the engine's words travel with the verdict")

    def test_a_load_that_really_fails_still_fails(self):
        st, det = self.run_one("lora_load_verdict", "500", self.body("bad", ""),
                               self.body("bad.err", "Traceback: no such adapter module"), "book_a", "/p/a", "3")[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("no such adapter module", det, det)

    def test_a_missing_stderr_is_named_rather_than_blanked(self):
        st, det = self.run_one("lora_load_verdict", "500", self.body("bad2", "oops"),
                               str(self.tmp / "nowhere.err"), "book_a", "/p/a", "3")[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("(no stderr)", det, det)

    def test_an_answer_in_the_reasoning_channel_is_read(self):
        """Measured, the same window: 200 with content null, finish_reason "length", and the model's first 65 chars
        in `reasoning` -- the gate read `content` alone and printed "said: none" for a request that reached the
        model. Which channel spoke, and why the other was empty, is the receipt."""
        body = self.body("answer", json.dumps({"choices": [{"message": {"content": None,
                                                                        "reasoning": "The user is asking"
                                                                        " about Qwen Bloop"},
                                                           "finish_reason": "length"}]}))
        st, det = self.run_one("answer_verdict", "200", body, "book_a")[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("said on reasoning", det, det)
        self.assertIn("content=null", det, det)
        self.assertIn("finish_reason=length", det, det)

    def test_an_answer_with_content_says_so(self):
        body = self.body("answer2", json.dumps({"choices": [{"message": {"content": "Qwen Bloop is a series.",
                                                                         "reasoning": ""},
                                                            "finish_reason": "stop"}]}))
        st, det = self.run_one("answer_verdict", "200", body, "book_a")[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("said on content", det, det)
        self.assertIn("Qwen Bloop", det, det)

    def test_a_body_that_never_arrived_says_none_and_why(self):
        """A 000 with no file is the shape code_of's defect used to hide behind. The quote column is LAST in the
        tab-separated line because `IFS=<tab> read` strips a leading tab as whitespace -- measured against a missing
        body it printed "said: nothing -- " instead of "said: none -- no answer to read"."""
        st, det = self.run_one("answer_verdict", "000", str(self.tmp / "nowhere"), "book_a")[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("said: none", det, det)
        self.assertIn("no answer to read", det, det)


class TheCodeOf(unittest.TestCase):
    """code_of()'s output contract: three digits, one line. Window q4lora4t4's receipt read "mix-base=000000" for six
    dead requests, because curl's own -w prints 000 when nothing answered and `|| echo 000` appended a second one.
    A six-digit code is not a code, and it is the sort of number a reader skims past as "some failure"."""

    @classmethod
    def setUpClass(cls):
        m = re.search(r"(?m)^code_of\(\)(.*?)^\}$", SH, re.S)
        assert m, "no code_of() to read"
        cls.fn = m.group(0)
        cls.tmp = Path(tempfile.mkdtemp(prefix="r9k-codeof-"))

    def code(self, stub, url="http://127.0.0.1:9/x", out=None):
        out = out or (self.tmp / "body")
        script = ("set -u\n" + self.fn + "\n"
                  "curl() { " + stub + "; }\n"
                  + "code_of " + repr(url) + " " + repr(str(out)) + " -X POST -d '{}'\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        return r.stdout, r.stderr

    def test_a_dead_door_is_three_zeros_and_not_six(self):
        out, _ = self.code("printf '000'; return 7")
        self.assertEqual("000", out.rstrip("\n"), out)

    def test_a_dead_door_with_no_word_at_all_is_still_three_zeros(self):
        out, _ = self.code("true")
        self.assertEqual("000", out.rstrip("\n"), out)

    def test_two_zero_lines_collapse_to_one(self):
        out, _ = self.code("printf '000\\n000'")
        self.assertEqual("000", out.rstrip("\n"), out)

    def test_a_live_door_passes_its_code_through(self):
        out, _ = self.code("printf '200'")
        self.assertEqual("200", out.rstrip("\n"), out)


class TheFan(unittest.TestCase):
    """The three measurements the q4lora4s window was blocked on: a real cold hit, a batch wider than the ceiling,
    and a mixed batch. All three are verdict functions inside the same MARK:verdicts block, so they are CALLED here
    with stub rows rather than grepped out of the script."""

    @classmethod
    def setUpClass(cls):
        m = re.search(r"(?ms)^# MARK:verdicts-begin\n(.*?)^# MARK:verdicts-end", SH)
        assert m, "no verdicts block"
        cls.fns = m.group(1)
        cls.tmp = Path(tempfile.mkdtemp(prefix="r9k-fan-"))

    def sh(self, cmd):
        script = "set -u\nPY=" + repr(sys.executable) + "\n" + self.fns + "\n" + cmd
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, "the block died: %s" % r.stderr[-400:]
        return r.stdout.rstrip("\n").split("\t")

    def rows(self, name, text):
        p = self.tmp / name
        p.write_text(text)
        return str(p)

    def test_a_cold_hit_reports_the_pair_and_the_copy_it_paid(self):
        st, det = self.sh('cold_verdict 200 640 180 book_a 200')[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("cold hit 640ms, warm 180ms", det, det)
        self.assertIn("delta -460ms", det, "warm minus cold, the shape the receipt reads")
        self.assertIn("reload 200", det, det)

    def test_a_cold_hit_that_never_answered_fails(self):
        st, det = self.sh('cold_verdict 000 0 0 book_a 200')[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("nothing answered", det, det)

    def test_a_cold_hit_that_met_a_corpse_says_500_rather_than_nothing(self):
        """q4lora4t4, book_b: the reload took 17441ms and answered 500, because VllmWorker-1 was OOM-killed at
        20:30:18 while the host sat at meminfoShmem=76G avail=0G. "It never answered" is a claim about the door and
        is only true of 000; a 500 means the arm spoke, so the row has to carry the code."""
        st, det = self.sh('cold_verdict 500 17441 0 book_b 200')[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("the arm answered, and not with 200", det, det)
        self.assertIn("500", det, det)
        self.assertNotIn("nothing answered", det, det)

    def test_a_fan_reports_both_halves_separately(self):
        """book rows mean 105ms (n=2), base rows mean 205ms (n=2) from 120/90 and 300/110. The base half is matched
        against the LABEL, and the pattern here is the SHORT one -- "base", not "mix-base" -- because the first
        version matched `$1 == $SERVED_NAME` on the label, found nothing, and reported "base rows mean 0ms (n=0)"
        beside a PASS. With the pattern spelled out to the full label, an exact match and a regex agree, and the
        test stops being able to tell them apart; it is the short pattern that keeps the mutation honest."""
        f = self.rows("mix", "mix-book_a\t200\t120\nmix-base\t200\t300\nmix-book_b\t200\t90\nmix-base\t200\t110\n")
        st, det = self.sh('fan_verdict %s "book_a book_b" "base"' % repr(f))[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("book rows mean 105ms (n=2)", det, det)
        self.assertIn("base rows mean 205ms (n=2)", det, det)
        self.assertIn("slowest 300ms (mix-base)", det, det)

    def test_an_empty_half_is_named_rather_than_averaged(self):
        """The thrash batch fires books only, and `bsum/bn ? : 0` printed "base rows mean 0ms (n=0)" beside a PASS.
        Zero is a measurement; no row matching the pattern is a gap, and the gap names the pattern. Measured window
        q4lora4t6, 2026-12-12: "book rows mean 19461ms (n=6), base rows mean 0ms (n=0)" -- a set with nothing in
        it, reported as though it had been measured at zero."""
        f = self.rows("allbooks", "thrash-book_a-0\t200\t19417\nthrash-book_b-1\t200\t19471\n")
        st, det = self.sh('fan_verdict %s "book_a book_b" "Qwen4-35B-A3B"' % repr(f))[:2]
        self.assertEqual("PASS", st, det)
        self.assertIn("book rows mean 19444ms (n=2)", det, det)
        self.assertIn("no row matched [Qwen4-35B-A3B] of the 2", det, det)
        self.assertNotIn("0ms", det, "an empty half averaged to zero")

    def test_a_row_that_did_not_answer_is_named(self):
        f = self.rows("bad", "book_a\t200\t120\nbook_a\t400\t80\nbase\t200\t90\n")
        st, det = self.sh('fan_verdict %s "book_a" "base"' % repr(f))[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("book_a=400", det, "which rows, not merely a count")
        self.assertIn("only 2 answered", det, det)

    def test_no_rows_is_a_failure_rather_than_a_zero(self):
        st, det = self.sh('fan_verdict %s "book_a" "base"' % repr(str(self.tmp / "nope")))[:2]
        self.assertEqual("FAIL", st, det)
        self.assertIn("never ran", det, det)

    def test_fire_one_writes_label_code_and_milliseconds(self):
        out = self.tmp / "fanrows"
        # Concatenated, not %-formatted: the stub below is full of %s and $@ of its own, and one format string
        # holding a bash body plus five paths is how TheVerdicts.run_one first tried to take six arguments with one.
        # The stub sleeps, so the millisecond column has something real to be: a fire_one that wrote a literal 0
        # passed a `^[0-9]+$` assertion, which is to say it passed by not being measured.
        script = ("set -u\n" + self.fns + "\n" +
                  "code_of() { sleep 0.06; printf '%s' \"${*: -1}\" | grep -q book_a && echo 200 || echo 404; }\n"
                  + "fire_one lab-a http://x code_of " + repr(str(out)) + " " + repr(str(out) + ".a")
                  + " '{\"model\": \"book_a\"}'\n"
                  + "fire_one lab-b http://x code_of " + repr(str(out)) + " " + repr(str(out) + ".b")
                  + " '{\"model\": \"base\"}'\n"
                  + "cat " + repr(str(out)) + "\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(0, r.returncode, r.stderr[-300:])
        lines = r.stdout.strip().splitlines()
        self.assertEqual(2, len(lines), r.stdout)
        lab, code, ms = lines[0].split("\t")
        self.assertEqual("lab-a", lab)
        self.assertEqual("200", code, "the body reached the stub, so the gate really posted the model it named")
        self.assertRegex(ms, r"^[0-9]+$", "milliseconds, not seconds and not blank")
        self.assertGreaterEqual(int(ms), 50, "the stub slept 60ms, so a real clock is in this column")
        self.assertEqual("404", lines[1].split("\t")[1], "a body the stub does not know is not a pass")

    def test_the_fan_block_runs_and_honours_its_own_width(self):
        """The thrash and mixed blocks are RUN here, with a stub code_of, at THRASH_N=3 MIX_N=4 -- because the width
        is a knob (THRASH_N/MIX_N, in the script's header) and a loop that stopped at two rows would still pass every
        assertion written against the gate list. Rows on disk are the receipt: three wide-batch rows, four mixed ones,
        half of the mixed rows on books."""
        blk = SH.split("    # MARK:fan-begin", 1)[1].split("    # MARK:fan-end", 1)[0]
        assert blk.strip(), "the marked fan block is empty -- the anchors moved"
        out = self.tmp / "fanblock"
        script = ("set -u\nPY=" + repr(sys.executable) + "\n" + self.fns + "\n"
                  + "LM_NAMES=(book_a book_b)\nSERVED_NAME=Qwen4-35B-A3B\nPROMPT=hi\n"
                  + "BASE=http://127.0.0.1:9\nOUT=" + repr(str(out)) + "\nTHRASH_N=3\nMIX_N=4\nLORAS=2\n"
                  + "code_of() { sleep 0.01; echo 200; }\n"
                  + "gate() { printf 'GATE\t%s\t%s\n' \"$1\" \"$3\"; }\n"
                  + blk)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=180)
        self.assertEqual(0, r.returncode, "the block died: %s" % r.stderr[-400:])
        names = [l.split("\t")[1] for l in r.stdout.splitlines() if l.startswith("GATE")]
        self.assertEqual(["thrash", "mixed"], names, r.stdout[-300:])
        # "$FAN.rows" is an EXTENSION on the OUT prefix, as everywhere else here: OUT/fan.rows and OUT/mix.rows.
        wide = (self.tmp / ("fanblock.fan.rows")).read_text().splitlines()
        self.assertEqual(3, len(wide), "THRASH_N=3 fired three rows, not the default six and not two: %r" % wide)
        self.assertTrue(all(l.split("\t")[1] == "200" for l in wide), wide)
        mrows = (self.tmp / ("fanblock.mix.rows")).read_text().splitlines()
        self.assertEqual(4, len(mrows), "MIX_N=4 fired four rows: %r" % mrows)
        books = [l for l in mrows if "book_" in l.split("\t")[0]]
        self.assertEqual(2, len(books), "half on books, half on the base: %r" % mrows)
        self.assertIn("3 concurrent rows", "\n".join(r.stdout.splitlines()), r.stdout[-300:])

    def test_the_fan_waits_for_its_rows_and_not_for_the_arm(self):
        """The window's one long-lived child is the ARM it launched. A bare wait() waits for that too -- measured
        window q4lora4t5, 2026-12-12: every thrash curl had finished and .fan.rows held its rows at 21:04, and the
        shell sat in do_wait until it was killed at 21:45 with production down and the mixed batch never fired. So a
        sleeping child stands in for the arm and the block has to finish while it is still asleep."""
        blk = SH.split("    # MARK:fan-begin", 1)[1].split("    # MARK:fan-end", 1)[0]
        out = self.tmp / "fanarm"
        script = ("set -u\nPY=" + repr(sys.executable) + "\n" + self.fns + "\n"
                  + "LM_NAMES=(book_a book_b)\nSERVED_NAME=Qwen4-35B-A3B\nPROMPT=hi\n"
                  + "BASE=http://127.0.0.1:9\nOUT=" + repr(str(out)) + "\nTHRASH_N=3\nMIX_N=4\nLORAS=2\n"
                  + "code_of() { sleep 0.01; echo 200; }\n"
                  + "gate() { printf 'GATE\t%s\t%s\n' \"$1\" \"$3\"; }\n"
                  + "sleep 40 >/dev/null 2>&1 & ARM=$!\n" + blk
                  + "\nps -p \"$ARM\" -o pid= >/dev/null 2>&1 || echo ARM-DIED\n")
        t0 = time.time()
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        el = time.time() - t0
        self.assertEqual(0, r.returncode, "the block died: %s" % r.stderr[-400:])
        self.assertNotIn("ARM-DIED", r.stdout, "the wait took the arm down with it")
        self.assertLess(el, 30, "the block waited on the sleeper (%.0fs) -- the fan is waiting on every child" % el)
        self.assertEqual(4, len((self.tmp / "fanarm.mix.rows").read_text().splitlines()), "the mixed batch fired")

    def test_every_fan_row_carries_a_deadline(self):
        """A row with no --max-time holds the same wait() as a slow one, and the gate reads the wait. The BODY is
        read with the comments stripped: the word --max-time is written in fire_one's comment too, so a test that
        greps the raw body is satisfied by a comment alone (mutation H2, 2026-12-12, came back OK!)."""
        fn = re.search(r"(?ms)^fire_one\(\)(.*?)^\}", SH).group(1)
        code = "\n".join(l for l in fn.splitlines() if not l.lstrip().startswith("#"))
        self.assertIn('"$op.out.$lab" --max-time "${MAXTIME:-120}"', code,
                      "fire_one passes no deadline to curl (comments do not count)")
        self.assertIn("MAXTIME:-", code, "the deadline is a knob, not a literal")
        blk = SH.split("    # MARK:fan-begin", 1)[1].split("    # MARK:fan-end", 1)[0]
        self.assertEqual(0, len(re.findall(r"(?m)^\s*wait\s*$", blk)),
                         "a bare wait(): it waits for the arm, not for the rows")
        self.assertEqual(2, len(re.findall(r"wait \$FAN_PIDS", blk)), "both fan-outs wait on their own pids")
        self.assertEqual(2, len(re.findall(r'(?m)^\s*FAN_PIDS=""', blk)), "the second batch resets the list")

    def test_the_receipt_carries_every_body_and_not_a_hand_list(self):
        """collect_receipt is RUN here on a fixture: per-book bodies, the rows files and the reason files all have
        to land in the receipt directory. The old collection was a hand list of eight gate names, and window
        q4lora4t6's directory held those eight bodies and six EMPTY .err files with no cold pair, no fan rows and
        no per-book bodies anywhere -- the measurements sat one level up under the same prefix."""
        # group(0), not group(1): the closing brace is OUTSIDE the lazy group, and a function without it reads as
        # "unexpected end of file" rather than as a wrong number.
        fn = re.search(r"(?ms)^collect_receipt\(\).*?^\}$", SH).group(0)
        self.assertNotRegex(fn, r"health models load answer", "the hand list is still in there")
        out = self.tmp / "out"
        out.mkdir()
        (out / "index.json").write_text("{}")                 # inside the directory: untouched
        parent = self.tmp
        for n in ("out.a", "out.load:book_b", "out.fan.rows", "out.a.err", "out.thrash.out.x"):
            (parent / n).write_text(n + "\n")
        script = ("set -u\n" + fn + "\nmkdir -p \"$OUT\"\nfor n in a load:book_b fan.rows a.err thrash.out.x; do"
                  + " printf 'x\\n' > \"$OUT.$n\"; done\ncollect_receipt \"$OUT\"\n"
                  + "ls -1 \"$OUT\" | sort\necho --\nls -1 \"$OUT\".* 2>/dev/null | sort\n")
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=str(self.tmp), timeout=60,
                           env=dict(os.environ, OUT="out"))
        self.assertEqual(0, r.returncode, r.stderr[-300:])
        got, _, left = r.stdout.partition("--")
        names = sorted(got.split())
        self.assertEqual(["a", "a.err", "fan.rows", "index.json", "load:book_b", "thrash.out.x"], names,
                         "the directory carries the bodies, the rows and the reason: %r" % names)
        self.assertEqual([], [x for x in left.split() if x], "left beside the directory: %r" % left)

    def test_the_receipt_counts_what_is_actually_in_it(self):
        """A gate can PASS while its body is missing, and the receipt directory of q4lora4t6 proved it: eight bodies,
        six empty .err files, none of the numbers. So index.json carries the count of what the directory holds."""
        m = re.search(r'(?m)^ "receipt_files": (.*)$', SH)
        self.assertIsNotNone(m, "index.json never says what is in the receipt directory")
        self.assertIn("os.listdir(out)", m.group(1), m.group(1))
        self.assertIn("os.path.isdir(out)", m.group(1), "a DRY receipt has no directory to list")

    def test_the_gate_list_carries_the_three_new_questions(self):
        lst = re.search(r'(?m)^GATE_LIST="([^"]+)"$', SH)
        names = lst.group(1).split()
        for g in ("cold", "thrash", "mixed"):
            self.assertIn(g, names, names)
        self.assertLess(names.index("thrash"), names.index("cold"),
                        "the destructive gate goes LAST: a reload is what killed q4lora4t4's arm, and a fan-out "
                        "asked after it spends the measurement on a corpse")
        self.assertLess(names.index("unload"), names.index("cold"), "cold is a reload, so it follows the unload")
        self.assertIn('gate cold SKIP "contrast arm', SH)
        self.assertIn('gate "cold$tag" "$st" "$det"', SH,
                      "the cold verdict is emitted under the per-book name, one row per book, not once for the arm")
        self.assertIn('gate thrash SKIP "one book cannot thrash', SH, "one book SKIPs the wide batch rather than passing it")
        self.assertIn('gate mixed SKIP "one book', SH)


class TheBooks(unittest.TestCase):
    """Several adapters, one launch: the caps are three numbers, and a row has to say which book it is about.

    Everything here was written down before a window was spent, and each of the four claims cost a measurement or a
    traceback on 2026-12-12: the rank is charged per adapter, the host pool may never sit below the card slots,
    residency is the engine's answer rather than the POST's, and the arm has to be off the cards before production
    comes back on them.
    """

    def test_the_whole_launch_family_agrees_on_the_host_pool(self):
        """Three launchers set --max-cpu-loras and they had disagreed: serve/serve.sh:55 said 2, serve/native.sh:887
        said 4, and the window said 4. Neither number was wrong in isolation -- the boot's Shmem is the same at both
        (77552MB at 4, 77137MB at 2, ladder of 2026-12-13) -- which is exactly why the disagreement survived: the
        knob that moves the RELOAD creeps a few hundred MB per cycle and a boot-only measurement cannot see it. So
        the family is asserted rather than the number: whichever default it settles on, all three carry it."""
        vals = {}
        for text, where in ((NATIVE, "serve/native.sh"), (SERVE, "serve/serve.sh"), (SH, "bench/lora_window.sh")):
            n = default_of(text, "LORACPU")
            self.assertIsNotNone(n, "no LORACPU default in %s" % where)
            vals[where] = int(n)
        self.assertEqual(1, len(set(vals.values())), "the launchers disagree on --max-cpu-loras: %r" % vals)
        self.assertGreaterEqual(next(iter(vals.values())), int(default_of(NATIVE, "LORAS")),
                                "the agreed default is below max_loras, which vLLM refuses at boot")

    def test_the_host_pool_is_never_below_the_card_slots(self):
        """vllm/config/lora.py:121-126 raises "max_cpu_loras (2) must be >= max_loras (4)" AT BOOT, so the pair
        (2,2) that KnowledgeLora/run_eval.py runs with is one knob away from a refusal -- but it is NOT one knob away
        from a cheaper reload. This test used to argue "the host half is the cheap half to raise" off the adapter's
        73.2 MiB on disk; the reload ladder measured the other half of it (notes/lora-injection.md §13, 2026-12-13):
        at LORACPU=4 every unload/load/hit cycle grew Shmem (+195MB, +288MB, +5MB) until the third cycle of the same
        book answered 500 and VllmWorker-1 died, while at LORACPU=2 -- the pair, and serve/serve.sh:55's own default
        -- 36 steps left Shmem flat at 77595MB and PASSed 6 cycles per book. The boot's 77.5GB moves with neither.
        So the bound below is a floor and nothing more: EQUAL is allowed, and equal is what the ladders ran."""
        for text, where in ((SH, "the window"), (NATIVE, "serve/native.sh")):
            n_slot, n_cpu = default_of(text, "LORAS"), default_of(text, "LORACPU")
            self.assertIsNotNone(n_slot, f"no LORAS default in {where}")
            self.assertIsNotNone(n_cpu, f"no LORACPU default in {where}")
            self.assertGreaterEqual(n_cpu, n_slot,
                                    f"{where}: LORACPU={n_cpu} < LORAS={n_slot} -- vLLM refuses the boot")
            self.assertGreaterEqual(n_slot, 2, f"{where}: one slot is no bookshelf, and 2 is the local demo's floor")
        self.assertIn("max_cpu_loras (2) must be >= max_loras (4)", SH + NATIVE,
                      "the refusal is quoted where the knobs are set, not left in a note")

    def test_the_shard_knob_reaches_the_launcher_and_the_line_gate(self):
        """--fully-sharded-loras divides the LoRA bytes by TP (measured: (2,64) 16.86 GiB, so /4 = 4.21, the same as
        (1,32) unsharded), and it is the lever that makes a bookshelf affordable. Its knob has to survive both hops:
        the boot array, and the gate that reads the launch line."""
        boot = re.search(r"(?m)^BOOT_ENV=\(([^)]*)\)", SH, re.S).group(1)
        self.assertIn("LORASHARD=$LORASHARD", boot, "the boot never carries the shard knob")
        self.assertIn(": ${LORASHARD:=0}", NATIVE, "the launcher has no such knob")
        self.assertIn('[ "$LORASHARD" = 1 ] && ARGS+=(--fully-sharded-loras)', NATIVE)
        self.assertIn('[ "$LORASHARD" = 1 ] && FLAGS="$FLAGS --fully-sharded-loras"', SH,
                      "the gate checks the flags this arm would carry; a fixed list of four lets it off")
        self.assertIn("\"fully_sharded\":", NATIVE, "the recipe's lora block records what the flag said")

    def test_the_gate_rows_are_named_per_adapter(self):
        """One loop, one implementation, N rows: "load" for the first, "load:book_b" for the rest. The alternative --
        a single row named after the first adapter -- is how three books read as one book three times."""
        self.assertIn('tag=""; [ "$i" != 0 ] && tag=":$nm"', SH, "the first keeps the bare name, the rest are suffixed")
        for g in ("load", "answer", "scoped", "unload"):
            self.assertIn('gate "%s$tag"' % g, SH, f"{g} is not per-adapter any more")
        self.assertIn('for i in "${!LM_NAMES[@]}"', SH, "the loop is over the parsed list, not over a scalar")
        self.assertIn("parse_lm", SH)
        self.assertIn('case "$_e" in', SH, "a bare path is a book named after its directory, not one whose name is a path")

    def test_residency_is_asked_of_the_engine_not_of_the_post(self):
        """"the POST answered 200" and "a request naming this book works" are different claims, and the receipt's
        reader cares about the second. The question goes to the same implementation every bench uses."""
        self.assertIn('bench/served_model.py --url "$BASE" --want "$nm"', SH)
        self.assertIn("gate adapters PASS", SH)
        self.assertIn("gate adapters FAIL", SH)
        self.assertIn('gate adapters SKIP "contrast arm', SH, "the contrast arm has no books, so it says so")

    def test_the_name_is_printed_and_checked_before_the_clock(self):
        """Measured 2026-12-12: probe32.sh posted the literal `<path>` 208 times (32*3 + 32*2 + 16*3, its eight
        waves), the engine answered "The model `<path>` does not exist. Valid aliases: Qwen4-35B-A3B." every time, and
        the run reached its pre-flight green. The count gate was the only thing that noticed, so the name is now
        asked of the serve BEFORE production is stopped -- and refused, not merely recorded."""
        self.assertIn('bench/served_model.py --url "$CHECK_ENGINE" --want "$SERVED_NAME"', SH)
        body = SH.split("set -uo pipefail", 1)[1]
        self.assertLess(body.index('gate model FAIL'), body.index("bash stop.sh --engine --yes"),
                        "the name gate runs after the stop, which is after the clock started")
        m = re.search(r'if \[ "\$model_rc" != 0 \]; then(.*?)^else', body, re.S | re.M)
        self.assertIsNotNone(m, "the refusal branch is gone")
        self.assertIn("exit 4", m.group(1), "a wrong name must refuse the window, not spend it")
        self.assertIn('gate model PASS', body)

    def test_a_missing_door_is_not_applicable_rather_than_a_failed_recipe(self):
        """tools/recipe-check.py asks <url>/api/status, which is the Monitor's endpoint. An arm with WEBUI=off has no
        such endpoint: measured 2026-12-12 the gate read the door's 404 as "no status ... rc=2", naming a wrong
        recipe where the truth was a missing page."""
        self.assertIn("gate check NA", SH)
        m = re.search(r'code=\$\(code_of "\$BASE/api/status".*?fi', SH, re.S)
        self.assertIsNotNone(m, "the check gate does not ask for the status first")
        self.assertIn('[ "$code" != 200 ]', m.group(0))
        self.assertIn('"not_applicable": len(na)', SH, "the receipt counts the third state")
        self.assertIn('"not_applicable_which"', SH, "...and names which gates they were")

    def test_the_arm_is_off_the_cards_before_production_comes_back_on_them(self):
        """Measured 2026-12-12: the arm held GPUs 0,1 for 2h45m after its gates, and the restore reported "/health
        000" and "recipe-check rc=2" without a card, a pid or a port. Production came back by hand."""
        body = SH.split("set -uo pipefail", 1)[1]
        self.assertIn("rocm-smi --showpids", body, "the holders are read off the box, not guessed")
        self.assertIn('arm_holders "$GPUS"', body)
        self.assertIn("gate release PASS", body)
        self.assertIn("gate release FAIL", body)
        self.assertIn("kill -TERM -- \"-$PID\"", body, "setsid made the launcher its own group leader")
        self.assertIn("__no_tool__", body, "a box with no rocm-smi says so instead of reporting an empty list")
        self.assertLess(body.index("holders=$(arm_holders"),
                        body.index('eval env $RESTORE_UNSET bash setup.sh --launch native >'),
                        "the release runs after the restore, which is the order that failed")
        self.assertIn('gpu$GPUS', body, "the FAIL names the cards, not a code")

    def test_a_curl_that_never_arrived_is_not_reported_as_a_code(self):
        """`-s` with `2>/dev/null` turned "no route" into "000", and four gates read 000 with an engine answering 200
        beside them; the same code_of() against production by hand read 000 too, so the shape was the function."""
        body = self.code_of_body()
        self.assertIn('2>"$2.err"', body, "the reason travels with the code")
        self.assertNotIn("2>/dev/null || echo 000", SH, "the swallow is still here")
        # The .err glob became the general glob, and the reason files still travel: collect_receipt moves EVERY
        # "$OUT."* file into the receipt directory, .err included (see TheFan's fixture test).
        self.assertIn('for f in "$out".*; do [ -f "$f" ]', SH, "the reason files are kept beside the bodies")
        self.assertNotIn("2>/dev/null", body, "the swallow came back inside the function")

    def test_a_url_in_the_out_file_slot_is_named_not_swallowed(self):
        """The order is the contract, and five call sites broke it with a leading `-X POST`: curl read `-o POST`, took
        the out-file as a second url, met the trailing `-X` with "option -X: requires parameter", wrote nothing, and
        `|| echo 000` presented that as a code. Measured 2026-12-12, window q4lora4s: load, answer, scoped and unload
        read "000 -- (no stderr)" while health and models read 200 on the same base, no .err travelled into the
        receipt, and the reason landed in ./POST.err in the repo root.

        Run, not read: the function is lifted out of the script and called both ways, because the guard is the kind
        of thing that looks present and is unreachable (an `||` in front of it, a case arm that never matches).
        """
        body = self.code_of_body()
        script = "set -u\n%s\n" % body
        def call(url, out, extra):
            """One invocation, built by substitution rather than str.format: the function body is full of braces."""
            return subprocess.run(["bash", "-c", script + "code_of '%s' '%s' %s\n" % (url, out, extra)],
                                  capture_output=True, text=True, timeout=60)

        Path("/tmp/r9k-codeof-out").unlink(missing_ok=True)
        Path("/tmp/r9k-codeof-out.err").unlink(missing_ok=True)
        right = call("http://127.0.0.1:1/x", "/tmp/r9k-codeof-out", "-X POST")
        self.assertIn("000", right.stdout, "a well-ordered call still reaches curl (port 1 answers nothing)")
        self.assertTrue(Path("/tmp/r9k-codeof-out.err").exists(), "and the reason lands beside the out-file")
        wrong = call("-X", "http://127.0.0.1:1/x", "-X POST")
        self.assertEqual("", wrong.stdout.strip(), "a shifted url was still reported as a code: %r" % wrong.stdout)
        self.assertIn("not an out-file", wrong.stderr, wrong.stderr)

    def test_no_call_site_passes_an_option_first(self):
        """The guard catches it; the call sites should not need it. Every code_of invocation's first two words are the
        url and the out-file, and the counted shape is `code_of "$BASE/..." "$OUT.…"` -- a list of the SHIFTS is the
        count, not the first four, and one shape read over the whole file is the only one that survives a sixth."""
        calls = re.findall(r'code_of ("[^\n]*)', SH)
        # The floor is five, not nine: five is what the FILE made when the guard was written, and a floor that
        # outgrows the commit it is read at fails for the wrong reason. What matters is the shape of every one.
        self.assertGreaterEqual(len(calls), 5, "fewer code_of calls than the five this file's gates make")
        shifted = [c for c in calls if not c.startswith('"')]
        self.assertEqual([], shifted, "a call still leads with something that is not the url: %s" % shifted)
        for c in calls:
            self.assertRegex(c, r'^"[^"]*" "\$OUT', "a call does not start with <url> <out-file>: %s" % c[:70])

    @staticmethod
    def code_of_body():
        """The whole code_of() function, so a test can CALL it. The single-line shape (`^code_of\\(\\)(.*)$`) reads the
        `{` line alone, which is why the 2>/dev/null swallow could survive next to it; and group(1) alone is a body
        with no head, which bash reads as a dangling `{` and dies on."""
        m = re.search(r"(?ms)^code_of\(\)(.*?)^\}$", SH)
        assert m, "no code_of() function body to read"
        return m.group(0)

    def test_every_book_is_checked_before_the_clock(self):
        """Measured on the two-book DRY, 2026-12-12-110152: the pre-flight read the scalar $ADAPTER, so a window that
        pinned its books in LORA_MODULES checked NONE of them and reported "SKIP no ADAPTER=: nothing to check, and
        LORA_MODULES stays empty" -- false beside its own receipt line "adapter_gates_were_for: book_a book_b". The
        rank/target-module contract is per adapter, so 1/3 checked is not a pre-flight."""
        self.assertIn('tools/lora_check.py "${LM_PATHS[$i]}"', SH, "the check is still aimed at one scalar path")
        for shape in ('gate "lora_check$tag" PASS', 'gate "lora_check$tag" FAIL', 'gate "lora_check$tag" FAIL "could not run'):
            self.assertIn(shape, SH, f"a row for this book is not tagged: missing {shape!r} -- a mutation that tags"
                                     " only the PASS row leaves the count needle satisfied")
        self.assertGreaterEqual(SH.count('gate "lora_check$tag"'), 3, "fewer than three tagged rows")
        self.assertIn("no adapter named", SH)
        # Not the FILE: the false SKIP text survives in the comment that records the bug, so a needle over the whole
        # file passes while the gate says something else. Comments are the header-vs-body trap again, inwards.
        lines = "\n".join(l for l in SH.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("LORA_MODULES stays empty", lines, "the false SKIP is still here")
        # And the MOUNT list wins over $ADAPTER: the boot line reads LORA_MODULES, so gates that addressed $ADAPTER
        # while both were set would have proved an adapter the arm never booted. Measured shape: the first mutation
        # run let "the gates aim at the scalar again" through untouched.
        self.assertIn('ADAPTER_PATH=${LORA_PATH:-${LM_PATHS[0]:-${ADAPTER:-}}}', SH,
                      "the order of the fallbacks is what the gates address: mount list, then the single-book spelling")

    def test_nothing_named_is_a_skip_rather_than_a_failure_on_an_empty_path(self):
        """The other half of the same defect: pick_adapter filled the list even when no adapter was named, so the
        check ran against "" and the receipt read "a check failed on :" -- a FAIL that named no path, on a machine
        that had nothing to check. Ran, not merely read, because both halves are about what a row SAYS."""
        env = dict(os.environ, LOCAL_ENV="/dev/null", DRY="1", ADAPTER="", LORA_MODULES="", LORA_PATH="",
                   HOME="/tmp/r9k-no-adapter")
        r = subprocess.run(["bash", "bench/lora_window.sh", "unittest"], cwd=ROOT, env=env, timeout=600,
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        self.assertIn("lora_check   SKIP", out, f"no SKIP row:\n{out[-600:]}")
        self.assertNotIn("a check failed on", out, "an empty path was checked and reported as a failure")

    def test_the_mount_label_does_not_pin_an_empty_path(self):
        """ADAPTER= alone (LORA_MOUNT=1) pins "$LABEL=$ADAPTER"; with nothing named it pinned "label=", which the
        launcher then refuses. The append is now conditional on there being something to append."""
        self.assertIn('[ "$LORA_MOUNT" = 1 ] && [ -n "$ADAPTER" ] && {', SH)

    def test_the_header_names_the_books_the_gates_will_address(self):
        """Measured 2026-12-12, window q4lora4s: the header read the scalar $ADAPTER, so a window pinned in
        LORA_MODULES printed "adapter (none: the mechanism runs on whatever is in $LORA_DIR)" on one line and a
        pre-flight that listed [book_a] and PASSED four lines further down. The same file disagreeing with itself,
        in the same run, and the receipt's own first line was the one that lied."""
        env = dict(os.environ, LOCAL_ENV="/dev/null", DRY="1", STOP_ACK="0",
                   LORA_MODULES="book_a=%s/models/lora/q4m32_shim" % os.environ["HOME"])
        r = subprocess.run(["bash", "bench/lora_window.sh", "q4lora4hdr"], cwd=ROOT, env=env, timeout=600,
                           capture_output=True, text=True)
        head = (r.stdout + r.stderr).split("pre-flight", 1)[0]
        self.assertEqual(0, r.returncode, head[-500:])
        self.assertIn("book_a=", head, head[-500:])
        self.assertIn("LORA_MODULES", head, "the header says which knob the books came from, not merely a path")
        self.assertNotIn("(none:", head, "the header claims no books while the pre-flight checks one")

    def test_a_space_in_the_path_names_the_separator(self):
        """$LORA_MODULES's separator is a comma. Measured 2026-12-12 16:28 (window q4lora4s2, ten minutes and one
        spent stop): `LORA_MODULES="book_a=/p/a book_b=/p/b"` is ONE entry whose path is "/p/a book_b=/p/b", so
        serve/native.sh's own comma-split hands vLLM a directory that does not exist. The pre-flight does say "no such
        path", but not what was wrong with it, and the ten minutes go by before anyone reads the separator."""
        env = dict(os.environ, LOCAL_ENV="/dev/null", DRY="1", STOP_ACK="0",
                   LORA_MODULES="book_a=%s/models/lora/q4m32_shim book_b=%s/models/lora/smoke_probe"
                   % (os.environ["HOME"], os.environ["HOME"]))
        r = subprocess.run(["bash", "bench/lora_window.sh", "q4lora4sep"], cwd=ROOT, env=env, timeout=600,
                           capture_output=True, text=True)
        self.assertIn("separator is a comma, not a space", r.stderr, r.stderr[-400:])
        self.assertIn("book_a=", r.stderr, "the warning quotes the path it read, not merely the fact")

    def test_the_receipt_carries_the_book_budget(self):
        """Three numbers, not one: slots on the card, the rank each is padded to, and the host pool. "units" is the
        product, because the measured cost is linear in it (0.132 GiB per unit at TP4, unsharded)."""
        self.assertIn('lora = {"slots": int(lorasi), "rank": int(lorarank), "cpu_slots": int(loracpu),', SH)
        self.assertIn('"units": int(lorasi) * int(lorarank),', SH)
        self.assertIn('"refuses_if":', SH, "the refusal is recorded, so a reader can check the pair against it")


class TheMonitorGate(unittest.TestCase):
    """The gate that would have caught production's Monitor describing the arm.

    Measured 2026-12-12, window q4lora4s: production came back healthy, tools/recipe-check.py on the engine's own page
    said rc=0, and the page behind the door said maxlen 32768, lora.enable_lora true, boot_modules ["book_a"] -- the
    ARM's recipe, because META travelled to production through the tmux server's environment and serve/webui.sh takes
    `-n "$META" && ARGS+=(--meta "$META")` verbatim. Nothing inside the window said a word: restore_check asks the
    engine's page, which was right.

    So the block is RUN here against stubs, with a real process whose argv carries --meta, because the gate reads
    /proc/<pid>/cmdline and a needle over the script cannot tell "reads the argv" from "reads nothing, compares two
    strings that are always equal".
    """

    @classmethod
    def setUpClass(cls):
        cls.block = SH.split("  # MARK:pages-begin", 1)[1].split("  # MARK:pages-end", 1)[0]
        assert cls.block.strip(), "the marked pages block is empty -- the split anchors moved"
        cls.tmp = Path(tempfile.mkdtemp(prefix="r9k-pages-"))
        (cls.tmp / "prod.json").write_text(json.dumps({"maxlen": 262144, "lora": {"enable_lora": False}}))
        (cls.tmp / "arm.json").write_text(json.dumps({"maxlen": 32768, "lora": {"enable_lora": True}}))
        (cls.tmp / "status-prod.json").write_text(json.dumps({"meta": {"maxlen": 262144}}))
        (cls.tmp / "status-arm.json").write_text(json.dumps({"meta": {"maxlen": 32768}}))
        (cls.tmp / "webui.py").write_text("import time\nwhile True:\n    time.sleep(1)\n")
        cls.pids = {}
        for port, mfile in (("9181", "arm.json"), ("9182", "prod.json")):
            p = subprocess.Popen([sys.executable, str(cls.tmp / "webui.py"), "--port", port,
                                  "--meta", str(cls.tmp / mfile)])
            cls.pids[port] = p
        for _ in range(60):                                   # pgrep has to see them before the block runs
            if len(subprocess.run(["pgrep", "-f", "webui[.]py --port"], capture_output=True,
                                  text=True).stdout.split()) >= 2:
                break
            time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        for p in cls.pids.values():
            p.terminate()

    def rows(self, mon_port, prod="prod.json", payload="status-prod.json", code="200"):
        """Run the block and return {(gate, verdict): text}."""
        script = "set -u\nPY=%s\nOUT=%s\nPROD_META=%s\nMON_PORT=%s\nPAYLOAD=%s\nCODE=%s\n%s\n" % (
            repr(sys.executable), repr(str(self.tmp)), repr(str(self.tmp / prod)), mon_port,
            repr(str(self.tmp / payload)), code,
            """gate() { printf '%s\\t%s\\t%s\\n' "$1" "${2:-}" "${3:-}"; }
code_of() { cp "$PAYLOAD" "$2" 2>/dev/null; printf '%s' "${CODE:-200}"; }
""" + self.block)
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(0, r.returncode, "the block died (rc=%s): %s" % (r.returncode, r.stderr[-400:]))
        rows = {}
        for line in r.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                rows[(parts[0], parts[1])] = parts[2] if len(parts) > 2 else ""
        self.assertTrue(rows, "the block printed no gate rows: %r %r" % (r.stdout[-300:], r.stderr[-300:]))
        return rows

    def test_a_monitor_reading_the_arm_fails_and_names_the_file(self):
        rows = self.rows("9181")                       # the stub was started with --meta .../arm.json
        self.assertIn(("pages", "FAIL"), rows, rows)
        self.assertIn("arm.json", rows[("pages", "FAIL")], "the FAIL names the file it read, not a symptom")
        self.assertIn("prod.json", rows[("pages", "FAIL")], "and the file it should have read")

    def test_a_monitor_reading_production_passes(self):
        rows = self.rows("9182")
        self.assertIn(("pages", "PASS"), rows, rows)
        self.assertNotIn(("pages", "FAIL"), rows, rows)

    def test_the_payload_is_compared_with_the_file_it_claims_to_describe(self):
        """The argv is the receipt; the body is the claim. Both are checked, because the arm's door carried the right
        file and the wrong numbers (or the reverse) and the reader of the receipt cannot tell which."""
        rows = self.rows("9182", payload="status-arm.json")     # prod.json (262144) vs a page saying 32768
        self.assertIn(("pages_body", "FAIL"), rows, rows)
        self.assertIn("32768", rows[("pages_body", "FAIL")], "the FAIL carries both numbers")
        self.assertIn("262144", rows[("pages_body", "FAIL")], "and both numbers")
        rows = self.rows("9182")
        self.assertIn(("pages_body", "PASS"), rows, rows)

    def test_a_monitor_that_does_not_answer_the_payload_is_na_not_a_pass(self):
        rows = self.rows("9182", payload="status-arm.json", code="404")
        self.assertIn(("pages_body", "NA"), rows, rows)
        self.assertIn("404", rows[("pages_body", "NA")], "the NA carries the code, not just the word")
        self.assertIn("PASS", dict((v, k) for (k, v) in rows), "the argv half still reported: %s" % sorted(rows))

    def test_no_sidecar_is_na_rather_than_a_failure(self):
        rows = self.rows("9999")
        self.assertIn(("pages", "NA"), rows, rows)
        self.assertIn("no Monitor sidecar", rows[("pages", "NA")], "the NA says which port was looked for")
        self.assertIn("9999", rows[("pages", "NA")], "and the port it looked on")

    def test_it_runs_after_the_restore_and_after_the_server_is_cleared(self):
        """Order, twice: the pages gate is in the restore branch, and the tmux clear runs BEFORE `setup.sh --launch
        native`, because the gate reads a process that launch spawns."""
        self.assertIn("MARK:pages-begin", SH.split('eval env $RESTORE_UNSET bash setup.sh --launch native >')[1],
                      "the pages gate is not in the restore branch")
        self.assertLess(SH.index("tmux set-environment -gu"),
                        SH.index("MARK:pages-begin"),
                        "the server is cleared after the Monitor it is there to protect has started")
        self.assertIn('gate pages SKIP', SH, "the three exits that boot nothing say NA rather than pass")
        self.assertGreaterEqual(SH.count("gate pages SKIP"), 3, "fewer than three NA rows")


class TheCheckGate(unittest.TestCase):
    """The `check` gate asks "is this the PRODUCTION recipe?" of an arm that booted with --enable-lora, so rc=1 is the
    expected answer and reading its LAST LINE was reading the wrong sentence: measured 2026-12-12, window q4lora4s,
    the reason that travelled into the receipt was "the engine on :8180 no answer", a sentence about PRODUCTION that was
    down for the whole window (tools/recipe-check.py:412). The gate now COUNTS the deviations and separates the ones
    this window set from the ones nobody set.

    Run, not read, against the shape the real receipt has -- nine deviations, seven flags and two knobs, every one a
    knob the window set.
    """

    ARM_RC = """PRODUCTION recipe on the measured knobs and the environment (http://127.0.0.1:8182) -- arm shape
  --enable-lora: this tree passes nothing, the live process was launched with one or more of them
  --fully-sharded-loras: this tree passes nothing, the live process was launched with one or more of them
  --lora-modules: this tree passes nothing, the live process was launched with one or more of them
  --max-cpu-loras: this tree passes '4', the live process was launched with '4'
  --max-lora-rank: this tree passes '64', the live process was launched with '64'
  --max-loras: this tree passes '2', the live process was launched with '2'
  --max-model-len: this tree passes '262144', the live process was launched with '32768'
  max_model_len: this tree says '262144', the live process says '32768'
  enable_lora: this tree says False, the live process says True
  exposure: 0.0.0.0:8080 WARN -- NOT the front door
  WARN: 0.0.0.0:8080 is on a LAN address and is NOT the front door -- a client that reaches it directly walks past
  the engine on :8180 no answer
"""

    @classmethod
    def setUpClass(cls):
        cls.block = SH.split("  # MARK:check-begin", 1)[1].split("  # MARK:check-end", 1)[0]
        assert cls.block.strip(), "the marked check block is empty -- the split anchors moved"
        cls.tmp = Path(tempfile.mkdtemp(prefix="r9k-check-"))

    def rows(self, rc_text, code="200", rcc="1", arm_webui="same"):
        # `$OUT.rc` is a PREFIX's extension, not a directory's child: the window's OUT is "bench/results/x-20260…",
        # and the gate reads "$OUT.rc". Here OUT is the temp dir, so the file is "<dir>.rc" -- writing "<dir>/rc"
        # left the gate reading an empty file, which is the shape `foreign = 0` then passes.
        (Path(str(self.tmp) + ".rc")).write_text(rc_text)
        head = "set -u\nPY=%s\nOUT=%s\nBASE='http://127.0.0.1:8182'\nARM_WEBUI=%s\ncode=%s\nrcc=%s\n" % (
            repr(sys.executable), repr(str(self.tmp)), repr(arm_webui), code, rcc)
        stubs = '''gate() { printf '%s\\t%s\\t%s\\n' "$1" "${2:-}" "${3:-}"; }
code_of() { printf '%s' "$code"; }
'''
        script = head + stubs + self.block
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=120)
        self.assertEqual(0, r.returncode, "the block died: %s" % r.stderr[-400:])
        rows = {}
        for line in r.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                rows[(parts[0], parts[1])] = parts[2] if len(parts) > 2 else ""
        self.assertTrue(rows, "no gate row: %r %r" % (r.stdout[-300:], r.stderr[-300:]))
        return rows

    def test_an_arm_that_differs_only_on_its_own_knobs_passes(self):
        rows = self.rows(self.ARM_RC)
        self.assertIn(("check", "PASS"), rows, rows)
        self.assertIn("9 deviation", rows[("check", "PASS")], rows)
        self.assertNotIn(" WARN", rows[("check", "PASS")].split(":", 1)[0], rows)
        self.assertIn(str(self.tmp) + ".rc", rows[("check", "PASS")],
                      "the PASS points at the file the deviations were read from")

    def test_one_deviation_nobody_set_is_the_failure(self):
        rows = self.rows(self.ARM_RC + "  util: this tree says '0.96', the live process says '0.5'\n")
        self.assertIn(("check", "FAIL"), rows, rows)
        self.assertIn("util", rows[("check", "FAIL")], "the FAIL names the offender, not the count alone")
        self.assertIn("1 deviation", rows[("check", "FAIL")], "and its count")

    def test_an_empty_receipt_is_not_a_pass(self):
        """The needle the gate replaced (`tail -1`) read the last line of a file that may be EMPTY: foreign=0 and
        nown=0 then satisfied `foreign = 0`, and an arm whose recipe-check printed nothing passed."""
        rows = self.rows("no answer, nothing readable\n")
        self.assertIn(("check", "FAIL"), rows, rows)
        self.assertIn("0 deviation", rows[("check", "FAIL")], rows)

    def test_a_door_that_does_not_answer_is_still_na(self):
        rows = self.rows(self.ARM_RC, code="404")
        self.assertIn(("check", "NA"), rows, rows)
        self.assertIn("404", rows[("check", "NA")], "the NA carries the code")
        self.assertIn("WEBUI", rows[("check", "NA")], "and the knob that explains it")

    def test_a_recipe_check_of_zero_passes_without_counting(self):
        rows = self.rows(self.ARM_RC, rcc="0")
        self.assertIn(("check", "PASS"), rows, rows)
        self.assertIn("rc=0", rows[("check", "PASS")], rows)

    def test_a_note_that_is_not_a_deviation_is_not_a_deviation(self):
        """Measured 2026-12-12, window q4lora4t2: the deviation list was read by KEY SHAPE (`^  word: `), and the
        exposure note underneath the deviations is spelled "  WARN: 0.0.0.0:8080 is on a LAN address ...", so WARN
        was counted as a knob nobody set and the gate FAILed the arm on a sentence about the door:

            check  FAIL rc=1: 1 deviation(s) that are NOT this window's knobs: WARN (10 read, .../rc)

        What makes a line a deviation is the marker recipe-check prints on every one of them (", the live ",
        tools/recipe-check.py:522,529,536). The fixture's WARN line carries no such marker, so nine deviations are
        counted and the note is not one of them."""
        rows = self.rows(self.ARM_RC)
        self.assertIn("9 deviation", rows[("check", "PASS")], rows)
        self.assertNotIn("WARN", rows[("check", "PASS")].split("(", 1)[0], rows)

    def test_an_env_deviation_is_a_knob_this_window_could_have_set(self):
        """recipe-check prints environment deviations as "  env:R9K_FLEET: this tree says ...", so the key half of
        the line is "env" and the knob half is behind a second colon. Measured the same way as the WARN case: a key
        the gate does not know is a foreign deviation, and "env" is a family this window does set."""
        rows = self.rows(self.ARM_RC + "  env:R9K_FLEET: this tree says None, the live serve says engine=/v1\n")
        self.assertIn("10 deviation", rows[("check", "PASS")], rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)