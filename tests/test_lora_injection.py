#!/usr/bin/env python3
"""LoRA injection in the launchers, stdlib-only: the flags, the recipe's LoRA face, and the gate that makes the
hot-mount route exist at all.

Three things are checked here because three of them were wrong or unreachable when the branch landed (2026-12-11):

  * serve/serve.sh exported VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 BELOW the loop that copies every VLLM_* name into
    MNT, so the container got --enable-lora and no router: vllm/entrypoints/serve/lora/api_router.py only attaches
    POST /v1/load_lora_adapter when that variable is in the process environment. Half-shaped failure -- the flags
    arrive, the gate does not, and every hot mount 404s inside a serve whose own command line says LoRA is on.
  * recipe-check compared the recipe's caps against THIS TREE's launch line, which can never carry them: LORA* are
    in OPERATOR_KNOBS, so clean_env() strips them before the DRY run that produces that line. Three comparisons
    that could not fire. The running process is the only face that knows what it was booted with.
  * nothing tested any of it -- four files changed on the branch and no test file among them.

    python3 tests/test_lora_injection.py          # or pytest -q
"""
from __future__ import annotations

import atexit
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE = os.path.join(ROOT, "serve", "native.sh")
SERVE = os.path.join(ROOT, "serve", "serve.sh")
GATE = "VLLM_ALLOW_RUNTIME_LORA_UPDATING"


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


SCRATCH = tempfile.mkdtemp(prefix="lora-tests-")
atexit.register(shutil.rmtree, SCRATCH, ignore_errors=True)

_seq = iter(range(1, 10_000))


def dry(script=NATIVE, env=None):
    """A DRY launch line plus everything the launcher echoed beside it. FORCE past the GPU-busy guard: a box with
    production up refuses otherwise, and this file is about flags, not about who holds the cards."""
    e = dict(os.environ)
    for k in ("LORA", "LORA_MODULES", "LORAS", "LORARANK", "LORACPU"):
        e.pop(k, None)
    e.update({"DRY": "1", "FORCE": "1", **(env or {})})
    r = subprocess.run(["bash", script], cwd=ROOT, capture_output=True, text=True, env=e, timeout=300)
    line = next((l for l in (r.stdout + r.stderr).splitlines() if l.startswith("launch:")), "")
    return r.returncode, line[len("launch:"):].strip(), r.stdout + r.stderr


def recipe_meta(env=None):
    """The recipe file a launch would write, and the `lora` object inside it."""
    path = os.path.join(SCRATCH, f"meta-{next(_seq)}.json")
    e = dict(os.environ)
    for k in ("LORA", "LORA_MODULES"):
        e.pop(k, None)
    e.update({"METAONLY": "1", "FORCE": "1", "WEBUI": "same", "WEBUI_META": path, **(env or {})})
    subprocess.run(["bash", NATIVE], cwd=ROOT, capture_output=True, text=True, env=e, timeout=300)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("lora")


def recipe_check():
    spec = importlib.util.spec_from_file_location("rc", os.path.join(ROOT, "tools", "recipe-check.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNativeFlags(unittest.TestCase):
    def setUp(self):
        self.pack = os.path.join(SCRATCH, f"adapter-{next(_seq)}")
        os.makedirs(self.pack)
        with open(os.path.join(self.pack, "adapter_config.json"), "w") as f:
            json.dump({"r": 32}, f)

    def test_lora_one_adds_the_four_flags_and_nothing_else(self):
        rc, line, out = dry(env={"LORA": "1"})
        self.assertEqual(rc, 0, out[-400:])
        for flag in ("--enable-lora", "--max-loras", "--max-lora-rank", "--max-cpu-loras"):
            self.assertIn(flag, line, f"LORA=1 did not pass {flag}")
        self.assertNotIn("--lora-modules", line, "no adapters were named, so none may be passed")
        self.assertIn("hot-mount route live", out)

    def test_the_caps_are_knobs_and_not_four_constants(self):
        rc, line, _ = dry(env={"LORA": "1", "LORAS": "4", "LORARANK": "32", "LORACPU": "1"})
        self.assertEqual(rc, 0)
        self.assertIn("--max-loras 4", line)
        self.assertIn("--max-lora-rank 32", line)
        self.assertIn("--max-cpu-loras 1", line)

    def test_named_adapters_reach_the_line_as_one_flag(self):
        rc, line, out = dry(env={"LORA_MODULES": f"course_s32={self.pack}"})
        self.assertEqual(rc, 0, out[-400:])
        self.assertIn(f"--lora-modules course_s32={self.pack}", line)

    def test_several_adapters(self):
        b = os.path.join(SCRATCH, f"adapter-b-{next(_seq)}")
        os.makedirs(b)
        rc, line, out = dry(env={"LORA_MODULES": f"a={self.pack},b={b}"})
        self.assertEqual(rc, 0, out[-400:])
        self.assertIn(f"--lora-modules a={self.pack} b={b}", line)

    def test_unset_is_the_production_shape(self):
        rc, line, _ = dry()
        self.assertEqual(rc, 0)
        for flag in ("--enable-lora", "--max-loras", "--lora-modules"):
            self.assertNotIn(flag, line, "an unset LORA must not put LoRA on the launch line")


class TestRefusals(unittest.TestCase):
    """Both refusals exit 2 BEFORE the launch: a bad adapter path found after the GPUs are taken is a boot spent."""

    def setUp(self):
        self.good = os.path.join(SCRATCH, f"good-{next(_seq)}")
        os.makedirs(self.good)

    def test_an_entry_with_no_name_is_refused(self):
        rc, _, out = dry(env={"LORA_MODULES": "bogus"})
        self.assertIn("has no name=path", out)
        # ...and the same run without DRY must exit rather than launch. FORCE gets past the GPU guard so this
        # reaches the LoRA block on a box where production is up; the refusal is before any exec.
        e = dict(os.environ)
        for k in ("LORA", "LORA_MODULES"):
            e.pop(k, None)
        e.update({"FORCE": "1", "LORA_MODULES": "bogus"})
        r = subprocess.run(["bash", NATIVE], cwd=ROOT, capture_output=True, text=True, env=e, timeout=300)
        self.assertEqual(r.returncode, 2, (r.stdout + r.stderr)[-400:])

    def test_a_path_that_is_not_a_directory_is_refused(self):
        missing = os.path.join(SCRATCH, "not-there")
        rc, _, out = dry(env={"LORA_MODULES": f"course={missing}"})
        self.assertIn("is not a directory on this box", out)
        e = dict(os.environ)
        for k in ("LORA", "LORA_MODULES"):
            e.pop(k, None)
        e.update({"FORCE": "1", "LORA_MODULES": f"course={missing}"})
        r = subprocess.run(["bash", NATIVE], cwd=ROOT, capture_output=True, text=True, env=e, timeout=300)
        self.assertEqual(r.returncode, 2, (r.stdout + r.stderr)[-400:])

    def test_dry_shows_the_line_instead_of_exiting(self):
        """DRY is a preview: it prints the refusal and still shows what would have been passed."""
        rc, line, out = dry(env={"LORA_MODULES": f"course={os.path.join(SCRATCH, 'not-there')}"})
        self.assertEqual(rc, 0)
        self.assertIn("is not a directory", out)


class TestRecipeFace(unittest.TestCase):
    def setUp(self):
        self.pack = os.path.join(SCRATCH, f"ad-{next(_seq)}")
        os.makedirs(self.pack)

    def test_the_whole_recipe_file_still_parses_with_a_lora_object(self):
        m = recipe_meta({"LORA_MODULES": f"course_s32={self.pack}"})
        self.assertIsInstance(m, dict, "METAONLY wrote no lora object -- the launcher's face is missing")
        self.assertIs(m["enable_lora"], True)
        self.assertEqual(m["boot_modules"], ["course_s32"])
        self.assertEqual((m["max_loras"], m["max_lora_rank"], m["max_cpu_loras"]), (2, 64, 2),
                         "the defaults, as serve/native.sh sets them -- LORACPU moved 4 -> 2 on the reload ladder")
        self.assertGreaterEqual(m["max_cpu_loras"], m["max_loras"],
                                "max_cpu_loras below max_loras is refused AT BOOT: vllm/config/lora.py:121-126"
                                ' raises "max_cpu_loras (%d) must be >= max_loras (%d)". The pair (2, 2) is'
                                " KnowledgeLora/run_eval.py's own, and it is also what the reload ladder survived:"
                                " at LORACPU=4 every unload/load/hit cycle grew Shmem (+195MB, +288MB, +5MB) until the"
                                " third cycle of the same book answered 500 and VllmWorker-1 died; at LORACPU=2, 36"
                                " steps ran with Shmem flat at 77595MB (notes/lora-injection.md §13, 2026-12-13). The"
                                " bound is a floor, not a reason to raise it: the boot's 77.5GB of Shmem moves with"
                                " neither setting, and serve/serve.sh:55 already defaulted to 2.")
        self.assertIs(m["fully_sharded"], False, "the shard flag is off unless asked for, and the recipe says so")
        self.assertEqual(m["boot_module_count"], 1)

    def test_hot_mount_only_records_an_empty_list_not_a_missing_key(self):
        m = recipe_meta({"LORA": "1"})
        self.assertEqual(m["boot_modules"], [], "no adapters pinned is a fact, not an absent field")

    def test_production_records_false_rather_than_nothing(self):
        m = recipe_meta()
        self.assertIsNotNone(m)
        self.assertIs(m["enable_lora"], False)


class TestTheGateReachesTheContainer(unittest.TestCase):
    """serve/serve.sh's LoRA block has to sit ABOVE the loops that forward R9K_*/VLLM_* into MNT.

    The order is the whole check: `export GATE=1` after the loop means the container never sees it, while --enable-lora
    (an ARGS entry, assembled later) does arrive -- a serve with LoRA on and no route to mount one.
    """

    def test_the_export_precedes_the_forwarding_loops(self):
        src = read(SERVE).splitlines()
        i_exp = next(i for i, l in enumerate(src) if l.strip() == f"export {GATE}=1")
        i_loop = next(i for i, l in enumerate(src) if re.match(r"^for v in \$\(env \| grep -o '\^VLLM_", l))
        self.assertLess(i_exp, i_loop, "the gate is exported after the VLLM_* forwarding loop already ran")

    def test_and_replaying_those_lines_forwards_it(self):
        """The structural check above could pass on a file that never runs; this replays the region for real.

        The region is taken in SERVE.SH'S OWN ORDER -- from whichever of the two comes first to whichever comes
        last. Assembling block-then-loops here instead would make this test agree with itself no matter how the file
        is arranged, which is exactly what it did on its first run: the bug was reintroduced and only the structural
        check noticed.
        """
        lines = read(SERVE).splitlines()
        i_lora = next(i for i, l in enumerate(lines) if l.startswith("# LoRA injection"))
        i_loop = next(i for i, l in enumerate(lines)
                      if re.match(r"^for v in \$\(env \| grep -o '\^VLLM_", l))
        region = lines[min(i_lora, i_loop):max(i_lora, i_loop) + 1]
        probe = ("MNT=(); ARGS=()\n" + "\n".join(region) + "\n"
                 f'printf "%s\\n" "${{MNT[@]}}" | grep -c {GATE}\n')
        path = os.path.join(SCRATCH, "replay.sh")
        with open(path, "w", encoding="utf-8") as f:
            f.write(probe)
        r = subprocess.run(["bash", path], cwd=ROOT, capture_output=True, text=True, timeout=120,
                           env={**os.environ, "LORA": "1"})
        self.assertEqual(r.stdout.strip().splitlines()[-1], "1",
                         f"the gate did not reach MNT: {r.stdout!r} {r.stderr[-300:]!r}")

    def test_native_sh_exports_it_too_and_the_child_inherits(self):
        """native.sh has no container, so the export only has to precede the exec -- which it does by construction;
        what is checked here is that both launchers carry the same name, because one of them forgetting it is how
        the two paths come to disagree about whether hot mounting exists."""
        self.assertIn(f"export {GATE}=1", read(NATIVE))
        self.assertIn(f"export {GATE}=1", read(SERVE))


class TestTheCapsAreReachable(unittest.TestCase):
    """recipe-check's cap comparison reads the RUNNING process's argv, not this tree's launch line.

    LORA* are operator knobs (an ambient LORA=1 in the shell must not move the production answer), so the tree's
    DRY line never carries --max-loras and a comparison against it compared nothing at all.
    """

    @classmethod
    def setUpClass(cls):
        cls.rc = recipe_check()
        cls.cmd = cls.rc.production_args()

    def test_the_operator_knobs_are_what_make_the_tree_line_blind(self):
        for k in ("LORA", "LORA_MODULES", "LORAS", "LORARANK", "LORACPU"):
            self.assertIn(k, self.rc.OPERATOR_KNOBS, f"{k} is not stripped: an ambient value moves the answer")
        self.assertNotIn("--enable-lora", self.cmd, "the tree's own line carries LoRA flags -- then this class is moot")

    def _devs(self, meta_lora, live_cmd):
        return [d for d in self.rc.compare(self.cmd, {}, {"lora": meta_lora}, live_cmd) if "lora" in d["key"]]

    def test_a_cap_the_live_process_disagrees_with_is_named_and_sourced(self):
        live = "--enable-lora --max-loras 2 --max-lora-rank 64 --max-cpu-loras 2"
        devs = {d["key"]: d for d in self._devs({"enable_lora": True, "max_loras": 9, "max_lora_rank": 32}, live)}
        self.assertIn("max_loras", devs)
        self.assertEqual(str(devs["max_loras"]["meta"]), "9")
        self.assertEqual(str(devs["max_loras"]["production"]), "2")
        self.assertIn("--max-loras", devs["max_loras"].get("src", ""), "the deviation has to say where 2 came from")
        self.assertIn("max_lora_rank", devs)

    def test_agreeing_caps_are_silent(self):
        live = "--enable-lora --max-loras 2 --max-lora-rank 64 --max-cpu-loras 2"
        caps = {"enable_lora": True, "max_loras": 2, "max_lora_rank": 64, "max_cpu_loras": 2}
        self.assertEqual([d["key"] for d in self._devs(caps, live) if d["key"] != "enable_lora"], [])

    def test_no_live_argv_falls_back_to_the_tree_line_and_says_nothing_about_caps(self):
        """Not a hole: with no argv the caps are unprovable rather than matching, and inventing a deviation from a
        line that cannot carry them is how a gate starts crying wolf on every box.

        enable_lora still fires here -- it is compared against the tree's line, which CAN say whether it passes
        --enable-lora. That asymmetry is the point: one face knows about a bare flag and neither knows about a cap.
        """
        caps = [d["key"] for d in self._devs({"enable_lora": True, "max_loras": 9}, "") if d["key"] != "enable_lora"]
        self.assertEqual(caps, [])

    def test_a_recipe_with_no_lora_key_is_not_a_deviation(self):
        """Recipes written before the lora field existed carry no key. Missing is not disagreeing."""
        devs = [d for d in self.rc.compare(self.cmd, {}, {}, "--enable-lora --max-loras 2") if "lora" in d["key"]]
        self.assertEqual(devs, [])


if __name__ == "__main__":
    unittest.main()
