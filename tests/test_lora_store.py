#!/usr/bin/env python3
"""tests/test_lora_store.py -- the upload end to end: the parser, the rules, and the wiring.

Three layers, three kinds of test. TheForm reads serve/percept-api.py's parser (the one the endpoint reuses).
TheName/TheUnpack/TheCheck/TheStore test serve/lib/lora-store.py's rules as pure functions over bytes and a
directory -- no serve, no GPU, no adapter on this box. TheRoutes and ThePackResolution read serve/webui.py and
serve/gateway.py the way tests/test_lora_injection.py reads the launcher, rather than starting a sidecar.

Every guard is non-vacuous: put the bug back and one of these fails. Nine mutations were run while the rules were
written and eleven over the wiring; the ones that first escaped are named where they belong.
"""

import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_store():
    spec = importlib.util.spec_from_file_location("lora_store", ROOT / "serve" / "lib" / "lora-store.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = load_store()

# The pack this box serves, spelled the way its safetensors index spells it (64,361 tensors, read off
# model.safetensors.index.json on 2026-12-12). Only the leaves a target module can name matter here.
LEAVES = {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "in_proj_qkv", "in_proj_z", "out_proj",
          "gate_proj", "up_proj", "down_proj", "lm_head"}


def adapter(r=16, targets=("q_proj", "o_proj"), base="/home/jiulu/models/Qwen4-35B-A3B-FP8-Abliterated-shim",
            alpha=32, name="adapter_config.json"):
    return {name: json.dumps({"base_model_name_or_path": base, "r": r, "lora_alpha": alpha,
                              "target_modules": list(targets), "task_type": "CAUSAL_LM"}).encode()}


def with_weights(files, tag=b"weights"):
    """An adapter whose .safetensors is shaped the way a real one is: a little-endian u64 header length, the header
    JSON, then the data region. Measured 2026-12-12: this fixture used to be b"SAFETENSORS" + tag + bytes(64), and
    serve/lib/lora-store.py's check PASSed it -- while vLLM's own init_static_loras died on the very same bytes with
    "header too large". A fixture that is not shaped like the thing is a check of nothing (see test_a_fake_header
    below, which is the fake the fixture used to be)."""
    out = dict(files)
    hdr = json.dumps({"model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight":
                      {"dtype": "F16", "shape": [16, 2048], "data_offsets": [0, 65536]},
                      "model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight":
                      {"dtype": "F16", "shape": [2048, 16], "data_offsets": [65536, 131072]}}).encode()
    blob = struct.pack("<Q", len(hdr)) + hdr + (b"\0" * 131072) + tag
    out["adapter_model.safetensors"] = blob
    return out


def zipped(files, prefix="", order=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k in order or sorted(files):
            z.writestr((prefix + k) if prefix else k, files[k],
                       compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def tgz(files, prefix=""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for k in sorted(files):
            info = tarfile.TarInfo((prefix + k) if prefix else k)
            info.size = len(files[k])
            t.addfile(info, io.BytesIO(files[k]))
    return buf.getvalue()


class TheName(unittest.TestCase):
    def test_a_name_may_not_travel(self):
        """A name becomes a path. Non-vacuous: dropping the regex's slash rule lets '../x' through."""
        self.assertIsNone(S.bad_name("course_s32"))
        self.assertIsNone(S.bad_name("course.s32.v2"))
        for bad in ("", None, "../etc", "a/b", "a b", ".hidden", "x" * 65, "a\\b"):
            self.assertIsNotNone(S.bad_name(bad), f"{bad!r} should be refused")

    def test_the_longest_name_is_sixty_four(self):
        self.assertIsNone(S.bad_name("n" * 64))
        self.assertIsNotNone(S.bad_name("n" * 65))


class TheUnpack(unittest.TestCase):
    def setUp(self):
        self.files = with_weights(adapter(), tag=b"abc")

    def test_a_zip_unwraps_and_a_tgz_unwraps(self):
        f1, _ = S.unpack("course.zip", zipped(self.files, prefix="course_s32/"), 1 << 20)
        self.assertIn("adapter_config.json", f1)              # unwrapped: the config is at the top, not under course_s32/
        f2, _ = S.unpack("course.tar.gz", tgz(self.files, prefix="course_s32/"), 1 << 20)
        self.assertIn("adapter_config.json", f2)

    def test_member_order_does_not_move_the_digest(self):
        """THE DE-DUPLICATION'S WHOLE CLAIM: the same adapter zipped twice, in a different order, is one adapter."""
        a, _ = S.unpack("a.zip", zipped(self.files, order=["adapter_config.json", "adapter_model.safetensors"]), 1 << 20)
        b, _ = S.unpack("b.zip", zipped(self.files, order=["adapter_model.safetensors", "adapter_config.json"]), 1 << 20)
        self.assertEqual(S.digest(a), S.digest(b))
        # ... and a different member ORDER in the archive is not the same as a different member NAME here:
        self.assertNotEqual(S.digest(self.files), S.digest(with_weights(adapter(), tag=b"xyz")))

    def test_a_zip_is_reproducible_byte_for_byte(self):
        """Two zipfiles of the same files, written by the same code, digest the same -- which is what makes the
        extracted-set digest the right choice: zip metadata (timestamps) differs, the set does not."""
        z1, z2 = zipped(self.files, prefix="p/"), zipped(self.files, prefix="p/")
        self.assertEqual(S.unpack("a.zip", z1, 1 << 20)[0], S.unpack("b.zip", z2, 1 << 20)[0])

    def test_the_digest_frames_names_and_lengths(self):
        """Non-vacuous against h.update(b): without the name and the length, {"a": b"XY"} and {"a": b"X",
        "b": b"Y"} produce the same byte stream and therefore the same digest -- two different adapters, one
        directory, and the second never published. This is the case that caught it."""
        one = {"a.txt": b"XY"}
        two = {"a.txt": b"X", "b.txt": b"Y"}
        self.assertNotEqual(S.digest(one), S.digest(two))
        self.assertEqual(S.digest(one), S.digest({"a.txt": b"XY"}))
        # ... and a longer name with the same bytes is a different adapter too
        self.assertNotEqual(S.digest(one), S.digest({"a.txtx": b"XY"}))

    def test_a_member_cannot_escape(self):
        for bad in ("../evil", "a/../../evil", "/etc/passwd"):
            with self.assertRaises(ValueError):
                S.unpack("x.zip", zipped({"adapter_config.json": b"{}", bad: b"pwn"}), 1 << 20)

    def test_an_absolute_member_is_refused_too(self):
        """os.path.join(root, '/etc/x') ignores the root, so absolute is its own case and not covered by '..'."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("/tmp/evil", b"x")
        with self.assertRaises(ValueError):
            S.unpack("x.zip", buf.getvalue(), 1 << 20)

    def test_the_cap_is_checked_after_extraction(self):
        """A zip can declare a small size and hold a lot; the cap has to see the bytes, not the header."""
        with self.assertRaises(ValueError) as cm:
            S.unpack("x.zip", zipped(self.files), 32)
        self.assertIn("cap", str(cm.exception))

    def test_a_bare_safetensors_part_is_taken_as_itself(self):
        files, _ = S.unpack("adapter_model.safetensors", b"SAFETENSORS", 1 << 20)
        self.assertEqual(files, {"adapter_model.safetensors": b"SAFETENSORS"})


class TheCheck(unittest.TestCase):
    def test_a_good_adapter_passes(self):
        checks, valid = S.validate(with_weights(adapter()), leaves=LEAVES, max_rank=64, pack=None)
        self.assertTrue(valid, checks)
        self.assertEqual({c["check"] for c in checks}, {"config", "weights", "header", "rank", "targets", "pack",
                                                        "base", "alpha"})

    def test_rank_over_the_launch_line_is_refused(self):
        _, valid = S.validate(with_weights(adapter(r=96)), leaves=LEAVES, max_rank=64)
        self.assertFalse(valid)

    def test_a_target_module_the_pack_does_not_have_is_refused(self):
        _, valid = S.validate(with_weights(adapter(targets=("q_proj", "sparse_mlp"))), leaves=LEAVES, max_rank=64)
        self.assertFalse(valid)

    def test_a_dotted_target_is_matched_on_its_leaf(self):
        """vLLM matches the module suffix, so model.language_model.layers.3.self_attn.q_proj is q_proj."""
        _, valid = S.validate(with_weights(adapter(targets=("model.language_model.layers.3.self_attn.q_proj",))),
                              leaves=LEAVES, max_rank=64)
        self.assertTrue(valid)

    def test_no_pack_says_so_rather_than_passing(self):
        """The check that cannot look must not answer ok -- a silent pass is the failure this stack keeps meeting."""
        checks, valid = S.validate(with_weights(adapter()), leaves=None, max_rank=64)
        pack = next(c for c in checks if c["check"] == "pack")
        self.assertIsNone(pack["ok"])
        self.assertTrue(pack["warn"])
        self.assertIn("NOT CHECKED", pack["detail"])
        self.assertTrue(valid, "an unchecked target is a warning, not a refusal")

    def test_a_config_without_weights_is_refused(self):
        checks, valid = S.validate(adapter(), leaves=LEAVES, max_rank=64)
        self.assertFalse(valid)
        self.assertEqual([c["check"] for c in checks], ["weights"], "refused at the first thing missing")
        self.assertIn("vLLM needs the deltas", checks[0]["detail"])

    def test_weights_without_a_config_is_refused(self):
        _, valid = S.validate({"adapter_model.safetensors": b"x"}, leaves=LEAVES, max_rank=64)
        self.assertFalse(valid)

    def test_a_base_that_is_not_the_served_pack_warns_and_names_what_vllm_does_with_it(self):
        """Measured 2026-12-13, arm lora-armreal2: the real q4m32 adapter names a base this box does not serve, vLLM
        loaded it (serving.py:226) and the output moved (-1.191503 -> -0.696975). peft_helper.py:176-208 reads r and
        bias only, so the string is PROVENANCE on the --lora-modules path -- and refusing it cost us our first real
        adapter. It warns, says why, and points at the knob that makes it a refusal again."""
        checks, valid = S.validate(with_weights(adapter(base="/mnt/data/models/Qwen4-35B-Abliterated-bf16")),
                                   leaves=LEAVES, max_rank=64, pack=Path("/home/jiulu/models/pack"))
        base = next(c for c in checks if c["check"] == "base")
        self.assertTrue(valid, "a base mismatch is not a refusal on the --lora-modules path: %s" % base["detail"])
        self.assertTrue(base["warn"], "it must SAY so, not pass silently")
        self.assertIn("peft_helper.py:176-208", base["detail"], base["detail"])
        self.assertIn("filesystem_resolver.py:38", base["detail"], base["detail"])
        self.assertIn("LORA_BASE_STRICT=1", base["detail"], base["detail"])

    def test_LORA_BASE_STRICT_makes_the_same_adapter_a_refusal(self):
        """The guard is not gone, it is a knob: an operator who trained against another model wants the refusal."""
        files = with_weights(adapter(base="/mnt/data/models/Qwen4-35B-Abliterated-bf16"))
        _, loose = S.validate(files, leaves=LEAVES, max_rank=64, pack=Path("/home/jiulu/models/pack"))
        _, tight = S.validate(files, leaves=LEAVES, max_rank=64, pack=Path("/home/jiulu/models/pack"),
                              base_strict=True)
        self.assertTrue(loose)
        self.assertFalse(tight)

    def test_the_base_check_reads_the_knob_per_call(self):
        """cfg() is read per call, so a test that sets the environment between two calls sees both answers."""
        files = with_weights(adapter(base="/mnt/data/models/other-pack"))
        os.environ["LORA_BASE_STRICT"] = "1"
        try:
            self.assertTrue(S.cfg()["base_strict"])
            _, valid = S.validate(files, leaves=LEAVES, max_rank=64, pack=Path("/home/jiulu/models/pack"),
                                  base_strict=S.cfg()["base_strict"])
            self.assertFalse(valid)
        finally:
            os.environ.pop("LORA_BASE_STRICT", None)
        self.assertFalse(S.cfg()["base_strict"])

    def test_a_hub_id_base_warns_rather_than_refuses(self):
        _, ok = S.validate(with_weights(adapter(base="jiulu/course-lora")), leaves=LEAVES, max_rank=64,
                           pack=Path("/home/jiulu/models/pack"))
        self.assertTrue(ok, "a hub id cannot be compared, so it warns rather than refuses")

    def test_a_broken_config_is_a_refusal_and_not_a_crash(self):
        files = {"adapter_config.json": b"{not json"}
        files.update(with_weights(files))                       # shaped weights, so the config is what breaks
        checks, valid = S.validate(files)
        self.assertFalse(valid)
        self.assertIn("does not parse", next(c["detail"] for c in checks if c["check"] == "config"))

    def test_a_fake_header_is_the_refusal_that_costs_a_boot(self):
        """The byte string this suite's fixture used to write, and the one ~/models/lora/smoke_probe really holds.
        tools/lora_check.py PASSed smoke_probe on 2026-12-12; the window booted it and died in init_static_loras with
        "Error while deserializing header: header too large". The check must read the bytes, not the file list."""
        fake = b"ORSAKE_FAKE" + bytes(120)                       # 128 bytes, as smoke_probe's is
        checks, valid = S.validate({"adapter_config.json": adapter()["adapter_config.json"],
                                    "adapter_model.safetensors": fake}, leaves=LEAVES, max_rank=64)
        self.assertFalse(valid, "a header vLLM cannot read is fatal, not a warning")
        hdr = next(c["detail"] for c in checks if c["check"] == "header")
        self.assertIn("header too large", hdr)
        self.assertIn(str(struct.unpack_from("<Q", fake, 0)[0]), hdr, "the receipt names the number, not the mood")

    def test_a_header_that_outruns_its_own_data_region_is_refused(self):
        """A header that parses and still lies: offsets past the end of the data region. vLLM reads the tensors it
        was promised, so this fails at the same place as a bad length does."""
        hdr = json.dumps({"a.lora_A.weight": {"dtype": "F16", "shape": [16, 16], "data_offsets": [0, 4096]}}).encode()
        blob = struct.pack("<Q", len(hdr)) + hdr + bytes(64)     # promises 4096 bytes of data, carries 64
        files = dict(adapter())
        files["adapter_model.safetensors"] = blob
        checks, valid = S.validate(files, leaves=LEAVES, max_rank=64)
        self.assertFalse(valid)
        self.assertIn("data region", next(c["detail"] for c in checks if c["check"] == "header"))

    def test_pack_leaves_reads_an_index(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            self.assertIsNone(S.pack_leaves(p))
            (p / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {"model.language_model.layers.0.self_attn.q_proj.weight": "a.safetensors",
                                "model.language_model.layers.0.mlp.experts.7.down_proj.weight": "a.safetensors",
                                "model.language_model.layers.0.mlp.experts.7.down_proj.weight_scale_inv": "a.safetensors"}}))
            self.assertEqual(S.pack_leaves(p), {"q_proj", "down_proj"})


class TheStore(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = Path(self.d.name) / "lora"
        self.files = with_weights(adapter(), tag=b"same")

    def tearDown(self):
        self.d.cleanup()

    def test_upload_then_the_same_upload_again_stores_one_copy(self):
        a = S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, engine=None, load=False)
        b = S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, engine=None, load=False)
        self.assertTrue(a["published"])
        self.assertFalse(b["published"], "the same bytes are already stored")
        self.assertTrue(b["deduped"])
        self.assertEqual(a["sha256"], b["sha256"])
        self.assertEqual(len(list((self.root / ".store").iterdir())), 1)

    def test_two_names_over_one_adapter_cost_nothing(self):
        """The requirement, in the form an operator meets: the same file arrives under two names."""
        S.put(self.root, "course_v1", self.files, leaves=LEAVES, max_rank=64, load=False)
        b = S.put(self.root, "course_v2", self.files, leaves=LEAVES, max_rank=64, load=False)
        self.assertTrue(b["deduped"] or not b["published"])
        links = sorted(p.name for p in self.root.iterdir() if p.is_symlink())
        self.assertEqual(links, ["course_v1", "course_v2"])
        self.assertEqual((self.root / "course_v1").resolve(), (self.root / "course_v2").resolve())
        self.assertEqual(len(list((self.root / ".store").iterdir())), 1, "one digest, two names")

    def test_a_retrained_adapter_repoints_and_prunes_the_orphan(self):
        old = with_weights(adapter(), tag=b"old")
        S.put(self.root, "course", old, leaves=LEAVES, max_rank=64, load=False)
        row = S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, load=False)
        self.assertNotEqual(row["replaced"], None)
        self.assertEqual(row["pruned"], [row["replaced"]] or row["pruned"])
        self.assertEqual((self.root / "course").resolve().name, row["sha256"])
        self.assertEqual([p.name for p in (self.root / ".store").iterdir()], [row["sha256"]])

    def test_shared_says_the_bytes_are_already_stored_under_another_name(self):
        """The word the reply needed: a zip and a two-part upload of the same adapter both answer
        published=false, deduped=false -- which reads as the opposite of what happened."""
        S.put(self.root, "a", self.files, leaves=LEAVES, max_rank=64, load=False)
        row = S.put(self.root, "b", self.files, leaves=LEAVES, max_rank=64, load=False)
        self.assertTrue(row["shared"])
        self.assertFalse(row["deduped"])
        self.assertFalse(row["published"])
        same = S.put(self.root, "b", self.files, leaves=LEAVES, max_rank=64, load=False)
        self.assertTrue(same["deduped"])
        self.assertFalse(same["shared"], "this name already held these bytes")

    def test_a_prune_keeps_a_digest_another_name_still_points_at(self):
        """Non-vacuous: pruning by 'the digest nobody re-pointed to' would delete the shared one."""
        S.put(self.root, "a", self.files, leaves=LEAVES, max_rank=64, load=False)
        S.put(self.root, "b", self.files, leaves=LEAVES, max_rank=64, load=False)
        (self.root / "a").unlink()
        gone = S.prune(self.root)
        self.assertEqual(gone, [], "b still points at it")
        (self.root / "b").unlink()
        self.assertEqual(len(S.prune(self.root)), 1)

    def test_the_link_is_atomic_and_a_reader_never_sees_a_half(self):
        S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, load=False)
        S.put(self.root, "course", with_weights(adapter(), tag=b"new"), leaves=LEAVES, max_rank=64, load=False)
        self.assertTrue((self.root / "course").is_symlink())
        self.assertFalse(list(self.root.glob(".course.link-*")), "the temporary link is renamed, not left behind")
        self.assertTrue((self.root / "course" / "adapter_config.json").exists())

    def test_an_invalid_adapter_is_kept_and_not_loaded(self):
        """Stored, checked, refused at the load -- and the reason says which half failed."""
        row = S.put(self.root, "course", with_weights(adapter(r=96)), leaves=LEAVES, max_rank=64,
                    engine="http://127.0.0.1:1", load=True)
        self.assertFalse(row["valid"])
        self.assertIsNone(row["loaded"], "the engine was never asked")
        self.assertIn("check failed", row["why"])
        self.assertTrue((self.root / "course" / "adapter_config.json").exists(), "the bytes are kept")

    def test_a_load_the_engine_answers_404_is_reported_not_swallowed(self):
        """The live engine has no --enable-lora today (404, measured 2026-12-12). A dead engine and a missing route
        must both reach the caller; neither may look like a load."""
        row = S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64,
                    engine="http://127.0.0.1:8180", load=True, timeout=3.0)
        self.assertTrue(row["valid"])
        self.assertFalse(row["loaded"])
        self.assertTrue(row["engine"] in (404, None), row)
        self.assertTrue(row["why"], "the reply always carries why the load did not happen")

    def test_the_ledger_records_every_upload(self):
        led = Path(self.d.name) / "ledger.jsonl"
        S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, load=False, ledger=led)
        S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, load=False, ledger=led)
        rows = [json.loads(l) for l in led.read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["deduped"] for r in rows], [False, True])
        for k in ("at", "name", "sha256", "bytes", "files", "valid", "checks", "why", "loaded"):
            self.assertIn(k, rows[0], k)

    def test_listing_reads_the_same_code_and_says_what_is_an_orphan(self):
        S.put(self.root, "course", self.files, leaves=LEAVES, max_rank=64, load=False)
        out = S.listing(self.root, leaves=LEAVES, max_rank=64)
        self.assertEqual([n["name"] for n in out["names"]], ["course"])
        self.assertTrue(out["names"][0]["valid"])
        self.assertIn("adapter_config.json", out["names"][0]["files"])
        self.assertEqual(out["orphans"], [])
        (self.root / "course").unlink()
        out = S.listing(self.root, leaves=LEAVES, max_rank=64)
        self.assertEqual(out["orphans"], [S.digest(self.files)], "unreferenced, listed not deleted")


class TheForm(unittest.TestCase):
    """The parser the upload reuses (serve/percept-api.py's parse_multipart), because the multi-file case found a
    bug in it on this box: two `-F file=@a -F file=@b` both arrive named "file", and files["file"] kept one."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("percept_api_t", ROOT / "serve" / "percept-api.py")
        cls.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.api)

    def body(self, parts):
        b = b""
        for ctype, name, fn, data in parts:
            b += (f"--BOUND\r\nContent-Disposition: form-data; name=\"{name}\""
                  + (f"; filename=\"{fn}\"" if fn else "")
                  + f"\r\nContent-Type: {ctype}\r\n\r\n").encode() + data + b"\r\n"
        return b + b"--BOUND--\r\n"

    CT = "multipart/form-data; boundary=BOUND"

    def test_one_file_part(self):
        fields, files = self.api.parse_multipart(self.CT, self.body(
            [("text/plain", "file", "a.bin", b"AAA"), ("text/plain", "name", None, b"course")]))
        self.assertEqual(files["file"], ("a.bin", b"AAA"))
        self.assertEqual(fields["name"], "course")

    def test_two_parts_under_one_name_both_survive(self):
        """Non-vacuous: files[name] = (fn, data) for both keeps ONE, and the upload then refuses the adapter for
        want of a config -- which is what POST /api/lora/upload did before the suffix."""
        _fields, files = self.api.parse_multipart(self.CT, self.body(
            [("application/json", "file", "adapter_config.json", b"{}"),
             ("application/octet-stream", "file", "adapter_model.safetensors", b"SAFETENSORS")]))
        self.assertEqual(len(files), 2, files)
        self.assertEqual(sorted(fn for fn, _ in files.values()),
                         ["adapter_config.json", "adapter_model.safetensors"])
        self.assertIn("file", files, "the first key must stay what the audio front reads")

    def test_a_body_that_is_not_multipart_names_the_curl(self):
        with self.assertRaises(self.api.ApiError) as cm:
            self.api.parse_multipart("application/json", b'{"a":1}')
        self.assertEqual(cm.exception.status, 400)
        self.assertIn("-F file=@", cm.exception.message)


class ThePackResolution(unittest.TestCase):
    """lora_cfg's pack lookup, with the engine stubbed: the target-module check compares against the model the
    serve is running, and the first version of the cache never got there at all."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("webui_t", ROOT / "serve" / "webui.py")
        cls.web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.web)

    def setUp(self):
        self.web._LORA_PACK.update(at=0.0, engine=None, pack=None, leaves=None)
        self.asked = []
        self.real = self.web.LORA_STORE.pack_from_engine
        self.web.LORA_STORE.pack_from_engine = lambda url, timeout=10.0: (self.asked.append(url)
                                                                         or (Path("/tmp/pack"), "Qwen4"))

    def tearDown(self):
        self.web.LORA_STORE.pack_from_engine = self.real

    def test_the_first_call_asks_the_engine(self):
        """Non-vacuous: requiring the cached engine to equal this one made the first comparison false, so the pack
        came back None and the target check answered NOT CHECKED on a box that could have answered."""
        c = self.web.lora_cfg("http://127.0.0.1:8180")
        self.assertEqual(self.asked, ["http://127.0.0.1:8180"])
        self.assertEqual(c["pack"], Path("/tmp/pack"))

    def test_the_second_call_is_cached(self):
        self.web.lora_cfg("http://127.0.0.1:8180")
        self.web.lora_cfg("http://127.0.0.1:8180")
        self.assertEqual(len(self.asked), 1, "the engine is asked once per ttl, not once per listing")

    def test_LORA_PACK_wins_over_the_engine(self):
        os.environ["LORA_PACK"] = "/tmp/from-env"
        try:
            c = self.web.lora_cfg("http://127.0.0.1:8180")
            self.assertEqual(c["pack"], Path("/tmp/from-env"))
            self.assertEqual(self.asked, [], "an operator's answer beats a question")
        finally:
            os.environ.pop("LORA_PACK", None)

    def test_an_engine_that_names_no_root_says_so(self):
        self.web.LORA_STORE.pack_from_engine = lambda url, timeout=10.0: (None, None)
        c = self.web.lora_cfg("http://127.0.0.1:8180")
        self.assertIsNone(c["pack"])
        self.assertIsNone(c["leaves"], "no pack means the target check reports NOT CHECKED, not ok")


class TheRoutes(unittest.TestCase):
    """The wiring, read off the files rather than through a live sidecar: a route the door keys, a handler that
    reaches the store, and a status per outcome. tests/test_lora_injection.py reads serve/native.sh the same way."""

    @classmethod
    def setUpClass(cls):
        cls.gw = (ROOT / "serve" / "gateway.py").read_text()
        cls.web = (ROOT / "serve" / "webui.py").read_text()

    def test_the_door_routes_api_to_the_pages_sidecar(self):
        self.assertIn('("/api/", PAGES)', self.gw)

    def test_the_door_keys_a_path_it_does_not_know(self):
        """An upload writes files off the LAN. It must be KEYED by being unknown, not by a new rule."""
        ns = {}
        exec(compile(self.gw.split("def auth_group")[0].rsplit("OPEN_EXACT", 1)[0] + "OPEN_EXACT = " +
                     self.gw.split("OPEN_EXACT = ", 1)[1].split("def auth_group")[0], "gw", "exec"), ns)
        self.assertNotIn("/api/lora/upload", ns["OPEN_EXACT"])
        self.assertNotIn("/api/lora", " ".join(ns["OPEN_PREFIX"]))

    def test_the_sidecar_answers_the_route_without_relaying_it(self):
        self.assertIn('if path == "/api/lora/upload" or path == "/api/lora/unload":', self.web)
        self.assertIn('if path == "/api/lora":', self.web)

    def test_the_handler_checks_the_key_before_it_writes_anything(self):
        body = self.web.split("def lora_write", 1)[1].split("# -- routing", 1)[0]
        self.assertLess(body.index("self.want_key()"), body.index("self.read_body()"))

    def test_the_statuses_split_stored_from_loaded(self):
        body = self.web.split("def lora_write", 1)[1]
        self.assertIn("422 if not row[\"valid\"] else 502", body)

    def test_the_store_and_the_parser_are_loaded_not_copied(self):
        self.assertIn('_load_sibling("lora_store", "lib/lora-store.py")', self.web)
        self.assertIn('_load_sibling("percept_api", "percept-api.py")', self.web)
        self.assertEqual(self.web.count("def parse_multipart"), 0, "the parser was copied into webui.py")

    def test_the_cli_shares_the_implementation(self):
        tool = (ROOT / "tools" / "lora_check.py").read_text()
        self.assertIn("lora-store.py", tool)
        self.assertIn("S.validate(", tool)
        self.assertIn("return 4", tool, "could not run is its own exit")


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TheToolVerdict(unittest.TestCase):
    """tools/lora_check.py's own words, run as a tool. The check underneath can be right and the tool still lie:
    on 2026-12-13 the real q4m32 adapter answered "[BAD] base ... REFUSED" from a validate() that called it valid,
    because the mark read `ok` before `warn`. So the exit code and the colour are asserted here, not in lora-store."""

    CHECK = ROOT / "tools" / "lora_check.py"
    PACK = "/home/jiulu/models/Qwen4-35B-Abliterated-shim"

    def run_tool(self, base, env=None, r=16, files=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "adapter"
            p.mkdir()
            for k, v in (files if files is not None else with_weights(adapter(base=base, r=r))).items():
                (p / k).write_bytes(v)
            e = dict(os.environ, LORA_PACK=self.PACK, LOCAL_ENV="/dev/null", **(env or {}))
            r = subprocess.run([sys.executable, str(self.CHECK), str(p)], capture_output=True, text=True, env=e)
            return r.returncode, r.stdout + r.stderr

    def test_a_base_mismatch_warns_and_the_tool_still_passes(self):
        rc, out = self.run_tool("/mnt/data/models/Qwen4-35B-Abliterated-bf16")
        self.assertEqual(rc, 0, out)
        line = next((l for l in out.splitlines() if " base:" in l), "")
        self.assertTrue(line.startswith("  [warn]"), line)
        self.assertNotIn("[BAD]", out, "a warning printed in the colour of a refusal is the same lie")

    def test_the_same_adapter_is_refused_under_LORA_BASE_STRICT(self):
        rc, out = self.run_tool("/mnt/data/models/Qwen4-35B-Abliterated-bf16", {"LORA_BASE_STRICT": "1"})
        self.assertEqual(rc, 1, out)
        line = next((l for l in out.splitlines() if " base:" in l), "")
        self.assertTrue(line.startswith("  [BAD]"), line)

    def test_a_hub_id_base_prints_warn_and_not_ok(self):
        """The other half of the same precedence: a hub id cannot be compared, so base answers ok=True WITH warn=True.
        Reading `ok` first printed [ok ] -- a check that could not look, wearing the colour of one that did."""
        rc, out = self.run_tool("jiulu/course-lora")
        line = next((l for l in out.splitlines() if " base:" in l), "")
        self.assertTrue(line.startswith("  [warn]"), line)
        self.assertEqual(rc, 0, out)

    def test_a_missing_alpha_warns_in_the_tool_and_is_not_coloured_ok(self):
        """The mark reads `warn` before `ok`, so a check that says "PEFT default applies" cannot print [ok ]. It did
        until 2026-12-13: `mark = "ok " if ch["ok"] else ...` answered [ok ] alpha for an adapter with no lora_alpha,
        which is the same lie as [BAD] on a warning -- a fact that warns, wearing the colour of a pass."""
        files = with_weights(adapter())
        cfgj = json.loads(files["adapter_config.json"])
        cfgj.pop("lora_alpha")
        files["adapter_config.json"] = json.dumps(cfgj).encode()
        rc, out = self.run_tool(self.PACK, files=files)
        line = next((l for l in out.splitlines() if " alpha:" in l), "")
        self.assertTrue(line.startswith("  [warn]"), line)
        self.assertEqual(rc, 0, out)

    def test_a_rank_over_the_line_is_still_BAD(self):
        """The knob must not have widened the wrong hole: rank 96 against --max-lora-rank 64 refuses either way."""
        rc, out = self.run_tool(self.PACK, {"LORA_MAX_RANK": "64"}, r=96)
        self.assertEqual(rc, 1, out)
        line = next((l for l in out.splitlines() if " rank:" in l), "")
        self.assertTrue(line.startswith("  [BAD]"), line)
