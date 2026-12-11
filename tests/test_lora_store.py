#!/usr/bin/env python3
"""tests/test_lora_store.py -- the multipart parser the LoRA upload reuses.

What is under test is serve/percept-api.py's parse_multipart, which the upload endpoint reuses rather than
reimplements. The bug here was found by the endpoint on this box: sending adapter_config.json and
adapter_model.safetensors as two `-F file=@` parts stored ONE file, and the adapter was then refused for want of a
config -- files were keyed by the part name, so the second part replaced the first.

The other two checks are the shape the audio front depends on (`files["file"]`) and the refusal a non-multipart
body gets, which names the curl.
"""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TheForm(unittest.TestCase):
    """The parser the upload reuses, because the multi-file case found a bug in it on this box: two
    `-F file=@a -F file=@b` both arrive named "file", and files["file"] kept one."""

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
        self.assertIn("-F file=@clip.wav", cm.exception.message)


if __name__ == "__main__":
    unittest.main(verbosity=2)