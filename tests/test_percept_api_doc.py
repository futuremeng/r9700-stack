#!/usr/bin/env python3
"""tests/test_percept_api_doc.py -- the About page's API reference is a document about a real surface.

The card used to answer "how do I call asr/tts" with curl blocks: what to paste, never what may be sent or what
comes back. serve/lib/percept-usage.py now emits a reference per endpoint -- request shape, every parameter with
where it goes and whether it is required, the response body, each status with what earns it -- generated out of
serve/percept-api.py's own tables. That indirection is worth nothing unless three sets are equal, and this file
is where they are held equal:

  1. no phantom parameter -- every name documented is a field the front reads on that route, and every field it
     reads (including the accepted-and-ignored ones) is documented;
  2. no phantom status -- every code documented is raised, and no raised code is missing;
  3. no phantom model -- the ids documented are exactly the front's table for that task, aliases named.

Plus the two properties a document in a pane has to have: it fits (68 columns, so nothing wraps inside a flag),
and it is wired (a column, a caption and a Copy button per block, with the {{BASE}} / {{FRONT}} markers about.js
sweeps). Stdlib only, no GPU, no browser, no box: `python3 tests/test_percept_api_doc.py`.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRAP = 68                      # about.js hard-wraps every paste block at this width


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FRONT = _load(os.path.join(ROOT, "serve", "percept-api.py"), "percept_front_doc")
USAGE = _load(os.path.join(ROOT, "serve", "lib", "percept-usage.py"), "percept_usage_doc")
with open(os.path.join(ROOT, "serve", "percept-api.py"), encoding="utf-8") as f:
    FRONT_SRC = f.read()
with open(os.path.join(ROOT, "serve", "web", "about.html"), encoding="utf-8") as f:
    ABOUT_HTML = f.read()
with open(os.path.join(ROOT, "serve", "web", "about.js"), encoding="utf-8") as f:
    ABOUT_JS = f.read()

def card(marker: str) -> str:
    """One card's markup, bounded by its own </section>. An unbounded slice runs to the end of the file and then
    every later card reads as part of this one -- which is how a check for "not in the perception card" passed."""
    body = ABOUT_HTML.split(marker, 1)[1]
    return body.split("</section>", 1)[0]


BLOCKS = {b[0]: (b[1], b[2]) for b in USAGE.blocks() if b[0] in ("api-asr", "api-tts")}


def documented_params(text: str) -> set[str]:
    sec = text.split("PARAMETERS", 1)[1].split("RESPONSE", 1)[0]
    return {m.group(1) for m in re.finditer(r"^  ([a-z_]+)\s{2,}(?:form|json)/", sec, re.M)}


def documented_statuses(text: str) -> set[int]:
    sec = text.split("ERRORS", 1)[1].split("EXAMPLE", 1)[0]
    return {int(m.group(1)) for m in re.finditer(r"^  (\d{3})  ", sec, re.M)}


# What each route reads, from the front's own source: the two names every route checks by hand, then every field
# lookup in the parser for that shape. Re-typing these here would be the second claim this test exists to avoid.
# The ignored fields are read too -- they are simply dropped after being read -- so a set built from the lookup
# calls alone reports `language` and `voice` as phantom parameters the reference correctly documents.
READ = {
    "api-asr": {"file", "model", "response_format"}
    | set(re.findall(r'fields\.get\("([a-z_]+)"\)', FRONT_SRC))
    | set(FRONT.IGNORED["/v1/audio/transcriptions"]),
    "api-tts": {"model", "input", "response_format"}
    | set(re.findall(r'payload\.get\("([a-z_]+)"\)', FRONT_SRC))
    | set(FRONT.IGNORED["/v1/audio/speech"]),
}
# Three spellings of one raise: an ApiError, an error JSON, a direct send -- and the launcher's own refusal,
# which arrives as a tuple from status_from_failure() rather than as an exception, so a regex that only knows the
# first two reports a 503 the front clearly returns. 200 is excluded because it is a response, not an error.
RAISED = {int(c) for c in re.findall(r"(?:ApiError|send_error_json|self\.send)\((\d{3})", FRONT_SRC)}
RAISED |= {int(c) for c in re.findall(r"return \((\d{3}),", FRONT_SRC)}
RAISED -= {200}


class TheReferenceExists(unittest.TestCase):
    def test_both_endpoints_are_documented_and_are_not_the_curl_block(self):
        self.assertEqual(set(BLOCKS), {"api-asr", "api-tts"})
        for bid, (caption, text) in BLOCKS.items():
            with self.subTest(endpoint=bid):
                for section in ("REQUEST", "PARAMETERS", "RESPONSE", "ERRORS", "EXAMPLE"):
                    self.assertIn(section, text, f"{bid} has no {section} section")
                self.assertTrue(caption.startswith("POST /v1/audio/"))
                # the curl block answers "what do I paste"; this must answer more than that
                self.assertGreater(text.count("\n"), 25, f"{bid} is a curl block with a longer comment")


class NoPhantomParameter(unittest.TestCase):
    def test_every_documented_parameter_is_read_by_the_front(self):
        for bid, text in ((b, t) for b, (_c, t) in BLOCKS.items()):
            with self.subTest(endpoint=bid):
                self.assertLessEqual(documented_params(text), READ[bid],
                                     f"documented {sorted(documented_params(text))} vs read {sorted(READ[bid])}")

    def test_every_field_the_front_takes_is_documented_including_the_ignored_ones(self):
        """The ignored fields are the ones a caller cannot see fail: everything looks fine and an assumption
        quietly dies. Documenting the four it rejects and not the two it swallows would be the polite lie."""
        for bid, text in ((b, t) for b, (_c, t) in BLOCKS.items()):
            with self.subTest(endpoint=bid):
                self.assertLessEqual(READ[bid], documented_params(text),
                                     f"read {sorted(READ[bid])} vs documented {sorted(documented_params(text))}")

    def test_an_ignored_field_is_says_ignored_and_not_merely_listed(self):
        for route, bid in (("/v1/audio/transcriptions", "api-asr"), ("/v1/audio/speech", "api-tts")):
            for field, why in FRONT.IGNORED[route].items():
                with self.subTest(endpoint=bid, field=field):
                    self.assertIn(field, BLOCKS[bid][1])
                    self.assertIn("accepted and ignored", BLOCKS[bid][1])
                    self.assertIn(why.split()[0], BLOCKS[bid][1], "the reason is the useful half")


class NoPhantomStatus(unittest.TestCase):
    def test_every_documented_status_is_raised_by_the_front(self):
        for bid, (caption, text) in BLOCKS.items():
            with self.subTest(endpoint=bid):
                self.assertLessEqual(documented_statuses(text), RAISED,
                                     f"documented {sorted(documented_statuses(text))} vs raised {sorted(RAISED)}")

    def test_no_raised_status_is_missing_from_the_reference(self):
        for bid, (caption, text) in BLOCKS.items():
            with self.subTest(endpoint=bid):
                self.assertLessEqual(RAISED, documented_statuses(text),
                                     f"raised {sorted(RAISED)} vs documented {sorted(documented_statuses(text))}")

    def test_the_upload_cap_is_documented_because_the_front_enforces_one(self):
        """A cap that is not in the reference is a 413 a caller meets instead of reads. This is the check that
        found it: the front raises 413 at two sites and the first draft of the reference did not mention it."""
        self.assertIn("413", FRONT_SRC)
        for bid, (caption, text) in BLOCKS.items():
            with self.subTest(endpoint=bid):
                self.assertIn("413", text.split("ERRORS", 1)[1])

    def test_the_two_statuses_that_surprise_people_say_what_they_really_are(self):
        """503 on this box is three different things -- memory floor, no sherpa binary, model group absent --
        and 429 is a queue, not a rate limit. A reference that flattens either into "service unavailable" has
        documented the status and hidden the fact."""
        text = BLOCKS["api-asr"][1]
        for probe in ("memory floor", "sherpa", "Retry-After", "one run in flight"):
            with self.subTest(probe=probe):
                self.assertIn(probe, text)


class NoPhantomModel(unittest.TestCase):
    def test_the_ids_documented_are_exactly_the_fronts_table_for_that_task(self):
        for task, bid in (("asr", "api-asr"), ("tts", "api-tts")):
            ids = [m for m, v in FRONT.MODELS.items() if v["task"] == task]
            aliases = sorted(k for k, v in FRONT.ALIASES.items() if v in ids)
            text = BLOCKS[bid][1]
            for i in ids:
                with self.subTest(endpoint=bid, id=i):
                    self.assertIn(i, text)
            for a in aliases:
                with self.subTest(endpoint=bid, alias=a):
                    self.assertIn(a, text, "an alias a config can paste and a page that does not mention")
            listed = {m.group(1) for m in re.finditer(r"^      ([a-z0-9\-., |]+)$", text, re.M)}
            self.assertTrue(listed, "no id row found -- the table moved and this check went blind")


class ItFitsThePane(unittest.TestCase):
    def test_no_line_exceeds_the_width_the_page_hard_wraps_at(self):
        for bid, (_caption, text) in BLOCKS.items():
            wide = [(len(line), line) for line in text.split("\n") if len(line) > WRAP]
            with self.subTest(endpoint=bid):
                self.assertEqual(wide, [], f"{bid} wraps inside itself: {wide[:2]}")

    def test_no_continuation_hangs_halfway_across_the_pane(self):
        """A row builder that puts its continuation indent at the length of a long prefix produces a wrapped
        description starting at column 47 -- legal, still inside 68, and unreadable. This is the check for that
        failure and not for width: _wrap already guarantees the width."""
        for bid, (_caption, text) in BLOCKS.items():
            deep = [(len(l) - len(l.lstrip()), l) for l in text.split("\n")
                    if len(l) - len(l.lstrip()) > 20]
            with self.subTest(endpoint=bid):
                self.assertEqual(deep, [], f"{bid} wraps a description past column 20: {deep[:2]}")

    def test_and_every_glyph_is_one_the_page_can_draw(self):
        extra = {0x2014, 0x201C, 0x201D, 0x2026, 0x2192, 0x2248}
        cps = {ord(c) for caption, text in BLOCKS.values() for c in caption + text}
        self.assertEqual([c for c in sorted(cps) if c > 0x00FF and c not in extra], [],
                         "the body font ships a Latin subset; tests/test_webui.py fails the build otherwise")


class ItIsWired(unittest.TestCase):
    def test_every_block_has_a_column_a_caption_and_a_copy_button(self):
        for bid in BLOCKS:
            with self.subTest(endpoint=bid):
                self.assertIn(f'id="{bid}"', ABOUT_HTML)
                self.assertIn(f'data-copy-target="{bid}"', ABOUT_HTML)
                self.assertIn(f'id="cap-{bid}"', ABOUT_HTML)
                self.assertIn(f'pcmd("{bid}")', ABOUT_JS, "a block the page never fills is an empty pane")

    def test_the_reference_sits_on_the_card_a_caller_already_visits(self):
        """It used to live two clicks into the perception card, which taught a reader that the audio half of "how
        do I call this" was in a different place from the chat half. It is on the Connect card now, and the check
        says so: a reference that drifts back is a decision quietly reversed."""
        connect, percept = card('id="connect-card"'), card('id="percept-card"')
        self.assertIn('id="api-ref"', connect, "the API reference is not on the Connect card any more")
        self.assertNotIn('id="api-ref"', percept, "and it is duplicated back into the perception card")
        self.assertRegex(ABOUT_HTML, r"Integrating from another service")
        self.assertIn("GET /v1/models", ABOUT_HTML)

    def test_the_perception_card_says_what_it_actually_answers(self):
        """The title claimed "two HTTP endpoints" while the front answers four routes -- and /v1/models is the one
        carrying accepted_ignored, the field a caller cannot read from a 200. A title is the only prose on a page
        that is guaranteed to be read, so it may not under-count."""
        head = card('id="percept-card"')[:1200] if 'id="percept-card"' in ABOUT_HTML else ""
        self.assertNotIn("two HTTP endpoints", head)
        self.assertIn("four routes", head)
        for route in ("/v1/models", "/health"):
            with self.subTest(route=route):
                self.assertIn(route, head)

    def test_it_hides_with_the_layer_it_describes(self):
        """A reference to a front that is not running is a document about nothing, and an empty pane behind a
        summary is worse than no summary -- the Connect card is always on screen, so nothing else hides it."""
        self.assertIn('col("api-ref"', ABOUT_JS)

    def test_the_address_markers_are_swept_before_anyone_pastes_a_template(self):
        for bid, (_caption, text) in BLOCKS.items():
            with self.subTest(endpoint=bid):
                self.assertIn("{{BASE}}", text)
                self.assertIn("psub(pcmd(", ABOUT_JS)

    def test_the_generator_does_not_type_an_id_the_front_does_not_have(self):
        """blocks() is the only source of these strings. If the generator ever hardcodes an id, the front can
        change its table and the page keeps printing the old one."""
        with open(os.path.join(ROOT, "serve", "lib", "percept-usage.py"), encoding="utf-8") as f:
            src = f.read()
        fn = src.split("def _api_asr", 1)[1]
        for literal in ("sensevoice", "firered", "matcha-zh"):
            with self.subTest(id=literal):
                self.assertNotIn('"' + literal + '"', fn.split("def _api_tts", 1)[0],
                                 "an id typed in the generator is an id that changes in one of two places")


if __name__ == "__main__":
    unittest.main(verbosity=2)