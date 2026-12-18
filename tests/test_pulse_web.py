"""The one-step service only accepts a parent handle and bounded settings."""

import gzip
import json
import re
import unittest
from unittest.mock import Mock

from wmtrace import load_arena, load_example, render_pulse
from wmtrace.pulse_web import ROOT, _banks, run_request


class PulseWeb(unittest.TestCase):
    def test_bound_demo(self):
        arena = load_arena()
        self.assertEqual(len(_banks(arena, None)), 4)
        self.assertFalse(_banks(dict(arena, seed=9), None))
        tape = load_example()
        self.assertEqual(len(_banks(tape, None)), 1)
        self.assertFalse(_banks(dict(tape, seed=9), None))

    def test_handle_only(self):
        lab = Mock()
        base = object()
        body = dict(
            action="pulse",
            parent="root",
            source="kgw",
            target="plain",
            model="smol-135m",
            at=0,
            horizon=32,
        )
        for extra in [
            dict(horizon=0),
            dict(horizon=129),
            dict(at=-1),
            dict(at=True),
            dict(model=[]),
            dict(plugin="custom.py"),
            dict(prompt_ids=[42]),
        ]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run_request(lab, base, dict(body, **extra))
        with self.assertRaises(ValueError):
            run_request(lab, None, body)
        lab.intervene.assert_not_called()
        run_request(lab, base, body)
        lab.intervene.assert_called_once_with(
            base, source="kgw", target="plain", model="smol-135m", at=0, horizon=32
        )

    def test_escaped_recording(self):
        with gzip.open(ROOT / "smol-135m-kgw.json.gz", "rt") as handle:
            d = json.load(handle)
        keys = "model info source prompt_ids seed coupling key_mode labels".split()
        text = "</script><img src=x> \u96ea"
        report = dict(
            {k: d[k] for k in keys},
            schema="wmtrace.pulse/1",
            parent_schema="wmtrace.arena/1",
            prompt=text,
            prefix_ids=[],
            target="plain",
            horizon=1,
            at=0,
            algorithms=[d["algorithms"][1], d["algorithms"][0]],
            noise_sha256=d["noise"][:1],
            steps=[
                dict(index=0, a=d["base"][0], b=d["starts"]["plain"][0], sampling=d["sampling"])
            ],
        )
        html = render_pulse(report)
        self.assertNotIn(text, html)
        self.assertIn("connect-src 'none'", html)
        packet = json.loads(
            re.search(
                r'<script id="pulse-data" type="application/json">(.*?)</script>', html, re.S
            ).group(1)
        )
        self.assertFalse(packet["banks"])
        self.assertIsNone(packet["catalog"])
        self.assertEqual(packet["recording"]["prompt"], text)
