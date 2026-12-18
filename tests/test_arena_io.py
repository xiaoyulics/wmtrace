"""CLI and portable HTML coverage; no model or outbound connections required."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import Arena, render_arena, load_arena
from wmtrace.__main__ import main
from wmtrace.arena_web import _page
from wmtrace.algorithms import builtins


class ArenaIO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load_arena()
        # Keep just one prefill. Every lane has the same prompt.
        cls.data = dict(cls.original, steps=1, models=[])
        for m in cls.original["models"]:
            paths = [
                dict(p, ids=p["ids"][:1], frames=[0], text=m["labels"][str(p["ids"][0])])
                for p in m["paths"]
            ]
            cls.data["models"].append(
                dict(m, frames=m["frames"][:1], noise_sha256=m["noise_sha256"][:1], paths=paths)
            )

    def invoke(self, *args):
        stdout = io.StringIO()
        with redirect_stderr(io.StringIO()), redirect_stdout(stdout):
            self.assertEqual(main(list(map(str, args))), 0)
        return stdout.getvalue()

    def test_html(self):
        phrase = "</script><img src=x>\n__STYLE__"
        report = dict(self.data, prompt=phrase)
        html = render_arena(report)
        self.assertNotIn("</script><img", html)
        self.assertIn("connect-src 'none'", html)

        def payload(html):
            return json.loads(
                re.search(r'<script[^>]*id="payload"[^>]*>(.*?)</script>', html, re.S).group(1)
            )

        self.assertEqual(payload(html)["report"]["prompt"], phrase)
        self.assertIsNone(payload(html)["auth"])
        live = _page(report, Arena(), "nonce")
        self.assertIn("connect-src 'self'", live)
        self.assertEqual(payload(live)["auth"], "nonce")
        self.assertEqual(
            [a["id"] for a in payload(live)["catalog"]["algorithms"]], list(builtins())
        )

    def test_commands_and_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run.json"
            html = Path(tmp) / "page.html"
            source = Path(tmp) / "extra.py"
            source.write_text("def shift(step, logits):\n    return logits + 1\n")
            with patch.object(Arena, "compare", autospec=True, return_value=self.data) as compare:
                self.invoke(
                    "compare",
                    "--model",
                    "lab=" + tmp,
                    "--plugin",
                    f"extra={source}:shift",
                    "--prompt",
                    "same text",
                    "--algorithms",
                    "plain",
                    "extra",
                    "-o",
                    out,
                    "--html",
                    html,
                )
                lab = compare.call_args.args[0]
                self.assertEqual(list(lab.models), ["lab"])
                self.assertEqual(lab.algorithms["extra"](None, 2), 3)
                self.assertEqual(compare.call_args.kwargs["algorithms"], ["plain", "extra"])
            self.assertEqual(load_arena(out), self.data)
            self.assertEqual(json.loads(self.invoke("verify-arena", out))["checks"]["tokens"], 10)
            self.invoke("arena", out, "-o", html)
            self.assertEqual(html.read_text(), render_arena(self.data))
            with self.assertRaises(SystemExit):
                self.invoke("arena", out, "-o", out)
            with self.assertRaises(SystemExit):
                self.invoke("arena", out, "--plugin", "bad=none:abc")
            with self.assertRaises(SystemExit):
                self.invoke("compare", "--model", "lab=" + tmp, "--model", "lab=" + tmp)

    def test_reference_step(self):
        from wmtrace import inspect_arena

        free = inspect_arena(self.original, 11, model="smol-360m")
        fixed = inspect_arena(self.original, 11, model="smol-360m", prefix="plain")
        self.assertEqual(
            [v["token"].strip() for v in free.values()], ["of", "star", "space", "us", "astronomer"]
        )
        self.assertEqual({v["token"].strip() for v in fixed.values()}, {"of"})
        self.assertEqual(len({v["frame"] for v in fixed.values()}), 1)
