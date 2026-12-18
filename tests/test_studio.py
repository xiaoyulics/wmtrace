"""Portable HTML comparisons, number round trips and local API boundaries."""

import copy
import io
import json
import re
import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

from wmtrace.race import Policy
from wmtrace.studio import _server, load_example, render_debugger
from wmtrace.time import TimeMachine, fingerprint, inspect_step, replay


def payload(html):
    raw = re.search(r'<script\b[^>]*\bid="payload"[^>]*>(.*?)</script>', html, re.S)
    return json.loads(raw.group(1))


def js_numbers(tape):
    # JSON.stringify prints integral doubles, including -0, as integers here.
    def parse(num):
        x = float(num)
        return int(x) if x.is_integer() else x

    return json.loads(json.dumps(tape), parse_float=parse)


class StudioTests(unittest.TestCase):
    def setUp(self):
        engine = Mock(info={"model": "fixture"}, eos_ids=set())
        engine.encode.return_value = [2]
        engine.decode.side_effect = lambda ids: "".join(str(i) for i in ids)
        engine.piece.side_effect = str
        self.machine = TimeMachine(engine=engine)
        self.machine._frame = Mock(
            side_effect=lambda *_: dict(
                rows=[[1, 1.0, 1, -0.0], [2, 2.0, 0, 0.0], [3, -1.0, 0, 0.0]],
                raw_entropy=1.0,
                raw_green=0.25,
                raw_logz=2.5,
            )
        )
        self.policy = Policy(temperature=1.0, top_k=2, top_p=1.0)
        self.parent = self.machine.record("test", steps=4, policy=self.policy, capacity=2)
        self.child = self.machine.fork(self.parent, 1, once=True)

    def test_js_number_roundtrip(self):
        for tape in (self.parent, self.child, load_example()):
            self.assertEqual(fingerprint(tape), fingerprint(js_numbers(tape)))
        html = render_debugger(js_numbers(self.parent), comparison=js_numbers(self.child))
        data = payload(html)
        self.assertEqual(data["pair"]["tape"]["fork"]["parent"], data["report"]["sha256"])
        self.assertEqual(data["pair"]["tape"]["text"], "1211")
        self.assertIsNone(data["auth"])
        self.assertEqual(data["lang"], "en")
        self.assertIn("connect-src 'none'", html)

    def test_invalid_lineage_even_when_sampler_replays(self):
        for key, value in [
            ("at", True),
            ("at", -1),
            ("parent", "other"),
            ("force", 2),
            ("once", False),
        ]:
            child = copy.deepcopy(self.child)
            child["fork"][key] = value
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, "direct child"),
            ):
                render_debugger(self.parent, comparison=child)
        for i in (0, 1):
            child = copy.deepcopy(self.child)
            child["steps"][i]["raw_green"] += 0.01
            with self.assertRaisesRegex(ValueError, "direct child"):
                render_debugger(self.parent, comparison=child)
        with self.assertRaisesRegex(ValueError, "direct child"):
            render_debugger(self.parent, comparison=self.parent)

    def test_clamp_and_schedule_beyond_parent(self):
        branch = self.machine.fork(self.parent, 3, steps=3, force=3, once=True)
        self.assertIsNone(inspect_step(branch, 3)["switch_probability"])
        self.assertEqual(branch["text"], "111311")
        self.assertEqual(
            payload(render_debugger(self.parent, comparison=branch))["pair"]["tape"], branch
        )
        branch["fork"]["force"] = 1
        with self.assertRaisesRegex(ValueError, "direct child"):
            render_debugger(self.parent, comparison=branch)

    def test_reject_tampered_parent(self):
        invalid = copy.deepcopy(self.parent)
        invalid["steps"][0]["id"] = 2
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            self.machine.fork(invalid, 2)
        invalid = copy.deepcopy(self.parent)
        invalid["steps"][0]["rows"].append([4, -2.0, 0, 0.0])
        with self.assertRaisesRegex(ValueError, "capacity"):
            replay(invalid)

    def test_html_escapes_prompt_and_labels(self):
        text = "</script><script>alert('雪')</script>"
        self.parent["prompt"] = text
        self.parent["labels"]["1"] = text
        html = render_debugger(self.parent)
        self.assertNotIn(text, html)
        self.assertEqual(payload(html)["tape"]["prompt"], text)
        self.assertEqual(payload(html)["tape"]["labels"]["1"], text)
        with self.assertRaises(ValueError):
            render_debugger(self.parent, lang="unknown")

    def test_local_api_and_offline_export_without_sockets(self):
        with patch("wmtrace.studio.ThreadingHTTPServer") as factory:
            _server(self.parent, machine=self.machine)
        address, handler = factory.call_args.args
        host = "%s:%d" % address

        def request(data=None, **overrides):
            body = json.dumps(data) if data else ""
            headers = {
                "Host": host,
                "Origin": "http://" + host,
                "Content-Type": "application/json",
                "Content-Length": len(body),
                **overrides,
            }
            route = "POST /api" if data else "GET /"
            lines = [route + " HTTP/1.0", *(f"{k}: {v}" for k, v in headers.items()), "", body]
            socket = Mock()
            socket.makefile.return_value = io.BytesIO("\r\n".join(lines).encode())
            output = io.BytesIO()
            socket.sendall.side_effect = output.write
            handler(socket, address, Mock(server_port=address[1]))
            head, reply = output.getvalue().split(b"\r\n\r\n", 1)
            return int(head.split()[1]), reply.decode()

        self.assertEqual(request(Host="other.example")[0], 404)
        nonce = payload(request()[1])["auth"]
        headers = {"X-Wmtrace": nonce}
        fork = dict(action="fork", parent="root", at=1, policy=asdict(self.policy), steps=2)
        self.assertEqual(request(fork)[0], 403)
        self.assertEqual(request(fork, Origin="https://other.example", **headers)[0], 403)
        self.assertEqual(request(fork, **{"Content-Type": "text/plain"}, **headers)[0], 403)
        status, result = request(fork, **headers)
        self.assertEqual(status, 200)
        export = dict(action="export", lang="en", parent="root", child=json.loads(result)["id"])
        status, result = request(export, **headers)
        self.assertEqual(status, 200)
        html = json.loads(result)["html"]
        self.assertNotIn(nonce, html)
        self.assertIsNone(payload(html)["auth"])
        self.assertIn("connect-src 'none'", html)
