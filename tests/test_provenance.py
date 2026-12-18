"""Public evidence must replay without weights, private keys or a Go runtime."""

import base64
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from wmtrace import StudyReader, load_provenance, render_provenance
from wmtrace.__main__ import main
from wmtrace.poseidon import permute, _PARAMETERS
from wmtrace.protocol_cli import query
from wmtrace.provenance import summary

BINARY = os.environ.get("WMTRACE_WMPROVE")


class Provenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = load_provenance(binary=BINARY)

    def test_native_known_answers(self):
        for t in (3, 4):
            ref = _PARAMETERS[str(t)]
            self.assertEqual(permute(*range(1, t + 1)), tuple(map(int, ref["test"])))

    def test_all_arms_replay(self):
        info = summary(self.panel)
        self.assertEqual(len(info["models"]), 2)
        for model in info["models"]:
            self.assertEqual(model["tasks"], 24)
            self.assertEqual(model["trace"]["dual"]["tally_n"], 120)
            for case in ("dual", "tally", "rewrite"):
                self.assertEqual(model["trace"][case]["tally_p"], 2**-120)
            self.assertEqual(model["ownership"]["clean"]["owner"], 63)
            self.assertEqual(model["alarms"]["clean"], 0)
            self.assertEqual(model["alarms"]["status_only"], 0)
            self.assertGreater(model["alarms"]["edited"], 0)
            self.assertTrue(model["paired"]["tally"]["invariant"])

    def test_recorded_disputes(self):
        self.assertEqual(self.panel["proof_check"], "local" if BINARY else "recorded")
        hashes = set()
        for model in self.panel["models"]:
            for row in model["zk"]:
                self.assertEqual(len(row["tokens"]), 65)
                self.assertEqual(len(base64.b64decode(row["proof"], validate=True)), 128)
                self.assertTrue(row["verified"])
                self.assertFalse(set(row) & {"sk", "blind", "scores", "slot", "nonce", "vrf"})
                hashes.add(row["digest"])
        self.assertEqual(len(hashes), 16)

    def test_agent_and_detail(self):
        reader = StudyReader()
        proof = reader.call("provenance", dict(model=1, lab="zk", case="plain", task=1))
        self.assertEqual(proof["proof_check"], "recorded")
        self.assertEqual(proof["bundle"]["bytes"], 128)
        self.assertIn("case=plain", proof["replay"])
        with self.assertRaises(ValueError):
            reader.call("provenance", dict(binary="/some/path"))
        for bad in (dict(lab="zk", task=4), dict(lab="traj", case="dual"), dict(model=0)):
            with self.assertRaises(ValueError):
                query(report=self.panel, **bad)
        control = query(report=self.panel, lab="trace", case="plain", key_index=64)
        self.assertTrue(control["pooled"]["reject"])
        self.assertEqual(self.panel["models"][0]["trace"]["controls"]["hits"], 7)
        self.assertEqual(self.panel["models"][1]["trace"]["controls"]["hits"], 6)
        trace = query(report=self.panel, lab="trace", case="rewrite")
        self.assertEqual(len(trace["rows"]), 7)
        self.assertNotEqual(trace["source"]["groups"][3]["action"], trace["rows"][3]["action"])
        agent = query(report=self.panel, lab="traj", case="edited")
        self.assertIn("return x + 999", [e["target"] for e in agent["events"]])

    def test_local_stdin_and_safe_html(self):
        raw = '{"sk":"13","tokens":[7,45,60,75,95,102,127]}'
        buf = StringIO()
        with redirect_stdout(buf), patch("sys.stdin", StringIO(raw)):
            self.assertEqual(main(["protocol", "zk-bind"]), 0)
        self.assertEqual(json.loads(buf.getvalue()), {"verdict": 1})
        html = render_provenance(dict(payload="</script><script>alert(0)"))
        self.assertNotIn("__PROVENANCE_JSON__", html)
        self.assertNotIn("<script>alert(0)", html)
        self.assertIn("\\u003c/script>", html)
