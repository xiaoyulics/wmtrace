"""Query the shipped evidence as an external analyst, without model access."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wmtrace import StudyReader
from wmtrace.agent import exchange


class AgentProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = StudyReader()
        cls.call = cls.session.call

    def test_default_permissions(self):
        tools = {t["name"] for t in self.session.tools()}
        self.assertTrue(
            {"atlas", "point", "search", "trial", "witness", "influence", "integrated", "transport"}
            <= tools
        )
        self.assertFalse({"export", "run", "expand", "atlas_report", "brief"} & tools)
        for op in ["run", "export", "expand", "atlas_report"]:
            with self.assertRaisesRegex(ValueError, "disabled"):
                self.call(op, {})

    def test_invalid_json_requests_do_not_end_session(self):
        for raw in [
            "{",
            "null",
            '{"tool":5}',
            '{"id":7,"tool":"trial","arguments":{"lag":1,"trial":false}}',
        ]:
            self.assertIn("error", exchange(self.session, raw))
        data = exchange(
            self.session, '{"id":"next","tool":"trial","arguments":{"trial":106,"lag":12}}'
        )
        self.assertEqual(data["id"], "next")
        self.assertEqual(data["result"]["browser_token"], 16)

    def test_pins_and_strict_schema(self):
        for kwargs in [
            dict(study_id="stale"),
            dict(lag=24),
            dict(pair=[1]),
            dict(pair=[1, 2, 3]),
            dict(paths_id="stale"),
            dict(trial=-1),
            dict(trial=768),
            dict(file="/tmp/demo"),
        ]:
            with self.assertRaises(ValueError):
                self.call("atlas", {"trial": 106, **kwargs})

    def test_evidence_point_to_trace(self):
        query = dict(target="gamma", lag=12, limit=2)
        point = self.call("point", query)
        self.assertEqual(point["n"], 185)
        self.assertAlmostEqual(point["estimate"], 46 / 185)
        self.assertEqual(point["contributors"]["next_offset"], 2)
        later = self.call("point", dict(query, offset=2, study_id=point["study_id"]))
        self.assertNotEqual(point["contributors"]["items"], later["contributors"]["items"])
        search = self.call("search", dict(target="gamma", event="resplit", lag=12, min_gap=11))
        self.assertIn(106, [r["trial"] for r in search["items"]])
        t = self.call("trial", dict(trial=106, lag=12, top=2))
        self.assertEqual(len(t["a"]["candidates"]), 2)
        self.assertNotIn("piece", t["a"])
        self.assertNotIn("untrusted_prompt_excerpt", t)
        v = self.call("trial", dict(trial=106, lag=12, include_text=True))
        self.assertEqual([v[k]["piece"].strip() for k in "ab"], ["pastries", "roasting"])

    def test_panel_support_and_pin(self):
        q = dict(target="gamma", reference="kgw", lag=12, seed=3986463, cluster="prompt")
        r = self.call("integrated", q)
        self.assertEqual(r["n"], 12)
        self.assertEqual(r["status"], "few_clusters")
        self.assertAlmostEqual(r["estimate"], 0.0176, places=4)
        self.call("integrated", dict(q, paths_id=r["paths_id"]))
        with self.assertRaisesRegex(ValueError, "paths_id"):
            self.call("integrated", dict(q, paths_id="wrong"))

    def test_window_order_and_bounds(self):
        for i, observed, expected in [(32, 0, 12.262092024432013), (35, 24, 10.034309962374733)]:
            r = self.call("atlas", dict(trial=i))
            self.assertEqual(r["missing_paths"], 0)
            self.assertEqual(r["max_forward_steps"], 0)
            self.assertEqual(r["summary"]["observed_changes"], observed)
            self.assertAlmostEqual(r["summary"]["expected_changes"], expected)
            b = self.call("transport", dict(trial=i, certificates=True, paths_id=r["paths_id"]))
            self.assertTrue(b["low"] <= expected <= b["high"])
            self.assertIn("min_certificate", b)
            for endpoint, mode in [("low", "minimum"), ("high", "maximum")]:
                x = self.call("atlas", dict(trial=i, mode=mode))
                self.assertAlmostEqual(x["summary"]["expected_changes"], b[endpoint])

    def test_text_opt_in_and_slices(self):
        query = dict(trial=106, lag=12, pair=[13685, 5634])
        row = self.call("atlas", query)["pairs"]["items"][0]
        self.assertEqual(row["changes"], 24)
        self.assertFalse(row["observed_ids"])
        self.assertEqual(row["lag_ids"], [ids[0] for ids in row["ids"]])
        self.assertNotIn("untrusted_pieces", row)
        pretty = self.call("atlas", dict(query, include_text=True))["pairs"]["items"][0]
        self.assertEqual(len(pretty["untrusted_pieces"][1]), 12)

    def test_budget_is_computed_without_inference(self):
        plan = dict(
            models=["model"],
            prompts=["p"],
            seeds=[0, 2],
            positions=[0, 1],
            horizon=3,
            targets=["x"],
            source="z",
            sampling=dict(top_p=0.85, top_k=5, temperature=0.7),
        )
        preflight = self.call("preflight", dict(plan=plan))
        self.assertFalse(preflight["runnable"])
        self.assertEqual(preflight["max_forward_steps"], 16)
        self.assertEqual(preflight["forks"], 4)
        self.assertNotIn("prompts", json.dumps(preflight))

    def test_artifact_collision(self):
        with TemporaryDirectory() as dest:
            reader = StudyReader(output_dir=dest)
            reader._store("test.txt", b"ok")
            with self.assertRaises(ValueError):
                reader._store("test.txt", b"conflict")
            self.assertEqual((Path(dest) / "test.txt").read_bytes(), b"ok")
