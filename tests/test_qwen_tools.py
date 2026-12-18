"""Offline end-to-end checks for the researcher's and the agent's Qwen tools."""

import argparse
import csv
import gzip
from contextlib import redirect_stdout
from itertools import islice
import io
import json
from pathlib import Path
import tempfile
import unittest

from wmtrace import QwenReader, StudyReader, qwen, qwen_tools, render_qwen
from wmtrace.qwen_web import _pack


class QwenTools(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "panel.jsonl"
        with gzip.open(qwen.bundled_paths()[0], "rb") as stream:
            self.path.write_bytes(b"".join(islice(stream, 4)))
        self.reader = QwenReader([self.path])
        self.host = StudyReader()
        self.host._qwen = self.reader
        self.call = self.host.call

    def test_agent_schema_pin_and_text_boundary(self):
        tools = {d["name"] for d in self.host.tools()}
        self.assertTrue({d["name"] for d in qwen_tools.definitions()} <= tools)
        processors = self.call("methods", {})["processors"]
        self.assertEqual({r["id"] for r in processors}, {"plain", *qwen.ARMS})
        meta = self.call("qwen_overview", {})
        self.assertFalse(meta["bundled"])
        self.assertEqual(meta["pairs"], 28)
        case = "qwen-0-0-4-gamma"
        args = dict(id=case, lag=12, panel_id=meta["panel_id"], include_race=True)
        item = self.call("qwen_trace", args)
        self.assertNotIn("prompt", item)
        self.assertNotIn("label", json.dumps(item))
        self.assertTrue(item["different"])
        self.assertEqual(item["a"]["id"], item["a"]["ids"][12])
        full = self.call("qwen_trace", dict(args, include_text=True))
        self.assertEqual(full["b"]["label"], " I")
        self.assertEqual(full["race"]["b"], self.reader.data["races"][case]["b"])
        for fields in (dict(lag=48), dict(panel_id="stale"), dict(path="other"), dict(lag=True)):
            with self.assertRaises(ValueError):
                self.call("qwen_trace", dict(args, **fields))
        # This fast single-case path works without materializing a full analysis.
        real = StudyReader().call("qwen_trace", dict(id="qwen-0-1-47-gamma", lag=11))
        self.assertEqual(real["first_reappearance"], 11)
        self.assertTrue(real["different"])

    def test_host_selection_and_changed_input(self):
        host = StudyReader(qwen_paths=[self.path])
        result = host.call("qwen_overview", {})
        self.assertFalse(result["bundled"])
        pin = result["panel_id"]
        self.assertNotEqual(pin, QwenReader().panel_id)
        html = render_qwen(self.reader.data)
        self.assertIn(pin, html)
        self.assertIn("--qwen-input", html)
        self.path.write_bytes(self.path.read_bytes().replace(b"bakery", b"coffee"))
        args = dict(id="qwen-0-0-1-kgw", panel_id=pin)
        with self.assertRaisesRegex(ValueError, "panel_id"):
            host.call("qwen_trace", args)
        with self.assertRaisesRegex(ValueError, "panel_id"):
            host.call("qwen_overview", {})
        with self.assertRaisesRegex(ValueError, "panel_id"):
            StudyReader().call("qwen_trace", args)

    def test_find_point_and_limits(self):
        args = dict(model=0, target="gamma")
        first = self.call("qwen_point", dict(args, lag=0, limit=1))
        self.assertEqual(first["contributors"]["total"], 4)
        self.assertEqual(first["contributors"]["next_offset"], 1)
        for event in ("shared", "unchanged", "changed", "resplit"):
            matches = self.call("qwen_find", dict(model=0, event=event))
            self.assertGreater(matches["total"], 0)
            for r in matches["items"]:
                item = self.call("qwen_trace", dict(id=r["id"], lag=r["lag"]))
                self.assertEqual(item["different"], event != "unchanged")
                if event == "shared":
                    self.assertCountEqual(r["shared_with"], item["same_path"])
        limit = self.call("qwen_power", dict(model=0, prompt_index=0))
        for k, averages in self.call("qwen_power", dict(model=0))["arms"].items():
            self.assertEqual(dict(averages, alpha=limit["alpha"]), limit["arms"][k])
        self.assertEqual(limit["chance"], 1 / 7)
        for e in (dict(model=1), dict(target="missing"), dict(seed=0), dict(prompt_index=1)):
            with self.assertRaises(ValueError):
                self.call("qwen_find", e)

    def test_direct_matched_comparison(self):
        args = dict(model=0, target="gamma", reference="kgw", lag=12)
        result = self.call("qwen_compare", dict(args, filter="all_different"))
        self.assertEqual(sum(result["patterns"].values()), 4)
        self.assertEqual(result["contributors"]["total"], result["patterns"]["all_different"])
        self.assertIn("qwen-0-0-4-gamma", [r["id"] for r in result["contributors"]["items"]])
        reverse = self.call("qwen_compare", dict(args, target="kgw", reference="gamma"))
        for field in ("lo", "hi", "n", "changed", "first_changed", "mismatch_given_first_split"):
            self.assertEqual(result[field], reverse[field])
        self.assertEqual(result["patterns"]["target_only"], reverse["patterns"]["reference_only"])
        with self.assertRaises(ValueError):
            self.call("qwen_compare", dict(args, reference="gamma"))
        v = next(v for v in self.reader.data["views"] if v["id"] == "qwen-0-0-4-gamma")
        v["a_ids"] = v["a_ids"][:12]
        censored = self.call("qwen_compare", args)
        self.assertEqual(censored["n"], 4)
        self.assertEqual(censored["patterns"]["plain_ended_different"], 1)

    def test_page_and_exports(self):
        obj = self.reader.data
        case = "qwen-0-0-4-gamma"
        payload = _pack(obj)
        model = payload["report"]["models"][0]
        self.assertNotIn("ids", model["arms"]["kgw"]["curve"][0])
        self.assertEqual(len(payload["tables"][0][2][0][2]), 4)
        obj["report"]["prompts"][0] = "</script><i>untrusted"
        self.assertNotIn("</script><i>", render_qwen(obj, case_id=case, lag=12))
        with self.assertRaises(ValueError):
            render_qwen(obj, case_id=case, lag=48)
        parser = argparse.ArgumentParser()
        qwen_tools.add_commands(parser.add_subparsers(dest="command"))
        command = ["qwen", "--input", str(self.path), "--case", case, "--lag", "12", "--verify"]
        for arg, name in (
            ("html", "q.html"),
            ("csv", "q.csv"),
            ("evidence", "e.json"),
            ("limits", "l.json"),
        ):
            command.extend(["--" + arg, str(self.root / name)])
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(qwen_tools.run_command(parser.parse_args(command)), 0)
        self.assertEqual(json.loads(stdout.getvalue())["verification"]["rows"], 4)
        with (self.root / "q.csv").open() as stream:
            curve = list(csv.DictReader(stream))
        self.assertEqual(len(curve), 48 * 7)
        self.assertEqual(json.loads((self.root / "e.json").read_text())["id"], case)
        self.assertEqual(json.loads((self.root / "l.json").read_text())["alpha"], 0.01)
        html = (self.root / "q.html").read_text()
        self.assertIn("case=" + case + "&lag=12", html)
        self.assertNotIn("__WMTRACE_QWEN__", html)
        with self.assertRaisesRegex(ValueError, "distinct output"):
            qwen_tools.run_command(parser.parse_args(command + ["--html", str(self.path)]))
