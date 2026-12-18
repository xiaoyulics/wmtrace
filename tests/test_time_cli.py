"""Smoke tests for the portable debugger CLI and optional real CPU runs."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from wmtrace.__main__ import main
from wmtrace.race import Policy
from wmtrace.time import SCHEMA, save_tape


class TimeCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "trace.time.json"
        self.child = self.root / "child.time.json"
        self.tape = {
            "schema": SCHEMA,
            "capacity": 2,
            "steps": [
                {
                    "id": 1,
                    "forced": False,
                    "policy": asdict(Policy(top_k=2)),
                    "rows": [[1, 4.0, 1, 0.0], [2, 3.0, 0, 0.0]],
                }
            ],
            "labels": {"1": "A", "2": "B"},
            "prompt": "prompt",
            "prompt_ids": [3],
            "text": "A",
            "seed": 2026,
            "gamma": 0.25,
            "key_mode": "public-hf-demo",
            "sampler": "lefthash-1/gumbel-v1",
            "info": {},
        }
        save_tape(self.tape, self.source)

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            self.assertEqual(main(list(map(str, args))), 0)
        return out.getvalue().strip()

    def fails(self, *args):
        with self.assertRaises(SystemExit) as raised:
            self.cli(*args)
        self.assertEqual(raised.exception.code, 2)

    @patch("wmtrace.time.TimeMachine")
    def test_verify(self, machine):
        report = json.loads(self.cli("verify", self.source))
        machine.assert_not_called()
        self.assertEqual(report["matched"], 1)
        machine.return_value.verify.return_value = {"model_frames": 1}
        self.assertIn(
            "model_frames", self.cli("verify", self.source, "--model", "--snapshot", self.root)
        )
        machine.assert_called_once_with(self.root)
        self.tape["steps"][0]["id"] = 2
        self.source.write_text(json.dumps(self.tape))
        self.fails("verify", self.source)

    @patch("wmtrace.time.TimeMachine")
    def test_record_and_atlas(self, machine):
        engine = machine.return_value
        engine.record.return_value = self.tape
        with patch("wmtrace.time.build_atlas", return_value=self.tape) as atlas:
            path = self.cli(
                "record", "--prompt", "hi", "--atlas", "--snapshot", self.root, "-o", self.child
            )
        self.assertEqual(path, str(self.child))
        machine.assert_called_once_with(self.root)
        engine.record.assert_called_once_with(
            "hi", seed=2026, steps=96, capacity=64, policy=Policy()
        )
        self.assertEqual(atlas.call_args.args, (engine, self.tape))
        self.assertEqual(json.loads(self.child.read_text()), self.tape)

    @patch("wmtrace.time.TimeMachine")
    def test_presets_and_overrides(self, machine):
        branch = machine.return_value.fork
        branch.return_value = self.tape
        args = ("fork", self.source, "--at", 0, "-o", self.child)
        for mode, bias, once, tid in [
            ("off", 0, False, None),
            ("pulse", 0, True, None),
            ("force", 2, True, 2),
            ("strong", 3.6, False, None),
        ]:
            self.cli(*args, "--mode", mode)
            kw = branch.call_args.kwargs
            self.assertEqual((kw["policy"].bias, kw["once"], kw["force"]), (bias, once, tid))
        self.cli(*args, "--temperature", 0.6, "--once", "--steps", 5)
        kw = branch.call_args.kwargs
        self.assertEqual(kw["policy"], Policy(temperature=0.6, top_k=2))
        self.assertEqual((kw["steps"], kw["once"]), (5, True))
        self.cli(*args, "--force", 2)
        self.assertEqual(branch.call_args.kwargs["force"], 2)

    @patch("wmtrace.time.TimeMachine")
    def test_bad_inputs_before_loading(self, machine):
        self.fails("fork", self.source, "--at", 2)
        self.fails("fork", self.source, "--at", 0, "--force", 5)
        self.fails("fork", self.source, "--at", 0, "--top-k", 3)
        self.fails("fork", self.source, "--at", 0, "-o", self.source)
        self.fails("record", "--capacity", 20)
        self.fails("record", "--temperature", 0)
        machine.assert_not_called()

    def test_debug_modes(self):
        studio = types.ModuleType("wmtrace.studio")
        studio.load_example = Mock(return_value=self.tape)
        studio.render_debugger = Mock(return_value="<html></html>")
        studio.serve = Mock()
        with patch.dict(sys.modules, {"wmtrace.studio": studio}):
            path = self.root / "out.html"
            self.cli("debug", "--lang", "zh", "-o", path)
            studio.render_debugger.assert_called_once_with(self.tape, lang="zh")
            self.assertEqual(path.read_text(), "<html></html>")
            self.cli(
                "debug",
                self.source,
                "--snapshot",
                self.root,
                "--live",
                "--open",
                "--port",
                9876,
                "-o",
                self.child,
            )
            studio.serve.assert_called_once_with(
                self.tape, lang="en", snapshot=self.root, port=9876, open_browser=True
            )
            self.assertFalse(self.child.exists())
            self.fails("debug", "--open")
            self.fails("debug", self.source, "-o", self.source)

    @unittest.skipUnless(
        os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for real CLI roundtrip"
    )
    def test_real_model_cli_roundtrip(self):
        local = ("--snapshot", os.environ["WMTRACE_SNAPSHOT"])
        self.cli(
            "record",
            *local,
            "--prompt",
            "Give a one-line weather forecast.",
            "--steps",
            4,
            "-o",
            self.source,
        )
        self.cli(
            "fork",
            self.source,
            *local,
            "--at",
            0,
            "--mode",
            "force",
            "--steps",
            3,
            "-o",
            self.child,
        )
        child = json.loads(self.child.read_text())
        parent = json.loads(self.source.read_text())
        self.assertNotEqual(child["steps"][0]["id"], parent["steps"][0]["id"])
        report = json.loads(self.cli("verify", self.child, "--model", *local))
        self.assertEqual(report["model_frames"], len(child["steps"]))
        self.assertEqual(report["forced"], 1)
