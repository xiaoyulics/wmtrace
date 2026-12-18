"""CLI boundaries and optional end-to-end replay of the bundled intervention."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import Arena, inspect_step, load_arena, load_example, save_tape
from wmtrace.__main__ import main


class PulseCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "run.pulse.json"
        self.html = self.root / "report.html"

    def invoke(self, *args):
        stdout = io.StringIO()
        self.stderr = io.StringIO()
        with redirect_stderr(self.stderr), redirect_stdout(stdout):
            self.assertEqual(main(list(map(str, args))), 0)
        return stdout.getvalue().strip()

    def fails(self, *args, message=None):
        with self.assertRaises(SystemExit) as error:
            self.invoke(*args)
        self.assertEqual(error.exception.code, 2)
        if message:
            self.assertIn(message, self.stderr.getvalue())

    @patch("wmtrace.pulse.save_pulse")
    @patch.object(Arena, "intervene", autospec=True)
    def test_defaults_and_plugin(self, run, save):
        self.assertEqual(self.invoke("pulse", "-o", self.output), str(self.output))
        save.assert_called_once_with(run.return_value, self.output)
        self.assertEqual(run.call_args.args[1]["schema"], "wmtrace.arena/1")
        self.assertEqual(
            run.call_args.kwargs,
            dict(model="smol-135m", source="kgw", target="plain", at=11, horizon=32),
        )
        plugin = self.root / "extra.py"
        plugin.write_text("def mark(step, logits):\n    return logits + 1\n")
        self.invoke(
            "pulse",
            "--model",
            f"smol-360m={self.root}",
            "--plugin",
            f"custom={plugin}:mark",
            "--source",
            "gamma",
            "--target",
            "custom",
            "--at",
            0,
            "--horizon",
            4,
            "-o",
            self.output,
        )
        lab = run.call_args.args[0]
        self.assertEqual(list(lab.models), ["smol-360m"])
        self.assertEqual(lab.algorithms["custom"](None, 3), 4)
        self.assertEqual(
            run.call_args.kwargs,
            dict(model="smol-360m", source="gamma", target="custom", at=0, horizon=4),
        )

    @patch("wmtrace.pulse.save_pulse")
    @patch.object(Arena, "intervene", autospec=True)
    def test_time_source_follows_bias(self, run, save):
        tape = load_example()
        step = tape["steps"][0]
        step["id"] = inspect_step(tape, 0)["alternative"]["winner"]
        step["policy"]["bias"] = 0.0
        tape["steps"] = [step]
        tape.pop("atlas", None)
        tape["text"] = tape["labels"][str(step["id"])]
        source = self.root / "base.time.json"
        save_tape(tape, source)
        args = ("pulse", source, "--at", 0, "-o", self.output)
        self.invoke(*args)
        self.assertEqual(run.call_args.args[1]["schema"], "wmtrace.time/1")
        self.assertEqual(run.call_args.kwargs["source"], "plain")
        self.assertEqual(run.call_args.kwargs["target"], "kgw")
        self.fails(*args, "--source", "kgw")
        self.fails(*args, "--at", 1)
        save.assert_called_once()

    def test_verify_one_recorded_pair_without_weights(self):
        # Both first draws already exist on the same KGW prefix in Arena.
        parent = load_arena()
        model = parent["models"][0]
        names = [d["id"] for d in parent["algorithms"]]
        a, b = names.index("kgw"), names.index("plain")
        path = model["paths"][a]
        choices = model["frames"][path["frames"][11]]["decisions"]
        setup = dict(
            model=model["id"], seed=parent["seed"], source="kgw", target="plain", at=11, horizon=1
        )
        frame = dict(
            index=11,
            sampling=parent["sampling"],
            a=dict(choices[a], algorithm="kgw"),
            b=dict(choices[b], algorithm="plain"),
        )
        labels = model["labels"]
        report = dict(
            **setup,
            schema="wmtrace.pulse/1",
            parent_schema=parent["schema"],
            info=model["info"],
            coupling=parent["coupling"],
            key_mode=parent["key_mode"],
            prompt=parent["prompt"],
            prompt_ids=model["prompt_ids"],
            prefix_ids=path["ids"][:11],
            algorithms=[parent["algorithms"][i] for i in (a, b)],
            noise_sha256=[model["noise_sha256"][11]],
            steps=[frame],
            labels=labels,
            prefix_text="".join(labels[str(t)] for t in path["ids"][:11]),
            a_text=labels[str(choices[a]["id"])],
            b_text=labels[str(choices[b]["id"])],
        )
        self.output.write_text(json.dumps(report))
        result = json.loads(self.invoke("verify-pulse", self.output))
        self.assertEqual(result["setup"], setup)
        self.assertEqual(result["checks"]["decisions"], 2)
        self.assertFalse(result["checks"]["noise_regenerated"])
        self.assertEqual(result["summary"]["last_change"], 0)
        self.assertAlmostEqual(result["summary"]["tv"][0], 0.544022, places=6)

    @patch.object(Arena, "intervene", autospec=True)
    def test_bad_inputs_and_path_collisions(self, run):
        source = self.root / "original.json"
        source.write_text("{}")
        collision = "choose distinct paths"
        self.fails("pulse", source, "-o", source, message=collision)
        self.fails("pulse", source, "-o", self.output, "--html", source, message=collision)
        self.fails("pulse", "--html", self.output, "-o", self.output, message=collision)
        self.fails("verify-pulse", source, "--html", source, message=collision)
        self.fails("pulse", "--at", -1)
        self.fails("pulse", "--horizon", 0)
        self.fails("pulse", "--model", "a=x", "--model", "b=y")
        self.fails("pulse", "--template", "raw")
        self.fails("pulse", source, "-o", self.output)
        self.fails("verify-pulse", source)
        run.assert_not_called()
        self.assertEqual(source.read_text(), "{}")
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for real pulse")
    def test_real_roundtrip(self):
        self.invoke(
            "pulse",
            "--snapshot",
            os.environ["WMTRACE_SNAPSHOT"],
            "-o",
            self.output,
            "--html",
            self.html,
        )
        report = json.loads(self.output.read_text())
        changed = [s["a"]["id"] != s["b"]["id"] for s in report["steps"]]
        self.assertEqual(changed, [True] * 2 + [False] * 13 + [True] * 17)
        html = self.html.read_text(encoding="utf-8")
        self.assertIn("connect-src 'none'", html)
        replay = self.root / "replay.html"
        result = json.loads(self.invoke("verify-pulse", self.output, "--noise", "--html", replay))
        self.assertTrue(result["checks"]["noise_regenerated"])
        self.assertEqual(result["summary"]["changed"], 19)
        self.assertEqual(result["summary"]["last_change"], 31)
        self.assertEqual(replay.read_text(encoding="utf-8"), html)
        report["steps"][0]["a"]["id"] = report["steps"][0]["b"]["id"]
        self.output.write_text(json.dumps(report))
        self.fails("verify-pulse", self.output)
