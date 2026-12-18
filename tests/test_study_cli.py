"""Study CLI contracts, including an offline route from one CSV row to its fork."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import load_arena, load_pulse
from wmtrace.__main__ import main


def one_cell():
    """Take a one-position slice of a real Arena run without loading torch."""
    parent = load_arena()
    model = parent["models"][0]
    path = model["paths"][0]
    at = 7
    decisions = model["frames"][path["frames"][at]]["decisions"]
    plan = dict(
        models=[model["id"]],
        prompts=[parent["prompt"]],
        positions=[at],
        seeds=[parent["seed"]],
        source="plain",
        targets=["kgw", "unigram"],
        horizon=1,
        sampling=parent["sampling"],
    )
    trials = []
    for j, target in enumerate(plan["targets"], start=1):
        frame = dict(
            index=at,
            sampling=plan["sampling"],
            a=dict(decisions[0], algorithm="plain"),
            b=dict(decisions[j], algorithm=target),
        )
        prefix = path["ids"][:at]
        labels = model["labels"]
        trials.append(
            dict(
                schema="wmtrace.pulse/1",
                parent_schema=parent["schema"],
                model=model["id"],
                info=model["info"],
                source="plain",
                target=target,
                prompt=parent["prompt"],
                prompt_ids=model["prompt_ids"],
                prefix_ids=prefix,
                seed=parent["seed"],
                at=at,
                horizon=1,
                coupling=parent["coupling"],
                key_mode=parent["key_mode"],
                algorithms=[parent["algorithms"][0], parent["algorithms"][j]],
                noise_sha256=[model["noise_sha256"][at]],
                steps=[frame],
                labels=labels,
                prefix_text="".join(labels[str(t)] for t in prefix),
                a_text=labels[str(decisions[0]["id"])],
                b_text=labels[str(decisions[j]["id"])],
            )
        )
    return dict(schema="wmtrace.study/1", plan=plan, trials=trials, skipped=[])


class StudyCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = one_cell()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan.json"
        self.plan.write_text(json.dumps(self.study["plan"]))
        self.out = self.root / "run.study.json.gz"
        self.html = self.root / "study.html"
        self.csv = self.root / "curves.csv"
        self.pulse = self.root / "fork.pulse.json"

    def invoke(self, *args):
        stdout, self.stderr = io.StringIO(), io.StringIO()
        with redirect_stderr(self.stderr), redirect_stdout(stdout):
            self.assertEqual(main(list(map(str, args))), 0)
        return stdout.getvalue().strip()

    def fails(self, *args):
        with self.assertRaises(SystemExit) as error:
            self.invoke(*args)
        self.assertEqual(error.exception.code, 2)

    def rows(self):
        with self.csv.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_local_registry_and_progress(self):
        def generate(lab, plan, *, checkpoint, progress):
            self.assertEqual(plan, self.study["plan"])
            self.assertEqual(list(lab.models), ["smol-135m", "extra"])
            self.assertEqual(lab.algorithms["demo"](None, 3), 4)
            self.assertEqual(checkpoint, self.root / "cache")
            progress(1, 1)
            return self.study

        plugin = self.root / "mark.py"
        plugin.write_text("def plus(step, logits):\n    return logits + 1\n")
        with patch("wmtrace.study.run_study", side_effect=generate):
            self.invoke(
                "study",
                self.plan,
                "--resume",
                self.root / "cache",
                "--snapshot",
                self.root,
                "--model",
                f"extra={self.root}",
                "--plugin",
                f"demo={plugin}:plus",
                "-o",
                self.out,
                "--csv",
                self.csv,
            )
        self.assertIn("1/1", self.stderr.getvalue())
        self.assertTrue(self.out.read_bytes().startswith(b"\x1f\x8b"))
        rows = self.rows()
        self.assertEqual([r["target"] for r in rows], ["kgw", "unigram"])
        self.assertEqual([float(r["estimate"]) for r in rows], [1.0, 0.0])
        self.assertEqual(rows[0]["status"], "one_cluster")
        self.assertEqual(rows[0]["complete"], "False")
        self.assertEqual(rows[0]["low"], "")

    def test_from_curve_to_paired_forks(self):
        from wmtrace.study import save_study

        save_study(self.study, self.out)
        summary = json.loads(
            self.invoke(
                "verify-study",
                self.out,
                "--csv",
                self.csv,
                "--reference",
                "unigram",
                "--model",
                "smol-135m",
                "--prompt-index",
                0,
                "--seed",
                2026,
                "--at",
                7,
                "--cluster",
                "prompt",
                "--metric",
                "remaining",
                "--complete",
                "--reps",
                211,
                "--bootstrap-seed",
                123,
            )
        )
        self.assertIn("checks", summary)
        (row,) = self.rows()
        self.assertEqual((row["target"], row["reference"]), ("kgw", "unigram"))
        self.assertEqual(float(row["estimate"]), 1)
        self.assertEqual(row["prompt_index"], "0")
        self.assertEqual(row["cluster"], "prompt")
        self.assertEqual(row["complete"], "True")
        self.assertEqual(row["reps"], "211")
        self.assertEqual(row["bootstrap_seed"], "123")
        for k, side in (("indices", "target"), ("reference_indices", "reference")):
            (index,) = json.loads(row[k])
            result = json.loads(
                self.invoke("verify-study", self.out, "--trial", index, "--pulse", self.pulse)
            )
            self.assertEqual(result["trial"], index)
            self.assertEqual(load_pulse(self.pulse)["target"], row[side])
        self.assertNotIn(self.study["plan"]["prompts"][0], self.csv.read_text())
        self.fails("verify-study", self.out, "--trial", 2, "-o", self.pulse)

    def test_bundled_default_and_html(self):
        with patch("wmtrace.study.load_study", return_value=self.study) as load:
            self.invoke(
                "verify-study",
                "--csv",
                self.csv,
                "--conditional",
                "--prompt",
                self.study["plan"]["prompts"][0],
                "--metric",
                "tv",
                "--html",
                self.html,
            )
        load.assert_called_once_with(None)
        self.assertIn("connect-src 'none'", self.html.read_text())
        rows = self.rows()
        self.assertGreater(float(rows[0]["estimate"]), 0)
        self.assertEqual(rows[1]["n"], "0")
        self.assertEqual(rows[1]["indices"], "[]")

    def test_fail_before_generation_or_writes(self):
        before = self.plan.read_bytes()
        plugin = self.root / "mark.py"
        plugin.write_text("def mark(step, logits): return logits\n")
        with patch("wmtrace.study.run_study") as run:
            for opts in (
                ["--csv", self.out],
                ["--html", self.plan],
                ["--plugin", f"demo={plugin}:mark", "--csv", plugin],
                ["--template", "raw"],
                ["--resume", self.out],
                ["--resume", self.root, "--csv", self.root / "manifest.json"],
                ["--resume", self.root, "--html", self.root / "cell-00000000.json.gz"],
                ["--cluster", "seed"],
                ["--complete"],
                ["--csv", self.csv, "--prompt-index", -1],
                ["--csv", self.csv, "--reference", "plain"],
                ["--csv", self.csv, "--bootstrap-seed", 0],
                ["--csv", self.csv, "--reps", 0],
                ["--csv", self.csv, "--filter-model", "unknown"],
            ):
                with self.subTest(opts=opts):
                    self.fails("study", self.plan, "-o", self.out, *opts)
            run.assert_not_called()
        self.fails("study", self.plan, "-o", self.plan)
        self.fails("verify-study", self.plan, "--pulse", self.plan, "--trial", 0)
        self.fails("verify-study", "--trial", 0)
        self.fails("verify-study", "--pulse", self.pulse)
        self.assertEqual(before, self.plan.read_bytes())
        self.assertFalse(self.out.exists())

    def test_interrupt_keeps_earlier_result(self):
        self.out.write_bytes(b"prior study")
        log = io.StringIO()
        with patch("wmtrace.study.run_study", side_effect=KeyboardInterrupt), redirect_stderr(log):
            result = main(
                ["study", str(self.plan), "--resume", str(self.root / "cache"), "-o", str(self.out)]
            )
        self.assertEqual(result, 130)
        self.assertIn("reuse completed cells", log.getvalue())
        self.assertEqual(self.out.read_bytes(), b"prior study")

    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for real study")
    def test_real_tiny_grid(self):
        plan = dict(self.study["plan"], seeds=[3, 7], positions=[0, 1], horizon=3)
        self.plan.write_text(json.dumps(plan))
        self.invoke(
            "study",
            self.plan,
            "--snapshot",
            os.environ["WMTRACE_SNAPSHOT"],
            "--resume",
            self.root / "cache",
            "-o",
            self.out,
            "--csv",
            self.csv,
        )
        original = self.rows()
        self.assertEqual(len(original), 6)
        self.assertEqual(int(original[0]["n"]), 4)
        self.invoke(
            "verify-study", self.out, "--noise", "--csv", self.csv, "--trial", 0, "-o", self.pulse
        )
        self.assertEqual(original, self.rows())
        trial = load_pulse(self.pulse)
        self.assertEqual(trial["steps"][0]["b"]["algorithm"], trial["target"])
        self.assertEqual(trial["steps"][1]["b"]["algorithm"], "plain")
