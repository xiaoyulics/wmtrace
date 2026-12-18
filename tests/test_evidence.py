"""Offline checks on the two Qwen panels, forensic registries and single-race experiment."""

from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import StudyReader, selection_power, selection_race, render_evidence
from wmtrace import evidence
from wmtrace.__main__ import main


class Selection(unittest.TestCase):
    def test_one_exponential_race(self):
        at = selection_race({10: 0.75, 20: 0.25}, {10: 0.5, 20: 0.9})
        self.assertEqual(at["winner"], 20)
        self.assertAlmostEqual(at["score"], math.log(10))
        self.assertAlmostEqual(at["null_tail"], 0.1)
        tie = selection_race({1: 0.5, 0: 0.5}, {0: 0.5, 1: 0.5})
        self.assertEqual(tie["winner"], 0)
        for noise in ({0: 0}, {0: 1}, {0: float("nan")}, {1: 0.5}, {0: 0.5, 1: 0.6}):
            with self.assertRaises(ValueError):
                selection_race({0: 1}, noise)

    def test_calibration(self):
        for n in (1, 2, 4, 8, 100):
            p = {j: 1 / n for j in range(n)}
            for alpha in (0, 0.01, 0.5, 1):
                self.assertAlmostEqual(selection_power(p, alpha=alpha), 1 - (1 - alpha) ** n)
        # Integrate the two-dimensional race over midpoint cells at a grid-aligned cutoff.
        p = {0: 0.75, 1: 0.25}
        n = 200
        flagged = 0
        for a in range(n):
            for b in range(n):
                u, v = (a + 0.5) / n, (b + 0.5) / n
                winner = u if u ** (1 / p[0]) >= v ** (1 / p[1]) else v
                flagged += winner > 0.9
        self.assertAlmostEqual(flagged / n**2, selection_power(p, alpha=0.1), delta=0.0005)
        self.assertGreater(selection_power({0: 1, 1: 1e-308}, alpha=1e-20), 0)
        for alpha in (-1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                selection_power(p, alpha=alpha)


class Registry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = evidence.study()
        cls.reader = StudyReader()

    def ask(self, mode="methods", case="qwen-1-4-1-synthid", **kwargs):
        return self.reader.call("qwen_evidence", dict(id=case, mode=mode, **kwargs))

    def test_bundle(self):
        report = evidence.summarize(self.data)
        self.assertEqual(report["marked_laws"], 5376)
        self.assertEqual(report["verified_reference_scores"], 384)
        for m, expected in zip(self.data["models"], (0.6706821824033674, 0.5107915095479737)):
            self.assertAlmostEqual(
                sum(p["methods"]["information"] for p in m["prompts"]) / 24, expected
            )
            for p in m["prompts"]:
                for arm, k in p["keys"].items():
                    self.assertLessEqual(k["information"], math.log(16))
                    self.assertAlmostEqual(
                        k["information"], k["entropy"] - k["conditional_entropy"]
                    )
                    self.assertGreaterEqual(k["list_accuracy"], k["map_accuracy"])
                    for trial in p["trials"]:
                        token, _, mask = trial[arm]
                        self.assertEqual(len(mask), 48)
                        self.assertIn(str(token), p["methods"]["observations"])
                        self.assertGreater(k["observations"][str(token)]["posterior"][0], 0)
        self.assertEqual(report["panel_id"], self.data["panel_id"])

    def test_frozen_river(self):
        method = self.ask()
        keys = self.ask("keys")
        self.assertEqual(method["observed_token"], 3271)
        self.assertEqual(method["observed_token"], keys["observed_token"])
        self.assertAlmostEqual(method["posterior"][method["labels"].index("synthid")], 0.9010372830)
        self.assertEqual(keys["recorded_slot"], 0)
        self.assertEqual(keys["posterior"].index(max(keys["posterior"])), 11)
        self.assertAlmostEqual(keys["posterior"][0], 0.4029048503)
        for mode, r in (("methods", method), ("keys", keys)):
            self.assertNotIn("prompt", r)
            self.assertEqual(r["profile"], [r["information"]] + [0] * 47)
            raw = self.data["models"][1]["prompts"][4][mode]
            raw = raw["synthid"] if mode == "keys" else raw
            self.assertEqual(raw["observations"]["3271"]["posterior"], r["posterior"])
        self.assertEqual(
            keys, self.ask("keys", key_sha256=keys["key_sha256"], panel_id=keys["panel_id"])
        )
        for arg in (dict(key_sha256="bad"), dict(panel_id="bad"), dict(budget=0.1)):
            with self.assertRaises(ValueError):
                self.ask("keys", **arg)
        with self.assertRaises(ValueError):
            self.ask("methods", key_sha256=keys["key_sha256"])

    def test_deterministic_context(self):
        case = "qwen-1-12-1-synthid"
        methods = self.ask(case=case)
        self.assertEqual(methods["information"], 0)
        self.assertEqual(methods["posterior"], [1 / 7] * 7)
        keys = self.ask("keys", case)
        self.assertEqual(keys["posterior"].count(1 / 14), 14)
        self.assertAlmostEqual(keys["map_accuracy"], 2 / 16)
        self.assertAlmostEqual(
            keys["information"], -0.875 * math.log(0.875) - 0.125 * math.log(0.125)
        )

    def test_frontier(self):
        r = self.ask("frontier", budget=0.1)
        self.assertEqual(r["prompt"], r["policies"][4])
        self.assertEqual(r["entropy"], self.data["models"][1]["frontier"][10]["entropy"])
        self.assertAlmostEqual(r["kl"], 0.1)
        for model in self.data["models"]:
            old = 0
            for row in model["frontier"]:
                self.assertGreaterEqual(row["entropy"], old - 1e-12)
                self.assertLessEqual(row["kl"], row["budget"] + 1e-12)
                self.assertAlmostEqual(row["kl"], sum(x["kl"] for x in row["policies"]) / 24)
                old = row["entropy"]

    def test_check_key_bytes_and_public_slot(self):
        name = next(iter(evidence.KEY_SCORES))
        with patch.dict(evidence.KEY_SCORES, {name: ("keys-05b.json.gz", "bad")}):
            evidence._capture.cache_clear()
            with self.assertRaisesRegex(ValueError, "checksum"):
                evidence._capture(name)
        with self.assertRaisesRegex(ValueError, "slot 0"):
            evidence._key_laws(name, 0, ["gamma"], {"plain": [], "gamma": []})

    def test_exports_and_cli(self):
        page = render_evidence(self.data)
        self.assertIn(self.data["panel_id"], page)
        self.assertNotIn("__WMTRACE_EVIDENCE__", page)
        self.assertNotIn("</script><i>", render_evidence(dict(self.data, note="</script><i>")))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "rows.csv"
            evidence.write_csv(self.data, f)
            with f.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 384)
            args = ["evidence", "--case", "qwen-1-4-1-synthid", "--mode", "keys"]
            html = Path(tmp) / "e.html"
            with (
                patch.object(evidence, "study", return_value=self.data),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(main([*args, "--html", str(html)]), 0)
            self.assertIn(
                '"selection":"#case=qwen-1-4-1-synthid\\u0026mode=keys"', html.read_text()
            )
            self.assertEqual(json.loads(output.getvalue()), self.ask("keys"))
            fixture = Path(tmp) / "demo.json"
            fixture.write_text('[{"p":[0.9,0.1],"reward":[0,1]}]')
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    main(["frontier", str(fixture), "--budget", ".15", "--floor", ".2"]), 0
                )
            self.assertGreaterEqual(json.loads(output.getvalue())["reward"], 0.2)
