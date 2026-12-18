import io
import json
import math
from pathlib import Path
import unittest
from contextlib import redirect_stdout

from wmtrace import audit_policy, rank_threshold
from wmtrace.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples" / "scores.jsonl"
ROWS = list(map(json.loads, DATA.read_text().splitlines()))
RULE = {"thresholds": {"k1": 0.8, "k2": 0.9}}


class PolicyTests(unittest.TestCase):
    def test_overlap(self):
        cell = audit_policy(ROWS, **RULE)["cells"][0]
        self.assertEqual((cell["fp"], cell["negatives"], cell["tp"]), (2, 3, 1))
        cell = audit_policy(reversed(ROWS), min_hits=2, **RULE)["cells"][0]
        self.assertEqual((cell["fp"], cell["tp"]), (1, 0))

    def test_panel_validation(self):
        for rows in (ROWS[1:], ROWS * 2, [dict(ROWS[0], label=1)] + ROWS[1:]):
            with self.assertRaises(ValueError):
                audit_policy(rows, **RULE)
        with self.assertRaises(ValueError):
            audit_policy(ROWS, min_hits=3, **RULE)

    def test_rank(self):
        self.assertEqual(rank_threshold(range(99)), math.nextafter(98, math.inf))
        self.assertEqual(rank_threshold(range(199)), math.nextafter(197, math.inf))
        self.assertGreater(rank_threshold([1] * 100), 1)
        with self.assertRaises(ValueError):
            rank_threshold(range(98))
        for i in range(10):
            xs = [0, 1, 2, 2, 3, 3, 3, 7, 8, 10]
            y = xs.pop(i)
            self.assertEqual(y >= rank_threshold(xs, target=0.3), 1 + sum(x >= y for x in xs) <= 3)

    def test_cli(self):
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(
                [
                    "audit",
                    str(DATA),
                    "--policy",
                    str(DATA.with_name("rule.json")),
                    "--require-target",
                ]
            )
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out.getvalue())["cells"][0]["fp"], 2)

    def test_panel(self):
        p = json.loads((ROOT / "src/wmtrace/panel.json").read_text())
        self.assertEqual(sum(n for key, n in p["patterns"]), 10000)
        self.assertEqual(sum(n for key, n in p["patterns"] if key), 7753)
        cal, test = {}, {}
        nominal, separate = set(), set()
        for i, (cell, tail) in enumerate(zip(p["cells"], p["tails"])):
            self.assertEqual(sum(n for mask, n in p["patterns"] if mask & (1 << i)), cell["fp"])
            for d, s in tail["cal"]:
                cal[d] = max(cal.get(d, -math.inf), s)
            for d, s in tail["test"]:
                test[d] = max(test.get(d, -math.inf), s)
                if s > tail["cutoff"]:
                    separate.add(d)
                if s >= p["threshold"]:
                    nominal.add(d)
        cutoff = sorted(cal.values(), reverse=True)[49]
        self.assertEqual(
            (len(nominal), len(separate), sum(v > cutoff for v in test.values())), (3890, 756, 54)
        )
