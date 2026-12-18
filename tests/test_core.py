from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

from wmtrace import Plan, Trace, capture, demo, repeat_mask, run, render_html
from wmtrace.demo import bank


class TraceTests(unittest.TestCase):
    def test_naive_reference(self):
        rng = random.Random(7)
        for n in (3, 13, 21):
            rows = [[None] + [rng.randrange(2) for _ in range(n - 1)] for _ in range(35)]
            repeats = [i % 4 == 0 for i in range(n)]
            t = Trace(rows, center=0.25, scale=2, repeats=repeats)
            for dedup in (True, False):
                plan = Plan((2, 4, 4, 9, 45), dedup)
                stats = []
                for row in rows:
                    scores = []
                    for width in sorted(set([n] + [k for k in plan.widths if k < n])):
                        for a in range(n - width + 1):
                            values = [
                                v
                                for j, v in enumerate(row)
                                if a <= j < a + width
                                and v is not None
                                and not (dedup and repeats[j])
                            ]
                            if values:
                                scores.append(
                                    (sum(values) - len(values) * 0.25)
                                    / (2 * math.sqrt(len(values)))
                                )
                    stats.append(scores)
                observed = run(t, plan)
                best = stats[0].index(max(stats[0]))
                self.assertEqual(observed["windows"], len(stats[0]))
                self.assertEqual(
                    observed["search_rank"], sum(max(s) >= max(stats[0]) for s in stats) / len(rows)
                )
                self.assertEqual(
                    observed["winner_only_rank"],
                    sum(s[best] >= stats[0][best] for s in stats) / len(rows),
                )
                self.assertGreaterEqual(observed["search_rank"], observed["winner_only_rank"])

    def test_enumerate_exchangeable_rows(self):
        # Exhaustive iid null on three equally likely score vectors, including ties.
        universe = [[1, 0], [0, 1], [0, 0]]
        counts = Counter(
            run(Trace(rows), Plan((1,)))["search_rank"] for rows in product(universe, repeat=4)
        )
        for j in range(1, 5):
            self.assertLessEqual(sum(n for p, n in counts.items() if p <= j / 4) / 81, j / 4)

    def test_mask_and_ties(self):
        self.assertEqual(repeat_mask([1, 2, 1, 2, 1]), [False, False, False, True, True])
        t = Trace([[None, 1, 1, 1]] * 5, repeats=repeat_mask([7] * 4))
        self.assertEqual(run(t, Plan((), True))["scored"], 1)
        self.assertEqual(run(t)["search_rank"], 1)
        self.assertEqual(run(t, Plan((), True))["windows"], 1)

    def test_capture_roundtrip(self):
        keys = iter([2, 3, 4])
        t = capture(
            [100, 102],
            lambda x, k: [None, k % 2],
            key=21,
            sample_key=lambda: next(keys),
            draws=3,
            order=2,
        )
        self.assertEqual(t.rows, ((None, 1), (None, 0), (None, 1), (None, 0)))
        self.assertEqual(run(t)["search_rank"], 0.5)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "test.json"
            t.save(f)
            self.assertEqual(Trace.load(f).digest(), t.digest())
            self.assertNotIn("key", json.loads(f.read_text()))

    def test_invalid(self):
        for rows in (
            [],
            [[0]],
            [[1], [None]],
            [[None], [None]],
            [[1], [1, 3]],
            [[0], [float("nan")]],
        ):
            with self.assertRaises(ValueError):
                Trace(rows)
        with self.assertRaises(ValueError):
            run(Trace([[1], [1]]), Plan((), True))
        with self.assertRaises(ValueError):
            Plan((0,))
        with self.assertRaises(ValueError):
            capture([1, 2], lambda x, k: [0], key=0, sample_key=lambda: 1)
        with self.assertRaises(ValueError):
            run(Trace([[1], [0]], repeats=[True]), Plan((), True))

    def test_script_breakout(self):
        payload = "</script><script>alert(1)</script>"
        html = render_html(Trace([[0], [1]], pieces=[payload]))
        self.assertNotIn(payload, html)
        self.assertNotIn('"patterns":', html)

    def test_splice_results(self):
        for n, w, local, global_ in (
            (0, 390, 0.023, 0.274),
            (19, 485, 0.001, 0.028),
            (46, 620, 0.001, 0.005),
        ):
            r = run(demo(n))
            self.assertEqual(
                (r["windows"], r["winner_only_rank"], r["search_rank"]), (w, local, global_)
            )
        self.assertEqual(sum(demo(marked_only=True).rows[0][1:]), 65)
        self.assertEqual(sum(demo(0).rows[0][1:]), 35)
        self.assertEqual(demo(128).rows[0][193], int(bank()["rows"][0][-1]))

    def test_viewer_plan(self):
        t = Trace([[1, 0], [0, 1]], metadata={"replay_plan": {"widths": [1], "deduplicate": False}})
        self.assertEqual(run(t)["windows"], 3)
        self.assertEqual(run(t, Plan(()))["windows"], 1)
