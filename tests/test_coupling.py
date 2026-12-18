"""Check the pair law against analytic races, independent draws and recorded decisions."""

import gzip
from itertools import permutations
import json
import math
from pathlib import Path
import random
import unittest

from wmtrace import coupling
from wmtrace.arena import _draw
from wmtrace.coupling import joint_draw
from wmtrace.race import Policy
from wmtrace.time import disagreement


class SharedDraw(unittest.TestCase):
    def check_law(self, p, q):
        law = joint_draw(p, q)
        self.assertEqual(law, {(j, i): m for (i, j), m in joint_draw(q, p).items()})
        self.assertTrue(all(0 < mass <= 1 for mass in law.values()))
        self.assertAlmostEqual(math.fsum(law.values()), 1, delta=2e-15)
        for side, dist in enumerate([p, q]):
            for i, prob in dist.items():
                mass = math.fsum(m for pair, m in law.items() if pair[side] == i)
                self.assertAlmostEqual(mass, prob, delta=2e-15)
        diff = math.fsum(m for (i, j), m in law.items() if i != j)
        self.assertAlmostEqual(diff, disagreement(p, q), delta=2e-15)
        return law

    def test_validate(self):
        for bad in (
            None,
            [],
            {},
            {1: 0},
            {1: 0.9},
            {2: -0.5, 1: 1.5},
            {True: 1},
            {-1: 1},
            {"0": 1},
            {1: "1"},
            {1: True},
            {1: math.nan},
            {1: math.inf},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                joint_draw({1: 1}, bad)

    def test_equal_and_disjoint(self):
        p = {0: 0.25, 3: 0.75, 99: 0}
        self.assertEqual(self.check_law(p, {3: 0.75, 0: 0.25}), {(0, 0): 0.25, (3, 3): 0.75})
        q = {7: 0.5, 99: 0.5}
        self.assertEqual(
            self.check_law(p, q), {(i, j): v * w for i, v in p.items() if v for j, w in q.items()}
        )

    def test_equal_ratio_tokens_cannot_switch_to_one_another(self):
        p = {0: 0.25, 4: 0.5, 6: 0.25}
        q = {0: 0.125, 4: 0.25, 6: 0.625}
        law = self.check_law(p, q)
        self.assertEqual(
            law, {(0, 0): 0.125, (4, 4): 0.25, (6, 6): 0.25, (0, 6): 0.125, (4, 6): 0.25}
        )
        self.assertEqual(list(law.items()), list(joint_draw(dict(reversed(p.items())), q).items()))

    def test_probabilities_invisible_to_naive_ratio_subtraction(self):
        # E0 < E1 and E1 < eps*E2 has probability eps**2/((1+eps)*(1+2*eps)).
        # Both relevant knots round to 1.0 in binary64.
        eps = 2.0**-500
        law = self.check_law({0: 0.5, 1: 0.5}, {1: eps, 2: 1.0})
        self.assertEqual(law[0, 1], eps**2)
        tiny = math.ulp(0.0)
        self.assertEqual(joint_draw({0: 1.0, 1: tiny}, {1: tiny, 0: 1.0})[1, 1], tiny)
        edge = math.nextafter(0.5, 1.0)
        self.assertEqual(joint_draw({1: edge, 2: 1 - edge}, {1: 0.5, 2: 0.5})[1, 2], edge - 0.5)

    def test_uniform_winners_from_every_noise_ranking(self):
        p = {i: 1 / 3 for i in [0, 1, 2]}
        q = {i: 1 / 4 for i in [1, 2, 3, 4]}
        counts = {}
        for ranking in permutations(range(5)):
            pair = tuple(next(i for i in ranking if i in dist) for dist in [p, q])
            counts[pair] = counts.get(pair, 0) + 1
        self.assertEqual(self.check_law(p, q), {pair: n / 120 for pair, n in counts.items()})

    def test_weighted_gumbel_max_simulation(self):
        p = {0: 0.54, 1: 0.33, 2: 0.13}
        q = {0: 0.05, 1: 0.15, 2: 0.31, 3: 0.49}
        law = self.check_law(p, q)
        rng = random.Random(12026)
        counts = dict.fromkeys(law, 0)
        weights = [{i: math.log(v) for i, v in d.items()} for d in (p, q)]
        n = 50000
        for _ in range(n):
            g = [-math.log(-math.log(rng.random())) for _ in range(4)]
            pair = tuple(max(w, key=lambda i: w[i] + g[i]) for w in weights)
            counts[pair] += 1
        for pair, mass in law.items():
            self.assertLess(abs(counts[pair] - mass * n), 6 * math.sqrt(n * mass * (1 - mass)) + 1)

    def test_recorded_switch_marginals_and_observed_pair_support(self):
        with gzip.open(
            Path(coupling.__file__).with_name("study.json.gz"), "rt", encoding="utf-8"
        ) as f:
            study = json.load(f)
        saw_eos = False
        for trial in study["trials"]:
            frame = trial["steps"][0]
            policy = Policy(bias=0, **frame["sampling"])
            p, q = (_draw(frame[k]["rows"], policy)["probs"] for k in ("a", "b"))
            law = self.check_law(p, q)
            self.assertIn((frame["a"]["id"], frame["b"]["id"]), law)
            saw_eos |= bool(set(trial["info"]["eos_ids"]) & (p.keys() | q.keys()))
        self.assertTrue(saw_eos)


if __name__ == "__main__":
    unittest.main()
