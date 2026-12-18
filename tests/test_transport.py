"""Exercise sharp transport bounds and independently check their witnesses."""

from fractions import Fraction
from importlib.util import find_spec
from itertools import permutations, product
import json
import math
import random
import unittest

from wmtrace.coupling import joint_draw
from wmtrace.transport import transport_bounds, verify_transport_bounds


def _distribution(rng, n):
    weights = [rng.uniform(0.1, 1) for _ in range(n)]
    return {10 * i: w / math.fsum(weights) for i, w in enumerate(weights)}


class Transport(unittest.TestCase):
    def check(self, p, q, costs):
        result = json.loads(json.dumps(transport_bounds(p, q, costs), allow_nan=False))
        self.assertTrue(verify_transport_bounds(p, q, costs, result))
        self.assertLessEqual(result["low"], result["high"])
        for key, plan, cert in (
            ("low", result["minimizer"], result["min_certificate"]),
            ("high", result["maximizer"], result["max_certificate"]),
        ):
            D = int(cert["denominator"])
            law = {(i, j): Fraction(int(w), D) for (i, j, _), w in zip(plan, cert["units"])}
            self.assertEqual(len(law), len(plan))
            self.assertEqual(plan, [[i, j, float(law[i, j])] for i, j in sorted(law)])
            for side, dist in enumerate((p, q)):
                total = sum(map(Fraction, dist.values()))
                for i, prob in dist.items():
                    got = sum(m for pair, m in law.items() if pair[side] == i)
                    self.assertEqual(got, Fraction(prob) / total)
            cost = sum(costs[ij] * mass for ij, mass in law.items())
            self.assertEqual(cost, Fraction(int(cert["numerator"]), D))
            self.assertEqual(result[key], float(cost))
            u, v = dict(cert["rows"]), dict(cert["columns"])
            for i, j in product(u, v):
                gap = costs[i, j] - u[i] - v[j]
                self.assertGreaterEqual(gap if key == "low" else -gap, 0)
                if (i, j) in law:
                    self.assertEqual(gap, 0)
        return result

    def test_reroute_first_assignment(self):
        p, q = {1: 0.5, 4: 0.5}, {7: 0.5, 8: 0.5}
        costs = {(1, 7): 1, (1, 8): 2, (4, 7): 2, (4, 8): 8}
        result = self.check(p, q, costs)
        self.assertEqual((result["low"], result["high"]), (2, 4.5))
        self.assertEqual(result["minimizer"], [[1, 8, 0.5], [4, 7, 0.5]])

    def test_one_joint_draw_for_all_lags(self):
        # Diagonal and off-diagonal couplings can each eliminate a different
        # lag, but a single coupling must pay exactly one downstream mismatch.
        paths = {0: [0, 4, 6], 1: [1, 5, 7], 2: [2, 4, 7], 3: [3, 5, 6]}
        p, q = {0: 0.5, 1: 0.5}, {2: 0.5, 3: 0.5}
        costs = {(i, j): sum(a != b for a, b in zip(paths[i], paths[j])) for i in p for j in q}
        result = self.check(p, q, costs)
        self.assertEqual(result["low"], result["high"])
        self.assertEqual(result["low"], 2)

    def test_earlier_eos_counts_as_a_draw(self):
        eos = 99
        paths = {1: [1, eos], 2: [2, 8, 6, eos], 3: [3, 8, eos]}
        p, q = {1: 0.25, 2: 0.75}, {1: 0.5, 3: 0.5}
        costs = {(i, j): sum(a != b for a, b in zip(paths[i], paths[j])) for i in p for j in q}
        self.assertEqual(costs, {(1, 1): 0, (1, 3): 2, (2, 1): 2, (2, 3): 2})
        result = self.check(p, q, costs)
        self.assertEqual((result["low"], result["high"]), (1.5, 2))

    def test_subnormal_and_rounding(self):
        tiny = math.ulp(0.0)
        p, q = {0: 1, 1: tiny, 9: 0}, {0: 1, 1: tiny}
        costs = {(i, j): int(i != j) for i, j in product(range(2), repeat=2)}
        result = self.check(p, q, costs)
        self.assertEqual((result["low"], result["high"]), (0, 2 * tiny))
        # Normalizing the two sides creates a difference of order tiny**2.
        # The exact certificate must retain it even when the display rounds to zero.
        q[2] = tiny
        costs = {(i, j): int(i == 1 and j != 1) for i in p for j in q}
        result = self.check(p, q, costs)
        self.assertEqual(result["low"], 0)
        self.assertGreater(int(result["min_certificate"]["numerator"]), 0)
        p, q = {0: 0.5, 1: 0.5}, {0: 0.5, 1: math.nextafter(0.5, 1.0)}
        costs = {(i, j): int(i != j) for i in p for j in q}
        self.assertGreater(self.check(p, q, costs)["low"], 0)

    def test_small_exact_matchings(self):
        # Expand integer masses into four distinct tickets per side.
        # Every vertex of the equal-ticket assignment polytope is a permutation.
        rng = random.Random(51)
        for _ in range(50):
            a, b = [[rng.randrange(4) for _ in range(4)] for _ in range(2)]
            p = {i: a.count(i) / 4 for i in a}
            q = {j: b.count(j) / 4 for j in b}
            costs = {(i, j): rng.randrange(12) for i in p for j in q}
            totals = [sum(costs[ij] for ij in zip(a, perm)) / 4 for perm in permutations(b)]
            result = self.check(p, q, costs)
            self.assertEqual((result["low"], result["high"]), (min(totals), max(totals)))

    def test_full_support_determinism_and_shared_draw(self):
        rng = random.Random(7)
        p, q = _distribution(rng, 40), _distribution(rng, 40)
        costs = {(i, j): rng.randrange(20) for i in p for j in q}
        result = self.check(p, q, costs)
        rev = [dict(reversed(d.items())) for d in (p, q, costs)]
        self.assertEqual(result, transport_bounds(*rev))
        shared = math.fsum(m * costs[k] for k, m in joint_draw(p, q).items())
        self.assertLessEqual(result["low"], shared)
        self.assertLessEqual(shared, result["high"])

    def test_detect_tampering(self):
        p = {1: 0.5, 2: 0.5}
        costs = {(i, j): int(i != j) for i in p for j in p}

        def valid(result):
            return verify_transport_bounds(p, p, costs, result)

        result = self.check(p, p, costs)
        self.assertFalse(valid({"low": 0, "high": 1}))
        self.assertFalse(valid(dict(result, high=0.9)))
        self.assertFalse(valid(dict(result, minimizer=[[1, 1, 0.75], [2, 2, 0.25]])))
        original = result["min_certificate"]
        self.assertFalse(valid(dict(result, min_certificate=dict(original, units=["2", "1"]))))
        # Preserve equality on occupied edges but violate a cross-edge inequality.
        bad = dict(original, rows=[[1, 2], [2, 0]], columns=[[1, -2], [2, 0]])
        self.assertFalse(valid(dict(result, min_certificate=bad)))

    def test_validate(self):
        for bad in (None, {}, {(1, 1): -1}, {(1, 1): 1.0}, {(1, 1): False}, {(1, True): 1}):
            with self.subTest(costs=bad), self.assertRaises(ValueError):
                transport_bounds({1: 1}, {1: 1}, bad)
        for bad in (None, {}, {1: math.nan}, {1: 0.9}, {True: 1}, {-1: 1}):
            with self.subTest(p=bad), self.assertRaises(ValueError):
                transport_bounds(bad, {1: 1}, {(1, 1): 0})

    @unittest.skipUnless(find_spec("scipy"), "optional cross-check with SciPy")
    def test_linprog_parity(self):
        from scipy.optimize import linprog

        rng = random.Random(777)
        for m, n in ((1, 5), (4, 3), (8, 15), (40, 40)):
            p, q = _distribution(rng, m), _distribution(rng, n)
            costs = {(i, j): rng.randrange(20) for i in p for j in q}
            result = self.check(p, q, costs)
            a = [[int(i == r) for i, _ in costs] for r in p]
            a += [[int(j == c) for _, j in costs] for c in q]
            b = [*p.values(), *q.values()]
            for sign, key in ((1, "low"), (-1, "high")):
                lp = linprog([sign * c for c in costs.values()], A_eq=a, b_eq=b, method="highs")
                self.assertTrue(lp.success, lp.message)
                self.assertAlmostEqual(result[key], sign * lp.fun, delta=1e-8)
