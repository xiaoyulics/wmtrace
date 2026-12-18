"""Numerical and optimality checks for the finite contextual entropy frontier."""

import copy
import json
import math
import unittest

from wmtrace.frontier import bellman_frontier, solve_frontier


def entropy(q):
    return -sum(x * math.log(x) for x in q if x)


def kl(q, p):
    return sum(x * math.log(x / y) for x, y in zip(q, p) if x)


class Frontier(unittest.TestCase):
    def test_free_budget_endpoints(self):
        p = [0.9, 0.1]
        ctx = [dict(p=p)]
        start = solve_frontier(ctx, 0)
        self.assertEqual(start["policies"], [p])
        self.assertEqual(start["kl"], 0)
        self.assertEqual(start["status"], "minimum_kl")
        self.assertAlmostEqual(start["entropy"], entropy(p))
        mid = solve_frontier(ctx, kl([0.75, 0.25], p))
        self.assertAlmostEqual(mid["theta"], 0.5)
        self.assertAlmostEqual(mid["mu"], 0)
        self.assertAlmostEqual(mid["entropy"], entropy([0.75, 0.25]))
        self.assertAlmostEqual(mid["kl"], mid["budget"])
        self.assertEqual(mid["status"], "interior")
        end = solve_frontier(ctx, 10)
        self.assertEqual(end["status"], "saturated")
        self.assertAlmostEqual(end["entropy"], math.log(2))
        self.assertAlmostEqual(end["kl"], kl([0.5, 0.5], p))
        self.assertAlmostEqual(mid["saturation_kl"], end["kl"])

    def test_weighted_policy_with_both_constraints_active(self):
        # Construct a primal-dual witness independently. At these theta and mu
        # each Gibbs law maximizes the corresponding strictly concave Lagrangian.
        data = [
            dict(p=[0.7, 0.2, 0.1], reward=[-1, 1, 2], weight=3),
            dict(p=[0.65, 0.35], reward=[2, 0], weight=1),
        ]
        original = copy.deepcopy(data)
        theta, mu = 0.425, 0.65
        b = r = h = 0
        for ctx in data:
            mass = [p**theta * math.exp(mu * y) for p, y in zip(ctx["p"], ctx["reward"])]
            q = [x / sum(mass) for x in mass]
            weight = ctx["weight"] / 4
            b += weight * kl(q, ctx["p"])
            r += weight * sum(x * y for x, y in zip(q, ctx["reward"]))
            h += weight * entropy(q)
        result = solve_frontier(data, b, floor=r)
        self.assertEqual(data, original)
        for k, goal in dict(theta=theta, mu=mu, kl=b, reward=r, entropy=h).items():
            self.assertAlmostEqual(result[k], goal, places=11)
        json.dumps(result, allow_nan=False)

    def test_reward_only_and_slack(self):
        data = [dict(p=[0.8, 0.2], reward=[0, 1])]
        relaxed = solve_frontier(data, 1, 0.1)
        self.assertEqual(relaxed["mu"], 0)
        self.assertAlmostEqual(relaxed["reward"], 0.5)
        active = solve_frontier(data, 2, 0.7)
        self.assertAlmostEqual(active["reward"], 0.7)
        self.assertAlmostEqual(active["mu"], math.log(7 / 3))
        self.assertAlmostEqual(active["min_kl"], kl([0.3, 0.7], data[0]["p"]))
        self.assertAlmostEqual(active["saturation_kl"], active["min_kl"])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            solve_frontier(data, 0.1, 0.7)

    def test_maximum_floor_with_tie(self):
        data = [dict(p=[0.1, 0.3, 0.6], reward=[2, 2, 1])]
        edge = solve_frontier(data, -math.log(0.4), 2)
        self.assertIsNone(edge["mu"])
        self.assertEqual(edge["policies"][0][-1], 0)
        self.assertAlmostEqual(edge["policies"][0][0], 0.25)
        self.assertAlmostEqual(edge["reward"], 2)
        saturated = solve_frontier(data, 3, 2)
        self.assertEqual(saturated["policies"], [[0.5, 0.5, 0.0]])
        self.assertAlmostEqual(saturated["entropy"], math.log(2))

    def test_deterministic_constant_and_small_probabilities(self):
        data = [dict(p=[1], reward=[-2])]
        self.assertEqual(solve_frontier(data, 1, -2)["entropy"], 0.0)
        ctx = [dict(p=[1.0, 5e-324], reward=[7, 7])]
        for b in (0, 1e-9, 0.1, 200, 500):
            result = solve_frontier(ctx, b, 7)
            json.dumps(result, allow_nan=False)
            self.assertLessEqual(result["kl"], b + 1e-12)
            self.assertAlmostEqual(result["reward"], 7)

    def test_bellman_alignment_floor_and_shift(self):
        ref = [[1.1, -3.2, 0.8], [0, 0]]
        aligned = [[3, 0.7, 0], [0.2, -0.2]]
        start = bellman_frontier(ref, aligned, 0, weights=[1, 3])
        for logits, q in zip(aligned, start["policies"]):
            total = sum(math.exp(x) for x in logits)
            for x, y in zip(logits, q):
                self.assertAlmostEqual(math.exp(x) / total, y, places=11)
        expanded = bellman_frontier(ref, aligned, 0.03, weights=[1, 3])
        self.assertGreater(expanded["entropy"], start["entropy"])
        self.assertGreaterEqual(expanded["reward"], start["reward"] - 1e-12)
        shifted = bellman_frontier(
            [[v + 10 for v in row] for row in ref], aligned, 0.03, weights=[1e308 / 3, 1e308]
        )
        self.assertAlmostEqual(shifted["entropy"], expanded["entropy"], places=11)

    def test_invalid_inputs(self):
        for case in (
            [],
            [{}],
            [dict(p=[])],
            [dict(p=[0, 1])],
            [dict(p=[0.3])],
            [dict(p=[1], weight=0)],
            [dict(p=[1], reward=[0, 1])],
            [dict(p=[1], reward=[math.nan])],
            [dict(p=[True])],
        ):
            with self.assertRaises(ValueError):
                solve_frontier(case, 0)
        for b, r in [(0, 1), (-1, None), (math.inf, None), (0, math.nan)]:
            with self.assertRaises(ValueError):
                solve_frontier([dict(p=[1])], b, r)
        for ref, aligned, b in [
            ([[0]], [[1, 2]], 0),
            ([[0]], [[1]], -1),
            ([[1]], [[0], [1]], 0),
            ([[1, -5000]], [[1, 1]], 0),
        ]:
            with self.assertRaises(ValueError):
                bellman_frontier(ref, aligned, b)
