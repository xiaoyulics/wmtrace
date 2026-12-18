"""Independent full-vocabulary checks for compressed counterfactual sampling."""

import json
import math
import random
import unittest
from importlib.util import find_spec

from wmtrace.race import Policy, compress, make_noise, race


def reference(logits, colors, noise, p):
    """Naive full-vocabulary oracle for small test distributions."""
    scores = {
        token: (value + (p.bias if colors[token] else 0)) / p.temperature
        for token, value in enumerate(logits)
        if value != -math.inf
    }
    ranked = sorted(scores, key=lambda i: (-scores[i], i))[: p.top_k]
    exp = {i: math.exp(scores[i]) for i in ranked}
    normalizer = math.fsum(exp.values())
    if p.top_p < 1:
        for end in range(1, len(ranked) + 1):
            if math.fsum(exp[i] for i in ranked[:end]) / normalizer >= p.top_p:
                ranked = ranked[:end]
                break
    normalizer = math.fsum(exp[i] for i in ranked)
    probs = {i: exp[i] / normalizer for i in ranked}
    winner = min(ranked, key=lambda i: (-(scores[i] + noise[i]), i))
    return winner, probs


class ReplayTests(unittest.TestCase):
    def test_policy(self):
        Policy(0, 0.1, 1, 1)
        Policy(8, 3, 256, 0.00001)
        for field, bad in {
            "bias": (-0.1, 8.01, math.inf, math.nan, True),
            "temperature": (-1, 0, 0.099, 3.1, math.nan, True),
            "top_k": (0, 257, 3.0, True),
            "top_p": (0, -1, 1.01, math.nan, True),
        }.items():
            for value in bad:
                with self.assertRaises(ValueError):
                    Policy(**{field: value})

    def test_ties_and_exact_cutoffs(self):
        rows = [[i, 0, i % 2, 0] for i in [8, 9, 6, 4, 7, 5]]
        s = race(rows, Policy(0, 1, 4, 0.5))
        self.assertEqual(list(s["probs"].items()), [(4, 0.5), (5, 0.5)])
        self.assertEqual(s["winner"], 4)
        self.assertEqual(s["entropy"], 1.0)
        self.assertEqual(s["green_mass"], 0.5)
        self.assertAlmostEqual(s["logprob"], math.log(0.5))
        self.assertEqual(list(race(rows, Policy(0, 1, 4, 1))["probs"]), [4, 5, 6, 7])
        self.assertEqual(race(rows, Policy(2, 1, 1, 1))["winner"], 5)

    def test_noise_is_coupled_by_id_after_truncation(self):
        rows = [[11, 2.0, 0, 0.0], [12, 1.0, 1, 0.9], [13, -2.0, 0, 100.0]]
        self.assertEqual(race(rows, Policy(0, 1, 2, 1))["winner"], 11)
        self.assertEqual(race(rows, Policy(2, 1, 2, 1))["winner"], 12)
        self.assertEqual(race(rows, Policy(0, 1, 3, 1))["winner"], 13)
        s = race(rows, Policy(0, 1, 3, 0.9))
        self.assertEqual(s["winner"], 11)
        self.assertNotIn(13, s["probs"])
        self.assertEqual(s, race(reversed(rows), Policy(0, 1, 3, 0.9)))

    def test_extreme_scores_and_invalid_input(self):
        s = race([[1, 5000, 1, 0], [2, -5000, 0, 0]], Policy(top_p=1))
        self.assertEqual(s["probs"], {1: 1, 2: 0})
        self.assertEqual(s["logprob"], 0)
        self.assertEqual(s["entropy"], 0)
        for rows in ([], [[4, 0, 0, 0]] * 2, [[2, 0, 2, 3]], [[3, 4, 1, math.nan]]):
            with self.assertRaises(ValueError):
                race(rows, Policy())


@unittest.skipUnless(find_spec("torch"), "install torch for capture tests")
class CaptureTests(unittest.TestCase):
    def test_compressed_race_vs_full_vocabulary(self):
        import torch

        rng = random.Random(991)
        for iteration in range(16):
            n = 183
            # Rounded logits exercise frequent ties at the capacity boundary.
            x = torch.tensor([rng.randrange(-10, 10) / 4 for _ in range(n)], dtype=torch.float32)
            x[9] = -math.inf
            green = torch.tensor([rng.random() < (iteration / 15) for _ in range(n)])
            noise = make_noise(n, seed=13, step=iteration)
            rows = json.loads(json.dumps(compress(x, green, noise, 20), allow_nan=False))
            self.assertLessEqual(len(rows), 40)
            self.assertEqual(rows, sorted(rows, key=lambda r: (-r[1], r[0])))
            for policy in (
                Policy(0, 0.1, 1, 1),
                Policy(0, 1, 20, 1),
                Policy(2, 0.8, 12, 0.929),
                Policy(8, 3, 20, 0.273),
                Policy(0.75, 1.2, 20, 0.991),
            ):
                w, probs = reference(x.tolist(), green.tolist(), noise.tolist(), policy)
                s = race(rows, policy)
                self.assertEqual(w, s["winner"])
                self.assertEqual(list(probs), list(s["probs"]))
                for i in probs:
                    self.assertAlmostEqual(probs[i], s["probs"][i], places=13)
                self.assertAlmostEqual(s["logprob"], math.log(probs[w]), places=12)
                self.assertAlmostEqual(s["entropy"], -sum(v * math.log2(v) for v in probs.values()))
                self.assertAlmostEqual(s["green_mass"], sum(probs[i] for i in probs if green[i]))

    def test_noise_is_position_addressed_and_rng_isolated(self):
        import torch

        before = torch.get_rng_state()
        a = make_noise(1000, 1223, 14)
        self.assertFalse(torch.equal(a, make_noise(1000, 1223, 13)))
        self.assertFalse(torch.equal(a, make_noise(1000, 1224, 14)))
        self.assertTrue(torch.equal(a, make_noise(1000, 1223, 14)))
        self.assertEqual(a.dtype, torch.float64)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_invalid_capture(self):
        import torch

        x = torch.tensor([1.0, 2.0], dtype=torch.float32)
        g = torch.tensor([True, False])
        u = make_noise(2, 0, 0)
        for args in (
            (x, g, u, 0),
            (x[None], g, u, 1),
            (x, g[:1], u, 1),
            (x, g.int(), u, 1),
            (x, g, u.float(), 1),
            (torch.full_like(x, -math.inf), g, u, 1),
            (torch.full_like(x, math.nan), g, u, 1),
        ):
            with self.assertRaises(ValueError):
                compress(*args)
        with self.assertRaises(ValueError):
            make_noise(10, 42, -1)
