"""Finite decision problems for the one-position detection and attribution limits."""

from itertools import product
import math
import unittest

from wmtrace.coupling import joint_draw
from wmtrace.detection import attribution_limit, detection_limit, summarize_limits


def _brute_power(p, q, alpha):
    # Extreme points of a box intersected with one budget half-space have at
    # most one fractional coordinate. Enumerate them without likelihood ratios.
    best = 0
    for fractional in range(3):
        a, b = (i for i in range(3) if i != fractional)
        for x, y in product((0, 1), repeat=2):
            remaining = alpha - x * p[a] - y * p[b]
            if remaining >= 0:
                z = min(1, remaining / p[fractional]) if p[fractional] else 1
                best = max(best, x * q[a] + y * q[b] + z * q[fractional])
    return best


class DetectionLimits(unittest.TestCase):
    def test_brute_force_all_three_token_quarter_laws(self):
        laws = [{0: i / 4, 1: j / 4, 2: (4 - i - j) / 4} for i in range(5) for j in range(5 - i)]
        for p, q, alpha in product(laws, laws, (0, 0.125, 0.375, 0.5, 1)):
            result = detection_limit(p, q, alpha=alpha, include_rule=True)
            rule = result["reject_probability"]
            self.assertTrue(all(0 <= prob <= 1 for prob in rule.values()))
            self.assertAlmostEqual(sum(p[i] * prob for i, prob in rule.items()), result["fpr"])
            self.assertAlmostEqual(sum(q[i] * prob for i, prob in rule.items()), result["power"])
            self.assertLessEqual(result["fpr"], alpha)
            self.assertAlmostEqual(result["power"], _brute_power(p, q, alpha), places=14)
            self.assertLessEqual(result["power"], alpha + result["tv"])
            self.assertGreaterEqual(result["shared_switch"] + 1e-15, result["tv"])
            self.assertEqual(result["balanced_accuracy"], attribution_limit([p, q]))
            if alpha == 0:
                mismatch = math.fsum(m for (i, j), m in joint_draw(p, q).items() if i != j)
                self.assertAlmostEqual(result["shared_switch"], mismatch, places=14)

    def test_tied_ratios_randomize_as_a_group(self):
        p = {0: 0.125, 1: 0.25, 2: 0.5, 3: 0.125}
        q = {0: 0.25, 1: 0.5, 2: 0.125, 4: 0.125}
        r = detection_limit(p, q, alpha=0.1875, include_rule=True)
        self.assertEqual(r["reject_probability"], {0: 0.5, 1: 0.5, 4: 1})
        self.assertEqual(r["marked_only_mass"], 0.125)
        self.assertEqual(r["power"], 0.5)
        self.assertEqual(r["fpr"], 0.1875)
        self.assertEqual(r["tv"], 0.5)
        self.assertEqual(r["balanced_accuracy"], 0.75)
        reverse = dict(reversed(list(p.items())))
        self.assertEqual(r, detection_limit(reverse, q, alpha=0.1875, include_rule=True))
        self.assertEqual(detection_limit(p, q, alpha=0)["power"], 0.125)
        self.assertEqual(detection_limit(p, q, alpha=0.375)["power"], 0.875)
        # No power is gained by rejecting a token impossible under the alternative.
        saturated = detection_limit(p, q, alpha=1)
        self.assertEqual(saturated["fpr"], 0.875)
        self.assertEqual(saturated["power"], 1)

    def test_disjoint_support_is_free_and_equal_laws_have_no_advantage(self):
        p, q = {0: 1, 1: 0}, {1: 1, 0: 0}
        for alpha in (0, 0.01, 1):
            disjoint = detection_limit(p, q, alpha=alpha)
            self.assertEqual(disjoint["fpr"], 0)
            self.assertEqual(disjoint["power"], 1)
            self.assertEqual(disjoint["tv"], 1)
            self.assertEqual(disjoint["shared_switch"], 1)
            equal = detection_limit(p, {0: 1}, alpha=alpha)
            self.assertEqual(equal["power"], alpha)
            self.assertEqual(equal["balanced_accuracy"], 0.5)
            self.assertNotIn("reject_probability", equal)

    def test_shared_gumbel_disagreement_can_exceed_total_variation(self):
        result = detection_limit({0: 0.5, 1: 0.5}, {1: 0.5, 2: 0.5})
        self.assertEqual(result["tv"], 0.5)
        self.assertEqual(result["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(result["power"], 0.51)
        # A match requires token 1 to be the largest of three iid Gumbels.
        self.assertAlmostEqual(result["shared_switch"], 2 / 3)

    def test_common_suffix_kernel_cannot_increase_information(self):
        p, q = {0: 0.75, 1: 0.25}, {0: 0.25, 1: 0.5, 2: 0.25}

        def extend(law):
            # Encode the pair (first token i, binary continuation j) as 2i+j.
            joint = {}
            for i, weight in law.items():
                prob = (i + 1) / 4
                joint[2 * i], joint[2 * i + 1] = weight * prob, weight * (1 - prob)
            return joint

        for alpha in (0, 0.01, 0.125, 0.5, 1):
            first = detection_limit(p, q, alpha=alpha)
            full = detection_limit(extend(p), extend(q), alpha=alpha)
            for field in ("power", "tv", "balanced_accuracy", "marked_only_mass"):
                self.assertEqual(first[field], full[field])

    def test_known_key_and_hidden_key_mixture_are_different_experiments(self):
        p = {0: 0.5, 1: 0.5}
        for target in ({0: 1}, {1: 1}):
            self.assertEqual(detection_limit(p, target, alpha=0.125)["power"], 0.25)
        mixture = {0: 0.5, 1: 0.5}
        self.assertEqual(detection_limit(p, mixture, alpha=0.125)["power"], 0.125)

    def test_tiny_probabilities_do_not_erase_switches_or_overflow(self):
        p = {0: 5e-309, 1: 0.5, 2: 0.5}
        self.assertEqual(detection_limit(p, p)["shared_switch"], 0.0)
        tail = detection_limit({0: 1}, {0: 1, 1: 1e-25}, alpha=0)
        for key in ("shared_switch", "tv", "power", "marked_only_mass"):
            self.assertEqual(tail[key], 1e-25)

    def test_uniform_attribution_against_all_classifiers(self):
        laws = [{0: 0.5, 1: 0.5}, {1: 0.75, 2: 0.25}, {2: 1}]
        brute = max(
            sum(laws[arm].get(i, 0) for i, arm in enumerate(classifier)) / 3
            for classifier in product(range(3), repeat=3)
        )
        self.assertEqual(attribution_limit(laws), brute)
        self.assertEqual(attribution_limit([laws[0]] * 7), 1 / 7)
        self.assertEqual(attribution_limit([{0: 1}, {1: 1}, {2: 1}]), 1)
        self.assertEqual(attribution_limit([laws[0]]), 1)

    def test_rejects_invalid_laws_and_levels(self):
        p = {0: 1}
        for bad in (
            None,
            [],
            {},
            {0: 0},
            {0: 1.1},
            {0: 0.99},
            {0: 1, 1: -1e-16},
            {0: math.nan},
            {0: math.inf},
            {0: True},
            {0: "1"},
            {"0": 1},
            {0.0: 1},
            {False: 1},
            {-1: 1},
        ):
            for fn, args in (
                (detection_limit, (p, bad)),
                (detection_limit, (bad, p)),
                (attribution_limit, ([p, bad],)),
            ):
                with self.assertRaises(ValueError):
                    fn(*args)
        for bad in ([], None, p, ()):
            with self.assertRaises(ValueError):
                attribution_limit(bad)
        for alpha in (False, -1e-15, 1.001, None, "0.5", math.inf, math.nan):
            with self.assertRaises(ValueError):
                detection_limit(p, p, alpha=alpha)

    def test_summary_conditions_on_prompt_and_excludes_plain_from_attribution(self):
        model = {"index": 0, "model": "fixture", "arms": {"x": {}, "y": {}}}
        report = {"models": [model], "prompts": ["one", "two"], "seeds": [1, 2]}
        races = {}
        for i, seed, target in product(range(2), (1, 2), ("x", "y")):
            # Only x at prompt 0 has disjoint support. Pooling prompts would
            # hide the fact that a positive token identifies the first method.
            winner = 1 if target == "x" and i == 0 else i
            races[f"qwen-0-{i}-{seed}-{target}"] = {
                "a": [{"id": i, "prob": 1}, {"id": 2, "prob": 0}],
                "b": [{"id": winner, "prob": 1}],
            }
        out = summarize_limits({"report": report, "races": races}, alpha=0.25)
        self.assertEqual(out["schema"], "wmtrace.detection-limit/1")
        (result,) = out["models"]
        self.assertEqual([r["attribution"] for r in result["prompts"]], [1, 0.5])
        self.assertEqual(result["attribution"], 0.75)
        self.assertEqual(result["chance"], 0.5)
        self.assertEqual(result["arms"]["x"]["power"], 0.625)
        self.assertEqual(result["arms"]["x"]["fpr"], 0.125)
        self.assertEqual(result["arms"]["y"]["power"], 0.25)
