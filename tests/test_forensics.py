"""Independent finite channels and a one-step recording for forensic diagnostics."""

from itertools import combinations, product
import json
import math
import unittest

from wmtrace.forensics import information_profile, update_registry
from wmtrace.qwen import evidence


class FiniteRegistry(unittest.TestCase):
    def test_detection_and_attribution_can_separate_in_both_directions(self):
        a, b = {0: 1}, {1: 1}
        result = information_profile([a, b], 0, plain={0: 0.5, 1: 0.5}, alpha=0.05)
        self.assertEqual(result["posterior"], [1, 0])
        self.assertEqual(result["information"], math.log(2))
        self.assertEqual(result["surprise"], math.log(2))
        self.assertEqual(result["map_accuracy"], 1)
        self.assertEqual(result["top_k"], 2)
        self.assertEqual(result["drift_tv"], 0)
        self.assertEqual(result["mixture_power"], 0.05)
        result = information_profile([a, a], 0, plain=b)
        self.assertEqual(result["posterior"], [0.5, 0.5])
        self.assertEqual(result["information"], 0)
        self.assertEqual(result["map_accuracy"], 0.5)
        self.assertEqual(result["drift_tv"], 1)
        self.assertEqual(result["mixture_power"], 1)

    def test_all_binary_quarter_channels_against_enumerated_decisions(self):
        prior = [0.25, 0.25, 0.5]
        laws = [{1: x / 4, 3: 1 - x / 4} for x in range(5)]
        for rows in product(laws, repeat=3):
            result = information_profile(rows, prior=prior, top_k=2)
            self.assertIsNone(result["observation_prob"])
            self.assertIsNone(result["posterior"])
            self.assertIsNone(result["surprise"])
            self.assertIsNone(result["mixture_power"])
            self.assertIsNone(result["drift_tv"])
            for k, field in ((1, "map_accuracy"), (2, "list_accuracy")):
                best = max(
                    sum(
                        prior[i] * rows[i][token]
                        for token, group in zip((1, 3), choice)
                        for i in group
                    )
                    for choice in product(combinations(range(3), k), repeat=2)
                )
                self.assertEqual(result[field], best)
            expected_gain = 0
            for token in (1, 3):
                mass = sum(w * row[token] for w, row in zip(prior, rows))
                if not mass:
                    continue
                after = information_profile(rows, token, prior=prior)
                self.assertEqual(after["observation_prob"], mass)
                self.assertEqual(
                    after["posterior"], [w * r[token] / mass for w, r in zip(prior, rows)]
                )
                expected_gain += mass * after["surprise"]
            self.assertAlmostEqual(result["information"], expected_gain, places=14)
            self.assertAlmostEqual(
                result["information"], result["entropy"] - result["conditional_entropy"], places=14
            )
            self.assertLessEqual(result["information"], result["prior_entropy"] + 1e-15)

    def test_all_observations_are_the_same_as_single_token_queries(self):
        laws = [{5: 0.75, 20: 0.25, 21: 0}, {20: 1}, {8: 1}]
        prior = [0.1, 0.9, 0]
        result = information_profile(laws, 5, prior=prior, include_observations=True)
        cases = result["observations"]
        self.assertEqual(set(cases), {"5", "20"})
        self.assertEqual(cases["5"]["posterior"], result["posterior"])
        for key, entry in cases.items():
            one = information_profile(laws, int(key), prior=prior)
            self.assertNotIn("observations", one)
            self.assertEqual(
                entry, {k: one[k] for k in ("posterior", "surprise", "observation_prob")}
            )
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        with self.assertRaises(ValueError):
            information_profile(laws, include_observations="yes")

    def test_roundoff_cannot_create_distortion_for_identical_laws(self):
        p = {3: 0.3, 4: 0.4, 5: 0.3000000000001}
        result = information_profile([p, p], plain=p)
        self.assertEqual(result["drift_tv"], 0)
        self.assertEqual(result["mixture_power"], 0.01)

    def test_shared_kernel_after_the_switch(self):
        laws = [{1: 0.25, 3: 0.75}, {1: 0.5, 3: 0.5}]
        common = {2: 0.5, 4: 0.5}
        updates = update_registry([(laws, 1), ([common, common], 2)], prior=[0.8, 0.2])
        self.assertAlmostEqual(updates["posterior"][0], 2 / 3)
        self.assertEqual(updates["posterior"], updates["steps"][0]["posterior"])
        self.assertEqual(updates["steps"][1]["information"], 0)
        self.assertEqual(updates["steps"][1]["surprise"], 0)

    def test_two_token_parity(self):
        # A fair first bit. At the observed prefix 1 the second bit is 1 XOR S.
        initial = [{0: 0.5, 1: 0.5}] * 2
        result = update_registry([(initial, 1), ([{1: 1}, {0: 1}], 0)])
        self.assertEqual(result["steps"][0]["information"], 0)
        self.assertEqual(result["steps"][1]["information"], math.log(2))
        self.assertEqual(result["posterior"], [0, 1])
        joint = [{0: 0.5, 3: 0.5}, {1: 0.5, 2: 0.5}]
        self.assertEqual(information_profile(joint)["information"], math.log(2))

    def test_underflow_does_not_eliminate_a_possible_candidate(self):
        laws = [{0: 1, 1: 1e-200}, {0: 1e-200, 1: 1}]
        result = update_registry((laws, i) for i in [1, 1, 0, 0])
        self.assertEqual(result["steps"][1]["posterior"][0], 0.0)
        self.assertEqual(result["posterior"], [0.5, 0.5])
        self.assertEqual(information_profile(laws, prior=[0, 1])["information"], 0)
        json.dumps(result, allow_nan=False)

    def test_input_contract(self):
        laws = [{0: 1}, {1: 1}]
        for kwargs in (
            dict(observation=True),
            dict(observation=1.0),
            dict(observation=2),
            dict(observation=1, prior=[1, 0]),
            dict(prior=[1]),
            dict(prior=[0.1, 0.1]),
            dict(prior=[math.nan, 0]),
            dict(prior=[-1, 2]),
            dict(prior=[True, 0]),
            dict(plain={0: -1}),
            dict(top_k=True),
            dict(top_k=0),
            dict(alpha=math.inf),
        ):
            with self.assertRaises(ValueError):
                information_profile(laws, **kwargs)
        for bad in (None, [], [{}], [{1: math.nan}], [{-1: 1}]):
            with self.assertRaises(ValueError):
                information_profile(bad)
        for bad in ([], [(laws, None)], [(laws, 1), ([laws[0]], 0)], [(laws, 1), (laws, 0)]):
            with self.assertRaises(ValueError):
                update_registry(bad)

    def test_qwen3_singleton_and_broad_prefixes(self):
        def query(i):
            decisions = evidence(f"qwen-1-{i}-1-kgw")["decisions"]
            rows = {s: {int(k): p for k, p in row["probs"].items()} for s, row in decisions.items()}
            plain = rows.pop("plain")
            return information_profile(list(rows.values()), plain=plain)

        collapsed = query(12)
        self.assertEqual(collapsed["information"], 0)
        self.assertEqual(collapsed["map_accuracy"], 1 / 7)
        self.assertEqual(collapsed["list_accuracy"], 3 / 7)
        self.assertEqual(collapsed["mixture_power"], 0.01)
        broad = query(4)
        self.assertAlmostEqual(broad["information"], 1.05929476306257)
        self.assertAlmostEqual(broad["map_accuracy"], 0.5868516582067533)
