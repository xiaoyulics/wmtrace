"""Exact, model-free deletion checks against direct re-estimation."""

import json
import math
import unittest

from wmtrace.curves import curves
from wmtrace.influence import influence


def panel():
    p = dict(
        models=["M"],
        prompts=["secret A", "secret B", "secret C"],
        seeds=[3, 4],
        positions=[2],
        targets=["r", "b"],
        horizon=3,
    )
    trials = []
    for seed in p["seeds"]:
        for pos, prompt in enumerate(p["prompts"]):
            for target in p["targets"]:
                diff = (seed == 3) == (target == "r")
                steps = [
                    dict(a={"id": 0}, b={"id": 1}),
                    dict(a={"id": 0}, b={"id": int(diff)}),
                    dict(a={"id": 0}, b={"id": int(not diff)}),
                ]
                if pos == 2 and seed == 4 and target == "b":
                    steps = steps[:1]
                trials.append(
                    dict(model="M", prompt=prompt, at=2, seed=seed, target=target, steps=steps)
                )
    return dict(schema="wmtrace.study/1", plan=p, trials=trials)


class Influence(unittest.TestCase):
    def test_unequal_blocks_and_strict_reversal(self):
        s = panel()
        result = influence(s, target="r", reference="b", lag=1)
        self.assertEqual((result["n"], result["estimate"], result["clusters"]), (5, 0.2, 2))
        self.assertTrue(result["sign_reversal"])
        self.assertEqual((result["min_estimate"], result["max_estimate"]), (-1, 1))
        first, second = result["blocks"]
        self.assertEqual((first["n_removed"], first["n_without"], first["shift"]), (3, 2, -1.2))
        self.assertEqual((first["seed"], second["seed"]), (3, 4))
        self.assertEqual(first["example_trial"], 0)
        self.assertEqual(first["example_reference_trial"], 1)
        reverse = influence(s, target="b", reference="r", lag=1)
        self.assertTrue(reverse["sign_reversal"])
        self.assertEqual(reverse["blocks"][0]["shift"], 1.2)

    def test_cluster_labels_zero_and_privacy(self):
        s = panel()
        r = influence(s, target="r", reference="b", lag=1, cluster="prompt")
        self.assertNotIn("secret", json.dumps(r, allow_nan=False))
        self.assertFalse(r["sign_reversal"])
        self.assertEqual(r["min_estimate"], 0)
        self.assertEqual([v["prompt_index"] for v in r["blocks"]], [2, 0, 1])
        self.assertEqual(r["blocks"][0]["example_trial"], 4)
        # No definite direction to reverse when the original contrast is zero.
        zero = influence(s, target="r", reference="b", lag=1, prompt="secret A")
        self.assertEqual((zero["estimate"], zero["sign_reversal"]), (0, False))

    def test_exact_recomputation_under_filtering(self):
        s = panel()
        for axis in ["seed", "prompt"]:
            for options in [
                dict(model="M"),
                dict(reference="b"),
                dict(complete=True),
                dict(conditional=True, reference="b", metric="remaining", at=2),
            ]:
                opts = dict(cluster=axis, **options)
                r = influence(s, target="r", lag=1, **opts)
                for block in r["blocks"]:
                    k = (
                        block.get("seed")
                        if axis == "seed"
                        else s["plan"]["prompts"][block["prompt_index"]]
                    )
                    subset = dict(s, trials=[v for v in s["trials"] if v[axis] != k])
                    gold = curves(subset, reps=3, **opts)[1]
                    self.assertEqual(gold["n"], block["n_without"])
                    self.assertAlmostEqual(gold["estimate"], block["estimate_without"])
                    self.assertAlmostEqual(gold["estimate"] - r["estimate"], block["shift"])

    def test_distribution_gap(self):
        s = panel()
        for t in s["trials"]:
            for frame in t["steps"]:
                frame["sampling"] = dict(temperature=1, top_k=2, top_p=1)
                frame["a"]["rows"] = [[0, 0, 0, 0], [1, 0, 0, 0]]
                height = math.log(3) if t["target"] == "r" and t["seed"] == 4 else 0
                frame["b"]["rows"] = [[0, 0, height, 0], [1, 0, 0, 0]]
        r = influence(s, target="r", lag=1, metric="tv", reference="b")
        self.assertAlmostEqual(r["estimate"], 0.1)
        self.assertAlmostEqual(r["min_estimate"], 0)
        self.assertAlmostEqual(r["max_estimate"], 0.25)

    def test_empty_and_single_block(self):
        s = panel()
        one = influence(s, target="r", seed=3, lag=1)
        self.assertEqual(one["status"], "one_cluster")
        self.assertEqual(one["blocks"][0]["n_without"], 0)
        self.assertIsNone(one["blocks"][0]["estimate_without"])
        self.assertIsNone(one["blocks"][0]["shift"])
        self.assertIsNone(one["min_estimate"])
        empty = influence(s, target="r", seed=4, prompt="secret C", lag=1, reference="b")
        self.assertEqual((empty["status"], empty["n"], empty["blocks"]), ("empty", 0, []))
        self.assertFalse(empty["sign_reversal"])
        self.assertIsNone(empty["max_estimate"])

    def test_reject_invalid_queries(self):
        for overrides in [
            dict(target="absent"),
            dict(reference="r"),
            dict(lag=-1),
            dict(lag=True),
            dict(lag=3),
            dict(metric="other"),
            dict(cluster="model"),
            dict(bad=0),
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                influence(panel(), **dict({"target": "r", "lag": 0}, **overrides))
