"""Witness test fixtures contain only the paired rows used by the search."""

import json
import unittest

from wmtrace import load_study
from wmtrace.curves import _tv
from wmtrace.witness import witnesses


def panel():
    return dict(
        schema="wmtrace.study/1",
        plan=dict(
            models=["m"],
            seeds=[1, 2],
            prompts=["secret"],
            positions=[2],
            targets=["red", "blue", "green"],
            horizon=5,
        ),
        trials=[],
    )


def add(s, pattern, target="red", seed=1, delta=0.2):
    # 'x' is a different ID, '=' identical distributions, '.' same ID
    # with slightly different probabilities, '-' unpaired after EOS.
    steps = []
    for j, c in enumerate(pattern):

        def side(logit):
            return dict(id=int(logit > 0), rows=[[0, 0, 0, 0], [1, -1, logit, 0]])

        a = side(-1)
        b = None if c == "-" else side(delta if c == "x" else -1 if c == "=" else -1 + 1e-13)
        steps.append(dict(a=a, b=b, sampling=dict(temperature=1, top_k=2, top_p=1)))
    s["trials"].append(
        dict(model="m", prompt="secret", seed=seed, at=2, target=target, steps=steps)
    )


class WitnessTests(unittest.TestCase):
    def test_eligibility_needs_mismatch_premise_and_followup(self):
        s = panel()
        add(s, "=====")
        add(s, "xxxx=", "blue")
        add(s, "x=---", "green")
        self.assertEqual(witnesses(s)["status"], "no_eligible_cases")
        add(s, "xxx==", seed=2)
        report = witnesses(s)
        self.assertEqual(report["eligible"], 1)
        self.assertEqual(report["status"], "no_violation_observed")
        self.assertEqual(report["examples"], [])

    def test_exact_equality_and_distinct_denominators(self):
        s = panel()
        add(s, "x..xx")
        add(s, "x.=xx", "blue")
        add(s, "x=x=x", "green")
        a = witnesses(s, limit=1)
        self.assertEqual((a["eligible"], a["violations"], len(a["examples"])), (3, 3, 1))
        self.assertEqual(a["examples"][0]["trial"], 0)
        b = witnesses(s, claim="identical_distribution_absorbs")
        self.assertEqual((b["eligible"], b["violations"]), (2, 2))
        row = b["examples"][0]
        self.assertEqual(
            (row["trial"], row["witness_lag"], row["lag"], row["matching_run"]), (1, 2, 3, 2)
        )
        self.assertEqual(b["examples"][1]["lag"], 2)
        self.assertNotIn("secret", json.dumps(b))

    def test_strict_same_cell_comparisons_and_first_forced_deficit(self):
        s = panel()
        add(s, "xxxxx", "red", delta=0.1)
        add(s, "x....", "blue", delta=1)
        add(s, "x=---", "green", delta=2)
        add(s, "xxxxx", "red", seed=2, delta=0.1)
        add(s, "x....", "blue", seed=2, delta=0.1)
        report = witnesses(s, claim="stronger_tv_wins")
        self.assertEqual((report["eligible"], report["violations"]), (1, 1))
        row = report["examples"][0]
        self.assertEqual(
            (row["trial"], row["reference_trial"], row["deficit"], row["lag"]), (1, 0, 4, 3)
        )
        self.assertGreater(row["tv"], row["reference_tv"])
        self.assertEqual(witnesses(s, claim="stronger_tv_wins", target="red")["eligible"], 0)

    def test_filters_bounds_and_duplicate_detection(self):
        s = panel()
        add(s, "xx=xx", seed=2)
        add(s, "x===x")
        case = witnesses(s, model="m", seed=1, at=2, target="red", prompt="secret")["examples"][0]
        self.assertEqual(case["trial"], 1)
        self.assertEqual(case["delay"], 3)
        for args in (
            dict(claim="other"),
            dict(model="bad"),
            dict(seed=True),
            dict(at=2.0),
            dict(prompt="bad"),
            dict(target="none"),
            dict(limit=True),
            dict(limit=0),
            dict(limit=21),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                witnesses(s, **args)
        add(s, "x===x")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            witnesses(s)

    def test_recorded_examples(self):
        s = load_study()
        expected = {
            "match_absorbs": (70, 69),
            "identical_distribution_absorbs": (22, 21),
            "stronger_tv_wins": (714, 72),
        }
        for claim, counts in expected.items():
            report = witnesses(s, claim=claim)
            self.assertEqual((report["eligible"], report["violations"]), counts)
            row = report["examples"][0]
            steps = s["trials"][row["trial"]]["steps"]
            if claim == "stronger_tv_wins":
                self.assertEqual(
                    (row["trial"], row["reference_trial"], row["deficit"]), (32, 35, 24)
                )
            else:
                self.assertEqual((row["trial"], row["lag"]), (105, 12))
                self.assertNotEqual(steps[12]["a"]["id"], steps[12]["b"]["id"])
                if claim == "identical_distribution_absorbs":
                    self.assertEqual(_tv(steps[row["witness_lag"]]), 0)
