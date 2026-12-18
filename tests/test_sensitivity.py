"""Small probability tables and observed paths need no model or torch."""

import unittest

from wmtrace import sensitivity


def example():
    plan = dict(
        models=["a", "b"],
        prompts=["one", "two"],
        seeds=[0, 1, 2, 3],
        positions=[0, 3],
        source="plain",
        targets=["red", "blue"],
        horizon=5,
    )
    return dict(schema="wmtrace.study/1", plan=plan, trials=[], skipped=[])


def add(study, pattern, seed, *, target="red", model="a", prompt="one", at=0):
    # Only the first pair needs the retained candidate rows. Token 1 is shared.
    steps = [dict(a=dict(id=1), b=None if x == "-" else dict(id=int(x == "0"))) for x in pattern]
    step = steps[0]
    step["sampling"] = dict(temperature=1, top_k=2, top_p=1)
    step["a"]["rows"] = [[1, 0, 0, 1], [2, 0, 0, 0]]
    step["b"]["rows"] = [[0, 0, 0, 2 if pattern[0] == "1" else 0], [1, 0, 0, 1]]
    study["trials"].append(
        dict(model=model, prompt=prompt, seed=seed, at=at, target=target, steps=steps)
    )
    return step


class Sensitivity(unittest.TestCase):
    def test_shared_race_probability_differs_from_tv_and_realized_frequency(self):
        study = example()
        add(study, "10101", 0)
        add(study, "10---", 1)
        add(study, "00000", 2)
        add(study, "111", 3)
        red, blue = sensitivity(study)
        self.assertEqual([red["target"], blue["target"]], ["red", "blue"])
        self.assertEqual(red["n"], 4)
        self.assertEqual(red["flipped"], 3)
        self.assertEqual(red["flip_rate"], 0.75)
        # A chooses among {1, 2}, B among {0, 1}. The winners agree only when
        # token 1 has the largest of three iid Gumbels.
        self.assertAlmostEqual(red["expected_flip"], 2 / 3)
        self.assertEqual(red["tv"], 0.5)
        self.assertEqual(red["indices"], [0, 1, 2, 3])
        self.assertEqual(red["reappeared_indices"], [0])
        self.assertEqual(red["reappeared"], 1)
        self.assertEqual(red["complete"], 2)
        self.assertEqual(red["unresolved"], 2)
        self.assertEqual(red["mean_differences"], 1.5)
        self.assertEqual(blue["n"], 0)
        self.assertEqual(blue["indices"], [])
        for key in ("flip_rate", "expected_flip", "tv", "mean_differences"):
            self.assertIsNone(blue[key])

    def test_nucleus_changes_the_support(self):
        study = example()
        step = add(study, "0", 0)
        step["sampling"]["top_p"] = 0.6
        step["a"]["rows"][0][2] = 2
        step["b"]["rows"][1][2] = 1
        other = add(study, "1", 0, target="blue")
        other["sampling"]["top_p"] = 0.5
        red, blue = sensitivity(study)
        for row, value in ((red, 0), (blue, 1)):
            self.assertEqual(row["expected_flip"], value)
            self.assertEqual(row["tv"], value)
            self.assertEqual(row["complete"], 0)
            self.assertIsNone(row["mean_differences"])

    def test_exact_filters_preserve_absolute_indices(self):
        study = example()
        add(study, "00000", 0)
        add(study, "1001-", 1, model="b", at=3, prompt="two")
        add(study, "11111", 2, model="b", at=3, prompt="two")
        add(study, "00000", 1, model="b", at=3)
        add(study, "00000", 1, model="b", prompt="two")
        add(study, "00000", 1, at=3, prompt="two")
        red, _ = sensitivity(study, model="b", prompt="two", at=3, seed=1)
        self.assertEqual(red["indices"], [1])
        self.assertEqual(red["reappeared_indices"], [1])
        self.assertEqual(red["unresolved"], 1)
        self.assertEqual(red["complete"], 0)
        self.assertIsNone(red["mean_differences"])

    def test_reject_unknown_coordinates_and_duplicates(self):
        study = example()
        for option in (dict(seed=False), dict(at=0.0), dict(model="c"), dict(prompt="missing")):
            with self.subTest(option=option), self.assertRaises(ValueError):
                sensitivity(study, **option)
        with self.assertRaises(ValueError):
            sensitivity({})
        add(study, "11111", 1)
        add(study, "11111", 1)
        with self.assertRaisesRegex(ValueError, "twice"):
            sensitivity(study)
