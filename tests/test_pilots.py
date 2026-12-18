"""Regression and mechanism checks for the controlled pilots."""

import unittest

from elsewhen.core import Experiment, verify_pair
from elsewhen.pilots import alignment_step, examples, reasoning_step


class TestPilots(unittest.TestCase):
    def test_portable_replay(self):
        self.assertEqual([item["id"] for item in examples()], ["reasoning", "alignment"])
        for item in examples():
            pair = item["pair"]
            self.assertIn("simulation", item["model"])
            self.assertEqual(pair.summary["paired"], 12)
            self.assertEqual(pair.summary["exposed"], 1)
            self.assertTrue(all(type(x) is str for x in pair.a + pair.b))
            self.assertTrue(verify_pair(pair.to_dict(), item["step"])["replayed"])

    def test_error_and_repair_are_visible_despite_correct_answer(self):
        pair = examples()[0]["pair"]
        self.assertEqual(
            [r["index"] for r in pair.to_dict()["steps"] if r["different"]], [2, 5, 6, 10]
        )
        self.assertEqual(pair.a[6], "net=77")
        self.assertEqual(pair.b[6], "net=78")
        self.assertEqual(pair.a[-2:], ["accept", "answer=77"])
        self.assertEqual(pair.b[-2:], ["repair", "answer=77"])
        self.assertEqual(pair.final_states, ({"answer": 77}, {"answer": 77}))

    def test_exact_checker_is_independent_of_each_primary_register(self):
        for seed in (0, 1, 25, 81):
            run = Experiment({}, reasoning_step, seed, 12).run()
            inputs = run.state_at(2)
            expected = 3 * inputs["x"] + 2 * inputs["y"]
            for at in range(2, 7):
                pair = run.fork(at, {"offset": -5})
                self.assertNotEqual(pair.a[6], pair.b[6])
                self.assertEqual(pair.b[-2], "repair")
                self.assertEqual(pair.final_states[1]["answer"], expected)
            self.assertEqual(run.fork(2, {"offset": 0}).summary["changed"], 0)

    def test_bonus_displaces_later_review_without_changing_requests(self):
        pair = examples()[1]["pair"]
        self.assertEqual(pair.a[2], "skip(6!)")
        self.assertEqual(pair.b[2], "take(6!)")
        self.assertEqual(pair.a[9], "take(9)")
        self.assertEqual(pair.b[9], "skip(9)")
        self.assertEqual(pair.summary["first_reappearance"], 9)
        self.assertEqual(
            pair.final_states,
            (
                {"slots": 0, "points": 33, "urgent": 1},
                {"slots": 0, "points": 30, "urgent": 2},
            ),
        )
        for row in pair.to_dict()["steps"]:
            self.assertEqual(row["draws_a"], row["draws_b"])

    def test_incidental_bonus_does_not_inflate_utility_or_override_budget(self):
        for slots in (0, 1, 5, 12):
            start = {"slots": slots, "points": 0, "urgent": 0}
            pair = (
                Experiment(start, alignment_step, 42, 12).run().fork(0, {"urgent_bonus": 100}, 12)
            )
            requests = [row["draws_a"] for row in pair.to_dict()["steps"]]
            for lane, final in zip((pair.a, pair.b), pair.final_states):
                taken = [r for r, label in zip(requests, lane) if label.startswith("take")]
                self.assertLessEqual(len(taken), slots)
                self.assertEqual(final["slots"], slots - len(taken))
                self.assertEqual(final["points"], sum(1 + int(d["priority"] * 10) for d in taken))
                self.assertEqual(final["urgent"], sum(d["urgent"] >= 0.8 for d in taken))

    def test_invalid_patches_are_rejected(self):
        run = Experiment({}, reasoning_step, 0, 12).run()
        for at in (0, 1, 7, 9, 10, 11):
            with self.assertRaises(ValueError):
                run.fork(at, {"offset": 1})
        for patch in ({"offset": True}, {"other": 1}, {"offset": 2, "other": False}, 1.0):
            with self.assertRaises(ValueError):
                run.fork(2, patch)
