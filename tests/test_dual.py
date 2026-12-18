import json
import math
import random
import unittest

from wmtrace.dual import DualTrace, delete, records, regroup, rewrite


class TestDualTrace(unittest.TestCase):
    def setUp(self):
        self.keys = b"example selection", b"example tally"
        self.t = DualTrace(*self.keys)

    def run_task(self, n=6, *, admissible=True, tally=True):
        groups = []
        for i in range(n):
            action = self.t.select({"A": 4, "B": 1, "C": 2}, groups[-1] if groups else None)
            groups.append(self.t.group("q.β", i, action, "obs", admissible=admissible, tally=tally))
        return {"qid": "q.β", "groups": groups, "effective": [True] * n}

    def test_profile_vector(self):
        task = self.run_task()
        ds = self.t.detect([task])
        self.assertEqual([g["action"] for g in task["groups"]], list("CBAAAA"))
        self.assertEqual([r["k"] for r in ds["rows"]], [2, 2, 1, 2, 1, 1])
        self.assertEqual(ds["selection"]["n"], 5)
        self.assertFalse(ds["rows"][-1]["selection_used"])
        self.assertAlmostEqual(ds["selection"]["x"], 4.3722000022425345)
        self.assertAlmostEqual(ds["selection"]["p"], 0.5565206685272234)
        self.assertEqual(ds["tally"]["n"], 6)
        self.assertEqual(ds["tally"]["p"], 1 / 64)
        self.assertAlmostEqual(ds["tally"]["z"], math.sqrt(6))
        self.assertEqual(ds["p"], 1 / 32)
        self.assertFalse(ds["reject"])
        self.assertTrue(self.t.detect([task], alpha=1 / 32)["reject"])
        self.assertNotIn("rows", self.t.detect([task], details=False))

    def test_race(self):
        # For weights 1, 2, 4 the probability of the first two actions is 3/7.
        wins = 0
        tally_ones = 0
        for i in range(2000):
            key = i.to_bytes(4, "big")
            t = DualTrace(key, b"tally" + key)
            wins += t.select({"a": 1, "b": 2, "c": 4}) != "c"
            tally_ones += t.target("task", 0) == 1
        self.assertAlmostEqual(wins / 2000, 3 / 7, delta=0.05)
        self.assertAlmostEqual(tally_ones / 2000, 0.5, delta=0.05)
        self.assertEqual(self.t.select({"x": 0, "y": 1e-320}), "y")
        self.assertEqual(self.t.select({"b": 0, "a": 0}), self.t.select({"a": 1, "b": 1}))
        self.assertEqual(self.t.select({"x": 0.2, "y": 0.8}), self.t.select({"y": 4, "x": 1}))

    def test_ablation_and_admissibility(self):
        first = self.run_task(admissible=False)
        second = self.run_task(tally=False)
        self.assertEqual(first, second)
        self.assertTrue(all(g["observations"] == ["obs"] for g in first["groups"]))
        score = self.t.detect([first])
        self.assertEqual(score["tally"]["n"], 6)
        self.assertEqual(score["tally"]["x"], 3)
        self.assertEqual(score["tally"]["p"], (20 + 15 + 6 + 1) / 64)
        weights = {"a": 0.3, "b": 0.7}
        other = DualTrace(b"other", b"keys")
        self.assertEqual(
            self.t.select(weights, selection=False, rng=random.Random(2)),
            other.select(weights, selection=False, rng=random.Random(2)),
        )

    def test_global_channel_specific_deduplication(self):
        a = self.run_task(1)
        b = {**a, "qid": "another"}
        c = rewrite(a, {0: "other"})
        score = self.t.detect([a, b, c, a])
        self.assertEqual(score["effective"], 4)
        self.assertEqual(score["selection"]["n"], 2)
        self.assertEqual(score["tally"]["n"], 2)
        self.assertEqual(
            [(r["selection_used"], r["tally_used"]) for r in score["rows"]],
            [(True, True), (False, True), (True, False), (False, False)],
        )
        x = score["selection"]["x"]
        self.assertAlmostEqual(score["selection"]["p"], (1 + x) * math.exp(-x))
        self.assertEqual(score["p"], min(1, 2 * score["selection"]["p"], 2 * score["tally"]["p"]))

    def test_trusted_eligibility_and_log_replay(self):
        task = self.run_task()
        tagged = records(task["groups"])
        for r in tagged:
            r.update(index=99, k=42, effective=False, phi=9999, target=7)
        self.assertEqual(regroup(tagged), task["groups"])
        trusted = {"qid": task["qid"], "records": tagged, "effective": [False] + [True] * 5}
        replay = self.t.detect([trusted])
        full = self.t.detect([task])
        self.assertEqual(replay["rows"][1:], full["rows"][1:])
        self.assertEqual(replay["effective"], 5)
        self.assertFalse(replay["rows"][0]["selection_used"])
        self.assertFalse(replay["rows"][0]["tally_used"])
        tagged.pop(0)
        with self.assertRaises(ValueError):
            self.t.detect([trusted])

    def test_rewrite_and_deletion(self):
        task = self.run_task()
        original = self.t.detect([task])
        changed = rewrite(task, {1: "other"})
        changed["groups"][0]["observations"][1] = "new text"
        rewritten = self.t.detect([changed])
        self.assertEqual(rewritten["tally"], original["tally"])
        self.assertEqual(
            [
                i
                for i, (a, b) in enumerate(zip(original["rows"], rewritten["rows"]))
                if a["phi"] != b["phi"]
            ],
            [1, 2],
        )
        changed = rewrite(task, {})
        changed["groups"][0]["observations"].pop()
        damaged = self.t.detect([changed])
        self.assertEqual(damaged["tally"]["x"], 5)
        self.assertEqual(damaged["rows"][0]["phi"], original["rows"][0]["phi"])
        self.assertNotEqual(damaged["rows"][1]["phi"], original["rows"][1]["phi"])
        self.assertEqual(damaged["rows"][2:], original["rows"][2:])
        other = DualTrace(*self.keys, coupled=False)
        self.assertEqual(other.detect([task])["selection"], other.detect([changed])["selection"])
        self.assertEqual(self.t.detect([task]), original)
        self.assertEqual(delete(task, 0, 17), task)
        self.assertEqual(delete(task, 0.5, 17), delete(task, 0.5, 17))
        erased = delete(task, 1, 17)
        self.assertEqual(regroup(records(erased["groups"])), erased["groups"])
        self.assertEqual(self.t.detect([erased])["tally"]["x"], 0)
        self.assertEqual(self.t.detect([erased])["tally"]["p"], 1)
        erased["groups"][0]["observations"] = ["1", "2", "3"]
        self.assertEqual(self.t.detect([erased])["tally"]["p"], 1)

    def test_empty_and_long_pools(self):
        score = self.t.detect([])
        self.assertIsNone(score["selection"]["z"])
        self.assertEqual(score["tally"]["p"], 1)
        self.assertFalse(score["reject"])
        score = self.t.detect([self.run_task(2048)])
        self.assertEqual(score["tally"]["p"], 0)
        self.assertAlmostEqual(score["log_p"], -2047 * math.log(2))
        self.assertTrue(score["reject"])
        json.dumps(score, allow_nan=False)

    def test_reject_invalid_inputs(self):
        for weights in ({}, {"": 1}, {"a": -1}, {"a": float("nan")}, {"a": float("inf")}):
            with self.assertRaises(ValueError):
                self.t.select(weights)
        task = self.run_task()
        for bad in ([], [True] * 5, [1] * 6, None):
            with self.assertRaises(ValueError):
                self.t.detect([{**task, "effective": bad}])
        with self.assertRaises(ValueError):
            self.t.detect([{**task, "records": []}])
        with self.assertRaises(ValueError):
            self.t.detect([task], alpha=0)
        with self.assertRaises(ValueError):
            self.t.select({"a": 1}, selection=False)
        with self.assertRaises(ValueError):
            DualTrace(b"same", b"same")
        with self.assertRaises(ValueError):
            self.t.group("task", -1, "call", "observation")
        with self.assertRaises(ValueError):
            rewrite(task, {8: "new"})
        with self.assertRaises(ValueError):
            delete(task, 2, 123)
