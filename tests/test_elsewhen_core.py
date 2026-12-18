"""Model-free counterfactuals, checkpoint isolation and portable evidence."""

import hashlib
import json
import unittest

from elsewhen.core import Draws, Experiment, routing_example, routing_step, verify_pair


def _refresh_digest(data):
    data.pop("sha256")
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    data["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TestExperiment(unittest.TestCase):
    def test_delayed_reappearance_and_recovery(self):
        pair = routing_example().fork(at=2, intervention="detour")
        rows = pair.to_dict()["steps"]
        self.assertEqual(
            pair.sha256, "4393d5670a1f13daf354ea4fb8a895afff4d08eac0f1e8632ae63311005efb6d"
        )
        self.assertEqual([r["index"] for r in rows if r["different"]], [2, 8])
        self.assertEqual(
            [r["index"] for r in rows if r["state_a_sha256"] != r["state_b_sha256"]],
            list(range(2, 8)),
        )
        self.assertEqual(pair.a[2:9], ["north"] * 6 + ["east"])
        self.assertEqual(pair.b[2:9], ["east"] + ["north"] * 6)
        self.assertEqual(
            pair.summary,
            {
                "paired": 12,
                "changed": 2,
                "exposed": 1,
                "first": 2,
                "last": 8,
                "last_lag": 6,
                "reappeared": True,
                "first_reappearance": 8,
                "post_exposure_changed": 1,
            },
        )

    def test_addressable_common_draws(self):
        self.assertEqual(Draws(42, 0).uniform("east"), 0.46008348403055055)
        self.assertNotEqual(Draws(42, 1).uniform("east"), Draws(41, 1).uniform("east"))
        self.assertNotEqual(Draws(42, 0).uniform("east"), Draws(42, 1).uniform("east"))

        def step(state, i, draws, patch):
            labels = ["a", "b"] if patch is None else ["b", "extra", "a"]
            recorded = {k: draws.uniform(k) for k in labels}
            self.assertEqual(recorded["a"], draws.uniform("a"))
            return state, [recorded["a"], recorded["b"]]

        pair = Experiment({}, step, 42, 3).run().fork(0, True, 2)
        first = pair.to_dict()["steps"][0]
        self.assertEqual(set(first["draws_a"]), {"a", "b"})
        self.assertEqual(set(first["draws_b"]), {"a", "b", "extra"})
        self.assertEqual(pair.a, pair.b)
        self.assertTrue(verify_pair(pair.to_dict(), step)["replayed"])

    def test_fork_only_runs_suffix_and_restores_dynamics(self):
        calls = []

        def step(state, i, draws, patch):
            calls.append((i, patch))
            return state + (1 if patch is None else 2), state

        run = Experiment(0, step, 5, 5).run()
        self.assertEqual([run.state_at(i) for i in range(6)], list(range(6)))
        self.assertEqual(len(calls), 5)
        calls.clear()
        pair = run.fork(2, False, 2)
        self.assertEqual(calls, [(2, False), (3, False), (4, None)])
        self.assertEqual(pair.a, [0, 1, 2, 3, 4])
        self.assertEqual(pair.b, [0, 1, 2, 4, 6])
        self.assertEqual(pair.summary["first"], 3)
        self.assertEqual(pair.summary["post_exposure_changed"], 1)
        self.assertFalse(pair.summary["reappeared"])
        self.assertEqual(
            [r["exposed"] for r in pair.to_dict()["steps"]], [False, False, True, True, False]
        )

    def test_mutations_cannot_leak_between_snapshots(self):
        def step(state, i, draws, patch):
            state["history"].append(patch["actions"].pop() if patch else "-")
            return state, state

        start = {"history": []}
        experiment = Experiment(start, step, 0, 4)
        start["history"].append("external mutation")
        run = experiment.run()
        run.state_at(0)["history"].append("external mutation")
        run.state_at(1)["history"].clear()
        run.observations[0]["history"].clear()
        patch = {"actions": ["X"]}
        pair = run.fork(1, patch, 2)
        pair.b[1]["history"].clear()
        pair.to_dict()["steps"][2]["a"]["history"].clear()
        pair.final_states[1]["history"].clear()
        self.assertEqual(patch, {"actions": ["X"]})
        self.assertEqual(pair.b[1], {"history": ["-", "X"]})
        self.assertEqual(pair.b[3], {"history": ["-", "X", "X", "-"]})
        self.assertEqual(pair.final_states, (run.state_at(4), pair.b[3]))
        self.assertEqual(pair.a, run.observations)
        self.assertEqual(run.state_at(4), {"history": ["-"] * 4})
        self.assertEqual(run.state_at(0), {"history": []})
        self.assertEqual(pair, run.fork(1, patch, 2))

    def test_canonical_keys_and_type_sensitive_observations(self):
        def step(state, i, draws, patch):
            return state, 1 if patch is None else True

        first = Experiment({"b": [1], "a": "白"}, step, 22, 3)
        second = Experiment({"a": "白", "b": [1]}, step, 22, 3)
        pair = first.run().fork(0, 0)
        self.assertEqual(pair.sha256, second.run().fork(0, 0).sha256)
        self.assertEqual(pair.summary["changed"], 1)
        self.assertEqual(pair.summary["last_lag"], 0)

    def test_no_op_and_infeasible_interventions(self):
        run = routing_example()
        for pair in [run.fork(0, None), run.fork(11, "detour")]:
            self.assertEqual(pair.a, pair.b)
            self.assertEqual(pair.summary["exposed"], 1)
            self.assertEqual(pair.summary["changed"], 0)
            for field in ("first", "last", "last_lag", "first_reappearance"):
                self.assertIsNone(pair.summary[field])
            self.assertTrue(verify_pair(pair.to_dict(), routing_step)["verified"])

    def test_invalid_settings_and_windows(self):
        with self.assertRaises(TypeError):
            Experiment(None, None, 0, 1)
        for seed in (-1, 2**53, True, 0.0):
            with self.assertRaises(ValueError):
                routing_example(seed=seed)
        for horizon in (-1, 0, False, 1.5):
            with self.assertRaises(ValueError):
                routing_example(horizon=horizon)
        for label in ("", None, 1):
            with self.assertRaises(ValueError):
                Draws(0, 0).uniform(label)
        run = routing_example(horizon=4)
        for at, duration in ((-1, 1), (4, 1), (True, 1), (3, 2), (1, 0), (0, False)):
            with self.assertRaises(ValueError):
                run.fork(at, None, duration)
        for i in (-1, 5, True):
            with self.assertRaises(ValueError):
                run.state_at(i)

    def test_only_json_crosses_transition_boundaries(self):
        cycle = []
        cycle.append(cycle)
        for bad in ({1: "x"}, (), {"x"}, float("nan"), float("inf"), cycle, "\ud800"):
            with self.assertRaises(ValueError):
                Experiment(bad, routing_step, 0, 1)
            with self.assertRaises(ValueError):
                routing_example().fork(0, bad)
        for result in (None, 1, "xy", (1,), ({}, 2, 3), ({1: "x"}, 0), (0, {1, 2})):
            with self.assertRaisesRegex(ValueError, "step 0"):
                Experiment({}, lambda *args: result, 0, 1).run()


class TestPairVerification(unittest.TestCase):
    def test_invalid_pair_digest(self):
        record = routing_example().fork(2, "detour").to_dict()
        record["seed"] += 1
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            verify_pair(record)

    def test_rehashed_invalid_records(self):
        pair = routing_example().fork(2, "detour")
        for mutate in (
            lambda r: r.update(schema="unknown"),
            lambda r: r.update(at=0),
            lambda r: r["steps"].pop(),
            lambda r: r["steps"][0].update(index=False),
            lambda r: r["steps"][1].update(state_b_sha256="0" * 64),
            lambda r: r["steps"][2].update(different=False),
            lambda r: r["steps"][3]["draws_b"].update(north=0.0),
            lambda r: r["steps"][4].update(state_a_sha256=None),
            lambda r: r["summary"].update(first_reappearance=1),
        ):
            record = pair.to_dict()
            mutate(record)
            _refresh_digest(record)
            with self.assertRaises(ValueError):
                verify_pair(record)

    def test_trusted_step_detects_plausible_but_fabricated_output(self):
        pair = routing_example().fork(2, "detour")
        record = json.loads(json.dumps(pair.to_dict()))
        self.assertEqual(
            verify_pair(record, routing_step),
            {"verified": True, "replayed": True, "sha256": pair.sha256},
        )
        record["steps"][2]["b"] = "west"
        _refresh_digest(record)
        self.assertFalse(verify_pair(record)["replayed"])
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            verify_pair(record, routing_step)
