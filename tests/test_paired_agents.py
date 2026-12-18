import copy
import json
import unittest

from wmtrace.fixture import ARMS, TASKS, episode
from wmtrace.paired_agents import paired_agents


def fixture(policy):
    def runs(arm):
        return [episode(i, arm, policy) for i in range(len(TASKS))]

    return {"trace": {"runs": {a: runs(a) for a in ARMS}}, "traj": {"runs": runs("traj")}}


def uniform(prompt, names):
    return {name: 1 / len(names) for name in names}


class TestPairedAgents(unittest.TestCase):
    def test_alignment_and_invariance(self):
        model = fixture(uniform)
        model["traj"]["runs"].reverse()
        model["traj"]["runs"][0]["clean"] = {"ignored": True}
        before = copy.deepcopy(model)
        report = paired_agents(model)
        self.assertEqual(model, before)
        self.assertEqual(report["tasks"], 24)
        self.assertTrue(report["tally"]["invariant"])
        self.assertGreater(report["tally"]["extra_observations"], 0)
        self.assertEqual(report["traj"]["mean_tv"], 0)
        self.assertEqual(report["traj"]["proposal_changed"], 0)
        self.assertGreater(report["traj"]["q6_changed"], 0)
        self.assertEqual(report["traj"]["q12_actions"], 96)
        self.assertEqual(sum(r["choices"] for r in report["traj"]["exposure"].values()), 120)
        for case in report["cases"]:
            self.assertEqual(case["first_q12"], 3)
            self.assertIsNone(case["first_change"])
            if case["first_q6"] is not None:
                stage = case["q6_stages"][0]
                self.assertEqual(case["first_q6"], stage + int(stage > 2))
        json.dumps(report, allow_nan=False)

    def test_later_decision_on_realized_history(self):
        def policy(prompt, names):
            if len(names) != 3:
                return uniform(prompt, names)
            preferred = 0 if "README.md" in prompt else 1
            return {a: (1 - 2e-9 if i == preferred else 1e-9) for i, a in enumerate(names)}

        report = paired_agents(fixture(policy))
        traj = report["traj"]
        self.assertTrue(report["tally"]["invariant"])
        self.assertEqual((traj["patch_changed"], traj["lost"], traj["gained"]), (24, 24, 0))
        self.assertTrue(all(r["first_change"] == 5 for r in report["cases"]))
        self.assertAlmostEqual(traj["mean_tv"], (1 - 3e-9) / 5)
        self.assertAlmostEqual(traj["stages"][5]["mean_tv"], 1 - 3e-9)
        self.assertEqual(traj["exposure"]["neither"]["mean_tv"], 0)

    def test_rejects_misaligned_replays(self):
        model = fixture(uniform)
        model["traj"]["runs"][0]["observations"][0] = "invented"
        with self.assertRaisesRegex(ValueError, "observations"):
            paired_agents(model)
        model["traj"]["runs"][0] = model["traj"]["runs"][1]
        with self.assertRaisesRegex(ValueError, "one run"):
            paired_agents(model)

    def test_rejects_drift_in_random_draw_positions(self):
        def policy(prompt, names):
            if "README.md" in prompt:
                return {n: float(i == 0) for i, n in enumerate(names)}
            return uniform(prompt, names)

        with self.assertRaisesRegex(ValueError, "shared draw schedule"):
            paired_agents(fixture(policy))
