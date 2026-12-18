"""Model-free intervention contracts and optional real CPU branch replay."""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import random
import tempfile
import unittest

from wmtrace.race import Policy, make_noise
from wmtrace.time import (
    TimeMachine,
    build_atlas,
    disagreement,
    fingerprint,
    inspect_step,
    load_tape,
    preset,
    replay,
    save_tape,
    summarize,
)


class CouplingTests(unittest.TestCase):
    def test_closed_forms(self):
        p = {0: 0.5, 1: 0.5, 2: 0.0}
        self.assertAlmostEqual(disagreement(p, p), 0)
        self.assertEqual(disagreement(p, {2: 1}), 1)
        # With equal weights on {0,1} and {1,2}, both pick 1 iff its
        # shared clock is the fastest of all three, with probability 1/3.
        self.assertAlmostEqual(disagreement(p, {1: 0.5, 2: 0.5}), 2 / 3)
        # Binary winners share a single logistic threshold.
        for x, y in [(0, 0.2), (0.1, 0.9), (0.08, 0.048), (0.5, 1)]:
            self.assertAlmostEqual(disagreement({0: x, 1: 1 - x}, {0: y, 1: 1 - y}), abs(x - y))

    def test_unequal_support_vs_independent_simulation(self):
        p, q = {0: 0.24, 1: 0.16, 3: 0.60}, {1: 0.40, 2: 0.07, 3: 0.53}
        rng = random.Random(672)
        changes = 0
        n = 12000
        for _ in range(n):
            clocks = [rng.expovariate(1) for _ in range(4)]
            left = min(p, key=lambda i: clocks[i] / p[i])
            right = min(q, key=lambda i: clocks[i] / q[i])
            changes += left != right
        self.assertAlmostEqual(disagreement(p, q), disagreement(q, p))
        self.assertAlmostEqual(disagreement(p, q), changes / n, delta=0.02)


class ToyEngine:
    """No tensor dependencies. Token 3 terminates the continuation."""

    info = {"model": "test", "vocab_size": 4, "eos_ids": [3]}
    eos_ids = {3}
    vocab_size = 4
    context_limit = 512

    def encode(self, prompt):
        return [1] if prompt == "fixture" else [2]

    def start(self, ids):
        self.start_ids = ids[:]

    def piece(self, token):
        return "ABCD"[token]

    def decode(self, ids):
        return "".join(map(self.piece, ids))


class ToyMachine(TimeMachine):
    """The unmarked winner changes at even steps. A new prefix alters the future."""

    def __init__(self):
        super().__init__(engine=ToyEngine())
        self.calls = []

    def _frame(self, ids, seed, i, gamma, capacity):
        self.calls.append(tuple(ids))
        # Under the base policy token 1 wins. After a switch to 0, token 2
        # dominates, then generation resumes at the normal pair of choices.
        logits = [0.0, 0.5 if i % 2 else -1.0, 7.0 if ids[-1] == 0 else -4.0, -12.0]
        colors = [0, 1, 0, 1]
        rows = [[j, x, colors[j], (i + j) / 1000] for j, x in enumerate(logits)]
        rows.sort(key=lambda r: (-r[1], r[0]))
        z = sum(math.exp(x) for x in logits)
        probs = [math.exp(x) / z for x in logits]
        return dict(
            rows=rows,
            raw_logz=math.log(z),
            raw_green=probs[1] + probs[3],
            raw_entropy=-sum(x * math.log2(x) for x in probs),
        )


def ids(tape):
    return [s["id"] for s in tape["steps"]]


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.m = ToyMachine()
        self.p = Policy(2, 1, 2, 1)
        self.t = self.m.record("fixture", steps=7, policy=self.p, capacity=2)
        self.assertEqual(ids(self.t), [1] * 7)

    def test_model_free_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "example.json"
            save_tape(self.t, f)
            self.assertEqual(load_tape(f), self.t)
        original = replay(self.t)
        self.assertEqual((original["matched"], original["forced"]), (7, 0))
        for field, value in (("id", 0), ("forced", 1), ("rows", [])):
            bad = copy.deepcopy(self.t)
            bad["steps"][2][field] = value
            with self.assertRaises(ValueError):
                replay(bad)
        bad = copy.deepcopy(self.t)
        bad["steps"][2]["rows"][0][3] = 100.0
        with self.assertRaises(ValueError):
            replay(bad)
        changed = copy.deepcopy(self.t)
        # Winner-preserving tampering needs a trusted hash or model replay.
        changed["steps"][4]["raw_entropy"] += 0.01
        self.assertNotEqual(fingerprint(changed), original["sha256"])
        with self.assertRaises(ValueError):
            self.m.verify(changed)
        changed = copy.deepcopy(self.t)
        changed["text"] = "wrong"
        with self.assertRaises(ValueError):
            self.m.verify(changed)

    def test_pulse_and_sustained_branch(self):
        saved = copy.deepcopy(self.t)
        same = self.m.fork(self.t, 2, policy=self.p)
        self.assertEqual(self.t["steps"], same["steps"])
        pulse = self.m.fork(self.t, 2, once=True)
        off = self.m.fork(self.t, 2)
        self.assertEqual(ids(pulse), [1, 1, 0, 2, 1, 1, 1])
        self.assertEqual(ids(off), [1, 1, 0, 2, 0, 2, 0])
        self.assertEqual([s["policy"]["bias"] for s in pulse["steps"]], [2, 2, 0, 2, 2, 2, 2])
        # A second pulse restores the parent's schedule, including future changes.
        nested = self.m.fork(off, 0, once=True)
        self.assertEqual([s["policy"]["bias"] for s in nested["steps"]], [0, 2, 0, 0, 0, 0, 0])
        self.assertEqual(self.m.verify(nested)["model_frames"], 7)
        self.assertEqual(pulse["fork"]["parent"], fingerprint(self.t))
        self.assertEqual(off["steps"][:2], self.t["steps"][:2])
        self.assertEqual(self.t, saved)
        pulse["steps"][0]["rows"][0][1] = 865
        self.assertEqual(self.t, saved)

    def test_forced_outside_support_and_eos(self):
        self.assertNotIn(2, inspect_step(self.t, 1)["base"]["probs"])
        child = self.m.fork(self.t, 1, policy=self.p, once=True, force=2)
        self.assertEqual(ids(child)[1], 2)
        self.assertEqual(summarize(child)[1][2], 0)
        self.assertTrue(inspect_step(child, 1)["forced"])
        self.assertEqual(replay(child)["forced"], 1)
        self.assertEqual(self.m.verify(child)["matched"], 6)
        end = self.m.fork(self.t, 1, force=3)
        self.assertEqual(ids(end), [1, 3])
        self.assertEqual(replay(end)["matched"], 1)
        end["steps"][-1]["id"] = 99
        with self.assertRaises(ValueError):
            replay(end)

    def test_refuse_invalid_interventions(self):
        for pos in (-1, True, 7):
            with self.assertRaises(ValueError):
                inspect_step(self.t, pos)
        with self.assertRaises(ValueError):
            inspect_step(self.t, 0, Policy(top_k=3))
        for kwargs in (dict(force=7), dict(force=True), dict(steps=0), dict(once="yes")):
            with self.assertRaises(ValueError):
                self.m.fork(self.t, 1, **kwargs)
        changed = copy.deepcopy(self.t)
        changed["steps"][1]["rows"][0][1] += 0.001
        with self.assertRaises(ValueError):
            self.m.fork(changed, 1)
        with self.assertRaises(ValueError):
            build_atlas(self.m, self.m.fork(self.t, 2, once=True))

    def test_atlas_reuse_matches_every_direct_fork(self):
        self.m.calls.clear()
        progress = []
        atlas = build_atlas(
            self.m, self.t, horizon=4, progress=lambda i, n: progress.append((i, n))
        )
        self.assertEqual(progress, [(i, 7) for i in range(1, 8)])
        self.assertEqual(fingerprint(atlas), fingerprint(self.t))
        self.assertNotIn("atlas", self.t)
        cached_calls = len(self.m.calls)
        self.m.calls.clear()
        for mode, starts in atlas["atlas"]["branches"].items():
            for i, suffix in enumerate(starts):
                p, once, force = preset(self.t, i, mode)
                direct = self.m.fork(
                    self.t, i, steps=min(4, 7 - i), policy=p, once=once, force=force
                )
                self.assertEqual(suffix, summarize(direct, i), (mode, i))
        self.assertLess(cached_calls, len(self.m.calls))
        branches = atlas["atlas"]["branches"]
        # Pulse and force select the same ID here, but only their suffixes
        # have the same policy. Their first-step probabilities must differ.
        self.assertEqual(branches["pulse"][0][1:], branches["force"][0][1:])
        self.assertNotEqual(branches["pulse"][0][0][2], branches["force"][0][0][2])


@unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for CPU integration")
class ModelReplayTests(unittest.TestCase):
    def test_real_rollouts_and_shared_draws(self):
        m = TimeMachine(os.environ["WMTRACE_SNAPSHOT"])
        p = Policy(top_k=10)
        t = m.record(steps=8, seed=1944, policy=p, capacity=16)
        self.assertEqual(len(t["steps"]), 8)
        self.assertEqual(m.verify(t)["model_frames"], 8)
        at = 2
        self.assertEqual(m.fork(t, at, policy=p)["steps"], t["steps"])
        # Force a different token, ensuring there really is a new model prefix.
        outside = next(
            r[0]
            for r in t["steps"][at]["rows"]
            if r[0] not in inspect_step(t, at)["base"]["probs"] and r[0] not in m.engine.eos_ids
        )
        child = m.fork(t, at, force=outside, policy=p, once=True)
        self.assertNotEqual(t["steps"][at + 1]["rows"], child["steps"][at + 1]["rows"])
        for i, step in enumerate(child["steps"]):
            g = make_noise(m.engine.vocab_size, t["seed"], i)
            for token, _, _, noise in step["rows"]:
                self.assertEqual(noise, g[token].item())
        self.assertEqual(m.verify(child)["forced"], 1)
        self.assertEqual(m.verify(t)["matched"], 8)
        atlas = build_atlas(m, t, horizon=3, modes=("off", "pulse", "force"))["atlas"]
        for mode, steps in atlas["branches"].items():
            for i in (0, 3, 7):
                p2, once, token = preset(t, i, mode)
                fresh = m.fork(t, i, policy=p2, once=once, force=token, steps=min(3, 8 - i))
                self.assertEqual(steps[i], summarize(fresh, i))
