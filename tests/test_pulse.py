"""Single-step algorithm swaps, common random numbers and independent continuations."""

from __future__ import annotations

import copy
import gzip
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from wmtrace.algorithms import Plain
from wmtrace.arena import Arena, _draw
from wmtrace.pulse import load_pulse, pulse_summary, save_pulse, verify_pulse
from wmtrace.race import Policy, make_noise
from wmtrace.studio import ROOT, load_example
from wmtrace.time import TimeMachine


class BundledBridge(unittest.TestCase):
    def test_kgw_to_plain_matches_the_independent_time_machine_atlas(self):
        """Replay all 48 shared forks without loading a model or PyTorch."""
        tape = load_example()
        with gzip.open(ROOT / "smol-135m-kgw.json.gz", "rt", encoding="utf-8") as stream:
            bank = json.load(stream)
        for key in ("prompt", "prompt_ids", "seed"):
            self.assertEqual(bank[key], tape[key])
        base = bank["base"]
        self.assertEqual([d["id"] for d in base], [s["id"] for s in tape["steps"][: len(base)]])
        starts = bank["starts"]["plain"]
        self.assertEqual(len(starts), 48)
        policy = Policy(bias=0, **bank["sampling"])
        for at, first in enumerate(starts):
            if first["id"] == base[at]["id"]:
                tail = base[at + 1 : at + bank["horizon"]]
            else:
                tail = bank["tails"][f"{at}.{first['id']}"]
            expected = tape["atlas"]["branches"]["pulse"][at]
            actual = [first, *tail]
            self.assertEqual([d["id"] for d in actual], [s[0] for s in expected], at)
            for decision, (_, _, probability, *_) in zip(actual, expected):
                replay = _draw(decision["rows"], policy)
                self.assertEqual(replay["winner"], decision["id"])
                self.assertAlmostEqual(replay["probs"][decision["id"]], probability, places=13)


class Echo:
    """Remember token #2 even when both histories choose the same token #3."""

    vocab_size = 6
    context_limit = 12
    eos_ids = {5}
    info = {"model": "echo"}

    def encode(self, prompt):
        return [3]

    def start(self, ids):
        self.prompt = list(ids)

    def logits(self, ids):
        import torch

        if ids[:1] != self.prompt or 5 in ids:
            raise AssertionError("invalid prefill or continuation after EOS")
        path = ids[1:]
        scores = torch.zeros(self.vocab_size)
        if len(path) == 2:
            scores[2] = 6
            scores[3] = 2 + 2 * path[1]
        else:
            winner = 4 if not path else 0 if len(path) == 1 else path[1]
            scores[winner] = 8
        return scores

    def piece(self, token):
        return "ABCDE!"[token]

    def decode(self, ids):
        return "".join(map(self.piece, ids))


def _blue(step, logits):
    # This also changes #3 if applied twice, giving a negative control.
    logits[1] += 20
    return logits


def _boost(step, logits):
    logits[0] += 1
    return logits


def _stop(step, logits):
    if step.index == 0:
        logits[5] += 20
    return logits


def _ids(report, lane):
    return [step[lane]["id"] for step in report["steps"] if step[lane] is not None]


@unittest.skipUnless(find_spec("torch"), "install torch for synthetic interventions")
class OneStep(unittest.TestCase):
    def setUp(self):
        self.lab = Arena({"echo": Echo}, {"plain": Plain(), "blue": _blue, "stop": _stop})
        self.parent = self.lab.compare(
            "echo", steps=4, seed=39, top_k=2, top_p=1.0, temperature=1.0
        )

    def run_at(self, **kw):
        options = dict(model="echo", source="plain", target="blue", at=1, horizon=4)
        return self.lab.intervene(self.parent, **{**options, **kw})

    def test_match_then_split_after_restoration(self):
        original = copy.deepcopy(self.parent)
        report = self.run_at()
        self.assertEqual(self.parent, original)
        self.assertEqual(report["prefix_ids"], [4])
        self.assertEqual(_ids(report, "a"), [0, 2, 0, 0])
        self.assertEqual(_ids(report, "b"), [1, 2, 1, 1])
        model = self.parent["models"][0]
        # A sustained switch and a switch starting from token #1 both differ.
        self.assertEqual(model["paths"][1]["ids"], [1, 1, 1, 1])
        for pos, step in enumerate(report["steps"], start=1):
            self.assertEqual(step["index"], pos)
            self.assertEqual(step["a"]["algorithm"], "plain")
            self.assertEqual(step["b"]["algorithm"], "blue" if pos == 1 else "plain")
            # Check every retained draw after reranking and past the recorded tail.
            draws = make_noise(6, 39, pos).tolist()
            for lane in ("a", "b"):
                for token, raw, marked, draw in step[lane]["rows"]:
                    self.assertEqual(draw, draws[token])
                    if pos > 1:
                        self.assertEqual(marked, raw)
        self.assertEqual(report["noise_sha256"][:3], model["noise_sha256"][1:])
        metrics = pulse_summary(report)
        for name, expected in dict(
            paired=4, changed=3, downstream_changed=2, first_change=0, last_change=3
        ).items():
            self.assertEqual(metrics[name], expected)
        # At +1 both picked token 2, but the two binary distributions still differ.
        # With shared Gumbels their disagreement probability equals total variation.
        difference = 1 / (1 + math.exp(2)) - 1 / (1 + math.exp(4))
        for metric in ("tv", "switch_probability"):
            self.assertAlmostEqual(metrics[metric][1], difference)

    def test_distribution_change_without_winner_change(self):
        self.lab.register("boost", _boost)  # absent from the original comparison
        report = self.run_at(target="boost")
        metrics = pulse_summary(report)
        self.assertEqual(_ids(report, "a"), _ids(report, "b"))
        self.assertEqual(metrics["changed"], 0)
        self.assertIsNone(metrics["last_change"])
        self.assertGreater(metrics["tv"][0], 0)
        self.assertEqual(metrics["tv"][1:], [0.0] * 3)
        for step in report["steps"][1:]:
            self.assertEqual(step["a"], step["b"])

    def test_each_path_ends_independently(self):
        for source, target, ended in [("plain", "stop", "b"), ("stop", "plain", "a")]:
            report = self.run_at(at=0, source=source, target=target)
            self.assertEqual(_ids(report, ended), [5])
            self.assertEqual(len(report["steps"]), 4)
            self.assertTrue(all(s[ended] is None for s in report["steps"][1:]))
            self.assertEqual(verify_pulse(report)["decisions"], 5)
            metrics = pulse_summary(report)
            self.assertEqual((metrics["paired"], metrics["changed"]), (1, 1))
            self.assertEqual(metrics["last_change"], 0)
            self.assertEqual(metrics["tv"][1:], [None] * 3)

        self.lab.register("halt", _stop)
        both = self.run_at(at=0, source="stop", target="halt")
        self.assertEqual((both["horizon"], len(both["steps"])), (4, 1))
        self.assertEqual(len(both["noise_sha256"]), 1)
        self.assertEqual(verify_pulse(both)["decisions"], 2)

    def test_invalid_request_and_registry_drift(self):
        for bad in (
            dict(at=-1),
            dict(at=4),
            dict(at=True),
            dict(horizon=0),
            dict(horizon=12),
            dict(source="stop"),
            dict(target="plain"),
            dict(target="file.py:mark"),
            dict(model="unknown"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_at(**bad)
        self.lab.algorithms["plain"] = _boost  # same winner at the fork, different code
        with self.assertRaises(ValueError):
            self.run_at()

    def test_portable_replay_and_tampering(self):
        report = self.run_at()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "echo.pulse.json"
            save_pulse(report, path)
            self.assertEqual(load_pulse(path), report)
        self.assertTrue(verify_pulse(report, check_noise=True)["noise_regenerated"])
        for kind in (
            "winner",
            "resumed",
            "absolute",
            "draw",
            "raw",
            "early_stop",
            "empty",
            "length",
        ):
            bad = copy.deepcopy(report)
            first, second = bad["steps"][:2]
            if kind == "winner":
                first["b"]["id"] = 0
            elif kind == "resumed":
                second["b"]["algorithm"] = "blue"
            elif kind == "absolute":
                second["index"] = 1
            elif kind == "draw":
                second["b"]["rows"][0][3] += 0.125
            elif kind == "raw":
                first["b"]["rows"][0][1] += 0.125
            elif kind == "early_stop":
                second["a"] = None
            elif kind == "empty":
                second["b"] = {}
            else:
                bad["steps"].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify_pulse(bad)
        with self.assertRaises(ValueError):
            verify_pulse({**report, "seed": 100}, check_noise=True)
        # Shifting every draw by the same amount preserves the winners and
        # equality of the draws between lanes. Regeneration still detects it.
        for lane in ("a", "b"):
            for row in report["steps"][2][lane]["rows"]:
                row[3] += 0.25
        with self.assertRaises(ValueError):
            verify_pulse(report, check_noise=True)


class LocalModels(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for 135M")
    def test_time_machine_restores_the_parent_schedule(self):
        machine = TimeMachine(os.environ["WMTRACE_SNAPSHOT"])
        lab = Arena({"smol-135m": machine.engine})
        tape = machine.record(steps=9, policy=Policy(bias=1.25), gamma=0.33)
        # A clamped token *before* the intervention is part of the shared history.
        forced = next(
            row[0]
            for row in tape["steps"][0]["rows"]
            if row[0] != tape["steps"][0]["id"] and row[0] not in machine.engine.eos_ids
        )
        tape = machine.fork(tape, 0, force=forced, once=True)
        tape = machine.fork(tape, 5, policy=Policy(3.5, 0.65, 20, 0.85))
        # An existing one-step override is part of the schedule to restore.
        tape = machine.fork(tape, 3, once=True)
        self.assertGreater(len(tape["steps"]), 5)
        direct = machine.fork(tape, 2, once=True)
        report = lab.intervene(tape, at=2, horizon=len(tape["steps"]) - 2)
        self.assertEqual(report["prefix_ids"][0], forced)
        self.assertNotEqual(_ids(report, "a")[0], _ids(report, "b")[0])
        self.assertEqual(_ids(report, "a"), [s["id"] for s in tape["steps"][2:]])
        self.assertEqual(_ids(report, "b"), [s["id"] for s in direct["steps"][2:]])
        for step, expected in zip(report["steps"], tape["steps"][2:]):
            self.assertEqual(step["time_policy"], expected["policy"])
        self.assertEqual(
            [s["b"]["algorithm"] for s in report["steps"][:3]], ["plain", "plain", "kgw"]
        )
        verify_pulse(report, check_noise=True)
        with self.assertRaises(ValueError):
            verify_pulse({**report, "gamma": 0.25})
        with self.assertRaises(ValueError):
            lab.intervene(tape, at=0, horizon=1)

    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT_2"), "set WMTRACE_SNAPSHOT_2 for 360M")
    def test_hf_matches_full_rollout_with_a_scheduled_plugin(self):
        from wmtrace.models import HFEngine
        from wmtrace.time import DEFAULT_PROMPT

        lab = Arena({"smol-360m": HFEngine(os.environ["WMTRACE_SNAPSHOT_2"])})
        at = 8
        parent = lab.compare(DEFAULT_PROMPT, algorithms=["gamma", "unigram"], steps=at + 1)
        report = lab.intervene(
            parent, model="smol-360m", source="gamma", target="unigram", at=at, horizon=6
        )
        self.assertNotEqual(report["steps"][0]["a"]["id"], report["steps"][0]["b"]["id"])

        # Independent oracle: rerun from the prompt with one conditional processor.
        def scheduled(step, logits):
            algorithm = "unigram" if step.index == at else "gamma"
            return lab.algorithms[algorithm](step, logits)

        lab.register("scheduled", scheduled)
        canonical = lab.compare(DEFAULT_PROMPT, algorithms=["gamma", "scheduled"], steps=at + 6)
        model = canonical["models"][0]
        for j, lane in enumerate(("a", "b")):
            path = model["paths"][j]
            self.assertEqual(report["prefix_ids"] + _ids(report, lane), path["ids"])
            for step, frame in zip(report["steps"], path["frames"][at:]):
                expected = model["frames"][frame]["decisions"][j]
                self.assertEqual(step[lane]["rows"], expected["rows"])
        verify_pulse(report, check_noise=True)
