"""Crossed studies, autoregressive restoration and references to individual forks."""

from __future__ import annotations

import copy
import itertools
import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

from wmtrace import Arena, Plain, pulse_summary, verify_pulse
from wmtrace.engine import Engine
from wmtrace.models import HFEngine
from wmtrace.study import load_study, run_study, save_study, verify_study


def design(**kwargs):
    params = dict(
        models=["north", "south"],
        prompts=["sky", "sea"],
        seeds=[7, 42],
        source="plain",
        targets=["red", "same", "scarlet"],
        positions=[0, 1],
        horizon=4,
        sampling=dict(temperature=0.8, top_k=4, top_p=0.95),
    )
    return {**params, **kwargs}


def key(t):
    return (t["model"], t["prompt"], t["seed"], t["at"], t["target"])


class StudyDesign(unittest.TestCase):
    def test_reject_invalid_or_duplicated_cells_before_loading_models(self):
        loader = Mock(side_effect=AssertionError("unnecessary model load"))
        lab = Arena({"north": loader, "south": loader})
        for kw in [
            {"models": ["missing"]},
            {"models": ["north", "north"]},
            {"prompts": [" "]},
            {"prompts": ["sky", "sky"]},
            {"seeds": []},
            {"seeds": [1, 1]},
            {"seeds": [False]},
            {"seeds": [2**53]},
            {"positions": [-1]},
            {"positions": [0, 0]},
            {"positions": [True]},
            {"source": "unregistered"},
            {"targets": ["plain"]},
            {"targets": ["kgw", "kgw"]},
            {"targets": ["missing"]},
            {"horizon": 0},
            {"positions": [2047], "horizon": 2},
            {"sampling": dict(temperature=0.8, top_k=4, top_p=0)},
        ]:
            plan = dict(design(targets=["kgw"]), **kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                run_study(lab, plan)
        loader.assert_not_called()


class Delayed:
    """A stable second token hides a later dependence on the very first token."""

    context_limit = 24
    vocab_size = 8
    eos_ids = {7}

    def __init__(self, phase):
        self.phase = phase
        self.info = {"model": "delayed-" + str(phase)}

    def encode(self, prompt):
        return [{"sky": 2, "sea": 3, "short": 4}[prompt]]

    def start(self, ids):
        self.prompt = list(ids)

    def logits(self, ids):
        import torch

        if ids[:1] != self.prompt or 7 in ids[1:]:
            raise AssertionError("wrong history or generation after EOS")
        if len(ids) == 1:
            best = (ids[0] + self.phase) % 2
        elif len(ids) == 2:
            best = 7 if ids[0] == 4 else 2
        else:
            best = ids[1]
        logits = torch.zeros(self.vocab_size)
        logits[best] = 40.0
        return logits

    def piece(self, token):
        return "ABCDRST!"[token]

    def decode(self, ids):
        return "".join(map(self.piece, ids))


def red(step, logits):
    logits[4] += 100
    return logits


def scarlet(step, logits):
    logits[4] += 120
    return logits


def same(step, logits):
    logits[logits.argmax()] += 2
    return logits


def stop(step, logits):
    logits[7] += 100
    return logits


def lab():
    return Arena(
        {"north": Delayed(0), "south": Delayed(1)},
        {"plain": Plain(), "red": red, "same": same, "scarlet": scarlet, "stop": stop},
    )


def _check_against_forks(case, arena, study):
    """Rebuild short parents, then generate one intervention at a time."""
    plan = study["plan"]
    for t in study["trials"]:
        with case.subTest(cell=key(t)):
            parent = arena.compare(
                t["prompt"],
                models=[t["model"]],
                algorithms=[t["source"], t["target"]],
                seed=t["seed"],
                steps=t["at"] + 1,
                **plan["sampling"],
            )
            expected = arena.intervene(
                parent,
                model=t["model"],
                source=t["source"],
                target=t["target"],
                at=t["at"],
                horizon=plan["horizon"],
            )
            for k in ("prefix_ids", "a_text", "b_text", "noise_sha256", "steps"):
                case.assertEqual(expected[k], t[k], k)


@unittest.skipUnless(find_spec("torch"), "install torch for synthetic inference")
class CrossedStudy(unittest.TestCase):
    def test_cell_coverage_and_shared_random_field(self):
        plan = design()
        original = copy.deepcopy(plan)
        progress = []
        study = run_study(lab(), plan, progress=lambda i, n: progress.append((i, n)))
        self.assertEqual(original, plan)
        self.assertEqual(progress[-1], (8, 8))
        self.assertEqual(study["skipped"], [])
        trials = study["trials"]
        expected = itertools.product(
            *(plan[k] for k in ("models", "prompts", "seeds", "positions", "targets"))
        )
        self.assertCountEqual(map(key, trials), expected)
        verify_study(study, check_noise=True)
        lookup = {key(t): t for t in trials}
        fields = {}
        for t in trials:
            for offset, digest in enumerate(t["noise_sha256"]):
                address = (t["seed"], t["at"] + offset)
                self.assertEqual(fields.setdefault(address, digest), digest)
            if t["at"]:
                self.assertEqual(
                    t["prefix_ids"], [int((t["model"] == "south") ^ (t["prompt"] == "sea"))]
                )
            if not t["at"] and t["target"] == "red":
                self.assertEqual([s["b"]["id"] for s in t["steps"]], [4, 2, 4, 4])
                self.assertEqual(
                    [s["b"]["algorithm"] for s in t["steps"]], ["red", "plain", "plain", "plain"]
                )
                self.assertEqual(pulse_summary(t)["changed"], 3)
                other = lookup[key(t)[:-1] + ("scarlet",)]
                self.assertNotEqual(t["steps"][0]["b"]["rows"], other["steps"][0]["b"]["rows"])
                self.assertEqual(t["steps"][1:], other["steps"][1:])
            if t["target"] == "same":
                self.assertEqual(t["a_text"], t["b_text"])
                self.assertTrue(all(f["a"] == f["b"] for f in t["steps"][1:]))
        self.assertNotEqual(fields[(7, 1)], fields[(42, 1)])
        reordered = run_study(
            lab(),
            design(
                **{k: plan[k][::-1] for k in ("models", "prompts", "seeds", "positions", "targets")}
            ),
        )
        self.assertEqual(lookup, {key(t): t for t in reordered["trials"]})
        _check_against_forks(self, lab(), study)

    def test_eos_at_switch_and_skips_after_eos(self):
        plan = design(
            models=["north"],
            prompts=["short"],
            seeds=[5],
            positions=[0, 1, 2, 4],
            targets=["red", "stop"],
        )
        study = run_study(lab(), plan)
        verify_study(study, check_noise=True)
        self.assertCountEqual([s["at"] for s in study["skipped"]], [2, 4])
        self.assertTrue(
            all(
                (s["reason"], s["eos_index"], s["eos_id"]) == ("eos", 1, 7)
                for s in study["skipped"]
            )
        )
        for override in ({"eos_id": 5}, {"eos_index": 2}, {"reason": "other"}):
            bad = copy.deepcopy(study)
            next(s for s in bad["skipped"] if s["at"] == 2).update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                verify_study(bad)
        bad = copy.deepcopy(study)
        next(s for s in bad["skipped"] if s["at"] == 4)["eos_index"] = 3
        with self.assertRaisesRegex(ValueError, "conflicting EOS"):
            verify_study(bad)
        by_fork = {(t["at"], t["target"]): t for t in study["trials"]}
        self.assertEqual(len(by_fork), 4)
        self.assertIsNone(by_fork[0, "stop"]["steps"][1]["b"])
        self.assertEqual(len(by_fork[1, "stop"]["steps"]), 1)
        tail = by_fork[1, "red"]
        self.assertEqual(tail["steps"][0]["a"]["id"], 7)
        self.assertTrue(all(f["a"] is None and f["b"] is not None for f in tail["steps"][1:]))
        self.assertEqual(pulse_summary(tail)["paired"], 1)
        _check_against_forks(self, lab(), study)

    def test_preserve_custom_source_and_restore_own_prefix(self):
        study = run_study(
            lab(), design(models=["north"], source="red", targets=["plain"], seeds=[7])
        )
        _check_against_forks(self, lab(), study)
        for t in study["trials"]:
            self.assertEqual(t["steps"][0]["b"]["algorithm"], "plain")
            self.assertTrue(all(f["b"]["algorithm"] == "red" for f in t["steps"][1:]))

    def test_integrity_cross_checks_beyond_single_fork_replay(self):
        plan = design(models=["north"], prompts=["sky"], seeds=[7], positions=[0])
        study = run_study(lab(), plan)
        for kind in ("reference", "shared_tail", "field"):
            # A JSON round trip removes any shared in-memory decision objects.
            bad = json.loads(json.dumps(study))
            t = next(t for t in bad["trials"] if t["target"] == "red")
            if kind == "field":
                t["noise_sha256"][0] = "0" * 64
            else:
                lane = "a" if kind == "reference" else "b"
                for row in t["steps"][2][lane]["rows"]:
                    row[2] += 0.25
            # All winners are still consistent with each report in isolation.
            verify_pulse(t)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify_study(bad)
        # A consistent seed edit requires actual regeneration to detect.
        for t in study["trials"]:
            t["seed"] = 8
        study["plan"]["seeds"] = [8]
        with self.assertRaises(ValueError):
            verify_study(study, check_noise=True)

    def test_interrupted_batch_resumes_only_matching_cells(self):
        arena = lab()
        plan = design(models=["north"], seeds=[7], targets=["red"])
        with tempfile.TemporaryDirectory() as d:

            def interrupt(completed, total):
                if completed == 1:
                    raise InterruptedError("stop after one cell")

            with self.assertRaises(InterruptedError):
                run_study(arena, plan, checkpoint=d, progress=interrupt)
            engine = arena.model("north")
            engine.start = Mock(wraps=engine.start)
            resumed = run_study(arena, plan, checkpoint=d)
            # Only the second prompt needs any new model calls.
            engine.start.assert_called_once_with(engine.encode("sea"))
            self.assertEqual(resumed, run_study(lab(), plan))
            engine.start.reset_mock()
            self.assertEqual(run_study(arena, plan, checkpoint=d), resumed)
            engine.start.assert_not_called()
            with self.assertRaises(ValueError):
                run_study(arena, dict(plan, seeds=[9]), checkpoint=d)
            arena.algorithms["red"] = scarlet
            with self.assertRaises(ValueError):
                run_study(arena, plan, checkpoint=d)

    def test_portable_integrity_and_denominators(self):
        study = run_study(
            lab(),
            design(models=["north"], prompts=["sky", "short"], seeds=[5], positions=[0, 1, 3]),
        )
        with tempfile.TemporaryDirectory() as d:
            for suffix in (".json", ".json.gz"):
                path = Path(d) / ("report.study" + suffix)
                save_study(study, path)
                self.assertEqual(load_study(path), study)
        for mutation in (
            "missing",
            "duplicate",
            "skip",
            "unplanned",
            "target",
            "lag",
            "winner",
            "source",
        ):
            bad = copy.deepcopy(study)
            first = bad["trials"][0]
            if mutation == "missing":
                bad["trials"].pop()
            if mutation == "duplicate":
                bad["trials"].append(first)
            if mutation == "skip":
                bad["skipped"].clear()
            if mutation == "unplanned":
                bad["plan"]["seeds"] = [9]
            if mutation == "target":
                first["target"] = "unregistered"
            if mutation == "lag":
                first["steps"][0]["index"] += 1
            if mutation == "winner":
                first["steps"][1]["b"]["id"] = 6
            if mutation == "source":
                first["steps"][1]["b"]["algorithm"] = first["target"]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                verify_study(bad)


class LocalStudies(unittest.TestCase):
    def run_local(self, alias, engine):
        arena = Arena({alias: engine})
        plan = design(
            models=[alias],
            prompts=["A short story about water."],
            seeds=[2026],
            source="kgw",
            targets=["plain", "gamma"],
            positions=[1],
            horizon=5,
            sampling=dict(temperature=0.9, top_k=20, top_p=0.95),
        )
        study = run_study(arena, plan)
        self.assertEqual(len(study["trials"]), 2)
        verify_study(study, check_noise=True)
        _check_against_forks(self, arena, study)

    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for 135M")
    def test_pinned_snapshot(self):
        self.run_local("smol-135m", Engine(os.environ["WMTRACE_SNAPSHOT"]))

    @unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT_2"), "set WMTRACE_SNAPSHOT_2 for 360M")
    def test_generic_adapter(self):
        self.run_local("smol-360m", HFEngine(os.environ["WMTRACE_SNAPSHOT_2"]))
