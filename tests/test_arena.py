"""Shared-draw trajectory and locked-prefix tests. No model download required."""

from __future__ import annotations

import copy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from wmtrace.algorithms import Plain
from wmtrace.arena import (
    Arena,
    inspect_arena,
    load_arena,
    paired_summary,
    save_arena,
    verify_arena,
)
from wmtrace.arena_web import _request
from wmtrace.race import make_noise


def _pulse(step, logits):
    """Change only the first step. Downstream effects come from the model."""
    if not step.index:
        logits[1] += 80
    return logits


def _halt(step, logits):
    if not step.index:
        logits[5] += 80
    return logits


def _random_bias(step, logits):
    import torch

    return logits + torch.rand(len(logits), generator=step.generator("test"))


class Toy:
    """Distinct first IDs, identical third ID, then a dependence on the first."""

    eos_ids = {5}
    context_limit = 12

    def __init__(self, prompt_ids=(4,), vocab_size=6):
        self.vocab_size = vocab_size
        self.info = {"model": "toy"}
        self.prompt_ids = prompt_ids
        self.messages = []
        self.calls = []

    def encode(self, prompt):
        self.messages.append(prompt)
        return list(self.prompt_ids)

    def start(self, ids):
        self.prompt = tuple(ids)

    def logits(self, ids):
        import torch

        if tuple(ids[: len(self.prompt)]) != self.prompt or 5 in ids:
            raise AssertionError("incorrect prompt or model called after EOS")
        generated = tuple(ids[len(self.prompt) :])
        self.calls.append(generated)
        if not generated:
            best = 0
        elif len(generated) == 1:
            best = 2 + generated[0]
        elif len(generated) == 2:
            best = 4
        else:
            best = generated[0]
        values = torch.zeros(self.vocab_size)
        values[best] = 30
        values[6:] = -torch.inf
        return values

    def piece(self, token):
        return "ABCDE!"[token]

    def decode(self, ids):
        return "".join(map(self.piece, ids))


def _arena(**models):
    return Arena(
        models or {"toy": Toy},
        {"plain": Plain(), "pulse": _pulse, "halt": _halt, "clone": Plain()},
    )


def _paths(model):
    return {p["algorithm"]: p["ids"] for p in model["paths"]}


class PortableArena(unittest.TestCase):
    def test_bundled_experiment_without_model_or_torch(self):
        with patch("wmtrace.arena.make_noise", side_effect=AssertionError("unexpected RNG")):
            report = load_arena()
            counts = verify_arena(report)
        self.assertFalse(counts["noise_regenerated"])
        self.assertEqual(counts["models"], 2)
        small, large = report["models"]
        self.assertNotEqual(small["info"]["weights_sha256"], large["info"]["weights_sha256"])
        self.assertEqual(small["info"]["tokenizer_sha256"], large["info"]["tokenizer_sha256"])
        self.assertEqual(small["prompt_ids"], large["prompt_ids"])
        self.assertEqual(small["noise_sha256"], large["noise_sha256"])
        self.assertEqual(counts["decisions"], counts["frames"] * counts["algorithms"])
        for model in report["models"]:
            ids = _paths(model)
            self.assertTrue({"plain", "kgw", "unigram", "gamma"} <= ids.keys())
            summary = paired_summary(report, model=model["id"], reference="plain")
            self.assertAlmostEqual(summary["plain"]["mean_switch_probability"], 0)
            for i in range(report["steps"]):
                step = inspect_arena(report, i, model=model["id"])
                for lane, path in ids.items():
                    if i >= len(path):
                        self.assertIsNone(step[lane])
                    else:
                        self.assertEqual(path[i], step[lane]["id"])
                        self.assertAlmostEqual(sum(step[lane]["probs"].values()), 1)

    def test_reject_bad_selection_before_loading_an_engine(self):
        load = Mock(side_effect=AssertionError("unexpected model load"))
        arena = _arena(toy=load)
        arena.register("custom", _random_bias)
        self.assertEqual(arena.catalog()["algorithms"][-1]["id"], "custom")
        with self.assertRaises(ValueError):
            arena.register("plain", _pulse)
        with self.assertRaises(TypeError):
            arena.register("other", 0)
        for kw in [
            {"models": ["unknown"]},
            {"models": ["toy", "toy"]},
            {"algorithms": ["pulse"]},
            {"algorithms": ["plain", "plain"]},
            {"algorithms": ["plain", "module:func"]},
            {"steps": 0},
            {"seed": 2**53},
        ]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                arena.compare("Hello", **kw)
        load.assert_not_called()

    def test_request_bounds_and_registry_only(self):
        load = Mock(side_effect=AssertionError("unexpected model load"))
        arena = _arena(toy=load)
        body = dict(
            action="arena",
            prompt="Hello",
            models=["toy"],
            algorithms=["plain", "pulse"],
            seed=123,
            steps=4,
            top_k=3,
            top_p=1,
            temperature=1,
        )
        for override in [
            {"plugin": "file.py:mark"},
            {"models": ["./weights"]},
            {"models": "toy"},
            {"algorithms": ["plain", "missing"]},
            {"algorithms": ["plain"]},
            {"prompt": " "},
            {"prompt": "x" * 2049},
            {"steps": 129},
            {"steps": True},
            {"top_k": 65},
            {"models": ["toy"] * 3, "algorithms": ["plain"] * 5, "steps": 100},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                _request(arena, {**body, **override})
        load.assert_not_called()
        probe = Mock()
        _request(probe, body)
        probe.compare.assert_called_once_with(**{k: v for k, v in body.items() if k != "action"})


@unittest.skipUnless(find_spec("torch"), "install torch for synthetic inference")
class CoupledPaths(unittest.TestCase):
    def test_independent_and_locked_histories(self):
        engine = Toy()
        progress = []
        report = _arena(toy=engine).compare(
            "one prompt", top_k=1, steps=4, progress=lambda *p: progress.append(p)
        )
        m = report["models"][0]
        paths = _paths(m)
        self.assertEqual(paths["plain"], [0, 2, 4, 0])
        self.assertEqual(paths["pulse"], [1, 3, 4, 1])
        self.assertEqual(paths["clone"], paths["plain"])
        self.assertEqual(paths["halt"], [5])
        self.assertEqual(progress[2], ("toy", "halt", 1))
        self.assertEqual(m["paths"][2]["stop"], "eos")
        self.assertEqual(m["paths"][0]["frames"], m["paths"][3]["frames"])
        self.assertEqual(len(engine.calls), 7)
        self.assertEqual(len(set(engine.calls)), 7)
        self.assertIn((0, 2, 4), engine.calls)
        self.assertIn((1, 3, 4), engine.calls)
        checked = verify_arena(report, check_noise=True)
        self.assertEqual((checked["frames"], checked["decisions"], checked["tokens"]), (7, 28, 13))
        actual = inspect_arena(report, 3)
        self.assertIsNone(actual["halt"])
        self.assertEqual(actual["plain"]["id"], 0)
        self.assertEqual(actual["pulse"]["id"], 1)
        for lane, winner in [("plain", 0), ("pulse", 1)]:
            fixed = inspect_arena(report, 3, prefix=lane)
            self.assertEqual({s["id"] for s in fixed.values()}, {winner})
            self.assertEqual({s["frame"] for s in fixed.values()}, {actual[lane]["frame"]})
        self.assertTrue(all(s is None for s in inspect_arena(report, 1, prefix="halt").values()))
        summary = paired_summary(report, reference="plain")
        self.assertEqual(summary["pulse"]["different"], 3)
        self.assertEqual(summary["pulse"]["local_switches"], 1)
        self.assertEqual(summary["pulse"]["first_change"], 0)
        self.assertEqual(summary["pulse"]["mean_switch_probability"], 0.25)
        self.assertEqual(summary["halt"]["aligned"], 1)
        self.assertEqual(summary["halt"]["reference_steps"], 4)
        self.assertIsNone(summary["clone"]["first_change"])
        for index, kw in [
            (-1, {}),
            (4, {}),
            (True, {}),
            (0, {"model": "missing"}),
            (1, {"prefix": "missing"}),
        ]:
            with self.assertRaises(ValueError):
                inspect_arena(report, index, **kw)

    def test_order_independence_and_exact_random_fields(self):
        import torch

        a, b = Toy(), Toy((4, 4), vocab_size=8)
        factory = Mock(spec=[], return_value=b)
        arena = _arena(a=a, b=factory).register("custom", _random_bias)
        args = dict(steps=4, top_k=8, top_p=1, seed=304)
        before = torch.get_rng_state()
        left = arena.compare("same prompt", **args)
        names = [row["id"] for row in left["algorithms"]]
        right = arena.compare("same prompt", models=["b", "a"], algorithms=names[::-1], **args)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        factory.assert_called_once_with()
        self.assertEqual(a.messages, ["same prompt"] * 2)
        self.assertEqual(a.messages, b.messages)
        for x, y in zip(left["models"], reversed(right["models"])):
            self.assertEqual(_paths(x), _paths(y))
            self.assertEqual(x["noise_sha256"], y["noise_sha256"])
            vocab = x["info"]["vocab_size"]
            for i, digest in enumerate(x["noise_sha256"]):
                draws = make_noise(vocab, args["seed"], i).tolist()
                self.assertEqual(digest, sha256(struct.pack(f"<{vocab}d", *draws)).hexdigest())
            for frame in x["frames"]:
                draws = make_noise(vocab, args["seed"], frame["index"]).tolist()
                for decision in frame["decisions"]:
                    # Rank changes must never reassign the draw. Padding is masked.
                    actual = {row[0]: row[3] for row in decision["rows"]}
                    self.assertEqual(actual, dict(enumerate(draws[:6])))
            for i in range(args["steps"]):
                for prefix in names:
                    # Frame indices can vary with traversal order, evidence cannot.
                    pair = [
                        inspect_arena(rep, i, model=x["id"], prefix=prefix) for rep in (left, right)
                    ]
                    for values in pair:
                        for d in values.values():
                            if d is not None:
                                d.pop("frame")
                    self.assertEqual(*pair)
        self.assertTrue(verify_arena(right, check_noise=True)["noise_regenerated"])

    def test_roundtrip_and_tampering(self):
        report = _arena().compare("same", top_k=3, steps=4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "toy.arena.json"
            save_arena(report, path)
            self.assertEqual(load_arena(path), report)
        # Token 5 was outside the original top-three, but can win after a transform.
        candidates = report["models"][0]["frames"][0]["decisions"]
        self.assertEqual([row[0] for row in candidates[0]["rows"]], [0, 1, 2])
        self.assertEqual(candidates[2]["id"], 5)
        for kind in ["draw", "raw", "winner", "frames", "order", "duplicate", "stop", "field"]:
            bad = copy.deepcopy(report)
            model = bad["models"][0]
            d = model["frames"][0]["decisions"][0]
            if kind == "draw":
                d["rows"][0][3] += 0.125
            elif kind == "raw":
                d["rows"][0][1] += 0.125
            elif kind == "winner":
                d["id"] = 2
            elif kind == "frames":
                model["paths"][1]["frames"][3] = model["paths"][0]["frames"][3]
            elif kind == "order":
                d["rows"].reverse()
            elif kind == "duplicate":
                d["rows"][2] = d["rows"][1][:]
            elif kind == "stop":
                model["paths"][2]["stop"] = "limit"
            elif kind == "field":
                model["noise_sha256"].pop()
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                verify_arena(bad)
        with self.assertRaises(ValueError):
            verify_arena({**report, "seed": report["seed"] + 1}, check_noise=True)

    def test_noise_fingerprint_and_draw_regeneration(self):
        report = _arena(a=Toy, b=Toy).compare("test", top_k=6, steps=2)
        first, second = report["models"]
        self.assertEqual(first["noise_sha256"], second["noise_sha256"])
        changed = copy.deepcopy(report)
        changed["models"][1]["noise_sha256"][0] = "0" * 64
        with self.assertRaises(ValueError):
            verify_arena(changed)
        # A constant offset leaves each winner intact. Exact regeneration
        # must still reject a modified history of the shared draws.
        for decision in second["frames"][0]["decisions"]:
            for row in decision["rows"]:
                row[3] += 0.25
        with self.assertRaisesRegex(ValueError, "shared draw"):
            verify_arena(report)
        with self.assertRaises(ValueError):
            verify_arena(report, check_noise=True)

    def test_early_stop_and_context_limit(self):
        arena = _arena()
        with self.assertRaises(ValueError):
            arena.compare("too long", steps=13)
        result = arena.compare("ok", algorithms=["halt", "clone"], top_k=1, steps=12)
        self.assertEqual(len(result["models"][0]["noise_sha256"]), 12)
        self.assertEqual(verify_arena(result)["tokens"], 13)
