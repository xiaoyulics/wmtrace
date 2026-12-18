"""Plugin contract and algorithm parity checks without network or model weights."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from hashlib import sha256
from importlib.util import find_spec
from itertools import permutations
import json
import math
from pathlib import Path
import tempfile
import unittest

from wmtrace.algorithms import (
    Gamma,
    KGW,
    Step,
    Unigram,
    _gamma_reweight,
    builtins,
    describe,
    load_plugin,
    transform,
)

KEY = 15485863
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "my_watermark.py"


class PluginContract(unittest.TestCase):
    def test_metadata(self):
        algs = builtins()
        self.assertEqual(
            set(algs), {"plain", "kgw", "unigram", "gamma", "sweet", "delta", "dipmark", "synthid"}
        )
        for name, proc in algs.items():
            self.assertEqual(describe(proc)["name"], name)
        self.assertEqual(describe(KGW(delta=3))["params"], {"gamma": 0.25, "delta": 3})

        class MyPolicy:
            key = "private"
            wmtrace_params = {"scale": [1.2]}

            def __call__(self, step, logits):
                return logits

        obj = MyPolicy()
        meta = describe(obj)
        self.assertNotIn("private", json.dumps(meta))
        self.assertEqual(meta["name"], "MyPolicy")
        obj.wmtrace_params["scale"][0] = 2
        self.assertEqual(meta["params"]["scale"], [1.2])
        obj.wmtrace_params = {"unsafe": [{"key": "private"}]}
        with self.assertRaises(ValueError):
            describe(obj)

    def test_load(self):
        fn = load_plugin(f"{EXAMPLE}:mark")
        self.assertEqual(describe(fn)["source_sha256"], sha256(EXAMPLE.read_bytes()).hexdigest())
        self.assertEqual(describe(fn)["name"], "mark")
        from wmtrace.algorithms import describe as ref

        self.assertIs(load_plugin("wmtrace.algorithms:describe"), ref)
        for bad in ("", "invalid", "wmtrace.algorithms:KGW", f"{EXAMPLE}:absent"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_plugin(bad)

    def test_edit_local_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "probe.py"
            for n in (3, 4):
                path.write_text(f"def mark(step, x): return x + {n}\n", encoding="utf-8")
                self.assertEqual(load_plugin(f"{path}:mark")(None, 1), 1 + n)

    def test_immutable_step(self):
        ids = [1, 2]
        step = Step(1, ids, [3], KEY, "test")
        ids.reverse()
        self.assertEqual(step.prefix_ids, (1, 2, 3))
        with self.assertRaises(FrozenInstanceError):
            step.index = 5
        with self.assertRaises(ValueError):
            Step(1, ids, [True], KEY, "test")
        with self.assertRaises(ValueError):
            Step(1, ids, [], -1, "test")
        with self.assertRaises(ValueError):
            step.generator("")

    def test_invalid_parameters(self):
        for options in ({"delta": math.inf}, {"gamma": 0}, {"delta": -1}, {"gamma": math.nan}):
            with self.assertRaises(ValueError):
                KGW(**options)
        with self.assertRaises(ValueError):
            Gamma(context_width=0)


@unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "install the hf extra")
class Transforms(unittest.TestCase):
    def setUp(self):
        import torch

        self.t = torch
        self.step = Step(0, (0, 3, 2), (), KEY, "tiny")
        self.logits = torch.zeros(32, device="cpu", dtype=torch.float32)

    def test_generator(self):
        torch = self.t
        initial = torch.get_rng_state()

        def numbers(step, tag):
            return torch.rand(16, generator=step.generator(tag), device="cpu")

        expected = numbers(self.step, "a")
        self.assertTrue(torch.equal(numbers(Step(0, (2,), (), KEY, "other"), "a"), expected))
        self.assertFalse(torch.equal(numbers(self.step, "b"), expected))
        self.assertFalse(torch.equal(numbers(Step(1, (2,), (2,), KEY, "tiny"), "a"), expected))
        self.assertFalse(torch.equal(numbers(Step(0, (2,), (), KEY + 1, "tiny"), "a"), expected))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_input_and_output_isolation(self):
        torch = self.t
        cache = []

        def example(step, x):
            self.assertEqual(x.dtype, torch.float64)
            x.add_(7)
            cache.append(x)
            return x

        out = transform(example, self.step, self.logits)
        cache[0].zero_()
        self.assertEqual(out.dtype, torch.float64)
        self.assertTrue(bool((out == 7).all()))
        self.assertTrue(bool((self.logits == 0).all()))

    def test_bad_outputs_and_rng_restoration(self):
        torch = self.t
        self.logits[0] = -math.inf
        initial = torch.get_rng_state()
        for bad in (
            lambda s, x: x[:2],
            lambda s, x: x[None, :],
            lambda s, x: x.int(),
            lambda s, x: x.tolist(),
            lambda s, x: x.fill_(-math.inf),
            lambda s, x: x.fill_(math.nan),
            lambda s, x: x.fill_(math.inf),
            lambda s, x: x.zero_(),
            lambda s, x: x + torch.rand_like(x),
        ):
            with self.subTest(plugin=bad), self.assertRaises(ValueError):
                transform(bad, self.step, self.logits)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

        def failing(s, x):
            torch.rand(2)
            raise RuntimeError("failure inside the watermark")

        with self.assertRaisesRegex(RuntimeError, "inside the watermark"):
            transform(failing, self.step, self.logits)
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))

    def test_reference_fixed_partition(self):
        # Reference mask vectors for little-endian NumPy int64 keys, 8 of 32 green.
        for key, green in [
            (0, [6, 13, 14, 16, 17, 18, 22, 27]),
            (KEY, [3, 9, 10, 12, 20, 26, 27, 31]),
        ]:
            expected = self.logits.double()
            expected[green] = 2
            for step in [Step(0, (1,), (), key, "m"), Step(2, (0,), (9, 3), key, "m")]:
                actual = transform(Unigram(), step, self.logits)
                self.assertTrue(self.t.equal(actual, expected))

    @unittest.skipUnless(find_spec("transformers"), "install the hf extra")
    def test_transformers_lefthash(self):
        from transformers import WatermarkLogitsProcessor

        ref = WatermarkLogitsProcessor(
            vocab_size=32,
            device="cpu",
            hashing_key=KEY,
            seeding_scheme="lefthash",
            context_width=1,
            greenlist_ratio=0.25,
            bias=2.0,
        )
        for token in (0, 11, 18, 11):
            step = Step(1, (1,), (token,), KEY, "model")
            expected = ref(self.t.tensor([step.prefix_ids]), self.logits.double()[None, :])
            self.assertTrue(self.t.equal(transform(KGW(), step, self.logits), expected[0]))

    def test_gamma_against_definition(self):
        # Direct shuffled CDF difference from Hu et al., Definition 13.
        torch = self.t
        mass = torch.tensor([0.0, 0.44, 0.45, 0.11], dtype=torch.float64)
        average = torch.zeros_like(mass)
        for ids in permutations(range(4)):
            order = torch.tensor(ids)
            cdf = mass[order].cumsum(0)
            transformed = (2 * cdf - 1).clamp_min(0)
            q = torch.diff(transformed, prepend=torch.zeros(1, dtype=torch.float64))
            result = _gamma_reweight(mass.log(), order).softmax(0)
            torch.testing.assert_close(result[order], q, rtol=0, atol=1e-14)
            average += result / 24
        torch.testing.assert_close(average, mass, rtol=0, atol=1e-14)
        # Small atoms after the crossing should retain finite log scores.
        raw = torch.tensor([0.0, -100.0, -200.0], dtype=torch.float64)
        out = _gamma_reweight(raw, torch.arange(3))
        self.assertAlmostEqual(float(out[-1]), -200 + math.log(2))

    def test_gamma_context_history(self):
        original = self.logits.double()
        gamma = Gamma(context_width=2)
        first = transform(gamma, Step(0, (1, 2, 3), (), KEY, "x"), original)
        other = transform(gamma, Step(1, (7, 2), (3,), KEY, "x"), original)
        repeated = transform(gamma, Step(2, (1, 2, 3), (2, 3), KEY, "x"), original)
        self.assertFalse(self.t.equal(first, original))
        self.assertTrue(self.t.equal(other, first))
        self.assertTrue(self.t.equal(repeated, original))

    def test_all_marks_and_example(self):
        torch = self.t
        initial = torch.get_rng_state()
        plugin = load_plugin(f"{EXAMPLE}:mark")
        self.logits[2:5] = -math.inf
        for proc in [*builtins().values(), plugin]:
            a = transform(proc, self.step, self.logits)
            b = transform(proc, self.step, self.logits)
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(bool(torch.isneginf(a[2:5]).all()))
        self.assertTrue(torch.equal(initial, torch.get_rng_state()))
        self.assertGreater(float(transform(plugin, self.step, self.logits).max()), 0)
        sharp = self.logits.double()
        sharp[0] = 300
        self.assertTrue(torch.equal(transform(plugin, self.step, sharp), sharp))
