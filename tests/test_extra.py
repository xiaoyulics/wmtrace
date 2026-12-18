"""Generation rules, branch history and CPU reference checks without a model download."""

from dataclasses import FrozenInstanceError, asdict
import hashlib
from importlib.util import find_spec
from itertools import permutations
import math
import unittest

from wmtrace.algorithms import Gamma, KGW, Step, builtins, describe, transform
from wmtrace.extra import (
    Delta,
    DiPmark,
    SWEET,
    SynthID,
    _delta_reweight,
    _dip_reweight,
    _synthid_keys,
    registry,
)


KEY = 15485863


def step(prompt=(1, 2, 3), generated=(), key=KEY):
    return Step(len(generated), prompt, generated, key, "toy")


class ExtraRegistry(unittest.TestCase):
    def test_frozen_defaults(self):
        first, second = registry(), registry()
        self.assertEqual(first, second)
        self.assertEqual(set(first), {"sweet", "delta", "dipmark", "synthid"})
        for name, method in first.items():
            self.assertIsNot(method, second[name])
            self.assertTrue(callable(method))
            self.assertEqual(builtins()[name], method)
            self.assertEqual(describe(method)["name"], name)
            self.assertEqual(describe(method)["params"], asdict(method))
            self.assertFalse(any("key" in field for field in asdict(method)))
            with self.assertRaises(FrozenInstanceError):
                method.extra = True

    def test_parameters(self):
        for method, values in (
            (SWEET, {"threshold": -1}),
            (SWEET, {"threshold": math.nan}),
            (SWEET, {"gamma": 0}),
            (SWEET, {"delta": math.inf}),
            (Delta, {"context_width": False}),
            (DiPmark, {"context_width": 0}),
            (DiPmark, {"alpha": 0.5001}),
            (DiPmark, {"alpha": -0.1}),
            (DiPmark, {"alpha": math.nan}),
            (SynthID, {"ngram_len": 1}),
            (SynthID, {"context_history_size": 0}),
            (SynthID, {"depth": False}),
            (SynthID, {"sampling_table_seed": 2**64}),
            (SynthID, {"sampling_table_size": 2**24 + 1}),
            (SynthID, {"skip_first_ngram_calls": 1}),
        ):
            with self.subTest(method=method, values=values), self.assertRaises(ValueError):
                method(**values)


@unittest.skipUnless(find_spec("torch"), "install torch for generation checks")
class ExtraMethods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.t = torch

    def test_cold_start_masks_and_rng(self):
        t = self.t
        raw = t.linspace(-2, 1, 31)
        raw[2:7] = -math.inf
        original = raw.clone()
        rng = t.get_rng_state()
        empty = step(prompt=())
        for name, method in registry().items():
            with self.subTest(name=name):
                a = transform(method, empty, raw)
                transform(method, step(generated=(2, 9, 3)), raw)
                b = transform(method, empty, raw)
                self.assertTrue(t.equal(a, b))
                self.assertTrue(t.isneginf(a[2:7]).all())
                self.assertTrue(t.isfinite(a).any())
                self.assertTrue(t.equal(raw, original))
                self.assertTrue(t.equal(rng, t.get_rng_state()))
                self.assertEqual(a.dtype, t.float64)
                sole = t.full_like(raw, -math.inf)
                sole[7] = -10000
                self.assertEqual(float(transform(method, empty, sole).softmax(0)[7]), 1)
                for value in (math.inf, math.nan, -math.inf):
                    with self.assertRaises(ValueError):
                        transform(method, empty, t.full_like(raw, value))

    def test_sweet_threshold_in_nats_is_strict(self):
        t = self.t
        raw = t.tensor([0.0, 0.0, -math.inf, -math.inf], dtype=t.float64)
        self.assertTrue(t.equal(transform(SWEET(threshold=math.log(2)), step(), raw), raw))
        sharp = t.tensor([2000.0, 0.0, 0.0, -math.inf], dtype=t.float64)
        self.assertTrue(t.equal(transform(SWEET(), step(), sharp), sharp))
        flat = t.zeros(32, dtype=t.float64)
        active = transform(SWEET(), step(), flat)
        self.assertTrue(t.equal(active, transform(KGW(), step(), flat)))
        self.assertEqual(int((active == 2).sum()), 8)
        self.assertTrue(t.equal(transform(SWEET(), step(prompt=()), flat), flat))

    def test_context_is_per_path_and_includes_the_prompt_tail(self):
        t = self.t
        raw = t.zeros(97, dtype=t.float64)
        for method in (Delta(2), DiPmark(2)):
            initial = transform(method, step(), raw)
            repeated = transform(method, step(generated=(2, 3)), raw)
            same_tail = transform(method, step((7, 2), (3,)), raw)
            other_tail = transform(method, step((7, 9), (3,)), raw)
            self.assertTrue(t.equal(initial, same_tail))
            self.assertFalse(t.equal(initial, other_tail))
            self.assertTrue(t.equal(repeated, raw))
            self.assertTrue(t.equal(initial, transform(method, step(), raw)))

    def test_delta_inverse_cdf_skips_flat_intervals(self):
        t = self.t
        raw = t.tensor([-math.inf, 0, -math.inf, 0, -math.inf], dtype=t.float64)
        for code, expected in ((0, 1), (0.49, 1), (0.5, 3), (math.nextafter(1.0, 0), 3)):
            out = _delta_reweight(raw, t.tensor(code, dtype=t.float64))
            self.assertEqual(t.where(out.isfinite())[0].tolist(), [expected])
            self.assertEqual(float(out[expected]), 0)
        weights = t.tensor([1, 2, 5], dtype=t.float64)
        counts = [0] * 3
        for i in range(64):
            code = t.tensor((i + 0.5) / 64, dtype=t.float64)
            counts[int(_delta_reweight(weights.log(), code).argmax())] += 1
        self.assertEqual(counts, [8, 16, 40])

    def test_delta_keyed_uniform_reference(self):
        t = self.t
        payload = b"".join(i.to_bytes(8, "little") for i in (KEY, 2, 3))
        digest = hashlib.blake2s(payload, digest_size=8, person=b"wmdelta1").digest()
        gen = t.Generator(device="cpu").manual_seed(int.from_bytes(digest, "little"))
        code = float(t.rand((), dtype=t.float64, generator=gen))
        raw = t.linspace(-5, 1, 31, dtype=t.float64)
        cdf = raw.softmax(0).cumsum(0)
        expected = next(i for i, cutoff in enumerate(cdf) if code < float(cutoff))
        out = transform(Delta(2), step(), raw)
        self.assertEqual(t.where(out.isfinite())[0].tolist(), [expected])

    def test_dipmark_definition_and_permutation_average(self):
        t = self.t
        p = t.tensor([0.05, 0.15, 0.3, 0.5], dtype=t.float64)
        for alpha in (0.0, 0.25, 0.45, 0.5):
            laws = []
            for perm in permutations(range(4)):
                order = t.tensor(perm)
                cdf = t.cat((p.new_zeros(1), p[order].cumsum(0)))
                target = (cdf - alpha).relu() + (cdf - (1 - alpha)).relu()
                q = _dip_reweight(p.log(), order, alpha).softmax(0)
                t.testing.assert_close(q[order], target.diff(), rtol=0, atol=1e-14)
                laws.append(q)
            t.testing.assert_close(t.stack(laws).mean(0), p, rtol=0, atol=1e-14)

    def test_dipmark_endpoints_and_tiny_tail(self):
        t = self.t
        p = t.zeros(32, dtype=t.float64)
        self.assertTrue(t.equal(transform(DiPmark(alpha=0), step(), p), p))
        gamma = transform(Gamma(), step(), p)
        self.assertTrue(t.equal(transform(DiPmark(alpha=0.5), step(), p), gamma))
        q = transform(DiPmark(), step(), p).softmax(0)
        self.assertEqual(int((q == 0).sum()), 8)
        self.assertEqual(int((q == 1 / 32).sum()), 16)
        raw = t.tensor([0.0, -1200.0], dtype=t.float64)
        tail = _dip_reweight(raw, t.arange(2), 0.25)
        self.assertAlmostEqual(float(tail[1]), -1200 + math.log(2))

    def test_synthid_ignores_prompt_and_expires_history(self):
        t = self.t
        raw = t.linspace(-3, 1, 37, dtype=t.float64)
        mark = SynthID(ngram_len=3, context_history_size=2, skip_first_ngram_calls=True)
        for generated in ((), (1,)):
            self.assertTrue(t.equal(transform(mark, step(generated=generated), raw), raw))
        first = transform(mark, step(generated=(1, 2)), raw)
        self.assertFalse(t.equal(first, raw))
        self.assertTrue(t.equal(first, transform(mark, step((9, 4), (1, 2)), raw)))
        self.assertTrue(t.equal(transform(mark, step(generated=(1, 2, 1, 2)), raw), raw))
        after_expiry = transform(mark, step(generated=(1, 2, 3, 1, 2)), raw)
        self.assertTrue(t.equal(after_expiry, first))
        self.assertFalse(t.equal(first, transform(mark, step(generated=(1, 2), key=123), raw)))

    @unittest.skipUnless(find_spec("transformers"), "install transformers for reference parity")
    def test_synthid_matches_hf_stateful_cpu_processor(self):
        from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor

        t = self.t
        key = 2**64 - 1
        prompt = (5, 1, 6)
        generated = (0, 1, 2, 1, 2, 1, 2, 8, 1, 2, 1, 2, 3, 0)
        raw = t.linspace(-1, 1, 37, dtype=t.float64)
        raw[7], raw[3] = -math.inf, -1200
        for method in (SynthID(), SynthID(3, 4, 2, 61, 17, True), SynthID(3, 5, 8, 777, 90)):
            options = asdict(method)
            options["keys"] = _synthid_keys(key, options.pop("depth"))
            hf = SynthIDTextWatermarkLogitsProcessor(device=t.device("cpu"), **options)
            for i in range(len(generated) + 1):
                history = generated[:i]
                expected = hf(t.tensor([prompt + history]), raw[None, :].clone())[0]
                expected[expected == t.finfo(raw.dtype).min] = -math.inf
                result = transform(method, step(prompt, history, key), raw)
                t.testing.assert_close(result, expected, rtol=0, atol=0)
