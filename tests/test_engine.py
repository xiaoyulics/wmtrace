"""Optional CPU integration tests. Set WMTRACE_SNAPSHOT to the pinned directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from wmtrace.engine import Engine


class SnapshotTests(unittest.TestCase):
    def test_missing_or_bad_weights(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(ValueError, "missing model.safetensors"):
                Engine(path)
            (Path(path) / "model.safetensors").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "unexpected model.safetensors"):
                Engine(path)

    def test_invalid_threads(self):
        with self.assertRaises(ValueError):
            Engine(threads=0)


@unittest.skipUnless(os.environ.get("WMTRACE_SNAPSHOT"), "set WMTRACE_SNAPSHOT for CPU integration")
class EngineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(os.environ["WMTRACE_SNAPSHOT"])
        pair = Path(__file__).resolve().parents[1] / "examples/hf_pair.json"
        cls.pair = json.loads(pair.read_text(encoding="utf-8"))
        cls.prompt = cls.engine.encode(cls.pair["prompt"])

    def test_template_ids_and_decode(self):
        engine = self.engine
        self.assertEqual(self.prompt, self.pair["prompt_ids"])
        self.assertEqual(engine.vocab_size, self.pair["vocab_size"])
        self.assertIn(2, engine.eos_ids)
        self.assertEqual(engine.info["revision"], self.pair["revision"])
        self.assertNotIn(os.environ["WMTRACE_SNAPSHOT"], json.dumps(engine.info))
        for label in ("clean", "marked"):
            row = self.pair[label]
            self.assertEqual(engine.decode(row["ids"]), "".join(row["pieces"]))
            self.assertEqual([engine.piece(t) for t in row["ids"]], row["pieces"])

    def test_rollbacks_and_reentry_bitwise(self):
        import torch

        e = self.engine
        p, a, b = self.prompt, self.pair["clean"]["ids"], self.pair["marked"]["ids"]
        e.start(p)
        ref = [e.logits(p + a[:j]) for j in range(8)]
        self.assertEqual(tuple(ref[0].shape), (e.vocab_size,))
        self.assertEqual(ref[0].dtype, torch.float32)
        self.assertTrue(torch.isfinite(ref[0]).all())
        e.logits(p + a[:7]).fill_(0)
        self.assertTrue(torch.equal(ref[7], e.logits(p + a[:7])))
        for i in (4, 1, 0, 3):
            # Roll back, follow a different branch and revisit the ancestor.
            e.logits(p + a[:i] + b[:3])
            self.assertTrue(torch.equal(ref[i], e.logits(p + a[:i])))
            self.assertTrue(torch.equal(ref[i + 2], e.logits(p + a[: i + 2])))
        e.start(p)
        self.assertTrue(torch.equal(e.logits(p + a[:7]), ref[7]))

    def test_uncached_reference(self):
        import torch

        e = self.engine
        p = self.prompt
        e.start(p)
        prefix = p + self.pair["clean"]["ids"][:5]
        with torch.inference_mode():
            expected = e._model(
                input_ids=torch.tensor([prefix]), use_cache=False, logits_to_keep=1
            ).logits[0, -1]
        # Different GEMM shapes in one-pass decoding can produce minor drift.
        torch.testing.assert_close(e.logits(prefix), expected, atol=2e-4, rtol=2e-5)

    def test_hf_greenlist(self):
        import torch
        from transformers import WatermarkLogitsProcessor

        e = self.engine
        for prev, key, gamma in [(0, 2, 0.25), (23, 12345, 0.2), (e.vocab_size - 1, 15485863, 0.5)]:
            wm = WatermarkLogitsProcessor(
                vocab_size=e.vocab_size,
                device="cpu",
                greenlist_ratio=gamma,
                hashing_key=key,
                context_width=1,
                seeding_scheme="lefthash",
            )
            truth = wm(torch.tensor([[prev]]), torch.zeros(1, e.vocab_size))[0] > 0
            before = torch.get_rng_state()
            self.assertTrue(torch.equal(e.green(prev, key, gamma), truth))
            self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_invalid_prefix(self):
        e = self.engine
        e.start(self.prompt)
        for values in (
            [],
            [0],
            [1] * (e.context_limit + 1),
            self.prompt + [True],
            self.prompt + [e.vocab_size],
        ):
            with self.assertRaises(ValueError):
                e.logits(values)
        for args in [(0, -1, 0.25), (-1, 10, 0.25), (0, 10, 1.0)]:
            with self.assertRaises(ValueError):
                e.green(*args)
