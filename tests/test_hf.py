"""Offline parity tests. No model is loaded or downloaded."""

from __future__ import annotations

import json
import random
import unittest
from importlib.util import find_spec
from pathlib import Path

from wmtrace.hf import HFLeftHash


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "install the hf extra")
class HFParity(unittest.TestCase):
    def test_match_actual_logit_bias(self):
        import torch
        from transformers import WatermarkLogitsProcessor

        ids = (9, 0, 8, 9, 0, 21, 30, 4, 1, 2, 4, 1, 30, 30)
        for key, ratio in [(1, 0.25), (15485863, 0.5), (2**31 - 1, 0.18)]:
            with self.subTest(key=key, ratio=ratio):
                processor = WatermarkLogitsProcessor(
                    vocab_size=31,
                    device="cpu",
                    greenlist_ratio=ratio,
                    bias=2.0,
                    hashing_key=key,
                    seeding_scheme="lefthash",
                    context_width=1,
                )
                expected = [None]
                for i in range(1, len(ids)):
                    logits = processor(torch.tensor([ids[:i]]), torch.zeros(1, 31))
                    expected.append(logits[0, ids[i]].item() / 2.0)
                rng_before = torch.get_rng_state()
                self.assertEqual(HFLeftHash(31, ratio).score(ids, key), expected)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_hf_detector_counts_on_generated_pair(self):
        import torch
        from transformers import LlamaConfig, WatermarkDetector

        path = Path(__file__).resolve().parents[1] / "examples" / "hf_pair.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        adapter = HFLeftHash(data["vocab_size"], data["gamma"])
        detector = WatermarkDetector(
            model_config=LlamaConfig(vocab_size=data["vocab_size"], bos_token_id=1),
            device="cpu",
            watermarking_config={
                "greenlist_ratio": data["gamma"],
                "hashing_key": data["key"],
                "bias": data["bias"],
                "seeding_scheme": data["scheme"],
                "context_width": data["context_width"],
            },
            ignore_repeated_ngrams=False,
        )
        for label, count in [("clean", 35), ("marked", 65)]:
            with self.subTest(label=label):
                ids = tuple(data[label]["ids"])
                self.assertEqual(len(ids), 128)
                self.assertEqual(len(data[label]["pieces"]), len(ids))
                reference = detector(torch.tensor([ids]), return_dict=True)
                scores = adapter.score(ids, data["key"])
                self.assertIsNone(scores[0])
                self.assertEqual(reference.num_tokens_scored[0], len(scores) - 1)
                self.assertEqual(reference.num_green_tokens[0], sum(scores[1:]))
                self.assertEqual(sum(scores[1:]), count)

    def test_bank_all_splice_boundaries(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads((root / "examples" / "hf_pair.json").read_text("utf-8"))
        bank = json.loads((root / "src" / "wmtrace" / "bank.json").read_text("utf-8"))
        self.assertEqual(data, bank["pair"])
        scorer = HFLeftHash(data["vocab_size"], data["gamma"])
        cut = bank["cut"]
        clean = data["clean"]["ids"]
        marked = data["marked"]["ids"]
        keys = [data["key"], random.Random(bank["seed"]).randrange(1, 2**31)]
        for i, key in enumerate(keys):
            row = bank["rows"][i]
            seam = row[len(clean) + len(marked) :]
            self.assertEqual(len(seam), 1 + len(marked))
            self.assertEqual(int(seam[0]), scorer.score((clean[cut - 1], marked[0]), key)[1])
            for offset, last in enumerate(marked, 1):
                self.assertEqual(int(seam[offset]), scorer.score((last, clean[cut]), key)[1])

    def test_inputs(self):
        model = HFLeftHash(256)
        self.assertEqual(model.score((), 1), [])
        self.assertEqual(model.score((5,), 1), [None])
        for ids in [(1, 256), (5, -1), (2.0,), (True,)]:
            with self.assertRaises(ValueError):
                model.score(ids, 1)
        with self.assertRaises(ValueError):
            model.score((1, 7), 2**64)
        with self.assertRaises(ValueError):
            HFLeftHash(5, 0.01)
