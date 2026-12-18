"""Local snapshot and model portability checks, including masked output slots."""

from __future__ import annotations

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wmtrace.models import HFEngine, MODEL_360M, REVISION_360M, _manifest


class LocalSnapshots(unittest.TestCase):
    def test_local_files_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for options in (dict(threads=True), dict(template="bad"), {}):
                with self.assertRaises(ValueError):
                    HFEngine(root, **options)
            (root / "config.json").write_text("{}")
            (root / "pytorch_model.bin").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "safetensors"):
                HFEngine(root)

    def test_sharded_digest_and_invalid_reference(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            index = root / "model.safetensors.index.json"
            shard = root / "a.safetensors"
            shard.write_bytes(b"first")
            index.write_text(json.dumps({"weight_map": {"x": shard.name}}))
            a = _manifest(root)
            shard.write_bytes(b"second")
            b = _manifest(root)
            self.assertNotEqual(a, b)
            for name in ("../other.safetensors", "absent.safetensors", "weights.bin"):
                index.write_text(json.dumps({"weight_map": {"x": name}}))
                with self.assertRaisesRegex(ValueError, "shard"):
                    _manifest(root)
            (root / "adapter_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "adapter"):
                _manifest(root)


@unittest.skipUnless(
    all(find_spec(m) for m in ("torch", "transformers", "tokenizers")),
    "install the hf extra to exercise a second architecture",
)
class PaddedGPT2(unittest.TestCase):
    def test_random_tiny_raw_model(self):
        # Offline synthetic model to exercise non-chat tokenization, sparse
        # vocabularies and a Transformers architecture different from SmolLM2.
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        tok = Tokenizer(
            models.WordLevel({"<unk>": 0, "a": 1, "b": 2, "c": 3, "<end>": 4}, unk_token="<unk>")
        )
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok, unk_token="<unk>", eos_token="<end>"
        )
        cfg = GPT2Config(
            vocab_size=16,
            n_embd=16,
            n_layer=1,
            n_head=1,
            n_positions=32,
            bos_token_id=1,
            eos_token_id=4,
        )
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model = GPT2LMHeadModel(cfg)
            model.generation_config.eos_token_id = [4, 3]
            model.save_pretrained(folder, safe_serialization=True)
            tokenizer.save_pretrained(folder)
            with self.assertRaisesRegex(ValueError, "chat template"):
                HFEngine(folder, template="chat")
            engine = HFEngine(folder)
            self.assertEqual(engine.template, "raw")
            self.assertNotIn(folder, json.dumps(engine.info))
            self.assertEqual(engine.context_limit, 32)
            self.assertEqual(engine.eos_ids, {3, 4})
            ids = engine.encode("a b")
            self.assertEqual(ids, [1, 2])
            engine.start(ids)
            first = engine.logits(ids)
            self.assertEqual(first.dtype, torch.float32)
            self.assertEqual(first.device.type, "cpu")
            self.assertEqual(first.shape, (16,))
            self.assertTrue(torch.isfinite(first[:5]).all())
            self.assertTrue(torch.isneginf(first[5:]).all())
            self.assertEqual(engine.info["masked_ids"], 11)
            engine.logits([*ids, 2])
            self.assertTrue(torch.equal(first, engine.logits(ids)))
            with self.assertRaisesRegex(ValueError, "padded"):
                engine.logits([*ids, 7])
            with self.assertRaisesRegex(ValueError, "prompt"):
                engine.logits([1, 1])


@unittest.skipUnless(
    os.environ.get("WMTRACE_SNAPSHOT_2"), "set WMTRACE_SNAPSHOT_2 for SmolLM2-360M"
)
class RealSnapshot(unittest.TestCase):
    def test_chat_rewind_and_full_reference(self):
        import torch

        engine = HFEngine(os.environ["WMTRACE_SNAPSHOT_2"])
        self.assertEqual(engine.info["model"], MODEL_360M)
        self.assertEqual(engine.info["revision"], REVISION_360M)
        self.assertEqual(engine.template, "chat")
        self.assertEqual(engine.vocab_size, 49152)
        self.assertEqual(engine.info["masked_ids"], 0)
        self.assertEqual(engine.eos_ids, {2})
        prompt = engine.encode("A radio astronomer receives a message.")
        engine.start(prompt)
        first = engine.logits(prompt)
        prefix = prompt + [int(first.argmax())]
        second = engine.logits(prefix)
        with torch.inference_mode():
            truth = engine._model(input_ids=torch.tensor([prefix]), use_cache=False).logits[0, -1]
        torch.testing.assert_close(second, truth, atol=2e-4, rtol=2e-5)
        engine.logits(prefix + [100, 200])
        self.assertTrue(torch.equal(first, engine.logits(prompt)))
        self.assertTrue(torch.equal(second, engine.logits(prefix)))
