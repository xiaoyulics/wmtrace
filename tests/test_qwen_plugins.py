"""Custom study plugins are trusted at capture time and inert on replay."""

import gzip
import hashlib
from importlib.util import find_spec
from itertools import islice
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import qwen
from wmtrace.qwen_tools import QwenReader


class PluginEvidence(unittest.TestCase):
    def test_registration_and_cross_row_drift(self):
        with gzip.open(qwen.bundled_paths()[0], "rb") as f:
            rows = [json.loads(line) for line in islice(f, 2)]
        for row in rows:
            for field in ("arms", "first"):
                row[field]["my-id"] = row[field].pop("unigram")
            first = json.dumps(row["first"], sort_keys=True, separators=(",", ":"))
            row["first_sha256"] = hashlib.sha256(first.encode()).hexdigest()
            row["plugins"] = {"my-id": dict(name="test", params={}, source_sha256="7" * 64)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.jsonl"

            def save():
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            save()
            reader = QwenReader([path])
            with patch("wmtrace.algorithms.load_plugin", side_effect=AssertionError):
                result = reader.call("qwen_overview", {})
                self.assertEqual(result["models"][0]["plugins"], rows[0]["plugins"])
                point = reader.call(
                    "qwen_compare", dict(model=0, target="my-id", reference="kgw", lag=1)
                )
                self.assertEqual(
                    point["contributors"]["items"][0]["reference_id"], "qwen-0-0-1-kgw"
                )
            rows[1]["plugins"]["my-id"]["params"]["delta"] = 2
            save()
            with self.assertRaisesRegex(ValueError, "mixed model metadata"):
                qwen.verify([path])
            rows[1]["plugins"]["reserved"] = rows[1]["plugins"]["my-id"]
            save()
            with self.assertRaisesRegex(ValueError, "plugin registry"):
                qwen.verify([path])

    @unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "needs HF extra")
    def test_registration_preserves_the_original_draws(self):
        from examples.qwen import run
        import torch

        with patch.object(run, "load_plugin", side_effect=AssertionError):
            for specs in (["kgw=file:mark"], ["a=f:m", "a=g:m"], ["a=f:m", "bad!"]):
                with self.assertRaises(ValueError):
                    run.load_plugins(specs)
        example = Path(__file__).resolve().parents[1] / "examples" / "my_watermark.py"
        plugins = run.load_plugins([f"my-id={example}:mark", f"another={example}:mark"])
        args = SimpleNamespace(model="test", seeds=3, methods=list(qwen.ARMS))
        raw = torch.linspace(-2, 2, 128)
        raw[:2] = -torch.inf
        plain = run.first_draw(raw, [3, 5], args)
        with_plugins = run.first_draw(raw, [3, 5], args, plugins=plugins)
        for before, after in zip(plain, with_plugins):
            for seed, row in before.items():
                combined = after[seed].copy()
                self.assertEqual(combined.pop("my-id"), combined.pop("another"))
                self.assertEqual(combined, row)
