"""A synthetic panel tests the reconciliation gate without manufacturing model output."""

from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

from examples.qwen import reconcile
from wmtrace import qwen


def update(row):
    row["first_sha256"] = hashlib.sha256(reconcile._encode(row["first"])).hexdigest()
    used = {str(t) for path in row["arms"].values() for t in path}
    row["labels"] = {t: t for t in used}


def synthetic(seed, extended):
    names = reconcile.SHARED + (reconcile.EXTRA if extended else ())
    first, arms = {}, {}
    for name in names:
        rows = []
        for token in range(20):
            score = {0: 0.0, 2: -0.9}.get(token, -30.0)
            marked = score
            if name == "kgw" and token == 2:
                marked += 2.0
            if name == "gamma":
                marked += math.log(2.0)
            rows.append([token, score, marked, qwen._gumbel(seed, token)])
        rows.sort(key=lambda r: (-r[2], r[0]))
        first[name] = rows[:1] if name == "delta" else rows
        arms[name] = [2, 4, 7, 20] if name == "kgw" and seed == 1 else [0, 4, 5, 20]
    row = dict(
        schema="wmtrace.qwen/1",
        model="synthetic",
        revision="fixture",
        batch=2,
        config_sha256="0" * 64,
        device="cpu",
        dtype="float32",
        eos_ids=[20],
        field="splitmix64-32-12-20-v1",
        horizon=4,
        key=15485863,
        masked_ids=0,
        numpy="test",
        prompt="Test",
        prompt_ids=[1],
        prompt_index=0,
        seed=seed,
        torch="test",
        transformers="test",
        vocab_size=21,
        arms=arms,
        first=first,
    )
    update(row)
    return row


class TestReconciliation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = [synthetic(s, False) for s in (1, 2)]
        self.b = [synthetic(s, True) for s in (1, 2)]
        self.output = self.root / "joint.jsonl.gz"
        self.audit = self.root / "report.json"

    def invoke(self, output=True):
        paths = [self.root / "original.jsonl", self.root / "replica.jsonl.gz"]
        for rows, path in zip((self.a, self.b), paths):
            data = b"".join(reconcile._encode(row) + b"\n" for row in rows)
            path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
        cmd = [*map(str, paths), "--audit", str(self.audit)]
        if output:
            cmd.extend(["--output", str(self.output)])
        with redirect_stdout(io.StringIO()) as out:
            code = reconcile.main(cmd)
        audit = json.loads(self.audit.read_bytes())
        self.assertEqual(audit, json.loads(out.getvalue()))
        return code, audit

    def test_exact_match_pins_bytes_and_order(self):
        self.b.reverse()
        code, audit = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(audit["common_cells"], 2)
        self.assertEqual(audit["arms"]["kgw"]["original_tokens"], 8)
        self.assertEqual(audit["arms"]["kgw"]["different_paths"], 0)
        data = self.output.read_bytes()
        raw = gzip.decompress(data)
        self.assertEqual([json.loads(line) for line in raw.splitlines()], list(reversed(self.b)))
        self.assertEqual(audit["merged_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(audit["gzip_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(qwen.verify([self.output])["first_decisions"], 16)
        self.invoke()
        self.assertEqual(data, self.output.read_bytes())

    def test_late_difference_blocks_output_even_with_same_winner(self):
        self.b[0]["arms"]["kgw"][2] = 8
        update(self.b[0])
        self.output.write_bytes(b"previous result")
        code, audit = self.invoke()
        self.assertEqual(code, 1)
        self.assertTrue(audit["replica"]["verified"])
        self.assertEqual(audit["arms"]["kgw"]["first_winner_mismatches"], 0)
        self.assertEqual(audit["arms"]["kgw"]["unequal_positions"], 1)
        self.assertEqual(audit["examples"][0]["lag"], 2)
        self.assertEqual(self.output.read_bytes(), b"previous result")

    def test_first_draw_metadata_and_label_must_all_match(self):
        for row in self.b:
            row["device"] = "cuda"
            row["first"]["gamma"][1][2] -= 0.01
            update(row)
            row["labels"]["4"] = "four"
        code, audit = self.invoke(output=False)
        self.assertEqual(code, 1)
        self.assertEqual(audit["metadata_mismatches"], {"device": 2})
        self.assertEqual(audit["label_mismatches"], 2)
        self.assertEqual(audit["arms"]["gamma"]["first_evidence_mismatches"], 2)
        self.assertFalse(self.output.exists())

    def test_missing_cell(self):
        self.b.pop()
        code, audit = self.invoke()
        self.assertEqual(code, 1)
        self.assertEqual(audit["missing_cells"], 1)
        self.assertFalse(self.output.exists())

    def test_invalid_record_is_rejected_before_merging(self):
        self.a[0]["first_sha256"] = "0" * 64
        code, audit = self.invoke()
        self.assertEqual(code, 2)
        self.assertFalse(audit["original"]["verified"])
        self.assertTrue(audit["replica"]["verified"])
        self.assertFalse(self.output.exists())
