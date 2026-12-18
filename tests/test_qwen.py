"""Offline first-token evidence, conditional contrasts and matched Qwen blocks."""

import copy
import gzip
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wmtrace import qwen


def refresh(row):
    first = json.dumps(row["first"], sort_keys=True, separators=(",", ":")).encode()
    row["first_sha256"] = hashlib.sha256(first).hexdigest()
    used = {str(i) for ids in row["arms"].values() for i in ids}
    row["labels"] = {i: row["labels"].get(i, str(i)) for i in used}


class TestQwen(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with gzip.open(qwen.bundled_paths()[0], "rb") as f:
            self.rows = [json.loads(line) for i, line in enumerate(islice(f, 66)) if i % 64 < 2]

    def capture(self, rows=None, name="tiny.jsonl"):
        path = self.root / name
        raw = b"".join(
            (json.dumps(r) + "\n").encode() for r in (self.rows if rows is None else rows)
        )
        path.write_bytes(gzip.compress(raw) if name.endswith(".gz") else raw)
        return [path]

    def test_verified_bundles(self):
        summary = qwen.verify()
        self.assertTrue(summary["verified"])
        self.assertTrue(summary["bundled"])
        self.assertEqual(
            (summary["rows"], summary["pairs"], summary["first_decisions"]), (3072, 21504, 24576)
        )
        self.assertEqual(
            [m["arms"]["gamma"] for m in summary["models"]],
            [dict(first_changed=649, resplit=426), dict(first_changed=521, resplit=317)],
        )
        self.assertEqual(set(summary["sha256"]), set(qwen.PANELS))
        for m in summary["models"]:
            self.assertEqual(summary["sha256"][m["model"]], qwen.PANELS[m["model"]][1])

    def test_pinned_bundle_rejects_suffix_edit(self):
        self.rows[0]["arms"]["kgw"][2] = 279
        refresh(self.rows[0])
        paths = self.capture(name="qwen-05b.jsonl.gz")
        with patch.object(qwen, "bundled_paths", return_value=paths):
            with self.assertRaisesRegex(ValueError, "checksum"):
                qwen.verify()

    def test_recall_and_replay(self):
        key = "qwen-0-1-4-kgw"
        evidence = qwen.evidence(key)
        self.assertEqual(evidence["record"]["seed"], 4)
        self.assertEqual(evidence["record"]["prompt_index"], 1)
        self.assertEqual(evidence["decisions"]["kgw"]["winner"], 15043)
        self.assertAlmostEqual(evidence["switch_probability"], 0.5769856373848172)
        json.dumps(evidence, allow_nan=False)
        for lane, name in (("a", "plain"), ("b", "kgw")):
            rows = evidence["race"][lane]
            active = [r for r in rows if r["prob"]]
            self.assertAlmostEqual(sum(r["prob"] for r in active), 1.0)
            for r in rows:
                if r["prob"]:
                    self.assertAlmostEqual(r["race"], math.log(r["prob"]) + r["gumbel"])
                else:
                    self.assertIsNone(r["race"])
            top = max(active, key=lambda r: (r["race"], -r["id"]))
            self.assertEqual(top["id"], evidence["record"]["arms"][name][0])
            self.assertEqual(top["label"], evidence["record"]["labels"][str(top["id"])])
        for bad in ("qwen-2-0-1-kgw", "qwen-0-0-0-kgw", "qwen-0-0-1-plain", "qwen-1-0-65-gamma"):
            with self.assertRaises(ValueError):
                qwen.evidence(bad)

    def test_curve_survival_and_paired_contrast(self):
        row = self.rows[0]
        # Shorten every arm with that first winner. Shared continuations are identical.
        for key, path in row["arms"].items():
            if path[0] == 264:
                row["arms"][key] = [264, 151643]
        row["labels"]["151643"] = "<|endoftext|>"
        refresh(row)
        paths = self.capture(name="local.jsonl.gz")
        data = qwen.analyze(paths)
        self.assertEqual(data, qwen.analyze(self.capture()))
        self.assertEqual(len(data["views"]), 28)
        key = "qwen-0-0-1-kgw"
        self.assertEqual(data["races"][key], qwen.evidence(key, paths)["race"])
        summary = data["report"]["models"][0]["arms"]
        kgw, unigram = summary["kgw"]["curve"], summary["unigram"]["curve"]
        self.assertEqual(kgw[0]["changed"], 1)
        self.assertEqual((kgw[0]["lo"], kgw[0]["hi"]), (0.0, 0.5))
        self.assertEqual(kgw[1]["n"], 4)  # EOS itself counts.
        self.assertEqual(kgw[2]["n"], 3)
        self.assertNotIn(key, kgw[2]["ids"])
        self.assertEqual(unigram[2]["n"], 4)
        contrast = unigram[2]["vs_kgw"]
        self.assertEqual(contrast["n"], 3)
        self.assertEqual(
            contrast["delta"],
            sum(
                int(r["arms"]["plain"][2] != r["arms"]["unigram"][2])
                - int(r["arms"]["plain"][2] != r["arms"]["kgw"][2])
                for r in self.rows[1:]
            )
            / 3,
        )

    def test_new_sparse_method(self):
        row = self.rows[0]
        token = row["arms"]["plain"][0]
        row["first"] = {
            "plain": row["first"]["plain"],
            "delta": [next(r for r in row["first"]["plain"] if r[0] == token)],
        }
        row["arms"] = {k: row["arms"]["plain"] for k in ("plain", "delta")}
        refresh(row)
        result = qwen.analyze(self.capture([row]))
        self.assertEqual(result["views"][0]["id"], "qwen-0-0-1-delta")
        self.assertEqual(result["views"][0]["intervention"], "Delta-Reweight")
        point = result["report"]["models"][0]["arms"]["delta"]["curve"][0]
        self.assertIsNone(point["lo"])
        self.assertIsNone(point["vs_kgw"])
        self.assertEqual(result["races"]["qwen-0-0-1-delta"]["b"][0]["prob"], 1.0)

    def test_rejects_inconsistent_evidence(self):
        row = self.rows[0]
        row["first"]["kgw"][0][3] += 0.01
        with self.assertRaisesRegex(ValueError, "checksum"):
            qwen.verify(self.capture())
        refresh(row)
        with self.assertRaisesRegex(ValueError, "field mismatch"):
            qwen.verify(self.capture())

    def test_rejects_invalid_trajectory(self):
        for key, idx, val, reason in (
            ("gamma", 1, 111, "shared winner"),
            ("kgw", 0, 23, "winner mismatch"),
            ("kgw", 1, 151643, "termination"),
        ):
            row = copy.deepcopy(self.rows[0])
            row["arms"][key][idx] = val
            refresh(row)
            with self.assertRaisesRegex(ValueError, reason):
                qwen.verify(self.capture([row]))
        row["masked_ids"] += 1
        with self.assertRaisesRegex(ValueError, "checkpoint mask"):
            qwen.verify(self.capture([row]))

    def test_rectangular_axes(self):
        a, b, c, d = self.rows
        for rows in ([a, a], [a, b, c], [b, d], [c, d]):
            with self.assertRaises(ValueError):
                qwen.verify(self.capture(rows))
