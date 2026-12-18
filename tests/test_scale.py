"""Synthetic seed blocks exercise replay, censoring and trace lookup without inference."""

import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from elsewhen.scale import ARMS, _gumbel, analyze


def digest(row):
    data = json.dumps(row["first"], sort_keys=True, separators=(",", ":"))
    row["first_sha256"] = hashlib.sha256(data.encode()).hexdigest()


def record(seed=1, index=0, model="small"):
    first = {}
    for arm in ("plain", "kgw", "unigram", "gamma"):
        rows = []
        for i in range(20):
            score = {0: 0.0, 2: -0.9}.get(i, -30.0)
            marked = score + 2.0 if arm == "kgw" and i == 2 else score
            rows.append([i, score, marked, _gumbel(seed, i)])
        first[arm] = sorted(rows, key=lambda r: (-r[2], r[0]))
    arms = {k: [0, 4, 5, 20] if seed == 1 else [0, 20] for k in ("plain", *ARMS)}
    if seed == 1:
        arms["kgw"] = [2, 4, 7, 20]
    labels = {str(i): str(i) for ids in arms.values() for i in ids}
    row = dict(
        schema="elsewhen.scale/1",
        model=model,
        revision="synthetic",
        field="splitmix64-32-12-20-v1",
        seed=seed,
        horizon=5,
        key=15485863,
        vocab_size=21,
        masked_ids=0,
        eos_ids=[20],
        prompt_index=index,
        prompt=f"Example {index}",
        prompt_ids=[index],
        config_sha256="0" * 64,
        device="cpu",
        dtype="float32",
        batch=2,
        torch="test",
        numpy="test",
        transformers="test",
        arms=arms,
        labels=labels,
        first=first,
    )
    digest(row)
    return row


class TestScale(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, rows, name="sample.jsonl"):
        path = self.root / name
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        path.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
        return path

    def test_curves_link_to_exact_survivors(self):
        files = [
            self.write([record(s, i, m) for i in (0, 1) for s in (1, 2)], name)
            for m, name in (("small", "a.jsonl"), ("large", "b.jsonl.gz"))
        ]
        result = analyze(files)
        self.assertEqual(result, analyze(files))
        json.dumps(result, allow_nan=False)
        views = {v["id"]: v for v in result["views"]}
        self.assertEqual(len(views), 56)
        self.assertEqual(result["report"]["seeds"], [1, 2])
        for model in result["report"]["models"]:
            kgw = model["arms"]["kgw"]
            self.assertEqual((kgw["first_changed"], kgw["resplit"]), (2, 2))
            curve = kgw["curve"]
            self.assertEqual([p["n"] for p in curve], [4, 4, 2, 2, 0])
            self.assertEqual([p["rate"] for p in curve], [0.5, 0.0, 1.0, 0.0, None])
            self.assertEqual((curve[0]["lo"], curve[0]["hi"]), (0.0, 1.0))
            self.assertIsNone(curve[2]["lo"])
            for point in curve:
                ids = point["ids"]
                lag = point["lag"]
                self.assertEqual(len(ids), point["n"])
                self.assertEqual(
                    sum(views[k]["a_ids"][lag] != views[k]["b_ids"][lag] for k in ids),
                    point["changed"],
                )
            self.assertEqual(model["arms"]["warm"]["first_changed"], 0)

    def test_bundled_gamma(self):
        from elsewhen.field import bundled_paths

        data = analyze(bundled_paths())
        self.assertEqual(len(data["views"]), 5376)
        for m, expected in zip(
            data["report"]["models"], [(151, 87, 135, 377), (129, 78, 119, 376)]
        ):
            arm = m["arms"]["gamma"]
            point = arm["curve"][12]
            self.assertEqual(
                (arm["first_changed"], arm["resplit"], point["changed"], point["n"]), expected
            )

    def test_balanced_grid(self):
        a, b, c = record(), record(2), record(index=1)
        for rows in ([a, a], [a, b, c], [b], [c], [a, b, record(model="large")]):
            with self.assertRaises(ValueError):
                analyze([self.write(rows)])

    def test_first_draw_audit(self):
        row = record()
        row["first"]["kgw"][0][3] += 0.1
        with self.assertRaisesRegex(ValueError, "checksum"):
            analyze([self.write([row])])
        digest(row)
        with self.assertRaisesRegex(ValueError, "field mismatch"):
            analyze([self.write([row])])
        row = record()
        row["arms"]["kgw"] = [3, 4, 7, 20]
        row["labels"]["3"] = row["labels"].pop("2")
        with self.assertRaisesRegex(ValueError, "winner mismatch"):
            analyze([self.write([row])])

    def test_continuation_constraints(self):
        row = record()
        row["arms"]["warm"][2] = 4
        with self.assertRaisesRegex(ValueError, "shared winner"):
            analyze([self.write([row])])
        for path in ([2, 20, 7, 20], [2, 4, 7]):
            row = record()
            row["arms"]["kgw"] = path
            with self.assertRaisesRegex(ValueError, "EOS"):
                analyze([self.write([row])])
