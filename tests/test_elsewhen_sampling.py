"""Offline replay and shared-randomness checks for Sampling Lab."""

import json
import unittest
from unittest.mock import patch

from elsewhen import sampling


class SamplingLabTests(unittest.TestCase):
    def test_public_cases(self):
        cases = sampling.cases()
        self.assertEqual(len(cases), 8)
        self.assertEqual(len({c["id"] for c in cases}), 8)
        self.assertEqual(len({c["model"] for c in cases}), 2)
        for c in cases:
            self.assertEqual(
                set(c),
                set(
                    "id lab unit title description model seed prefix intervention at a b a_ids b_ids".split()
                ),
            )
            self.assertTrue(c["id"].startswith("sampling-"))
            self.assertEqual(c["lab"], "Sampling Lab")
            self.assertEqual(c["unit"], "token")
            pair = sampling.provenance(c["id"])
            self.assertEqual(c["at"], pair["at"])
            self.assertEqual(len(pair["noise_sha256"]), 24)
            for arm in ("a", "b"):
                tape = pair[arm]
                self.assertEqual(len(c[arm]), 24)
                self.assertEqual(c["prefix"] + "".join(c[arm]), tape["text"])
                ids = [s["id"] for s in tape["steps"][c["at"] :]]
                self.assertEqual(c[arm + "_ids"], ids)
                self.assertEqual(tape["seed"], c["seed"])
        cases[0]["a"][0] = "tampered"
        self.assertEqual(sampling.cases()[0]["a"][0], " rises")
        with self.assertRaises(ValueError):
            sampling.provenance("sampling-bakery-unknown")

    def test_observed_offsets_and_conditional_risk(self):
        report = sampling.verify()
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["verified"])
        self.assertFalse(report["noise_regenerated"])
        self.assertEqual(report["decisions"], 270)
        probes = {r["id"]: r for r in report["probes"]}
        warm = probes["sampling-bakery-warm"]
        self.assertEqual(warm["differing_offsets"], [0, *range(12, 24)])
        cool = probes["sampling-bakery-cool"]
        self.assertEqual(cool["differing_offsets"], [])
        self.assertGreater(cool["switch_probability"], warm["switch_probability"])
        radio = probes["sampling-signal-warm"]
        self.assertEqual(radio["differing_offsets"], [0, 1, *range(3, 24)])
        self.assertEqual(radio["support_size"], {"a": 8, "b": 16})
        self.assertEqual(radio["b_winner_probability"]["a"], 0.0)
        self.assertAlmostEqual(radio["b_winner_probability"]["b"], 0.0193793356)

    def test_gamma_and_temperature_share_post_intervention_logits(self):
        from elsewhen import evidence

        pulse = evidence("bakery")
        tapes = sampling.provenance("sampling-bakery-warm")
        self.assertEqual(pulse["noise_sha256"], tapes["noise_sha256"])
        for arm in ("a", "b"):
            for lag, frame in enumerate(pulse["steps"]):
                step = tapes[arm]["steps"][tapes["at"] + lag]
                self.assertEqual(step["id"], frame[arm]["id"])
                if lag == 0 and arm == "b":
                    continue  # Gamma retains a different candidate set at intervention.
                rows = frame[arm]["rows"]
                self.assertEqual(
                    [(t, raw, g) for t, raw, _, g in rows],
                    [(t, raw, g) for t, raw, _, g in step["rows"][: len(rows)]],
                )

    def test_rejects_an_extra_policy_change(self):
        records = sampling._records()
        records["bakery"]["branches"]["warm"]["steps"][4]["policy"]["temperature"] = 1.5
        with patch.object(sampling, "_records", return_value=records):
            with self.assertRaisesRegex(ValueError, "one policy"):
                sampling.verify()

    def test_rejects_nonwinning_draw_change(self):
        records = sampling._records()
        record = records["signal"]
        parent = record["a"]["steps"][4]
        branch = record["branches"]["warm"]["steps"][4]
        shared = {row[0] for row in parent["rows"]}
        row = next(r for r in branch["rows"] if r[0] in shared and r[0] != branch["id"])
        row[3] -= 1
        with patch.object(sampling, "_records", return_value=records):
            with self.assertRaisesRegex(ValueError, "noise mismatch"):
                sampling.verify()

    def test_checksum(self):
        with patch.object(sampling, "_SHA256", "bad"):
            with self.assertRaisesRegex(ValueError, "checksum"):
                sampling.cases()
