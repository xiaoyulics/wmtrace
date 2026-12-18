import json
import math
import unittest
from decimal import Decimal, localcontext

from wmtrace.risk import _fpr_upper, audit_scores


def row(i, score=0.1, label=0, key="k", **extra):
    return {"id": str(i), "key_id": key, "score": score, "label": label, **extra}


class RiskTests(unittest.TestCase):
    def test_inclusive_threshold_and_held_out_counts(self):
        rows = [row(i, score=(0.5 if i < 4 else 0.4)) for i in range(20)]
        rows += [row(20, 0.5, 1), row(21, 0.2, 1)]
        report = audit_scores(iter(rows), threshold=0.5)
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))
        (cell,) = report["cells"]
        self.assertEqual(cell["group"], "all")
        self.assertEqual((cell["fp"], cell["negatives"], cell["fpr"]), (4, 20, 0.2))
        self.assertEqual((cell["tp"], cell["positives"], cell["tpr"]), (1, 2, 0.5))
        self.assertAlmostEqual(cell["fpr_upper"], 0.40102811733197463, places=13)
        self.assertFalse(report["supports_target"])

    def test_zero_error_budget_and_boundary(self):
        small = audit_scores([row(0)], threshold=1, target=1e-5)
        self.assertEqual(small["zero_fp_required"], 299572)
        for n, passes in [(298, False), (299, True)]:
            report = audit_scores((row(i) for i in range(n)), threshold=1)
            self.assertEqual(report["zero_fp_required"], 299)
            self.assertEqual(report["supports_target"], passes)
            (cell,) = report["cells"]
            self.assertEqual(cell["supports_target"], passes)
            self.assertAlmostEqual(cell["fpr_upper"], 1 - 0.05 ** (1 / n))
            self.assertIsNone(cell["tpr"])
        self.assertTrue(
            audit_scores([row(0)], threshold=1, target=0.5, confidence=0.5)["supports_target"]
        )

    def test_bonferroni_and_order_invariance(self):
        rows = [
            row(f"{group}-{i}", key=key, group=group)
            for key in ("b", "a")
            for group in ("web", "code")
            for i in range(436)
        ]
        report = audit_scores(rows, threshold=1)
        self.assertEqual(report, audit_scores(reversed(rows), threshold=1))
        self.assertEqual(report["n_cells"], 4)
        self.assertAlmostEqual(report["per_cell_alpha"], 0.0125)
        self.assertEqual(report["zero_fp_required"], 437)
        self.assertFalse(report["supports_target"])
        self.assertEqual(
            [(c["key_id"], c["group"]) for c in report["cells"]],
            [("a", "code"), ("a", "web"), ("b", "code"), ("b", "web")],
        )
        for cell in report["cells"]:
            self.assertAlmostEqual(cell["fpr_upper"], 1 - 0.0125 ** (1 / 436))

    def test_absent_negatives_and_all_false_positives(self):
        report = audit_scores([row(0, 2, 1), row(1, 2, 0, key="z")], threshold=2)
        pos, neg = report["cells"]
        self.assertIsNone(pos["fpr"])
        self.assertIsNone(pos["fpr_upper"])
        self.assertFalse(pos["supports_target"])
        self.assertEqual(pos["tpr"], 1)
        self.assertEqual(neg["fpr_upper"], 1)
        self.assertFalse(report["supports_target"])

    def test_inversion_against_finite_binomial_sums(self):
        for n in (2, 7, 20):
            for fp in range(n):
                for alpha in (0.001, 0.05, 0.6, 0.95):
                    u = _fpr_upper(fp, n, math.log(alpha))
                    cdf = sum(math.comb(n, k) * u**k * (1 - u) ** (n - k) for k in range(fp + 1))
                    self.assertAlmostEqual(cdf, alpha, places=12)

    def test_large_n(self):
        with localcontext() as ctx:
            ctx.prec = 50
            n = 10_000_000
            p = Decimal(_fpr_upper(3, n, math.log(0.05)))
            cdf = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(4))
            self.assertAlmostEqual(float(cdf), 0.05, places=13)
        # Reference from scipy.stats.beta.isf(0.05, fp+1, n-fp).
        self.assertAlmostEqual(
            _fpr_upper(123456, 1_000_000, math.log(0.05)), 0.12399839637931599, delta=1e-11
        )

    def test_duplicate_detection_across_groups(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_scores([row(1), row(1, group="code", label=1)], threshold=0)

    def test_invalid_input(self):
        for bad in (
            [],
            [None],
            [{}],
            [row(0, id=" ")],
            [row(0, key="")],
            [row(0, group=1)],
            [row(0, label=True)],
            [row(0, label=1.0)],
            [row(0, label=2)],
            [row(0, score="0.5")],
            [row(0, score=False)],
            [row(0, score=float("nan"))],
            [row(0, score=float("inf"))],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit_scores(bad, threshold=1)
        for field in ("threshold", "target", "confidence"):
            for bad in (float("inf"), float("nan"), True, "1"):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    audit_scores([row(0)], **{"threshold": 1, field: bad})
        for field in ("confidence", "target"):
            for bad in (0, 1, -1, 2):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    audit_scores([row(0)], threshold=1, **{field: bad})
