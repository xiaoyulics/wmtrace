"""Independent lattice, bit layout, decision and transcript checks for ZK-Bind."""

from collections import Counter
import math
import unittest
from unittest.mock import patch

from wmtrace import zkbind as z
from wmtrace.poseidon import P, permute


class Sampler(unittest.TestCase):
    def test_algorithm_3_frozen_shortlist_trajectory(self):
        tokens = [7]
        for i in range(12):
            ids = range(16 * i + 32, 16 * i + 48)
            tokens.append(z.sample(ids, [0.0] * 16, tokens[-1], 13, 45, 9003))
        self.assertEqual(tokens, [7, 46, 56, 76, 88, 103, 113, 142, 149, 166, 191, 197, 222])
        r = z.detect(tokens, 13)
        self.assertEqual((r["slot"], r["score"], r["vrf"], r["delta256"]), (45, 2181, 152, 81664))
        self.assertEqual(z.verdict(tokens, 13), 1)
        self.assertEqual(z.verdict(tokens[:7], 13), 0)
        self.assertEqual(r["h_doc"], z.document_hash(tokens))

    def test_full_slot_map_agrees_with_canonical_little_endian_bytes(self):
        # A one-bigram transcript uses the exact bytes used during sampling,
        # including the second permutation block for kappa=7.
        for kappa in (0, 1, 4, 6, 7):
            size = 1 << kappa
            raw = []
            for block in (1, 2):
                for x in permute(13, 7, 42, block)[:2]:
                    raw.extend(x.to_bytes(32, "little")[:16])
            base = raw[: max(1, size // 2)]
            slots = base + [255 - b for b in base] if kappa else base
            expected = [round(64 * min(3.2, -math.log((255.5 - b) / 256))) for b in slots]
            r = z.detect([7, 42], 13, kappa=kappa)
            self.assertEqual(r["scores"], expected)
            self.assertEqual(r["slot"], expected.index(max(expected)))
            with patch.object(z, "_gumbel", return_value=0.0) as spy:
                for slot, b in enumerate(slots):
                    z.sample([42], [0], 7, 13, slot, 55, kappa=kappa)
                    value, neg, *_ = spy.call_args.args
                    self.assertEqual(255 - value if neg else value, b)

    def test_antithetic_jitter_and_copula(self):
        self.assertAlmostEqual(z._uniform(15, 21, 55, 1), 0.22874402935713245)
        self.assertAlmostEqual(z._uniform(15, 21, 55, 2), 0.3259046525590784)
        for b in (0, 100, 255):
            with self.subTest(b=b):
                a = z._gumbel(b, False, 15, 21, 55, 1)
                c = z._gumbel(b, True, 15, 21, 55, 1)
                self.assertAlmostEqual(math.exp(-math.exp(-a)) + math.exp(-math.exp(-c)), 1.0)
                self.assertNotEqual(z._gumbel(b, False, 15, 21, 55, 0.5), a)

    def test_top_k_and_candidate_order(self):
        self.assertEqual(z.sample([2, 1, 3], [4, 4, -math.inf], 4, 1, 2, 3, top_k=1), 1)
        self.assertEqual(z.sample([4, 1], [-math.inf, 0], 4, 1, 2, 3), 1)
        self.assertEqual(
            z.sample([3, 4, 5], [2, 4, 3], 4, 1, 2, 3),
            z.sample([4, 5, 3], [14, 13, 12], 4, 1, 2, 3),
        )
        slot, nonce = z.new_request(kappa=0)
        self.assertEqual(slot, 0)
        self.assertTrue(0 <= nonce < 1 << 64)

    def test_bad_inputs(self):
        for ids, values in (
            ([], []),
            ([1, 1], [0, 1]),
            ([1], []),
            ([0], [-math.inf]),
            ([0], [math.nan]),
            ([0], [math.inf]),
            ([1 << 31], [0]),
        ):
            with self.assertRaises(ValueError):
                z.sample(ids, values, 4, 1, 2, 3)
        for args in ((4, P, 2, 3), (4, 1, 64, 0), (4, 1, 2, -1), (4, 1, 2, 1 << 64)):
            with self.assertRaises(ValueError):
                z.sample([1], [1], *args)
        for options in ({"rho": 0}, {"rho": math.nan}, {"kappa": 8}, {"top_k": -1}):
            with self.assertRaises(ValueError):
                z.sample([1], [1], 4, 1, 2, 3, **options)


class Calibration(unittest.TestCase):
    def test_exact_two_window_tail_including_discrete_ties(self):
        for cap in (3.2, 0.0001, 1.5 / 64, math.inf):
            lut = z.score_lut(cap)
            histogram = Counter(x + y for x in lut for y in lut)
            for kappa in (0, 3, 6):
                for alpha in (0.5, 0.125, 0.01, 0.0001):
                    t = z.threshold(2, kappa, cap, alpha)
                    tail = sum(c for x, c in histogram.items() if x >= t)
                    self.assertLessEqual(tail * (1 << kappa), alpha * 256**2)
                    self.assertGreater((tail + histogram[t - 1]) * (1 << kappa), alpha * 256**2)
        self.assertEqual(z.score_lut(2.5 / 64)[-1], 2)
        self.assertEqual(z.score_lut()[-1], 205)
        self.assertEqual(z.threshold(28), 3243)
        self.assertEqual(z.threshold(64), 6163)

    def test_appendix_a3_integer_examples(self):
        # Replay the published scores with their explicitly reported threshold.
        self.assertEqual(z._decision(2442, 3246, 2.5, 244), (0, -244864))
        self.assertEqual(z._decision(4716, 3246, 2.5, 228), (1, 339840))
        self.assertEqual(z._decision(11, 10, 1, 4), (1, 0))
        self.assertEqual(z._decision(10, 10, 1 / 64, 1), (0, -1))
        self.assertEqual(z._decision(0, 1 << 20, 0, 0), (0, -(1 << 28)))
        with self.assertRaises(ValueError):
            z._decision(1 << 20, 0, 0, 0)

    def test_digest_commits_to_ordered_unique_response_bigrams(self):
        self.assertEqual(z.windows([12, 9, 12, 9, 10]), ((12, 9), (9, 12), (9, 10)))
        self.assertEqual(z.document_hash([1, 2, 1]), z.document_hash([1, 2, 1, 2, 1]))
        self.assertNotEqual(z.document_hash([1, 2, 1]), z.document_hash([2, 1, 2]))
        r = z.detect([12, 9, 12, 9, 10], 13, kappa=3)
        self.assertEqual(r["scores"], [207, 120, 271, 292, 165, 232, 157, 167])
        h = permute(permute(permute(3, 12, 9)[0], 9, 12)[0], 9, 10)[0]
        self.assertEqual(r["h_doc"], h)
        self.assertEqual(r["vrf"], permute(13, h, 1)[0] % 256)
        self.assertEqual(r["unique_windows"], 3)
        self.assertEqual(z.detect([12, 9], 13, cap=0.0001)["slot"], 0)

    def test_invalid_policy_and_witness(self):
        for ids in ([], [1], [1, -1], [1, True], [1, 2**31], range(2000)):
            with self.assertRaises(ValueError):
                z.detect(ids, 13)
        for policy in (
            {"alpha": 0},
            {"alpha": 1},
            {"cap": -1},
            {"sigma": math.inf},
            {"sigma": -3},
            {"tau_base": True},
            {"kappa": -1},
        ):
            with self.assertRaises(ValueError):
                z.detect([1, 2], 13, **policy)
        with self.assertRaises(ValueError):
            z.threshold(0)

    def test_edit_audit_exact_decomposition(self):
        example = z.explain_edit([1, 2, 1], [1, 4, 1, 2, 5], 13)
        self.assertEqual(
            example["components256"],
            dict(windows=-12288, slot_switch=65792, threshold=-104960, dither=-3200),
        )
        self.assertEqual(sum(example["components256"].values()), example["change256"])
        self.assertEqual(len(example["changes"]), 4)
        reordered = z.explain_edit([1, 2, 1], [2, 1, 2], 13)
        self.assertEqual(reordered["changes"], [])
        self.assertEqual(reordered["change256"], reordered["components256"]["dither"])
        self.assertEqual(reordered["change256"], -5120)
