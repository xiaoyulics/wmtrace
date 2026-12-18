"""Finite enumerations and conservation identities for multi-arm winner counts."""

from collections import Counter
from itertools import permutations, product
import math
import unittest

from elsewhen.occupancy import occupancy
from wmtrace.coupling import joint_draw


def _count(winners):
    """Observe the statistic directly on one tuple of winners."""
    counts = Counter(winners[1:])
    counts.pop(winners[0], None)
    bins = [0] * (len(winners) - 1)
    for k in counts.values():
        bins[k - 1] += 1
    return bins


class Occupancy(unittest.TestCase):
    def test_deterministic_multiplicity_counts_distinct_nonbaseline_ids(self):
        rows = [{v: 1} for v in (0, 3, 2, 0, 4, 2, 2, 3)]
        for mode in ("shared", "independent"):
            self.assertEqual(occupancy(rows, mode), [1, 1, 1, 0, 0, 0, 0])

    def test_identical_arms_have_different_independent_law(self):
        rows = [{0: 0.5, 5: 0.5}] * 8
        self.assertEqual(occupancy(rows), [0] * 7)
        self.assertEqual(
            occupancy(rows, "independent"), [math.comb(7, k) / 128 for k in range(1, 8)]
        )

    def test_shared_binary_thresholds(self):
        # With two IDs every arm compares the same uniform number to its own p(0).
        cuts = [0.5, 0.0, 0.125, 0.25, 0.25, 0.875, 1.0, 0.5]
        rows = [{0: x, 1: 1 - x} for x in cuts]
        expected = [0] * 7
        for i in range(8):
            u = (i + 0.5) / 8
            observed = _count([0 if u < cut else 1 for cut in cuts])
            expected = [x + n / 8 for x, n in zip(expected, observed)]
        self.assertEqual(occupancy(rows), expected)

    def test_shared_uniform_supports_against_all_token_orderings(self):
        # Equal weights turn shared Gumbels into one uniform random ranking.
        sets = [{0, 1, 4}, {0, 1, 3}, {3, 4}, {1, 2}, {2, 3, 5}, {3, 4}, {0}, {5}]
        rows = [{k: 1 / len(s) for k in s} for s in sets]
        totals = [0] * 7
        for rank in permutations(range(6)):
            observed = _count([next(k for k in rank if k in s) for s in sets])
            totals = [x + n for x, n in zip(totals, observed)]
        self.assertEqual(occupancy(rows), [n / math.factorial(6) for n in totals])

    def test_independent_against_full_joint_enumeration(self):
        rows = [
            {0: 0.25, 1: 0.75},
            {2: 0.5, 1: 0.5},
            {1: 0.5, 2: 0.375, 0: 0.125},
            {1: 0.75, 2: 0.25},
            {3: 0.25, 0: 0.75},
        ]
        expected = [0] * 4
        for winners in product(*rows):
            mass = math.prod(row[v] for row, v in zip(rows, winners))
            expected = [x + mass * n for x, n in zip(expected, _count(winners))]
        self.assertEqual(occupancy(rows, "independent"), expected)

    def test_weighted_sum_matches_two_arm_laws(self):
        rows = [
            {4: 0.7, 2: 0.1, 5: 0.2},
            {1: 0.3, 4: 0.4, 5: 0.3},
            {1: 0.1, 2: 0.9},
            {5: 0.65, 0: 0.01, 1: 0.34},
            {1: 0.1, 2: 0.9},
        ]
        p = rows[0]
        total = 0
        for q in rows[1:]:
            switch = math.fsum(v for (a, b), v in joint_draw(p, q).items() if a != b)
            self.assertAlmostEqual(occupancy([p, q])[0], switch, places=14)
            total += switch
        bins = occupancy(rows)
        self.assertAlmostEqual(sum(k * x for k, x in enumerate(bins, 1)), total, places=14)
        self.assertEqual(occupancy([p, *reversed(rows[1:])]), bins)

    def test_tiny_differences_and_shared_subnormal_tail(self):
        step = math.ulp(0.5)
        half = {0: 0.5, 1: 0.5}
        near = {0: 0.5 + step, 1: 0.5 - step}
        self.assertEqual(occupancy([half] + [near] * 7), [0] * 6 + [step])
        tiny = math.ulp(0.0)
        tail = {0: 1.0, 9: tiny}
        self.assertEqual(occupancy([{0: 1}] + [tail] * 7), [0] * 6 + [tiny])
        self.assertEqual(occupancy([{0: 1}, tail], "independent"), [tiny])

    def test_zero_entries_and_proportional_rows(self):
        p = {0: 0.25, 1: 0.75}
        q = {1: 0.75, 2: 0.25}
        for mode in ("shared", "independent"):
            scaled = {1: 0.75 * (1 - 2**-42), 0: 0.25 * (1 - 2**-42), 8: 0}
            self.assertEqual(occupancy([scaled, q], mode), occupancy([p, q], mode))

    def test_invalid_tables_and_modes(self):
        p = {1: 1}
        for data in (None, [], [p], [p] * 9, [p, []], [p, {}], [p, {1: 0.99}]):
            with self.assertRaises(ValueError):
                occupancy(data)
        for token in (True, 1.0, "1", -1):
            with self.assertRaises(ValueError):
                occupancy([p, {token: 1}])
        for mass in (True, "1", None, -0.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                occupancy([p, {1: mass}])
        for mode in ("maximal", None, 0):
            with self.assertRaises(ValueError):
                occupancy([p, p], mode)
