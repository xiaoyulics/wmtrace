"""Regression checks for published study numbers and read-only agent references."""

import unittest

from elsewhen import Reader, cases, find_twins, inspect_case, load_case, validate_case
from elsewhen.field import bundled_paths


class StudyTests(unittest.TestCase):
    def test_trial_links(self):
        panel = cases(panel=True)
        self.assertEqual(len(panel), 779)
        self.assertEqual(len(set(c["id"] for c in panel)), len(panel))
        for view in panel:
            validate_case(view)
        self.assertEqual(panel[0]["id"], "trial-106")
        self.assertEqual(load_case("bakery")["b_ids"], panel[0]["b_ids"])
        result = find_twins("trial-106")
        self.assertEqual(result["candidates"], 7)
        self.assertEqual(
            {m["id"] for m in result["matches"]}, {"trial-105", "trial-107", "sampling-bakery-warm"}
        )
        row = inspect_case("trial-338", 23)
        self.assertIsNone(row["different"])
        self.assertTrue(row["a"] is None or row["b"] is None)
        self.assertGreater(row["unpaired"], 0)
        with self.assertRaises(ValueError):
            load_case("trial-768")

    def test_shared_law(self):
        reader = Reader()
        q = reader.call("occupancy", {"trial": 106})
        self.assertEqual(q["trials"], [104, 105, 106, 107])
        self.assertAlmostEqual(q["shared"][0], 1.0475302914932767)
        self.assertEqual(len(q["independent"]), 4)

    def test_field_references(self):
        reader = Reader(scale=bundled_paths())
        info = reader.call("field_summary", {})
        self.assertEqual(info["pairs"], 5376)
        totals = [
            sum(v[k] for m in info["models"] for v in m["arms"].values())
            for k in ("first_changed", "resplit")
        ]
        self.assertEqual(totals, [1792, 1133])
        query = dict(model=0, arm="gamma", lag=12)
        p = reader.call("field_point", dict(query, limit=3))
        self.assertEqual((p["n"], p["changed"], p["next_offset"]), (377, 135, 3))
        self.assertLess(p["lo"], p["rate"])
        self.assertGreater(p["hi"], p["rate"])
        for i in p["ids"]:
            self.assertEqual(validate_case(reader.call("field_trace", {"id": i}))["id"], i)
        with self.assertRaises(ValueError):
            reader.call("field_point", dict(query, lag=48))
        with self.assertRaises(ValueError):
            reader.call("field_trace", {"id": "../file"})
        self.assertNotIn("field_trace", [t["name"] for t in Reader().tools()])

    def test_state_chart(self):
        view = load_case("route")
        self.assertEqual(view["state_differs"], [True] * 6 + [False] * 4)
        view["state_differs"][1] = 0
        with self.assertRaises(ValueError):
            validate_case(view)


if __name__ == "__main__":
    unittest.main()
