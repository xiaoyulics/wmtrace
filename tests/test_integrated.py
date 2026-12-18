"""Portable synthetic forks with analytically tractable integrated mismatch rates."""

import math
import unittest

from wmtrace.atlas import compact, make_atlas, missing
from wmtrace.curves import curves
from wmtrace.integrated import integrated
from wmtrace.study import verify_study


def _decision(algorithm, masses):
    # The source deterministically selects ID 0. A common zero draw makes the
    # largest modified logit win. ID 2 ends generation, including at the switch.
    rows = [[i, 0.0, math.log(p), 0.0] for i, p in enumerate(masses) if p]
    rows.sort(key=lambda r: (-r[2], r[0]))
    return dict(id=rows[0][0], rows=rows, algorithm=algorithm)


def _restored(x):
    return dict(id=x, rows=[[x, 0.0, 0.0, 0.0]], algorithm="plain")


def _experiment(seeds=(7, 9), prompts=("sky",)):
    policy = dict(temperature=1.0, top_k=3, top_p=1.0)
    plan = dict(
        models=["one"],
        seeds=list(seeds),
        prompts=list(prompts),
        positions=[1],
        source="plain",
        targets=["red", "blue"],
        sampling=policy,
        horizon=2,
    )
    study = dict(schema="wmtrace.study/1", plan=plan, trials=[], skipped=[])
    for i, seed in enumerate(seeds):
        # Each seed has a different, deliberately unbalanced stopping probability.
        red, blue = ((2, 6, 2), (2, 1, 7)) if i % 2 == 0 else ((1, 4, 5), (5, 3, 2))
        for prompt in prompts:
            for name, weights in zip(plan["targets"], (red, blue)):
                pick = _decision(name, weights)
                j = pick["id"]
                steps = [
                    dict(index=1, sampling=policy, a=_restored(0), b=pick),
                    dict(
                        index=2, sampling=policy, a=_restored(0), b=_restored(j) if j != 2 else None
                    ),
                ]
                study["trials"].append(
                    dict(
                        schema="wmtrace.pulse/1",
                        parent_schema="wmtrace.arena/1",
                        model="one",
                        prompt=prompt,
                        prompt_ids=[1],
                        at=1,
                        seed=seed,
                        info=dict(vocab_size=3, eos_ids=[2]),
                        labels={"0": "A", "1": "B", "2": "."},
                        prefix_ids=[0],
                        horizon=2,
                        source="plain",
                        target=name,
                        steps=steps,
                        algorithms=[
                            dict(id=k, name=k, params={}, source_sha256=None)
                            for k in ("plain", name)
                        ],
                        coupling="wmtrace.gumbel/1",
                        key_mode="public-hf-demo",
                        noise_sha256=["a" * 64, "b" * 64],
                    )
                )
    verify_study(study)
    bank = {}
    for i in range(0, len(study["trials"]), 2):
        atlas = make_atlas(study, i)
        for x in missing(atlas):
            atlas["paths"][str(x)] = dict(tail=[] if x == 2 else [_restored(x)], origin=None)
        entry = compact(atlas)
        bank[entry["cell_sha256"]] = entry
    return study, bank


class Integrated(unittest.TestCase):
    def test_pool_expected_counts_instead_of_averaging_conditional_rates(self):
        s, b = _experiment()
        first, later = integrated(s, b, target="red")
        self.assertEqual(first["n"], 2)
        self.assertAlmostEqual(first["paired_mass"], 2.0)
        self.assertAlmostEqual(first["estimate"], 0.85)
        self.assertEqual(first["observed"], 1)
        self.assertEqual(later["observed_n"], 1)
        self.assertEqual(later["n"], 2)
        self.assertEqual(later["indices"], [0, 2])
        self.assertAlmostEqual(later["mismatch_mass"], 1.0)
        self.assertAlmostEqual(later["paired_mass"], 1.3)
        self.assertAlmostEqual(later["estimate"], 1 / 1.3)
        self.assertNotAlmostEqual(later["estimate"], (0.6 / 0.8 + 0.4 / 0.5) / 2)
        self.assertEqual(later["status"], "few_clusters")
        self.assertAlmostEqual(later["low"], 0.6 / 0.8)
        self.assertAlmostEqual(later["high"], 0.4 / 0.5)

    def test_paired_block_weights_and_distinct_arm_denominators(self):
        s, b = _experiment()
        first, later = integrated(s, b, target="red", reference="blue")
        self.assertAlmostEqual(first["estimate"], 0.2)
        self.assertAlmostEqual(later["reference_paired_mass"], 1.1)
        self.assertEqual(later["reference_indices"], [1, 3])
        self.assertEqual(later["reference_observed_n"], 1)
        self.assertAlmostEqual(later["estimate"], 1 / 1.3 - 0.4 / 1.1)
        # The two identical block weights can induce just three bootstrap values.
        values = [0.6 / 0.8 - 0.1 / 0.3, 0.4 / 0.5 - 0.3 / 0.8, 1 / 1.3 - 0.4 / 1.1]
        self.assertAlmostEqual(later["low"], min(values))
        self.assertAlmostEqual(later["high"], max(values))
        self.assertEqual(later["observed"], 1.0)
        # Neither recorded arm survives on the same second draw as the other.
        self.assertIsNone(curves(s, reference="blue")[1]["estimate"])

    def test_no_silent_bank_selection(self):
        s, b = _experiment()
        with self.assertRaisesRegex(ValueError, "coverage at trial 2"):
            integrated(s, {}, target="red")
        self.assertEqual(integrated(s, b, target="red", seed=9)[0]["indices"], [2])
        # One fully observed cell needs no additional continuation from the bank.
        self.assertEqual(integrated(s, {}, target="red", seed=7)[0]["indices"], [0])
        s["trials"].reverse()
        with self.assertRaisesRegex(ValueError, "coverage"):
            integrated(s, b, target="red", seed=9)

    def test_resample_whole_blocks(self):
        s, b = _experiment(seeds=range(10), prompts=("sky", "sea"))
        points = integrated(s, b, target="blue")
        for mode in ("shared", "maximal", "independent"):
            single = integrated(s, b, target="blue", prompt="sky", mode=mode)
            for p, q in zip(points, single):
                self.assertEqual(p["status"], "ok")
                for k in ("estimate", "low", "high"):
                    self.assertAlmostEqual(p[k], q[k])
        for r in integrated(s, b, target="blue", cluster="prompt"):
            self.assertEqual((r["clusters"], r["status"], r["low"]), (2, "degenerate", None))
        for r in integrated(s, b, target="blue", seed=1):
            self.assertEqual((r["clusters"], r["status"], r["high"]), (1, "one_cluster", None))

    def test_switch_coupling_changes_the_law_but_keeps_the_recorded_draw(self):
        s, _ = _experiment(seeds=(7,))
        for t in s["trials"]:
            t["steps"][0]["a"] = _decision("plain", (1, 1, 0))
        s["trials"][0]["steps"][0]["b"] = _decision("red", (0, 1, 1))
        verify_study(s)
        # Every ID already has a recorded path. Shared noise gives a match
        # exactly when ID 1 wins the three-way race.
        for mode, p in (("shared", 2 / 3), ("maximal", 0.5), ("independent", 0.75)):
            first, later = integrated(s, {}, target="red", mode=mode)
            self.assertAlmostEqual(first["estimate"], p)
            self.assertAlmostEqual(later["estimate"], (p - 0.5) * 2)
            self.assertEqual((first["observed"], later["observed"]), (1, 1))

    def test_empty_and_sparse_panels(self):
        s, b = _experiment(seeds=range(32))
        s["trials"] = s["trials"][:4]
        s["skipped"] = [
            dict(model="one", prompt="sky", seed=i, at=1, eos_index=0, eos_id=2, reason="eos")
            for i in range(2, 32)
        ]
        verify_study(s)
        point = integrated(s, b, target="red")[1]
        self.assertEqual(point["status"], "sparse")
        self.assertLess(point["valid_reps"], 900)
        empty = integrated(s, b, target="red", seed=4)[0]
        for k in ("estimate", "observed", "low", "high"):
            self.assertIsNone(empty[k])
        self.assertEqual((empty["n"], empty["paired_mass"], empty["status"]), (0, 0, "empty"))

    def test_strict_options(self):
        s, b = _experiment()
        for key, val in dict(
            seed=True,
            at=1.0,
            cluster="model",
            reps=False,
            random_seed=0,
            model="other",
            prompt=4,
            reference="red",
            mode="broken",
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                integrated(s, b, target="red", **{key: val})
        with self.assertRaises(ValueError):
            integrated(s, b, target="bad")
        s["trials"].append(s["trials"][0])
        with self.assertRaisesRegex(ValueError, "twice"):
            integrated(s, b, target="blue")


if __name__ == "__main__":
    unittest.main()
