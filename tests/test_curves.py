"""Model-free tests of the estimands, confidence intervals and drill-down links."""

import gzip
from itertools import product
import json
from pathlib import Path
import unittest

from wmtrace.curves import curves
from wmtrace.pulse import pulse_summary
from wmtrace import studio


def _study(seeds, prompts=("A",), models=("one",), positions=(0,), targets=("red",), horizon=1):
    plan = dict(
        models=list(models),
        prompts=list(prompts),
        positions=list(positions),
        targets=list(targets),
        seeds=list(seeds),
        source="plain",
        horizon=horizon,
        sampling=dict(temperature=0.8, top_k=40, top_p=0.95),
    )
    return dict(schema="wmtrace.study/1", plan=plan, trials=[], skipped=[])


def _add(study, seq, seed, *, target="red", model="one", prompt="A", at=0):
    # Minimal outcome-only records. x is a missing B after a stop.
    trial = dict(
        model=model,
        prompt=prompt,
        at=at,
        seed=seed,
        target=target,
        steps=[dict(a={"id": 0}, b=None if d == "x" else {"id": int(d)}) for d in seq],
    )
    study["trials"].append(trial)


class Curves(unittest.TestCase):
    def test_resampling_preserves_the_complete_seed_block(self):
        small = _study(range(10))
        large = _study(
            range(10), prompts=("A", "B", "C", "D"), models=("one", "two"), positions=(0, 5)
        )
        for study in (small, large):
            p = study["plan"]
            for seed, prompt, model, at in product(
                p["seeds"], p["prompts"], p["models"], p["positions"]
            ):
                _add(study, "1" if seed < 4 else "0", seed, prompt=prompt, model=model, at=at)
            (point,) = curves(study)
            self.assertEqual((point["estimate"], point["low"], point["high"]), (0.4, 0.1, 0.7))
            self.assertEqual(
                (point["clusters"], point["status"], point["valid_reps"]), (10, "ok", 1000)
            )

        (point,) = curves(large, cluster="prompt")
        self.assertEqual((point["n"], point["clusters"], point["status"]), (160, 4, "degenerate"))
        self.assertIsNone(point["low"])
        self.assertIsNone(point["high"])
        (point,) = curves(large, model="two", prompt="C", seed=0, at=0)
        self.assertEqual(point["status"], "one_cluster")
        self.assertEqual(point["estimate"], 1)
        self.assertEqual(point["n"], 1)
        self.assertIsNone(point["low"])
        self.assertEqual(large["trials"][point["indices"][0]]["model"], "two")

    def test_unbalanced_blocks_use_pooled_counts_and_linear_quantiles(self):
        # Reference values independently evaluated with browser xorshift32
        # and direct resampling of the numerator / denominator pairs.
        design = [(1, 1), (2, 3), (1, 3), (0, 2), (0, 1), (3, 4), (2, 2), (0, 4), (1, 2)]
        study = _study(reversed(range(len(design))), prompts=("A", "B", "C", "D"))
        for seed, (hits, n) in zip(study["plan"]["seeds"], design):
            for j, prompt in enumerate(study["plan"]["prompts"]):
                if j < n:
                    _add(study, "1" if j < hits else "0", seed, prompt=prompt)
                else:
                    study["skipped"].append(
                        dict(model="one", prompt=prompt, seed=seed, at=0, reason="eos")
                    )
        study["trials"].reverse()  # order of bootstrap labels comes from the plan
        for seed, reps, lo, hi in [
            (2026, 43, 0.23366666666666666, 0.6840909090909091),
            (77, 103, 0.21331521739130435, 0.6575000000000001),
        ]:
            (point,) = curves(study, reps=reps, random_seed=seed)
            self.assertEqual((point["status"], point["n"]), ("few_clusters", 22))
            self.assertAlmostEqual(point["estimate"], 10 / 22)
            self.assertAlmostEqual(point["low"], lo)
            self.assertAlmostEqual(point["high"], hi)

    def test_windows_and_late_resplit(self):
        study = _study([3, 4, 5], horizon=5)
        _add(study, "1001x", 3)
        _add(study, "10xxx", 4)
        _add(study, "0000", 5)
        raw = curves(study)
        self.assertEqual([p["n"] for p in raw], [3, 3, 2, 2, 0])
        self.assertEqual([p["estimate"] for p in raw], [2 / 3, 0, 0, 1 / 2, None])
        self.assertEqual(raw[3]["indices"], [0, 2])
        self.assertEqual(raw[4]["status"], "empty")
        self.assertEqual(raw[4]["valid_reps"], 0)
        later = curves(study, metric="remaining")
        self.assertEqual([p["estimate"] for p in later], [2 / 3, 1 / 3, 1 / 2, 1 / 2, None])
        cond = curves(study, conditional=True)
        self.assertEqual([p["estimate"] for p in cond], [1, 0, 0, 1, None])
        self.assertEqual(cond[0]["status"], "degenerate")
        self.assertEqual(cond[2]["status"], "one_cluster")
        self.assertEqual(cond[2]["indices"], [0])
        self.assertTrue(all(p["status"] == "empty" for p in curves(study, complete=True)))

    def test_complete_holds_the_same_pairs_at_every_lag_per_contrast(self):
        study = _study(range(6), targets=("red", "blue"), horizon=3)
        for seed, seq in enumerate(("101", "000", "100", "10x", "111", "100")):
            _add(study, seq, seed)
        for seed, seq in enumerate(("110", "100", "1xx", "000", "100", "11")):
            _add(study, seq, seed, target="blue")
        # Exercise a missing A, a missing B and a shortened recording.
        study["trials"][10]["steps"][-1]["a"] = None
        absolute = curves(study, complete=True, metric="remaining")
        self.assertEqual([p["indices"] for p in absolute[:3]], [[0, 1, 2, 4, 5]] * 3)
        self.assertEqual([p["estimate"] for p in absolute[:3]], [4 / 5, 2 / 5, 2 / 5])
        self.assertEqual([p["indices"] for p in absolute[3:]], [[6, 7, 9]] * 3)

        available = curves(study, reference="blue")
        self.assertEqual(available, curves(study, reference="blue", complete=False))
        self.assertEqual([p["n"] for p in available], [6, 5, 2])
        fixed = curves(study, reference="blue", complete=True)
        self.assertEqual([p["indices"] for p in fixed], [[0, 1]] * 3)
        self.assertEqual([p["reference_indices"] for p in fixed], [[6, 7]] * 3)
        self.assertEqual([p["estimate"] for p in fixed], [-0.5, -0.5, 0.5])
        self.assertEqual(fixed[-1], available[-1])
        changed = curves(study, reference="blue", complete=True, conditional=True)
        self.assertEqual([p["indices"] for p in changed], [[0]] * 3)
        self.assertEqual([p["estimate"] for p in changed], [0, -1, 1])

    def test_contrasts_match_exact_cells_before_resampling(self):
        study = _study(
            [17], prompts=("A", "B"), targets=("red", "blue"), horizon=3, positions=(0, 4)
        )
        _add(study, "100", 17, target="blue", at=4)
        _add(study, "10x", 17, prompt="B")
        _add(study, "110", 17, target="blue")
        _add(study, "111", 17, target="blue", prompt="B")
        _add(study, "000", 17)
        _add(study, "111", 17, at=4)
        rows = curves(study, reference="blue", cluster="prompt")
        self.assertEqual([p["target"] for p in rows], ["red"] * 3)
        self.assertEqual([p["estimate"] for p in rows], [-1 / 3, -1 / 3, 1 / 2])
        self.assertEqual(rows[1]["indices"], [1, 4, 5])
        self.assertEqual(rows[1]["reference_indices"], [3, 2, 0])
        self.assertEqual(rows[2]["indices"], [4, 5])
        self.assertEqual(rows[2]["reference_indices"], [2, 0])
        # A matched contrast has to condition on both arms.
        cond = curves(study, reference="red", conditional=True)
        self.assertEqual([p["estimate"] for p in cond], [0, 0, -1])
        self.assertEqual(cond[0]["indices"], [0, 3])
        self.assertEqual(cond[0]["reference_indices"], [5, 1])
        self.assertEqual(cond[0]["clusters"], 1)

    def test_shared_draws_cancel_in_a_paired_difference(self):
        study = _study(range(12), targets=("red", "blue"))
        for seed in range(12):
            for target in study["plan"]["targets"]:
                _add(study, str(seed % 2), seed, target=target)
        for row in curves(study):
            self.assertLess(row["low"], row["high"])
        (contrast,) = curves(study, reference="blue")
        self.assertEqual((contrast["estimate"], contrast["status"]), (0, "degenerate"))
        self.assertIsNone(contrast["low"])

    def test_empty_replicates_and_sparse_tail(self):
        study = _study(range(20))
        for seed in range(20):
            if seed < 2:
                _add(study, str(1 - seed), seed)
            else:
                study["skipped"].append(
                    dict(model="one", prompt="A", seed=seed, at=0, reason="eos")
                )
        (point,) = curves(study)
        self.assertEqual((point["n"], point["clusters"], point["valid_reps"]), (2, 2, 884))
        self.assertEqual(point["status"], "sparse")
        self.assertEqual(point["estimate"], 0.5)
        self.assertIsNone(point["low"])
        self.assertIsNone(point["high"])
        (empty,) = curves(study, seed=9)
        self.assertIsNone(empty["estimate"])
        self.assertEqual(empty["indices"], [])

    def test_tv_agrees_with_the_real_one_step_recording(self):
        path = Path(studio.__file__).with_name("smol-135m-kgw.json.gz")
        with gzip.open(path, "rt") as f:
            bank = json.load(f)
        at = 11
        horizon = bank["horizon"]
        first = bank["starts"]["plain"][at]
        tail = bank["tails"][f"{at}.{first['id']}"]
        fields = "model prompt seed info prompt_ids source labels coupling key_mode".split()
        report = dict(
            {k: bank[k] for k in fields},
            schema="wmtrace.pulse/1",
            parent_schema="wmtrace.arena/1",
            target="plain",
            at=at,
            horizon=horizon,
            prefix_ids=[d["id"] for d in bank["base"][:at]],
            algorithms=[bank["algorithms"][1], bank["algorithms"][0]],
            noise_sha256=bank["noise"][at : at + horizon],
            steps=[
                dict(
                    index=at + j,
                    sampling=bank["sampling"],
                    a=bank["base"][at + j],
                    b=b,
                )
                for j, b in enumerate([first, *tail])
            ],
        )
        study = _study(
            [bank["seed"]],
            prompts=[bank["prompt"]],
            models=[bank["model"]],
            positions=[at],
            targets=["plain"],
            horizon=horizon,
        )
        study["plan"]["source"] = "kgw"
        study["trials"].append(report)
        expected = pulse_summary(report)["tv"]
        actual = curves(study, metric="tv")
        self.assertEqual([p["estimate"] for p in actual], expected)
        self.assertGreater(expected[2], 0)
        self.assertEqual(curves(study)[2]["estimate"], 0)

    def test_reject_unknown_options_and_duplicates(self):
        study = _study([0])
        _add(study, "1", 0)
        for option in [
            dict(cluster="model"),
            dict(metric="last"),
            dict(reps=0),
            dict(reps=True),
            dict(random_seed=2**32),
            dict(random_seed=0),
            dict(reference="blue"),
            dict(reference="red"),
            dict(seed=False),
            dict(seed=0.0),
            dict(conditional="yes"),
            dict(complete=1),
            dict(prompt="missing"),
            dict(at=-1),
            dict(model="missing"),
        ]:
            with self.subTest(option=option), self.assertRaises(ValueError):
                curves(study, **option)
        _add(study, "0", 0)
        with self.assertRaisesRegex(ValueError, "twice"):
            curves(study)
