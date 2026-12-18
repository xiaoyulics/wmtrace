"""Fixed-prefix integration, complete evidence and offline command round trips."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from wmtrace import Arena, Plain, run_study, save_study, verify_study
from wmtrace.__main__ import main
from wmtrace.atlas import (
    atlas_bundle,
    atlas_curve,
    compact,
    cost,
    encode_atlas,
    expand_atlas,
    load_atlas,
    load_bank,
    make_atlas,
    missing,
    path_ids,
    probabilities,
    summarize,
    verify_atlas,
    window_bounds,
    with_paths,
)
from wmtrace.atlas_cli import compile_bank


def _draw(*ids, algorithm="plain"):
    # Uniform over the listed support, tie broken by smallest ID.
    return dict(id=min(ids), rows=[[i, 0.0, 0.0, 0.0] for i in ids], algorithm=algorithm)


def _study(seeds=(7,)):
    policy = dict(temperature=1.0, top_k=4, top_p=1.0)
    plan = dict(
        models=["toy"],
        prompts=["sea </script>"],
        positions=[1],
        seeds=list(seeds),
        horizon=4,
        source="plain",
        targets=["shift", "stop"],
        sampling=policy,
    )
    study = dict(schema="wmtrace.study/1", plan=plan, trials=[], skipped=[])
    for seed in seeds:
        for target in plan["targets"]:
            # The histories meet at +1 and split again at +2.
            left = [_draw(0, 1), _draw(0), _draw(0), _draw(0)]
            if target == "shift":
                right = [_draw(1, 2, algorithm=target), _draw(0), _draw(1), _draw(1)]
            else:
                right = [_draw(3, algorithm=target), None, None, None]
            steps = [
                dict(index=j, sampling=policy, a=a, b=b)
                for j, (a, b) in enumerate(zip(left, right), 1)
            ]
            study["trials"].append(
                dict(
                    schema="wmtrace.pulse/1",
                    parent_schema="wmtrace.arena/1",
                    model="toy",
                    prompt=plan["prompts"][0],
                    prompt_ids=[0],
                    prefix_ids=[0],
                    prefix_text="A",
                    at=1,
                    seed=seed,
                    steps=steps,
                    info=dict(vocab_size=4, eos_ids=[3]),
                    labels={str(i): v for i, v in enumerate("ABC.")},
                    source="plain",
                    target=target,
                    horizon=4,
                    algorithms=[
                        dict(id=k, name=k, params={}, source_sha256=None) for k in ("plain", target)
                    ],
                    coupling="wmtrace.gumbel/1",
                    key_mode="public-hf-demo",
                    noise_sha256=[letter * 64 for letter in "abcd"],
                )
            )
    verify_study(study)
    return study


def _complete(study, trial=0):
    atlas = make_atlas(study, trial)
    atlas["paths"]["2"] = dict(tail=[_draw(0), _draw(3)], origin=None)
    return atlas


def _checksum(entry):
    data = {k: v for k, v in entry.items() if k != "payload_sha256"}
    raw = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


class SwitchIntegration(unittest.TestCase):
    def setUp(self):
        self.study = _study()

    def test_partial_coverage_is_explicit_and_first_draw_exact(self):
        for trial in (-1, True, 2):
            with self.assertRaises(ValueError):
                make_atlas(self.study, trial)
        with self.assertRaises(ValueError):
            make_atlas(self.study, 0, targets=["stop"])
        selected = make_atlas(self.study, 1, targets=["stop"])
        self.assertEqual(selected["initial_ids"], [0, 1, 3])
        self.assertEqual(missing(selected), [])
        partial = make_atlas(self.study, 0)
        self.assertEqual(missing(partial), [2])
        self.assertEqual(cost(partial), 4)
        self.assertEqual(verify_atlas(partial)["missing"], 1)
        self.assertEqual(
            probabilities(self.study["trials"][0]), ({0: 0.5, 1: 0.5}, {1: 0.5, 2: 0.5})
        )
        now, meet, split, later = atlas_curve(partial)
        self.assertAlmostEqual(now["estimate"], 2 / 3)
        self.assertEqual(now["coupling_bounds"], [0.5, 1])
        for point in (meet, split, later):
            self.assertIsNone(point["estimate"])
            self.assertIsNone(point["coupling_bounds"])
            self.assertAlmostEqual(point["unknown_mass"], 0.5)
        self.assertEqual(meet["coverage_bounds"], [0, 0.5])
        self.assertAlmostEqual(split["coverage_bounds"][0], 1 / 6)
        self.assertAlmostEqual(split["coverage_bounds"][1], 2 / 3)
        summary = summarize(partial, "shift")
        self.assertFalse(summary["exact"])
        self.assertIsNone(summary["expected_changes"])
        self.assertIsNone(summary["expected_paired"])
        # A missing path outside the requested target's support is irrelevant.
        self.assertTrue(summarize(partial, "stop")["exact"])
        with self.assertRaises(ValueError):
            compact(partial)

    def test_exact_switch_laws_have_correct_marginals_and_eos_denominators(self):
        a = _complete(self.study)
        bundle = atlas_bundle(a)
        self.assertEqual(cost(a), 0)
        self.assertEqual(path_ids(a, 2), [2, 0, 3])
        self.assertEqual(sorted(bundle["recorded"]), [0, 1, 3])
        arm = bundle["arms"]["shift"]
        self.assertEqual(arm["observed"], [0, 1])
        for mode, flip, last in (
            ("shared", 2 / 3, 1 / 3),
            ("independent", 0.75, 0.5),
            ("maximal", 0.5, 0),
            ("minimum", 0.5, 0),
            ("maximum", 1, 1),
        ):
            data = arm["modes"][mode]
            for side, dist in enumerate((arm["p"], arm["q"])):
                for token, mass in dist.items():
                    self.assertAlmostEqual(
                        sum(v[2] for v in data["pairs"] if v[side] == token), mass
                    )
            points = data["curve"]
            self.assertEqual([v["observed"] for v in points], [1, 0, 1, 1])
            self.assertEqual(
                [v["coupling_bounds"] for v in points], [[0.5, 1], [0, 0], [0.5, 1], None]
            )
            for p, rate, paired in zip(points, [flip, 0, flip, last], [1, 1, 1, 0.5]):
                self.assertAlmostEqual(p["estimate"], rate)
                self.assertAlmostEqual(p["mismatch_mass"], rate * paired)
                self.assertAlmostEqual(p["paired_mass"], paired)
                self.assertEqual(p["coverage_bounds"], [p["estimate"]] * 2)
        stats = summarize(a, "shift")
        self.assertEqual(stats["observed_changes"], 3)
        self.assertAlmostEqual(stats["expected_changes"], 1.5)
        self.assertAlmostEqual(stats["expected_paired"], 3.5)
        eos = atlas_curve(a, target="stop")
        self.assertEqual([v["estimate"] for v in eos], [1, None, None, None])
        self.assertEqual([v["paired_mass"] for v in eos], [1, 0, 0, 0])
        with self.assertRaises(ValueError):
            atlas_curve(a, mode="invalid")

    def test_window_extremes_use_one_law_and_stop_at_the_earlier_eos(self):
        partial = make_atlas(self.study, 0)
        with self.assertRaises(ValueError):
            window_bounds(partial)
        self.assertEqual(window_bounds(partial, "stop")["high"], 1)
        a = _complete(self.study)
        result = window_bounds(a)
        # Two deterministic matchings on the two equal-mass supports. Their
        # paired mismatch counts are (2, 0) and (3, 2), respectively.
        for mode, key, expected in (("minimum", "low", 1), ("maximum", "high", 2.5)):
            self.assertEqual(result[key], expected)
            self.assertEqual(summarize(a, "shift", mode)["expected_changes"], expected)

    def test_evidence_rejects_invalid_paths_and_noise_drift(self):
        a = _complete(self.study)
        self.assertEqual(
            verify_atlas(a), dict(paths=4, decisions=8, missing=0, noise_regenerated=False)
        )
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "archive.gz"
            file.write_bytes(encode_atlas(a))
            self.assertEqual(load_atlas(file), a)
        for mutate in (
            lambda x: x["initial_ids"].pop(),
            lambda x: x["paths"]["2"]["tail"].pop(),
            lambda x: x["paths"]["2"]["tail"].append(_draw(0)),
            lambda x: x["paths"]["2"]["tail"][0].update(algorithm="shift"),
            lambda x: x["paths"]["2"]["tail"][0].update(id=1),
            lambda x: x["paths"]["2"]["tail"][0].update(rows=[[0, 0.0, 0.0, 1.0]]),
            lambda x: x["paths"]["2"]["tail"][0].update(
                rows=[[1, 0.0, 0.0, 0.0], [0, 0.0, 0.0, 0.0]]
            ),
            lambda x: x["paths"]["2"].update(origin=dict(trial=999, side="d")),
            lambda x: x["paths"]["1"].update(origin=dict(trial=0, side="a")),
            lambda x: x["paths"]["1"].update(origin=dict(trial=False, side="b")),
            lambda x: x["paths"]["0"].update(origin=None),
            lambda x: x["recordings"]["stop"].update(index=0),
            lambda x: x["labels"].update({"1": "edited"}),
            lambda x: x["paths"].pop("0"),
            lambda x: x.update(noise_sha256=["0" * 64] * 4),
        ):
            changed = deepcopy(a)
            mutate(changed)
            with self.subTest(change=mutate), self.assertRaises(ValueError):
                verify_atlas(changed)

    def test_filtered_recordings_preserve_only_provable_origins(self):
        # ID 1's continuation came from the excluded 'shift' trial. Its draw
        # rows are still replayable, but its original trial is absent here.
        a = make_atlas(self.study, 1, targets=["stop"])
        self.assertEqual(verify_atlas(a)["missing"], 0)
        self.assertIsNone(a["paths"]["1"]["origin"])
        self.assertEqual(a["paths"]["0"]["origin"], dict(trial=1, side="a"))
        self.assertEqual(sorted(atlas_bundle(a)["recorded"]), [0, 3])
        a["paths"]["1"]["origin"] = dict(trial=0, side="b")
        with self.assertRaisesRegex(ValueError, "origin"):
            verify_atlas(a)

    def test_derived_ids_cannot_override_replayed_evidence(self):
        a = _complete(self.study)
        entry = compact(a)
        joined = with_paths(make_atlas(self.study, 1), {entry["cell_sha256"]: entry})
        self.assertEqual(atlas_bundle(joined)["paths"], entry["paths"])
        forged = dict(a, expanded_ids={str(i): [i, 3] for i in range(4)})
        for changed in (joined, forged, dict(a, atlas_sha256="0" * 64)):
            with self.assertRaises(ValueError):
                verify_atlas(changed)
            with self.assertRaises(ValueError):
                compact(changed)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forged.gz"
            path.write_bytes(encode_atlas(forged))
            with self.assertRaises(ValueError):
                load_atlas(path)
        joined["expanded_ids"]["2"] = [2, 3]
        with self.assertRaisesRegex(ValueError, "digest"):
            atlas_bundle(joined)
        self.assertEqual(entry["paths"]["2"], [2, 0, 3])

    def test_compact_digest_detects_plausible_unrecorded_path_corruption(self):
        entry = compact(_complete(self.study))
        digest = entry["cell_sha256"]
        self.assertEqual(entry["payload_sha256"], _checksum(entry))
        entry["paths"]["2"] = [2, 3]  # Valid shape and stop rule, different suffix.
        bank = {digest: entry}
        with self.assertRaisesRegex(ValueError, "digest"):
            with_paths(make_atlas(self.study, 0), bank)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "altered.gz"
            path.write_bytes(gzip.compress(json.dumps(bank).encode()))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_bank(path)

    def test_malformed_compact_entries_raise_value_error(self):
        entry = compact(_complete(self.study))
        digest = entry["cell_sha256"]
        a = make_atlas(self.study, 0)
        self.assertIs(with_paths(a, {}), a)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.gz"
            for bank in (
                [],
                None,
                {digest: None},
                {digest: {}},
                {digest: dict(entry, paths=[])},
                {digest: dict(entry, labels=None)},
                {digest: dict(entry, atlas_sha256="wrong")},
            ):
                with self.subTest(bank=bank):
                    with self.assertRaises(ValueError):
                        with_paths(a, bank)
                    path.write_bytes(gzip.compress(json.dumps(bank).encode()))
                    with self.assertRaises(ValueError):
                        load_bank(path)
            path.write_bytes(gzip.compress(b"{}")[:-3])
            with self.assertRaises(ValueError):
                load_bank(path)

    def test_compact_join_is_bound_to_the_recordings(self):
        a = _complete(self.study)
        entry = compact(a)
        digest = entry["cell_sha256"]
        partial = make_atlas(self.study, 1)
        joined = with_paths(partial, {digest: entry})
        self.assertEqual(missing(partial), [2])
        self.assertEqual(missing(joined), [])
        self.assertEqual(atlas_curve(joined, target="shift"), atlas_curve(a))
        self.assertEqual(atlas_bundle(joined)["sha256"], entry["atlas_sha256"])
        other = make_atlas(_study(seeds=(9,)), 0)
        self.assertEqual(missing(with_paths(other, {digest: entry})), [2])
        for mutate in (
            lambda x: x.update(cell_sha256="f" * 64),
            lambda x: x["paths"].pop("2"),
            lambda x: x["paths"].update({"2": [1, 0, 3]}),
            lambda x: x["paths"].update({"2": [2, 0]}),
            lambda x: x["paths"].update({"2": [2, 3, 0, 0]}),
            lambda x: x["paths"].update({"2": [2, 4, 3]}),
            lambda x: x["paths"].update({"1": [1, 0, 0, 0]}),
            lambda x: x["labels"].update({"1": "edited"}),
        ):
            changed = deepcopy(entry)
            mutate(changed)
            # Recomputing the checksum cannot authorize a conflicting recording.
            changed["payload_sha256"] = _checksum(changed)
            with self.subTest(change=mutate), self.assertRaises(ValueError):
                with_paths(partial, {digest: changed})


class AtlasCommand(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = _study((7, 9))
        self.file = self.root / "study.json.gz"
        save_study(self.study, self.file)
        self.cells = self.root / "cells"
        self.cells.mkdir()
        for i in (0, 2):
            (self.cells / f"{i}.json.gz").write_bytes(encode_atlas(_complete(self.study, i)))

    def command(self, *args, fail=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["atlas", str(self.file), *map(str, args)]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            if fail:
                with self.assertRaises(SystemExit) as exc:
                    main(argv)
                self.assertEqual(exc.exception.code, 2)
                return stderr.getvalue()
            self.assertEqual(main(argv), 0)
        return json.loads(stdout.getvalue())

    def test_evidence_to_bank_html_and_csv(self):
        bank = self.root / "paths.json.gz"
        html = self.root / "viewer.html"
        table = self.root / "contrast.csv"
        stats = self.command("--evidence", self.cells, "--write-bank", bank)
        self.assertEqual(
            stats,
            dict(cells=2, trials=4, noise_regenerated=False, paths=8, original=6, decisions=16),
        )
        self.assertEqual(len(load_bank(bank)), 2)
        result = self.command(
            "--bank",
            bank,
            "--html",
            html,
            "--trial",
            3,
            "--csv",
            table,
            "--reference",
            "stop",
            "--mode",
            "independent",
            "--cluster",
            "prompt",
        )
        self.assertEqual(result["cells"], 2)
        text = html.read_text(encoding="utf-8")
        self.assertIn("connect-src 'none'", text)
        self.assertNotIn("sea </script>", text)
        payload = re.search(r'id="bank">([^<]+)</script>', text)[1]
        doc = json.loads(gzip.decompress(base64.b64decode(payload)))
        self.assertEqual(doc["focus"], 3)
        self.assertEqual([c["seed"] for c in doc["cells"]], [7, 9])
        self.assertEqual(doc["cells"][0]["paths"]["2"], [2, 0, 3])
        with table.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["lag"] for r in rows], list("0123"))
        self.assertEqual(json.loads(rows[0]["indices"]), [0, 2])
        self.assertEqual(json.loads(rows[0]["reference_indices"]), [1, 3])
        self.assertAlmostEqual(float(rows[0]["estimate"]), -0.25)
        self.assertEqual(rows[0]["status"], "one_cluster")
        self.assertEqual(rows[1]["status"], "empty")
        self.assertEqual(rows[1]["estimate"], "")

    def test_cache_rejects_mismatched_incomplete_or_absent_cells(self):
        second = self.cells / "2.json.gz"
        second.write_bytes((self.cells / "0.json.gz").read_bytes())
        with self.assertRaisesRegex(ValueError, "recording mismatch"):
            compile_bank(self.study, self.cells)
        second.write_bytes(encode_atlas(make_atlas(self.study, 2)))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compile_bank(self.study, self.cells)
        second.unlink()
        self.assertIn("missing evidence", self.command("--evidence", self.cells, fail=True))

    def test_reject_invalid_requests_before_writing(self):
        empty = self.root / "empty.gz"
        empty.write_bytes(gzip.compress(b"{}"))
        saved = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        for args in (
            ("--bank", empty),
            ("--bank", empty, "--write-bank", empty),
            ("--evidence", self.cells, "--csv", self.file),
            ("--evidence", self.cells, "--write-bank", self.cells / "0.json.gz"),
            ("--evidence", self.cells, "--html", empty, "--csv", empty),
            ("--evidence", self.cells, "--trial", 4),
            ("--evidence", self.cells, "--reference", "absent"),
            ("--expand", self.cells),
            ("--bank", empty, "--noise"),
            ("--model", "toy=unused"),
        ):
            with self.subTest(args=args):
                self.command(*args, fail=True)
                self.assertEqual(saved, {p: p.read_bytes() for p in saved})


class _Engine:
    context_limit = 12
    vocab_size = 4
    eos_ids = {3}
    info = {"model": "toy", "revision": "v1"}

    def __init__(self):
        self.calls = []

    def encode(self, prompt):
        return [0]

    def start(self, ids):
        self.prompt = ids

    def logits(self, ids):
        import torch

        if ids[:1] != self.prompt or 3 in ids[1:]:
            raise AssertionError("wrong prompt or post-EOS evaluation")
        self.calls.append(tuple(ids))
        return torch.tensor([8.0, 0.0, 0.0, 0.0])

    def piece(self, token):
        return "ABC."[token]

    def decode(self, ids):
        return "".join(map(self.piece, ids))


@unittest.skipUnless(find_spec("torch"), "live inference needs PyTorch")
class Expansion(unittest.TestCase):
    def test_live_expansion_authenticates_source_and_resumes_after_an_interrupt(self):
        engine = _Engine()
        lab = Arena({"toy": engine}, {"plain": Plain(), "shift": Plain()})
        plan = dict(_study((7, 9))["plan"], targets=["shift"])
        s = run_study(lab, plan)
        a = make_atlas(s, 0)
        self.assertEqual(missing(a), [1, 2, 3])
        engine.calls.clear()
        engine.info = dict(engine.info, revision="v2")
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            expand_atlas(lab, a)
        engine.info["revision"] = "v1"
        self.assertEqual(engine.calls, [])
        first_cost = cost(a)
        expand_atlas(lab, a, limit=1)
        self.assertEqual(missing(a), [2, 3])
        self.assertEqual(engine.calls[0], (0, 0))
        self.assertEqual(engine.calls[1], (0, 0, 1))
        self.assertEqual(len(engine.calls) + cost(a) - 1, first_cost)
        expand_atlas(lab, a)
        self.assertEqual(path_ids(a, 3), [3])
        self.assertTrue(verify_atlas(a, check_noise=True)["noise_regenerated"])

        def interrupt(index, total):
            raise InterruptedError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(InterruptedError):
                compile_bank(s, root, lab=lab, noise=True, progress=interrupt)
            first = root / "0.json.gz"
            self.assertEqual(load_atlas(first, check_noise=True), a)
            self.assertFalse((root / "1.json.gz").exists())
            engine.calls.clear()
            bank, _ = compile_bank(s, root, lab=lab, noise=True)
            self.assertEqual(len(engine.calls), cost(make_atlas(s, 1)))
            self.assertEqual(len(bank), 2)
            with patch.object(
                engine, "logits", side_effect=AssertionError("ran inference on resume")
            ):
                self.assertEqual(compile_bank(s, root, lab=lab, noise=True)[0], bank)


if __name__ == "__main__":
    unittest.main()
