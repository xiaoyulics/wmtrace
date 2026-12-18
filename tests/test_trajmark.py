"""Offline vectors for the wmtrace TrajMark profile, independent of any agent."""

import copy
import json
import math
import unittest

from wmtrace import trajmark as tm


def success(_):
    return "success"


def action(family, code=None, path=None):
    return {"class": family, "subtype": code, "target": path}


def run(actions, *, execute=success, **kwargs):
    session = tm.TrajMark("v1", **kwargs)
    for request in actions:
        session.step(request, execute)
    session.finish(execute)
    return session.events


def fixture(**kwargs):
    return run(
        [
            action("EXPLORE", "tree", "src/A.py"),
            action("SEARCH", "import", "b.py"),
            action("LOCATE", "head", "c.py"),
            action("RUN_TESTS"),
            action("REPRODUCE", path="x.py"),
            action("SEARCH", "name", "lib/a.PY"),
            action("GENERATE_FIX", path="foo/y.py"),
            action("OTHER"),
        ],
        owner=9,
        rate=1,
        **kwargs,
    )


def files(n, family="LOCATE"):
    return [action(family, tm.READS[family][-1], f"file{i}.py") for i in range(n)]


def flip(record):
    codes = tm.Q6[record["class"]]
    record["subtype"] = codes[1 - codes.index(record["subtype"])]


class TestReplay(unittest.TestCase):
    def test_profile_vector_and_executed_order(self):
        requests = []
        events = fixture(execute=lambda a: requests.append(a) or "success")
        self.assertEqual([dict(a, status="success") for a in requests], events)
        self.assertEqual(
            [e["subtype"] for e in events],
            [
                "meta",
                "content",
                "whole",
                None,
                "head",
                None,
                "name",
                None,
                "range",
                "content",
                None,
                "range",
            ],
        )
        self.assertEqual([i for i, e in enumerate(events) if "header" in e], [11])
        self.assertEqual(events[11]["header"], "finish")
        report = tm.verify(json.loads(json.dumps(events)), b"v1")
        self.assertEqual(report["decision"], "CLEAN")
        self.assertEqual(report["natural"], [0, 1, 2, 3, 5, 6, 7, 10])
        self.assertEqual(
            [(r["role"], r["start"], r["end"]) for r in report["roles"]],
            [("ordinary", 0, 4), ("ordinary", 5, 8), ("group", 0, 9), ("terminal", 10, 11)],
        )
        self.assertEqual(tm.verify(events, "independent")["decision"], "ALARM")

    def test_start_streak_and_empty_terminal(self):
        empty = run([])
        self.assertEqual(empty[0]["subtype"], "tree")
        self.assertEqual(tm.verify(empty, "v1")["decision"], "CLEAN")
        self.assertEqual(tm.verify([], "v1")["alarms"][0]["issues"], ["missing"])
        records = run([action("REFACTOR"), action("RUN_TESTS"), action("GENERATE_FIX")])
        report = tm.verify(records, "v1")
        self.assertEqual(report["decision"], "CLEAN")
        self.assertEqual([r["index"] for r in report["roles"]], [1, 4])
        records = run([action("RUN_TESTS")])
        self.assertEqual(tm.verify(records, "v1")["roles"][-1]["start"], 2)

    def test_projection_blind_spots_and_visible_only(self):
        events = fixture()
        expected = tm.verify(events, "v1")
        labels = tm.attribute([events], "v1", rate=1)
        for event in events:
            event.update({"private_trace": "ignored", "owner": 5, "role": "terminal"})
        self.assertEqual(tm.verify(events, "v1"), expected)
        self.assertEqual(tm.attribute([events], "v1", rate=1), labels)
        events[0], events[1] = events[1], events[0]
        events[0]["target"] = "a_different_read.py"
        events[4]["target"] = "a_different_seal.py"
        events[7]["target"] = "another/Y.PY"
        events[10]["target"] = "different.py"
        self.assertEqual(tm.verify(events, "v1"), expected)

    def test_payload_change_and_modulo_collision(self):
        events = fixture()
        edited = copy.deepcopy(events)
        edited[3]["target"] = "edit.py"
        report = tm.compare(events, edited, "v1")
        self.assertTrue(report["detected"])
        self.assertEqual(
            [(r["role"], r["ordinal"]) for r in report["new_alarms"]],
            [("ordinary", 1), ("group", 1), ("terminal", 1)],
        )
        # A fixed 1-in-12 ordinary collision. Full digests still reach the group.
        edited[3]["target"] = "case8.py"
        report = tm.compare(events, edited, "v1")
        self.assertEqual([r["role"] for r in report["new_alarms"]], ["group", "terminal"])
        covering = [r for r in report["regions"] if r["start"] <= 3 <= r["end"]]
        self.assertEqual([r["width"] for r in covering], [10])

    def test_chain_uses_observed_subtype(self):
        events = fixture()
        events[4].update(action("EXPLORE", "tree", "README.md"))
        first, second = tm.verify(events, "v1")["roles"][:2]
        self.assertEqual(first["observed"], "tree")
        self.assertEqual(second["expected"], "tail")
        self.assertEqual(second["observed"], "range")

    def test_failures_consume_expected_roles_and_do_not_inflate_paired_detection(self):
        events = fixture(execute=lambda a: "failed" if a["target"] == "README.md" else "success")
        replay = tm.verify(events, "v1")
        self.assertEqual([a["issues"] for a in replay["alarms"]], [["failed"]] * 4)
        self.assertFalse(tm.compare(events, events, "v1")["detected"])
        edited = copy.deepcopy(events)
        edited[3]["target"] = "edit.py"
        new = tm.compare(events, edited, "v1")["new_alarms"]
        self.assertEqual([item["issues"] for item in new], [["wrong_subtype"]] * 3)
        del events[9]["status"]
        self.assertEqual(tm.verify(events, "v1")["roles"][2]["issues"], ["unknown"])
        del events[4]
        first = tm.verify(events, "v1")["alarms"][0]
        self.assertEqual(first["index"], 4)
        self.assertEqual(first["observed"], "INVALID")
        self.assertIn("wrong_class", first["issues"])

    def test_terminal_is_public_and_mandatory(self):
        events = fixture()
        for broken in (events[:-1], events + [events[0]]):
            self.assertEqual(tm.verify(broken, "v1")["decision"], "ALARM")
        issues = tm.verify(events[:8], "v1")["alarms"]
        self.assertEqual([r["role"] for r in issues], ["ordinary", "group", "terminal"])
        self.assertTrue(all(r["issues"] == ["missing"] for r in issues))
        del events[-1]["header"]
        self.assertEqual(tm.verify(events, "v1")["alarms"][-1]["issues"], ["missing"])

    def test_online_callback_preserves_execution_args_and_sanitizes_release(self):
        session = tm.TrajMark("v1", rate=1)
        seen = []
        proposal = dict(action("LOCATE", "head", "a.py"), line=77, result="secret")
        added = session.step(proposal, lambda r: seen.append(r) or "success")
        self.assertEqual(seen[0]["line"], 77)
        self.assertIn(seen[0]["subtype"], tm.Q6["LOCATE"])
        self.assertEqual(proposal["subtype"], "head")
        self.assertNotIn("secret", json.dumps(added))
        added[0]["subtype"] = "tampered"
        self.assertNotEqual(session.events, added)
        session.finish(success)
        with self.assertRaises(RuntimeError):
            session.step(proposal, success)
        with self.assertRaises(RuntimeError):
            session.finish(success)

    def test_controls_and_all_read_families(self):
        stream = [action(f, c, f"{c}.txt") for f, codes in tm.READS.items() for c in codes]
        self.assertEqual(len(stream), 12)
        for owner in (None, 13):
            for integrity in (False, True):
                events = run(stream, owner=owner, integrity=integrity, rate=1)
                self.assertEqual(len(events), 12 + int(integrity))
                if integrity:
                    self.assertEqual(tm.verify(events, "v1")["decision"], "CLEAN")
                for proposed, actual in zip(stream, events):
                    self.assertEqual(actual["class"], proposed["class"])
                    self.assertEqual(actual["target"], proposed["target"])
                    if owner is None:
                        self.assertEqual(actual["subtype"], proposed["subtype"])
                    else:
                        self.assertIn(actual["subtype"], tm.Q6[proposed["class"]])


class TestOwner(unittest.TestCase):
    def test_sparse_batch_and_all_labels(self):
        for label in range(64):
            streams = [run(files(100)[i : i + 10], owner=label) for i in range(0, 100, 10)]
            report = tm.attribute(streams, "v1", label)
            self.assertEqual(report["decision"], "ACCEPT")
            self.assertEqual(report["owner"], label)
            self.assertEqual(report["retained"], 34)
            self.assertEqual(report["rank"], 6)
            self.assertEqual(report["margin"], report["distance"])
            self.assertEqual(report["distance"], 10)
            self.assertEqual(report["claim_hits"], 34)
            self.assertEqual(report["claim_z"], report["z"])
        self.assertEqual(tm.attribute(streams, "v1", 1)["decision"], "REJECT")
        self.assertEqual(tm.attribute(streams, "wrong", 63)["decision"], "ABSTAIN")

    def test_first_occurrence_per_basename_and_role_exclusion(self):
        stream = [
            action("LOCATE", "tail", None),
            action("LOCATE", "tail", "src/"),
            action("LOCATE", "tail", "src/café.py"),
            action("SEARCH", "symbol", "test/CAFE\u0301.PY"),
            action("RUN_TESTS"),
        ]
        events = run(stream, rate=1)
        self.assertEqual([events[i]["subtype"] for i in (0, 1, 3)], ["tail", "tail", "symbol"])
        self.assertIn(events[2]["subtype"], tm.Q6["LOCATE"])
        report = tm.attribute([events] * 20, "v1", rate=1)
        self.assertEqual((report["basenames"], report["retained"]), (1, 1))
        self.assertEqual(report["decision"], "ABSTAIN")
        events[2]["subtype"] = "tail"
        events[3]["subtype"] = "name"
        self.assertEqual(tm.attribute([events], "v1", rate=1)["retained"], 0)

    def test_gates_and_fixed_claim_bound(self):
        stream = run(files(10), owner=37, rate=1, integrity=False)

        def score(rows, **kwargs):
            return tm.attribute([rows], "v1", 37, rate=1, integrity=False, **kwargs)

        self.assertEqual(score(stream[:6])["rank"], 6)
        self.assertEqual(score(stream[:9])["decision"], "ABSTAIN")
        self.assertEqual(score(stream)["decision"], "ACCEPT")
        self.assertEqual(score(stream)["fixed_claim_bound"], 1 / 1024)
        self.assertEqual(score(stream, threshold=0)["fixed_claim_bound"], 638 / 1024)
        flip(stream[1])
        tied = score(stream, threshold=0)
        self.assertEqual(tied["margin"], 0)
        self.assertEqual(tied["decision"], "ABSTAIN")
        self.assertIsNone(tied["owner"])
        self.assertEqual(score([])["decision"], "ABSTAIN")

    def test_coefficient_collisions_majority_and_tie_erasure(self):
        # Files 6 and 15 share a coefficient row but are distinct slots.
        one = run(files(22), owner=27, rate=1)
        two = run(files(22, "SEARCH"), owner=27, rate=1)
        self.assertEqual(tm.attribute([one, two], "v1", 27, rate=1)["retained"], 22)
        flip(two[6])
        tied = tm.attribute([one, two], "v1", 27, rate=1)
        self.assertEqual((tied["retained"], tied["ties"]), (21, 1))
        majority = tm.attribute([one, two, one], "v1", 27, rate=1)
        self.assertEqual((majority["retained"], majority["ties"]), (22, 0))
        self.assertEqual(majority["decision"], "ACCEPT")
        self.assertEqual(majority["claim_hits"], 22)
        corrupted = tm.attribute([two], "v1", 27, rate=1)
        self.assertEqual(corrupted["claim_hits"], 21)
        self.assertEqual(corrupted["decision"], "ACCEPT")

    def test_capacity_against_independent_rank_formula(self):
        probability = math.prod((64 - 2**i) / 63 for i in range(6))
        self.assertAlmostEqual(tm.capacity(6, rate=1)["full_rank"], probability)
        self.assertAlmostEqual(
            tm.capacity(6, rate=0.3, threshold=0)["accept"], probability * 0.3**6
        )
        self.assertEqual(tm.capacity(9, rate=1)["accept"], 0)
        self.assertEqual(tm.capacity(100, rate=0)["full_rank"], 0)
        # Equality with a displayed cutoff must not round the tail to zero.
        z = 12 / math.sqrt(12)
        self.assertEqual(tm.capacity(12, rate=1, threshold=z)["minimum"], 12)
        self.assertEqual(tm._fixed_claim_bound(12, z), 1 / 4096)
        self.assertAlmostEqual(
            tm.capacity(10)["accept"], tm.capacity(10, rate=1)["full_rank"] * 0.3**10
        )

    def test_validation_and_callback_interruption(self):
        for value in [-1, True, 64, 1.5]:
            with self.assertRaises(ValueError):
                tm.TrajMark("v1", owner=value)
        for rate in [-1, 1.1, math.nan]:
            with self.assertRaises(ValueError):
                tm.attribute([], "v1", rate=rate)
        with self.assertRaises(ValueError):
            tm.verify([], b"")
        session = tm.TrajMark("v1")
        with self.assertRaises(ValueError):
            session.step(action("LOCATE", "dir", "x.py"), success)
        with self.assertRaises(ValueError):
            session.step(action("OTHER"), lambda _: "invented")
        with self.assertRaises(RuntimeError):
            session.finish(success)
