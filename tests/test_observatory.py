"""Public Observatory views, offline exports and the two stdio transports."""

from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from elsewhen import (
    Experiment,
    Reader,
    case_from_pair,
    cases,
    compare,
    evidence,
    find_twins,
    inspect_case,
    load_case,
    render,
    routing_step,
    summary,
    validate_case,
    verify_pair,
)
from elsewhen.__main__ import main


GALLERY = import_module("elsewhen.catalog")
WARM = "sampling-bakery-warm"


def embedded_cases(page):
    """Read the actual inline JSON without running JavaScript."""
    assignment = re.search(r"\bconst\s+bundled\s*=\s*", page)
    result, _ = json.JSONDecoder().raw_decode(page, assignment.end())
    return result


class ObservatoryViews(unittest.TestCase):
    def test_gallery_and_replay_addresses(self):
        gallery = cases()
        expected = {"bakery", "signal", "route", "reasoning", "alignment"}
        expected.update(
            f"sampling-{prompt}-{policy}"
            for prompt in ("bakery", "signal")
            for policy in ("warm", "cool", "nucleus", "greedy")
        )
        self.assertEqual(len(gallery), 13)
        self.assertEqual({v["id"] for v in gallery}, expected)
        self.assertEqual(len({v["lab"] for v in gallery}), 5)
        gallery[0]["a"].clear()
        self.assertTrue(load_case(gallery[0]["id"])["a"])
        step = inspect_case("bakery", 12)
        self.assertEqual(step["trial"], 106)
        self.assertEqual(step["fragment"], "#case=bakery&lag=12")
        self.assertEqual(step["index"], 15)
        self.assertEqual(step["a"], {"id": 38231, "label": " pastries"})
        self.assertEqual(step["b"], {"id": 34610, "label": " roasting"})
        self.assertEqual(step["changed_lags"], [0, *range(12, 24)])
        self.assertEqual(step["first_reappearance"], 12)
        self.assertFalse(inspect_case("bakery", 11)["different"])
        self.assertEqual(step["view_sha256"], inspect_case("bakery", 0)["view_sha256"])
        for lag in (True, -1, 24, 1.5):
            with self.assertRaises(ValueError):
                inspect_case("bakery", lag)

    def test_visible_difference_and_hidden_state_are_independent(self):
        # Same action from different positions, then different moves to a common position.
        for case, lag, exposed, action, state in (
            ("route", 0, True, True, True),
            ("route", 5, False, False, True),
            ("route", 6, False, True, False),
            ("reasoning", 8, False, True, False),
            ("reasoning", 9, False, False, False),
            ("alignment", 7, False, True, True),
            ("alignment", 9, False, False, True),
        ):
            with self.subTest(case=case, lag=lag):
                row = inspect_case(case, lag)
                self.assertIs(row["exposed"], exposed)
                self.assertIs(row["different"], action)
                self.assertIs(row["state_differs_after_step"], state)
        self.assertNotIn("state_differs_after_step", inspect_case("signal"))

    def test_equal_labels_can_have_different_ids(self):
        def step(state, i, draws, patch):
            return state, 1 if patch is None else "1"

        pair = Experiment({}, step, 8, 4).run().fork(1, True)
        view = case_from_pair(pair)
        self.assertEqual(view["a"], view["b"])
        self.assertEqual(view["prefix"], "1")
        self.assertNotEqual(view["a_ids"][0], view["b_ids"][0])
        self.assertEqual(summary(view)["changed_lags"], [0])

    def test_twins_compare_observed_ids_in_matched_contexts(self):
        result = compare("bakery", WARM)
        self.assertTrue(result["matched_baseline"])
        self.assertTrue(result["identical_observed_ids"])
        self.assertEqual(result["different_lags"], [])
        self.assertEqual(result["paired"], 24)
        self.assertEqual(result["unpaired"], 0)
        self.assertNotEqual(result["left"]["intervention"], result["right"]["intervention"])
        twins = find_twins("bakery")
        self.assertEqual(twins["through"], 23)
        self.assertEqual(twins["candidates"], 4)
        self.assertEqual([x["id"] for x in twins["matches"]], [WARM])
        self.assertIsNone(twins["matches"][0]["first_difference"])
        self.assertEqual(find_twins("signal")["matches"], [])
        cold = compare("bakery", "sampling-bakery-cool")
        self.assertFalse(cold["identical_observed_ids"])
        self.assertEqual(cold["different_lags"], [0, *range(12, 24)])

    def test_early_stop_is_neither_a_match_nor_a_mismatch(self):
        short = load_case(WARM)
        short["b"].pop()
        short["b_ids"].pop()
        with patch.object(
            GALLERY,
            "load_case",
            side_effect=lambda key: short if key == WARM else load_case(key),
        ):
            row = inspect_case(WARM, 23)
            self.assertIsNone(row["b"])
            self.assertIsNone(row["different"])
            self.assertEqual(row["paired"], 23)
            self.assertEqual(row["unpaired"], 1)
            comparison = compare("bakery", WARM)
            self.assertFalse(comparison["identical_observed_ids"])
            self.assertEqual(comparison["different_lags"], [])
            self.assertEqual(comparison["unpaired"], 1)
            self.assertEqual(find_twins("bakery")["matches"], [])
            self.assertEqual(find_twins("bakery", through=23)["matches"], [])
            self.assertEqual([x["id"] for x in find_twins("bakery", through=22)["matches"]], [WARM])

    def test_mismatch_rejection_including_noise_and_baseline(self):
        for other in ("signal", "sampling-signal-warm", "route", "missing"):
            with self.assertRaises(ValueError):
                compare("bakery", other)
        # Change exactly one matching condition, leaving the seed and prompt alone.
        altered = evidence(WARM)
        altered["noise_sha256"] = "0" * 64
        with patch.object(
            GALLERY, "evidence", side_effect=lambda k: altered if k == WARM else evidence(k)
        ):
            with self.assertRaisesRegex(ValueError, "matching"):
                compare("bakery", WARM)
        baseline = load_case(WARM)
        baseline["a"][0], baseline["a_ids"][0] = baseline["b"][0], baseline["b_ids"][0]
        validate_case(baseline)
        with patch.object(
            GALLERY,
            "load_case",
            side_effect=lambda k: baseline if k == WARM else load_case(k),
        ):
            with self.assertRaisesRegex(ValueError, "matching"):
                compare("bakery", WARM)

    def test_untrusted_markup_roundtrips_as_data(self):
        text = "</script><b>観測</b>&\u2028__ELSEWHEN_LOCAL____ELSEWHEN_CASES__"
        view = load_case("route")
        view.update(title=text, prefix=text, description=text)
        view["b"][0], view["b_ids"][0] = text, "unique"
        page = render(view)
        self.assertNotIn("</script><b>", page)
        self.assertNotIn("innerHTML", page)
        self.assertIn(r"\u003c/script\u003e", page)
        self.assertIn(r"\u0026", page)
        self.assertEqual(embedded_cases(page), [view])
        self.assertIn("const customPage = 'true' === 'true'", page)

    def test_invalid_views_never_render(self):
        view = load_case("bakery")
        for change in (
            dict(extra=1),
            dict(seed=True),
            dict(id="#bad"),
            dict(lag=24),
            dict(a_ids=view["a_ids"][:-1]),
            dict(b_ids=[False] + view["b_ids"][1:]),
            dict(b_ids=[view["a_ids"][0]] + view["b_ids"][1:]),
        ):
            with self.assertRaises(ValueError):
                render(dict(view, **change))
        for invalid in ([], [view, view], evidence("route")):
            with self.assertRaises(ValueError):
                render(invalid)


class ObservatoryCommands(unittest.TestCase):
    def cli(self, *args, stdin="", code=0):
        out, err = io.StringIO(), io.StringIO()
        with patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err):
            actual = main([str(x) for x in args])
        self.assertEqual(actual, code, err.getvalue() + out.getvalue()[:500])
        self.assertEqual(err.getvalue(), "")
        return out.getvalue().strip()

    def test_observatory_commands(self):
        listing = json.loads(self.cli("list"))
        self.assertEqual(listing["schema"], "elsewhen.agent/1")
        self.assertEqual(listing["cases"], [summary(c) for c in cases()])
        self.assertEqual(
            json.loads(self.cli("inspect", "bakery", "--lag", 12)), inspect_case("bakery", 12)
        )
        self.assertEqual(json.loads(self.cli("compare", "bakery", WARM)), compare("bakery", WARM))
        self.assertEqual(
            json.loads(self.cli("twins", "bakery", "--through", 12)), find_twins("bakery", 12)
        )
        for command in (
            ("inspect", "route", "--lag", -1),
            ("compare", "bakery", "signal"),
            ("twins", "bakery", "--through", 24),
            ("agent", "inspect_case", '{"id":"route","lag":false}'),
        ):
            response = json.loads(self.cli(*command, code=2))
            self.assertEqual(response["schema"], "elsewhen.agent/1")
            self.assertTrue(response["error"])

    def test_cli_offline_verification(self):
        report = json.loads(self.cli("verify"))
        self.assertTrue(report["verified"])
        self.assertEqual(report["cases"], 13)
        self.assertEqual(set(report["simulations"]), {"route", "reasoning", "alignment"})
        self.assertTrue(all(r["replayed"] for r in report["simulations"].values()))
        self.assertTrue(report["bakery"]["identical_observed_ids"])
        self.assertFalse(report["case_noise_regenerated"])

    def test_export_to_demo_and_raw_evidence_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            view, page, raw = folder / "view.json", folder / "demo.html", folder / "raw.json"
            self.assertEqual(self.cli("demo", "-o", page), page.resolve().as_uri())
            default = page.read_text(encoding="utf-8")
            self.assertEqual(embedded_cases(default), cases())
            self.assertIn("const customPage = 'false' === 'true'", default)
            meta = json.loads(self.cli("export", "bakery", "--lag", 12, "-o", view))
            self.assertFalse(meta["evidence"])
            exported = json.loads(view.read_text(encoding="utf-8"))
            self.assertEqual(exported, dict(load_case("bakery"), lag=12))
            self.assertEqual(summary(exported), summary(load_case("bakery")))
            self.cli("demo", "--input", view, "-o", page)
            self.assertEqual(embedded_cases(page.read_text(encoding="utf-8")), [exported])
            self.cli("demo", "--input", view, "-o", view, code=2)
            self.assertEqual(json.loads(view.read_text(encoding="utf-8")), exported)
            self.cli("export", "route", "--evidence", "--lag", 2, "-o", raw, code=2)
            self.assertFalse(raw.exists())
            meta = json.loads(self.cli("export", "route", "--evidence", "-o", raw))
            self.assertTrue(meta["evidence"])
            record = json.loads(raw.read_text(encoding="utf-8"))
            self.assertEqual(record, evidence("route"))
            self.assertTrue(verify_pair(record, routing_step)["replayed"])

    def test_agent_schema_and_live_fork(self):
        response = json.loads(self.cli("agent", "--schema"))
        self.assertEqual(response["schema"], "elsewhen.agent/1")
        descriptors = response["tools"]
        names = {t["name"] for t in descriptors}
        self.assertEqual(len(names), len(descriptors))
        self.assertTrue(
            {"list_cases", "inspect_case", "compare_cases", "find_twins", "fork_route", "overview"}
            <= names
        )
        self.assertTrue(all(t["annotations"]["readOnlyHint"] for t in descriptors))
        args = {"at": 5, "seed": 182, "horizon": 9}
        pair = json.loads(self.cli("agent", "fork_route", json.dumps(args)))
        self.assertEqual([s["index"] for s in pair["steps"] if s["exposed"]], [5])
        self.assertEqual(pair["seed"], 182)
        self.assertEqual(len(pair["steps"]), 9)
        self.assertTrue(verify_pair(pair, routing_step)["replayed"])
        for bad in (
            {"at": True},
            {"at": 0, "path": "x"},
            {"at": 0, "horizon": 65},
            {"at": 5, "horizon": 5},
        ):
            with self.assertRaises(ValueError):
                Reader().call("fork_route", bad)

    def test_jsonl_invalid_input_does_not_break_the_next_request(self):
        source = "\n".join(
            (
                "{",
                "",
                '{"id":7,"tool":"compare_cases","arguments":{"left":"bakery","right":"signal"}}',
                '{"id":"next","tool":"inspect_case","arguments":{"id":"route","lag":6}}',
            )
        )
        rows = self.cli("agent", "--jsonl", stdin=source).splitlines()
        malformed, mismatch, success = map(json.loads, rows)
        self.assertIsNone(malformed["id"])
        self.assertEqual(mismatch["id"], 7)
        for bad in (malformed, mismatch):
            self.assertEqual(bad["schema"], "elsewhen.agent/1")
            self.assertEqual(bad["error"]["code"], "invalid_request")
            self.assertNotIn("result", bad)
        self.assertEqual(success, {"id": "next", "result": inspect_case("route", 6)})

    def test_mcp_initialization_and_structured_tool_results(self):
        requests = [
            dict(id=1, method="initialize", params={"protocolVersion": "2025-11-25"}),
            dict(method="notifications/initialized"),
            dict(id=2, method="tools/list"),
            dict(
                id=3,
                method="tools/call",
                params=dict(name="inspect_case", arguments={"id": "unknown"}),
            ),
            dict(
                id=4,
                method="tools/call",
                params=dict(name="inspect_case", arguments={"id": "alignment", "lag": 7}),
            ),
        ]
        source = "\n".join(json.dumps(dict(jsonrpc="2.0", **req)) for req in requests)
        replies = [json.loads(s) for s in self.cli("agent", "--mcp", stdin=source).splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
        self.assertTrue(all(r["jsonrpc"] == "2.0" for r in replies))
        hello, listing, bad, good = [r["result"] for r in replies]
        self.assertEqual(hello["serverInfo"]["name"], "elsewhen")
        self.assertIn("untrusted", hello["instructions"])
        self.assertEqual(listing["tools"], Reader().tools())
        self.assertTrue(bad["isError"])
        self.assertFalse(good["isError"])
        self.assertEqual(good["structuredContent"], inspect_case("alignment", 7))
        self.assertEqual(json.loads(good["content"][0]["text"]), good["structuredContent"])

    def test_mcp_per_request_discovery_and_twins(self):
        namespace = "io.modelcontextprotocol/"
        meta = {
            namespace + "protocolVersion": "2026-07-28",
            namespace + "clientCapabilities": {},
        }
        source = "\n".join(
            json.dumps(
                dict(jsonrpc="2.0", id=method, method=method, params=dict(_meta=meta, **args))
            )
            for method, args in (
                ("server/discover", {}),
                ("tools/call", dict(name="find_twins", arguments={"id": "bakery"})),
            )
        )
        discovery, twins = [
            json.loads(s)["result"] for s in self.cli("agent", "--mcp", stdin=source).splitlines()
        ]
        for result in (discovery, twins):
            self.assertEqual(result["resultType"], "complete")
            self.assertEqual(result["_meta"][namespace + "serverInfo"]["name"], "elsewhen")
        self.assertIn("find_twins", discovery["instructions"])
        self.assertEqual(twins["structuredContent"], find_twins("bakery"))
