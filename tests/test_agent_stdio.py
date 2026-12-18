"""In-memory client/server checks with no model, SDK or network access."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from wmtrace.agent_stdio import serve


class Dummy:
    def __init__(self):
        self.calls = []

    def tools(self):
        return [
            dict(
                name="point",
                description="Inspect one lag",
                inputSchema={"type": "object"},
                annotations={"readOnlyHint": True},
            )
        ]

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if "fail" in arguments:
            raise ValueError("Choose another lag")
        if "internal" in arguments:
            raise RuntimeError("private path")
        print("diagnostic")
        return {"paired": 185, "label": "烘焙\n面包"}


def request(rid, method, **params):
    result = dict(jsonrpc="2.0", method=method, params=params)
    if rid is not None:
        result["id"] = rid
    return result


def initialize(version="2025-11-25"):
    return request(
        0,
        "initialize",
        protocolVersion=version,
        capabilities={},
        clientInfo={"name": "test", "version": "1"},
    )


def modern(version="2026-07-28"):
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
    }


class StdioTools(unittest.TestCase):
    def exchange(self, *items):
        self.reader = Dummy()
        raw = "".join(
            (item if isinstance(item, str) else json.dumps(item)) + "\n" for item in items
        )
        sink = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(raw)),
            redirect_stdout(sink),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(serve(self.reader), 0)
        return [json.loads(line) for line in sink.getvalue().splitlines()]

    def test_discovery_does_not_call_tools(self):
        hello, tools, pong = self.exchange(
            initialize("2099-01-01"),
            request(None, "notifications/initialized"),
            request(1, "tools/list"),
            request(2, "ping"),
        )
        self.assertEqual(hello["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(hello["result"]["capabilities"], {"tools": {}})
        self.assertEqual(tools["result"]["tools"], self.reader.tools())
        self.assertEqual(pong, {"id": 2, "jsonrpc": "2.0", "result": {}})
        self.assertEqual(self.reader.calls, [])

    def test_legacy_text_and_structured_tools(self):
        for version in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
            with self.subTest(version=version):
                hello, reply = self.exchange(
                    initialize(version),
                    request(None, "notifications/initialized"),
                    request("abc", "tools/call", name="point", arguments={"lag": 12}),
                )
                self.assertEqual(hello["result"]["protocolVersion"], version)
                self.assertEqual(reply["id"], "abc")
                result = reply["result"]
                self.assertFalse(result["isError"])
                payload = json.loads(result["content"][0]["text"])
                self.assertEqual(payload["label"], "烘焙\n面包")
                if version >= "2025-06-18":
                    self.assertEqual(result["structuredContent"], payload)
                else:
                    self.assertNotIn("structuredContent", result)
                self.assertEqual(self.reader.calls, [("point", {"lag": 12})])

    def test_current_discovery_and_request_metadata(self):
        hello, reply, bad, missing, unknown = self.exchange(
            request(1, "server/discover", _meta=modern()),
            request(2, "tools/call", _meta=modern(), name="point"),
            request(3, "tools/list", _meta=modern("2099-01-01")),
            request(
                4, "tools/list", _meta={"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
            ),
            request(5, "tools/list"),
        )
        self.assertIn("2026-07-28", hello["result"]["supportedVersions"])
        self.assertIn("io.modelcontextprotocol/serverInfo", hello["result"]["_meta"])
        self.assertEqual(reply["result"]["resultType"], "complete")
        self.assertEqual(reply["result"]["structuredContent"]["paired"], 185)
        self.assertEqual(bad["error"]["code"], -32022)
        self.assertEqual(bad["error"]["data"]["supported"], hello["result"]["supportedVersions"])
        self.assertEqual(missing["error"]["code"], -32602)
        self.assertEqual(unknown["error"]["code"], -32602)

    def test_recover_after_errors_and_ignore_notifications(self):
        out = self.exchange(
            '{"nan":NaN}',
            "[]",
            initialize(),
            request(None, "notifications/initialized"),
            request(1, "tools/call", name="missing"),
            request(2, "tools/call", name="point", arguments=[]),
            request(None, "tools/call", name="point"),
            request(3, "badMethod"),
            request(4, "tools/call", name="point", arguments={"fail": True}),
            request(5, "tools/call", name="point", arguments={"internal": True}),
            request(6, "ping"),
        )
        self.assertEqual([r["id"] for r in out], [None, None, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [r["error"]["code"] for r in out if "error" in r],
            [-32700, -32600, -32602, -32602, -32601, -32603],
        )
        self.assertTrue(out[6]["result"]["isError"])
        self.assertIn("lag", out[6]["result"]["content"][0]["text"])
        self.assertNotIn("private path", str(out))
        self.assertEqual(len(self.reader.calls), 2)
        self.assertEqual(out[-1]["result"], {})

    def test_binary_stdio_and_eof(self):
        raw = json.dumps(request("é", "ping"), ensure_ascii=False).encode("utf-8") + b"\n"
        sink = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        with (
            patch("sys.stdin", io.TextIOWrapper(io.BytesIO(raw), encoding="ascii")),
            redirect_stdout(sink),
        ):
            self.assertEqual(serve(Dummy()), 0)
        self.assertEqual(json.loads(sink.buffer.getvalue())["id"], "é")
        self.assertEqual(self.exchange(), [])
