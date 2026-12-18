"""Portable debugger rendering and optional loopback-only inference server."""

from __future__ import annotations

import gzip
import json
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import secrets
from threading import Lock

from .race import Policy
from .pulse_web import workspace
from .time import TimeMachine, replay, _json

ROOT = Path(__file__).parent


def load_example():
    with gzip.open(ROOT / "astronomer.json.gz", "rt", encoding="utf-8") as f:
        t = json.load(f)
    replay(t)
    return t


def _is_child(parent, digest, child):
    """Check the displayed fork against both recordings, without a model."""
    fork = child.get("fork")
    if not isinstance(fork, dict) or fork.get("parent") != digest:
        return False
    i = fork.get("at")
    left, right = parent["steps"], child["steps"]
    if type(i) is not int or not 0 <= i < min(len(left), len(right)):
        return False
    shared = ("seed", "prompt", "prompt_ids", "capacity", "gamma", "sampler", "key_mode")
    if left[:i] != right[:i] or any(parent[k] != child[k] for k in shared):
        return False
    # The first affected step has the same prefix, so its raw frame is identical.
    frame = ("rows", "raw_green", "raw_entropy", "raw_logz")
    if any(left[i].get(k) != right[i].get(k) for k in frame):
        return False
    if type(fork.get("once")) is not bool or "force" not in fork:
        return False
    force = fork["force"]
    if (force is not None) != right[i]["forced"]:
        return False
    if force is not None and (type(force) is not int or force != right[i]["id"]):
        return False
    for j in range(i + 1, len(right)):
        scheduled = left[min(j, len(left) - 1)] if fork["once"] else right[i]
        if right[j]["forced"] or right[j]["policy"] != scheduled["policy"]:
            return False
    return True


def _render(tape, lang, nonce=None, comparison=None, *, arena=None):
    if lang not in ("en", "zh"):
        raise ValueError("choose en or zh")
    report = replay(tape)
    pair = None
    if comparison is not None:
        check = replay(comparison)
        if not _is_child(tape, report["sha256"], comparison):
            raise ValueError("comparison must be a direct child of the supplied path")
        pair = dict(tape=comparison, report=check, id="paired")
    payload = _json(dict(tape=tape, lang=lang, auth=nonce, report=report, pair=pair)).replace(
        "<", r"\u003c"
    )
    html = (ROOT / "studio.html").read_text("utf-8")
    return (
        html.replace("__CONNECT__", "'self'" if nonce else "'none'")
        .replace("__STYLE__", (ROOT / "studio.css").read_text("utf-8"))
        .replace("__SCRIPT__", (ROOT / "studio.js").read_text("utf-8"))
        .replace("__PULSE__", workspace(tape, arena))
        .replace("__DATA__", payload)
    )


def render_debugger(tape, *, lang="en", comparison=None):
    """Self-contained HTML with local, fixed-prefix recomputation."""
    return _render(tape, lang, comparison=comparison)


def _server(
    tape, *, lang="en", snapshot=None, port=8765, machine=None, arena=None, arena_report=None
):
    """Create a single-user HTTP service. Serialize model access across tabs."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("invalid port")
    token = secrets.token_hex(24)
    from .arena import Arena, DEFAULT_MODEL

    if arena is None:
        from .engine import Engine

        arena = Arena({DEFAULT_MODEL: lambda: Engine(snapshot)})
    html = _render(tape, lang, token, arena=arena).encode()
    arena_html = None
    comparisons = OrderedDict()

    def recording():
        nonlocal arena_report
        if arena_report is None:
            from .arena import load_arena

            arena_report = load_arena()
        return arena_report

    sessions = OrderedDict()
    lock = Lock()

    def dispatch(data):
        nonlocal machine
        if not isinstance(data, dict):
            raise ValueError("expected a JSON request object")
        op = data.get("action")
        if op == "study-cell":
            from .study_web import run_request

            return run_request(arena, data)
        if op == "arena":
            from .arena_web import _request

            comparison = _request(arena, data)
            sid = secrets.token_hex(12)
            comparisons[sid] = comparison
            if len(comparisons) > 4:
                comparisons.popitem(last=False)
            return {**comparison, "session_id": sid}
        if op == "pulse":
            from .pulse_web import run_request

            name = data.get("parent")
            if name == "arena":
                parent = recording()
            elif name == "root":
                parent = tape
            else:
                parent = sessions.get(name) or comparisons.get(name)
            return run_request(arena, parent, data)
        steps = data.get("steps", 48)
        if type(steps) is not int or not 1 <= steps <= 256:
            raise ValueError("choose 1..256 steps")
        if op == "export":
            root = tape if data["parent"] == "root" else sessions[data["parent"]]
            child = sessions[data["child"]]
            return {"html": render_debugger(root, lang=data["lang"], comparison=child)}
        if machine is None:
            machine = TimeMachine(snapshot)
        policy = Policy(**data["policy"])
        if op == "record":
            prompt = data["prompt"]
            if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2048:
                raise ValueError("expected 1..2048 prompt characters")
            if len(machine.engine.encode(prompt)) > 1024:
                raise ValueError("prompt exceeds 1024 tokens")
            result = machine.record(
                prompt,
                seed=data["seed"],
                policy=policy,
                steps=steps,
                capacity=max(64, policy.top_k),
            )
        elif op == "fork":
            parent = tape if data["parent"] == "root" else sessions.get(data["parent"])
            if parent is None:
                raise ValueError("this session expired, return to the original recording")
            if (
                len(parent["steps"]) > 2048
                or type(data["at"]) is not int
                or data["at"] + steps > 2048
            ):
                raise ValueError("branch exceeds 2048 tokens")
            result = machine.fork(
                parent,
                data["at"],
                policy=policy,
                steps=steps,
                force=data.get("force"),
                once=data.get("once", False),
            )
        else:
            raise ValueError("unknown action")
        sid = secrets.token_hex(12)
        report = replay(result)
        sessions[sid] = result
        if len(sessions) > 12:
            sessions.popitem(last=False)
        return dict(id=sid, tape=result, report=report)

    class Local(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, payload, ctype="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(payload)

        def _host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            nonlocal arena_html
            if self._host() and self.path == "/atlas":
                with gzip.open(ROOT / "atlas-view.html.gz", "rb") as f:
                    self.send(200, f.read(), "text/html")
                return
            if self._host() and self.path == "/study":
                from .study_web import live_page

                self.send(200, live_page(arena, token).encode(), "text/html")
                return
            if self._host() and self.path == "/arena":
                from .arena_web import _page

                with lock:
                    if arena_html is None:
                        arena_html = _page(recording(), arena, token).encode()
                self.send(200, arena_html, "text/html")
                return
            if not self._host() or self.path != "/":
                return self.send(404, b"{}")
            self.send(200, html, "text/html")

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (
                self.path != "/api"
                or not self._host()
                or origin != f"http://127.0.0.1:{self.server.server_port}"
                or self.headers.get("X-Wmtrace") != token
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send(403, b"{}")
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= 32768:
                    return self.send(413, b"{}")
                payload = json.loads(self.rfile.read(length))
                with lock:
                    output = _json(dispatch(payload)).encode()
            except (KeyError, TypeError, OverflowError, ValueError, IndexError) as exc:
                return self.send(400, _json({"error": str(exc)}).encode())
            except Exception as exc:
                print(f"Inference failed: {exc}", flush=True)
                return self.send(
                    500, b'{"error":"Inference failed. Check server logs and dependencies."}'
                )
            self.send(200, output)

    return ThreadingHTTPServer(("127.0.0.1", port), Local)


def serve(
    tape,
    *,
    lang="en",
    snapshot=None,
    port=8765,
    open_browser=False,
    arena=None,
    arena_report=None,
    home="/",
):
    """Run on IPv4 loopback until interrupted. The first request loads the model."""
    with _server(
        tape, lang=lang, snapshot=snapshot, port=port, arena=arena, arena_report=arena_report
    ) as server:
        url = f"http://127.0.0.1:{server.server_port}{home}"
        print(f"wmtrace · {url}   (Ctrl+C to stop)", flush=True)
        if open_browser:
            import webbrowser

            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
