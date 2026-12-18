"""Shared intervention workspace for the debugger, Arena and portable reports."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

from .time import DEMO_KEY, _json, fingerprint

ROOT = Path(__file__).parent
# Only bind the demo banks to these exact public recordings.
DEMO_ARENA = "2a0cdeb3290ae366cedb9f61d4a5c48216da24252dae92d8bd3944f8159dd1e9"
DEMO_TIME = "fc2ade3904655fc01fb7b0ec56383c40c599cd716e3e34acae31616ca5c76ff4"


def _data(value):
    return _json(value).replace("<", r"\u003c")


def _banks(parent, lab):
    if parent is None or (lab is not None and lab._key != DEMO_KEY):
        return {}
    if parent["schema"] == "wmtrace.time/1":
        if fingerprint(parent) != DEMO_TIME:
            return {}
        names = ["smol-135m-kgw"]
    elif hashlib.sha256(_json(parent).encode()).hexdigest() == DEMO_ARENA:
        names = ["smol-135m-kgw", "smol-360m-kgw", "smol-135m-plain", "smol-360m-plain"]
    else:
        return {}
    return {
        name: base64.b64encode(path.read_bytes()).decode()
        for name in names
        if (path := ROOT / (name + ".json.gz")).exists()
    }


def workspace(parent=None, arena=None, recording=None, *, lag=0):
    catalog = arena.catalog() if arena else None
    data = dict(catalog=catalog, banks=_banks(parent, arena), recording=recording)
    if lag:
        data["lag"] = lag
    return (
        '<template id="pulse-template"><style>'
        + (ROOT / "pulse.css").read_text("utf-8")
        + "</style>"
        + (ROOT / "pulse.html").read_text("utf-8")
        + '</template><script id="pulse-data" type="application/json">'
        + _data(data)
        + '</script><script id="pulse-script">'
        + (ROOT / "pulse.js").read_text("utf-8")
        + "</script>"
    )


def render_pulse(report, *, lag=0):
    """Return one independent, network-disabled paired replay."""
    from .pulse import verify_pulse

    verify_pulse(report)
    if type(lag) is not int or not 0 <= lag < len(report["steps"]):
        raise ValueError("lag outside recording")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        "connect-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'none'\">"
        "<title>One-step fork · wmtrace</title></head><body>"
        + workspace(recording=report, lag=lag)
        + "</body></html>"
    )


def run_request(arena, parent, data):
    """Use only a server-held parent, a registered model and registered processors."""
    keys = {"parent", "action", "model", "source", "target", "at", "horizon"}
    if set(data) != keys or any(
        not isinstance(data[x], str) for x in ("model", "source", "target")
    ):
        raise ValueError("expected a registered model, source and target")
    if parent is None:
        raise ValueError("This run has expired. Reopen the recording with wmtrace arena --live.")
    at, horizon = data["at"], data["horizon"]
    if (
        type(at) is not int
        or type(horizon) is not int
        or not 1 <= horizon <= 128
        or not 0 <= at < 2048
    ):
        raise ValueError("Choose a recorded token and a window of 1–128 tokens.")
    return arena.intervene(parent, **{k: data[k] for k in keys - {"action", "parent"}})
