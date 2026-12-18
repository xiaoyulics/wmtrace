"""Portable studies and incremental execution on a trusted loopback registry."""

import base64
import gzip
from pathlib import Path

from .pulse_web import workspace
from .study import run_study, validate_plan, verify_study
from .time import _json

ROOT = Path(__file__).parent


def _page(compressed, lab=None, auth=None):
    config = dict(auth=auth, catalog=lab.catalog() if lab is not None else None)
    archive = ROOT / "atlas-view.html.gz"
    # Embedded derivative is only valid for this exact study.
    if archive.exists() and gzip.decompress(compressed) == gzip.decompress(
        (ROOT / "study.json.gz").read_bytes()
    ):
        config["atlas"] = base64.b64encode(archive.read_bytes()).decode()
    return (
        (ROOT / "study.html")
        .read_text("utf-8")
        .replace("__CONNECT__", "'self'" if auth else "'none'")
        .replace("__STYLE__", (ROOT / "study.css").read_text("utf-8"))
        .replace("__PULSE__", workspace())
        .replace("__SCRIPT__", (ROOT / "study.js").read_text("utf-8"))
        .replace("__BANK__", base64.b64encode(compressed).decode())
        .replace("__CONFIG__", _json(config).replace("<", r"\u003c"))
    )


def live_page(lab, auth):
    return _page((ROOT / "study.json.gz").read_bytes(), lab, auth)


def render_study(study):
    """Embed a validated study, its filters, curves and every contributing fork."""
    verify_study(study)
    return _page(gzip.compress(_json(study).encode(), compresslevel=4, mtime=0))


def run_request(lab, body):
    """One model × prompt × seed per call. No paths or Python code over HTTP."""
    if set(body) != {"action", "plan"}:
        raise ValueError("expected only a single study cell")
    p = validate_plan(body["plan"], lab)
    if (
        any(len(p[k]) != 1 for k in ("models", "prompts", "seeds"))
        or len(p["targets"]) > 8
        or len(p["positions"]) > 8
        or p["sampling"]["top_k"] > 64
        or len(p["prompts"][0]) > 2048
        or max(p["positions"]) + p["horizon"] > 384
        or p["horizon"] > 128
        or p["horizon"] * len(p["targets"]) * len(p["positions"]) > 1024
    ):
        raise ValueError("Use the Python CLI for larger study cells.")
    return run_study(lab, p)
