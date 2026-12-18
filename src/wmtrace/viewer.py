"""Self-contained offline viewer. No resources or uploads at runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .core import Trace
from .demo import bank


def render_html(trace: Optional[Trace] = None, *, lang="en", insert=19) -> str:
    """Render a custom trace, or the splice lab and key audit if omitted."""
    if lang not in ("en", "zh"):
        raise ValueError("choose en or zh")
    if type(insert) is not int or not 0 <= insert <= 128:
        raise ValueError("choose an insert length in 0..128")
    root = Path(__file__).parent
    payload = {"lang": lang, "insert": insert}
    if trace is None:
        payload.update(bank=bank(), panel=json.loads((root / "panel.json").read_text("utf-8")))
    else:
        payload["trace"] = trace.to_dict()
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    template = (root / "viewer.html").read_text("utf-8")
    js = (root / "viewer.js").read_text("utf-8")
    return template.replace("__SCRIPT__", js).replace(
        "__PAYLOAD__", encoded.replace("<", r"\u003c")
    )
