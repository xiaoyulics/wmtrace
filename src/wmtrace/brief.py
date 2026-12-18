"""A small portable, replayable evidence brief with the exact queries used."""

from pathlib import Path
import hashlib
from .pulse_web import workspace
from .time import _json
from .witness import CLAIMS

ROOT = Path(__file__).parent


def _assemble(reader, query):
    calls = []
    examples = set()

    def ask(name, **kw):
        request = dict(id=len(calls) + 1, tool=name, arguments=dict(kw, study_id=reader.study_id))
        reply = reader.call(name, request["arguments"])
        calls.append(dict(request=request, result=reply))
        return reply

    point = ask("point", **query, limit=1)
    for row in point["contributors"]["items"]:
        examples.add(row["trial"])
        if "reference_trial" in row:
            examples.add(row["reference_trial"])
    for axis in ("prompt", "seed"):
        ask("influence", **query, cluster=axis, limit=20)
    for claim in CLAIMS:
        report = ask("witness", claim=claim, limit=3)
        for w in report["examples"]:
            examples.add(w["trial"])
            if "reference_trial" in w:
                examples.add(w["reference_trial"])
    try:
        law = reader.call("integrated", dict(query, limit=1))
        ask("integrated", **query, limit=1, paths_id=law["paths_id"])
    except ValueError as e:
        if not str(e).startswith("incomplete atlas coverage"):
            raise
    p = reader.plan
    trials = {str(i): reader.data["trials"][i] for i in sorted(examples)}
    manifest = dict(
        schema="wmtrace.brief/1",
        study_id=reader.study_id,
        query=query,
        calls=calls,
        source=p["source"],
        window=p["horizon"],
        trials=len(reader.data["trials"]),
        prompts=len(p["prompts"]),
        models=len(p["models"]),
        seeds=len(p["seeds"]),
        evidence_sha256={
            i: hashlib.sha256((_json(t) + "\n").encode()).hexdigest() for i, t in trials.items()
        },
    )
    raw = (_json(manifest) + "\n").encode()
    page = (
        (ROOT / "brief.html")
        .read_text(encoding="utf-8")
        .replace("__STYLE__", (ROOT / "brief.css").read_text(encoding="utf-8"))
        .replace("__SCRIPT__", (ROOT / "brief.js").read_text(encoding="utf-8"))
        .replace("__PULSE__", workspace())
        .replace("__MANIFEST__", _json(raw.decode()).replace("<", r"\u003c"))
        .replace(
            "__PACKET__", _json(dict(manifest=manifest, trials=trials)).replace("<", r"\u003c")
        )
    )
    return manifest, raw, page.encode()


def build(reader, query):
    manifest, raw, page = _assemble(reader, query)
    stem = "brief-" + hashlib.sha256(raw).hexdigest()[:16]
    report = reader._store(stem + ".json", raw)
    html = reader._store(stem + ".html", page)
    return dict(
        report=report,
        html=html,
        queries=len(manifest["calls"]),
        selected_trials=len(manifest["evidence_sha256"]),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )


def verify_brief(manifest, *, study=None, bank=None, html=None):
    """Rebuild the fixed, read-only analysis. Never dispatch requests from the manifest."""
    import json
    from .agent import StudyReader

    supplied = json.loads(Path(manifest).read_bytes())
    if not isinstance(supplied, dict) or supplied.get("schema") != "wmtrace.brief/1":
        raise ValueError("expected a wmtrace.brief/1 manifest")
    query = supplied.get("query")
    if not isinstance(query, dict) or not {"target", "lag"} <= set(query) <= {
        "target",
        "lag",
        "reference",
    }:
        raise ValueError("invalid brief query")
    reader = StudyReader(study, bank_path=bank)
    reader._activate()
    if reader.study_id != supplied.get("study_id"):
        raise ValueError("recording digest mismatch")
    expected, raw, page = _assemble(reader, query)
    if _json(supplied) != _json(expected):
        raise ValueError("brief mismatch. Check recorded claims, paths and trial fingerprints")
    if html is not None and Path(html).read_bytes() != page:
        raise ValueError("rendered brief differs from this build")
    return dict(
        verified=True,
        study_id=reader.study_id,
        queries=len(expected["calls"]),
        selected_trials=len(expected["evidence_sha256"]),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        html_verified=html is not None,
    )
