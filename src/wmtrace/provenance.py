"""Replay public Katana trajectories, derived controls and ZK-Bind statements."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

from . import dispute, dual, trajmark, zkbind
from .controls import controls
from .fixture import ARMS, TASKS, READ_KEY, trace_key

HERE = Path(__file__).parent
SCHEMA = "wmtrace.provenance/1"
DEMO = "https://xiaoyulics.com/wmtrace/provenance.html"
PINS = {
    "Qwen2.5-0.5B": (
        "68aaa8b5ee03ade00767974d819aba5ba6316d9281eb8f6943b8335d4c3313b3",
        "20810744273858785397229379823393074903084343473279226668866899645203322790131",
    ),
    "Qwen3-1.7B-Base": (
        "f0217f7231f183a9c8e197a35ec5b0f0482b8fbbc22fd45f4d47cb83c258486a",
        "18741623433116904942656016112588239388548107471540496108868127998804621258140",
    ),
}
VK_SHA256 = "6fb029f19524877d218346b7bbe181510dd63e29ddf5c7ecb8414bd3e13802b9"
BUNDLE = (
    "n",
    "bytes",
    "vk_sha256",
    "verified",
    "proof",
    "commitment",
    "digest",
    "threshold",
    "verdict",
)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _replacement(run):
    # An observed-log intervention. No new action is actually executed.
    changes = {}
    count = 0
    for i, eligible in enumerate(run["effective"]):
        if eligible:
            count += 1
            if count % 3 == 0:
                changes[i] = next(a for a in run["weights"][i] if a != run["groups"][i]["action"])
    return dual.rewrite(run, changes)


def _channels(trace):
    runs = trace["runs"]
    _require(set(runs) == set(ARMS), "missing TRACE condition")
    detector = trace_key()
    cases = {a: detector.detect(runs[a]) for a in ARMS}
    cases["wrong"] = trace_key(wrong=True).detect(runs["dual"])
    cases["delete"] = detector.detect(
        dual.delete(r, 0.25, 431 + i) for i, r in enumerate(runs["dual"])
    )
    cases["rewrite"] = detector.detect(_replacement(r) for r in runs["dual"])
    trace["cases"] = cases
    trace["controls"] = controls(runs["plain"])


def _integrity(traj, plain):
    clean, edited = [], []
    for run in traj["runs"]:
        events = run["events"]
        site = next(i for i, e in enumerate(events) if e["class"] == "GENERATE_FIX")
        changed = [e.copy() for e in events]
        status_only = [e.copy() for e in events]
        changed[site]["target"] = "return x + 999"
        status_only[site]["status"] = "failed" if events[site]["status"] == "success" else "success"
        clean.append(events)
        edited.append(changed)
        run.update(
            clean=trajmark.verify(events, READ_KEY),
            edited=trajmark.verify(changed, READ_KEY),
            edit_index=site,
            status_only=trajmark.verify(status_only, READ_KEY),
            paired=trajmark.compare(events, changed, READ_KEY),
        )
    owner = trajmark.attribute(clean, READ_KEY)
    traj["cases"] = dict(
        clean=owner,
        status_only=owner,
        edited=trajmark.attribute(edited, READ_KEY),
        wrong=trajmark.attribute(clean, READ_KEY + b"/wrong"),
        plain=trajmark.attribute([r["events"] for r in plain], READ_KEY, integrity=False),
    )


def bundle(row):
    return {k: row[k] for k in BUNDLE}


def _statements(data, commitment, binary):
    _require(len(data["zk"]) == 8, "incomplete proof set")
    for i, row in enumerate(data["zk"]):
        ids = row["tokens"]
        _require(
            row["arm"] == ("plain", "marked")[i % 2]
            and row["prompt"] == data["zk"][i // 2 * 2]["prompt"],
            "unpaired prompts",
        )
        _require(
            row["commitment"] == commitment
            and row["vk_sha256"] == VK_SHA256
            and len(zkbind.windows(ids)) == row["n"] == 64
            and str(zkbind.document_hash(ids)) == row["digest"]
            and zkbind.threshold(64) == row["threshold"]
            and row["verdict"] in (0, 1),
            "public statement mismatch",
        )
        if binary:
            _require(
                dispute.verify(ids, bundle(row), commitment, HERE, binary=binary),
                "Groth16 verification failed",
            )
            flipped = dict(bundle(row), verdict=1 - row["verdict"])
            _require(
                not dispute.verify(ids, flipped, commitment, HERE, binary=binary),
                "inverted verdict verified",
            )


def replay(data, commitment, binary=None):
    """Re-execute tool calls from frozen weights, without model inference."""
    runs = data["trace"]["runs"]
    from .paired_agents import paired_agents

    data["paired"] = paired_agents(data)
    _channels(data["trace"])
    _integrity(data["traj"], runs["plain"])
    _statements(data, commitment, binary)
    return data


def load_provenance(*, binary=None):
    """Verify package digests. Pass a trusted wmprove path to also run the pairing checks."""
    _require(
        PINS and hashlib.sha256((HERE / "64.vk").read_bytes()).hexdigest() == VK_SHA256,
        "unexpected verification key",
    )
    models = []
    for model, (digest, commitment) in PINS.items():
        raw = (HERE / f"{model}.public.gz").read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == digest, "unexpected recording")
        data = json.loads(gzip.decompress(raw))
        _require(data["model"] == model, "wrong model")
        models.append(replay(data, commitment, binary))
    return dict(schema=SCHEMA, models=models, proof_check="local" if binary else "recorded")


def render_provenance(report, *, verifier=None):
    raw = json.dumps(report, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "provenance.html").read_text(encoding="utf-8")
    _require(template.count("__PROVENANCE_JSON__") == 1, "invalid provenance page")
    if verifier:
        anchors = dict(
            vk=base64.b64encode((HERE / "64.vk").read_bytes()).decode(),
            pinned_vk_sha256=VK_SHA256,
            commitments={k: v[1] for k, v in PINS.items()},
        )
        script = Path(verifier).read_text(encoding="utf-8")
        _require("</script" not in script.lower(), "unsafe browser runtime")
        template = template.replace(
            "<!-- offline verifier -->",
            "<script>" + script + "\nwindow.wmtraceAnchors=" + json.dumps(anchors) + ";</script>",
        )
    return template.replace("__PROVENANCE_JSON__", raw)


def summary(report):
    result = []
    for m in report["models"]:
        channels = {
            k: dict(
                selection_n=c["selection"]["n"],
                selection_p=c["selection"]["p"],
                tally_n=c["tally"]["n"],
                tally_p=c["tally"]["p"],
                p=c["p"],
            )
            for k, c in m["trace"]["cases"].items()
        }
        owners = {
            k: {field: c[field] for field in ("decision", "owner", "claim_z", "retained", "rank")}
            for k, c in m["traj"]["cases"].items()
        }
        integrity = {
            k: sum(t[k]["decision"] == "ALARM" for t in m["traj"]["runs"])
            for k in ("clean", "edited", "status_only")
        }
        positives = {
            a: sum(row["verdict"] for row in m["zk"] if row["arm"] == a)
            for a in ("marked", "plain")
        }
        result.append(
            dict(
                model=m["model"],
                gpu=m["gpu"],
                jobs=[m["job"], m["proof_job"]],
                tasks=len(TASKS),
                trace=channels,
                controls={k: v for k, v in m["trace"]["controls"].items() if k != "rows"},
                ownership=owners,
                alarms=integrity,
                paired={k: v for k, v in m["paired"].items() if k != "cases"},
                proof_count=len(m["zk"]),
                positives=positives,
                constraints=m["constraints"],
                commitment=PINS[m["model"]][1],
            )
        )
    return dict(
        schema=SCHEMA, models=result, proof_check=report["proof_check"], vk_sha256=VK_SHA256
    )
