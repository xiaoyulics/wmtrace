"""One-step decoding interventions with a shared random field."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from wmtrace import Policy
from wmtrace.time import inspect_step, replay

BASE = Policy(bias=0.0, temperature=0.9, top_k=20, top_p=0.95)
POLICIES = {
    "warm": replace(BASE, temperature=1.5),
    "cool": replace(BASE, temperature=0.4),
    "nucleus": replace(BASE, top_p=0.6),
    "greedy": replace(BASE, top_k=1),
}
TRIALS = {"bakery": 106, "signal": 388}
SCHEMA = "elsewhen.sampling/1"
_SHA256 = "33047c013be47dd1c79f03bf635cd1bd361832a7875d7b2d5a94c2edbd3cb1b3"

_LABELS = {
    "warm": "Temperature 0.9 → 1.5",
    "cool": "Temperature 0.9 → 0.4",
    "nucleus": "Top-p 0.95 → 0.6",
    "greedy": "Top-k 20 → 1",
}
_STORIES = {
    "sampling-bakery-warm": (
        "A change of tense",
        "One hotter draw turns “rises” into “rose”. Eleven matching tokens later, "
        "pastries give way to roasting vegetables.",
    ),
    "sampling-signal-warm": (
        "A turn in the dark",
        "The astronomer turns instead of standing still. The two stories share just "
        "one more token at the same position.",
    ),
    "sampling-signal-nucleus": (
        "A comma names a scientist",
        "Narrowing the nucleus gives a comma the win over “stood”. The model supplies "
        "a name and moves the story indoors.",
    ),
    "sampling-signal-greedy": (
        "A different point of view",
        "Take the highest logit once. The astronomer’s fingers come into view, "
        "and the scene shifts to the controls.",
    ),
    "sampling-bakery-cool": (
        "The same sunrise",
        "A colder draw concentrates probability on “rises”. The winner holds and "
        "the entire continuation repeats.",
    ),
    "sampling-bakery-nucleus": (
        "A smaller shortlist",
        "Trim the tail of the bakery distribution. The winning token survives the cut "
        "and wins again under the same draws.",
    ),
    "sampling-bakery-greedy": (
        "The favorite wins",
        "The highest logit already won the original draw. Making that choice certain "
        "leaves all 24 tokens unchanged.",
    ),
    "sampling-signal-cool": (
        "The astronomer stays put",
        "Cooling the same draw that split the hotter stories preserves “stood”. "
        "Both paths continue word for word.",
    ),
}


def _records():
    data = gzip.decompress(Path(__file__).with_name("sampling.json.gz").read_bytes())
    if hashlib.sha256(data).hexdigest() != _SHA256:
        raise ValueError("Sampling Lab recording checksum mismatch")
    doc = json.loads(data)
    if doc["schema"] != SCHEMA or set(doc["records"]) != set(TRIALS):
        raise ValueError("unexpected Sampling Lab recording")
    return doc["records"]


def _pair(records, case_id):
    if case_id not in _STORIES:
        raise ValueError(f"unknown Sampling Lab case {case_id!r}")
    _, context, treatment = case_id.split("-")
    record = records[context]
    return dict(
        trial=record["trial"],
        at=record["at"],
        a=record["a"],
        b=record["branches"][treatment],
        noise_sha256=record["noise_sha256"],
    )


def provenance(case_id):
    """Return two full Time Machine tapes and post-fork field hashes.

    The tapes include the prefix. noise_sha256[0] corresponds to steps[at].
    trial indexes the Watermark Lab panel whose plain arm is shared.
    """
    return _pair(_records(), case_id)


def cases():
    """Return independent, JSON-ready views, starting at the intervened token."""
    records = _records()
    result = []
    for case_id, (title, description) in _STORIES.items():
        pair = _pair(records, case_id)
        at, parent = pair["at"], pair["a"]
        case = dict(
            id=case_id,
            lab="Sampling Lab",
            unit="token",
            title=title,
            description=description,
            model=parent["info"]["model"].split("/")[-1],
            seed=parent["seed"],
            prefix="".join(parent["labels"][str(s["id"])] for s in parent["steps"][:at]),
            intervention=_LABELS[case_id.rsplit("-", 1)[1]],
            at=at,
        )
        for arm in ("a", "b"):
            tape = pair[arm]
            ids = [s["id"] for s in tape["steps"][at:]]
            case[arm + "_ids"] = ids
            case[arm] = [tape["labels"][str(t)] for t in ids]
        result.append(case)
    return result


def _check_draws(record, regenerate):
    """Compare every shared token address, including across sibling branches."""
    parent = record["a"]
    tapes = [parent, *record["branches"].values()]
    for i in range(len(parent["steps"])):
        draws = {}
        noise = None
        if regenerate:
            from wmtrace.race import make_noise

            noise = make_noise(parent["info"]["vocab_size"], parent["seed"], i)
            digest = hashlib.sha256(noise.numpy().astype("<f8", copy=False).tobytes()).hexdigest()
            if i >= record["at"] and digest != record["noise_sha256"][i - record["at"]]:
                raise ValueError(f"full field digest mismatch at {i}")
        for tape in tapes:
            for token, _, _, gumbel in tape["steps"][i]["rows"]:
                if not 0 <= token < parent["info"]["vocab_size"]:
                    raise ValueError(f"out-of-vocabulary token at step {i}")
                expected = float(noise[token]) if regenerate else draws.setdefault(token, gumbel)
                if expected != gumbel:
                    raise ValueError(f"noise mismatch at step {i}, token {token}")


def _audit(context, record, check_noise):
    at, parent = record["at"], record["a"]
    steps = parent["steps"]
    if (
        record["trial"] != TRIALS[context]
        or at != 3
        or len(steps) != at + 24
        or len(record["noise_sha256"]) != 24
        or set(record["branches"]) != set(POLICIES)
        or any(s["policy"] != asdict(BASE) for s in steps)
    ):
        raise ValueError("unexpected baseline or experimental design")
    baseline = replay(parent)
    if baseline["forced"]:
        raise ValueError("forced baseline")
    expected = dict(parent=baseline["sha256"], at=at, once=True, force=None)
    probes = []
    for treatment, policy in POLICIES.items():
        branch = record["branches"][treatment]
        altered = branch["steps"]
        if (
            branch["fork"] != expected
            or any(
                branch[k] != parent[k] for k in ("prompt", "prompt_ids", "seed", "info", "sampler")
            )
            or len(altered) != len(steps)
            or altered[:at] != steps[:at]
            or altered[at]["rows"] != steps[at]["rows"]
            or any(
                s["policy"] != asdict(policy if i == at else BASE) for i, s in enumerate(altered)
            )
        ):
            raise ValueError("expected one policy change on an identical prefix")
        if replay(branch)["forced"]:
            raise ValueError("forced branch")
        offsets = [i - at for i, (a, b) in enumerate(zip(steps, altered)) if a["id"] != b["id"]]
        if 0 not in offsets and altered[at + 1 :] != steps[at + 1 :]:
            raise ValueError("unchanged choice must reproduce the same continuation")
        race = inspect_step(parent, at, policy)
        p, q = race["base"]["probs"], race["alternative"]["probs"]
        winner = altered[at]["id"]
        probes.append(
            dict(
                id=f"sampling-{context}-{treatment}",
                switch_probability=race["switch_probability"],
                support_size={"a": len(p), "b": len(q)},
                b_winner_probability={"a": p.get(winner, 0.0), "b": q[winner]},
                differing_offsets=offsets,
            )
        )
    _check_draws(record, check_noise)
    return probes


def verify(*, check_noise=False):
    """Replay every stored choice offline. Full-field regeneration requires PyTorch."""
    records = _records()
    probes = []
    decisions = 0
    for context, record in records.items():
        probes.extend(_audit(context, record, check_noise))
        decisions += len(record["a"]["steps"]) * (1 + len(record["branches"]))
    return dict(
        verified=True,
        cases=len(probes),
        decisions=decisions,
        noise_regenerated=check_noise,
        probes=probes,
    )
