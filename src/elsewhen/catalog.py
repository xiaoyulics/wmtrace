"""Common replay views and provenance checks for the bundled experiments."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from wmtrace import verify_pulse

from . import sampling
from .core import routing_example, routing_step, verify_pair

SCHEMA = "elsewhen.case/1"
MAX_BYTES = 8 * 1024 * 1024
TRIALS = {"bakery": 106, "signal": 388}


def _json(obj):
    return json.dumps(
        obj, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def _digest(obj):
    return hashlib.sha256(_json(obj).encode()).hexdigest()


def validate_case(case):
    """Check a display record. An imported view does not certify its provenance."""
    if type(case) is not dict or case.get("schema") != SCHEMA:
        raise ValueError("expected an elsewhen.case/1 record")
    required = (
        "id",
        "lab",
        "title",
        "description",
        "model",
        "seed",
        "prefix",
        "intervention",
        "at",
        "a",
        "b",
        "a_ids",
        "b_ids",
        "unit",
    )
    if set(case) - set(required) - {"schema", "trial", "lag", "state_differs"} or not set(
        required
    ) <= set(case):
        raise ValueError("unexpected or missing case fields")
    for key in ("id", "lab", "title", "description", "model", "prefix", "intervention", "unit"):
        if type(case[key]) is not str or (not case[key] and key != "prefix"):
            raise ValueError(f"invalid {key}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", case["id"]):
        raise ValueError("use a lowercase slug for the case id")
    for key in ("seed", "at", "trial", "lag"):
        if key in case and (type(case[key]) is not int or not 0 <= case[key] < 2**53):
            raise ValueError(f"invalid {key}")
    for key in ("a", "b", "a_ids", "b_ids"):
        if type(case[key]) is not list or not 1 <= len(case[key]) <= 4096:
            raise ValueError("expected 1 to 4096 positions per arm")
    if any(len(case[k]) != len(case[k + "_ids"]) for k in ("a", "b")):
        raise ValueError("IDs and labels must agree in length on each arm")
    if case.get("lag", 0) >= max(len(case["a"]), len(case["b"])):
        raise ValueError("lag outside the recorded window")
    if "state_differs" in case:
        flags = case["state_differs"]
        if (
            type(flags) is not list
            or len(flags) != min(len(case["a"]), len(case["b"]))
            or any(type(v) is not bool for v in flags)
        ):
            raise ValueError("expected one state comparison flag per paired step")
    labels = {}
    for arm in ("a", "b"):
        for label, key in zip(case[arm], case[arm + "_ids"]):
            if type(label) is not str or not (
                type(key) is str or (type(key) is int and abs(key) < 2**53)
            ):
                raise ValueError("expected string labels and string or safe integer IDs")
            if labels.setdefault(key, label) != label:
                raise ValueError("inconsistent label for an ID")
    if len(_json(case)) > MAX_BYTES:
        raise ValueError("case exceeds 8 MiB")
    return case


@lru_cache(maxsize=1)
def _pulses():
    with gzip.open(Path(__file__).with_name("pulses.json.gz"), "rt", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _trials():
    from wmtrace import load_study

    return load_study()["trials"]


def _trial(key):
    if key in TRIALS:
        return TRIALS[key]
    if isinstance(key, str) and re.fullmatch(r"trial-(0|[1-9][0-9]{0,2})", key):
        i = int(key[6:])
        if i < len(_trials()):
            return i
    return None


def _watermark(key):
    i = _trial(key)
    p = _pulses()[key] if key in TRIALS else _trials()[i]
    names = {"kgw": "KGW", "gamma": "Gamma", "unigram": "Unigram", "adaptive": "Adaptive"}
    target = names[p["target"]]
    title, description = {
        "bakery": (
            "The bakery at sunrise",
            "Eleven tokens agree after the first split. At +12, the words diverge again.",
        ),
        "signal": (
            "A signal in the dark",
            "A single KGW step changes the astronomer’s first move.",
        ),
    }.get(key, (f"Trial {i} · {target}", p["prompt"]))
    view = dict(
        schema=SCHEMA,
        id=key,
        trial=i,
        lab="Watermark Lab",
        unit="token",
        title=title,
        description=description,
        model=p["info"]["model"].split("/")[-1],
        seed=p["seed"],
        prefix=p["prefix_text"],
        intervention=target + " for one token",
        at=p["at"],
    )
    for arm in ("a", "b"):
        ids = [s[arm]["id"] for s in p["steps"] if s[arm] is not None]
        view[arm + "_ids"] = ids
        view[arm] = [p["labels"][str(i)] for i in ids]
    return view


def case_from_pair(
    pair,
    *,
    id="custom",
    title="A paired run",
    lab="Agent Lab",
    model="Custom simulation",
    unit="step",
    description="A controlled intervention.",
):
    """Turn Core observations into a view. Preserve typed equality via canonical JSON IDs."""
    p = pair.to_dict()
    at = p["at"]

    def label(x):
        return x if isinstance(x, str) else _json(x)

    view = dict(
        schema=SCHEMA,
        id=id,
        title=title,
        model=model,
        unit=unit,
        lab=lab,
        description=description,
        seed=p["seed"],
        at=at,
        prefix=" ".join(label(x) for x in pair.a[:at]),
        intervention=label(p["intervention"]) + f" × {p['duration']}",
    )
    view["state_differs"] = [v["state_a_sha256"] != v["state_b_sha256"] for v in p["steps"][at:]]
    for k, data in (("a", pair.a), ("b", pair.b)):
        view[k] = [" " + label(x) for x in data[at:]]
        view[k + "_ids"] = [_json(x) for x in data[at:]]
    return validate_case(view)


@lru_cache(maxsize=1)
def _simulations():
    from .pilots import examples

    route = dict(
        id="route",
        lab="Agent Lab",
        title="The courier’s detour",
        model="Grid policy · simulation",
        unit="action",
        description="Five matching moves hide a different position on the grid.",
        pair=routing_example().fork(2, "detour"),
        step=routing_step,
    )
    return {item["id"]: item for item in [route] + examples()}


@lru_cache(maxsize=1)
def _index():
    views = [_watermark(key) for key in TRIALS]
    views += [dict(c, schema=SCHEMA, lab="Sampling Lab", unit="token") for c in sampling.cases()]
    for sim in _simulations().values():
        fields = {k: v for k, v in sim.items() if k not in ("pair", "step")}
        views.append(case_from_pair(sim["pair"], **fields))
    index = {v["id"]: validate_case(v) for v in views}
    if len(index) != len(views):
        raise ValueError("duplicate case IDs")
    return index


def cases(*, panel=False):
    if not panel:
        return deepcopy(list(_index().values()))
    order = [106] + [i for i in range(len(_trials())) if i != 106]
    return [_watermark(f"trial-{i}") for i in order] + [v for v in cases() if v["id"] not in TRIALS]


def load_case(case_id):
    if _trial(case_id) is not None:
        return validate_case(_watermark(case_id))
    if case_id not in _index():
        raise ValueError(f"unknown case {str(case_id)[:80]!r}")
    return deepcopy(_index()[case_id])


def evidence(case_id):
    """Get the underlying pulse, paired model tapes, or Core record."""
    load_case(case_id)
    if case_id in TRIALS:
        return deepcopy(_pulses()[case_id])
    if _trial(case_id) is not None:
        return deepcopy(_trials()[_trial(case_id)])
    if case_id in _simulations():
        return _simulations()[case_id]["pair"].to_dict()
    return deepcopy(sampling.provenance(case_id))


def _diff(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def summary(case):
    validate_case(case)
    changes = _diff(case["a_ids"], case["b_ids"])
    reappeared = next((i for j, i in zip(changes, changes[1:]) if i > j + 1), None)
    return dict(
        id=case["id"],
        lab=case["lab"],
        model=case["model"],
        unit=case["unit"],
        title=case["title"],
        intervention=case["intervention"],
        seed=case["seed"],
        at=case["at"],
        paired=min(len(case["a"]), len(case["b"])),
        unpaired=abs(len(case["a"]) - len(case["b"])),
        changed=len(changes),
        changed_lags=changes,
        first_reappearance=reappeared,
        view_sha256=_digest({k: v for k, v in case.items() if k != "lag"}),
    )


def inspect_case(case_id, lag=0):
    view = load_case(case_id)
    window = max(len(view["a"]), len(view["b"]))
    if type(lag) is not int or not 0 <= lag < window:
        raise ValueError(f"lag must be an integer from 0 to {window - 1}")
    paired = lag < min(len(view["a"]), len(view["b"]))
    out = dict(
        summary(view),
        lag=lag,
        index=view["at"] + lag,
        different=(view["a_ids"][lag] != view["b_ids"][lag]) if paired else None,
        fragment=f"#case={case_id}&lag={lag}",
    )
    if "trial" in view:
        out["trial"] = view["trial"]
    for side in ("a", "b"):
        out[side] = (
            dict(id=view[side + "_ids"][lag], label=view[side][lag])
            if lag < len(view[side])
            else None
        )
    if case_id in _simulations():
        step = evidence(case_id)["steps"][out["index"]]
        out["state_differs_after_step"] = step["state_a_sha256"] != step["state_b_sha256"]
        out["exposed"] = step["exposed"]
    return out


def _context(case_id):
    """Identify a matched experiment by its actual inputs, not a human label or seed alone."""
    d = evidence(case_id)
    if _trial(case_id) is not None:
        info, ids, prefix, seed = d["info"], d["prompt_ids"], d["prefix_ids"], d["seed"]
    elif case_id in _simulations():
        raise ValueError("cross-case matching currently supports language model cases only")
    else:
        tape = d["a"]
        info, ids, seed = tape["info"], tape["prompt_ids"], tape["seed"]
        prefix = [s["id"] for s in tape["steps"][: d["at"]]]
    return dict(
        model=info,
        prompt_ids=ids,
        prefix_ids=prefix,
        at=d["at"],
        seed=seed,
        noise_sha256=d["noise_sha256"],
    )


def compare(left, right):
    """Compare two interventions only on the same recorded input, draws and baseline."""
    x, y = load_case(left), load_case(right)
    ctx = _context(left)
    if ctx != _context(right) or x["a_ids"] != y["a_ids"]:
        raise ValueError("cases need matching model, prompt, prefix, seed, noise and baseline IDs")
    between = _diff(x["b_ids"], y["b_ids"])
    return dict(
        left=summary(x),
        right=summary(y),
        context_sha256=_digest(ctx),
        matched_baseline=True,
        paired=min(len(x["b_ids"]), len(y["b_ids"])),
        unpaired=abs(len(x["b_ids"]) - len(y["b_ids"])),
        different_lags=between,
        identical_observed_ids=x["b_ids"] == y["b_ids"],
    )


def verify(*, full=False, check_noise=False):
    """Replay offline evidence. Optionally check the two excerpts against the full study."""
    results = {}
    for key, p in _pulses().items():
        verify_pulse(p, check_noise=check_noise)
        results[key] = _digest(p)
    if full:
        for key, i in TRIALS.items():
            if _trials()[i] != _pulses()[key]:
                raise ValueError(f"study mismatch at trial {i}")
    sampling_report = sampling.verify(check_noise=check_noise)
    simulations = {
        k: verify_pair(x["pair"].to_dict(), x["step"]) for k, x in _simulations().items()
    }
    for case in cases():
        if case["lab"] == "Sampling Lab":
            compare(case["id"].split("-")[1], case["id"])
    witness = compare("bakery", "sampling-bakery-warm")
    if not witness["identical_observed_ids"]:
        raise ValueError("the bakery witness has changed")
    return dict(
        verified=True,
        cases=len(_index()),
        watermark=results,
        full_study=full,
        case_noise_regenerated=check_noise,
        sampling=sampling_report,
        simulations=simulations,
        bakery=witness,
    )


def render(views=None, *, panel=False):
    """Render an offline Observatory. Escape all data before embedding in an HTML script."""
    local = views is not None
    if local and panel:
        raise ValueError("choose either a custom view or the study panel")
    if views is None:
        views = cases(panel=panel)
    elif isinstance(views, dict):
        views = [views]
    else:
        views = list(views)
    for view in views:
        validate_case(view)
    if not views or len({v["id"] for v in views}) != len(views):
        raise ValueError("supply one or more cases with unique IDs")
    payload = _json(views).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = Path(__file__).with_name("observatory.html").read_text(encoding="utf-8")
    if template.count("__ELSEWHEN_CASES__") != 1:
        raise ValueError("invalid Observatory template")
    return template.replace("__ELSEWHEN_LOCAL__", _json(local)).replace(
        "__ELSEWHEN_CASES__", payload
    )


def find_twins(case_id, through=None):
    """Find matched interventions observationally identical through a specified inclusive lag."""
    view = load_case(case_id)
    full = through is None
    if full:
        through = len(view["b"]) - 1
    if type(through) is not int or not 0 <= through < len(view["b"]):
        raise ValueError("lag outside the intervention arm")
    parameters = _context(case_id)
    matches, candidates = [], 0
    pool = [v for v in _index().values() if v["lab"] == "Sampling Lab"]
    # Small gallery by default. For trial-N, search the full panel for its matched block.
    if case_id.startswith("trial-"):
        pool += [
            _watermark(f"trial-{i}")
            for i, p in enumerate(_trials())
            if p["seed"] == view["seed"]
            and p["prompt_ids"] == parameters["prompt_ids"]
            and p["info"] == parameters["model"]
        ]
    else:
        pool += [_watermark(k) for k in TRIALS]
    for other in pool:
        key = other["id"]
        if key == case_id or other["a_ids"] != view["a_ids"] or _context(key) != parameters:
            continue
        report = compare(case_id, key)
        diff = report["different_lags"]
        candidates += 1
        if report["identical_observed_ids"] or (
            not full and through < report["paired"] and (not diff or diff[0] > through)
        ):
            matches.append(
                dict(
                    id=key,
                    intervention=other["intervention"],
                    first_difference=diff[0] if diff else None,
                    unpaired=report["unpaired"],
                )
            )
    return dict(id=case_id, through=through, candidates=candidates, matches=matches)
