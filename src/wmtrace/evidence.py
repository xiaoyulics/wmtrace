"""Finite watermark channels for the Qwen panel. All information quantities are nats."""

from __future__ import annotations

import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path

from . import qwen
from .detection import _law
from .forensics import information_profile
from .frontier import solve_frontier
from .race import race

# SHA-256 of the uncompressed capture, not the gzip envelope.
KEY_SCORES = {
    "Qwen2.5-0.5B": (
        "keys-05b.json.gz",
        "c2bc0ef2e49b35922d483d4c9f1b9ea52ea10e658d04f424950c2434d28c61c1",
    ),
    "Qwen3-1.7B-Base": (
        "keys-17b.json.gz",
        "caf604568fead6f56ec7e5095ff0dbc855fc436d9c93b20a0771a80aeb6926d6",
    ),
}
SOURCES = {
    "profile": "https://arxiv.org/abs/2607.13003",
    "frontier": "https://arxiv.org/abs/2612.22262",
    "selection": "https://arxiv.org/abs/2607.08400",
}
ALPHA = 0.01


def selection_race(probabilities, uniforms):
    """Adapt TRACE §4.1 equations (3)–(4) to one finite choice set.

    The operator supplies a fresh independent uniform per eligible ID. Applying
    this function to old ordinary sampler draws does not establish a watermark.
    The returned null tail is valid when an observed choice is independent of
    the evaluator's uniforms under the null. Repeated testing needs calibration.
    """
    law = _law(probabilities)
    if (
        type(uniforms) is not dict
        or set(uniforms) != law.keys()
        or any(
            type(i) is not int or type(u) not in (float, int) or not 0 < u < 1
            for i, u in uniforms.items()
        )
    ):
        raise ValueError("provide one open-unit uniform per positive token ID")

    def rank(i):
        # Comparing log clocks avoids overflow when the probability is tiny.
        x = law[i]
        return math.log(-math.log(uniforms[i])) - (
            math.log(x.numerator) - math.log(x.denominator)
        ), i

    winner = min(law, key=rank)
    u = uniforms[winner]
    return {"winner": winner, "score": -math.log1p(-u), "null_tail": 1 - u}


def _power(probabilities, alpha):
    if alpha == 1:
        return 1.0
    log_cutoff = math.log1p(-alpha)
    # Conditional on winner i, U_i has CDF u ** (1/p_i). Reject above 1-alpha.
    return math.fsum(-p * math.expm1(log_cutoff / p) for p in probabilities if p)


def selection_power(probabilities, *, alpha=ALPHA):
    """Power of the TRACE selection score for ONE ideal exponential race.

    Each candidate gets an independent continuous uniform. Under the null, the
    observed choice is independent of those uniforms. Under the alternative, it
    wins the keyed race. There is no second channel or trajectory test here.
    """
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    p = _law(probabilities)
    return _power([float(x) for x in p.values()], alpha)


def _policy_summary(p, q):
    entropy = -math.fsum(x * math.log(x) for x in q if x)
    kl = math.fsum(x * math.log(x / y) for x, y in zip(q, p) if x)
    return dict(entropy=entropy, kl=max(0, kl), selection_power=_power(q, ALPHA))


def _frontier(contexts, budget):
    solution = solve_frontier(contexts, budget)
    policies = [_policy_summary(c["p"], q) for c, q in zip(contexts, solution["policies"])]
    return dict(
        budget=budget,
        entropy=solution["entropy"],
        kl=solution["kl"],
        theta=solution["theta"],
        saturation_kl=solution["saturation_kl"],
        status=solution["status"],
        selection_power=math.fsum(p["selection_power"] for p in policies) / len(policies),
        policies=policies,
    )


def _scores_to_law(rows):
    return race(([i, y, 0, 0.0] for i, _, y in rows), qwen.BASE)["probs"]


@lru_cache(maxsize=2)
def _capture(model):
    filename, digest = KEY_SCORES[model]
    with gzip.open(Path(__file__).with_name(filename), "rb") as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("key score checksum mismatch")
    obj = json.loads(raw)
    if not (
        obj["schema"] == "wmtrace.key-scores/1"
        and obj["model"] == model
        and obj["panel_sha256"] == qwen.PANELS[model][1]
        and obj["revision"] == qwen.PANELS[model][2]
        and len(obj["keys"]) == len(set(obj["keys"])) == 16
        and obj["keys"][0] == qwen.DEMO_KEY
        and len(obj["prompts"]) == 24
        and len(obj["blocked_ids"]) == qwen.PANELS[model][3]
        and set(obj["processors"]) == {"plain", *qwen.ARMS}
    ):
        raise ValueError("key registry and Qwen capture do not match")
    blocked = set(obj["blocked_ids"])
    for prompt in obj["prompts"]:
        if set(prompt) != {"plain", *qwen.ARMS}:
            raise ValueError("unexpected set of key score methods")
        raw_scores = {}
        for arm, rows in prompt.items():
            if len(rows) != (1 if arm == "plain" else 16):
                raise ValueError("incomplete key registry")
            for support in rows:
                if not (1 <= len(support) <= qwen.BASE.top_k):
                    raise ValueError("unexpected key score count")
                for token, raw_score, score in support:
                    if (
                        not 0 <= token < 151936
                        or token in blocked
                        or not math.isfinite(raw_score)
                        or not math.isfinite(score)
                        or raw_scores.setdefault(token, raw_score) != raw_score
                    ):
                        raise ValueError("inconsistent key candidates")
    return obj


def _key_laws(model, prompt_index, methods, supports):
    obj = _capture(model)
    prompt = obj["prompts"][prompt_index]
    if any(prompt[k][0] != supports[k] for k in ("plain", *methods)):
        raise ValueError("public slot 0 does not reproduce the reference scores")
    return {k: [_scores_to_law(r) for r in prompt[k]] for k in methods}


def _registry(laws, plain, observations):
    item = information_profile(laws, plain=plain, alpha=ALPHA, include_observations=True)
    # The panel page needs only columns for tokens observed in an actual recording.
    table = item["observations"]
    item["observations"] = {str(i): table[str(i)] for i in sorted(observations)}
    return item


def _trial(paths, names, labels, horizon):
    plain = paths["plain"]
    trial = {"plain": [plain[0], labels[str(plain[0])]]}
    for k in names:
        alt = paths[k]
        mask = "".join("1" if x != y else "0" for x, y in zip(plain, alt)).ljust(horizon, "-")
        trial[k] = [alt[0], labels[str(alt[0])], mask]
    return trial


def _contexts(inputs):
    return [
        {"p": [p for p in _scores_to_law(inputs[i][1]["plain"]).values() if p]}
        for i in range(len(inputs))
    ]


def study():
    """Recompute the channel summaries and compact trial table for offline export."""
    models, prompts, seeds, horizon, names, _ = qwen._load(None)
    data = dict(
        schema="wmtrace.evidence/1",
        panel_id=qwen.panel_digest(m["digest"].hexdigest() for m in models),
        methods={k: qwen.ARMS[k] for k in names},
        sources=SOURCES.copy(),
        models=[],
        alpha=ALPHA,
        units="nats",
    )
    for model in models:
        name = model["meta"]["model"]
        contexts = _contexts(model["inputs"])
        record = dict(
            model=name, prompts=[], frontier=[_frontier(contexts, i / 100) for i in range(51)]
        )
        data["models"].append(record)
        record["key_sha256"] = KEY_SCORES[name][1]
        for i, prompt in enumerate(prompts):
            supports = model["inputs"][i][1]
            laws = {k: _scores_to_law(rows) for k, rows in supports.items()}
            trials = [_trial(model["cells"][i, s], names, model["labels"], horizon) for s in seeds]
            observed = {k: {t[k][0] for t in trials} for k in names}
            methods = _registry(
                [laws[k] for k in names], laws["plain"], set.union(*observed.values())
            )
            keys = {
                k: _registry(channel, laws["plain"], observed[k])
                for k, channel in _key_laws(name, i, names, supports).items()
            }
            record["prompts"].append(
                dict(
                    prompt=prompt,
                    methods=methods,
                    keys=keys,
                    trials=trials,
                )
            )
    return data


def query(reader, args):
    """A case is an example observation. The true generating label stays hidden in the likelihood."""
    case_id, mode = args["id"], args.get("mode", "methods")
    event = qwen.evidence(case_id, reader.paths, expected_panel=reader.panel_id)
    row, arm = event["record"], event["arm"]
    name, i = row["model"], row["prompt_index"]
    common = dict(
        id=case_id,
        mode=mode,
        model=name,
        prompt_index=i,
        units="nats",
        alpha=ALPHA,
        fragment=f"#case={case_id}&mode={mode}",
        sources=SOURCES.copy(),
    )
    if "key_sha256" in args and mode != "keys":
        raise ValueError("key_sha256 only applies to keys mode")
    if mode == "frontier":
        budget = args.get("budget", 0.15)
        grids = qwen._load(reader.paths)[0]
        if qwen.panel_digest(g["digest"].hexdigest() for g in grids) != reader.panel_id:
            raise ValueError("panel_id mismatch. Reopen the recordings")
        inputs = next(m["inputs"] for m in grids if m["meta"]["model"] == name)
        optimum = _frontier(_contexts(inputs), budget)
        if 0 <= budget <= 0.5 and math.isclose(round(budget * 100), budget * 100):
            common["fragment"] += f"&budget={budget}"
        else:
            # The static interface has a 0.01-nat grid. Never link to a different optimum.
            common["fragment"] = None
        return dict(
            **common,
            **optimum,
            prompt=optimum["policies"][i],
            scope="Global mean KL on fixed unmarked supports. No reward floor. Selection power uses one ideal keyed race, not a measured detection rate.",
        )
    if "budget" in args:
        raise ValueError("budget only applies to frontier mode")
    supports = {k: [r[:3] for r in rows] for k, rows in row["first"].items()}
    names = [k for k in qwen.ARMS if k in supports] + sorted(set(supports) - {"plain", *qwen.ARMS})
    plain = _scores_to_law(supports["plain"])
    if mode == "keys":
        if reader.paths is not None:
            raise ValueError("the public key registry is available only for the bundled Qwen panel")
        if args.get("key_sha256", KEY_SCORES[name][1]) != KEY_SCORES[name][1]:
            raise ValueError("key_sha256 mismatch. Refresh the key registry")
        laws = _key_laws(name, i, names, supports)[arm]
        labels = list(range(len(laws)))
        common.update(key_sha256=KEY_SCORES[name][1], recorded_slot=0, method=arm)
    else:
        laws = [_scores_to_law(supports[k]) for k in names]
        labels = names
    token = row["arms"][arm][0]
    result = information_profile(laws, token, plain=plain, alpha=ALPHA)
    return dict(
        **common,
        **result,
        labels=labels,
        observed_token=token,
        profile=[result["information"]] + [0.0] * (row["horizon"] - 1),
        scope="Uniform prior. Observe only the first token, no seed or generating label. Fresh draws and a common restored conditional decoder imply zero additional information given the prefix.",
    )


def render_evidence(data=None, *, selection=None):
    data = study() if data is None else data
    if selection is not None:
        data = dict(data, selection=selection)
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    template = Path(__file__).with_name("evidence.html").read_text(encoding="utf-8")
    if template.count("__WMTRACE_EVIDENCE__") != 1:
        raise ValueError("invalid evidence page template")
    return template.replace("__WMTRACE_EVIDENCE__", payload)


_METRICS = (
    "information",
    "entropy",
    "conditional_entropy",
    "prior_entropy",
    "map_accuracy",
    "list_accuracy",
    "drift_tv",
    "mixture_power",
)


def summarize(data):
    """Give each of the 24 contexts equal weight, never 64 copies of a law."""
    models = []
    for model in data["models"]:
        prompts = model["prompts"]

        def means(items):
            return {k: math.fsum(row[k] for row in items) / len(items) for k in _METRICS}

        methods = means([p["methods"] for p in prompts])
        keys = {k: means([p["keys"][k] for p in prompts]) for k in data["methods"]}
        frontier = [
            {k: v for k, v in row.items() if k != "policies"}
            for row in model["frontier"]
            if row["budget"] in (0, 0.05, 0.10, 0.25, 0.50)
        ]
        models.append(
            dict(
                model=model["model"],
                key_sha256=model["key_sha256"],
                prompts=len(prompts),
                methods=methods,
                keys=keys,
                frontier=frontier,
            )
        )
    contexts = sum(row["prompts"] for row in models)
    return dict(
        schema="wmtrace.evidence-summary/1",
        panel_id=data["panel_id"],
        models=models,
        contexts=contexts,
        public_slots=16,
        marked_laws=contexts * 16 * len(data["methods"]),
        verified_reference_scores=contexts * (1 + len(data["methods"])),
        alpha=ALPHA,
        units="nats",
        sources=SOURCES.copy(),
        scope="Exact finite candidate calculations conditional on the recorded scores. "
        "Uniform priors, fresh draws, a single marked token and fixed post-filter supports. "
        "No ownership guarantee or empirical detector calibration.",
    )


def write_csv(data, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "model",
                "prompt_index",
                "registry",
                "fixed_method",
                "size",
                *_METRICS,
                "alpha",
                "panel_id",
                "key_sha256",
            ]
        )
        for m in data["models"]:
            for i, p in enumerate(m["prompts"]):
                for mode, arm, size, r in [
                    ("methods", "", len(data["methods"]), p["methods"]),
                    *(("keys", k, 16, v) for k, v in p["keys"].items()),
                ]:
                    out.writerow(
                        [
                            m["model"],
                            i,
                            mode,
                            arm,
                            size,
                            *(r[k] for k in _METRICS),
                            ALPHA,
                            data["panel_id"],
                            m["key_sha256"],
                        ]
                    )


def add_commands(commands):
    parser = commands.add_parser(
        "evidence", help="measure Qwen attribution, key evidence and entropy headroom"
    )
    parser.add_argument("--html", type=Path, help="write the self-contained interactive report")
    parser.add_argument(
        "--csv", type=Path, help="write per-prompt information and attribution metrics"
    )
    parser.add_argument("--case", dest="case_id", help="inspect a recorded first winner by case ID")
    parser.add_argument(
        "--mode", choices=["methods", "keys", "frontier"], help="registry or frontier for --case"
    )
    parser.add_argument("--budget", type=float, help="mean KL budget in nats for --mode frontier")
    solver = commands.add_parser(
        "frontier", help="solve the reward-constrained contextual entropy frontier"
    )
    solver.add_argument(
        "input", type=Path, help="JSON array of contexts with p, optional reward and weight"
    )
    solver.add_argument("--budget", required=True, type=float, help="maximum mean KL in nats")
    solver.add_argument("--floor", type=float, help="minimum expected reward across contexts")


def run_command(args):
    if args.command == "frontier":
        contexts = json.loads(args.input.read_text(encoding="utf-8"))
        result = solve_frontier(contexts, args.budget, args.floor)
    else:
        from .qwen_tools import QwenReader

        outputs = [p.resolve() for p in (args.html, args.csv) if p]
        protected = [p.resolve() for p in qwen.bundled_paths()] + [
            Path(__file__).with_name(file).resolve() for file, _ in KEY_SCORES.values()
        ]
        if len(set(outputs)) != len(outputs) or set(outputs).intersection(protected):
            raise ValueError("choose distinct destinations outside the captured data")
        if not args.case_id and (args.mode or args.budget is not None):
            raise ValueError("--mode and --budget require --case")
        if args.case_id:
            options = dict(id=args.case_id, mode=args.mode or "methods")
            if args.budget is not None:
                options["budget"] = args.budget
            result = QwenReader().call("qwen_evidence", options)
        if outputs or not args.case_id:
            data = study()
            if args.html:
                fragment = result["fragment"] if args.case_id else None
                if args.case_id and fragment is None:
                    raise ValueError("HTML budgets must be in [0,0.5] in steps of 0.01 nats")
                args.html.write_text(render_evidence(data, selection=fragment), encoding="utf-8")
            if args.csv:
                write_csv(data, args.csv)
            if not args.case_id:
                result = summarize(data)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    return 0
