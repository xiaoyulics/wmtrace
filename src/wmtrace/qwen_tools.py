"""A read-only interface to the one-step watermark study, shared by CLI and agents."""

from __future__ import annotations

import csv
import json
from functools import cached_property
from pathlib import Path

from . import qwen
from .algorithms import builtins, describe
from .detection import summarize_limits, detection_limit


def methods():
    return dict(
        schema="wmtrace.methods/1",
        processors=[
            dict(id=slug, title=qwen.DISPLAY_NAMES.get(slug, "Unmarked"), **describe(alg))
            for slug, alg in builtins().items()
        ],
        protocols=[
            dict(id="trace-dual", input="agent decisions and observations"),
            dict(id="trajmark", input="coding-agent actions"),
            dict(id="zk-bind", input="sampled token IDs and proofs"),
        ],
        scope="Generation processors accept plugins. The provenance tool handles separate protocols.",
    )


def definitions():
    from .agent import B, N, PAGE, S, descriptor, enum

    pin = dict(panel_id=dict(S, description="Optional panel digest to reject stale case IDs."))
    return [
        descriptor(
            "methods",
            "Available built-in watermark processors with default parameters and source hashes.",
            {},
        ),
        descriptor(
            "qwen_overview",
            "Discover the Qwen watermark panel, model indices, algorithms and scope of offline checks.",
            {},
        ),
        descriptor(
            "qwen_point",
            "Mismatch rate with pointwise seed-block interval, matched difference versus KGW, and IDs of surviving trials. Model is a zero-based index.",
            dict(model=N, target=S, lag=N, **pin, **PAGE),
            ["model", "target", "lag"],
        ),
        descriptor(
            "qwen_compare",
            "Compare two distinct watermark methods directly at a lag. The denominator includes both arms' survivors even if plain has ended. filter affects only witness pagination.",
            dict(
                model=N,
                target=S,
                reference=S,
                lag=N,
                filter=enum(
                    "all",
                    "different",
                    "all_same",
                    "target_only",
                    "reference_only",
                    "both_same",
                    "all_different",
                    "plain_ended_same",
                    "plain_ended_different",
                ),
                **pin,
                **PAGE,
            ),
            ["model", "target", "reference", "lag"],
        ),
        descriptor(
            "qwen_trace",
            "Replay a Qwen case by ID. Optional first-step race, token labels and prompt. Lag zero is the switch. Unpaired EOS tails have different=null.",
            dict(id=S, lag=N, include_text=B, include_race=B, **pin),
            ["id"],
        ),
        descriptor(
            "qwen_find",
            "Find a watermark intervention with a later split, an unchanged winner or the same changed path as another method. Returns exact case IDs.",
            dict(
                model=N,
                target=S,
                seed=N,
                prompt_index=N,
                event=enum("resplit", "unchanged", "shared", "changed"),
                **pin,
                **PAGE,
            ),
        ),
        descriptor(
            "qwen_evidence",
            "Infer a hidden watermark method or public key slot from one observed token. "
            "Frontier mode measures entropy headroom at a shared KL budget in nats. "
            "The 16 public key slots are only available for bundled Qwen recordings.",
            dict(
                id=S,
                mode=enum("methods", "keys", "frontier"),
                budget={"type": "number"},
                key_sha256=S,
                **pin,
            ),
            ["id"],
        ),
        descriptor(
            "qwen_power",
            "Ideal randomized power at conditional false-positive rate 1%, assuming known key, prompt, position and token distributions. Model index required. No attribution claims about natural text.",
            dict(model=N, prompt_index=N, **pin),
            ["model"],
        ),
    ]


def _summarize_pair(a, b):
    changed = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    split = next((j for i, j in zip(changed, changed[1:]) if j > i + 1), None)
    return dict(
        paired=min(len(a), len(b)),
        unpaired=abs(len(a) - len(b)),
        changed_lags=changed,
        first_reappearance=split,
        last_change=changed[-1] if changed else None,
    )


def _trace(event, lag, *, include_text=False, include_race=False):
    row = event["record"]
    target = event["arm"]
    paths = row["arms"]
    a, b = paths["plain"], paths[target]
    if type(lag) is not int or not 0 <= lag < max(len(a), len(b)):
        raise ValueError("lag outside this trajectory")
    shared = [k for k, ids in paths.items() if k not in ("plain", target) and b == ids]

    def side(ids, key):
        winner = event["decisions"][key]["winner"]
        candidates = event["race"]["a" if key == "plain" else "b"]
        first = next(c for c in candidates if c["id"] == winner)
        actual = ids[lag] if lag < len(ids) else None
        result = dict(
            id=actual,
            ids=ids,
            first=first if include_text else {k: v for k, v in first.items() if k != "label"},
        )
        if include_text:
            result["label"] = row["labels"][str(actual)] if actual is not None else None
            result["pieces"] = [row["labels"][str(i)] for i in ids]
        return result

    laws = {
        key: {int(i): p for i, p in d["probs"].items()} for key, d in event["decisions"].items()
    }
    out = dict(
        id=event["id"],
        model=row["model"],
        revision=row["revision"],
        seed=row["seed"],
        prompt_index=row["prompt_index"],
        target=target,
        lag=lag,
        **_summarize_pair(a, b),
        a=side(a, "plain"),
        b=side(b, target),
        same_path=shared,
        different=(a[lag] != b[lag]) if lag < min(len(a), len(b)) else None,
        fragment=f"#case={event['id']}&lag={lag}",
        first_sha256=row["first_sha256"],
        first_token_limit=detection_limit(laws["plain"], laws[target]),
    )
    if include_text:
        out["prompt"] = row["prompt"]
    if include_race:
        out["race"] = {
            s: [
                dict(r) if include_text else {k: v for k, v in r.items() if k != "label"}
                for r in rows
            ]
            for s, rows in event["race"].items()
        }
    return out


class QwenReader:
    """Only the host can select files. No request field resolves paths."""

    def __init__(self, paths=None):
        self.paths = tuple(paths) if paths is not None else None

    @cached_property
    def data(self):
        return qwen.analyze(self.paths)

    @cached_property
    def limits(self):
        return summarize_limits(self.data)

    @cached_property
    def panel_id(self):
        if self.paths is None:
            return qwen.panel_digest(value[1] for value in qwen.PANELS.values())
        return self.data["report"]["panel_id"]

    @cached_property
    def _index(self):
        return {v["id"]: v for v in self.data["views"]}

    def _find(self, args):
        from .agent import paged

        report = self.data["report"]
        if "seed" in args and args["seed"] not in report["seeds"]:
            raise ValueError("unknown seed")
        event = args.get("event", "resplit")
        records = []
        for v in self.data["views"]:
            head, m, p, s, k = v["id"].split("-", 4)
            if any(
                field in args and args[field] != value
                for field, value in (
                    ("model", int(m)),
                    ("prompt_index", int(p)),
                    ("seed", int(s)),
                    ("target", k),
                )
            ):
                continue
            a, b = v["a_ids"], v["b_ids"]
            if (a[0] == b[0]) != (event == "unchanged"):
                continue
            entry = _summarize_pair(a, b)
            lag = entry["first_reappearance"]
            if event == "resplit" and lag is None:
                continue
            other = []
            if event == "shared":
                for arm in report["models"][int(m)]["arms"]:
                    if arm != k and self._index[f"{head}-{m}-{p}-{s}-{arm}"]["b_ids"] == b:
                        other.append(arm)
                if not other:
                    continue
            records.append(
                dict(
                    id=v["id"],
                    lag=lag if event == "resplit" else 0,
                    changed=len(entry["changed_lags"]),
                    paired=entry["paired"],
                    first_reappearance=lag,
                    shared_with=other if event == "shared" else None,
                )
            )
        return dict(event=event, **paged(records, args))

    def call(self, name, args):
        from .agent import paged, validate

        tool = next((d for d in definitions() if d["name"] == name), None)
        if not tool:
            raise ValueError("unknown Qwen tool")
        validate(args, tool["inputSchema"])
        if name == "methods":
            return methods()
        if args.get("panel_id", self.panel_id) != self.panel_id:
            raise ValueError("panel_id mismatch. Refresh qwen_overview")
        if name == "qwen_overview":
            obj = qwen.verify(self.paths)
            if qwen.panel_digest(obj["sha256"].values()) != self.panel_id:
                raise ValueError("panel_id mismatch. Reopen the recording")
        elif name == "qwen_evidence":
            from .evidence import query

            obj = query(self, args)
        elif name == "qwen_trace":
            obj = _trace(
                qwen.evidence(args["id"], self.paths, expected_panel=self.panel_id),
                args.get("lag", 0),
                include_text=args.get("include_text", False),
                include_race=args.get("include_race", False),
            )
        else:
            report = self.data["report"]
            m = args.get("model", 0)
            if m >= len(report["models"]):
                raise ValueError("unknown model index")
            model = report["models"][m]
            if "target" in args and args["target"] not in model["arms"]:
                raise ValueError("unknown target")
            if args.get("prompt_index", 0) >= len(report["prompts"]):
                raise ValueError("unknown prompt index")
            if name == "qwen_point":
                target = args["target"]
                if args["lag"] >= report["horizon"]:
                    raise ValueError("lag outside study horizon")
                point = dict(model["arms"][target]["curve"][args["lag"]])
                obj = dict(
                    model=model["model"],
                    target=target,
                    bootstrap=report["bootstrap"],
                    contributors=paged(point.pop("ids"), args),
                    **point,
                )
            elif name == "qwen_compare":
                obj = qwen.compare(self.data, m, args["target"], args["reference"], args["lag"])
                which = args.get("filter", "all")
                obj["filter"] = which
                obj["contributors"] = paged(
                    [
                        r
                        for r in obj["contributors"]
                        if which == "all"
                        or (which == "different" and r["different"])
                        or which == r["pattern"]
                    ],
                    args,
                )
            elif name == "qwen_find":
                obj = self._find(args)
            else:
                item = self.limits["models"][m]
                if "prompt_index" in args:
                    obj = dict(
                        item["prompts"][args["prompt_index"]],
                        model=item["model"],
                        chance=item["chance"],
                    )
                else:
                    obj = {k: v for k, v in item.items() if k != "prompts"}
                obj.update(alpha=self.limits["alpha"], scope=self.limits["scope"])
        return dict(schema="wmtrace.qwen-tools/1", tool=name, panel_id=self.panel_id, **obj)


def add_commands(commands):
    commands.add_parser("methods", help="list built-in watermark processors and default parameters")
    p = commands.add_parser("qwen", help="verify and inspect the Katana Qwen watermark panel")
    p.add_argument(
        "--input",
        type=Path,
        action="append",
        help="custom JSONL or JSONL.gz file, repeat for each model",
    )
    p.add_argument("--html", type=Path, help="export a self-contained interactive study")
    p.add_argument("--csv", type=Path, help="export propagation curves, denominators and case IDs")
    p.add_argument(
        "--limits", type=Path, help="write the ideal single-token detection limits as JSON"
    )
    p.add_argument("--case", dest="case_id", help="select a case, e.g. qwen-0-1-47-gamma")
    p.add_argument("--lag", type=int, help="zero-based lag relative to the intervention")
    p.add_argument("--evidence", type=Path, help="save all retained candidates for --case as JSON")
    p.add_argument(
        "--verify",
        action="store_true",
        help="explicitly verify the full panel even when selecting a case",
    )


def _csv(data, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        cols = ["lag", "n", "changed", "rate", "lo", "hi"]
        w.writerow(
            [
                "model_index",
                "model",
                "target",
                *cols,
                "paired_vs_kgw",
                "delta_vs_kgw",
                "delta_lo",
                "delta_hi",
                "ids",
            ]
        )
        for m in data["report"]["models"]:
            for arm, series in m["arms"].items():
                for point in series["curve"]:
                    ref = point["vs_kgw"] or {}
                    w.writerow(
                        [
                            m["index"],
                            m["model"],
                            arm,
                            *(point[k] for k in cols),
                            *(ref.get(k) for k in ("n", "delta", "lo", "hi")),
                            json.dumps(point["ids"], separators=(",", ":")),
                        ]
                    )


def run_command(args):
    if args.command == "methods":
        print(json.dumps(methods(), allow_nan=False, indent=2))
        return 0
    paths = args.input
    dest = [p.resolve() for p in (args.html, args.csv, args.limits, args.evidence) if p]
    protected = set(p.resolve() for p in (paths or []) + list(qwen.bundled_paths()))
    if set(dest) & protected or len(set(dest)) != len(dest):
        raise ValueError("choose distinct output files separate from all input files")
    if not args.case_id and (args.lag is not None or args.evidence):
        raise ValueError("--lag and --evidence require --case")
    reader = QwenReader(paths)
    payload = {}
    if args.case_id:
        pair = qwen.evidence(args.case_id, paths, expected_panel=reader.panel_id)
        payload = _trace(pair, 0 if args.lag is None else args.lag, include_text=True)
        payload.update(panel_id=reader.panel_id)
    if args.verify or not args.case_id:
        check = reader.call("qwen_overview", {})
        if payload:
            payload["verification"] = check
        else:
            payload = check
    if args.html:
        from .qwen_web import render_qwen

        args.html.write_text(
            render_qwen(reader.data, case_id=args.case_id, lag=args.lag), encoding="utf-8"
        )
    if args.csv:
        _csv(reader.data, args.csv)
    if args.limits:
        args.limits.write_text(
            json.dumps(reader.limits, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    if args.evidence:
        args.evidence.write_text(
            json.dumps(pair, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(payload, allow_nan=False, ensure_ascii=False, indent=2))
    return 0
