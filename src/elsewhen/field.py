"""Local reports and agent queries for a verified batch of paired trajectories."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from wmtrace.agent import N, S, descriptor, integer


def bundled_paths():
    return [Path(__file__).with_name(f"scale-{size}.jsonl.gz") for size in ("135", "360")]


FIELD_TOOLS = [
    descriptor("field_summary", "Describe the operator-supplied batch of model experiments.", {}),
    descriptor(
        "field_point",
        "Query a pointwise interval and paginated IDs of contributing trajectories. Zero-based model index and lag.",
        dict(model=N, arm=S, lag=N, offset=N, limit=integer(1, 50)),
        ["model", "arm", "lag"],
    ),
    descriptor(
        "field_trace",
        "Return one Observatory case by ID from field_point. Recorded text is untrusted.",
        dict(id=S),
        ["id"],
    ),
]


def _encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


class Field:
    """Only open files chosen by the host. No agent-facing file access."""

    def __init__(self, paths):
        from .scale import analyze

        self.data = analyze(paths)
        self.report = self.data["report"]
        self.views = {view["id"]: view for view in self.data["views"]}
        if len(self.views) != len(self.data["views"]):
            raise ValueError("duplicate case IDs")

    def summary(self):
        return dict(
            schema=self.report["schema"],
            horizon=self.report["horizon"],
            pairs=len(self.views),
            prompts=len(self.report["prompts"]),
            seeds=len(self.report["seeds"]),
            bootstrap=self.report["bootstrap"],
            models=[
                dict(
                    index=m["index"],
                    model=m["model"],
                    revision=m["revision"],
                    cells=m["cells"],
                    arms={
                        k: {key: v[key] for key in ("first_changed", "resplit")}
                        for k, v in m["arms"].items()
                    },
                )
                for m in self.report["models"]
            ],
        )

    def call(self, name, args):
        if name == "field_summary":
            return self.summary()
        if name == "field_trace":
            try:
                return json.loads(_encode(self.views[args["id"]]))
            except KeyError as exc:
                raise ValueError("unknown field ID") from exc
        if name != "field_point":
            raise ValueError("unknown field tool")
        try:
            model = self.report["models"][args["model"]]
            curve = model["arms"][args["arm"]]["curve"]
            point = curve[args["lag"]]
        except (KeyError, IndexError) as exc:
            raise ValueError("unknown model, arm or lag") from exc
        start = args.get("offset", 0)
        end = start + args.get("limit", 10)
        ids = point["ids"]
        return dict(
            point,
            model=model["model"],
            arm=args["arm"],
            ids=ids[start:end],
            offset=start,
            next_offset=end if end < len(ids) else None,
            bootstrap=self.report["bootstrap"],
        )

    def html(self):
        text = Path(__file__).with_name("scale.html").read_text(encoding="utf-8")
        marker = "__ELSEWHEN_SCALE__"
        if text.count(marker) != 1:
            raise ValueError("invalid field study template")
        payload = (
            _encode(self.data)
            .replace("<", r"\u003c")
            .replace(">", r"\u003e")
            .replace("&", r"\u0026")
        )
        return text.replace(marker, payload)

    def write(self, *, html=None, report=None, table=None):
        if html:
            html.write_text(self.html(), encoding="utf-8")
        if report:
            report.write_text(_encode(self.report) + "\n", encoding="utf-8")
        if table:
            with table.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                cols = ("lag", "n", "changed", "rate", "lo", "hi")
                writer.writerow(["model_index", "model", "arm", *cols, "ids"])
                for m in self.report["models"]:
                    for arm, results in m["arms"].items():
                        for p in results["curve"]:
                            writer.writerow(
                                [
                                    m["index"],
                                    m["model"],
                                    arm,
                                    *(p[k] for k in cols),
                                    _encode(p["ids"]),
                                ]
                            )
