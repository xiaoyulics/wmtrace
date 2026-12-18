"""Small, typed evidence queries for Python, JSON Lines and MCP agents."""

from __future__ import annotations

from contextlib import redirect_stdout
import gzip
import hashlib
import json
from pathlib import Path
import sys

from .arena import _draw
from .curves import curves, _values
from .influence import influence
from .witness import witnesses, CLAIMS
from .pulse import pulse_summary
from .pulse_web import render_pulse
from .race import Policy
from .sensitivity import sensitivity
from .study import verify_study, run_study, validate_plan
from .time import _json

SCHEMA = "wmtrace.agent/1"


def integer(lo=0, hi=2**53 - 1):
    return {"type": "integer", "minimum": lo, "maximum": hi}


S = {"type": "string", "minLength": 1}
B = {"type": "boolean"}
N = integer()


def enum(*items):
    return dict(S, enum=list(items))


def record(fields, required=()):
    return {
        "type": "object",
        "properties": fields,
        "required": list(required),
        "additionalProperties": False,
    }


def many(item):
    return {"type": "array", "items": item, "minItems": 1}


FIELDS = dict(
    models=many(S),
    prompts=many(S),
    seeds=many(N),
    positions=many(integer(0, 2047)),
    source=S,
    targets=many(S),
    horizon=integer(1, 2048),
    sampling=record(
        dict(temperature={"type": "number"}, top_k=integer(1), top_p={"type": "number"}),
        ["temperature", "top_k", "top_p"],
    ),
)
PLAN = record(FIELDS, FIELDS)
FILTERS = dict(model=S, prompt_index=N, seed=N, at=N)
PAGE = dict(offset=N, limit=integer(1, 20))
PIN = dict(
    study_id=dict(
        S, description="Optional recording digest. Reject stale trial IDs after switching studies."
    )
)
LOC = dict(trial=N, lag=N, **PIN)


def descriptor(name, summary, args, required=(), writes=False):
    return dict(
        name=name,
        description=summary,
        inputSchema=record(args, required),
        annotations=dict(readOnlyHint=not writes, destructiveHint=False, openWorldHint=False),
    )


def validate(v, spec, path="arguments"):
    kind = spec["type"]
    ok = {
        "integer": type(v) is int,
        "number": type(v) in (int, float),
        "boolean": type(v) is bool,
        "object": type(v) is dict,
        "string": type(v) is str,
        "array": type(v) is list,
    }
    if not ok[kind]:
        raise ValueError(f"{path} expected {kind}")
    if kind == "object":
        for k in spec["required"]:
            if k not in v:
                raise ValueError(f"{path}.{k} required")
        for k, x in v.items():
            if k not in spec["properties"]:
                raise ValueError(f"unknown field {path}.{str(k)[:64]}")
            validate(x, spec["properties"][k], path + "." + k)
    if kind == "array":
        if len(v) < spec.get("minItems", 0) or len(v) > spec.get("maxItems", float("inf")):
            raise ValueError(path + " has invalid length")
        for i, x in enumerate(v):
            validate(x, spec["items"], f"{path}[{i}]")
    if kind == "integer" and not spec["minimum"] <= v <= spec["maximum"]:
        raise ValueError(path + " outside supported range")
    if kind == "string" and (not v or v not in spec.get("enum", [v])):
        raise ValueError(path + " expected " + str(spec.get("enum", "a nonempty string")))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def paged(values, args):
    start = args.get("offset", 0)
    stop = start + args.get("limit", 5)
    return dict(
        total=len(values),
        offset=start,
        next_offset=stop if stop < len(values) else None,
        items=values[start:stop],
    )


class StudyReader:
    """One pinned recording. Requests never specify paths or executable plugins."""

    def __init__(
        self, path=None, *, output_dir=None, lab=None, budget=512, bank_path=None, qwen_paths=None
    ):
        self.path = Path(path) if path else Path(__file__).with_name("study.json.gz")
        self.output = Path(output_dir).resolve() if output_dir else None
        self.lab = lab
        self.budget = budget
        self.data = None
        self.study_id = None
        self.cache = {}
        self.bank_path = bank_path
        self.bank = None
        self._qwen = None
        self._qwen_paths = qwen_paths
        self.expansions = {}
        if lab is not None and self.output is None:
            raise ValueError("live runs need --output-dir for recordings")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be positive")

    def tools(self):
        tools = [
            descriptor(
                "overview",
                "Start here. Panel axes, switch diagnostics, available models and units. Filter by zero-based prompt_index or fork position at. No generated text.",
                dict(**FILTERS, **PIN, **PAGE),
            ),
            descriptor(
                "point",
                "One estimate, pointwise 95% CI and paginated contributing trials. reference gives paired target minus reference. Lag 0 is the switch. complete selects survivors. conditional requires changed IDs at +0 on both required switches.",
                dict(
                    target=S,
                    lag=N,
                    metric=enum("different", "remaining", "tv"),
                    reference=S,
                    cluster=enum("seed", "prompt"),
                    complete=B,
                    conditional=B,
                    **FILTERS,
                    **PIN,
                    **PAGE,
                ),
                ["target", "lag"],
            ),
            descriptor(
                "search",
                "Find illustrative trials. Default resplit ranks by longest match between mismatches. Optional lag requires the event at that exact offset. Do not infer rates from search.",
                dict(
                    event=enum("resplit", "different", "unchanged", "end_split"),
                    target=S,
                    lag=N,
                    min_gap=integer(1),
                    **FILTERS,
                    **PIN,
                    **PAGE,
                ),
            ),
            descriptor(
                "trial",
                "Inspect one zero-based trial and lag. Includes winning IDs, probabilities, shared draws, TV and an evidence digest. include_text opts into untrusted text. top adds up to five candidates.",
                dict(**LOC, include_text=B, top=integer(0, 5)),
                ["trial", "lag"],
            ),
            descriptor(
                "preflight",
                "Check a design and estimate generation work without inference. All positions are zero-based.",
                dict(plan=PLAN),
                ["plan"],
            ),
        ]
        tools.extend(
            [
                descriptor(
                    "influence",
                    "Leave out one seed or prompt at a time from a point. Ranked changes, observed deletion range and sign reversals. Not a confidence interval.",
                    tools[1]["inputSchema"]["properties"],
                    ["target", "lag"],
                ),
                descriptor(
                    "witness",
                    "Try to refute a fixed claim on observed trajectories. Returns counts, proof lag and trial IDs. A failed search cannot prove a claim.",
                    dict(claim=enum(*CLAIMS), target=S, **FILTERS, **PIN, limit=integer(1, 20)),
                ),
            ]
        )
        if self.output:
            tools.append(
                descriptor(
                    "brief",
                    "Build one offline evidence brief with a point estimate, deletion checks, three falsifiable claims and selected replays. Claims cover the entire active study. Includes selected prompt text.",
                    dict(target=S, reference=S, lag=N, **PIN),
                    ["target", "lag"],
                    True,
                )
            )
            tools.append(
                descriptor(
                    "export",
                    "Save local HTML at this lag and its evidence JSON including prompt and generated text. The output directory is fixed at launch.",
                    LOC,
                    ["trial", "lag"],
                    True,
                )
            )
        if self.lab is not None:
            tools.append(
                descriptor(
                    "run",
                    "Generate, verify, save and select a local study. Preflight first to estimate cost. Uses registered models only.",
                    dict(plan=PLAN),
                    ["plan"],
                    True,
                )
            )
        from .agent_atlas import definitions

        from .qwen_tools import definitions as qwen_tools

        from .protocol_cli import definitions as provenance_tools

        return tools + definitions(self.output, self.lab is not None) + qwen_tools() + provenance_tools()

    def _activate(self):
        raw = self.path.read_bytes()
        data = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        verify_study(data)
        self.study_id = digest(raw)
        self.data = data
        self.cache.clear()

    def call(self, name, arguments):
        spec = next((t for t in self.tools() if t["name"] == name), None)
        if not spec:
            raise ValueError("unknown or disabled tool. Inspect --schema for enabled tools")
        if name == "methods" or name.startswith("qwen_"):
            from .qwen_tools import QwenReader

            if self._qwen is None:
                self._qwen = QwenReader(self._qwen_paths)
            return self._qwen.call(name, arguments)
        validate(arguments, spec["inputSchema"])
        if name == "provenance":
            from .protocol_cli import query
            return query(**arguments)
        args = dict(arguments)
        if name in ("preflight", "run"):
            return dict(schema=SCHEMA, tool=name, **self._design(args["plan"], name == "run"))
        if self.data is None:
            self._activate()
        if args.pop("study_id", self.study_id) != self.study_id:
            raise ValueError("study_id mismatch. Refresh overview before using trial IDs")
        self.plan = plan = self.data["plan"]
        for k, axis in [
            ("model", "models"),
            ("target", "targets"),
            ("at", "positions"),
            ("seed", "seeds"),
        ]:
            if k in args and args[k] not in plan[axis]:
                raise ValueError("unknown " + k + ". Inspect overview")
        if args.get("lag", 0) >= plan["horizon"]:
            raise ValueError("lag exceeds the study window")
        filters = {k: args[k] for k in ("model", "seed", "at") if k in args}
        if "prompt_index" in args:
            if args["prompt_index"] >= len(plan["prompts"]):
                raise ValueError("bad prompt_index")
            filters["prompt"] = plan["prompts"][args["prompt_index"]]
        if name in ("atlas", "transport", "expand", "integrated", "atlas_report"):
            from .agent_atlas import handle

            result = handle(self, name, args, filters)
        elif name == "overview":
            result = self._overview(args, filters)
        elif name == "point":
            result = self._point(args, filters)
        elif name == "brief":
            from .brief import build

            result = build(self, args)
        elif name == "influence":
            options = {
                k: args[k]
                for k in (
                    "cluster",
                    "metric",
                    "reference",
                    "complete",
                    "conditional",
                    "target",
                    "lag",
                )
                if k in args
            }
            result = influence(self.data, **filters, **options)
            result["blocks"] = paged(result["blocks"], args)
            result["interpretation"] = "Deletion range is a sensitivity diagnostic."
        elif name == "witness":
            options = {k: args[k] for k in ("claim", "limit", "target") if k in args}
            result = witnesses(self.data, **filters, **options)
        elif name == "search":
            result = self._search(args, filters)
        else:
            result = self._inspect(args, name == "export")
        return dict(schema=SCHEMA, tool=name, study_id=self.study_id, query=args, **result)

    def _overview(self, args, filters):
        p = self.plan
        rows = [
            {k: v for k, v in r.items() if not k.endswith("indices")}
            for r in sensitivity(self.data, **filters)
        ]
        return dict(
            source=p["source"],
            models=p["models"][:30],
            model_count=len(p["models"]),
            position_count=len(p["positions"]),
            models_truncated=len(p["models"]) > 30,
            positions_truncated=len(p["positions"]) > 32,
            prompt_count=len(p["prompts"]),
            seed_count=len(p["seeds"]),
            positions=p["positions"][:32],
            horizon=p["horizon"],
            sampling=p["sampling"],
            recorded=len(self.data["trials"]),
            skipped=len(self.data["skipped"]),
            switches=paged(rows, args),
            units="Zero-based prompt_index, trial, at, lag. Browser token number = at + lag + 1. Rates in [0,1]. A match can precede another split.",
            live=dict(
                models=list(self.lab.models),
                algorithms=list(self.lab.algorithms),
                budget=self.budget,
            )
            if self.lab
            else None,
        )

    def _point(self, args, filters):
        options = {
            **filters,
            **{
                k: args[k]
                for k in ("cluster", "metric", "reference", "complete", "conditional")
                if k in args
            },
        }
        if args.get("reference") == args["target"]:
            raise ValueError("choose a distinct reference")
        key = _json(options)
        if key not in self.cache:
            self.cache.clear()
            self.cache[key] = {(p["target"], p["lag"]): p for p in curves(self.data, **options)}
        row = self.cache[key][args["target"], args["lag"]]
        ids = [
            dict(
                trial=i,
                **(
                    {"reference_trial": row["reference_indices"][j]}
                    if args.get("reference")
                    else {}
                ),
            )
            for j, i in enumerate(row["indices"])
        ]
        return dict(
            **{k: v for k, v in row.items() if not k.endswith("indices")},
            contributors=paged(ids, args),
            interval=dict(
                level=0.95,
                scope="pointwise",
                unit=args.get("cluster", "seed"),
                draws=1000,
                bootstrap_seed=2026,
            ),
            unit="difference in proportions or mean TV (multiply by 100 for percentage points)"
            if args.get("reference")
            else "fraction or mean TV",
            eligibility="full windows only, selected on survival"
            if args.get("complete")
            else "paired observations at this lag. EOS can change n",
        )

    def _meta(self, i, r):
        return dict(
            trial=i,
            model=r["model"],
            prompt_index=self.plan["prompts"].index(r["prompt"]),
            seed=r["seed"],
            at=r["at"],
            target=r["target"],
        )

    def _search(self, args, filters):
        mode = args.get("event", "resplit")
        if "min_gap" in args and mode != "resplit":
            raise ValueError("min_gap needs event resplit")
        hits = []
        for i, r in enumerate(self.data["trials"]):
            if args.get("target", r["target"]) != r["target"] or any(
                r[k] != v for k, v in filters.items()
            ):
                continue
            seq = _values(r, "different")
            prev = None
            best = None
            for j, x in enumerate(seq):
                gap = j - prev - 1 if prev is not None and x else 0
                ok = {
                    "resplit": gap >= args.get("min_gap", 1),
                    "different": x,
                    "unchanged": not x,
                    "end_split": x and j == len(seq) - 1,
                }[mode]
                if ok and j == args.get("lag", j):
                    score = (gap, j) if mode == "resplit" else (0, j)
                    if best is None or score > best:
                        best = score
                if x:
                    prev = j
            if best is not None:
                gap, j = best
                hits.append(
                    dict(
                        **self._meta(i, r),
                        lag=j,
                        paired=len(seq),
                        changed=sum(seq),
                        **({"matching_run": gap} if mode == "resplit" else {}),
                    )
                )
        hits.sort(key=lambda v: (-v.get("matching_run", 0), -v["lag"], v["trial"]))
        return dict(
            event=mode,
            selection="One occurrence per trial. Longest resplit gap, then latest lag, then trial index. Illustrative only.",
            **paged(hits, args),
        )

    def _store(self, name, raw):
        self.output.mkdir(parents=True, exist_ok=True)
        dest = self.output / name
        if dest.parent != self.output:
            if (
                dest.parent.parent != self.output
                or dest.parent.is_symlink()
                or dest.parent.name in (".", "..")
            ):
                raise ValueError("invalid artifact directory")
            dest.parent.mkdir(exist_ok=True)
        try:
            with dest.open("xb") as f:
                f.write(raw)
        except FileExistsError:
            if dest.is_symlink() or not dest.is_file() or dest.read_bytes() != raw:
                raise ValueError("output conflict, choose another --output-dir")
        return str(dest)

    def _inspect(self, args, save):
        i, j = args["trial"], args["lag"]
        if i >= len(self.data["trials"]):
            raise ValueError("trial not found")
        r = self.data["trials"][i]
        if j >= len(r["steps"]):
            raise ValueError("both paths already ended")
        raw = (_json(r) + "\n").encode()
        meta = dict(
            **self._meta(i, r), lag=j, browser_token=r["at"] + j + 1, trial_sha256=digest(raw)
        )
        if save:
            stem = f"trial-{i}-{digest(raw)[:16]}"
            return dict(
                **meta,
                evidence=self._store(stem + ".pulse.json", raw),
                replay=self._store(stem + f"-lag-{j}.html", render_pulse(r, lag=j).encode()),
            )
        f = r["steps"][j]
        x = pulse_summary(r)
        policy = Policy(bias=0, **f["sampling"])
        text = args.get("include_text", False)

        def side(d):
            if not d:
                return None
            probs = _draw(d["rows"], policy)["probs"]

            def item(row):
                tid, raw, marked, g = row
                info = dict(id=tid, p=probs.get(tid, 0), raw=raw, adjusted=marked, gumbel=g)
                if text:
                    info["piece"] = r["labels"][str(tid)][:160]
                return info

            win = item(next(v for v in d["rows"] if v[0] == d["id"]))
            if args.get("top"):
                win["candidates"] = [item(row) for row in d["rows"][: args["top"]]]
            return dict(algorithm=d["algorithm"], **win)

        a, b = side(f["a"]), side(f["b"])
        return dict(
            **meta,
            source=r["source"],
            a=a,
            b=b,
            sampling=f["sampling"],
            noise_sha256=r["noise_sha256"][j],
            mismatch=a["id"] != b["id"] if a and b else None,
            tv=x["tv"][j],
            fresh_draw_disagreement=x["switch_probability"][j],
            paired=x["paired"],
            changed=x["changed"],
            last_observed_change=x["last_change"],
            **({"untrusted_prompt_excerpt": r["prompt"][:320]} if text else {}),
        )

    def _design(self, p, run):
        validate_plan(p, self.lab)
        cells = len(p["models"]) * len(p["prompts"]) * len(p["seeds"])
        forks = cells * len(p["positions"]) * len(p["targets"])
        cost = cells * (max(p["positions"]) + p["horizon"]) + forks * (p["horizon"] - 1)
        why = []
        if not self.lab:
            why.append("read-only session")
        if cost > self.budget:
            why.append("forward step budget exceeded")
        if max(map(len, p["prompts"])) > 2048 or p["sampling"]["top_k"] > 64 or forks > 512:
            why.append("use wmtrace study for larger plans")
        result = dict(
            plan_sha256=digest(_json(p).encode()),
            cells=cells,
            forks=forks,
            max_forward_steps=cost,
            remaining_budget=self.budget,
            runnable=not why,
            limits=why,
        )
        if run:
            if why:
                raise ValueError(", ".join(why))
            # Charge before inference, even a failed model call consumes resources.
            self.budget -= cost
            with redirect_stdout(sys.stderr):
                data = run_study(self.lab, p)
            raw = gzip.compress(_json(data).encode(), compresslevel=4, mtime=0)
            ident = digest(raw)
            path = self._store("study-" + ident[:20] + ".json.gz", raw)
            self.data, self.study_id = data, ident
            self.cache.clear()
            result.update(
                study_id=ident,
                recording=path,
                recorded=len(data["trials"]),
                skipped=len(data["skipped"]),
                remaining_budget=self.budget,
            )
        return result


def add_command(commands):
    p = commands.add_parser("agent", help="Query a study with JSON, JSON Lines or MCP over stdio")
    p.add_argument("tool", nargs="?", help="tool name, e.g. overview, point, search or trial")
    p.add_argument("arguments", nargs="?", default="{}", help="one JSON object")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--schema", action="store_true")
    g.add_argument("--mcp", action="store_true", help="serve MCP over stdio")
    g.add_argument("--jsonl", action="store_true", help="one {id,tool,arguments} per line")
    p.add_argument(
        "--qwen-input",
        action="append",
        type=Path,
        help="use a local Qwen panel for qwen_* tools, repeat in the order used for HTML",
    )
    p.add_argument("--bank", type=Path, help="optional compact conditional path bank")
    p.add_argument("--study", type=Path, help="pinned input, defaults to bundled recording")
    p.add_argument("--output-dir", type=Path, help="enable local artifact creation")
    p.add_argument("--live", action="store_true", help="enable registered local models for run")
    p.add_argument("--budget", type=int, default=512, help="session ceiling on model forward steps")
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--template", choices=("auto", "chat", "raw"), default="auto")


def _error(e):
    return dict(
        schema=SCHEMA,
        error=dict(
            code="invalid_request" if isinstance(e, (ValueError, TypeError)) else "execution_error",
            message=str(e)[:300],
        ),
    )


def exchange(reader, line):
    ticket = None
    try:
        msg = json.loads(line)
        if not isinstance(msg, dict) or set(msg) - {"id", "tool", "arguments"}:
            raise ValueError("expected {id,tool,arguments}")
        ticket = msg.get("id")
        if type(ticket) not in (str, int, type(None)) or len(str(ticket)) > 128:
            ticket = None
            raise ValueError("invalid id")
        return dict(id=ticket, result=reader.call(msg.get("tool"), msg.get("arguments", {})))
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, OverflowError) as e:
        return dict(id=ticket, **_error(e))


def run_command(args):
    try:
        lab = None
        if args.tool and (args.mcp or args.jsonl or args.schema):
            raise ValueError("choose a transport or a single tool")
        if args.live:
            if not args.output_dir or not (args.snapshot or args.model):
                raise ValueError("--live requires --output-dir and --snapshot or --model")
            from .arena_web import registry

            with redirect_stdout(sys.stderr):
                lab = registry(args)
        elif args.snapshot or args.model or args.plugin:
            raise ValueError("model registration needs --live")
        reader = StudyReader(
            args.study,
            output_dir=args.output_dir,
            lab=lab,
            budget=args.budget,
            bank_path=args.bank,
            qwen_paths=args.qwen_input,
        )
        if args.mcp:
            from .agent_stdio import serve

            return serve(reader)
        if args.jsonl:
            for line in sys.stdin:
                if line.strip():
                    print(_json(exchange(reader, line)), flush=True)
            return 0
        result = (
            dict(schema=SCHEMA, tools=reader.tools())
            if args.schema
            else reader.call(args.tool or "overview", json.loads(args.arguments))
        )
        print(_json(result))
        return 0
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, OverflowError) as e:
        print(_json(_error(e)), file=sys.stderr if args.mcp else sys.stdout)
        return 2
