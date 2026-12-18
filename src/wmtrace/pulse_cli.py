"""Generate or inspect a one-step watermark intervention from the command line."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

from .arena import SCHEMA as ARENA_SCHEMA, load_arena, verify_arena
from .arena_web import registry
from .time import SCHEMA as TIME_SCHEMA, replay


def add_commands(commands):
    pulse = commands.add_parser(
        "pulse",
        help="switch algorithms for one token and measure downstream changes",
        description="Fork a recorded path with the same prompt and shared draws. "
        "Only the first decision uses the target algorithm. Both paths then follow "
        "the original schedule, each on its own generated history.",
    )
    pulse.add_argument(
        "input", type=Path, nargs="?", help="Arena or Time Machine JSON (default bundled Arena)"
    )
    pulse.add_argument(
        "--at", type=int, default=11, help="zero-based generated token index (default 11)"
    )
    pulse.add_argument(
        "--horizon", type=int, default=32, help="steps including the switch (default 32)"
    )
    pulse.add_argument(
        "--source",
        metavar="ID",
        help="source algorithm (default kgw in Arena, inferred in Time Machine)",
    )
    pulse.add_argument(
        "--target", metavar="ID", help="replacement for one step (default plain, or kgw for plain)"
    )
    model = pulse.add_mutually_exclusive_group()
    model.add_argument(
        "--snapshot", type=Path, help="local snapshot for the default smol-135m model"
    )
    model.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ID=PATH",
        help="select one recorded model and its local HF directory",
    )
    pulse.add_argument(
        "--template",
        choices=("auto", "raw", "chat"),
        default="auto",
        help="prompt mode for --model (default auto)",
    )
    pulse.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="ID=MODULE:FUNCTION",
        help="register a trusted local watermark function (repeatable)",
    )
    pulse.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("run.pulse.json"),
        help="paired recording (default run.pulse.json)",
    )
    verify = commands.add_parser(
        "verify-pulse", help="replay an intervention and print its paired summary"
    )
    verify.add_argument("input", type=Path, help="pulse JSON")
    verify.add_argument(
        "--noise", action="store_true", help="regenerate the full CPU random fields with PyTorch"
    )
    for parser in (pulse, verify):
        parser.add_argument("--html", type=Path, help="also write a portable interactive replay")


def _parent(path):
    if path is None:
        return load_arena()
    data = json.loads(path.read_text(encoding="utf-8"))
    schema = data.get("schema") if isinstance(data, dict) else None
    if schema == ARENA_SCHEMA:
        verify_arena(data)
    elif schema == TIME_SCHEMA:
        replay(data)
    else:
        raise ValueError("expected an Arena or Time Machine recording")
    return data


def _generate(args):
    if args.at < 0 or args.horizon < 1:
        raise ValueError("use a zero-based --at and a positive --horizon")
    if not args.model and args.template != "auto":
        raise ValueError("--template requires --model ID=PATH")
    if len(args.model) > 1:
        raise ValueError("each pulse uses one model. Pass a single --model ID=PATH")
    parent = _parent(args.input)
    source = args.source
    if parent["schema"] == TIME_SCHEMA:
        if args.at >= len(parent["steps"]):
            raise ValueError("step is outside the recording (indices start at 0)")
        recorded = "kgw" if parent["steps"][args.at]["policy"]["bias"] else "plain"
        if source is not None and source != recorded:
            raise ValueError(f"the recorded source at this step is {recorded}")
        source = recorded
    elif source is None:
        source = "kgw"
    target = args.target if args.target is not None else ("kgw" if source == "plain" else "plain")
    lab = registry(args)
    return lab.intervene(
        parent,
        model=next(iter(lab.models)),
        source=source,
        target=target,
        at=args.at,
        horizon=args.horizon,
    )


def run_command(args):
    from .pulse import pulse_summary, save_pulse, verify_pulse

    paths = [p.resolve() for p in (args.input, args.html, getattr(args, "output", None)) if p]
    for a, b in combinations(paths, 2):
        if a == b or (a.exists() and b.exists() and a.samefile(b)):
            raise ValueError("choose distinct paths for the recording, output JSON and HTML")
    if args.command == "pulse":
        report = _generate(args)
        save_pulse(report, args.output)
        print(args.output)
    else:
        report = json.loads(args.input.read_text(encoding="utf-8"))
        checks = verify_pulse(report, check_noise=args.noise)
        setup = {key: report[key] for key in ("model", "seed", "source", "target", "at", "horizon")}
        result = dict(setup=setup, checks=checks, summary=pulse_summary(report))
        print(json.dumps(result, indent=2, allow_nan=False))
    if args.html:
        from .pulse_web import render_pulse

        args.html.write_text(render_pulse(report), encoding="utf-8")
        if args.command == "pulse":
            print(args.html)
    return 0
