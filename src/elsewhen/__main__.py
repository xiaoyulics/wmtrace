"""Explore the futures a model could have taken."""

import argparse
import json
from pathlib import Path
import sys
import webbrowser

from wmtrace.agent import exchange

from . import __version__
from .catalog import MAX_BYTES, evidence, inspect_case, load_case, render, verify
from .protocol import Reader, SCHEMA


def _print(obj):
    print(json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")), flush=True)


def _parser():
    parser = argparse.ArgumentParser(prog="elsewhen", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="build the offline Observatory")
    demo.add_argument("-o", "--output", type=Path, default=Path("elsewhen.html"))
    demo.add_argument("--open", action="store_true", help="launch the local file in your browser")
    mode = demo.add_mutually_exclusive_group()
    mode.add_argument(
        "--panel", action="store_true", help="include every trial of the 768-trial study"
    )
    mode.add_argument("--input", type=Path, help="one exported case JSON or an array of cases")
    commands.add_parser("list", help="list all curated cases")
    for name, note in (
        ("inspect", "get a pair of observations"),
        ("export", "save a view or evidence"),
    ):
        cmd = commands.add_parser(name, help=note)
        cmd.add_argument("id")
        cmd.add_argument("--lag", type=int, default=None)
        if name == "export":
            cmd.add_argument(
                "--evidence", action="store_true", help="save underlying evidence instead of a view"
            )
            cmd.add_argument("-o", "--output", type=Path, required=True)
    comp = commands.add_parser("compare", help="compare interventions in the same recorded context")
    comp.add_argument("left")
    comp.add_argument("right")
    twins = commands.add_parser("twins", help="find interventions producing the same observed IDs")
    twins.add_argument("id")
    twins.add_argument("--through", type=int)
    check = commands.add_parser("verify", help="check bundled evidence and replay simulations")
    check.add_argument(
        "--full", action="store_true", help="also verify all 768 Watermark Lab trials"
    )
    check.add_argument(
        "--check-noise", action="store_true", help="regenerate curated model draws with PyTorch"
    )
    batch = commands.add_parser("scale", help="validate batch captures and visualize propagation")
    batch.add_argument(
        "paths", nargs="*", type=Path, help="JSONL captures, default is the bundled field study"
    )
    batch.add_argument("--html", type=Path)
    batch.add_argument("--csv", type=Path)
    batch.add_argument("--report", type=Path)
    agent = commands.add_parser("agent", help="serve read-only tools or call one with JSON")
    source = agent.add_mutually_exclusive_group()
    source.add_argument("--field", action="store_true", help="add the bundled field study")
    source.add_argument(
        "--scale", type=Path, action="append", help="add a model batch file, repeatable"
    )
    mode = agent.add_mutually_exclusive_group()
    for flag in ("mcp", "jsonl", "schema"):
        mode.add_argument("--" + flag, action="store_true")
    agent.add_argument("tool", nargs="?")
    agent.add_argument("arguments", nargs="?", default="{}")
    commands.add_parser("watermark", help="open the wmtrace CLI, including live inference")
    commands.add_parser("atlas", help="inspect the distribution of alternative continuations")
    return parser


def _run(args):
    cmd = args.command
    if cmd == "demo":
        data = None
        if args.input:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("choose different input and output files")
            if args.input.stat().st_size > MAX_BYTES:
                raise ValueError("input exceeds 8 MiB")
            data = json.loads(args.input.read_text(encoding="utf-8"))
            if type(data) not in (list, dict):
                raise ValueError("expected a case or list of cases")
        args.output.write_text(render(data, panel=args.panel), encoding="utf-8")
        print(args.output.resolve().as_uri())
        if args.open:
            webbrowser.open(args.output.resolve().as_uri())
        return 0
    if cmd == "export":
        if args.evidence:
            if args.lag is not None:
                raise ValueError("evidence covers the whole recording. Omit --lag")
            obj = evidence(args.id)
        else:
            obj = load_case(args.id)
            if args.lag is not None:
                inspect_case(args.id, args.lag)
                obj["lag"] = args.lag
        args.output.write_text(
            json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        _print(dict(path=str(args.output), id=args.id, evidence=args.evidence))
        return 0
    if cmd == "scale":
        from .field import Field, bundled_paths

        args.paths = args.paths or bundled_paths()

        outputs = [p.resolve() for p in (args.html, args.report, args.csv) if p]
        if len(set(outputs)) != len(outputs) or set(outputs).intersection(
            p.resolve() for p in args.paths
        ):
            raise ValueError("choose distinct output paths separate from the recordings")
        field = Field(args.paths)
        field.write(html=args.html, report=args.report, table=args.csv)
        _print(field.summary())
        return 0
    if getattr(args, "field", False):
        from .field import bundled_paths

        args.scale = bundled_paths()
    reader = Reader(scale=getattr(args, "scale", None))
    if cmd == "verify":
        result = verify(full=args.full, check_noise=args.check_noise)
    elif cmd == "list":
        result = reader.call("list_cases", {})
    elif cmd == "inspect":
        result = inspect_case(args.id, args.lag if args.lag is not None else 0)
    elif cmd == "compare":
        result = reader.call("compare_cases", {"left": args.left, "right": args.right})
    elif cmd == "twins":
        req = dict(id=args.id)
        if args.through is not None:
            req["through"] = args.through
        result = reader.call("find_twins", req)
    else:
        if args.tool and (args.schema or args.jsonl or args.mcp):
            raise ValueError("choose a transport or a single tool")
        if args.mcp:
            from wmtrace.agent_stdio import serve

            return serve(reader)
        if args.jsonl:
            for line in sys.stdin:
                if line.strip():
                    reply = exchange(reader, line)
                    if "error" in reply:
                        reply["schema"] = SCHEMA
                    _print(reply)
            return 0
        if args.schema:
            result = dict(schema=SCHEMA, tools=reader.tools())
        else:
            result = reader.call(args.tool or "list_cases", json.loads(args.arguments))
    _print(result)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("watermark", "atlas"):
        from wmtrace.__main__ import main as wmtrace

        return wmtrace(argv[1:] if argv[0] == "watermark" else argv)
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        ImportError,
        OverflowError,
        RecursionError,
    ) as exc:
        print(
            json.dumps(dict(schema=SCHEMA, error=str(exc))),
            file=sys.stderr if getattr(args, "mcp", False) else sys.stdout,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
