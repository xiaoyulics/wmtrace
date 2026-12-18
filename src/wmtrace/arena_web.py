"""Offline HTML, trusted local registrations and CLI for model comparisons."""

from __future__ import annotations

import json
from pathlib import Path

from .arena import Arena, DEFAULT_MODEL, load_arena, save_arena, verify_arena, paired_summary
from .pulse_web import workspace
from .time import DEFAULT_PROMPT, _json

ROOT = Path(__file__).parent


def render_arena(report, *, fork=False):
    """Return a portable, network-disabled English comparison workbench."""
    verify_arena(report)
    return _page(report, None, None, fork=fork)


def _page(report, arena, auth, *, fork=False):
    catalog = arena.catalog() if arena is not None else None
    payload = _json(dict(report=report, catalog=catalog, auth=auth, startFork=fork)).replace(
        "<", r"\u003c"
    )
    return (
        (ROOT / "arena.html")
        .read_text("utf-8")
        .replace("__CONNECT__", "'self'" if auth else "'none'")
        .replace("__STYLE__", (ROOT / "arena.css").read_text("utf-8"))
        .replace("__SCRIPT__", (ROOT / "arena.js").read_text("utf-8"))
        .replace("__PULSE__", workspace(report, arena))
        .replace("__DATA__", payload)
    )


def _request(arena, body):
    # Only select registered objects. Never accept modules, filenames, devices,
    # remote model IDs, serialized Python objects or executable code over HTTP.
    keys = {
        "action",
        "prompt",
        "models",
        "algorithms",
        "steps",
        "seed",
        "temperature",
        "top_k",
        "top_p",
    }
    if set(body) != keys:
        raise ValueError("expected comparison fields only")
    prompt = body["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2048:
        raise ValueError("enter a prompt of 1–2048 characters")
    models, algs, steps = body["models"], body["algorithms"], body["steps"]
    if (
        not isinstance(models, list)
        or not 1 <= len(models) <= 4
        or not isinstance(algs, list)
        or not 2 <= len(algs) <= 8
    ):
        raise ValueError("select 1–4 models and 2–8 algorithms")
    if (
        type(steps) is not int
        or not 1 <= steps <= 128
        or type(body["top_k"]) is not int
        or not 1 <= body["top_k"] <= 64
    ):
        raise ValueError("choose 1–128 steps and top-k from 1 to 64")
    if steps * len(models) * len(algs) ** 2 > 4096:
        raise ValueError(
            "experiment too large for the browser. Reduce the number of steps or use wmtrace compare"
        )
    return arena.compare(**{k: v for k, v in body.items() if k != "action"})


def serve_arena(
    arena, *, report=None, port=8766, open_browser=False, snapshot=None, fork=False, study=False
):
    """Serve a Python registry on loopback alongside the original debugger."""
    from .studio import load_example, serve

    return serve(
        load_example(),
        snapshot=snapshot,
        port=port,
        open_browser=open_browser,
        arena=arena,
        arena_report=report,
        home="/study" if study else "/arena#fork" if fork else "/arena",
    )


def add_commands(commands):
    compare = commands.add_parser(
        "compare", help="run algorithms and models with shared Gumbel noise"
    )
    compare.add_argument("--prompt", default=DEFAULT_PROMPT)
    compare.add_argument("--steps", type=int, default=48)
    compare.add_argument("--seed", type=int, default=2026)
    compare.add_argument("--temperature", type=float, default=0.8)
    compare.add_argument("--top-k", type=int, default=40)
    compare.add_argument("--top-p", type=float, default=0.95)
    compare.add_argument(
        "--algorithms", nargs="+", metavar="ID", help="ordered subset of registered algorithms"
    )
    compare.add_argument("-o", "--output", type=Path, default=Path("experiment.arena.json"))
    compare.add_argument("--html", type=Path, help="also write portable HTML")
    view = commands.add_parser("arena", help="open a model and algorithm comparison")
    view.add_argument(
        "input", type=Path, nargs="?", help="JSON report (default bundled two-model recording)"
    )
    view.add_argument("--live", action="store_true", help="enable new experiments on this machine")
    view.add_argument("--open", action="store_true")
    landing = view.add_mutually_exclusive_group()
    landing.add_argument(
        "--study", action="store_true", help="open the propagation study in live mode"
    )
    landing.add_argument(
        "--fork", action="store_true", help="start the workbench at a one-step fork"
    )
    view.add_argument("--port", type=int, default=8766)
    view.add_argument("-o", "--output", type=Path, default=Path("arena.html"))
    verify = commands.add_parser("verify-arena", help="replay a saved comparison")
    verify.add_argument("input", type=Path, nargs="?")
    verify.add_argument(
        "--noise",
        action="store_true",
        help="regenerate and verify full per-step noise fields with PyTorch",
    )
    for p in (compare, view):
        p.add_argument(
            "--snapshot", type=Path, help="include the pinned 135M model from a local snapshot"
        )
        p.add_argument(
            "--model",
            metavar="ID=PATH",
            action="append",
            default=[],
            help="register a local HF model directory (repeatable)",
        )
        p.add_argument(
            "--template",
            choices=["auto", "raw", "chat"],
            default="auto",
            help="prompt mode for --model",
        )
        p.add_argument(
            "--plugin",
            metavar="ID=MODULE:FUNCTION",
            action="append",
            default=[],
            help="import a trusted Python module or .py file (repeatable)",
        )


def _split(spec):
    name, eq, value = spec.partition("=")
    if not eq or not value:
        raise ValueError("expected name=value")
    return name, value


def registry(args):
    from .algorithms import load_plugin
    from .engine import Engine
    from .models import HFEngine

    models = {}
    if args.snapshot or not args.model:
        models[DEFAULT_MODEL] = lambda: Engine(args.snapshot)
    for spec in args.model:
        name, path = _split(spec)
        if name in models:
            raise ValueError("duplicate model ID")
        root = Path(path).expanduser()
        if not root.is_dir():
            raise ValueError(f"model directory not found: {root}")
        models[name] = lambda root=root: HFEngine(root, template=args.template)
    lab = Arena(models)
    for spec in args.plugin:
        name, value = _split(spec)
        lab.register(name, load_plugin(value))
    return lab


def run_command(args):
    if args.command == "arena":
        if (
            args.input is not None
            and not args.live
            and args.input.resolve() == args.output.resolve()
        ):
            raise ValueError("choose an output path different from the recording")
        if args.study and not args.live:
            raise ValueError(
                "use --study with --live, or use verify-study --html for an offline study"
            )
        report = load_arena(args.input)
        if args.live:
            serve_arena(
                registry(args),
                report=report,
                port=args.port,
                open_browser=args.open,
                snapshot=args.snapshot,
                fork=args.fork,
                study=args.study,
            )
            return 0
        if args.open or args.snapshot or args.model or args.plugin:
            raise ValueError("use --live for local model and plugin registration or --open")
        args.output.write_text(render_arena(report, fork=args.fork), encoding="utf-8")
        print(args.output)
    elif args.command == "verify-arena":
        report = load_arena(args.input)
        checks = verify_arena(report, check_noise=args.noise)
        summary = {m["id"]: paired_summary(report, model=m["id"]) for m in report["models"]}
        print(json.dumps(dict(checks=checks, summary=summary), indent=2))
    else:
        if args.html and args.html.resolve() == args.output.resolve():
            raise ValueError("choose distinct HTML and JSON output files")
        report = registry(args).compare(
            args.prompt,
            algorithms=args.algorithms,
            steps=args.steps,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        save_arena(report, args.output)
        print(args.output)
        if args.html:
            args.html.write_text(render_arena(report), encoding="utf-8")
            print(args.html)
    return 0
