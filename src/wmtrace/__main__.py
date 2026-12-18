"""Record and fork watermark sampling paths, replay traces, and audit detector scores."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from . import Plan, Trace, __version__, audit_policy, audit_scores, demo, render_html, run


def _rows(stream):
    for i, line in enumerate(stream, 1):
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError as e:
                raise ValueError(f"invalid JSON at line {i}") from e


def _time_commands(commands):
    record = commands.add_parser(
        "record",
        help="record a real CPU generation with a public demo key",
        description="Defaults are bias 2.0, temperature 0.8, top-k 40 and top-p 0.95. "
        "The JSON contains prompt text and per-token evidence.",
    )
    record.add_argument("--prompt", help="one user message (default: the star story)")
    record.add_argument(
        "--seed", type=int, default=2026, help="shared Gumbel stream seed (default 2026)"
    )
    record.add_argument(
        "--capacity",
        type=int,
        default=64,
        help="retained candidates per color (default 64, up to 256)",
    )
    record.add_argument(
        "--atlas",
        action="store_true",
        help="also run the five branch presets at each step for offline inspection (slower)",
    )
    fork = commands.add_parser(
        "fork",
        help="keep a prefix and generate a new suffix with shared noise",
        description="Keep all steps before --at and regenerate from that step. "
        "Without overrides the default preset turns off the watermark. "
        "When specifying a custom policy, omitted fields inherit their recorded values.",
    )
    fork.add_argument("--at", required=True, type=int, help="zero-based first step to change")
    fork.add_argument(
        "--mode",
        choices=("off", "pulse", "strong", "cold", "force"),
        help="choose a preset instead of policy overrides. Default off removes bias, pulse removes it once, strong sets bias 3.6, cold sets temperature 0.35, force selects an alternate candidate",
    )
    fork.add_argument(
        "--once",
        action="store_true",
        help="resume the original policy after the first changed step",
    )
    fork.add_argument(
        "--force", type=int, metavar="ID", help="pin the first token to a retained candidate ID"
    )
    for parser, filename in ((record, "session.time.json"), (fork, "child.time.json")):
        parser.add_argument(
            "-o",
            "--output",
            type=Path,
            default=Path(filename),
            help=f"output recording (default {filename})",
        )
        parser.add_argument(
            "--steps",
            type=int,
            default=96 if parser is record else None,
            help="maximum new tokens, stopping at EOS "
            + ("(default 96)" if parser is record else "(default remaining length)"),
        )
        parser.add_argument("--bias", type=float, help="green bias in [0,8]")
        parser.add_argument("--temperature", type=float, help="temperature in [0.1,3]")
        parser.add_argument(
            "--top-k", type=int, help="number of candidates, up to the retained capacity"
        )
        parser.add_argument("--top-p", type=float, help="nucleus cutoff in (0,1]")
    verify = commands.add_parser(
        "verify", help="replay every recorded decision without loading weights"
    )
    verify.add_argument(
        "--model",
        action="store_true",
        help="also recompute model logits, retained rows and decoded text",
    )
    debug = commands.add_parser("debug", help="export offline debugger HTML or serve it locally")
    debug.add_argument(
        "input", nargs="?", type=Path, help="recording JSON (default bundled example)"
    )
    debug.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("debugger.html"),
        help="offline HTML output (default debugger.html)",
    )
    debug.add_argument(
        "--compare", type=Path, help="embed a direct child recording in the offline report"
    )
    debug.add_argument("--lang", choices=("en", "zh"), default="en", help="initial language")
    debug.add_argument(
        "--live",
        action="store_true",
        help="start the local real-model server instead of writing HTML",
    )
    debug.add_argument(
        "--port", type=int, default=8765, help="local port for --live (default 8765, 0 for auto)"
    )
    for parser in (fork, verify):
        parser.add_argument("input", type=Path, help="recording JSON")
    debug.add_argument(
        "--open", action="store_true", help="open a browser after starting the local server"
    )
    for parser in (record, fork, verify, debug):
        parser.add_argument(
            "--snapshot",
            type=Path,
            help="local pinned SmolLM2 snapshot for offline model execution",
        )


def _intervention(args, tape, overrides):
    from .race import Policy
    from .time import preset

    if not 0 <= args.at < len(tape["steps"]):
        raise ValueError("step is outside the recording (indices start at 0)")
    step = tape["steps"][args.at]
    if args.mode and overrides:
        raise ValueError("choose --mode or policy overrides")
    if args.force is not None:
        if args.mode not in (None, "force"):
            raise ValueError("--force ID cannot be combined with this mode")
        if args.force not in {r[0] for r in step["rows"]}:
            raise ValueError("--force needs a candidate ID retained at this step")
    if overrides or args.force is not None:
        policy = replace(Policy(**step["policy"]), **overrides)
        if policy.top_k > tape["capacity"]:
            raise ValueError("top_k exceeds recorded capacity")
        return policy, args.once or not overrides, args.force
    policy, once, force = preset(tape, args.at, args.mode or "off")
    return policy, once or args.once, force


def _time_run(args):
    from .race import Policy
    from .time import DEFAULT_PROMPT, TimeMachine, build_atlas, load_tape, replay, save_tape

    source = getattr(args, "input", None)
    if args.command == "debug":
        from .studio import load_example, render_debugger, serve

        tape = load_tape(source) if source else load_example()
        if args.live:
            if not 0 <= args.port <= 65535:
                raise ValueError("port must be in 0..65535")
            if args.compare:
                raise ValueError("use --compare with offline export")
            serve(
                tape, lang=args.lang, snapshot=args.snapshot, port=args.port, open_browser=args.open
            )
            return 0
        if args.open:
            raise ValueError("use --live with --open")
        if args.snapshot:
            raise ValueError("use --live with --snapshot for model-backed debugging")
        if source and source.resolve() == args.output.resolve():
            raise ValueError("choose a different output path from the recording")
        if args.compare and args.compare.resolve() == args.output.resolve():
            raise ValueError("choose a different output path from the comparison")
        options = dict(lang=args.lang)
        if args.compare:
            options["comparison"] = load_tape(args.compare)
        args.output.write_text(render_debugger(tape, **options), encoding="utf-8")
    elif args.command == "verify":
        if args.snapshot and not args.model:
            raise ValueError("use --model to verify against a snapshot")
        tape = load_tape(source)
        report = TimeMachine(args.snapshot).verify(tape) if args.model else replay(tape)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    else:
        if args.steps is not None and not 1 <= args.steps <= 2048:
            raise ValueError("--steps must be in 1..2048")
        overrides = {
            name: getattr(args, name)
            for name in ("bias", "temperature", "top_k", "top_p")
            if getattr(args, name) is not None
        }
        if source:
            if source.resolve() == args.output.resolve():
                raise ValueError("choose a different output path from the parent recording")
            tape = load_tape(source)
            policy, once, force = _intervention(args, tape, overrides)
            tape = TimeMachine(args.snapshot).fork(
                tape, args.at, policy=policy, steps=args.steps, once=once, force=force
            )
        else:
            policy = Policy(**overrides)
            if not policy.top_k <= args.capacity <= 256:
                raise ValueError("choose a per-color capacity between top_k and 256")
            if not 0 <= args.seed < 2**53 or (args.prompt is not None and not args.prompt.strip()):
                raise ValueError("use a nonempty prompt and a seed in [0,2**53)")
            machine = TimeMachine(args.snapshot)
            tape = machine.record(
                args.prompt or DEFAULT_PROMPT,
                steps=args.steps,
                seed=args.seed,
                capacity=args.capacity,
                policy=policy,
            )
            if args.atlas:

                def progress(done, total):
                    print(f"Atlas {done}/{total}", file=sys.stderr, flush=True)

                tape = build_atlas(machine, tape, progress=progress)
        save_tape(tape, args.output)
    print(args.output)
    return 0


def main(argv=None):
    root = argparse.ArgumentParser(prog="wmtrace", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    from .arena_web import add_commands, run_command
    from . import pulse_cli, study_cli, agent

    from . import atlas_cli, qwen_tools, evidence, protocol_cli

    check = commands.add_parser(
        "verify-brief", help="Rebuild a research brief from its pinned study and verify all claims"
    )
    check.add_argument("manifest", type=Path)
    check.add_argument("--html", type=Path, help="also compare the rendered HTML byte for byte")
    check.add_argument("--study", type=Path)
    check.add_argument("--bank", type=Path)
    qwen_tools.add_commands(commands)
    evidence.add_commands(commands)
    protocol_cli.add_commands(commands)
    agent.add_command(commands)
    atlas_cli.add_command(commands)

    add_commands(commands)
    pulse_cli.add_commands(commands)
    study_cli.add_commands(commands)
    _time_commands(commands)
    lab = commands.add_parser("demo", help="build the interactive demo without model weights")
    lab.add_argument("--insert", default=19, type=int)
    lab.add_argument("--trace", type=Path, help="also export one fixed splice as a portable trace")
    view = commands.add_parser("view", help="render a trace locally")
    view.add_argument("input", type=Path)
    for sub in (lab, view):
        sub.add_argument("-o", "--output", type=Path, default=Path("wmtrace.html"))
        sub.add_argument("--lang", choices=["en", "zh"], default="en")
    replay = commands.add_parser("replay", help="rescan one wmtrace/1 JSON file")
    replay.add_argument("input", type=Path)
    replay.add_argument(
        "--widths", type=int, nargs="*", help="override widths, omit values for full text only"
    )
    replay.add_argument("--deduplicate", action=argparse.BooleanOptionalAction, default=None)
    audit = commands.add_parser("audit", help="audit a frozen threshold or a joint decision")
    audit.add_argument("input", help="JSONL file or - for stdin")
    rule = audit.add_mutually_exclusive_group(required=True)
    rule.add_argument("--threshold", type=float)
    rule.add_argument(
        "--policy", type=Path, help="JSON object with thresholds and optional min_hits"
    )
    audit.add_argument("--target", type=float, default=0.01)
    audit.add_argument("--confidence", type=float, default=0.95)
    audit.add_argument(
        "--require-target", action="store_true", help="exit 1 for insufficient evidence"
    )
    args = root.parse_args(argv)
    if args.command in ("provenance", "protocol", "dispute"):
        try:
            return protocol_cli.run(args)
        except (ValueError, OSError, TypeError, KeyError, IndexError, EOFError, RuntimeError) as exc:
            root.error(str(exc))
    if args.command in ("evidence", "frontier"):
        try:
            return evidence.run_command(args)
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            IndexError,
            EOFError,
            RuntimeError,
            OverflowError,
        ) as e:
            root.error(str(e))
    if args.command in ("methods", "qwen"):
        try:
            return qwen_tools.run_command(args)
        except (ValueError, OSError, TypeError, KeyError, IndexError, EOFError, RuntimeError) as e:
            root.error(str(e))
    if args.command == "verify-brief":
        from .brief import verify_brief

        try:
            print(
                json.dumps(
                    verify_brief(args.manifest, study=args.study, bank=args.bank, html=args.html),
                    sort_keys=True,
                )
            )
            return 0
        except (ValueError, OSError, TypeError, KeyError, RuntimeError) as e:
            root.error(str(e))
    if args.command == "atlas":
        try:
            return atlas_cli.run_command(args)
        except (ValueError, OSError, TypeError, KeyError, RuntimeError, ImportError) as e:
            root.error(str(e))
    if args.command == "agent":
        return agent.run_command(args)
    try:
        if args.command in (
            "arena",
            "compare",
            "verify-arena",
            "pulse",
            "verify-pulse",
            "study",
            "verify-study",
        ):
            try:
                if args.command in ("study", "verify-study"):
                    return study_cli.run_command(args)
                if args.command in ("pulse", "verify-pulse"):
                    return pulse_cli.run_command(args)
                return run_command(args)
            except ImportError as e:
                root.error(
                    f"{e}. For local inference install wmtrace[hf] and any plugin dependencies"
                )
            except (KeyError, IndexError, RuntimeError, AttributeError) as e:
                root.error(f"cannot run comparison: {e}")
        if args.command in ("record", "fork", "verify", "debug"):
            try:
                return _time_run(args)
            except ImportError as e:
                root.error(f"{e}. Model-backed commands require the wmtrace[hf] extra")
            except (AttributeError, IndexError, KeyError, RuntimeError, StopIteration) as e:
                root.error(f"cannot process recording: {e}")
        if args.command in ("demo", "view"):
            if args.command == "demo":
                if args.trace and args.output.resolve() == args.trace.resolve():
                    raise ValueError("choose different HTML and trace paths")
                html = render_html(lang=args.lang, insert=args.insert)
                if args.trace:
                    demo(args.insert).save(args.trace)
            else:
                if args.input.resolve() == args.output.resolve():
                    raise ValueError("choose an HTML output different from the input")
                html = render_html(Trace.load(args.input), lang=args.lang)
            args.output.write_text(html, encoding="utf-8")
            print(args.output)
            return 0
        if args.command == "replay":
            t = Trace.load(args.input)
            saved = Plan(**t.metadata.get("replay_plan", {}))
            plan = Plan(
                saved.widths if args.widths is None else args.widths,
                saved.deduplicate if args.deduplicate is None else args.deduplicate,
            )
            result = run(t, plan)
        else:
            options = dict(target=args.target, confidence=args.confidence)
            if args.policy:
                config = json.loads(args.policy.read_text("utf-8"))
                if not isinstance(config, dict):
                    raise ValueError("expected a policy object")
                fn = audit_policy
                policy = config.get("policy", config)
                if not isinstance(policy, dict) or not set(policy) <= {"thresholds", "min_hits"}:
                    raise ValueError("expected thresholds and optional min_hits")
                options.update(policy)
            else:
                fn = audit_scores
                options.update(threshold=args.threshold)
            if args.input == "-":
                result = fn(_rows(sys.stdin), **options)
            else:
                with open(args.input, encoding="utf-8") as f:
                    result = fn(_rows(f), **options)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(
            args.command == "audit" and args.require_target and not result["supports_target"]
        )
    except (OSError, TypeError, ValueError, OverflowError) as e:
        root.error(str(e))


if __name__ == "__main__":
    sys.exit(main())
