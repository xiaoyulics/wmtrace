"""Run a planned grid of one-step interventions and export linked curve estimates."""

from __future__ import annotations

import csv
from itertools import combinations
import json
from pathlib import Path
import sys

from .arena_web import registry


def add_commands(commands):
    run = commands.add_parser(
        "study",
        help="run a grid of one-step forks on registered models",
        description="Read a JSON plan and generate paired paths for each model, prompt, seed, "
        "fork position and target. Positions are zero-based. Progress goes to stderr.",
    )
    run.add_argument("input", type=Path, metavar="PLAN", help="JSON plan, e.g. examples/study.json")
    run.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data.study.json.gz"),
        help="study recording (default data.study.json.gz)",
    )
    run.add_argument(
        "--resume",
        type=Path,
        metavar="DIR",
        help="checkpoint completed cells in DIR and reuse matching cells on restart",
    )
    run.add_argument("--snapshot", type=Path, help="local snapshot for smol-135m")
    run.add_argument(
        "--model",
        metavar="ID=PATH",
        action="append",
        default=[],
        help="register a local HF model directory (repeatable)",
    )
    run.add_argument(
        "--template",
        choices=("auto", "raw", "chat"),
        default="auto",
        help="prompt mode for --model (default auto)",
    )
    run.add_argument(
        "--plugin",
        metavar="ID=MODULE:FUNCTION",
        action="append",
        default=[],
        help="import a trusted Python module or .py file (repeatable)",
    )
    verify = commands.add_parser(
        "verify-study", help="check a study and reopen its curves or individual forks"
    )
    verify.add_argument("input", type=Path, nargs="?", help="recording (default bundled study)")
    verify.add_argument(
        "--noise", action="store_true", help="also regenerate the shared CPU fields with PyTorch"
    )
    verify.add_argument(
        "--trial", type=int, metavar="INDEX", help="zero-based index from a curve row"
    )
    verify.add_argument(
        "-o",
        "--pulse",
        type=Path,
        metavar="FILE",
        help="save the trial selected by --trial as pulse JSON",
    )
    for parser in (run, verify):
        parser.add_argument(
            "--html", type=Path, help="write the full interactive study for offline use"
        )
        parser.add_argument(
            "--csv", type=Path, help="write curve estimates and contributing trial indices"
        )
        g = parser.add_argument_group("curve options for --csv")
        model_option = ["--filter-model"] if parser is run else ["--filter-model", "--model"]
        g.add_argument(*model_option, metavar="ID", help="limit estimates to a recorded model")
        p = g.add_mutually_exclusive_group()
        p.add_argument("--prompt-index", type=int, help="zero-based index in the plan's prompts")
        p.add_argument("--prompt", help="exact prompt text")
        g.add_argument("--seed", type=int, help="one generation seed from the plan")
        g.add_argument("--at", type=int, help="one zero-based fork position from the plan")
        g.add_argument(
            "--metric",
            choices=("different", "tv", "remaining"),
            help="token disagreement (default), total variation or any disagreement from this lag on",
        )
        g.add_argument(
            "--conditional", action="store_true", default=None, help="require a first-token change"
        )
        g.add_argument(
            "--complete",
            action="store_true",
            default=None,
            help="use the same full-window pairs at every lag within a curve",
        )
        g.add_argument(
            "--reference",
            metavar="TARGET",
            help="estimate matched differences from this one-step target",
        )
        g.add_argument(
            "--cluster", choices=("seed", "prompt"), help="bootstrap unit (default seed)"
        )
        g.add_argument("--reps", type=int, help="number of bootstrap replicates (default 1000)")
        g.add_argument(
            "--bootstrap-seed", type=int, help="positive uint32 for resampling (default 2026)"
        )


def _check_paths(args):
    outputs = [args.html, args.csv, getattr(args, "output", None), getattr(args, "pulse", None)]
    resume = getattr(args, "resume", None)
    paths = [p.resolve() for p in [args.input, *outputs, resume] if p]
    for a, b in combinations(paths, 2):
        if a == b or (a.exists() and b.exists() and a.samefile(b)):
            raise ValueError("choose distinct paths for inputs, outputs and checkpoint directory")
    for plugin in getattr(args, "plugin", ()):
        source = plugin.partition("=")[2].rpartition(":")[0]
        if source.endswith(".py"):
            file = Path(source).expanduser()
            if file.exists() and any(p and p.exists() and p.samefile(file) for p in outputs):
                raise ValueError("choose an output file different from the plugin")
    for output in outputs:
        if output is None:
            continue
        if output.is_dir() or not output.parent.is_dir():
            raise ValueError(f"choose an output file in an existing directory: {output}")
        if resume and output.resolve().parent == resume.resolve():
            name = output.resolve().name
            if name == "manifest.json" or (name.startswith("cell-") and name.endswith(".json.gz")):
                raise ValueError("choose an output path outside the checkpoint files")


def _options(args, plan):
    prompt = args.prompt
    if args.prompt_index is not None:
        if not 0 <= args.prompt_index < len(plan["prompts"]):
            raise ValueError("--prompt-index is outside the plan (indices start at 0)")
        prompt = plan["prompts"][args.prompt_index]
    selected = dict(
        model=args.filter_model,
        prompt=prompt,
        seed=args.seed,
        at=args.at,
        metric=args.metric,
        conditional=args.conditional,
        complete=args.complete,
        reference=args.reference,
        cluster=args.cluster,
        reps=args.reps,
        random_seed=args.bootstrap_seed,
    )
    if not args.csv:
        if any(v is not None for v in selected.values()):
            raise ValueError("curve options require --csv FILE")
        return None
    for key, field in (
        ("model", "models"),
        ("prompt", "prompts"),
        ("seed", "seeds"),
        ("at", "positions"),
        ("reference", "targets"),
    ):
        if selected[key] is not None and selected[key] not in plan[field]:
            raise ValueError(f"{key} is absent from the plan's {field}")
    if args.reference and len(plan["targets"]) < 2:
        raise ValueError("--reference requires at least two one-step targets")
    if args.reps is not None and args.reps < 1:
        raise ValueError("--reps must be positive")
    if args.bootstrap_seed is not None and not 1 <= args.bootstrap_seed < 2**32:
        raise ValueError("--bootstrap-seed must be in [1, 2**32)")
    defaults = dict(
        metric="different",
        conditional=False,
        complete=False,
        cluster="seed",
        reps=1000,
        random_seed=2026,
    )
    return {k: defaults.get(k) if v is None else v for k, v in selected.items()}


def _export(study, options, path):
    from .curves import curves

    rows = curves(study, **options)
    settings = options.copy()
    prompt = settings.pop("prompt")
    settings["prompt_index"] = (
        study["plan"]["prompts"].index(prompt) if prompt is not None else None
    )
    settings["bootstrap_seed"] = settings.pop("random_seed")
    settings["source"] = study["plan"]["source"]
    settings["horizon"] = study["plan"]["horizon"]
    columns = [
        "target",
        "lag",
        "estimate",
        "low",
        "high",
        "n",
        "clusters",
        "status",
        "valid_reps",
        *settings,
        "indices",
        "reference_indices",
    ]
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, columns)
        writer.writeheader()
        for row in rows:
            record = {**settings, **row}
            for field in ("indices", "reference_indices"):
                record[field] = json.dumps(row[field], separators=(",", ":"))
            writer.writerow({k: record[k] for k in columns})


def _progress(completed, total):
    print(f"Study cells {completed}/{total}", file=sys.stderr, flush=True)


def run_command(args):
    from .study import load_study, run_study, save_study, validate_plan, verify_study

    _check_paths(args)
    generating = args.command == "study"
    if generating:
        if not args.model and args.template != "auto":
            raise ValueError("--template requires --model ID=PATH")
        plan = validate_plan(json.loads(args.input.read_text(encoding="utf-8")))
        options = _options(args, plan)
        try:
            study = run_study(registry(args), plan, checkpoint=args.resume, progress=_progress)
        except KeyboardInterrupt:
            tip = (
                "Rerun the same command to reuse completed cells."
                if args.resume
                else "Use --resume DIR on your next run to save completed cells."
            )
            print(f"\nStudy interrupted. {tip}", file=sys.stderr)
            return 130
        save_study(study, args.output)
        print(args.output)
    else:
        if (args.trial is None) != (args.pulse is None):
            raise ValueError("use --trial INDEX with --pulse FILE")
        study = load_study(args.input)
        options = _options(args, study["plan"])
        result = {"checks": verify_study(study, check_noise=args.noise)}
        if args.trial is not None:
            from .pulse import save_pulse

            if not 0 <= args.trial < len(study["trials"]):
                raise ValueError("--trial is outside this study (indices start at 0)")
            save_pulse(study["trials"][args.trial], args.pulse)
            result["trial"] = args.trial
    if args.csv:
        _export(study, options, args.csv)
        if generating:
            print(args.csv)
    if args.html:
        from .study_web import render_study

        args.html.write_text(render_study(study), encoding="utf-8")
        if generating:
            print(args.html)
    if not generating:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0
