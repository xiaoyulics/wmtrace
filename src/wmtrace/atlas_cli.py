"""Batch construction, checkpoint validation and panel exports for first-draw integration."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .atlas import (
    cell,
    compact,
    encode_atlas,
    expand_atlas,
    load_atlas,
    load_bank,
    make_atlas,
    missing,
    render_bank,
    verify_atlas,
    with_paths,
)
from .study import load_study
from .integrated import integrated
from .time import _json


def add_command(commands):
    p = commands.add_parser(
        "atlas", help="Integrate the switch over all possible first-token pairs"
    )
    p.add_argument("input", nargs="?", type=Path, help="study recording (default bundled)")
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--expand",
        type=Path,
        metavar="DIR",
        help="generate all missing model rollouts and resume verified cells",
    )
    action.add_argument(
        "--evidence",
        type=Path,
        metavar="DIR",
        help="verify a full directory of expanded cells without inference",
    )
    action.add_argument("--bank", type=Path, help="compact bank (default bundled)")
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--model", action="append", default=[])
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--template", choices=("auto", "chat", "raw"), default="auto")
    p.add_argument(
        "--noise", action="store_true", help="regenerate noise for each full evidence cell"
    )
    p.add_argument("--write-bank", type=Path, metavar="BANK.json.gz")
    p.add_argument("--html", type=Path)
    p.add_argument("--trial", type=int, help="initial trial in the HTML")
    p.add_argument(
        "--csv",
        type=Path,
        help="integrated mismatch estimates and intervals for each target and offset",
    )
    p.add_argument("--reference")
    p.add_argument("--mode", choices=("shared", "independent", "maximal"), default="shared")
    p.add_argument("--cluster", choices=("seed", "prompt"), default="seed")


def _write(path, data):
    path = Path(path)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def compile_bank(study, folder, *, lab=None, noise=False, progress=None):
    """Cache files are named by first trial index. Resume only matching recordings."""
    folder = Path(folder)
    if lab is not None:
        folder.mkdir(parents=True, exist_ok=True)
    bank = {}
    seen = set()
    counts = dict(paths=0, decisions=0, original=0)
    for i, r in enumerate(study["trials"]):
        key = cell(r)
        if key in seen:
            continue
        seen.add(key)
        f = folder / f"{i}.json.gz"
        original = make_atlas(study, i)
        if f.exists():
            a = load_atlas(f, check_noise=noise)
            if a["recordings"] != original["recordings"]:
                raise ValueError(f"recording mismatch at cell {i}")
        else:
            if lab is None:
                raise ValueError(f"missing evidence at cell {i}")
            a = original
            if missing(a):
                expand_atlas(lab, a)
            verify_atlas(a, check_noise=noise)
            _write(f, encode_atlas(a))
        table = compact(a)
        bank[table["cell_sha256"]] = table
        counts["paths"] += len(a["paths"])
        counts["original"] += sum(item["origin"] is not None for item in a["paths"].values())
        counts["decisions"] += sum(len(item["tail"]) for item in a["paths"].values())
        if progress:
            progress(i, len(bank))
    return bank, counts


def run_command(args):
    from .arena_web import registry

    if args.expand is None and (args.snapshot or args.model or args.plugin):
        raise ValueError("local models require --expand DIR")
    if args.expand is not None and not (args.snapshot or args.model):
        raise ValueError("provide the local models with --snapshot or --model")
    if args.noise and not (args.evidence or args.expand):
        raise ValueError("--noise needs full evidence")
    files = [
        p.resolve() for p in (args.input, args.bank, args.html, args.csv, args.write_bank) if p
    ]
    if len(files) != len(set(files)):
        raise ValueError("choose different input and output files")
    s = load_study(args.input)
    if args.trial is not None and not 0 <= args.trial < len(s["trials"]):
        raise ValueError("unknown trial")
    if args.reference and (
        args.reference not in s["plan"]["targets"] or len(s["plan"]["targets"]) < 2
    ):
        raise ValueError("unknown or unavailable reference")
    if args.expand or args.evidence:
        folder = args.expand or args.evidence
        if any(
            path.parent == folder.resolve()
            and path.name.endswith(".json.gz")
            and path.name.split(".")[0].isdecimal()
            for path in files
        ):
            raise ValueError("keep output paths separate from numbered cells")
        lab = registry(args) if args.expand is not None else None
        bank, stats = compile_bank(
            s,
            folder,
            lab=lab,
            noise=args.noise,
            progress=lambda i, k: print(f"{k} verified cells · trial {i}", file=sys.stderr),
        )
    else:
        bank = load_bank(args.bank)
        stats = dict()
        selected = {}
        seen = set()
        for i, r in enumerate(s["trials"]):
            if cell(r) in seen:
                continue
            seen.add(cell(r))
            a = make_atlas(s, i)
            from .atlas import _bind

            digest = _bind(a)
            expanded = with_paths(a, bank)
            if missing(expanded):
                raise ValueError(f"incomplete coverage at trial {i}, use --expand")
            selected[digest] = bank[digest] if digest in bank else compact(a)
        bank = selected
    if args.write_bank:
        _write(args.write_bank, gzip.compress(_json(bank).encode(), mtime=0))
    if args.html:
        focus = args.trial if args.trial is not None else 32 if not args.input else 0
        _write(args.html, render_bank(s, bank, focus).encode())
    if args.csv:
        results = []
        for target in s["plan"]["targets"]:
            if target == args.reference:
                continue
            results.extend(
                integrated(
                    s,
                    bank,
                    target=target,
                    reference=args.reference,
                    mode=args.mode,
                    cluster=args.cluster,
                )
            )
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            for row in results:
                w.writerow({k: _json(v) if isinstance(v, list) else v for k, v in row.items()})
    print(
        _json(dict(cells=len(bank), trials=len(s["trials"]), noise_regenerated=args.noise, **stats))
    )
    return 0
