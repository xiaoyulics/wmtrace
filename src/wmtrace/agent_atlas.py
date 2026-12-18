"""First-draw integration tools for agent sessions."""

from pathlib import Path
import gzip
import sys
from contextlib import redirect_stdout

from .atlas import (
    make_atlas,
    with_paths,
    missing,
    cost,
    load_bank,
    summarize,
    atlas_curve,
    window_bounds,
    _law,
    path_ids,
    expand_atlas,
    compact,
    verify_atlas,
    encode_atlas,
    atlas_bundle,
    render_atlas,
)
from .integrated import integrated
from .time import _json


def definitions(writer, live):
    from .agent import descriptor, enum, FILTERS, PAGE, PIN, LOC, N, S, B, many

    mode = enum("shared", "independent", "maximal")
    rows = [
        descriptor(
            "transport",
            "Sharp bounds for total expected paired ID differences over all couplings of the switch marginals. One law for the full window. Set certificates=true for integer primal and dual witnesses.",
            dict(trial=N, paths_id=S, certificates=B, **PIN),
            ["trial"],
        ),
        descriptor(
            "atlas",
            "Integrate just the first shared draw. Report expected and observed changes, the requested lag and the most consequential feasible ID pairs. Supply pair=[source_id,target_id] for one conditional replay. Future draws fixed.",
            dict(
                **LOC,
                paths_id=S,
                mode=enum("shared", "independent", "maximal", "minimum", "maximum"),
                include_text=B,
                pair=dict(many(N), minItems=2, maxItems=2),
                **PAGE,
            ),
            ["trial"],
        ),
        descriptor(
            "integrated",
            "Panel mismatch rate after integrating the first draw at every prefix. Separate pooled survival denominators per arm. Requires full coverage. Compare to observed on the same design, with a pointwise cluster bootstrap.",
            dict(
                target=S,
                reference=S,
                lag=N,
                paths_id=S,
                mode=mode,
                cluster=enum("prompt", "seed"),
                **FILTERS,
                **PIN,
                **PAGE,
            ),
            ["target", "lag"],
        ),
    ]
    if writer:
        rows.append(
            descriptor(
                "atlas_report",
                "Export an offline first-draw matrix with every path for one cell. Requires full coverage and includes text.",
                dict(trial=N, **PIN),
                ["trial"],
                True,
            )
        )
    if live:
        rows.append(
            descriptor(
                "expand",
                "Complete the first-draw support for every target in this trial's cell. Charges the session budget. Inspect atlas first. Save the full model evidence, then reuse paths in this session.",
                dict(trial=N, **PIN),
                ["trial"],
                True,
            )
        )
    return rows


def _query(reader, args, filters, bank):
    from .agent import paged

    opts = dict(
        filters, **{k: args[k] for k in ("target", "reference", "mode", "cluster") if k in args}
    )
    key = ("integrated", _json(opts))
    if key not in reader.cache:
        reader.cache.clear()
        reader.cache[key] = integrated(reader.data, bank, **opts)
    result = reader.cache[key][args["lag"]].copy()
    if args.get("paths_id", result["paths_id"]) != result["paths_id"]:
        raise ValueError("paths_id mismatch. Check the path bank and selection")
    ids = result.pop("indices")
    refs = result.pop("reference_indices")
    result["cells"] = paged(
        [
            dict(trial=i, **({"reference_trial": refs[j]} if refs else {}))
            for j, i in enumerate(ids)
        ],
        args,
    )
    result["estimand"] = (
        "Ratio of summed mismatch to paired mass. First draw integrated, prefix and future fields fixed. 95% pointwise interval, 1000 block draws. Each arm has its own survival denominator."
    )
    return result


def handle(reader, name, args, filters):
    from .agent import digest, paged

    if reader.bank is None:
        root = Path(__file__).with_name("paths.json.gz")
        reader.bank = load_bank(reader.bank_path) if reader.bank_path or root.exists() else {}
    bank = reader.bank
    if name == "integrated":
        return _query(reader, args, filters, bank)
    index = args["trial"]
    a = with_paths(make_atlas(reader.data, index), bank)
    paths_id = a.get("payload_sha256")
    if args.get("paths_id", paths_id) != paths_id:
        raise ValueError("paths_id mismatch. Check trial and bank")
    needed = cost(a)
    if name == "expand":
        if not needed:
            raise ValueError("all continuations available. Query atlas or atlas_report")
        if needed > reader.budget:
            raise ValueError("forward step budget exceeded")
        reader.budget -= needed
        with redirect_stdout(sys.stderr):
            expand_atlas(reader.lab, a)
        checks = verify_atlas(a, check_noise=True)
        table = compact(a)
        raw = encode_atlas(a)
        first = min(it["index"] for it in a["recordings"].values())
        folder = "cells-" + reader.study_id[:20]
        saved = reader._store(f"{folder}/{first}.json.gz", raw)
        entry = {table["cell_sha256"]: table}
        previous = reader.expansions.setdefault(reader.study_id, {})
        compact_raw = gzip.compress(_json({**previous, **entry}).encode(), mtime=0)
        sidecar = reader._store("bank-" + digest(compact_raw)[:16] + ".json.gz", compact_raw)
        previous.update(entry)
        bank.update(entry)
        reader.cache.clear()
        return dict(
            evidence=saved,
            bank=sidecar,
            expanded_cells=len(previous),
            paths_id=table["payload_sha256"],
            cell_sha256=table["cell_sha256"],
            atlas_sha256=table["atlas_sha256"],
            checks=checks,
            remaining_budget=reader.budget,
        )
    if name == "atlas_report":
        if missing(a):
            raise ValueError("use expand to complete this cell first")
        raw = render_atlas([atlas_bundle(a)], index).encode()
        return dict(html=reader._store("atlas-" + digest(raw)[:16] + ".html", raw))
    mode = args.get("mode", "shared")
    r = reader.data["trials"][index]
    target = r["target"]
    if name == "transport":
        result = window_bounds(a, target)
        if not args.get("certificates"):
            result = {k: result[k] for k in ("low", "high")}
        return dict(
            target=target,
            paths_id=paths_id,
            atlas_sha256=a.get("atlas_sha256"),
            horizon=r["horizon"],
            **result,
            conditioning="Fixed prefix and suffix fields. Expected cumulative paired mismatch count under one first-step law. Optimize separately for each cell. Query atlas with mode minimum or maximum to inspect the plan.",
        )

    lag = args.get("lag", 0)
    law = _law(a, target, mode)
    observed = [r["steps"][0][k]["id"] for k in "ab"]
    rows = []
    for (x, y), w in law.items():
        pair = [x, y]
        if "pair" in args and args["pair"] != pair:
            continue
        item = dict(
            pair=pair,
            mass=w,
            observed_ids=pair == observed,
            browser_fragment=f"#trial={index}&lag={lag}&mode={mode}&a={x}&b={y}",
        )
        if all(v not in missing(a) for v in pair):
            left, right = path_ids(a, x), path_ids(a, y)
            n = min(len(left), len(right))
            changes = sum(i != j for i, j in zip(left, right))
            item.update(
                paired=n,
                changes=changes,
                contribution=w * changes,
                lag_ids=[left[lag], right[lag]] if lag < n else None,
            )
            if "pair" in args:
                item["ids"] = [seq[lag : lag + 12] for seq in [left, right]]
                if args.get("include_text"):
                    item["untrusted_pieces"] = [
                        [a["labels"][str(v)][:100] for v in seq] for seq in item["ids"]
                    ]
        rows.append(item)
    if not rows:
        raise ValueError("infeasible pair under this coupling")
    rows.sort(key=lambda item: (-item.get("contribution", 0), -item["mass"], item["pair"]))
    return dict(
        paths_id=paths_id,
        atlas_sha256=a.get("atlas_sha256"),
        model=r["model"],
        seed=r["seed"],
        at=r["at"],
        source=r["source"],
        observed_ids=observed,
        initial_ids=len(a["initial_ids"]),
        missing_paths=len(missing(a)),
        max_forward_steps=needed,
        recorded_paths=sum(v["origin"] is not None for v in a["paths"].values()),
        summary=summarize(a, target, mode),
        point=atlas_curve(a, target=target, mode=mode)[lag],
        pairs=paged(rows, args),
        conditioning="Prefix and future fields fixed. Coverage bounds cover missing paths. Coupling bounds range over all switch laws with these marginals. Neither is a confidence interval.",
    )
