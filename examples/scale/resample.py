"""Re-randomize five coupled choices on the bundled panel and audit a multiway law."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path


def prepare():
    from wmtrace import load_study
    from wmtrace.atlas import cell, probabilities

    study = load_study()
    groups = {}
    for i, trial in enumerate(study["trials"]):
        plain, target = probabilities(trial)
        group = groups.setdefault(cell(trial), dict(indices=[], laws={"plain": plain}))
        if group["laws"]["plain"] != plain or trial["target"] in group["laws"]:
            raise ValueError("inconsistent study block")
        group["laws"][trial["target"]] = target
        group["indices"].append(i)
    if len(groups) != 192 or any(len(g["laws"]) != 5 for g in groups.values()):
        raise ValueError("expected the original 192 matched contexts")
    return list(groups.values())


def sample(task):
    import numpy as np

    i, block, draws = task
    rng = np.random.Generator(np.random.PCG64([20261218, i]))
    laws = list(block["laws"].values())
    tokens = sorted(set().union(*laws), key=int)
    probs = np.array([[law.get(t, 0.0) for t in tokens] for law in laws])
    with np.errstate(divide="ignore"):
        logp = np.log(probs)
    chunks = []
    for _ in range(draws // 4096):
        noise = rng.gumbel(size=(4096, len(tokens)))
        w = np.stack([np.argmax(logits + noise, axis=1) for logits in logp])
        first, treatments = w[0], w[1:]
        # Count each new ID exactly once, on its first appearance among treatments.
        histogram = np.zeros(len(treatments), dtype=np.int64)
        for j, winner in enumerate(treatments):
            keep = (winner != first) & ~(treatments[:j] == winner).any(axis=0)
            multiplicity = (treatments[j:] == winner).sum(axis=0)
            histogram += np.bincount(multiplicity[keep] - 1, minlength=len(treatments))
        chunks.append(histogram.tolist())
    return dict(indices=block["indices"], chunks=chunks)


def audit(plan, record):
    import numpy as np
    from elsewhen.occupancy import occupancy

    if hashlib.sha256(plan).hexdigest() != record["input_sha256"]:
        raise ValueError("plan does not match the Monte Carlo run")
    groups = json.loads(plan)
    hist = np.array([row["chunks"] for row in record["rows"]], dtype=float)
    if (
        hist.shape != (len(groups), record["draws"] // 4096, 4)
        or any(r["indices"] != g["indices"] for r, g in zip(record["rows"], groups))
        or (hist < 0).any()
        or (hist @ [1, 2, 3, 4] > 4 * 4096).any()
    ):
        raise ValueError("malformed Monte Carlo counts")
    means = hist.mean(axis=0) / 4096
    result = dict(
        cells=len(groups),
        fields=record["draws"] * len(groups),
        input_sha256=record["input_sha256"],
        numpy=record["numpy"],
        mc_se=(means.std(axis=0, ddof=1) / len(means) ** 0.5).tolist(),
    )
    for mode in ("shared", "independent", "monte_carlo"):
        if mode == "monte_carlo":
            v = means.mean(axis=0)
        else:
            series = []
            for group in groups:
                laws = [{int(t): p for t, p in law.items()} for law in group["laws"].values()]
                series.append(occupancy(laws, mode=mode))
            v = np.mean(series, axis=0)
        total = float(v @ [1, 2, 3, 4])
        result[mode] = dict(
            groups_per_context=v.tolist(),
            mean_changed=total,
            mean_distinct_changes=float(v.sum()),
            shared_fraction=float(1 - v[0] / total),
        )
    residual = np.abs(means.mean(axis=0) - result["shared"]["groups_per_context"])
    result["absolute_error"] = residual.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "audit"])
    parser.add_argument("--plan", type=Path, default=Path("switches.json"))
    parser.add_argument("--output", type=Path, default=Path("counts.json"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--draws", type=int, default=131072)
    args = parser.parse_args()
    if args.action == "prepare":
        args.plan.write_text(json.dumps(prepare(), separators=(",", ":")) + "\n", encoding="utf-8")
        return
    plan = args.plan.read_bytes()
    if args.action == "audit":
        print(json.dumps(audit(plan, json.loads(args.output.read_bytes())), indent=2))
        return
    import numpy as np

    if args.draws < 8192 or args.draws % 4096:
        raise ValueError("draws must be a multiple of 4096 and at least 8192")
    tasks = [(i, b, args.draws) for i, b in enumerate(json.loads(plan))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(sample, tasks))
    data = dict(
        input_sha256=hashlib.sha256(plan).hexdigest(),
        numpy=np.__version__,
        draws=args.draws,
        rows=rows,
    )
    args.output.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(len(rows) * args.draws, "five-arm draws")


if __name__ == "__main__":
    main()
