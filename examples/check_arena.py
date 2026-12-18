"""Re-evaluate the public arena experiment against full-vocabulary CPU sampling.

From a source checkout with the HF extra, run

    python examples/check_arena.py arena.json --snapshot /path/135m --snapshot2 /path/360m

The model adapters, algorithms and per-step noise generator are shared with
wmtrace. This script reruns each history from the prompt. Its reference sampler
uses PyTorch on the entire vocabulary, with no access to the retained rows.
Only the built-ins and the example plugin in this checkout may execute.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

from wmtrace.algorithms import Step, builtins, describe, load_plugin, transform
from wmtrace.engine import Engine
from wmtrace.models import HFEngine
from wmtrace.race import Policy, make_noise, race
from wmtrace.time import DEMO_KEY


def full_vocab(marked, noise, policy):
    """Independent exact-k, inclusive top-p, Gumbel-max with ID ties."""
    order = torch.argsort(marked, descending=True, stable=True)[: policy.top_k]
    top = order[torch.isfinite(marked[order])]
    scaled = marked / policy.temperature
    support = top
    if policy.top_p < 1:
        cdf = torch.softmax(scaled[top], dim=0).cumsum(0)
        last = int(torch.searchsorted(cdf, cdf.new_tensor(policy.top_p)))
        support = top[: last + 1]
    scores = torch.full_like(scaled, -torch.inf)
    scores[support] = scaled[support]
    winner = int(torch.argmax(scores + noise))
    probs = torch.softmax(scores, dim=0)
    return top, support, winner, probs


def check_decision(decision, raw, marked, noise, policy, errors, location):
    top, support, winner, probs = full_vocab(marked, noise, policy)
    rows = decision["rows"]
    if [row[0] for row in rows] != top.tolist():
        raise AssertionError(f"{location} retained IDs or order mismatch")
    data = torch.tensor(rows, dtype=torch.float64)
    for column, (name, vector) in enumerate(
        (("raw", raw), ("marked", marked), ("gumbel", noise)), start=1
    ):
        error = float((data[:, column] - vector[top]).abs().max())
        if error != 0.0:
            raise AssertionError(f"{location} {name} differs by {error}")
        errors[name] = max(errors.get(name, 0.0), error)
    # The retained marked logits already include the algorithm's adjustments.
    replay = race([[i, x, 0, g] for i, _, x, g in rows], policy)
    if winner != decision["id"] or winner != replay["winner"]:
        raise AssertionError(f"{location} winner mismatch")
    if list(replay["probs"]) != support.tolist():
        raise AssertionError(f"{location} truncated support mismatch")
    error = max(abs(float(probs[i]) - p) for i, p in replay["probs"].items())
    if not math.isfinite(error) or error > 1e-11:
        raise AssertionError(f"{location} probability error {error}")
    errors["probability"] = max(errors.get("probability", 0.0), error)
    return winner


def check_model(model, engine, report, algorithms, policy, errors):
    name = model["id"]
    prompt = engine.encode(report["prompt"])
    if prompt != model["prompt_ids"]:
        raise AssertionError(f"{name} prompt IDs differ")
    for key in ("weights_sha256", "tokenizer_sha256", "vocab_size"):
        if key in model["info"] and model["info"][key] != engine.info[key]:
            raise AssertionError(f"{name} {key} mismatch")
    frames = model["frames"]
    if sorted(path["algorithm"] for path in model["paths"]) != sorted(algorithms):
        raise AssertionError(f"{name} missing or duplicate generation path")
    if len(model["noise_sha256"]) != max(len(p["ids"]) for p in model["paths"]):
        raise AssertionError(f"{name} incorrect number of noise digests")
    prefixes = {}
    draws = {}
    tokens = rows = 0
    for path in model["paths"]:
        owner = path["algorithm"]
        ids = path["ids"]
        if not 1 <= len(ids) == len(path["frames"]) <= report["steps"]:
            raise AssertionError(f"{name} {owner} invalid run length")
        if len(ids) < report["steps"] and ids[-1] not in engine.eos_ids:
            raise AssertionError(f"{name} {owner} stopped early")
        if path["stop"] != ("eos" if ids[-1] in engine.eos_ids else "limit"):
            raise AssertionError(f"{name} {owner} incorrect stopping reason")
        print(f"{name} {owner} · {len(ids)} tokens", file=sys.stderr, flush=True)
        engine.start(prompt.copy())
        generated = []
        for index, frame_id in enumerate(path["frames"]):
            label = f"{name} {owner} step {index}"
            if not 0 <= frame_id < len(frames):
                raise AssertionError(f"{label} invalid frame")
            frame = frames[frame_id]
            step = Step(index, tuple(prompt), tuple(generated), DEMO_KEY, name)
            if prefixes.setdefault(frame_id, step.generated_ids) != step.generated_ids:
                raise AssertionError(f"{label} frame used for different histories")
            if frame["index"] != index or len(frame["decisions"]) != len(algorithms):
                raise AssertionError(f"{label} inconsistent decision matrix")
            raw = engine.logits(prompt + generated).double()
            noise = make_noise(engine.vocab_size, report["seed"], index)
            digest = hashlib.sha256(noise.numpy().astype("<f8", copy=False).tobytes())
            if digest.hexdigest() != model["noise_sha256"][index]:
                raise AssertionError(f"{label} full noise field digest mismatch")
            tokens += 1
            for (alias, algorithm), decision in zip(algorithms.items(), frame["decisions"]):
                marked = transform(algorithm, step, raw)
                winner = check_decision(
                    decision, raw, marked, noise, policy, errors, f"{label} under {alias}"
                )
                # Compare actual draws across algorithms and diverged histories.
                for token, _, _, gumbel in decision["rows"]:
                    pair = (index, token)
                    if draws.setdefault(pair, gumbel) != gumbel:
                        raise AssertionError(f"{label} different draws at {pair}")
                rows += len(decision["rows"])
                if alias == owner:
                    if winner != ids[index] or (winner in engine.eos_ids and index + 1 < len(ids)):
                        raise AssertionError(f"{label} inconsistent autoregressive path")
            generated.append(ids[index])
        if engine.decode(generated) != path["text"]:
            raise AssertionError(f"{name} {owner} decoded text mismatch")
    if len(prefixes) != len(frames) or len(set(prefixes.values())) != len(frames):
        raise AssertionError(f"{name} has unvisited or duplicate frames")
    for token, piece in model["labels"].items():
        if engine.piece(int(token)) != piece:
            raise AssertionError(f"{name} label mismatch for token {token}")
    return {
        "paths": len(model["paths"]),
        "generated_tokens": tokens,
        "distinct_frames": len(frames),
        "stored_decisions": len(frames) * len(algorithms),
        "full_noise_fields": len(model["noise_sha256"]),
        "full_vocab_checks_including_revisits": tokens * len(algorithms),
        "candidate_rows_including_revisits": rows,
        "distinct_step_token_draws": len(draws),
    }, draws


@torch.inference_mode()
def check(report, snapshot, snapshot2):
    if report["schema"] != "wmtrace.arena/1":
        raise ValueError("expected an arena report")
    if report["key_mode"] != "public-hf-demo" or report["coupling"] != "wmtrace.gumbel/1":
        raise ValueError("expected the public key and Gumbel sampler")
    registry = builtins()
    registry["adaptive"] = load_plugin(f"{Path(__file__).with_name('my_watermark.py')}:mark")
    names = [entry["id"] for entry in report["algorithms"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected distinct algorithms")
    algorithms = {name: registry[name] for name in names}
    source_matches = {}
    for entry in report["algorithms"]:
        alias = entry["id"]
        meta = describe(algorithms[alias])
        if any(entry[key] != meta[key] for key in ("name", "params")):
            raise ValueError(f"expected the default settings for {alias}")
        source_matches[alias] = entry["source_sha256"] == meta["source_sha256"]
    models = {m["id"]: m for m in report["models"]}
    if set(models) != {"smol-135m", "smol-360m"} or len(report["models"]) != 2:
        raise ValueError("expected the two public SmolLM2 snapshots")
    errors, stats = {}, {}
    policy = Policy(bias=0.0, **report["sampling"])
    small, large = models["smol-135m"], models["smol-360m"]
    if small["info"]["tokenizer_sha256"] != large["info"]["tokenizer_sha256"]:
        raise ValueError("cannot align raw IDs from different tokenizers")
    if small["prompt_ids"] != large["prompt_ids"]:
        raise ValueError("expected the same prompt encoding in the public snapshots")
    stats["smol-135m"], left = check_model(
        small, Engine(snapshot), report, algorithms, policy, errors
    )
    stats["smol-360m"], right = check_model(
        large, HFEngine(snapshot2), report, algorithms, policy, errors
    )
    pairs = left.keys() & right.keys()
    if not pairs or any(left[key] != right[key] for key in pairs):
        raise AssertionError("cross-model retained draws disagree or have no overlap")
    n = min(len(m["noise_sha256"]) for m in models.values())
    if small["noise_sha256"][:n] != large["noise_sha256"][:n]:
        raise AssertionError("cross-model noise fields differ")
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "report_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "algorithms": names,
        "source_matches": source_matches,
        "models": stats,
        "cross_model_shared_noise_fields": n,
        "cross_model_shared_step_token_draws": len(pairs),
        "max_absolute_error": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--snapshot", type=Path, required=True, help="135M model directory")
    parser.add_argument("--snapshot2", type=Path, required=True, help="360M model directory")
    args = parser.parse_args()
    reader = gzip.open if args.report.suffix == ".gz" else open
    with reader(args.report, "rt", encoding="utf-8") as source:
        result = check(json.load(source), args.snapshot, args.snapshot2)
    print(json.dumps(result, indent=2, allow_nan=False))
