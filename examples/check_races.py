"""Check compressed decisions against full-vocabulary CPU races on real model prefixes.

Run from the repository root with the HF extra installed, e.g.
    python examples/check_races.py --snapshot /path/to/local/snapshot

This shares raw logits and the Gumbel field with the debugger. Transformers
supplies the full watermark mask and logit shifts. An independent float64
PyTorch calculation performs truncation, normalization and winner selection.
The reference uses the debugger's exact-k convention, with stable ID ties.
Finally, run the public debugger API with a smaller retained candidate set
and compare every generated ID against the checked paths.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch
import transformers
from transformers import WatermarkLogitsProcessor

from wmtrace.engine import Engine
from wmtrace.race import Policy, compress, make_noise, race
from wmtrace.time import TimeMachine, replay


PROMPT = (
    "Write a vivid 300-word story about a lighthouse keeper who discovers "
    "a mysterious letter in a glass bottle. Begin in the middle of a storm."
)
KEY = 15485863
GAMMA = 0.25


def processor(vocab_size, bias):
    return WatermarkLogitsProcessor(
        vocab_size=vocab_size,
        device="cpu",
        greenlist_ratio=GAMMA,
        bias=bias,
        hashing_key=KEY,
        seeding_scheme="lefthash",
        context_width=1,
    )


def full_race(shifted, noise, policy, mask):
    """Compute from all model logits. No compressed rows or wmtrace sampling code."""
    scores = shifted / policy.temperature
    best = torch.argsort(scores, descending=True, stable=True)[: policy.top_k]
    if policy.top_p < 1:
        cumulative = torch.softmax(scores[best], dim=0).cumsum(0)
        p = cumulative.new_tensor(policy.top_p)
        last = int(torch.searchsorted(cumulative, p))
        best = best[: last + 1]
    eligible = torch.zeros_like(mask)
    eligible[best] = True
    truncated = scores.masked_fill(~eligible, -torch.inf)
    winner = int((truncated + noise).argmax())
    probs = torch.softmax(truncated, dim=0)
    return {
        "winner": winner,
        "support": best.tolist(),
        "probabilities": probs,
        "green_mass": float(probs[mask].sum()),
        "entropy": float(torch.special.entr(probs).sum() / math.log(2)),
        "logprob": float(torch.log_softmax(truncated, dim=0)[winner]),
    }


def check_one(observed, reference, errors, label):
    if observed["winner"] != reference["winner"]:
        raise AssertionError(f"{label} winner mismatch")
    if list(observed["probs"]) != reference["support"]:
        raise AssertionError(f"{label} ordered support mismatch")
    full = torch.zeros_like(reference["probabilities"])
    full[reference["support"]] = torch.tensor(list(observed["probs"].values()), dtype=full.dtype)
    delta = {"probs": float((full - reference["probabilities"]).abs().max())}
    for field in ("entropy", "logprob", "green_mass"):
        delta[field] = abs(reference[field] - observed[field])
    for field, value in delta.items():
        if not math.isfinite(value) or value > 1e-11:
            raise AssertionError(f"{label} error in {field} = {value}")
        errors[field] = max(errors.get(field, 0.0), value)


@torch.inference_mode()
def check(snapshot=None, *, steps=32, seed=2026):
    engine = Engine(snapshot=snapshot)
    vocab = engine.vocab_size
    prompt = engine.encode(PROMPT)
    engine.start(prompt.copy())
    policies = {
        "marked": Policy(bias=2.0, temperature=0.8, top_k=40, top_p=0.95),
        "off": Policy(bias=0.0, temperature=0.8, top_k=40, top_p=0.95),
        "sharp": Policy(bias=0.125, temperature=0.1, top_k=19, top_p=0.8),
        "greedy": Policy(bias=8.0, temperature=1.0, top_k=1, top_p=1.0),
        "wide": Policy(bias=3.0, temperature=3.0, top_k=256, top_p=1.0),
    }
    processors = {name: processor(vocab, policy.bias) for name, policy in policies.items()}
    errors = {}
    base_logits = []
    base_noise = []
    checks = 0

    def visit(ids, step, names, mode):
        nonlocal checks
        raw = engine.logits(ids)
        green = engine.green(ids[-1], KEY, GAMMA)
        noise = make_noise(vocab, seed, step)
        if mode == "base":
            base_logits.append(raw.clone())
            base_noise.append(noise.clone())
        else:
            if not torch.equal(noise, base_noise[step]):
                raise AssertionError(f"{mode} step {step} changed shared noise")
            if mode == "restored" and not torch.equal(raw, base_logits[step]):
                raise AssertionError(f"restored step {step} changed raw logits")
        inputs = torch.tensor([ids], dtype=torch.long)
        reference_mask = processors["marked"](inputs, torch.zeros((1, vocab)))[0].ne(0)
        if not torch.equal(reference_mask, green):
            raise AssertionError(f"step {step} green mask mismatch")
        # Also exercise a JSON export/import without a tensor or Python object shortcut.
        rows = json.loads(json.dumps(compress(raw, green, noise, 256), allow_nan=False))
        winners = {}
        for name in names:
            policy = policies[name]
            shifted = processors[name](inputs, raw.double()[None, :])[0]
            reference = full_race(shifted, noise, policy, reference_mask)
            actual = race(rows, policy)
            check_one(actual, reference, errors, f"{name} step {step}")
            winners[name] = actual["winner"]
            checks += 1
        return winners

    tokens = []
    changes = []
    for step in range(steps):
        winners = visit(prompt + tokens, step, policies, "base")
        if winners["off"] != winners["marked"]:
            changes.append(step)
        tokens.append(winners["marked"])
        if tokens[-1] in engine.eos_ids:
            break
    # Exercise different histories with paired noise at the same absolute step.
    # Selecting a fork that changes the winner deliberately stress-tests the cache.
    fork = next((i for i in changes if 0 < i <= len(tokens) // 2), 0)
    branches = {}
    for mode in ("off", "one_step", "restored"):
        path = tokens[:fork]
        for step in range(fork, len(tokens)):
            policy = "off" if mode == "off" or (mode == "one_step" and step == fork) else "marked"
            path.append(visit(prompt + path, step, [policy], mode)[policy])
            if path[-1] in engine.eos_ids:
                break
        branches[mode] = path
    if branches["restored"] != tokens:
        raise AssertionError("original decisions changed after restoring the marked branch")
    if branches["one_step"][fork] != branches["off"][fork]:
        raise AssertionError("identical intervention at the fork chose different tokens")
    expected_paths = {"marked": tokens, **branches}
    debugger = TimeMachine(engine=engine, key=KEY)
    recorded = debugger.record(
        PROMPT, steps=steps, seed=seed, policy=policies["marked"], capacity=64, gamma=GAMMA
    )
    recordings = {
        "marked": recorded,
        "off": debugger.fork(recorded, fork, policy=policies["off"]),
        "one_step": debugger.fork(recorded, fork, policy=policies["off"], once=True),
        "restored": debugger.fork(recorded, fork, policy=policies["marked"]),
    }
    for name, tape in recordings.items():
        if [s["id"] for s in tape["steps"]] != expected_paths[name]:
            raise AssertionError(f"{name} debugger trajectory mismatch")
    return {
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "model": engine.info,
        "prompt": PROMPT,
        "public_key": KEY,
        "gamma": GAMMA,
        "seed": seed,
        "vocab_size": vocab,
        "policies": {k: asdict(v) for k, v in policies.items()},
        "steps": len(tokens),
        "reference_checks": checks,
        "max_abs_errors": errors,
        "fixed_prefix_changes": changes,
        "fork_step_zero_based": fork,
        "token_ids": expected_paths,
        "debugger_replays": {name: replay(tape) for name, tape in recordings.items()},
        "texts": {name: tape["text"] for name, tape in recordings.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not 1 <= args.steps <= 256:
        parser.error("choose 1 to 256 steps")
    print(
        json.dumps(
            check(args.snapshot, steps=args.steps, seed=args.seed), indent=2, allow_nan=False
        )
    )
