"""Offline generator integration check. Run from a checkout with the HF extra.

    python examples/check_methods.py --snapshot /path/to/smol-135m

Writes a compact JSON summary to stdout. The reference sampler independently
checks the full vocabulary. The model, transforms and random field generator are
shared with wmtrace. One prompt and one seed constitute a regression fixture.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from wmtrace import Arena, load_arena, run_study, verify_study
from wmtrace.__main__ import main as cli
from wmtrace.algorithms import Step, describe, transform
from wmtrace.engine import Engine
from wmtrace.extra import _synthid_keys
from wmtrace.race import Policy
from wmtrace.time import DEMO_KEY

if __package__:
    from .check_arena import check_model
    from .check_study import check_trial
else:
    from check_arena import check_model
    from check_study import check_trial


TARGETS = ["kgw", "unigram", "gamma", "sweet", "delta", "dipmark", "synthid"]
MODEL = "smol-135m"
PROMPT = (
    "Describe the smell and sound of a bakery opening before sunrise. Write a single paragraph."
)
SEED = 8149478
SAMPLING = dict(temperature=0.9, top_k=20, top_p=0.95)
POSITIONS = [0, 3, 8]
HORIZON = 8


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def command(*args):
    stream = io.StringIO()
    with redirect_stdout(stream):
        result = cli([str(a) for a in args])
    if result != 0:
        raise RuntimeError(f"command failed: {args[0]}")
    return stream.getvalue()


def check_synthid(engine, model, method):
    """Compare full scores against a stateful HF processor along a real generation."""
    import torch
    from transformers.generation.logits_process import SynthIDTextWatermarkLogitsProcessor

    options = asdict(method)
    options["keys"] = _synthid_keys(DEMO_KEY, options.pop("depth"))
    hf = SynthIDTextWatermarkLogitsProcessor(device=torch.device("cpu"), **options)
    prompt = model["prompt_ids"]
    path = next(p for p in model["paths"] if p["algorithm"] == "synthid")
    engine.start(prompt.copy())
    for i in range(len(path["ids"])):
        prefix = path["ids"][:i]
        ids = prompt + prefix
        raw = engine.logits(ids).double()
        expected = hf(torch.tensor([ids]), raw[None, :].clone())[0]
        expected[expected == torch.finfo(raw.dtype).min] = -torch.inf
        observed = transform(method, Step(i, prompt, prefix, DEMO_KEY, MODEL), raw)
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    return len(path["ids"])


def check(snapshot):
    names = ["plain", *TARGETS]
    with TemporaryDirectory() as folder:
        path = Path(folder) / "experiment.json"
        command(
            "compare",
            "--snapshot",
            snapshot,
            "--algorithms",
            *names,
            "--prompt",
            PROMPT,
            "--seed",
            SEED,
            "--steps",
            max(POSITIONS) + HORIZON,
            "--temperature",
            SAMPLING["temperature"],
            "--top-k",
            SAMPLING["top_k"],
            "--top-p",
            SAMPLING["top_p"],
            "-o",
            path,
        )
        replay = json.loads(command("verify-arena", "--noise", path))
        report = load_arena(path)

    engine = Engine(snapshot)
    lab = Arena({MODEL: engine})
    methods = {k: lab.algorithms[k] for k in names}
    if report["algorithms"] != [dict(describe(methods[k]), id=k) for k in names]:
        raise AssertionError("CLI method metadata differs from the registry")
    (model,) = report["models"]
    errors = {}
    stats, _ = check_model(model, engine, report, methods, Policy(bias=0, **SAMPLING), errors)
    stats["synthid_hf_full_score_vectors_after_mask_conversion"] = check_synthid(
        engine, model, methods["synthid"]
    )
    plan = dict(
        models=[MODEL],
        prompts=[PROMPT],
        seeds=[SEED],
        positions=POSITIONS,
        horizon=HORIZON,
        sampling=SAMPLING,
        source="plain",
        targets=TARGETS,
    )
    study = run_study(lab, plan)
    checks = verify_study(study, check_noise=True)
    if checks["skipped"] or checks["trials"] != len(TARGETS) * len(POSITIONS):
        raise AssertionError("incomplete study")

    switches = {k: [] for k in TARGETS}
    for trial in study["trials"]:
        target, at = trial["target"], trial["at"]
        # The batch implementation must reuse the exact Arena prefix and scores.
        first = trial["steps"][0]
        frame = model["frames"][model["paths"][0]["frames"][at]]
        for side, name in (("a", "plain"), ("b", target)):
            if first[side] != dict(frame["decisions"][names.index(name)], algorithm=name):
                raise AssertionError(f"{target} at {at}: {side} differs from Arena")
        if first["a"]["id"] != first["b"]["id"]:
            switches[target].append(at)
        # Regenerate both arms with a one-step schedule, check the full-vocabulary
        # decisions and call the single-fork API on the regenerated reference.
        check_trial(lab, trial, errors)

    return dict(
        scope="Single CPU model, one prompt and one seed. Integration checks only.",
        reference="Independent full-vocabulary sampler. Shared engine, transforms and noise generator.",
        model=model["info"],
        key_mode=report["key_mode"],
        plan=plan,
        methods=report["algorithms"],
        arena=dict(
            sha256=digest(report),
            replay=replay["checks"],
            reference=stats,
            comparisons_to_plain=replay["summary"][MODEL],
        ),
        study=dict(
            sha256=digest(study),
            replay=checks,
            scheduled_and_single_fork_checks=len(study["trials"]),
            changed_at_fork=sum(map(len, switches.values())),
            changed_positions=switches,
        ),
        max_absolute_error=errors,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="pinned local 135M checkpoint")
    print(json.dumps(check(parser.parse_args().snapshot), indent=2, allow_nan=False))
