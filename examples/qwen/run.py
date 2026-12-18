"""Offline first-token interventions with batched continuation from a shared KV prefix.

Run with PYTHONPATH=src. The unsigned SplitMix64 input packs seed (32 bits),
zero-based generation step (12) and token ID (20), independent of batch order.
The high 53 bits divided by 2**53 give U. Map zero to 2**-54 before -log(-log(U)).
This is a new coupling, distinct from the original wmtrace study's Torch generator.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from wmtrace.algorithms import Step, builtins, describe, load_plugin, transform
from wmtrace.race import Policy, race
from wmtrace.time import DEMO_KEY

BASE = Policy(bias=0.0, temperature=0.9, top_k=20, top_p=0.95)
WATERMARKS = builtins()


def compact(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def gumbels(seeds, step, tokens):
    """Vectorized SplitMix64 with one address per retained token."""
    seed = np.asarray(seeds, dtype=np.uint64)[:, None]
    x = (seed << 32) | np.uint64(step << 20) | np.asarray(tokens, dtype=np.uint64)
    x += np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    x ^= x >> 31
    u = (x >> 11).astype(np.float64) * 2.0**-53
    return -np.log(-np.log(np.maximum(u, 2.0**-54)))


def load_plugins(specs):
    """Validate all recording IDs before importing any trusted local plugin."""
    sources = {}
    for spec in specs:
        name, _, source = spec.partition("=")
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name) or not source:
            raise ValueError("expected --plugin slug=module:object or slug=file.py:object")
        if name in WATERMARKS or name in sources:
            raise ValueError(f"duplicate or reserved processor ID: {name}")
        sources[name] = source
    return {name: load_plugin(source) for name, source in sources.items()}


def first_draw(raw, prompt_ids, args, *, plugins=None):
    """Materialize shared candidate evidence. Only the watermark changes raw logits."""
    context = Step(0, tuple(prompt_ids), (), DEMO_KEY, args.model)
    seeds = list(range(1, args.seeds + 1))
    evidence = {seed: {} for seed in seeds}
    winners = {seed: {} for seed in seeds}
    processors = {key: WATERMARKS[key] for key in ("plain", *args.methods)}
    processors.update(plugins or {})
    for key, algorithm in processors.items():
        scores = transform(algorithm, context, raw)
        ids = scores.argsort(descending=True, stable=True)[: BASE.top_k]
        ids = ids[scores[ids].isfinite()]
        fields = gumbels(seeds, 0, ids.numpy())
        candidates = list(zip(ids.tolist(), raw[ids].tolist(), scores[ids].tolist()))
        for seed, draws in zip(seeds, fields.tolist()):
            rows = [[i, x, y, g] for (i, x, y), g in zip(candidates, draws)]
            evidence[seed][key] = rows
            winners[seed][key] = race(([i, y, 0, g] for i, _, y, g in rows), BASE)["winner"]
    return winners, evidence


def top_candidates(logits, token_ids):
    """Exact descending float32 score, then ascending ID, even at a tied cutoff.

    Pack monotone signed IEEE-754 bit patterns and token priority into int64.
    Adding zero canonicalizes -0.0. The rank transform leaves scores untouched.
    """
    bits = (logits.float() + 0.0).contiguous().view(torch.int32)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    rank = (ordered.long() << 20) - token_ids
    indices = rank.topk(BASE.top_k, dim=-1).indices
    return indices.cpu().numpy(), logits.gather(-1, indices).double().cpu().numpy()


def continue_batch(model, cache, batch, paths, eos, blocked, token_ids, args):
    """A row permanently owns one (seed, first ID) until EOS or horizon."""
    kv = copy.deepcopy(cache)
    kv.batch_repeat_interleave(args.batch)
    padded = batch + [batch[-1]] * (args.batch - len(batch))
    seeds = [seed for seed, _ in padded]
    previous = [token for _, token in padded]
    for step in range(1, args.horizon):
        out = model(
            input_ids=torch.tensor(previous, device=args.device)[:, None],
            past_key_values=kv,
            use_cache=True,
            logits_to_keep=1,
        )
        kv = out.past_key_values
        logits = out.logits[:, -1, :]
        logits[:, blocked] = -torch.inf
        ids, scores = top_candidates(logits, token_ids)
        if not np.isfinite(scores).all():
            raise ValueError("invalid top-20 continuation scores")
        noise = gumbels(seeds, step, ids)
        next_ids = []
        for row_ids, values, draws in zip(ids.tolist(), scores.tolist(), noise.tolist()):
            rows = ([i, v, 0, g] for i, v, g in zip(row_ids, values, draws))
            next_ids.append(race(rows, BASE)["winner"])
        active = False
        for index, key in enumerate(batch):
            if paths[key][-1] not in eos:
                paths[key].append(next_ids[index])
                active |= next_ids[index] not in eos
        if not active:
            break
        previous = next_ids


def stop_ids(*values):
    result = set()
    for value in values:
        if value is not None:
            result.update([value] if isinstance(value, int) else value)
    return result


@torch.inference_mode()
def run(model, tokenizer, args, prompts, stream, *, plugins=None):
    vocab = model.config.vocab_size
    if not BASE.top_k <= vocab <= 2**20:
        raise ValueError("vocabulary outside supported address range")
    eos = stop_ids(
        tokenizer.eos_token_id, model.config.eos_token_id, model.generation_config.eos_token_id
    )
    valid = set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    allowed = (valid | eos) & set(range(min(vocab, model.get_input_embeddings().num_embeddings)))
    if not eos or not eos <= allowed:
        raise ValueError("missing or invalid EOS")
    excluded = sorted(set(range(vocab)) - allowed)
    print(
        f"Allowed ID ranges for {args.model}",
        [(i, i in allowed) for i in range(vocab) if i == 0 or (i in allowed) != (i - 1 in allowed)],
        file=sys.stderr,
        flush=True,
    )
    blocked = torch.tensor(excluded, device=args.device, dtype=torch.long)
    token_ids = torch.arange(vocab, device=args.device)
    revision = args.revision or getattr(model.config, "_commit_hash", None)
    if not revision and re.fullmatch("[0-9a-f]{40}", args.snapshot.resolve().name):
        revision = args.snapshot.resolve().name
    config_hash = hashlib.sha256((args.snapshot / "config.json").read_bytes()).hexdigest()
    metadata = dict(
        schema="wmtrace.qwen/1",
        model=args.model,
        revision=revision or "local-config-sha256:" + config_hash,
        config_sha256=config_hash,
        horizon=args.horizon,
        field="splitmix64-32-12-20-v1",
        key=DEMO_KEY,
        eos_ids=sorted(eos),
        vocab_size=vocab,
        masked_ids=len(excluded),
        batch=args.batch,
        device=args.device,
        dtype=str(model.dtype),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
    )
    if plugins:
        metadata["plugins"] = {name: describe(plugin) for name, plugin in plugins.items()}
        metadata["blocked_ids"] = excluded
    for index, prompt in enumerate(prompts):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids or len(prompt_ids) + args.horizon > model.config.max_position_embeddings:
            raise ValueError(f"empty or too-long prompt {index}")
        prefill = model(
            input_ids=torch.tensor([prompt_ids], device=args.device),
            use_cache=True,
            logits_to_keep=1,
        )
        raw = prefill.logits[0, -1].float().cpu()
        raw[excluded] = -torch.inf
        winners, evidence = first_draw(raw, prompt_ids, args, plugins=plugins)
        paths = {(seed, t): [t] for seed, row in winners.items() for t in row.values()}
        keys = sorted(key for key in paths if key[1] not in eos)
        if args.horizon > 1:
            for start in range(0, len(keys), args.batch):
                batch = keys[start : start + args.batch]
                continue_batch(
                    model, prefill.past_key_values, batch, paths, eos, blocked, token_ids, args
                )
        labels = {}
        for seed, row in winners.items():
            arms = {name: paths[seed, token] for name, token in row.items()}
            used = set(t for path in arms.values() for t in path)
            for token in used - labels.keys():
                labels[token] = tokenizer.decode([token], clean_up_tokenization_spaces=False)
            record = dict(
                metadata,
                prompt_index=index,
                prompt=prompt,
                prompt_ids=prompt_ids,
                seed=seed,
                arms=arms,
                labels={str(t): labels[t] for t in used},
                first=evidence[seed],
                first_sha256=hashlib.sha256(compact(evidence[seed]).encode()).hexdigest(),
            )
            stream.write(compact(record) + "\n")
            stream.flush()
        print(
            f"{args.model} {index + 1}/{len(prompts)}: {len(paths)} paths",
            file=sys.stderr,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    methods = [k for k in WATERMARKS if k != "plain"]
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=methods,
        default=methods,
        help="one-step watermark processors (default: all)",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="SLUG=SOURCE:OBJECT",
        help="add a trusted Python watermark to the selected built-ins (repeatable)",
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error("duplicate processor")
    if not (1 <= args.seeds < 2**32 and 1 <= args.horizon <= 4096 and args.batch > 0):
        parser.error("invalid seed count, horizon or batch size")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if (
        not isinstance(prompts, list)
        or not prompts
        or not all(isinstance(p, str) and p.strip() for p in prompts)
    ):
        parser.error("expected a nonempty JSON list of nonempty prompts")
    try:
        plugins = load_plugins(args.plugin)
    except (ValueError, ImportError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(2)
    offline = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, **offline)
    bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported()
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot,
            dtype=torch.bfloat16 if bf16 else torch.float32,
            attn_implementation="sdpa",
            use_safetensors=True,
            **offline,
        )
        .eval()
        .to(args.device)
    )
    with args.output.open("x", encoding="utf-8") as stream:
        run(model, tokenizer, args, prompts, stream, plugins=plugins)


if __name__ == "__main__":
    main()
