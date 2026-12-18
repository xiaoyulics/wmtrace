"""Rescore the actual Qwen prefixes with 16 public demo keys. No new continuations.

Run from a source checkout with PYTHONPATH=src, an offline snapshot and the
appropriate device. The slot-zero, plain, config and prompt checks are mandatory.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

from wmtrace.algorithms import Step, builtins, describe, transform
from wmtrace.qwen import ARMS, PANELS, BASE, DEMO_KEY, bundled_paths

KEYS = [DEMO_KEY] + [
    int.from_bytes(hashlib.sha256(f"wmtrace.public.slot.{n}".encode()).digest()[:4], "big")
    for n in range(1, 16)
]


def first_scores(raw, processor, step):
    marked = transform(processor, step, raw)
    ids = marked.argsort(descending=True, stable=True)[: BASE.top_k]
    ids = ids[marked[ids].isfinite()]
    return [[i, x, y] for i, x, y in zip(ids.tolist(), raw[ids].tolist(), marked[ids].tolist())]


def anchor_rows(index):
    raw = gzip.open(bundled_paths()[index], "rb").read()
    model = list(PANELS)[index]
    if hashlib.sha256(raw).hexdigest() != PANELS[model][1]:
        raise ValueError("unexpected reference digest")
    return [json.loads(r) for r in raw.splitlines()[::64]]


@torch.inference_mode()
def capture(args):
    anchors = anchor_rows(list(PANELS).index(args.model))
    cfg = hashlib.sha256((args.snapshot / "config.json").read_bytes()).hexdigest()
    if cfg != anchors[0]["config_sha256"]:
        raise ValueError("config.json does not match pinned model")
    offline = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, **offline)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
            **offline,
        )
        .eval()
        .to(args.device)
    )
    eos = set(anchors[0]["eos_ids"])
    size = model.config.vocab_size
    valid = set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    allowed = (valid | eos) & set(range(min(size, model.get_input_embeddings().num_embeddings)))
    exclude = sorted(set(range(size)) - allowed)
    if len(exclude) != anchors[0]["masked_ids"]:
        raise ValueError("output mask mismatch")
    registry = builtins()
    data = dict(
        schema="wmtrace.key-scores/1",
        model=args.model,
        revision=anchors[0]["revision"],
        panel_sha256=PANELS[args.model][1],
        config_sha256=cfg,
        keys=KEYS,
        blocked_ids=exclude,
        device=args.device,
        dtype=str(model.dtype),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        processors={k: describe(v) for k, v in registry.items()},
        prompts=[],
    )
    for index, row in enumerate(anchors):
        ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        if ids != row["prompt_ids"]:
            raise ValueError("prompt tokenization mismatch")
        out = model(
            input_ids=torch.tensor([ids], device=args.device), use_cache=True, logits_to_keep=1
        )
        raw = out.logits[0, -1].float().cpu()
        raw[exclude] = -torch.inf
        steps = [Step(0, tuple(ids), (), key, args.model) for key in KEYS]
        scores = {}
        for arm in ("plain", *ARMS):
            result = [
                first_scores(raw, registry[arm], step)
                for step in (steps[:1] if arm == "plain" else steps)
            ]
            if result[0] != [r[:3] for r in row["first"][arm]]:
                raise ValueError(f"first scores differ from recording at {index}/{arm}")
            scores[arm] = result
        data["prompts"].append(scores)
        print(f"{args.model} {index + 1}/{len(anchors)} verified", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--model", choices=list(PANELS), required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = capture(args)
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(raw, mtime=0))
    print(hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
