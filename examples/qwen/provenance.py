"""Record on-policy tool traces and private-key ZK-Bind continuations on a GPU."""

import argparse
import gzip
import hashlib
import json
import os
import random
import secrets
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from wmtrace import zkbind
from wmtrace.fixture import ARMS, TASKS, episode
from wmtrace.poseidon import P

PROMPTS = [
    "An astronomer opened the old observatory notebook and found a map of",
    "To understand how a bridge carries weight, imagine a simple experiment with",
    "A practical guide to growing herbs on a small balcony begins with",
    "When a river changes its course, the first sign we often see is",
]


@torch.inference_mode()
def run(args):
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(args.snapshot, **opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
            **opts,
        )
        .to("cuda")
        .eval()
    )
    labels = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 5)]
    assert all(len(a) == 1 for a in labels)
    label_ids = [a[0] for a in labels]

    def policy(prompt, names):
        ids = tok(prompt, return_tensors="pt").input_ids.cuda()
        raw = model(ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        return dict(zip(names, raw[label_ids[: len(names)]].softmax(0).tolist()))

    def generate(prompt, index, arm):
        rng = random.Random(7800 + index)
        slot, nonce = zkbind.new_request()
        ids = tok(prompt, return_tensors="pt").input_ids.cuda()
        tokens, seen, past = [], set(), None
        while len(seen) < 64:
            if len(tokens) >= 65:
                raise RuntimeError("response repeated a masked bigram")
            out = model(ids, use_cache=True, past_key_values=past, logits_to_keep=1)
            past = out.past_key_values
            raw = out.logits[0, -1, : len(tok)].float()
            raw[tok.all_special_ids] = -torch.inf
            # Match both arms at exactly 64 distinct response bigrams without
            # discarding or retrying low-diversity continuations.
            if tokens:
                blocked = [v for h, v in seen if h == tokens[-1]]
                if blocked:
                    raw[blocked] = -torch.inf
            candidates = raw.argsort(descending=True, stable=True)[:128]
            values = raw[candidates]
            if arm == "marked":
                token = zkbind.sample(
                    candidates.tolist(), values.tolist(), ids[0, -1].item(), sk, slot, nonce
                )
            else:
                token = rng.choices(candidates.tolist(), values.softmax(0).tolist())[0]
            if tokens:
                seen.add((tokens[-1], token))
            tokens.append(token)
            ids = torch.tensor([[token]], device="cuda")
        return dict(
            prompt=prompt,
            arm=arm,
            tokens=tokens,
            text=tok.decode(tokens),
            pieces=[tok.decode([t]) for t in tokens],
        )

    sk, blind = secrets.randbelow(P - 1) + 1, secrets.randbelow(P)
    with args.private.open("x") as private:
        json.dump([str(sk), str(blind)], private)
    info = dict(
        model=args.model,
        revision=args.snapshot.name,
        gpu=torch.cuda.get_device_name(),
        job=os.environ.get("PBS_JOBID", "local").split(".")[0],
        torch=torch.__version__,
        transformers=transformers.__version__,
        config_sha256=hashlib.sha256((args.snapshot / "config.json").read_bytes()).hexdigest(),
        label_ids=label_ids,
        trace={"runs": {a: [] for a in ARMS}},
        traj={"runs": []},
        zk=[],
    )
    for i in range(len(TASKS)):
        for arm in ARMS:
            info["trace"]["runs"][arm].append(episode(i, arm, policy))
        info["traj"]["runs"].append(episode(i, "traj", policy))
        print("finished", TASKS[i])
    for i, prompt in enumerate(PROMPTS):
        for arm in ["plain", "marked"]:
            entry = generate(prompt, i, arm)
            info["zk"].append(entry)
            print("finished", i, arm, len(entry["tokens"]))
    with gzip.open(args.output, "xt") as f:
        json.dump(info, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
