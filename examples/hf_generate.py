"""Generate both continuations with a public demo key, on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, WatermarkLogitsProcessor

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROMPT = (
    "Write a vivid 300-word story about a lighthouse keeper who discovers "
    "a mysterious letter in a glass bottle. Begin in the middle of a storm."
)
KEY = 15485863  # Public example, never use for provenance.
GAMMA = 0.25
BIAS = 2.0
SEED = 2026
GENERATION = {
    "max_new_tokens": 128,
    "min_new_tokens": 128,
    "do_sample": True,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 50,
}


@torch.inference_mode()
def generate(snapshot: Path | None = None) -> dict:
    torch.set_num_threads(2)
    source = snapshot or MODEL
    load_opts = {"local_files_only": True} if snapshot else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False, **load_opts)
    model = (
        AutoModelForCausalLM.from_pretrained(
            source,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
            **load_opts,
        )
        .cpu()
        .eval()
    )
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prefix = inputs["input_ids"][0].tolist()
    wm = WatermarkLogitsProcessor(
        vocab_size=model.config.vocab_size,
        device="cpu",
        greenlist_ratio=GAMMA,
        bias=BIAS,
        hashing_key=KEY,
        seeding_scheme="lefthash",
        context_width=1,
    )

    def sample(processors):
        torch.manual_seed(SEED)
        output = model.generate(**inputs, logits_processor=processors, **GENERATION)
        ids = output[0, len(prefix) :].tolist()
        pieces = [tokenizer.decode([t], clean_up_tokenization_spaces=False) for t in ids]
        # Byte-level tokens can split Unicode characters. Fail loudly if pieces
        # would render a misleading trace for this particular example.
        if "".join(pieces) != tokenizer.decode(ids, clean_up_tokenization_spaces=False):
            raise ValueError("This continuation needs a byte-aware display decoder")
        return {"ids": ids, "pieces": pieces}

    return {
        "model": MODEL,
        "tokenizer": MODEL,
        "revision": REVISION,
        "device": "cpu",
        "dtype": "float32",
        "attention": "eager",
        "threads": torch.get_num_threads(),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "prompt": PROMPT,
        "prompt_ids": prefix,
        "generation": GENERATION,
        "sampling_seed": SEED,
        "scheme": "lefthash",
        "context_width": 1,
        "vocab_size": model.config.vocab_size,
        "key": KEY,
        "gamma": GAMMA,
        "bias": BIAS,
        "clean": sample([]),
        "marked": sample([wm]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Local copy of the pinned HF snapshot")
    parser.add_argument("--out", type=Path, default=Path("hf_pair.json"))
    args = parser.parse_args()
    result = generate(args.snapshot)
    payload = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    args.out.write_bytes(payload)
    print(f"Saved {args.out} (SHA-256 {hashlib.sha256(payload).hexdigest()})")
    for label in ("clean", "marked"):
        print(label, "".join(result[label]["pieces"]))
