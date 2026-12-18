"""One CPU stream of real next-token logits, with rewindable attention state.

The optional torch/transformers dependencies are imported only on construction.
An Engine owns mutable KV state. Use a separate instance for simultaneous streams.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
# Fingerprints of the exact CPU fixture. Hashes cover all required inputs,
# including the prompt template carried in tokenizer_config.json.
_FILES = {
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
}


def _snapshot(snapshot):
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(MODEL, revision=REVISION, allow_patterns=list(_FILES))
    root = Path(snapshot)
    for name, digest in _FILES.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"missing {name} in {MODEL} snapshot")
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"unexpected {name} for {MODEL} at {REVISION}")
    return root


class Engine:
    """Pinned SmolLM2 engine. A supplied snapshot is loaded entirely offline.

    Call start(prompt_ids) once per session. Within that session every continuation
    is decoded one token at a time, even when jumping directly to a distant prefix.
    This fixes the shape of every model invocation regardless of branch order.
    CPU thread count is a process-wide PyTorch setting.
    """

    def __init__(self, snapshot=None, *, threads: int = 2):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        root = _snapshot(snapshot)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self._tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        # Keep the prefill template independent of any optional adjacent override.
        self._tokenizer.chat_template = json.loads(
            (root / "tokenizer_config.json").read_text(encoding="utf-8")
        )["chat_template"]
        dtype_field = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self._model = (
            AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                **{dtype_field: torch.float32},
                attn_implementation="eager",
            )
            .cpu()
            .eval()
        )
        self.vocab_size = self._model.config.vocab_size
        self.eos_ids = {self._tokenizer.eos_token_id, self._model.config.eos_token_id}
        self.context_limit = self._model.config.max_position_embeddings
        self.info = {
            "model": MODEL,
            "revision": REVISION,
            "weights_sha256": _FILES["model.safetensors"],
            "tokenizer_sha256": _FILES["tokenizer.json"],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "dtype": "float32",
            "attention": "eager",
            "vocab_size": self.vocab_size,
            "context_limit": self.context_limit,
            "eos_ids": sorted(self.eos_ids),
            "cache": "prompt prefill + single token steps",
        }
        self._prompt = ()
        self._prefix = ()
        self._cache = None
        self._last = None

    def encode(self, prompt: str) -> list[int]:
        """Apply the pinned single-turn chat template, including assistant prefix."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        ids = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()
        self._validate(ids)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a whole sequence, preserving leading whitespace and special tokens."""
        return self._tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    def piece(self, token: int) -> str:
        """Single-token display. Use decode(ids) for byte-fragmented Unicode text."""
        return self.decode([token])

    def _validate(self, ids):
        if not 1 <= len(ids) <= self.context_limit:
            raise ValueError(f"prefix must contain 1..{self.context_limit} tokens")
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("invalid token ID for the model vocabulary")

    def _advance(self, ids):
        import torch

        with torch.inference_mode():
            result = self._model(
                input_ids=torch.tensor([ids], device="cpu", dtype=torch.long),
                past_key_values=self._cache,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
        self._cache = result.past_key_values
        self._last = result.logits[0, -1].float()
        self._prefix += tuple(ids)

    def start(self, prefix: list[int]) -> None:
        """Reset to the prompt and run one deterministic prefill."""
        self._validate(prefix)
        self._prompt = tuple(prefix)
        self._cache = None
        self._prefix = ()
        self._advance(self._prompt)
        self._initial = self._last

    def logits(self, prefix: list[int]) -> torch.Tensor:
        """Return an independent float32 tensor of raw logits for a full prefix."""
        self._validate(prefix)
        prefix = tuple(prefix)
        if not self._prompt:
            self.start(prefix[:1])
        p = len(self._prompt)
        if prefix[:p] != self._prompt:
            raise ValueError("prefix differs from this prompt; call start() for a new session")
        if prefix != self._prefix:
            shared = p
            for a, b in zip(self._prefix[p:], prefix[p:]):
                if a != b:
                    break
                shared += 1
            # Rewinding to an ancestor requires its logits too. Retain only
            # the prompt and current logits and recompute that final step.
            if shared == len(prefix) and shared > p:
                shared -= 1
            if shared < len(self._prefix):
                self._cache.crop(shared)
                self._prefix = self._prefix[:shared]
                if shared == p:
                    self._last = self._initial
            for token in prefix[shared:]:
                self._advance([token])
        return self._last.clone()

    def green(self, previous: int, key: int, gamma: float) -> torch.Tensor:
        """Hugging Face lefthash, one-token context, CPU permutation."""
        import torch

        if type(previous) is not int or not 0 <= previous < self.vocab_size:
            raise ValueError("invalid context token")
        if type(key) is not int or not 0 <= key < 2**64:
            raise ValueError("key must be an unsigned 64-bit integer")
        if not 0 < gamma < 1 or int(gamma * self.vocab_size) == 0:
            raise ValueError("gamma must specify a nonempty proper greenlist")
        rng = torch.Generator(device="cpu")
        rng.manual_seed((key * previous) % (2**64 - 1))
        perm = torch.randperm(self.vocab_size, generator=rng, device="cpu")
        mask = torch.zeros(self.vocab_size, dtype=torch.bool, device="cpu")
        mask[perm[: int(gamma * self.vocab_size)]] = True
        return mask
