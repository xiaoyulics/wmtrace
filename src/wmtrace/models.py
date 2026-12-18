"""Local CPU adapter for text-only Hugging Face causal language models."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from .engine import Engine, MODEL, REVISION, _FILES

MODEL_360M = "HuggingFaceTB/SmolLM2-360M-Instruct"
REVISION_360M = "a10cc1512eabd3dde888204e902eca88bddb4951"
_FILES_360M = {
    **_FILES,
    "config.json": "224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee",
    "model.safetensors": "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e",
}


def _digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _json_digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _manifest(root):
    """Fingerprint local inputs before allocating the model."""
    if not (root / "config.json").is_file():
        raise ValueError("expected a local model directory containing config.json")
    if (root / "adapter_config.json").exists():
        raise ValueError("merge adapter weights into a standalone local model first")
    name = "model.safetensors"
    index = name + ".index.json"
    if (root / name).is_file():
        weights = _digest(root / name)
    elif (root / index).is_file():
        mapping = json.loads((root / index).read_text("utf-8")).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected a nonempty safetensors weight_map")
        for shard in mapping.values():
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or not shard.endswith(".safetensors")
                or not (root / shard).is_file()
            ):
                raise ValueError("expected local safetensors shard files")
        weights = _json_digest({p: _digest(root / p) for p in {index, *mapping.values()}})
    else:
        raise ValueError("expected model.safetensors or model.safetensors.index.json")
    files = {
        p: _digest(root / p)
        for p in [*_FILES, "chat_template.jinja", "added_tokens.json"]
        if p != name and (root / p).is_file()
    }
    files[name] = weights
    return files


def _stop_ids(*values):
    ids = set()
    for value in values:
        if value is None:
            continue
        ids.update(value if isinstance(value, (list, tuple)) else (value,))
    return {v for v in ids if type(v) is int and v >= 0}


def _context_limit(config, tokenizer):
    candidates = [
        getattr(config, "max_position_embeddings", None),
        getattr(config, "n_positions", None),
        getattr(config, "max_sequence_length", None),
        getattr(tokenizer, "model_max_length", None),
    ]
    # Some tokenizers use a very large sentinel for an unspecified limit.
    limits = [v for v in candidates if type(v) is int and 0 < v < 2**31]
    if not limits:
        raise ValueError("model and tokenizer do not specify a supported context length")
    return min(limits)


class HFEngine(Engine):
    """Load a local Transformers safetensors snapshot with a native architecture.

    One instance owns one active CPU decode stream. Use start(prompt_ids) to
    reset it and logits(full_ids) to extend or revisit a prefix. No model ID
    is fetched or remote model code enabled. The tokenizer's chat template
    is applied automatically when available. Use template='raw' to bypass it.
    """

    def __init__(self, snapshot, *, template="auto", threads=2):
        if template not in ("auto", "chat", "raw"):
            raise ValueError("template must be auto, chat or raw")
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        root = Path(snapshot).expanduser().resolve()
        files = _manifest(root)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        options = dict(local_files_only=True, trust_remote_code=False)
        self._tokenizer = AutoTokenizer.from_pretrained(root, **options)
        chat = self._tokenizer.chat_template
        if template == "auto":
            template = "chat" if chat else "raw"
        if template == "chat" and not chat:
            raise ValueError("template='chat' requires a tokenizer chat template")
        self.template = template
        dtype = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self._model = (
            AutoModelForCausalLM.from_pretrained(
                root,
                **options,
                use_safetensors=True,
                attn_implementation="eager",
                **{dtype: torch.float32},
            )
            .cpu()
            .eval()
        )
        config = self._model.config
        self.context_limit = _context_limit(config, self._tokenizer)
        self.vocab_size = int(config.vocab_size)
        vocab = self._tokenizer.get_vocab()
        inputs = self._model.get_input_embeddings().num_embeddings
        self._valid = frozenset(i for i in vocab.values() if 0 <= i < min(inputs, self.vocab_size))
        if not self._valid:
            raise ValueError("no token IDs usable by both tokenizer and model")
        self._blocked = sorted(set(range(self.vocab_size)).difference(self._valid))
        self.eos_ids = _stop_ids(
            self._tokenizer.eos_token_id,
            getattr(config, "eos_token_id", None),
            getattr(self._model.generation_config, "eos_token_id", None),
        ).intersection(self._valid)
        self._keep_last = "logits_to_keep" in inspect.signature(self._model.forward).parameters
        weights = files["model.safetensors"]
        model, revision = f"{config.model_type}-{weights[:12]}", None
        if files == _FILES_360M:
            model, revision = MODEL_360M, REVISION_360M
        elif files == _FILES:
            model, revision = MODEL, REVISION
        self.info = {
            "model": model,
            "revision": revision,
            "weights_sha256": weights,
            "config_sha256": files["config.json"],
            "tokenizer_sha256": files.get("tokenizer.json") or _json_digest(vocab),
            "vocabulary_sha256": _json_digest(vocab),
            "template": template,
            "template_sha256": _json_digest(chat) if template == "chat" else None,
            "vocab_size": self.vocab_size,
            "masked_ids": len(self._blocked),
            "context_limit": self.context_limit,
            "eos_ids": sorted(self.eos_ids),
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "attention": "eager",
            "dtype": "float32",
        }
        self._prompt = self._prefix = ()
        self._cache = self._last = None

    def encode(self, prompt):
        if self.template == "chat":
            return super().encode(prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        ids = self._tokenizer.encode(prompt, add_special_tokens=True)
        self._validate(ids)
        return ids

    def _validate(self, ids):
        super()._validate(ids)
        if any(i not in self._valid for i in ids):
            raise ValueError("prefix contains a padded or unknown token ID")

    def _advance(self, ids):
        import torch

        ids = tuple(ids)
        # Models without a KV cache must see the whole sequence on every call.
        inputs = ids if self._cache is not None else self._prefix + ids
        kwargs = {"logits_to_keep": 1} if self._keep_last else {}
        with torch.inference_mode():
            output = self._model(
                input_ids=torch.tensor([inputs], device="cpu", dtype=torch.long),
                past_key_values=self._cache,
                use_cache=True,
                return_dict=True,
                **kwargs,
            )
            last = output.logits[0, -1].float().clone()
            if last.shape != (self.vocab_size,):
                raise ValueError("logit dimension differs from config.vocab_size")
            if self._blocked:
                last[self._blocked] = -torch.inf
        self._cache = getattr(output, "past_key_values", None)
        self._prefix += ids
        self._last = last

    def logits(self, prefix):
        # Re-prefill on a rewind. Not all caches implement crop, and sliding
        # windows can discard state needed to revisit an earlier branch.
        if self._prompt and tuple(prefix[: len(self._prefix)]) != self._prefix:
            self._validate(prefix)
            if tuple(prefix[: len(self._prompt)]) != self._prompt:
                raise ValueError("prefix differs from the active prompt; call start() first")
            self.start(self._prompt)
        return super().logits(prefix)
