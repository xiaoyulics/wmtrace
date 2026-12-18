"""Optional CPU replay of Hugging Face's one-token lefthash watermark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class HFLeftHash:
    """Match CPU WatermarkLogitsProcessor(greenlist_ratio=gamma, context_width=1).

    Supply continuation token IDs without prompt, padding or added special tokens.
    The first token lacks its original context. Each subsequent occurrence counts.
    """

    vocab_size: int
    gamma: float = 0.25
    name: ClassVar[str] = "hf-lefthash"

    def __post_init__(self) -> None:
        if type(self.vocab_size) is not int or self.vocab_size < 2:
            raise ValueError("vocab_size must be an integer >= 2")
        if not 0 < self.gamma < 1 or int(self.gamma * self.vocab_size) == 0:
            raise ValueError("gamma must specify a nonempty proper greenlist")

    def score(self, ids: tuple[int, ...], key: int) -> list[float | None]:
        """Return 1 for a green token, 0 for a miss and None for missing context."""
        if type(key) is not int or not 0 <= key < 2**64:
            raise ValueError("expected an unsigned 64-bit integer key")
        positions: dict[int, list[int]] = {}
        for i, token in enumerate(ids):
            if type(token) is not int or not 0 <= token < self.vocab_size:
                raise ValueError(f"token at index {i} is outside the vocabulary")
            if i:
                positions.setdefault(ids[i - 1], []).append(i)

        import torch

        scores: list[float | None] = [None] * len(ids)
        rng = torch.Generator(device="cpu")
        size = int(self.gamma * self.vocab_size)
        # Group equal prefixes to replay each permutation once. Nothing about
        # the caller's tokens or keys is cached between invocations.
        for previous, indices in positions.items():
            rng.manual_seed((key * previous) % (2**64 - 1))
            green = torch.randperm(self.vocab_size, generator=rng, device="cpu")[:size]
            for i in indices:
                scores[i] = float((green == ids[i]).any().item())
        return scores
