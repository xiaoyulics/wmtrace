"""Public-only ZK-Bind request replay as an explicit Arena plugin.

A fixed request selects the token inside this processor. Arena's Gumbel
field has no effect on the result. See docs/bind-demo.md before comparing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from . import zkbind
from .race import Policy


@dataclass(frozen=True)
class PublicZKBind:
    """Use the public Step.key and a fixed, recorded request for every prefix."""

    slot: int = 45
    nonce: int = 9003
    temperature: float = 1.0
    top_k: int = 128

    def __post_init__(self):
        if type(self.slot) is not int or not 0 <= self.slot < 64:
            raise ValueError("slot must be an integer from 0 through 63")
        if type(self.nonce) is not int or not 0 <= self.nonce < 1 << 64:
            raise ValueError("nonce must be an unsigned 64-bit integer")
        Policy(temperature=self.temperature, top_k=self.top_k, top_p=1)

    @property
    def wmtrace_params(self):
        return dict(
            public_only=True,
            coupling="fixed_request",
            slot=self.slot,
            nonce=str(self.nonce),  # exact across JavaScript JSON round trips
            temperature=self.temperature,
            top_k=self.top_k,
            rho=0.992,
            kappa=6,
        )

    def __call__(self, step, logits):
        import torch

        if not step.prefix_ids:
            raise ValueError("ZK-Bind needs a preceding token")
        ids = logits.argsort(descending=True, stable=True)[: self.top_k]
        winner = zkbind.sample(
            ids.tolist(),
            (logits[ids] / self.temperature).tolist(),
            step.prefix_ids[-1],
            step.key,
            self.slot,
            self.nonce,
            top_k=self.top_k,
            rho=0.992,
            kappa=6,
        )
        # The copula race already selected its winner. A singleton support
        # prevents Arena from making a second stochastic choice.
        out = torch.full_like(logits, -math.inf)
        out[winner] = 0.0
        return out


demo = PublicZKBind()
