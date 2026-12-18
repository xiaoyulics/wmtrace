"""An example plugin that applies a random greenlist only above an entropy floor."""

import math


def mark(step, logits):
    import torch

    logp = logits.log_softmax(dim=0)
    p = logp.exp()
    entropy_bits = -(p * logp).nansum() / math.log(2)
    if entropy_bits >= mark.wmtrace_params["min_bits"]:
        rng = step.generator("entropy-demo-v1")
        order = torch.randperm(len(logits), generator=rng, device="cpu")
        size = int(len(logits) * mark.wmtrace_params["gamma"])
        logits[order[:size]] += mark.wmtrace_params["delta"]
    return logits


mark.wmtrace_params = {"min_bits": 2.0, "gamma": 0.25, "delta": 2.0}
