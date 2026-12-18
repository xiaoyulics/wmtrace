# Four more ways to change a token

The same prompt and model scores can produce very different interventions. SWEET may leave the scores untouched. Delta can determine the next token outright. DiPmark redistributes mass on a shuffled vocabulary. SynthID-Text runs a sequence of binary tournaments.

All four are [generation transforms](../src/wmtrace/extra.py). They can run on a CPU with PyTorch and no model weights. This example exercises one prefix.

~~~python
import torch
from wmtrace.algorithms import Step, transform
from wmtrace.extra import registry

step = Step(index=0, prompt_ids=(1, 2, 3), generated_ids=(), key=15485863, model="toy")
raw = torch.zeros(32)
raw[2:4] = -torch.inf
for name, method in registry().items():
    scores = transform(method, step, raw)
    assert scores[2:4].isneginf().all()
    print(name, int(scores.isfinite().sum()), float(scores.softmax(0).max()))
~~~

[The Arena](arena.md) applies each transform to an isolated float64 copy of the raw scores **before** temperature, top-k and top-p sampling. Those later filters can change the law again. A paper's distribution-preservation result under random codes does not guarantee equal outputs for a fixed key or equal distributions after filtering. The shared sampling noise is separate from the watermark key.

## `sweet` · Selective watermarking

[SWEET, Algorithm 1](https://aclanthology.org/2024.acl-long.268.pdf#page=14) gates a greenlist bias on raw next-token entropy. `SWEET(gamma=0.25, delta=2.0, threshold=1.0)` computes Shannon entropy in nats. Only a strict exceedance activates wmtrace's one-token KGW lefthash rule. A missing predecessor skips the bias. The threshold is a configurable experiment setting. A suitable value depends on the model and task.

## `delta` · Inverse sampling

[Hu et al., §4.1.2](https://arxiv.org/pdf/2310.10669#page=4) describe a point-mass reweight. `Delta(context_width=5)` maps a context-keyed uniform draw $u$ to the first token whose cumulative probability exceeds $u$, in token-ID order. Its score becomes zero and all others become $-\infty$. On that step the shared sampling field cannot change the winner.

## `dipmark` · Two probability cuts

[Wu et al., Definition 4.2](https://arxiv.org/pdf/2310.07710#page=4) combine two truncated laws on a random permutation. `DiPmark(context_width=5, alpha=0.25)` maps the shuffled cumulative probability $F$ to

$$
T(F) = \max(F-\alpha,0)+\max(F-(1-\alpha),0).
$$

A token receives the increment of $T$ over its probability interval. This keeps the middle region unchanged and accounts for tokens spanning either or both cuts. The implementation shares Gamma's permutation stream for controlled comparisons. At $\alpha=0$ it is the identity. At $\alpha=0.5$ it recovers Gamma.

Both Delta and DiPmark hash the last five available IDs by default, including the prompt suffix. If this context occurred at an earlier generation step of the current branch, they return the raw scores. The CPU generator uses wmtrace's BLAKE2s seed convention, with domains `wmdelta1` and `wmgamma1` respectively. These are local seed choices.

## `synthid` · Layered tournaments

[SynthID-Text](https://www.nature.com/articles/s41586-024-08025-4) uses tournaments to update token probabilities. For each binary layer $g$ the update is $p'_i=p_i(1+g_i-\sum_j p_jg_j)$. `SynthID()` uses 30 layers, five-token n-grams, 1,024 history slots and a 65,536-entry sampling table seeded with zero. The experiment key expands into layer keys via BLAKE2s with domain `wmsynth1`.

The stateless implementation reconstructs the [Transformers CPU processor](https://github.com/huggingface/transformers/blob/v5.14.1/src/transformers/generation/logits_process.py#L2536-L2896) from the generated suffix. Four zeros initialize the context. Prompt tokens are ignored. Repeated context hashes inside the rolling history suppress the update. Set `skip_first_ngram_calls=True` to leave the first four steps untouched. A one-step fork reconstructs the same history as if the processor had tracked the entire prefix.

[Reference tests](../tests/test_extra.py) compare 45 single-sequence score vectors across three settings with Transformers 5.14.1 and PyTorch 2.13.0 on CPU. Scores agreed exactly in these tests after converting the reference's finite floor for log-zero to a hard mask. This scope excludes other devices, production deployments and detector compatibility. The module supplies no detectors.

## Reproduce the model check

Run the [verification script](../examples/check_methods.py) from a checkout with the HF extra and the [pinned local snapshot](models.md).

~~~sh
python examples/check_methods.py --snapshot /path/to/smol-135m > check.json
~~~

The [recorded result](methods-verification.json) covers SmolLM2-135M-Instruct, one bakery prompt, generation seed 8149478 and the public demonstration key. The CLI generated eight paths of 16 tokens. An independent full-vocabulary sampler checked 1,024 decisions including revisited prefixes, using the same model, transformations and noise generator.

On the SynthID-Text path, all 16 vectors of 49,152 transformed scores matched the stateful Transformers processor after the mask conversion above. A second run reproduced the Arena and study SHA-256 digests.

| Method | Switches on 16 fixed plain prefixes | Differences after generating on its own history |
|---|---:|---:|
| KGW | 5 | 16 |
| Unigram | 3 | 3 |
| Gamma | 6 | 15 |
| SWEET | 5 | 16 |
| Delta | 6 | 16 |
| DiPmark | 6 | 16 |
| SynthID-Text | 7 | 10 |

A separate test applied each method for one step at positions 0, 3 and 8, then restored plain sampling. Twelve of the 21 forks changed the first winner. For every fork, the batch study agreed with both a fresh scheduled generation and the single-fork API. These counts describe a regression fixture. Estimating effects across prompts or seeds requires a larger design.
