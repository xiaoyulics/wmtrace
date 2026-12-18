# Bring your own watermark

A processor takes one immutable `Step` and one editable vector of raw logits, then returns the scores to sample. Arena supplies the model pass, sampling randomness and trace. The same function runs on its own trajectory and on each other trajectory's prefix. This lets you ask why two processors disagreed even after they generated different histories.

## Run a plugin next to a baseline

From a source checkout with `python -m pip install '.[hf]'`, run the following in Python. The default model uses the pinned 135M snapshot. See [local models](models.md) to select another checkpoint.

~~~python
from wmtrace.algorithms import KGW, load_plugin
from wmtrace.arena import Arena, inspect_arena, paired_summary

arena = Arena()
arena.register("adaptive", load_plugin("examples/my_watermark.py:mark"))
arena.register("gentle", KGW(delta=0.75))

report = arena.compare(
    "What do pulsars sound like?",
    algorithms=["plain", "kgw", "gentle", "adaptive"],
    steps=12,
    seed=2026,
)
print(paired_summary(report, reference="plain"))
print(inspect_arena(report, 0, prefix="plain"))
~~~

In our 12-step SmolLM2-135M-Instruct example with the public demo key, KGW changed the sampled token at **2 of 12** original prefixes. Letting each trajectory feed back its own sampled IDs produced **6 of 12** different positions. These answer different questions. The first fixes context at each position. The second includes any downstream effects of a history change. This single prompt gives no estimate of detection power or text quality.

Pass a function directly to `arena.register("mine", mark)` in a notebook. For the CLI, register a function or callable instance with `--plugin mine=./my_policy.py:mark` or `--plugin mine=package.module:mark`. Instantiate classes before registering them. Importing a plugin executes Python with your process permissions. Load only trusted code. Keep keys and private prompts out of distributed examples.

To try the example in a browser and then export an experiment from the terminal, run these commands from the source checkout. Stop the local server with Ctrl+C when finished.

~~~sh
wmtrace arena --live --open --plugin adaptive=examples/my_watermark.py:mark

wmtrace compare --plugin adaptive=examples/my_watermark.py:mark \
  --algorithms plain kgw unigram gamma adaptive \
  --prompt 'What do pulsars sound like?' --steps 12 --seed 2026 \
  -o pulsars.arena.json --html pulsars.html
wmtrace verify-arena pulsars.arena.json --noise
~~~

## Write a transform

The following [runnable example](../examples/my_watermark.py) applies a bias only when the raw next-token entropy reaches two bits. A fresh permutation depends on position and the experiment's watermark key. It illustrates the plugin API and makes no claim about detection performance.

~~~python
import math
import torch

def mark(step, logits):
    logp = logits.log_softmax(dim=0)
    bits = -(logp.exp() * logp).nansum() / math.log(2)
    if bits >= 2.0:
        rng = step.generator("entropy-demo-v1")
        order = torch.randperm(len(logits), generator=rng, device="cpu")
        logits[order[:len(logits) // 4]] += 2.0
    return logits

mark.wmtrace_params = {"min_bits": 2.0, "gamma": 0.25, "delta": 2.0}
~~~

| Input | Meaning |
| --- | --- |
| `step.index` | Zero-based index of the next generated token. |
| `step.prompt_ids` | Tuple after tokenization and any model-specific prompt template. |
| `step.generated_ids` | Tuple of tokens already emitted on the prefix being evaluated. |
| `step.prefix_ids` | Concatenation of the two tuples. |
| `step.model` | Registered model alias. Use this for model-specific resources. |
| `step.key` | Experiment watermark key. Keep it separate from the generation seed. |
| `step.generator(stream)` | Fresh PyTorch CPU generator for this key, output position and nonempty string label. |
| `logits` | Private CPU float64 vector of length equal to the model output vocabulary. An entry at negative infinity is unavailable. |

Return a one-dimensional, floating-point CPU tensor of the same size. In-place edits to the supplied copy are safe. Arena rejects NaNs, positive infinity, an empty finite support and attempts to enable masked IDs. The returned scores are copied to float64. A zero-dimensional scalar or a sampled token ID cannot describe the distribution needed for this comparison.

**Order of operations**. The processor sees every model score before temperature, top-k and top-p filtering. Arena applies these settings to the returned scores, then uses the same Gumbel draw at each matching generation index and token ID. No common ordering of ranks is required. Across different tokenizers, equal integers can represent unrelated units. Interpret token comparisons within one vocabulary.

For an existing stateless Hugging Face logits processor, wrap its batch dimension. Construct any vocabulary-dependent objects for the correct model. Check that the upstream processor uses the intended key and CPU device.

~~~python
def wrap(processors):
    import torch

    def mark(step, logits):
        ids = torch.tensor([step.prefix_ids], dtype=torch.long, device="cpu")
        return processors[step.model](ids, logits[None, :])[0]

    return mark
~~~

Any token-specific randomness inside your algorithm belongs to the watermark. Use a private generator. Calling `step.generator("mask")` twice at the same index restarts the same stream. Reuse the returned generator for successive draws, or supply distinct labels for distinct streams. The evaluator checks for changes to the global Torch CPU RNG, restores it and rejects a processor that changed it. Other random sources, external services and mutable objects remain the plugin author's responsibility. Serialize calls in a process that uses Torch randomness.

**Reconstruct history from the input.** Arena can evaluate several different prefixes of the same length in any order. Keep counters, recurrent state and repeated-context checks specific to the supplied prefix. An algorithm that directly replaces the sampling random numbers needs a different coupling design. The current interface covers score transformations before sampling.

## Implemented mechanisms

| Registry ID | Constructor | Behavior |
| --- | --- | --- |
| `plain` | `Plain()` | Preserve the model distribution before the common sampler. |
| `kgw` | `KGW(gamma=0.25, delta=2.0)` | Add δ to a fraction γ of token IDs selected using the previous token. |
| `unigram` | `Unigram(gamma=0.25, delta=2.0)` | Use one fixed greenlist for the whole vocabulary under the chosen key. |
| `gamma` | `Gamma(context_width=5)` | Shuffle probabilities and retain the right half of the cumulative probability mass. |
| `sweet` | `SWEET(threshold=1.0)` | Apply KGW when raw entropy exceeds the threshold in nats. |
| `delta` | `Delta(context_width=5)` | Use a context-keyed inverse CDF draw for a point mass. |
| `dipmark` | `DiPmark(context_width=5, alpha=0.25)` | Cut a shuffled CDF at two probability levels. |
| `synthid` | `SynthID(ngram_len=5, depth=30)` | Reconstruct generated-token history and run binary tournaments. |

Import the constructors from `wmtrace`. See the [implementation details, paper references and parity tests](methods.md) for the four additional processors. Run `wmtrace methods` to inspect the full defaults and source fingerprints. These are generation methods. Detector support is separate.

**KGW.** The soft greenlist mechanism comes from [Kirchenbauer et al.](https://proceedings.mlr.press/v202/kirchenbauer23a.html). We use the one-token CPU [Transformers lefthash convention](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/logits_process.py). The seed is the key times the previous token ID modulo 2⁶⁴ − 1. We select the first ⌊γV⌋ IDs from a CPU Torch permutation of all V output IDs. This includes masked positions in the partition. The mask remains in force.

**Unigram.** The fixed partition follows [Zhao et al.](https://arxiv.org/abs/2306.17439). To match the [authors' implementation](https://github.com/XuandongZhao/Unigram-Watermark/blob/main/gptwm.py) for nonnegative signed 64-bit keys on little-endian systems, we use SHA-256 of the eight little-endian key bytes. NumPy's default generator shuffles a Boolean vector, seeded with the first four digest bytes read little-endian. The same encoding also handles unsigned keys above 2⁶³ − 1. We chose γ = 0.25 for comparison with KGW. A fixed key and vocabulary size yield a fixed partition.

**Gamma reweighting.** The transform implements [Hu et al., Definition 13](https://arxiv.org/pdf/2310.10669). Let F be the CDF of the raw softmax in a keyed permutation. Replace F by max(0, 2F − 1). An atom entirely to the left of the midpoint is masked. An atom to the right gets twice its probability. A straddling atom keeps twice the part above the midpoint. The implementation uses log offsets on the right to preserve tiny probabilities. The name Gamma here refers to this CDF transform.

We use a local code generator. Hash the key and up to the last five token IDs as little-endian 64-bit integers with BLAKE2s, eight digest bytes, personalization `wmgamma1`. The digest seeds the CPU Torch permutation. A context already visited during this continuation gets the identity transform. Context history resets for a new path and includes the prompt suffix used at step zero. This code schedule differs from other implementations. The paper's averaging identity for uniform random permutations concerns the original distribution. Later temperature scaling and truncation can change that average. We make no distribution-preservation or security claim for the complete sampler.

## Check a plugin before a study

Test determinism, prefix dependence, extreme logits, masked vocabulary entries and the null setting. Compare short runs again after permuting algorithm registration order. Use `wmtrace.algorithms.transform` in unit tests to exercise the same validation as live generation.

~~~sh
python -m unittest discover -s tests -p test_algorithms.py -v
~~~

The suite includes a Transformers CPU parity check, two Unigram mask vectors, and a Gamma test that evaluates all 24 permutations of one four-atom distribution. It also checks repeated contexts and plugin input isolation. See [the test cases](../tests/test_algorithms.py) for the exact inputs.

The recording includes the registry ID, implementation name, public parameters and a SHA-256 digest of the containing source file when available. Plugins can declare a JSON-compatible dictionary named `wmtrace_params` as an attribute of the callable. Include only public data. The digest may be absent for interactive definitions and covers only one file. Record dependency versions, external resources, keys and configuration separately as appropriate. Keep source files unchanged between loading and recording.
