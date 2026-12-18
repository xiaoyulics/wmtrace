# Replay a real Transformers watermark

One prompt, two 128-token continuations. The [recorded pair](../examples/hf_pair.json)
comes from [SmolLM2-135M-Instruct at revision 12fd25f](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).
Both runs used the same prompt, sampling parameters and initial random seed. Only
the second run applied the [Transformers watermark logits processor](https://huggingface.co/docs/transformers/en/internal/generation_utils#transformers.WatermarkLogitsProcessor).
The JSON contains the prompt, exact token IDs, per-token display strings and generation settings.
It does not include model weights.

## Inspect without downloading weights

Run from the repository root with the package and PyTorch installed.

```python
import json
from pathlib import Path
from wmtrace.hf import HFLeftHash

pair = json.loads(Path("examples/hf_pair.json").read_text(encoding="utf-8"))
detector = HFLeftHash(pair["vocab_size"], pair["gamma"])
for label in ("clean", "marked"):
    ids = tuple(pair[label]["ids"])
    scores = detector.score(ids, pair["key"])
    print(label, sum(scores[1:]), "/", len(scores) - 1)
```

| Continuation | Green tokens | Scored tokens | Fraction |
| --- | ---: | ---: | ---: |
| Clean | 35 | 127 | 27.56% |
| Marked | 65 | 127 | 51.18% |

These are counts from a **single pair**. The fixed public example key 15485863
does not come from a random-key trial. Comparisons against reference keys on this
fixture are descriptive. The pair cannot establish detection power, a false-positive
rate or authorship. Any splices constructed from it are token-level edits to the
recorded continuations.

## What matches

* CPU, `lefthash`, one preceding token, repeated bigrams included. Supply the
  exact vocabulary size used by the generator and the original token IDs.
  Decoding and tokenizing again can change the sequence.
* Each distinct preceding token determines a CPU PyTorch permutation. The first
  `int(vocab_size * gamma)` entries are green. The score records membership, not
  the magnitude of the logit bias. The implementation groups identical preceding
  tokens per call and uses its own generator.
* Prompt, padding and automatically added BOS tokens should be removed. The
  first continuation token has no observed predecessor and gets `None`. An
  inserted fragment has a new predecessor at the seam, so recompute that score.
* CUDA, MPS, selfhash and other token-generation conventions are outside this
  adapter's parity tests. A different RNG implementation can change the results.
  The tests compare actual biased logits and detector counts. They make no
  assertion about the upstream detector's p-values or decision threshold.

## Reproduce

The saved run used PyTorch 2.13.0 and Transformers 5.14.1. The following commands
run the offline parity tests, then generate a fresh pair using the pinned model
and tokenizer. Only generation needs the model download (about 269 MB).

```sh
python -m pip install -e . 'torch==2.13.0' 'transformers==5.14.1'
python -m unittest discover -s tests -p test_hf.py -v
python examples/hf_generate.py --out replay.json
```

For offline generation, pass `--snapshot /path/to/pinned/snapshot` with the
original tokenizer, configs and safetensors file from the linked revision.
The script assumes the supplied directory is that exact snapshot. The recorded
weight file has SHA-256
`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
Sampling can vary across platforms and package versions. The frozen token IDs
let you test the scoring stage independently of generation.
