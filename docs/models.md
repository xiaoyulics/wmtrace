# Compare local language models

Install the optional inference dependencies with `python -m pip install '.[hf]'`. Give each model a short alias. A factory keeps its weights unloaded until its first comparison.

~~~python
from wmtrace.arena import Arena
from wmtrace.models import HFEngine

arena = Arena(models={
    "small": lambda: HFEngine("./smol-135m"),
    "large": lambda: HFEngine("./smol-360m"),
})
report = arena.compare(
    "Describe the first sound you would hear on Mars.",
    algorithms=["plain", "kgw", "unigram", "gamma"],
    seed=2026,
    steps=32,
)
for model in report["models"]:
    for path in model["paths"]:
        print(model["id"], path["algorithm"], path["text"])
~~~

Each model gets the same user message. Within that model, every algorithm starts with the same prompt IDs. The sampling draw for a token ID at a given step stays fixed when algorithms reorder the vocabulary or histories diverge. A path stops when it emits an end token or reaches the step limit.

The example models share the same 49,152-token vocabulary, tokenizer files and single-turn chat template. For other checkpoints compare `info["vocabulary_sha256"]`, `info["template_sha256"]`, `info["tokenizer_sha256"]` and the actual `prompt_ids` before interpreting token-by-token differences across models. Equal numbers can denote different tokens under different tokenizers. In that case use within-model contrasts and inspect whole decoded responses across models. Each step is indexed by position. Even with identical tokenizers, words at the same position can refer to different things after a divergence.

## Get the example checkpoints

The [135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) and [360M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951) are separate SmolLM2-Instruct models from Hugging Face. Their weights occupy about 269 MB and 724 MB respectively on disk. To download just the six required files per model, run the following once.

~~~python
from huggingface_hub import snapshot_download
from wmtrace.engine import MODEL, REVISION
from wmtrace.models import MODEL_360M, REVISION_360M

files = [
    "model.safetensors", "config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
]
for repo, rev, folder in [
    (MODEL, REVISION, "./smol-135m"),
    (MODEL_360M, REVISION_360M, "./smol-360m"),
]:
    snapshot_download(repo, revision=rev, local_dir=folder, allow_patterns=files)
~~~

The adapter recognizes these two snapshots by file hashes. For the 360M example the SHA-256 of `model.safetensors` is `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`. The [source](../src/wmtrace/models.py) includes the reference hashes. Run the tests below from a source checkout to check the exact 360M snapshot, compare cached logits against full-prefix inference and exercise an independent synthetic GPT-2 tokenizer with padded output rows.

~~~sh
WMTRACE_SNAPSHOT_2=./smol-360m python -m unittest discover -s tests -p test_models.py -v
~~~

## Bring another checkpoint

`HFEngine(snapshot, template="auto", threads=2)` expects a local directory containing a Transformers text-only causal LM, config, tokenizer and safetensors weights. Both `model.safetensors` and sharded `model.safetensors.index.json` snapshots work. The loader requests local files, disables remote model code and rejects standalone adapter configurations. Merge any adapters first. Supply only trusted snapshots. The tests cover SmolLM2 and a small synthetic GPT-2. Architectures must support CPU float32 inference, eager attention and standard `past_key_values` decoding. A model requiring custom code, quantized kernels or multimodal inputs may need its own adapter.

- **Auto** uses the tokenizer's chat template when available. **Chat** requires one. Both supply a single user message and request the assistant prefix.
- **Raw** calls the tokenizer with `add_special_tokens=True` and skips the chat template. Pass `template="raw"` for a base model or an already formatted completion prompt.
- **Output slots** retain the model's logit dimension. IDs missing from the tokenizer or input embeddings have logits set to negative infinity. The adapter collects valid end IDs from the tokenizer, model and generation config.
- **Provenance** includes the weight, config and tokenizer digests, along with the runtime versions. For sharded weights the digest covers a sorted JSON mapping of the index and shard filenames to their SHA-256 values. Without a tokenizer JSON file, the tokenizer hash uses the vocabulary mapping. For unrecognized snapshots the model label includes the architecture and weight digest prefix. Keep the original repository and revision in your experiment record.
- **Memory** scales with all loaded models. The factory registry retains models after loading. Each adapter owns a mutable cache and resets to the prompt when a path rewinds. Serialize access and account for PyTorch's process-wide CPU thread count.

To integrate a different backend, supply an object or zero-argument factory to the same model registry. The engine exposes `vocab_size`, `eos_ids`, `context_limit` and a JSON-safe `info` dictionary. It implements `encode(prompt)`, `start(prompt_ids)`, `logits(full_prefix_ids)`, `piece(token_id)` and `decode(ids)`. Return a one-dimensional floating-point CPU tensor with a raw logit for every output slot. Keep the adapter deterministic for repeated visits to a prefix. The shared sampler and watermark transforms run outside the adapter.
