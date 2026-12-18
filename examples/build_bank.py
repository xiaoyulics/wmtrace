"""Build the public one-token-context splice bank from the generated pair."""

import json
import random
from pathlib import Path

from wmtrace.hf import HFLeftHash

HERE = Path(__file__).resolve().parent
SEED = 319772
N = 999
CUT = 65


def main():
    import torch

    torch.set_num_threads(1)
    pair = json.loads((HERE / "hf_pair.json").read_text())
    clean, marked = pair["clean"]["ids"], pair["marked"]["ids"]
    detector = HFLeftHash(pair["vocab_size"], pair["gamma"])
    rng = random.Random(SEED)
    keys = [pair["key"]] + [rng.randrange(1, 2**31) for _ in range(N)]
    # Add each new seam as an explicit bigram. All untouched pair scores are
    # reusable because lefthash here depends on exactly one previous token.
    contexts = [clean[CUT - 1], marked[0]]
    for token in marked:
        contexts.extend([token, clean[CUT]])
    stream = tuple(clean + marked + contexts)
    a, b = len(clean), len(clean) + len(marked)
    rows = []
    for key in keys:
        s = detector.score(stream, key)
        bits = [0] + s[1:a] + [0] + s[a + 1 : b] + s[b + 1 :: 2]
        rows.append("".join(str(int(x)) for x in bits))
    data = dict(pair=pair, cut=CUT, seed=SEED, rows=rows)
    path = HERE.parent / "src" / "wmtrace" / "bank.json"
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(path)


if __name__ == "__main__":
    main()
