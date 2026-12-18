# ZK-Bind · Verify a detector decision

The researcher who holds a watermark key can issue a proof of either decision. A verifier needs the disputed response, a previously authenticated key commitment and a trusted verification key. Raw slot scores, the winning slot, the secret key and its blinding scalar stay with the researcher.

The Python adapter runs a local [Go prover](../proof/) using gnark's Groth16 backend over BN254. The public inputs are the key commitment, document digest, integer threshold and verdict bit. The raw proof has **128 bytes**. Its JSON envelope also carries metadata and Base64 encoding.

## Run both verdicts

From a checkout with Python 3.9+ and the Go version specified in [go.mod](../proof/go.mod), build the binary and run the integration test.

```sh
python -m pip install -e .
(cd proof && go build -o wmprove .)
WMTRACE_WMPROVE="$PWD/proof/wmprove" python -m unittest discover -s tests -p test_dispute.py -v
```

The test uses two deterministic, equal-logit sampler fixtures with six unique bigrams each. It also checks rejection after changing a commitment, flipping the verdict and corrupting a proof byte. The following example uses the same public test key. Both participants share a temporary directory here for convenience.

```python
from tempfile import TemporaryDirectory
from wmtrace import dispute

binary = "./proof/wmprove"
anchor = dispute.commitment(sk=13, blind=45)
marked = [7, 45, 60, 75, 95, 102, 127]
short = [7, 46, 56, 76, 88, 103, 113]
with TemporaryDirectory() as keys:
    setup = dispute.setup(6, keys, binary=binary)
    for ids in (marked, short):
        bundle = dispute.prove(ids, 13, 45, keys, binary=binary)
        assert dispute.verify(ids, bundle, anchor, keys, binary=binary)
        print(bundle["verdict"], bundle["bytes"], setup["vk_sha256"])
        flipped = {**bundle, "verdict": 1 - bundle["verdict"]}
        assert not dispute.verify(ids, flipped, anchor, keys, binary=binary)
```

Both inputs come from the sampler. The first crosses the detector threshold and the second falls below it. Successful verification of a zero verdict establishes that the detector returned zero. It cannot rule out generation by the model.

## Separate roles for a study

1. **Setup operator.** Generate one trusted setup per circuit version and distinct bigram count `n = len(zkbind.windows(ids))`, from 1 through 1,024. Use `dispute.setup(n, keys)` on a trusted machine. The operator obtains `n.pk` and `n.vk` with the actual decimal count in the filenames. The operation refuses to replace existing keys. Keep a record of the circuit revision and the returned verification-key SHA-256. Send the verifier only the authenticated `.vk` file through an independent channel. The prover needs both files. A fresh setup generates a new trust anchor.
2. **Key holder.** Draw independent `sk` and `blind` with `secrets.randbelow(wmtrace.poseidon.P)`. Keep both private. Before sampling, authenticate and register the decimal string `dispute.commitment(sk, blind)` together with the epoch, tokenizer revision and detector policy. Use a separate key for publicly reproducible examples.
3. **Prover.** Call `dispute.prove(ids, sk, blind, keys)` with the exact response token IDs. The adapter passes the witness over the binary's standard input, recomputes the decision locally and returns only the public fields. Store the bundle as JSON. The two field elements use decimal strings so JavaScript clients can round-trip them.
4. **Verifier.** Use `dispute.verify(ids, bundle, registered_commitment, trusted_keys)`. Supply the original registered commitment independently and point to a trusted directory containing the matching verification key. Keep the local binary under your control. A bundle's own key hash and `verified` flag cannot establish trust. The adapter recomputes the ordered unique-bigram digest and the threshold, checks the public metadata and asks the binary to verify the proof. Handle missing executables and local I/O errors separately from a rejected bundle.

Each function accepts an explicit `binary=` path. The default looks for `wmprove` on PATH. Verification can run without access to the model, key holder, original sampling slot, request nonce or proving key.

## Scope of the claim

The [fixed circuit](../proof/circuit.go) follows the relation in [ZK-Bind, Algorithm 2](https://arxiv.org/pdf/2612.28856#page=38) using 31-bit token IDs, 64 slots, a 3.2-nat cap, integer scale 64, a dither step of 160 and a signed margin check. It compares bounded slot totals in order and retains the earlier slot on ties. The verifier enforces the [wmtrace calibration](zkbind.md#decision-and-calibration) at alpha 0.0001 and the correspondence between the input response and the digest. These checks require the Python verification step in addition to the core proof.

The document digest binds ordered unique bigrams. For example, `[1, 2, 1]` and `[1, 2, 1, 2]` have the same digest. Use an authenticated copy of the full transcript to establish exact multiplicity, source or time. The circuit makes no claim about a particular model's inference, its logits, the identity of the writer or the circumstances of an edit.

This is research software. Local setup assumes an honest setup operator and a trustworthy execution environment. There is no multiparty setup ceremony, transparency service, client authentication or query quota in the adapter. The paper's [operational protocol](https://arxiv.org/pdf/2612.28856#page=40) discusses those separate concerns. Python scalar arithmetic is variable-time. Keep private score reports and the proof process inside the trusted environment.
