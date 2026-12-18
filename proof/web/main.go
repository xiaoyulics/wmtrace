//go:build js && wasm

// Browser verifier for the 64-window wmtrace study. The host supplies both
// trusted anchors independently of the response and its editable proof.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"syscall/js"

	curve "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	snark "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/logger"
)

const windows = 64
const threshold = 6163 // wmtrace.zkbind.threshold(64)

type request struct {
	Tokens                        []uint32
	Commitment, Digest, Proof, VK string
	Threshold, Verdict            int
	PinnedCommitment              string `json:"pinned_commitment"`
	PinnedVK                      string `json:"pinned_vk_sha256"`
}

func require(ok bool) {
	if !ok {
		panic("invalid proof request")
	}
}

// Reject missing, duplicate, null and extra fields, including null token IDs.
func parse(raw []byte) request {
	require(len(raw) <= 1<<20)
	remaining := map[string]bool{"tokens": true, "commitment": true, "digest": true,
		"proof": true, "vk": true, "threshold": true, "verdict": true,
		"pinned_commitment": true, "pinned_vk_sha256": true}
	dec := json.NewDecoder(bytes.NewReader(raw))
	first, err := dec.Token()
	require(err == nil && first == json.Delim('{'))
	for dec.More() {
		name, err := dec.Token()
		require(err == nil && remaining[name.(string)])
		delete(remaining, name.(string))
		var value json.RawMessage
		require(dec.Decode(&value) == nil && !bytes.Equal(value, []byte("null")))
		if name == "tokens" {
			require(!bytes.Contains(value, []byte("null")))
		}
	}
	var r request
	require(len(remaining) == 0 && json.Unmarshal(raw, &r) == nil)
	return r
}

func canonical(encoded string, size int) []byte {
	require(len(encoded) == base64.StdEncoding.EncodedLen(size))
	raw, err := base64.StdEncoding.Strict().DecodeString(encoded)
	require(err == nil && len(raw) == size && base64.StdEncoding.EncodeToString(raw) == encoded)
	return raw
}

func document(ids []uint32) fr.Element {
	seen := make(map[[2]uint32]bool, windows)
	hash := poseidon2.NewPermutation(3, 8, 56)
	var state [3]fr.Element
	state[0].SetUint64(windows)
	for i, id := range ids {
		require(id < 1<<31)
		if i == 0 {
			continue
		}
		pair := [2]uint32{ids[i-1], id}
		if seen[pair] {
			continue
		}
		require(len(seen) < windows)
		seen[pair] = true
		state[1].SetUint64(uint64(ids[i-1]))
		state[2].SetUint64(uint64(id))
		require(hash.Permutation(state[:]) == nil)
	}
	require(len(seen) == windows)
	return state[0]
}

func proof(encoded string) *snark.Proof {
	raw := canonical(encoded, 128)
	var p snark.Proof
	dec := curve.NewDecoder(bytes.NewReader(raw))
	var buf bytes.Buffer
	enc := curve.NewEncoder(&buf)
	for _, point := range []any{&p.Ar, &p.Bs, &p.Krs} {
		require(dec.Decode(point) == nil && enc.Encode(point) == nil)
	}
	require(bytes.Equal(buf.Bytes(), raw))
	return &p
}

func key(encoded, pin string) *snark.VerifyingKey {
	// gnark compressed VK with 4 public inputs and no commitments. Bound the
	// vector lengths before asking the decoder to allocate slices.
	raw := canonical(encoded, 460)
	sum := sha256.Sum256(raw)
	require(hex.EncodeToString(sum[:]) == pin)
	for _, offset := range []int{0, 32, 64, 128, 192, 224, 292, 324, 356, 388, 420} {
		require(raw[offset]&0xc0 != 0)
	}
	require(binary.BigEndian.Uint32(raw[288:]) == 5 && binary.BigEndian.Uint64(raw[452:]) == 0)
	var vk snark.VerifyingKey
	n, err := vk.ReadFrom(bytes.NewReader(raw))
	require(err == nil && n == int64(len(raw)))
	return &vk
}

func verify(_ js.Value, args []js.Value) (out any) {
	defer func() {
		if recover() != nil {
			out = false
		}
	}()
	require(len(args) == 1 && args[0].Type() == js.TypeString)
	r := parse([]byte(args[0].String()))
	require(r.Threshold == threshold && (r.Verdict == 0 || r.Verdict == 1))
	require(r.Commitment == r.PinnedCommitment && len(r.Commitment) <= 77)
	c, ok := new(big.Int).SetString(r.Commitment, 10)
	require(ok && c.Sign() >= 0 && c.Cmp(fr.Modulus()) < 0 && c.String() == r.Commitment)
	pub := make(fr.Vector, 4)
	pub[0].SetBigInt(c)
	pub[1] = document(r.Tokens)
	require(pub[1].BigInt(new(big.Int)).String() == r.Digest)
	pub[2].SetUint64(threshold)
	pub[3].SetUint64(uint64(r.Verdict))
	return snark.Verify(proof(r.Proof), key(r.VK, r.PinnedVK), pub) == nil
}

func main() {
	logger.Disable()
	js.Global().Set("wmtraceVerify", js.FuncOf(verify))
	select {}
}
