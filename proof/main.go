// wmprove. Private assignments arrive via stdin. Verification needs only a trusted VK.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"os"
	"path/filepath"
	"strconv"

	curve "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	snark "github.com/consensys/gnark/backend/groth16/bn254"
	cs "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/logger"
)

type Request struct {
	SK, Blind, Commitment, Digest string
	Pairs                         [][]int
	Threshold, Verdict            int
	Proof                         string
}

// Accept exactly the canonical schema emitted by the Python adapter.
// In particular a missing verdict must never become an implicit negative.
func request(reader io.Reader, mode string) Request {
	required := map[string]bool{"commitment": true, "digest": true, "threshold": true, "verdict": true}
	if mode == "prove" {
		required["sk"], required["blind"], required["pairs"] = true, true, true
	} else {
		required["proof"] = true
	}
	raw, err := io.ReadAll(io.LimitReader(reader, (1<<20)+1))
	check(err)
	require(len(raw) <= 1<<20)
	dec := json.NewDecoder(bytes.NewReader(raw))
	first, err := dec.Token()
	check(err)
	require(first == json.Delim('{'))
	for dec.More() {
		name, err := dec.Token()
		check(err)
		key := name.(string)
		require(required[key])
		delete(required, key)
		var value json.RawMessage
		check(dec.Decode(&value))
		require(!bytes.Equal(value, []byte("null")) && (key != "pairs" || !bytes.Contains(value, []byte("null"))))
	}
	require(len(required) == 0)
	var r Request
	check(json.Unmarshal(raw, &r))
	return r
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func require(ok bool) {
	if !ok {
		panic("invalid input")
	}
}
func field(s string) *big.Int {
	n, ok := new(big.Int).SetString(s, 10)
	require(ok && n.Sign() >= 0 && n.Cmp(fr.Modulus()) < 0 && n.String() == s)
	return n
}
func writeNew(path string, v io.WriterTo) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	check(err)
	_, err = v.WriteTo(f)
	check(err)
	check(f.Close())
}
func compile(n int) *cs.R1CS {
	sys, err := frontend.Compile(fr.Modulus(), r1cs.NewBuilder, &Circuit{Pairs: make([][2]V, n)})
	check(err)
	return sys.(*cs.R1CS)
}
func encode(p *snark.Proof) []byte {
	require(len(p.Commitments) == 0)
	var buf bytes.Buffer
	enc := curve.NewEncoder(&buf)
	check(enc.Encode(&p.Ar))
	check(enc.Encode(&p.Bs))
	check(enc.Encode(&p.Krs))
	require(buf.Len() == 128)
	return buf.Bytes()
}
func decode(raw []byte) *snark.Proof {
	require(len(raw) == 128)
	var proof snark.Proof
	dec := curve.NewDecoder(bytes.NewReader(raw))
	check(dec.Decode(&proof.Ar))
	check(dec.Decode(&proof.Bs))
	check(dec.Decode(&proof.Krs))
	require(bytes.Equal(encode(&proof), raw))
	return &proof
}

func main() {
	logger.Disable()
	defer func() {
		if recover() != nil {
			fmt.Fprintln(os.Stderr, "wmprove failed: check inputs, profile and local key files")
			os.Exit(1)
		}
	}()
	require(len(os.Args) == 4)
	mode, dir := os.Args[1], os.Args[3]
	n, err := strconv.Atoi(os.Args[2])
	check(err)
	require(n > 0 && n <= 1024)
	base := filepath.Join(dir, strconv.Itoa(n))
	result := map[string]any{"n": n}
	var vk snark.VerifyingKey
	var pk snark.ProvingKey
	if mode == "setup" {
		check(os.MkdirAll(dir, 0700))
		sys := compile(n)
		result["constraints"] = sys.GetNbConstraints()
		check(snark.Setup(sys, &pk, &vk))
		writeNew(base+".pk", &pk)
		writeNew(base+".vk", &vk)
	}
	vkdata, err := os.ReadFile(base + ".vk")
	check(err)
	result["vk_sha256"] = fmt.Sprintf("%x", sha256.Sum256(vkdata))
	if mode != "setup" {
		require(mode == "prove" || mode == "verify")
		_, err = vk.ReadFrom(bytes.NewReader(vkdata))
		check(err)
		r := request(os.Stdin, mode)
		require(r.Threshold >= 0 && r.Threshold < 1<<19 && (r.Verdict == 0 || r.Verdict == 1))
		c := Circuit{Commitment: field(r.Commitment), Digest: field(r.Digest), Threshold: r.Threshold, Verdict: r.Verdict}
		public, err := frontend.NewWitness(&c, fr.Modulus(), frontend.PublicOnly())
		check(err)
		if mode == "prove" {
			require(len(r.Pairs) == n)
			c.SK = field(r.SK)
			c.Blind = field(r.Blind)
			for _, pair := range r.Pairs {
				require(len(pair) == 2 && pair[0] >= 0 && pair[1] >= 0 && pair[0] < (1<<31) && pair[1] < (1<<31))
				c.Pairs = append(c.Pairs, [2]V{pair[0], pair[1]})
			}
			witness, err := frontend.NewWitness(&c, fr.Modulus())
			check(err)
			f, err := os.Open(base + ".pk")
			check(err)
			_, err = pk.ReadFrom(f)
			check(err)
			check(f.Close())
			proof, err := snark.Prove(compile(n), &pk, witness)
			check(err)
			raw := encode(proof)
			r.Proof = base64.StdEncoding.EncodeToString(raw)
			result["proof"] = r.Proof
			result["bytes"] = len(raw)
		}
		raw, err := base64.StdEncoding.Strict().DecodeString(r.Proof)
		check(err)
		check(snark.Verify(decode(raw), &vk, public.Vector().(fr.Vector)))
		result["verified"] = true
	}
	check(json.NewEncoder(os.Stdout).Encode(result))
}
