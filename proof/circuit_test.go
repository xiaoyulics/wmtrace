package main

import (
	"strings"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
)

// Deterministic Python fixtures. Exercise the constraints, independently of
// both Python's verifier policy and the sign bit that the prover proposes.
func TestDecisionRelation(t *testing.T) {
	sys := compile(6)
	for _, tc := range []struct {
		ids    []int
		digest string
		bit    int
	}{
		{[]int{7, 45, 60, 75, 95, 102, 127}, "9862892266676078327509406723641178940602514226631019238992101590030208020958", 1},
		{[]int{7, 46, 56, 76, 88, 103, 113}, "8657295493280535154734870426030086743504010918706519267746945563252066326126", 0},
	} {
		base := Circuit{SK: 13, Blind: 45, Commitment: field("11547843794878889336727266289206479894243470752357937002189690735415866071389"), Digest: field(tc.digest), Threshold: 1104, Verdict: tc.bit}
		for i, token := range tc.ids[1:] {
			base.Pairs = append(base.Pairs, [2]V{tc.ids[i], token})
		}
		for _, kind := range []string{"valid", "flip", "nonbit", "blind", "key", "digest", "pair", "range"} {
			c := base
			c.Pairs = append([][2]V{}, base.Pairs...)
			switch kind {
			case "flip":
				c.Verdict = 1 - tc.bit
			case "nonbit":
				c.Verdict = 2
			case "blind":
				c.Blind = 44
			case "key":
				c.SK = 12
			case "digest":
				c.Digest = 1
			case "pair":
				c.Pairs[2][0] = 9
			case "range":
				c.Threshold = 1 << 19
			}
			w, err := frontend.NewWitness(&c, fr.Modulus())
			if err != nil {
				t.Fatal(err)
			}
			err = sys.IsSolved(w)
			if (kind == "valid") != (err == nil) {
				t.Fatalf("bit %d case %s: %v", tc.bit, kind, err)
			}
		}
	}
}

func TestMalformedEnvelope(t *testing.T) {
	for _, input := range []string{
		`{"commitment":"1","digest":"1","proof":"a","threshold":1}`,
		`{"commitment":"1","digest":"1","proof":"a","threshold":1,"verdict":1,"verdict":0}`,
		`{"commitment":"1","digest":"1","proof":"a","threshold":1,"verdict":null}`,
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Fatal("malformed envelope was accepted")
				}
			}()
			request(strings.NewReader(input), "verify")
		}()
	}
}
