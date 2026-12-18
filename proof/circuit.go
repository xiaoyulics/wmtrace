// Fixed ZK-Bind research profile: 64 slots, cap 3.2, scale 64, dither 160.
package main

import (
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/permutation/poseidon2"
	"math"
)

type V = frontend.Variable

type Circuit struct {
	Commitment V `gnark:",public"`
	Digest     V `gnark:",public"`
	Threshold  V `gnark:",public"`
	Verdict    V `gnark:",public"`
	SK, Blind  V
	Pairs      [][2]V
}

// Exact 16-way indicators derived only from constrained canonical bits.
func indicators(api frontend.API, bits []V) []V {
	values := []V{1}
	for _, bit := range bits {
		next := make([]V, 2*len(values))
		for i, v := range values {
			p := api.Mul(bit, v)
			next[i] = api.Sub(v, p)
			next[i+len(values)] = p
		}
		values = next
	}
	return values
}

func table(b int) int {
	return int(math.RoundToEven(64 * math.Min(3.2, -math.Log1p(-(float64(b)+0.5)/256))))
}

// Shared low/high selectors authenticate both members of each antithetic pair.
func lookup(api frontend.API, bits []V) (V, V) {
	lo, hi := indicators(api, bits[:4]), indicators(api, bits[4:])
	var x, y V = 0, 0
	for i, a := range hi {
		var left, right V = 0, 0
		for j, b := range lo {
			left = api.Add(left, api.Mul(b, table(i*16+j)))
			right = api.Add(right, api.Mul(b, table(255-i*16-j)))
		}
		x = api.Add(x, api.Mul(a, left))
		y = api.Add(y, api.Mul(a, right))
	}
	return x, y
}

func (c *Circuit) Define(api frontend.API) error {
	p3, err := poseidon2.NewPoseidon2FromParameters(api, 3, 8, 56)
	if err != nil {
		return err
	}
	p4, err := poseidon2.NewPoseidon2FromParameters(api, 4, 8, 56)
	if err != nil {
		return err
	}
	hash := func(x ...V) V {
		if err := p3.Permutation(x); err != nil {
			panic(err)
		}
		return x[0]
	}
	api.AssertIsEqual(hash(c.SK, c.Blind, 0), c.Commitment)
	var scores [64]V
	for i := range scores {
		scores[i] = 0
	}
	var state V = len(c.Pairs)
	for _, pair := range c.Pairs {
		for _, id := range pair {
			api.ToBinary(id, 31)
		}
		state = hash(state, pair[0], pair[1])
		words := []V{c.SK, pair[0], pair[1], 1}
		if err := p4.Permutation(words); err != nil {
			return err
		}
		for limb := range 2 {
			// Full-width gnark decomposition enforces reducedness before taking low bytes.
			bits := api.ToBinary(words[limb])
			for b := range 16 {
				u, v := lookup(api, bits[8*b:8*b+8])
				j := limb*16 + b
				scores[j] = api.Add(scores[j], u)
				scores[j+32] = api.Add(scores[j+32], v)
			}
		}
	}
	api.AssertIsEqual(state, c.Digest)
	// At N<=1024 each total <=209920. Earliest slot wins an exact tie.
	best := scores[0]
	for _, score := range scores[1:] {
		keep := api.ToBinary(api.Add(1<<18, api.Sub(best, score)), 19)[18]
		best = api.Select(keep, best, score)
	}
	vrf := api.FromBinary(api.ToBinary(hash(c.SK, c.Digest, 1))[:8]...)
	api.ToBinary(c.Threshold, 19)
	delta := api.Sub(api.Mul(256, api.Sub(best, c.Threshold)), api.Mul(160, vrf))
	api.AssertIsBoolean(c.Verdict)
	// For verdict zero require -delta-1 >= 0, including strict rejection at -1.
	api.ToBinary(api.Select(c.Verdict, delta, api.Sub(-1, delta)), 28)
	return nil
}
