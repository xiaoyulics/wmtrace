// Print gnark-crypto reference parameters and test vectors for Python.
package main

import (
	"encoding/json"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	"os"
)

func main() {
	out := map[int]any{}
	for _, width := range []int{3, 4} {
		p := poseidon2.NewParameters(width, 8, 56)
		input := make([]fr.Element, width)
		for i := range input {
			input[i].SetUint64(uint64(i + 1))
		}
		if err := poseidon2.NewPermutation(width, 8, 56).Permutation(input); err != nil {
			panic(err)
		}
		out[width] = map[string]any{"keys": p.RoundKeys, "diag": p.DiagM1, "test": input}
	}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		panic(err)
	}
}
