package main

import (
	"math"
	"math/rand"
)

type MLP struct {
	input  int
	hidden int

	// Ocult layer : z = W1 * x + b1
	// We will use W1 as [hidden][input] for facilitating z1[i] = dot(W1[i], x)
	W1 [][]float64
	b1 []float64

	// Output layer : z2 = W2 * z1 + b2; sigmoid(z2)
	W2 []float64
	b2 float64
}

type Cache struct {
	x        []float64
	z1, h    []float64
	z2, yhat float64
}

func NewMLP(input, hidden int) *MLP {
	m := &MLP{
		input:  input,
		hidden: hidden,
		W1:     make([][]float64, hidden),
		b1:     make([]float64, hidden),
		W2:     make([]float64, hidden),
	}

	std1 := math.Sqrt(2.0 / float64(input))
	for i := 0; i < hidden; i++ {
		m.W1[i] = make([]float64, input)
		for j := 0; j < input; j++ {
			m.W1[i][j] = rand.NormFloat64() * std1
		}
	}

	std2 := math.Sqrt(1.0 / float64(hidden))
	for i := 0; i < hidden; i++ {
		m.W2[i] = rand.NormFloat64() * std2
	}
	m.b2 = 0
	return m

}

func relu(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

func (m *MLP) Forward(x []float64) (float64, Cache) {
	// z1 = W1*x + b1
	z1 := make([]float64, m.hidden)
	h := make([]float64, m.hidden)
	for i := 0; i < m.hidden; i++ {
		sum := 0.0
		for j := 0; j < m.input; j++ {
			sum += m.W1[i][j] * x[j]
		}
		sum += m.b1[i]
		z1[i] = sum
		h[i] = relu(sum)
	}

	// z2 = W2.h + b2
	z2 := 0.0
	for i := 0; i < m.hidden; i++ {
		z2 += m.W2[i] * h[i]
	}
	z2 += m.b2

	yhat := sigmoid(z2)
	return yhat, Cache{
		x:    append([]float64(nil), x...),
		z1:   z1,
		h:    h,
		z2:   z2,
		yhat: yhat,
	}
}
