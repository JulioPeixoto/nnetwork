package main

import (
	"fmt"
	"math/rand"
)

func Train(m *MLP, X [][]float64, Y []float64, opt *SGD, epochs int) {
	n := len(X)
	idx := make([]int, n)
	for i := 0; i < n; i++ {
		idx[i] = i
	}

	for ep := 1; ep < epochs; ep++ {
		rand.Shuffle(n, func(i, j int) { idx[i], idx[j] = idx[j], idx[i] })

		epochLoss := 0.0
		for _, k := range idx {
			yhat, cache := m.Forward(X[k])
			epochLoss += BCELoss(yhat, Y[k])
			grads := m.Backward(cache, Y[k])
			opt.Step(m, grads)
		}
		if ep == 1 || ep%300 == 0 {
			acc := Accuracy(m, X, Y)
			fmt.Printf("Epoch %d, Loss: %.3f, Accuracy: %.3f\n", ep, epochLoss/float64(n), acc)
		}
	}
}

// Accuracy is the percentage of correct predictions
func Accuracy(m *MLP, X [][]float64, Y []float64) float64 {
	hits := 0
	for i := range X {
		yhat, _ := m.Forward(X[i])
		pred := 0.0
		if yhat >= 0.5 {
			pred = 1.0
		}
		if pred == Y[i] {
			hits++
		}
	}
	return float64(hits) / float64(len(X))
}
