package main

import (
	"fmt"
	"math/rand"
	"time"
)

func main() {
	rand.Seed(time.Now().UnixNano())

	inputDim := 2
	hiddenSize := 8

	mlp := NewMLP(inputDim, hiddenSize)

	X, Y := MakeXORDataset()

	fmt.Println("Predicting XOR dataset...")
	totalLoss := 0.0
	for i := range X {
		yhat, _ := mlp.Forward(X[i])
		fmt.Printf("x=%v -> yhat=%.3f (label=%.0f)\n", X[i], yhat, Y[i])
		totalLoss += BCELoss(yhat, Y[i])
	}
	fmt.Printf("Average loss: %.3f\n", totalLoss/float64(len(X)))
}
