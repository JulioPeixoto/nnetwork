package main

import (
	"fmt"
	"math/rand"
	"time"
)

func main() {
	rand.Seed(time.Now().UnixNano())

	// Parameters
	inputDim := 2
	hiddenSize := 8
	lr := 0.01
	epochs := 3000

	mlp := NewMLP(inputDim, hiddenSize)
	X, Y := MakeXORDataset()

	fmt.Println("Before training:")
	baseLoss := 0.0
	for i := range X {
		yhat, _ := mlp.Forward(X[i])
		baseLoss += BCELoss(yhat, Y[i])
	}
	fmt.Printf("Average loss initial: %.4f\n", baseLoss/float64(len(X)))

	// Train (SGD)
	opt := NewSGD(lr)
	Train(mlp, X, Y, opt, epochs)

	// After training
	fmt.Println("\nAfter training:")
	finalLoss := 0.0
	for i := range X {
		yhat, _ := mlp.Forward(X[i])
		fmt.Printf("x=%v -> yhat=%.3f (label=%.0f)\n", X[i], yhat, Y[i])
		finalLoss += BCELoss(yhat, Y[i])
	}
	fmt.Printf("Average loss final: %.4f | Acc: %.2f\n",
		finalLoss/float64(len(X)), Accuracy(mlp, X, Y))

}
