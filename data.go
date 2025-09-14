package main

func MakeXORDataset() ([][]float64, []float64) {
	X := [][]float64{
		{0, 0},
		{0, 1},
		{1, 0},
		{1, 1},
	}
	Y := []float64{0, 1, 1, 0}
	return X, Y
}
