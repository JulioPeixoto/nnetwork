package main

type SGD struct {
	LR         float64
	WeighDecay float64
}

func NewSGD(lr float64) *SGD {
	return &SGD{LR: lr, WeighDecay: 0.0}
}

func (o *SGD) Step(m *MLP, g Grads) {
	lr := o.LR
	wd := o.WeighDecay

	// Update W1 and b1
	for i := 0; i < m.hidden; i++ {
		for j := 0; j < m.input; j++ {
			grad := g.dW1[i][j]
			if wd != 0.0 {
				grad += wd * m.W1[i][j]
			}
			m.W1[i][j] -= lr * grad
		}
		m.b1[i] -= lr * g.db1[i]
	}

	// Update W2 and b2
	for i := 0; i < m.hidden; i++ {
		grad := g.dW2[i]
		if wd != 0.0 {
			grad += wd * m.W2[i]
		}
		m.W2[i] -= lr * grad
	}
	m.b2 -= lr * g.db2
}
