package main

import "math"

func BCELoss(yhat, y float64) float64 {
	eps := 1e-12
	if yhat < eps {
		yhat = eps
	}
	if yhat > 1.0-eps {
		yhat = 1.0 - eps
	}
	return -y*math.Log(yhat) - (1.0-y)*math.Log(1.0-yhat)
}
