package gosentiment

import "math"

func argmax(logits []float32) int {
	maxIdx, maxVal := 0, float32(math.Inf(-1))
	for i, v := range logits {
		if v > maxVal {
			maxVal = v
			maxIdx = i
		}
	}
	return maxIdx
}
