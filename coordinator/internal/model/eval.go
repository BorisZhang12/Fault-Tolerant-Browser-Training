package model

import (
	"fmt"
	"math"

	"gonum.org/v1/gonum/mat"
)

// Evaluator runs the forward pass over a fixed image set. The coordinator, not
// a browser tab, is the source of truth for accuracy: a tab can be killed at
// any moment, so it must not be the thing that measures the model.
//
// One Evaluator is built per run and reused every round. It holds the images as
// a prepared matrix, since converting 10,000 images costs more than the
// multiplications do.
type Evaluator struct {
	x      *mat.Dense // n x Inputs, pixels scaled to 0-1
	labels []byte
	n      int

	// Scratch space reused across rounds, so evaluating every round does not
	// allocate 90 MB each time.
	hidden *mat.Dense // n x Hidden
	out    *mat.Dense // n x Outputs
}

// EvalResult is one round's measurement on the held-out set.
type EvalResult struct {
	Loss     float64 // mean cross-entropy
	Accuracy float64 // fraction correct, 0-1
	Samples  int
}

// NewEvaluator prepares an image set for evaluation. Images hold
// len(labels)*Inputs bytes, image i starting at i*Inputs, exactly as the
// coordinator's shards and the worker's input do. Pixels are scaled by 1/255 to
// match the worker, so the two agree on what the model sees.
func NewEvaluator(images []byte, labels []byte) (*Evaluator, error) {
	n := len(labels)
	if n == 0 {
		return nil, fmt.Errorf("model: evaluator needs at least one image")
	}
	if len(images) != n*Inputs {
		return nil, fmt.Errorf("model: got %d image bytes for %d labels, want %d", len(images), n, n*Inputs)
	}
	raw := make([]float64, n*Inputs)
	for i, p := range images {
		raw[i] = float64(p) / 255
	}
	return &Evaluator{
		x:      mat.NewDense(n, Inputs, raw),
		labels: labels,
		n:      n,
		hidden: mat.NewDense(n, Hidden, nil),
		out:    mat.NewDense(n, Outputs, nil),
	}, nil
}

// Samples is the number of images the evaluator holds.
func (e *Evaluator) Samples() int { return e.n }

// Evaluate runs 784 -> 128 (ReLU) -> 10 (softmax) over every image and returns
// mean cross-entropy loss and accuracy. It is safe to call every round, but not
// from two goroutines at once: the state loop owns it, like everything else.
func (e *Evaluator) Evaluate(weights []float32) (EvalResult, error) {
	if len(weights) != NumParams {
		return EvalResult{}, fmt.Errorf("model: got %d parameters, want %d", len(weights), NumParams)
	}
	w1 := denseFrom(weights, Layout[0])
	b1 := weights[Layout[1].Offset : Layout[1].Offset+Layout[1].Size]
	w2 := denseFrom(weights, Layout[2])
	b2 := weights[Layout[3].Offset : Layout[3].Offset+Layout[3].Size]

	// Hidden layer: ReLU(x*W1 + b1).
	e.hidden.Mul(e.x, w1)
	e.hidden.Apply(func(_, j int, v float64) float64 {
		return math.Max(0, v+float64(b1[j]))
	}, e.hidden)

	// Output layer: logits = hidden*W2 + b2, then softmax per row.
	e.out.Mul(e.hidden, w2)

	var lossSum float64
	correct := 0
	logits := make([]float64, Outputs)
	for i := 0; i < e.n; i++ {
		best, max := 0, math.Inf(-1)
		for j := 0; j < Outputs; j++ {
			v := e.out.At(i, j) + float64(b2[j])
			logits[j] = v
			if v > max {
				best, max = j, v
			}
		}
		// Softmax shifted by the row maximum, so exp never overflows.
		var sum float64
		for _, v := range logits {
			sum += math.Exp(v - max)
		}
		label := int(e.labels[i])
		lossSum += math.Log(sum) - (logits[label] - max)
		if best == label {
			correct++
		}
	}
	return EvalResult{
		Loss:     lossSum / float64(e.n),
		Accuracy: float64(correct) / float64(e.n),
		Samples:  e.n,
	}, nil
}

// denseFrom views one 2-D tensor of the flat weight vector as a matrix.
func denseFrom(weights []float32, t Tensor) *mat.Dense {
	data := make([]float64, t.Size)
	for i, v := range weights[t.Offset : t.Offset+t.Size] {
		data[i] = float64(v)
	}
	return mat.NewDense(t.Shape[0], t.Shape[1], data)
}
