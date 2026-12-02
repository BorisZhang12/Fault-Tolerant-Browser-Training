package model

import (
	"math"
	"testing"
)

// oneImage builds an image set of n copies of a single pixel value.
func oneImage(n int, pixel byte, labels ...byte) ([]byte, []byte) {
	images := make([]byte, n*Inputs)
	for i := range images {
		images[i] = pixel
	}
	return images, labels
}

func TestNewEvaluatorChecksItsInput(t *testing.T) {
	if _, err := NewEvaluator(nil, nil); err == nil {
		t.Error("accepted an empty image set")
	}
	if _, err := NewEvaluator(make([]byte, Inputs-1), []byte{0}); err == nil {
		t.Error("accepted an image shorter than 784 pixels")
	}
}

func TestEvaluateChecksWeightLength(t *testing.T) {
	images, labels := oneImage(1, 0, 3)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Evaluate(make([]float32, NumParams-1)); err == nil {
		t.Error("accepted the wrong number of parameters")
	}
}

// With zero weights every logit is zero, so the softmax is uniform: accuracy is
// 1/10 and loss is ln(10) whatever the images are.
func TestEvaluateUniformAtZeroWeights(t *testing.T) {
	images, labels := oneImage(10, 128, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Evaluate(make([]float32, NumParams))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got.Loss-math.Log(10)) > 1e-9 {
		t.Errorf("got loss %v, want ln(10) = %v", got.Loss, math.Log(10))
	}
	if math.Abs(got.Accuracy-0.1) > 1e-9 {
		t.Errorf("got accuracy %v, want 0.1 (argmax ties resolve to class 0)", got.Accuracy)
	}
	if got.Samples != 10 {
		t.Errorf("got %d samples, want 10", got.Samples)
	}
}

// A hand-built model that routes any non-zero input to class 7 must score 100%
// on images labelled 7 and 0% on the same images labelled otherwise.
func TestEvaluateHandBuiltClassifier(t *testing.T) {
	w := make([]float32, NumParams)
	// Hidden unit 0 fires on any lit pixel; W2 sends it to class 7.
	for i := 0; i < Inputs; i++ {
		w[Layout[0].Offset+i*Hidden] = 1
	}
	w[Layout[2].Offset+7] = 10 // W2[0][7]

	images, labels := oneImage(4, 255, 7, 7, 7, 7)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	if got.Accuracy != 1 {
		t.Errorf("got accuracy %v, want 1", got.Accuracy)
	}
	if got.Loss > 1e-6 {
		t.Errorf("got loss %v, want it near zero", got.Loss)
	}

	wrongImages, wrongLabels := oneImage(4, 255, 1, 2, 3, 4)
	e2, err := NewEvaluator(wrongImages, wrongLabels)
	if err != nil {
		t.Fatal(err)
	}
	got2, err := e2.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	if got2.Accuracy != 0 {
		t.Errorf("got accuracy %v on mislabelled images, want 0", got2.Accuracy)
	}
	if got2.Loss < 1 {
		t.Errorf("got loss %v on mislabelled images, want a large one", got2.Loss)
	}
}

// The ReLU must clip negatives: with a negative first layer and a positive
// second one, every hidden unit is zero, so the output is uniform again.
func TestEvaluateAppliesReLU(t *testing.T) {
	w := make([]float32, NumParams)
	for i := 0; i < Layout[0].Size; i++ {
		w[Layout[0].Offset+i] = -1
	}
	for i := 0; i < Layout[2].Size; i++ {
		w[Layout[2].Offset+i] = 1
	}
	images, labels := oneImage(1, 255, 4)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got.Loss-math.Log(10)) > 1e-9 {
		t.Errorf("got loss %v, want ln(10): a clipped hidden layer leaves logits at b2", got.Loss)
	}
}

// Biases must reach the output: b2 alone decides the prediction when the
// hidden layer is silent.
func TestEvaluateUsesOutputBias(t *testing.T) {
	w := make([]float32, NumParams)
	w[Layout[3].Offset+3] = 5 // b2[3]
	images, labels := oneImage(2, 0, 3, 3)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	if got.Accuracy != 1 {
		t.Errorf("got accuracy %v, want 1: b2[3] should win", got.Accuracy)
	}
}

// A hidden bias with zero input weights still lights the hidden layer, which is
// how a blank image can produce a non-uniform output.
func TestEvaluateUsesHiddenBias(t *testing.T) {
	w := make([]float32, NumParams)
	w[Layout[1].Offset] = 2                // b1[0]
	w[Layout[2].Offset+1] = 3              // W2[0][1]
	images, labels := oneImage(1, 0, 1)    // blank image, label 1
	e, err := NewEvaluator(images, labels) //
	if err != nil {
		t.Fatal(err)
	}
	got, err := e.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	if got.Accuracy != 1 {
		t.Errorf("got accuracy %v, want 1: b1 should reach class 1 through W2", got.Accuracy)
	}
}

// Repeated evaluations reuse scratch space, so they must not drift.
func TestEvaluateIsRepeatable(t *testing.T) {
	images, labels := oneImage(8, 200, 0, 1, 2, 3, 4, 5, 6, 7)
	e, err := NewEvaluator(images, labels)
	if err != nil {
		t.Fatal(err)
	}
	w := InitWeights(42)
	first, err := e.Evaluate(w)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 3; i++ {
		again, err := e.Evaluate(w)
		if err != nil {
			t.Fatal(err)
		}
		if again != first {
			t.Fatalf("evaluation %d gave %+v, want %+v", i, again, first)
		}
	}
}

func BenchmarkEvaluate10k(b *testing.B) {
	images := make([]byte, 10000*Inputs)
	labels := make([]byte, 10000)
	for i := range images {
		images[i] = byte(i)
	}
	e, err := NewEvaluator(images, labels)
	if err != nil {
		b.Fatal(err)
	}
	w := InitWeights(42)
	for b.Loop() {
		if _, err := e.Evaluate(w); err != nil {
			b.Fatal(err)
		}
	}
}
