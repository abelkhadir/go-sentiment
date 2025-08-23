package gosentiment

import (
	"log"

	ort "github.com/yalue/onnxruntime_go"
)

// internal constants
const (
	modelPath = "sentiment.onnx"
	libPath   = "lib/libonnxruntime.so"
)

// internal variables
var vocab map[string]int

func init() {
	// Initialize ONNX Runtime
	ort.SetSharedLibraryPath(libPath)
	if err := ort.InitializeEnvironment(); err != nil {
		log.Fatal(err)
	}

	// Load vocab once
	var err error
	vocab, err = loadVocab("vocab.txt")
	if err != nil {
		log.Fatal("Error loading vocabulary:", err)
	}
}

// Analyze returns 0 for negative, 1 for positive sentiment
func Analyze(text string) string {
	tokens, attention := tokenize(text, vocab)
	label := runSentiment(modelPath, tokens, attention)
	return label
}
