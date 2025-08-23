package main

import (
	"fmt"
	"log"
	"os"
	"time"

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

// Analyze returns negative or positive
func Analyze(text string) string {
	tokens, attention := tokenize(text, vocab)
	label := runSentiment(modelPath, tokens, attention)
	return label
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("USAGE: go run \"i love golang\"")
		return
	}
	start := time.Now()           // Start timer
	result := Analyze(os.Args[1]) // Run analysis
	elapsed := time.Since(start)  // Measure elapsed time

	fmt.Println(result)
	fmt.Printf("Execution time: %s\n", elapsed)
}
