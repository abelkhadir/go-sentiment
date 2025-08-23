package gosentiment

import (
	"log"

	ort "github.com/yalue/onnxruntime_go"
)

func runSentiment(modelPath string, tokens []int64, attention []int64) string {
	outputLogits, _ := ort.NewEmptyTensor[float32](ort.NewShape(1, 2))

	inputIDs, _ := ort.NewTensor(ort.NewShape(1, int64(len(tokens))), tokens)
	attentionMask, _ := ort.NewTensor(ort.NewShape(1, int64(len(attention))), attention)

	session, err := ort.NewAdvancedSession(
		modelPath,
		[]string{"input_ids", "attention_mask"},
		[]string{"logits"},
		[]ort.Value{inputIDs, attentionMask},
		[]ort.Value{outputLogits},
		nil, // options
	)
	if err != nil {
		log.Fatal(err)
	}
	defer session.Destroy()

	if err := session.Run(); err != nil {
		log.Fatal(err)
	}

	logits := outputLogits.GetData()
	labelIdx := argmax(logits)
	labels := []string{"negative", "positive"}
	return labels[labelIdx]
}
