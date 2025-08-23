package gosentiment

import (
	"bufio"
	"os"
	"strings"
)

func loadVocab(filePath string) (map[string]int, error) {
	vocab := make(map[string]int)
	file, err := os.Open(filePath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	for i := 0; scanner.Scan(); i++ {
		vocab[scanner.Text()] = i
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return vocab, nil
}

func tokenize(text string, vocab map[string]int) ([]int64, []int64) {
	words := strings.Fields(text)
	tokens := []int64{int64(vocab["[CLS]"])}
	maxLen := len(tokens)
	attention := []int64{1}

	for _, word := range words {
		word = strings.ToLower(word)
		if id, exists := vocab[word]; exists {
			tokens = append(tokens, int64(id))
			attention = append(attention, 1)
		} else {
			tokens = append(tokens, int64(vocab["[UNK]"]))
			attention = append(attention, 1)
		}
	}

	tokens = append(tokens, int64(vocab["[SEP]"]))
	attention = append(attention, 1)

	// Padding
	for len(tokens) < maxLen {
		tokens = append(tokens, int64(vocab["[PAD]"]))
		attention = append(attention, 0)
	}

	return tokens, attention
}
