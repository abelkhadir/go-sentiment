# Go-ONNX Sentiment Classifier

A lightweight sentiment analysis program written in **Go** that runs a finetuned **DistilBERT sentiment model** exported to **ONNX Runtime**.
It takes raw text, tokenizes it using a vocabulary file, feeds it into the ONNX model, and outputs whether the sentiment is **positive** or **negative**.

## 🚀 Features

* Runs ONNX models directly in Go (using [onnxruntime\_go](https://github.com/yalue/onnxruntime_go)).
* Simple tokenizer that supports `[CLS]`, `[SEP]`, `[UNK]`, and `[PAD]`.
* Classifies text as **positive** or **negative**.
* Easy to extend for other NLP tasks.

## 📂 Project Structure

```
├── main.go                  # Entry point: loads vocab, tokenizes text, runs ONNX model, prints result
├── vocab.go                 # Loads vocabulary file
├── utils.go                 # Helper functions (e.g., argmax)
├── model.go                 # ONNX session setup & inference
├── sentiment.onnx           # Exported ONNX model (DistilBERT fine-tuned on SST-2)
├── vocab.txt                # Vocabulary file (from HuggingFace tokenizer)
├── lib/                     # ONNX Runtime shared libraries
```

The ONNX model can be downloaded directly from:
[https://huggingface.co/abelkhadir/golang-distilbert-onnx/blob/main/sentiment.onnx](https://huggingface.co/abelkhadir/golang-distilbert-onnx/blob/main/sentiment.onnx)

## ▶️ Usage

### 1. Install Go dependencies

```bash
go get github.com/yalue/onnxruntime_go
```

### 2. Run

```bash
$ go run . "i like golang"
```

Example output:

```
Input: "i like golang" → Sentiment: positive
```

## 🛠 Exporting the Model

If you want to regenerate the `sentiment.onnx` file:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

inputs = tokenizer("hello world", return_tensors="pt")
torch.onnx.export(
    model,
    (inputs["input_ids"], inputs["attention_mask"]),
    "sentiment.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"}
    }
)
```

## 📌 Notes

* This is a **simplified tokenizer** (not a full BERT tokenizer). It works if you generate a matching `vocab.txt` from HuggingFace.
* For production usage, consider implementing **WordPiece/BPE tokenization**.
* Only **binary sentiment classification** is supported (positive/negative).
