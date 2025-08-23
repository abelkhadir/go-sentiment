# Go-ONNX Sentiment Classifier
Run **Python** trained **DistilBERT** sentiment analysis model in **Go** using **ONNX Runtime**.
Input text, and it outputs **positive** or **negative** sentiment.


## ⚡ Benchmark
Single inference on short text (typical laptop):

```
Python: ~156 ms
Go (ONNX Runtime): ~567 ms
```
Go is roughly 3.6× slower than Python

## ▶️ Installation & Setup

1. Install Go dependency:

```bash
go get github.com/yalue/onnxruntime_go
```

2. Download the ONNX model (256mb):

```bash
wget https://huggingface.co/abelkhadir/golang-distilbert-onnx/resolve/main/sentiment.onnx
```

3. Run:

```bash
go run . "I love Golang"
```

Example output:

```
Input: "I love Golang" → Sentiment: positive
```

## 🛠 Optional: Regenerate ONNX Model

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