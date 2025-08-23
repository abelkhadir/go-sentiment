from transformers import pipeline
import time

# Load the pipeline once
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1  # CPU
)

def request_sentiment(text):
    start_time = time.time()  # start timer
    result = classifier(text)[0]
    end_time = time.time()    # end timer
    print(f"Sentiment analysis took {end_time - start_time:.6f} seconds")
    return result

# Example usage
text = "I love using Python!"
print(request_sentiment(text))
