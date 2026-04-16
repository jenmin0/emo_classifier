from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

model = AutoModelForSequenceClassification.from_pretrained("./bank_sentiment_model")
tokenizer = AutoTokenizer.from_pretrained("./bank_sentiment_model")


classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

test_sentences = [
    "I need to check my balance.",
    "My account was frozen without notice.",
    "The transaction was processed successfully.",
]

for sentence in test_sentences:
    result = classifier(sentence)
    print(f"{result[0]['label']} ({result[0]['score']:.2f}) | {sentence}")