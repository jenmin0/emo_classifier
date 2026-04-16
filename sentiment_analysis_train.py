from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline
from datasets import Dataset
import torch
import evaluate
import numpy as np

metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels, average="weighted")



# Prepare data (simulating banking scenarios, three classes: 0=negative, 1=positive, 2=neutral)
data = {
    "text": [
        "I need to check my balance.",
        "The transaction was processed successfully.",
        "My account was frozen without notice.",
        "What is my account number?",
        "This is the worst banking experience ever.",
        "The new feature works great!",
    ],
    "label": [2, 1, 0, 2, 0, 1]  
}

# Load tokenizer and model
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)

id_to_label = {0: "NEGATIVE", 1: "POSITIVE", 2: "NEUTRAL"}
label_to_id = {"NEGATIVE": 0, "POSITIVE": 1, "NEUTRAL": 2}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    ignore_mismatched_sizes=True,
    id2label=id_to_label,
    label2id=label_to_id
)


# Tokenize data
dataset = Dataset.from_dict(data)
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding=True)

# Split dataset into train and test
dataset = Dataset.from_dict(data)
dataset = dataset.train_test_split(test_size=0.3)  # 30% as test set
dataset = dataset.map(tokenize, batched=True)

# Train model
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="no", # Do not save intermediate checkpoints
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],   
    compute_metrics=compute_metrics  
)

trainer.train()

classifier = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer
)

test_sentences = [
    "I need to check my balance.",
    "My account was frozen without notice.",
    "The transaction was processed successfully.",
]

for sentence in test_sentences:
    result = classifier(sentence)
    print(f"{result[0]['label']} ({result[0]['score']:.2f}) | {sentence}")

# Save model and tokenizer
model.save_pretrained("./bank_sentiment_model")
tokenizer.save_pretrained("./bank_sentiment_model")