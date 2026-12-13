"""Fine-tune bert-base-uncased for binary sentiment classification on IMDb with the Hugging Face Trainer.

Needs transformers >= 4.41 (for the ``eval_strategy`` argument); downloads the dataset and the model on first run.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 256
TRAIN_SAMPLES = 10_000
TEST_SAMPLES = 5_000
SEED = 42
OUTPUT_DIR = "./fine_tuned_bert"
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, predictions), "f1": f1_score(labels, predictions)}


def main():
    set_seed(SEED)  # makes the classifier-head initialisation and data shuffling reproducible
    print("Using device:", "cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset("imdb")
    # The IMDb splits are sorted by label (all negative reviews first), so the subsets must be shuffled:
    # taking the first 10,000 / 5,000 rows would give a train and a test set containing only negative reviews.
    train_raw = dataset["train"].shuffle(seed=SEED).select(range(TRAIN_SAMPLES))
    test_raw = dataset["test"].shuffle(seed=SEED).select(range(TEST_SAMPLES))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

    # Tokenize only the subsets that are used (not all 100,000 IMDb reviews).
    train_dataset = train_raw.map(tokenize, batched=True, remove_columns=["text"])
    test_dataset = test_raw.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()}
    )

    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=1,
        learning_rate=2e-5,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="steps",  # named evaluation_strategy before transformers 4.41
        eval_steps=100,
        save_steps=100,
        save_total_limit=1,
        seed=SEED,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print("Evaluation metrics:", trainer.evaluate())

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    classifier = pipeline("sentiment-analysis", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR)
    print("Sample inference:", classifier("The movie was absolutely amazing!"))


if __name__ == "__main__":
    main()


"""Summary

For the project, I made a sentiment analysis tool with Hugging Face's BERT model and the IMDb movie-review dataset.
First, I loaded the dataset directly through the datasets library, which streamlined data loading so that I don't
have to download files myself, and drew shuffled subsets of 10,000 training and 5,000 test reviews from it. Then I
used the bert-base-uncased tokenizer on each review and made sure each one was the right size by padding or cutting it
to match what BERT needs.

I used Hugging Face's Trainer class to train the model. It ran the training steps for me and reported the model's
accuracy along with its F1-score. Once training wrapped up, I saved the fine-tuned model and its tokenizer so I could
quickly reload them for future predictions.

Rationale and challenges:
I chose Hugging Face because its tools are robust and let you move seamlessly from data loading to deployment.
However, fine-tuning BERT comes with a hefty computational load. To manage this, I used a small batch size, a subset
of the data and a single epoch to keep training time reasonable. Another hurdle was preserving critical information
during tokenization: if the maximum length is too short, you risk chopping off important context. I settled on 256
tokens as a compromise between keeping enough of each review and keeping training affordable; reviews longer than
that are truncated. The same setup can be adapted to other text-classification tasks with minimal changes.
"""
