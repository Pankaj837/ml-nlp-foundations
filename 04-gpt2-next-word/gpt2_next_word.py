"""FINAL PROJECT: next-word predictor - fine-tune GPT-2 on WikiText-2 and report validation perplexity.

Requirements: pip install -r ../requirements.txt (transformers, datasets, torch). Downloads the dataset and the model
on first run; a GPU is strongly recommended.
"""

import math

from datasets import load_dataset
from transformers import AutoTokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, pipeline, set_seed

MODEL_NAME = "gpt2"
MAX_LENGTH = 64
SEED = 42


def mask_padding(input_ids, attention_mask):
    """Copy ``input_ids`` as labels, with padded positions set to -100 so the loss ignores them."""
    return [
        [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
        for ids, mask in zip(input_ids, attention_mask, strict=True)
    ]


def main():
    set_seed(SEED)
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    # Many of WikiText-2's lines are empty. An empty line would be all padding, i.e. a sequence with no
    # tokens to predict, which adds nothing to training and can make a batch's loss NaN, so drop those lines.
    dataset = dataset.filter(lambda example: example["text"].strip() != "")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # GPT-2 has no padding token; reuse end-of-text (padding is masked out of attention and loss anyway).
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.config.pad_token_id = tokenizer.pad_token_id

    def tokenize(examples):
        tokenized = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)
        tokenized["labels"] = mask_padding(tokenized["input_ids"], tokenized["attention_mask"])
        return tokenized

    tokenized_datasets = dataset.map(tokenize, batched=True, remove_columns=["text"])

    training_args = TrainingArguments(
        output_dir="./results",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        num_train_epochs=1,
        weight_decay=0.01,
        logging_steps=100,
        save_strategy="no",  # a 500 MB checkpoint every few steps is not needed for a single epoch
        seed=SEED,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
    )
    before = trainer.evaluate()["eval_loss"]
    print(f"Before fine-tuning: validation loss {before:.4f}, perplexity {math.exp(before):.2f}")
    trainer.train()

    eval_results = trainer.evaluate()
    print(f"Validation loss: {eval_results['eval_loss']:.4f}")
    print(f"Perplexity: {math.exp(eval_results['eval_loss']):.2f}")

    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    def predict_next_words(prompt, max_new_tokens=5):
        """Greedily continue ``prompt`` by ``max_new_tokens`` tokens and return the full text."""
        result = generator(prompt, max_new_tokens=max_new_tokens, do_sample=False, num_return_sequences=1)
        text = result[0]["generated_text"]
        print("Input:", prompt)
        print("Prediction:", text)
        return text

    predict_next_words("Machine learning is")


if __name__ == "__main__":
    main()
