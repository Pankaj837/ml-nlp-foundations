"""FINAL PROJECT: next-word predictor - fine-tune GPT-2 on WikiText-2 and report validation perplexity.

Requirements: pip install -r ../requirements.txt (transformers, datasets, torch). Downloads the dataset and the model
on first run; a GPU is strongly recommended.
"""

import math

import torch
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


@torch.no_grad()
def token_perplexity(model, dataset, batch_size=8):
    """Perplexity over every predicted token: exp(total negative log-likelihood / number of predicted tokens).

    ``exp(eval_loss)`` from the ``Trainer`` is not this: ``eval_loss`` averages over eval batches, so a batch of short
    lines counts as much as a batch of long ones, and it divides by all labels of a line, including the first token,
    which is never predicted. ``dataset`` rows hold equal-length
    ``input_ids``, ``attention_mask`` and ``labels`` (-100 where there is nothing to predict).
    """
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        input_ids, attention_mask, labels = (
            torch.tensor([row[key] for row in rows], device=model.device)
            for key in ("input_ids", "attention_mask", "labels")
        )
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
        targets = labels[:, 1:]  # token t is predicted from the tokens before it
        total_nll += torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), targets, ignore_index=-100, reduction="sum"
        ).item()
        total_tokens += (targets != -100).sum().item()
    return math.exp(total_nll / total_tokens)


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
    validation = tokenized_datasets["validation"]
    # Token perplexity is the result to quote; exp(eval_loss) is printed to show how far it is from it.
    before = trainer.evaluate()["eval_loss"]
    print(
        f"Before fine-tuning: validation loss {before:.4f}, exp(eval_loss) {math.exp(before):.2f}, "
        f"token perplexity {token_perplexity(model, validation):.2f}"
    )
    trainer.train()

    eval_results = trainer.evaluate()
    print(f"Validation loss: {eval_results['eval_loss']:.4f}")
    print(f"exp(eval_loss): {math.exp(eval_results['eval_loss']):.2f}")
    print(f"Token perplexity: {token_perplexity(model, validation):.2f}")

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
