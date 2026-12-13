# FINAL PROJECT: Next Word Predictor Using Transformers 

# Requirements: pip install -r ../requirements.txt  (transformers, datasets, torch)

from datasets import load_dataset
from transformers import AutoTokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, pipeline
import math

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))

def tokenize_function(examples):
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=64,
    )
    tokenized["labels"] = [
        [(token if token != tokenizer.pad_token_id else -100) for token in input_ids]
        for input_ids in tokenized["input_ids"]
    ]
    return tokenized

tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=1,
    weight_decay=0.01,
    logging_steps=10,
    save_steps=10,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
)
trainer.train()

eval_results = trainer.evaluate()
perplexity = math.exp(eval_results["eval_loss"])
print(f"Perplexity: {perplexity:.2f}")

generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

def predict_next_words(prompt, max_new_tokens=5):
    result = generator(prompt, max_new_tokens=max_new_tokens, num_return_sequences=1)
    print("Input:", prompt)
    print("Prediction:", result[0]["generated_text"])

predict_next_words("Machine learning is")
