# 04 — GPT-2 Next-Word Prediction (Final Project)

[`gpt2_next_word.py`](gpt2_next_word.py) fine-tunes **GPT-2** as a next-word predictor on **WikiText-2**.

- Tokenizes WikiText-2 to 64-token sequences, adds a padding token and masks padding out of the loss (`-100` labels)
- Fine-tunes `GPT2LMHeadModel` for 1 epoch with the Hugging Face `Trainer`
- Evaluates **perplexity** (`exp(eval_loss)`) on the validation split
- `predict_next_words(prompt)` continues a prompt through a `text-generation` pipeline, e.g. "Machine learning is …"

```bash
python gpt2_next_word.py      # a GPU is strongly recommended
```
