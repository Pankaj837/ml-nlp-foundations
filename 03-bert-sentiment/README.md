# 03 — BERT Sentiment Analysis (IMDb)

[`bert_imdb_sentiment.py`](bert_imdb_sentiment.py) fine-tunes **`bert-base-uncased`** for binary sentiment
classification on the **IMDb** movie-review dataset with the Hugging Face `Trainer`.

- Loads IMDb with `datasets` (no manual download) and tokenizes to 256 tokens with padding / truncation
- Trains on a 10,000-review subset for 1 epoch (learning rate 2e-5, batch size 8) and evaluates on 5,000 test reviews
- Reports **accuracy and F1** during evaluation
- Saves the fine-tuned model and tokenizer to `./fine_tuned_bert` and runs a sample prediction through a
  `pipeline("sentiment-analysis")`

The summary at the end of the script explains the design choices: why Hugging Face, keeping compute manageable with
small batches and one epoch, and choosing a maximum length that keeps enough review context.

```bash
python bert_imdb_sentiment.py      # a GPU is strongly recommended
```
