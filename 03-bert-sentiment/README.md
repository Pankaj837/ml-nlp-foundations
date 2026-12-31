# 03 — BERT Sentiment Analysis (IMDb)

[`bert_imdb_sentiment.py`](bert_imdb_sentiment.py) fine-tunes **`bert-base-uncased`** for binary sentiment
classification on the **IMDb** movie-review dataset with the Hugging Face `Trainer`.

- Loads IMDb with `datasets` (no manual download) and draws **shuffled** subsets of 10,000 training and 5,000 test
  reviews (seed 42). The IMDb splits are sorted by label, so the first 10,000 rows would all be negative reviews.
- Tokenizes the subsets to 256 tokens with padding / truncation
- Trains for 1 epoch (learning rate 2e-5, batch size 8), evaluating every 100 steps
- Reports **accuracy and F1** (positive class)
- Saves the fine-tuned model and tokenizer to `./fine_tuned_bert` and runs a sample prediction through a
  `pipeline("sentiment-analysis")`, which reports `NEGATIVE` / `POSITIVE` labels

## Result

| Test reviews | Accuracy | F1 |
|---|---|---|
| 5,000 | **91.2%** | **0.914** |

One run (seed 42, December 2026), scored after the full epoch. It took about 30 minutes on a laptop RTX 3050 (6 GB),
including the evaluations every 100 steps.

For comparison, always answering "positive" gives accuracy 50.1% and F1 0.668 on these 5,000 reviews. With this many
reviews the accuracy is uncertain by about ±0.8 points (95%), not counting the variation between training seeds. 43% of
the test reviews are longer than 256 tokens and are cut, so the model never sees their end.

## Notes

Seeds are fixed with `transformers.set_seed(42)`. Requires `transformers>=4.41` (the `eval_strategy` argument).
The summary at the end of the script explains the design choices: why Hugging Face, keeping compute manageable with
a small batch size, a data subset and one epoch, and the choice of maximum sequence length.

```bash
python bert_imdb_sentiment.py      # a GPU is strongly recommended
```
