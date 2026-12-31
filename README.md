# ML & NLP Foundations

![CI](https://github.com/Pankaj837/ml-nlp-foundations/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Transformers](https://img.shields.io/badge/HF-Transformers-FFD21E?logo=huggingface&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-green)

My four-part machine learning and NLP course work (summer 2025), from NumPy and classic text classifiers to
fine-tuning BERT and GPT-2 with Hugging Face. Each folder is one stage and runs on its own.

| # | Stage | What's inside |
|---|---|---|
| 01 | [Python & ML basics](01-python-ml-basics/) | NumPy matrix ops, alternate sort, Pandas grading table, Naive Bayes review sentiment, logistic-regression spam filter |
| 02 | [Text vectorization & embeddings](02-text-vectorization/) | TF-IDF implemented by hand and checked against scikit-learn; GloVe-averaged features for SMS spam and airline-tweet sentiment |
| 03 | [BERT sentiment analysis](03-bert-sentiment/) | Fine-tuning `bert-base-uncased` on IMDb reviews with the Hugging Face `Trainer`: 91.2% accuracy, F1 0.914 on 5,000 test reviews |
| 04 | [GPT-2 next-word prediction](04-gpt2-next-word/) | Fine-tuning GPT-2 on WikiText-2 (validation perplexity 81.7 → 35.1), next-word generation |

## Run it

```bash
pip install -r requirements.txt
python 01-python-ml-basics/q4_naive_bayes_reviews.py
python 02-text-vectorization/tfidf_from_scratch.py
python 03-bert-sentiment/bert_imdb_sentiment.py     # GPU recommended
python 04-gpt2-next-word/gpt2_next_word.py           # GPU recommended
```

Stage 02's GloVe scripts need two public datasets placed next to them: `spam.csv` (SMS Spam Collection) and
`Tweets.csv` (Twitter US Airline Sentiment). The pretrained GloVe vectors download automatically through `gensim`.
Stages 03 and 04 download their datasets and models from the Hugging Face Hub on the first run.

## Tests

The lightweight parts (stage 01 and stage 02's TF-IDF and preprocessing helpers) are covered by fast `pytest` tests
that need no downloads. The two stage 04 helper tests need `transformers` and `datasets`, so CI skips them. CI runs `ruff check .` and `pytest -q` on Python 3.11.

```bash
pip install -r requirements-test.txt
ruff check .
pytest -q
```

## History

This repo combines four earlier repos (`ML-Project`, `ML-Project-Week-2-`, `ML-Project-Week-3-`, `ML-Final-Project`).
Their full commit history is preserved here.

## License

[MIT](LICENSE)
