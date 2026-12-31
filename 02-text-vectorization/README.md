# 02 — Text Vectorization & Embeddings

| Script | Task |
|---|---|
| [`tfidf_from_scratch.py`](tfidf_from_scratch.py) | TF-IDF implemented by hand, compared with scikit-learn's `CountVectorizer` and `TfidfVectorizer` (details below) |
| [`sms_spam_glove.py`](sms_spam_glove.py) | SMS spam detection: stop-word removal, averaged GloVe (100-d) word vectors, logistic regression; prints accuracy and per-class precision / recall. Needs `spam.csv` |
| [`tweet_sentiment_glove.py`](tweet_sentiment_glove.py) | Airline-tweet sentiment (3 classes): contraction expansion, URL / @mention / #hashtag removal, stop-word removal that keeps negations, lemmatization, averaged GloVe-Twitter (25-d) vectors, multinomial logistic regression. Needs `Tweets.csv` |

```bash
python tfidf_from_scratch.py
python sms_spam_glove.py          # needs spam.csv next to the script
python tweet_sentiment_glove.py   # needs Tweets.csv next to the script
```

The GloVe scripts look for their CSV next to the script (not in the current directory) and stop with a download hint
if it is missing. The NLTK data and the GloVe vectors are downloaded on the first run. Both drop repeated texts and then
use a stratified 80/20 split with `random_state=42`. Without this step, about 12% of the SMS test messages (22% of the spam
ones) would also be in the training set.

Read the accuracies against the simplest guess, which both scripts print: always answering "ham" is already right for
about 87% of the SMS messages. The per-class precision and recall say more.

## TF-IDF from scratch

### Objective

- Manually implement the TF-IDF algorithm.
- Compare with scikit-learn's `CountVectorizer` and `TfidfVectorizer`.
- Explain why common words (like "the") get different scores.

### Corpus

```text
the sun is a star
the moon is a satellite
the sun and moon are celestial bodies
```

### Vocabulary

- Manual (whitespace split): `['a', 'and', 'are', 'bodies', 'celestial', 'is', 'moon', 'satellite', 'star', 'sun', 'the']`
- scikit-learn: the same without `'a'`, because the default `token_pattern` only keeps tokens of two or more characters.

### Output for document 1 ("the sun is a star")

Values printed by the script, rounded to 3 decimals:

| Term | Manual TF-IDF | CountVectorizer | TfidfVectorizer |
|------|---------------|-----------------|-----------------|
| the  | 0.000         | 1               | 0.373           |
| sun  | 0.081         | 1               | 0.480           |
| is   | 0.081         | 1               | 0.480           |
| a    | 0.081         | — (not in vocabulary) | — (not in vocabulary) |
| star | 0.220         | 1               | 0.632           |

### Why the scores differ

- **Manual TF-IDF** uses `TF = count / doc_length` and `IDF = ln(N / df)`. A word that appears in every document,
  like "the", gets `IDF = ln(3/3) = 0`, so its TF-IDF is zero.
- **TfidfVectorizer** (default settings) uses raw counts as TF and a **smoothed IDF**,
  `IDF = ln((1 + N) / (1 + df)) + 1`, which is never zero, so even "the" gets a non-zero score. It then applies
  **L2 normalisation**, so each document vector has unit length.
- **CountVectorizer** simply counts occurrences and treats all words as equally important.

### Getting scikit-learn close to the manual version

Even with `smooth_idf=False, norm=None` (and `token_pattern=r"(?u)\b\w+\b"` to keep "a"), `TfidfVectorizer` computes
`count × (ln(N / df) + 1)`: it uses raw counts rather than `count / doc_length`, and it adds 1 to every IDF. The
manual values are therefore `(sklearn_value − count) / doc_length`; this identity is checked in
[`tests/test_text_vectorization.py`](../tests/test_text_vectorization.py).

### Conclusion

- The manual TF-IDF and scikit-learn's `TfidfVectorizer` differ on every word, because of smoothing, the `+ 1` in the
  IDF, raw-count TF and normalisation. The clearest difference is "the", which is in every document: exactly 0 by hand,
  but 0.373 in scikit-learn.
- `CountVectorizer` does not account for how informative a word is across the corpus.
