"""Tests for stage 02. Nothing here downloads data: NLTK stop words and GloVe vectors are replaced by small fakes."""

import math

import numpy as np
import pandas as pd
import pytest
import sms_spam_glove as sms
import tweet_sentiment_glove as tweets
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from tfidf_from_scratch import CORPUS, manual_tf_idf, sklearn_matrices

# --- TF-IDF from scratch ------------------------------------------------------------------------------------------


def test_manual_tfidf_vocabulary_is_sorted_and_keeps_single_letters():
    _, vocab = manual_tf_idf(CORPUS)
    assert vocab == ["a", "and", "are", "bodies", "celestial", "is", "moon", "satellite", "star", "sun", "the"]


def test_manual_tfidf_matches_the_formula_entry_by_entry():
    matrix, vocab = manual_tf_idf(CORPUS)
    docs = [doc.split() for doc in CORPUS]
    n = len(docs)
    for i, doc in enumerate(docs):
        for j, word in enumerate(vocab):
            df = sum(word in d for d in docs)
            expected = doc.count(word) / len(doc) * math.log(n / df)
            assert matrix[i, j] == pytest.approx(expected)


def test_manual_tfidf_known_values():
    matrix, vocab = manual_tf_idf(CORPUS)
    row = dict(zip(vocab, matrix[0], strict=True))  # "the sun is a star"
    assert row["the"] == 0.0  # in every document -> ln(3/3) = 0
    assert row["sun"] == pytest.approx(0.2 * math.log(1.5))  # 0.081
    assert row["star"] == pytest.approx(0.2 * math.log(3))  # 0.220
    assert row["moon"] == 0.0  # absent from the document


def test_manual_tfidf_relation_to_unsmoothed_unnormalised_sklearn():
    """sklearn with smooth_idf=False, norm=None computes count * (ln(N/df) + 1), not (count/len) * ln(N/df)."""
    manual, vocab = manual_tf_idf(CORPUS)
    pattern = r"(?u)\b\w+\b"  # also keep the single-letter word "a"
    sk = TfidfVectorizer(smooth_idf=False, norm=None, token_pattern=pattern)
    weights = sk.fit_transform(CORPUS).toarray()
    counts = CountVectorizer(token_pattern=pattern).fit_transform(CORPUS).toarray()
    assert list(sk.get_feature_names_out()) == vocab
    doc_lengths = np.array([[len(doc.split())] for doc in CORPUS])
    np.testing.assert_allclose(manual, (weights - counts) / doc_lengths, atol=1e-12)


def test_sklearn_matrices_default_settings():
    counts, weights, vocab = sklearn_matrices(CORPUS)
    assert "a" not in vocab  # default token_pattern drops 1-character tokens
    assert counts.shape == weights.shape == (3, len(vocab))
    np.testing.assert_allclose(np.linalg.norm(weights, axis=1), 1.0)  # L2-normalised rows
    the = vocab.index("the")
    assert (weights[:, the] > 0).all()  # smoothed IDF keeps the common word non-zero


def test_manual_tfidf_ignores_case_and_empty_documents():
    matrix, vocab = manual_tf_idf(["Sun sun", "", "moon"])
    assert vocab == ["moon", "sun"]
    np.testing.assert_allclose(matrix, [[0.0, math.log(3)], [0.0, 0.0], [math.log(3), 0.0]])


# --- GloVe helpers ------------------------------------------------------------------------------------------------


class FakeVectors:
    """The tiny subset of gensim's KeyedVectors interface the scripts use."""

    def __init__(self, table):
        self.table = {word: np.asarray(vec, dtype=float) for word, vec in table.items()}
        self.key_to_index = {word: i for i, word in enumerate(self.table)}
        self.vector_size = len(next(iter(self.table.values())))

    def __contains__(self, word):
        return word in self.table

    def __getitem__(self, word):
        return self.table[word]


FAKE = FakeVectors({"free": [1.0, 0.0], "prize": [0.0, 1.0], "flight": [2.0, 2.0]})


@pytest.mark.parametrize("module", [sms, tweets])
def test_avg_word_vector(module):
    np.testing.assert_allclose(module.avg_word_vector(["free", "prize", "unknown"], FAKE), [0.5, 0.5])
    np.testing.assert_allclose(module.avg_word_vector(["unknown"], FAKE), [0.0, 0.0])
    np.testing.assert_allclose(module.avg_word_vector([], FAKE), [0.0, 0.0])


def test_preprocess_sms():
    assert sms.preprocess_sms("WIN a FREE prize!!! Call now.", {"a", "now"}) == ["win", "free", "prize", "call"]


def test_load_sms_accepts_both_column_layouts(tmp_path):
    kaggle = tmp_path / "kaggle.csv"
    pd.DataFrame({"v1": ["ham", "spam"], "v2": ["hi", "win"], "Unnamed: 2": [None, None]}).to_csv(kaggle, index=False)
    other = tmp_path / "other.csv"
    pd.DataFrame({"Label": ["spam"], "Message": ["win"]}).to_csv(other, index=False)
    assert sms.load_sms(kaggle).to_dict("list") == {"label": ["ham", "spam"], "message": ["hi", "win"]}
    assert sms.load_sms(other).to_dict("list") == {"label": ["spam"], "message": ["win"]}


def test_load_sms_rejects_unknown_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        sms.load_sms(bad)


@pytest.mark.parametrize("module_loader", [sms.load_sms, tweets.load_tweets])
def test_missing_csv_exits_with_instructions(module_loader, tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        module_loader(tmp_path / "missing.csv")


def test_preprocess_tweet_expands_contractions_before_stripping_punctuation():
    stop = {"do", "the", "is", "i", "am", "it"}
    assert tweets.preprocess_tweet("I don't like the delay", stop) == ["not", "like", "delay"]
    assert tweets.preprocess_tweet("It isn’t great", stop) == ["not", "great"]  # curly apostrophe


def test_preprocess_tweet_removes_urls_mentions_hashtags_and_punctuation():
    tokens = tweets.preprocess_tweet("@united Lost bag!! #fail http://t.co/abc", set())
    assert tokens == ["lost", "bag"]


def test_preprocess_tweet_applies_lemmatizer():
    assert tweets.preprocess_tweet("bags delayed", set(), lemmatize=lambda w: w.rstrip("s")) == ["bag", "delayed"]


def test_load_tweets_requires_columns(tmp_path):
    bad = tmp_path / "Tweets.csv"
    pd.DataFrame({"text": ["hi"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        tweets.load_tweets(bad)


def test_stop_words_keep_negations():
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        pytest.skip("NLTK stop-word corpus not installed (tests never download it)")
    stop = tweets.load_stop_words()
    assert {"not", "no", "nor"}.isdisjoint(stop)
    assert "don't" not in stop
    assert "the" in stop
