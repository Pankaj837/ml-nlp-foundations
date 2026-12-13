"""TF-IDF implemented by hand and compared with scikit-learn's CountVectorizer and TfidfVectorizer.

Manual formula (per document d and term t):
    TF(t, d)  = count(t, d) / len(d)
    IDF(t)    = ln(N / df(t))
    TF-IDF    = TF * IDF
"""

import math

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

CORPUS = [
    "the sun is a star",
    "the moon is a satellite",
    "the sun and moon are celestial bodies",
]


def manual_tf_idf(corpus):
    """Return (matrix, vocab): rows are documents, columns follow the sorted vocabulary.

    Documents are lower-cased and split on whitespace, so single-letter words such as "a" are kept.
    """
    docs = [doc.lower().split() for doc in corpus]
    vocab = sorted({word for doc in docs for word in doc})
    n_docs = len(docs)
    df = {word: sum(1 for doc in docs if word in doc) for word in vocab}
    idf = {word: math.log(n_docs / df[word]) for word in vocab}
    matrix = []
    for doc in docs:
        doc_len = len(doc)
        matrix.append([doc.count(word) / doc_len * idf[word] if doc_len else 0.0 for word in vocab])
    return np.array(matrix), vocab


def sklearn_matrices(corpus):
    """Fit CountVectorizer and TfidfVectorizer with default settings; return (counts, tfidf, vocab).

    Both use the same default tokenizer, so they share one vocabulary.
    """
    counts = CountVectorizer().fit_transform(corpus).toarray()
    tfidf = TfidfVectorizer()
    weights = tfidf.fit_transform(corpus).toarray()
    return counts, weights, list(tfidf.get_feature_names_out())


def main():
    manual, vocab = manual_tf_idf(CORPUS)
    counts, weights, sk_vocab = sklearn_matrices(CORPUS)

    print("=== Vocabulary (Manual) ===")
    print(vocab)
    print("\n=== Manual TF-IDF Matrix ===")
    print(np.round(manual, 3))

    print("\n=== scikit-learn Vocabulary (CountVectorizer and TfidfVectorizer) ===")
    print(sk_vocab)
    print("(the default token_pattern only keeps tokens of 2+ characters, so 'a' is dropped)")
    print("=== CountVectorizer Matrix ===")
    print(counts)
    print("=== TfidfVectorizer Matrix ===")
    print(np.round(weights, 3))


if __name__ == "__main__":
    main()
