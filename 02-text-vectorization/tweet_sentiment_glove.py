"""Airline-tweet sentiment (negative / neutral / positive) with averaged GloVe-Twitter (25-d) vectors.

Pipeline: lower-case, expand contractions, remove URLs / @mentions / #hashtags / punctuation, drop stop words (but
keep negations such as "not"), lemmatize, average the word vectors, then multinomial logistic regression.

Needs ``Tweets.csv`` (Twitter US Airline Sentiment, columns ``text`` and ``airline_sentiment``) next to this script.
The NLTK data and the GloVe vectors are downloaded on first run.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "Tweets.csv"
DATA_URL = "https://raw.githubusercontent.com/satyajeetkrjha/kaggle-Twitter-US-Airline-Sentiment-/master/Tweets.csv"
SEED = 42

CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "n't": " not",  # don't, isn't, didn't, wasn't, ...; after the two irregular forms above
    "i'm": "i am",
    "it's": "it is",
    "i've": "i have",
}
# Negations flip sentiment, so they must survive stop-word removal.
NEGATIONS = {"no", "not", "nor", "cannot"}


def load_stop_words():
    """NLTK English stop words minus negations ("not", "no", "nor" and the n't forms)."""
    import nltk
    from nltk.corpus import stopwords

    nltk.download("stopwords", quiet=True)
    return {w.replace("'", "") for w in stopwords.words("english") if w not in NEGATIONS and not w.endswith("n't")}


def load_lemmatizer():
    import nltk
    from nltk.stem import WordNetLemmatizer

    nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer()


def preprocess_tweet(text, stop_words, lemmatize=lambda word: word):
    """Return the cleaned, lemmatized tokens of one tweet."""
    text = text.lower().replace("’", "'")  # curly apostrophes -> straight, so contractions match
    # Expand contractions before punctuation is stripped; afterwards "don't" would already be "dont".
    for contraction, expansion in CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    text = re.sub(r"http\S+|@\w+|#\w+", " ", text)
    # Drop other apostrophes, and turn punctuation into spaces so that "late...again" stays two words.
    text = re.sub(r"[^\w\s]", " ", text.replace("'", ""))
    return [lemmatize(word) for word in text.split() if word not in stop_words]


def avg_word_vector(tokens, model):
    """Mean of the embeddings of the tokens the model knows; a zero vector if it knows none."""
    vectors = [model[word] for word in tokens if word in model.key_to_index]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)


def load_tweets(path=DATA_PATH):
    if not Path(path).is_file():
        sys.exit(f"{path} not found. Download Tweets.csv from {DATA_URL} and place it next to this script.")
    df = pd.read_csv(path)
    if "text" not in df or "airline_sentiment" not in df:
        raise ValueError("CSV must contain 'text' and 'airline_sentiment' columns")
    return df


def main():
    import gensim.downloader as api

    df = load_tweets().drop_duplicates("text")  # a repeated tweet could land in both train and test
    stop_words = load_stop_words()
    lemmatize = load_lemmatizer().lemmatize
    w2v_model = api.load("glove-twitter-25")  # downloaded once and cached by gensim

    def tweet_vector(tweet):
        return avg_word_vector(preprocess_tweet(tweet, stop_words, lemmatize), w2v_model)

    X = np.vstack([tweet_vector(t) for t in df["text"]])
    y = df["airline_sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    # With the default lbfgs solver, scikit-learn fits a multinomial model for 3+ classes (the old
    # multi_class="multinomial" argument is deprecated and no longer needed).
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    majority = y_test.value_counts(normalize=True).max()
    print(f"Twitter Sentiment Test Accuracy: {accuracy_score(y_test, y_pred):.4f} (most common class: {majority:.4f})")
    print(classification_report(y_test, y_pred, digits=4))

    for tweet in ["@united thanks for the great service, smooth flight!", "@united my bag is lost and nobody helps"]:
        print(f"{clf.predict(tweet_vector(tweet).reshape(1, -1))[0]:>8}: {tweet}")


if __name__ == "__main__":
    main()
