"""SMS spam detection: stop-word removal, averaged GloVe (100-d) word vectors, logistic regression.

Needs ``spam.csv`` (SMS Spam Collection, columns v1/v2 or Label/Message) next to this script. The NLTK stop-word list
and the GloVe vectors are downloaded on first run.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "spam.csv"
SEED = 42


def strip_punctuation(text):
    """Drop apostrophes ("don't" -> "dont") and turn other punctuation into spaces ("a...b" -> "a   b")."""
    return re.sub(r"[^\w\s]", " ", re.sub(r"['’]", "", text))


def load_stop_words():
    """English stop words from NLTK as a set, without apostrophes ("dont"), as ``preprocess_sms`` leaves them."""
    import nltk
    from nltk.corpus import stopwords

    nltk.download("stopwords", quiet=True)
    return {strip_punctuation(word) for word in stopwords.words("english")}


def preprocess_sms(text, stop_words):
    """Lower-case, strip punctuation, split on whitespace and drop stop words."""
    return [word for word in strip_punctuation(text.lower()).split() if word not in stop_words]


def avg_word_vector(tokens, model):
    """Mean of the embeddings of the tokens the model knows; a zero vector if it knows none."""
    vectors = [model[word] for word in tokens if word in model]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size)


def load_sms(path=DATA_PATH):
    """Read the SMS Spam Collection CSV into a DataFrame with 'label' and 'message' columns."""
    if not Path(path).is_file():
        sys.exit(
            f"{path} not found. Download the SMS Spam Collection as spam.csv "
            "(e.g. https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place it next to this script."
        )
    df = pd.read_csv(path, encoding="latin-1")
    for label_col, message_col in (("v1", "v2"), ("Label", "Message")):
        if {label_col, message_col} <= set(df.columns):
            return df[[label_col, message_col]].set_axis(["label", "message"], axis=1)
    raise ValueError("CSV must contain columns 'v1' and 'v2' or 'Label' and 'Message'.")


def predict_message_class(clf, w2v_model, stop_words, message):
    """Classify one raw message as 'spam' or 'ham'."""
    vector = avg_word_vector(preprocess_sms(message, stop_words), w2v_model).reshape(1, -1)
    return "spam" if clf.predict(vector)[0] == 1 else "ham"


def main():
    import gensim.downloader as api

    df = load_sms().drop_duplicates("message")  # a repeated message could land in both train and test
    stop_words = load_stop_words()
    w2v_model = api.load("glove-wiki-gigaword-100")  # downloaded once and cached by gensim

    X = np.vstack([avg_word_vector(preprocess_sms(m, stop_words), w2v_model) for m in df["message"]])
    y = df["label"].map({"ham": 0, "spam": 1})

    # Stratify so the minority spam class has the same share in train and test.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(f"SMS Spam Test Accuracy: {accuracy_score(y_test, y_pred):.4f} (always 'ham': {(y_test == 0).mean():.4f})")
    # Accuracy alone flatters an imbalanced dataset, so also show per-class precision and recall.
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))

    for message in ["Congratulations! You won a free ticket, call now to claim", "Are we still on for dinner tonight?"]:
        print(f"{predict_message_class(clf, w2v_model, stop_words, message):>4}: {message}")


if __name__ == "__main__":
    main()
