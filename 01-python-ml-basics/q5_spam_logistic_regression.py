"""Q5: spam vs ham messages with CountVectorizer + logistic regression.

With only twelve messages, a single 80/20 split leaves three test messages, so its accuracy can only take a few
values and mostly reflects which messages landed in the test set. Instead every message is predicted once by a model
that did not see it (stratified 5-fold cross-validation, so each fold keeps the class balance). The cross-validated
accuracy is close to chance because held-out messages share few words with the rest: twelve sentences can show how
the scikit-learn API works, but they cannot measure how well a classifier generalises.
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

TEXTS = [
    "Let's have lunch tomorrow",
    "Are we still meeting at 10am?",
    "Don't forget to submit the report.",
    "Happy birthday, have a great day!",
    "Can you review my code?",
    "See you at the party tonight.",
    "Congratulations, you have won a lottery, click here!",
    "Earn $1000 per day, no work required.",
    "Exclusive deal just for you, limited time offer!",
    "You won a free vacation to Bahamas, reply now.",
    "Get cheap medicines without prescription now.",
    "This is not spam, I promise you will benefit.",
]
LABELS = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]  # 0 = ham, 1 = spam


def build_model():
    """Bag-of-words counts followed by a logistic-regression classifier."""
    return make_pipeline(CountVectorizer(), LogisticRegression(max_iter=1000))


def cross_validated_predictions(texts, labels, n_splits=5, seed=0):
    """Predict each text with a model fitted on the folds that do not contain it."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(build_model(), texts, labels, cv=cv)


def main():
    predictions = cross_validated_predictions(TEXTS, LABELS)
    print("Cross-validated predictions (each message is predicted by a model that never saw it):")
    for text, actual, pred in zip(TEXTS, LABELS, predictions, strict=True):
        print(f"  actual={actual} predicted={pred}  {text!r}")
    print(f"Cross-validated accuracy: {accuracy_score(LABELS, predictions):.2f} on {len(TEXTS)} messages")

    model = build_model().fit(TEXTS, LABELS)
    print("\nModel trained on all twelve messages, applied to new sentences:")
    for text in ["You won a free prize, click now!", "Shall we meet for lunch tomorrow?"]:
        print(f"  {model.predict([text])[0]}  {text!r}")


if __name__ == "__main__":
    main()
