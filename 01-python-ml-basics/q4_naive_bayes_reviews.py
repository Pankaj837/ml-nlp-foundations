"""Q4: movie-review sentiment with CountVectorizer + Multinomial Naive Bayes.

With only ten reviews, a single 80/20 split leaves two test reviews, so its accuracy can only take a few values and
mostly reflects which reviews landed in the test set. Instead every review is predicted once by a model that did not
see it (stratified 5-fold cross-validation, so each fold keeps the class balance). The cross-validated
accuracy is 3/10, below chance: most words the reviews share occur in both classes, so holding a review out leaves
those words counted more often in the other class. Ten sentences can show how the scikit-learn API works, but they
cannot measure how well a classifier generalises.
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

REVIEWS = [
    "I absolutely loved this movie, it was fantastic!",
    "Best movie I have seen in a long time.",
    "An excellent film with great performances.",
    "Truly enjoyed, wonderful story and acting.",
    "It's a masterpiece, highly recommended.",
    "I hated this movie, it was a waste of time.",
    "Worst movie ever, plot was horrible.",
    "Terrible film, do not recommend.",
    "Poor acting and predictable story.",
    "One of the worst films I have watched.",
]
LABELS = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]  # 1 = positive, 0 = negative


def build_model():
    """Bag-of-words counts followed by a Multinomial Naive Bayes classifier."""
    return make_pipeline(CountVectorizer(), MultinomialNB())


def cross_validated_predictions(texts, labels, n_splits=5, seed=0):
    """Predict each text with a model fitted on the folds that do not contain it."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(build_model(), texts, labels, cv=cv)


def main():
    predictions = cross_validated_predictions(REVIEWS, LABELS)
    print("Cross-validated predictions (each review is predicted by a model that never saw it):")
    for review, actual, pred in zip(REVIEWS, LABELS, predictions, strict=True):
        print(f"  actual={actual} predicted={pred}  {review!r}")
    print(f"Cross-validated accuracy: {accuracy_score(LABELS, predictions):.2f} on {len(REVIEWS)} reviews")

    model = build_model().fit(REVIEWS, LABELS)
    print("\nModel trained on all ten reviews, applied to new sentences:")
    for text in ["A wonderful film with great acting.", "A horrible waste of time."]:
        print(f"  {model.predict([text])[0]}  {text!r}")


if __name__ == "__main__":
    main()
