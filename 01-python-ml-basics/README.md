# 01 — Python & ML Basics

| Script | Task |
|---|---|
| [`q1_numpy_matrix_ops.py`](q1_numpy_matrix_ops.py) | 4×4 matrix: shape, total / row / column sums, transpose, and boundary elements in clockwise order (works for any non-empty 2-D shape) |
| [`q2_alternate_sort.py`](q2_alternate_sort.py) | Random floats (seeded) sorted, then rearranged as min, max, 2nd min, 2nd max, … |
| [`q3_pandas_grades.py`](q3_pandas_grades.py) | Pandas DataFrame of student marks: totals, percentages, letter grades, filtering |
| [`q4_naive_bayes_reviews.py`](q4_naive_bayes_reviews.py) | Movie-review sentiment on 10 hand-written reviews with `CountVectorizer` + Multinomial Naive Bayes |
| [`q5_spam_logistic_regression.py`](q5_spam_logistic_regression.py) | Spam vs ham on 12 hand-written messages with `CountVectorizer` + logistic regression |

```bash
python q1_numpy_matrix_ops.py
```

Each script exposes its logic as functions (for example `boundary_clockwise`, `alternate_sort`, `get_grade`) that
are covered by the tests in [`tests/`](../tests/), and only prints when run directly.

**A note on Q4 and Q5.** Ten or twelve sentences are far too few to measure how well a classifier generalises: an
80/20 split would leave two or three test sentences. The scripts therefore use stratified 5-fold cross-validation, so
every sentence is predicted once by a model that never saw it. Q5 gets 6 of 12 right, which is chance level.
Q4 gets only 3 of 10, below chance, and other fold seeds give about the same: 10 of the 12 words that its reviews share
("movie", "acting", "was", ...) occur in both classes, so holding a review out leaves these words counted more often in
the other class and pulls the prediction the wrong way. The scripts are a demonstration of the
scikit-learn workflow (vectorize, fit, predict), and finish by applying a model trained on all the sentences to two
new ones.
