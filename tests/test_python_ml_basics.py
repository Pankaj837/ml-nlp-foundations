import numpy as np
import pandas as pd
import pytest
import q4_naive_bayes_reviews as q4
import q5_spam_logistic_regression as q5
from q1_numpy_matrix_ops import boundary_clockwise, matrix_summary
from q2_alternate_sort import alternate_sort
from q3_pandas_grades import get_grade, grade_table

# --- Q1: matrix operations and boundary traversal ---------------------------------------------------------------


def test_matrix_summary():
    arr = np.arange(1, 17).reshape(4, 4)
    info = matrix_summary(arr)
    assert info["shape"] == (4, 4)
    assert info["total"] == 136
    assert info["row_sums"].tolist() == [10, 26, 42, 58]
    assert info["col_sums"].tolist() == [28, 32, 36, 40]
    assert (info["transpose"] == arr.T).all()


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((4, 4), [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5]),
        ((3, 4), [1, 2, 3, 4, 8, 12, 11, 10, 9, 5]),
        ((4, 3), [1, 2, 3, 6, 9, 12, 11, 10, 7, 4]),
        ((2, 3), [1, 2, 3, 6, 5, 4]),
        ((3, 2), [1, 2, 4, 6, 5, 3]),
        ((2, 2), [1, 2, 4, 3]),
        ((1, 4), [1, 2, 3, 4]),
        ((4, 1), [1, 2, 3, 4]),
        ((1, 1), [1]),
    ],
)
def test_boundary_clockwise(shape, expected):
    arr = np.arange(1, shape[0] * shape[1] + 1).reshape(shape)
    assert boundary_clockwise(arr).tolist() == expected


@pytest.mark.parametrize("shape", [(2, 2), (2, 5), (5, 2), (3, 3), (6, 7)])
def test_boundary_visits_each_edge_element_once_and_keeps_dtype(shape):
    arr = np.arange(shape[0] * shape[1]).reshape(shape)
    ring = boundary_clockwise(arr)
    edge = np.ones(shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    assert sorted(ring.tolist()) == sorted(arr[edge].tolist())
    assert ring.dtype == arr.dtype


@pytest.mark.parametrize("bad", [np.array([1, 2, 3]), np.empty((0, 3))])
def test_boundary_rejects_non_2d_or_empty(bad):
    with pytest.raises(ValueError):
        boundary_clockwise(bad)


# --- Q2: alternate sort -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([5, 1, 4, 2, 3], [1, 5, 2, 4, 3]),
        ([4.5, 1.5, 3.5, 2.5], [1.5, 4.5, 2.5, 3.5]),
        ([7], [7]),
        ([], []),
        ([2, 2, 1], [1, 2, 2]),
    ],
)
def test_alternate_sort(values, expected):
    assert alternate_sort(values).tolist() == expected


def test_alternate_sort_is_a_permutation():
    values = np.random.default_rng(0).uniform(0, 100, 11)
    out = alternate_sort(values)
    assert sorted(out.tolist()) == sorted(values.tolist())
    assert out[0] == values.min() and out[1] == values.max()


# --- Q3: grading ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("percentage", "grade"),
    [(100, "A"), (90, "A"), (89.99, "B"), (75, "B"), (74.99, "C"), (60, "C"), (59.99, "D"), (50, "D"), (49.99, "F"),
     (0, "F")],
)
def test_get_grade_boundaries(percentage, grade):
    assert get_grade(percentage) == grade


def test_grade_table():
    df = pd.DataFrame({"Name": ["John", "Bob"], "Math": [88, 61], "Physics": [79, 55], "Chemistry": [90, 49]})
    graded = grade_table(df)
    assert graded["Total"].tolist() == [257, 165]
    assert graded["Percentage"].tolist() == [85.67, 55.0]
    assert graded["Grade"].tolist() == ["B", "D"]
    assert "Total" not in df.columns  # input is not modified


# --- Q4 / Q5: tiny text classifiers -------------------------------------------------------------------------------


@pytest.mark.parametrize(("module", "texts"), [(q4, q4.REVIEWS), (q5, q5.TEXTS)])
def test_cross_validated_predictions_cover_every_text(module, texts):
    predictions = module.cross_validated_predictions(texts, module.LABELS)
    assert len(predictions) == len(texts)
    assert set(predictions) <= {0, 1}
    # Deterministic for a fixed seed.
    assert (predictions == module.cross_validated_predictions(texts, module.LABELS)).all()


@pytest.mark.parametrize(("module", "texts"), [(q4, q4.REVIEWS), (q5, q5.TEXTS)])
def test_model_fits_its_training_data(module, texts):
    model = module.build_model().fit(texts, module.LABELS)
    assert model.predict(texts).tolist() == module.LABELS


def test_models_on_new_sentences():
    reviews = q4.build_model().fit(q4.REVIEWS, q4.LABELS)
    assert reviews.predict(["A wonderful film with great acting.", "A horrible waste of time."]).tolist() == [1, 0]
    spam = q5.build_model().fit(q5.TEXTS, q5.LABELS)
    assert spam.predict(["You won a free prize, click now!", "Shall we meet for lunch tomorrow?"]).tolist() == [1, 0]


@pytest.mark.parametrize("module", [q4, q5])
def test_main_runs(module, capsys):
    module.main()
    assert "Cross-validated accuracy" in capsys.readouterr().out


def test_cross_validated_scores_quoted_in_the_readme():
    """Also fails if a text is predicted by a model that saw it: those predictions would all be right."""
    correct = [sum(m.cross_validated_predictions(t, m.LABELS) == np.array(m.LABELS)) for m, t in
               ((q4, q4.REVIEWS), (q5, q5.TEXTS))]
    assert correct == [3, 6]


def test_shared_words_of_the_q4_reviews():
    vectorizer = q4.CountVectorizer()
    present = vectorizer.fit_transform(q4.REVIEWS).toarray() > 0
    positive = np.array(q4.LABELS) == 1
    shared = present.sum(axis=0) > 1
    in_both = present[positive].any(axis=0) & present[~positive].any(axis=0)
    assert (shared.sum(), (shared & in_both).sum()) == (12, 10)


def test_a_missing_mark_is_not_a_zero():
    df = pd.DataFrame({"Name": ["Ann", "Bob"], "Math": [95, 80], "Physics": [95, 80], "Chemistry": [None, 80]})
    graded = grade_table(df)
    assert graded["Total"].isna().tolist() == graded["Grade"].isna().tolist() == [True, False]
    assert graded["Grade"][1] == "B"


def test_naive_bayes_adds_one_to_every_count():
    model = q4.build_model().fit(q4.REVIEWS, q4.LABELS)
    vectorizer, classifier = model[0], model[-1]
    n_words = vectorizer.transform(q4.REVIEWS[5:]).sum()  # all words of the negative reviews
    unseen = classifier.feature_log_prob_[0, vectorizer.vocabulary_["masterpiece"]]  # never in a negative review
    assert np.exp(unseen) == pytest.approx(1 / (n_words + len(vectorizer.vocabulary_)))
