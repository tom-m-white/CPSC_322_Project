"""
Programmer: Tom White
Course: CPSC 322, Programming Assignment #6
Date: 2026-12-8
Tests for the classification algorithms used in PA4 and PA6.
"""


import numpy as np
import pytest
from scipy import stats
from mysklearn.mysimplelinearregressor import MySimpleLinearRegressor
from mysklearn.myclassifiers import (MySimpleLinearRegressionClassifier,
                                    MyKNeighborsClassifier, MyDummyClassifier,
                                    MyNaiveBayesClassifier)


X_train_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
y_train_example1 = ["bad", "bad", "good", "good"]

X_train_example2 = [
    [3, 2], [6, 6], [4, 1], [4, 4], [1, 2], [2, 0], [0, 3], [1, 6]]
y_train_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

X_train_bramer = [
    [0.8, 6.3], [1.4, 8.1], [2.1, 7.4], [2.6, 14.3], [6.8, 12.6],
    [8.8, 9.8], [9.2, 11.6], [10.8, 9.6], [11.8, 9.9], [12.4, 6.5],
    [12.8, 1.1], [14.0, 19.9], [14.2, 18.5], [15.6, 17.4], [15.8, 12.2],
    [16.6, 6.7], [17.4, 4.5], [18.2, 6.9], [19.0, 3.4], [19.6, 11.1]]
y_train_bramer = [
    "-", "-", "-", "+", "-", "+", "-", "+", "+", "+",
    "-", "-", "-", "-", "-", "+", "+", "+", "-", "+"]


def my_discretizer(value):
    """Apply the assignment's high/low rule."""
    if value >= 100:
        return "high"
    return "low"


def test_simple_linear_regression_classifier_fit():
    np.random.seed(0)
    X_train = []
    x_values = []
    y_train = []
    for x in range(100):
        X_train.append([x])
        x_values.append(x)
        y_train.append(2 * x + np.random.normal(0, 25))

    classifier = MySimpleLinearRegressionClassifier(my_discretizer)
    classifier.fit(X_train, y_train)
    expected = stats.linregress(x_values, y_train)
    assert np.isclose(classifier.regressor.slope, expected.slope)
    assert np.isclose(classifier.regressor.intercept, expected.intercept)


def test_simple_linear_regression_classifier_predict():
    # y = 2x + 10 gives 10, 98, 100, 110 for these test values.
    regressor = MySimpleLinearRegressor(slope=2, intercept=10)
    classifier = MySimpleLinearRegressionClassifier(my_discretizer, regressor)
    X_test = [[0], [44], [45], [50]]
    expected = ["low", "low", "high", "high"]
    assert classifier.predict(X_test) == expected
    classifier.fit([[0], [1], [2]], [10, 12, 14])
    assert classifier.predict(X_test) == expected

    # y = -3x + 130 gives 130, 100, 97, 70.
    regressor = MySimpleLinearRegressor(slope=-3, intercept=130)
    classifier = MySimpleLinearRegressionClassifier(my_discretizer, regressor)
    X_test = [[0], [10], [11], [20]]
    expected = ["high", "high", "low", "low"]
    assert classifier.predict(X_test) == expected
    classifier.fit([[0], [1], [2]], [130, 127, 124])
    assert classifier.predict(X_test) == expected


def test_kneighbors_classifier_kneighbors():
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_example1, y_train_example1)
    distances, indices = classifier.kneighbors([[0, 0], [1, 1]])
    assert indices == [[3, 2, 1], [0, 1, 2]]
    assert np.allclose(distances[0], np.sqrt([0, 0.1089, 1]))
    assert np.allclose(distances[1], np.sqrt([0, 1, 1.4489]))

    classifier.fit(X_train_example2, y_train_example2)
    distances, indices = classifier.kneighbors([[2, 3], [5, 5]])
    assert indices == [[0, 4, 6], [1, 3, 0]]
    assert np.allclose(distances[0], np.sqrt([2, 2, 4]))
    assert np.allclose(distances[1], np.sqrt([2, 2, 13]))

    classifier = MyKNeighborsClassifier(n_neighbors=5)
    classifier.fit(X_train_bramer, y_train_bramer)
    distances, indices = classifier.kneighbors([[9.1, 11.0]])
    assert indices == [[6, 5, 7, 4, 8]]
    assert np.allclose(distances[0], np.sqrt([0.37, 1.53, 4.85, 7.85, 8.50]))


def test_kneighbors_classifier_predict():
    classifier = MyKNeighborsClassifier(n_neighbors=3)
    classifier.fit(X_train_example1, y_train_example1)
    assert classifier.predict([[0, 0], [1, 1]]) == ["good", "bad"]

    classifier.fit(X_train_example2, y_train_example2)
    assert classifier.predict([[2, 3], [5, 5]]) == ["yes", "no"]

    classifier = MyKNeighborsClassifier(n_neighbors=5)
    classifier.fit(X_train_bramer, y_train_bramer)
    # Neighbor labels are -, +, +, -, +, so + wins 3 to 2.
    assert classifier.predict([[9.1, 11.0]]) == ["+"]


def test_dummy_classifier_fit():
    np.random.seed(0)
    classifier = MyDummyClassifier()

    y_train = list(np.random.choice(["yes", "no"], 100, p=[0.7, 0.3]))
    classifier.fit(None, y_train)
    assert classifier.most_common_label == "yes"

    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, p=[0.2, 0.6, 0.2]))
    classifier.fit(None, y_train)
    assert classifier.most_common_label == "no"

    classifier.fit(None, [1, 2, 3, 3, 3, 2])
    assert classifier.most_common_label == 3


def test_dummy_classifier_predict():
    np.random.seed(0)
    classifier = MyDummyClassifier()
    X_test = [[0], [100], [-10], [50]]

    y_train = list(np.random.choice(["yes", "no"], 100, p=[0.7, 0.3]))
    classifier.fit(None, y_train)
    assert classifier.predict(X_test) == ["yes", "yes", "yes", "yes"]

    y_train = list(np.random.choice(["yes", "no", "maybe"], 100, p=[0.2, 0.6, 0.2]))
    classifier.fit(None, y_train)
    assert classifier.predict(X_test) == ["no", "no", "no", "no"]

    classifier.fit(None, [1, 2, 3, 3, 3, 2])
    assert classifier.predict(X_test) == [3, 3, 3, 3]
    assert classifier.predict([]) == []


def test_neighbor_ties_and_single_neighbor():
    classifier = MyKNeighborsClassifier(n_neighbors=2)
    classifier.fit([[0], [2], [4]], ["left", "right", "right"])
    distances, indices = classifier.kneighbors([[1]])
    assert indices == [[0, 1]]
    assert np.allclose(distances[0], [1, 1])
    assert classifier.predict([[1]]) == ["left"]
    classifier.n_neighbors = 1
    assert classifier.predict([[3.9]]) == ["right"]


def test_dummy_tie_uses_first_label():
    classifier = MyDummyClassifier()
    classifier.fit(None, ["yes", "no"])
    assert classifier.predict([[1]]) == ["yes"]



# The three training tables are supplied in the PA6 assignment.
IN_CLASS_X = [[1, 5], [2, 6], [1, 5], [1, 5], [1, 6], [2, 6], [1, 5], [1, 6]]
IN_CLASS_Y = ["yes", "yes", "no", "no", "yes", "no", "yes", "yes"]

IPHONE_X = [
    [1, 3, "fair"], [1, 3, "excellent"], [2, 3, "fair"], [2, 2, "fair"],
    [2, 1, "fair"], [2, 1, "excellent"], [2, 1, "excellent"], [1, 2, "fair"],
    [1, 1, "fair"], [2, 2, "fair"], [1, 2, "excellent"], [2, 2, "excellent"],
    [2, 3, "fair"], [2, 2, "excellent"], [2, 3, "fair"],
]
IPHONE_Y = [
    "no", "no", "yes", "yes", "yes", "no", "yes", "no",
    "yes", "yes", "yes", "yes", "yes", "no", "yes",
]

TRAIN_X = [
    ["weekday", "spring", "none", "none"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "none", "slight"],
    ["weekday", "winter", "high", "heavy"],
    ["saturday", "summer", "normal", "none"],
    ["weekday", "autumn", "normal", "none"],
    ["holiday", "summer", "high", "slight"],
    ["sunday", "summer", "normal", "none"],
    ["weekday", "winter", "high", "heavy"],
    ["weekday", "summer", "none", "slight"],
    ["saturday", "spring", "high", "heavy"],
    ["weekday", "summer", "high", "slight"],
    ["saturday", "winter", "normal", "none"],
    ["weekday", "summer", "high", "none"],
    ["weekday", "winter", "normal", "heavy"],
    ["saturday", "autumn", "high", "slight"],
    ["weekday", "autumn", "none", "heavy"],
    ["holiday", "spring", "normal", "slight"],
    ["weekday", "spring", "normal", "none"],
    ["weekday", "spring", "normal", "slight"],
]
TRAIN_Y = [
    "on time", "on time", "on time", "late", "on time", "very late", "on time",
    "on time", "very late", "on time", "cancelled", "on time", "late", "on time",
    "very late", "on time", "on time", "on time", "on time", "on time",
]


def _assert_naive_bayes_tables(model, domains, counts, sample_count):
    """Compare all priors and conditionals to probabilities derived from hand counts."""
    expected_priors = {label: rows / sample_count for label, (rows, _) in counts.items()}
    assert model.priors == pytest.approx(expected_priors)
    assert model.conditionals.keys() == counts.keys()

    for label, (rows, columns) in counts.items():
        assert len(model.conditionals[label]) == len(domains)
        for index, (domain, feature_counts) in enumerate(zip(domains, columns)):
            expected = {value: count / rows for value, count in zip(domain, feature_counts)}
            assert model.conditionals[label][index] == pytest.approx(expected)


def test_naive_bayes_classifier_fit():
    """Check every prior and conditional for the three assignment training sets."""
    model = MyNaiveBayesClassifier()
    model.fit(IN_CLASS_X, IN_CLASS_Y)
    _assert_naive_bayes_tables(model, [[1, 2], [5, 6]], {
        "yes": (5, [[4, 1], [2, 3]]),
        "no": (3, [[2, 1], [2, 1]]),
    }, 8)

    model.fit(IPHONE_X, IPHONE_Y)
    _assert_naive_bayes_tables(model, [[1, 2], [1, 2, 3], ["fair", "excellent"]], {
        "yes": (10, [[2, 8], [3, 4, 3], [7, 3]]),
        "no": (5, [[3, 2], [1, 2, 2], [2, 3]]),
    }, 15)

    # Exact numerators from Bramer Figure 3.2, before the displayed rounding.
    # https://link.springer.com/book/10.1007/978-1-4471-7307-6
    model.fit(TRAIN_X, TRAIN_Y)
    train_domains = [
        ["weekday", "saturday", "sunday", "holiday"],
        ["spring", "summer", "autumn", "winter"],
        ["none", "high", "normal"],
        ["none", "slight", "heavy"],
    ]
    _assert_naive_bayes_tables(model, train_domains, {
        "on time": (14, [[9, 2, 1, 2], [4, 6, 2, 2], [5, 4, 5], [5, 8, 1]]),
        "late": (2, [[1, 1, 0, 0], [0, 0, 0, 2], [0, 1, 1], [1, 0, 1]]),
        "very late": (3, [[3, 0, 0, 0], [0, 0, 1, 2], [0, 1, 2], [1, 0, 2]]),
        "cancelled": (1, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0], [0, 0, 1]]),
    }, 20)


def test_naive_bayes_classifier_predict():
    """Check predictions against the in-class, iPhone, and Bramer desk checks."""
    model = MyNaiveBayesClassifier()
    model.fit(IN_CLASS_X, IN_CLASS_Y)
    # The scores for [1, 5] are 1/5 for yes and 1/6 for no.
    assert model.predict([[1, 5]]) == ["yes"]

    model.fit(IPHONE_X, IPHONE_Y)
    # The iPhone lab inputs are also listed in Decision Trees, Lab Task 3.
    # https://github.com/DataScienceAlgorithms/M4-Supervised-Learning/blob/main/B%20Decision%20Trees.ipynb
    # The yes/no scores are (0.14933..., 0.02133...) and (0.012, 0.024).
    assert model.predict([[2, 2, "fair"], [1, 1, "excellent"]]) == ["yes", "no"]

    model.fit(TRAIN_X, TRAIN_Y)
    query_rows = [
        ["weekday", "winter", "high", "heavy"],
        ["weekday", "summer", "high", "heavy"],
        ["sunday", "summer", "normal", "slight"],
    ]
    assert model.predict(query_rows) == ["very late", "on time", "on time"]
    assert model.predict([["weekday", "unknown", "high", "heavy"]]) == ["on time"]
