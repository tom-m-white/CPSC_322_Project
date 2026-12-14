"""Programmer: Tom White
Course: CPSC 322, Pa #6
Date: 2026-12-8
"""

import pytest
from sklearn.metrics import classification_report as sklearn_report

from mysklearn.myevaluation import classification_report


def _assert_report(y_true, y_pred, labels=None):
    """Compare every row with sklearn and check that the text report includes them."""
    expected = sklearn_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0.0
    )
    actual = classification_report(y_true, y_pred, labels=labels, output_dict=True)
    assert actual.keys() == expected.keys()
    for name, scores in expected.items():
        assert actual[name] == pytest.approx(scores)

    text = classification_report(y_true, y_pred, labels=labels)
    assert "Precision" in text and "Recall" in text
    assert "F1-score" in text and "Support" in text
    for name in expected:
        assert name in text


def test_classification_report():
    """Cover the binary, multiclass, and label-subset examples."""
    # Win-lose and coffee acidity from the course's Measuring Classifier Performance lab.
    # https://github.com/DataScienceAlgorithms/M3-ML-Foundations/blob/main/E%20Measuring%20Classifier%20Performance.ipynb
    actual = ["win"] * 20 + ["lose"] * 20
    predicted = ["win"] * 18 + ["lose"] * 2 + ["win"] * 12 + ["lose"] * 8
    _assert_report(actual, predicted)

    labels = ["dry", "sharp", "moderate", "dull"]
    counts = [
        [20, 2, 2, 1],
        [0, 15, 1, 4],
        [1, 3, 18, 8],
        [4, 10, 4, 12],
    ]
    actual = []
    predicted = []
    for label, row in zip(labels, counts):
        actual.extend([label] * sum(row))
        for predicted_label, count in zip(labels, row):
            predicted.extend([predicted_label] * count)
    _assert_report(actual, predicted, labels)

    # Full and subset reports from sklearn's documentation examples.
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
    _assert_report([0, 1, 2, 2, 2], [0, 0, 2, 2, 1])
    _assert_report([1, 1, 1], [1, 1, 0], labels=[1, 2, 3])
