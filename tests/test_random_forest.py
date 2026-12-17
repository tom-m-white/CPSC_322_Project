"""Check forest training and predictions with small examples and scikit-learn."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.metrics import accuracy_score as sklearn_accuracy_score
from sklearn.preprocessing import LabelBinarizer
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier

from mysklearn import myevaluation
from mysklearn.myclassifiers import MyDecisionTreeClassifier, MyRandomForestClassifier
from test_decision_tree import INTERVIEW_X, INTERVIEW_Y


def test_bootstrap_sample():
    """Check that a repeated draw stays in the sample and an unused row is left out."""
    X = [[0], [1], [2], [3]]
    y = ["a", "b", "c", "d"]

    X_sample, X_oob, y_sample, y_oob = myevaluation.bootstrap_sample(X, y, random_state=42)

    assert X_sample == [[2], [3], [0], [2]]
    assert y_sample == ["c", "d", "a", "c"]
    assert X_oob == [[1]]
    assert y_oob == ["b"]


def test_random_tree_draws_features_at_each_node():
    """With one candidate per node, the two branches can choose different features."""
    X = [
        [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
        [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
    ]
    y = [0, 1, 1, 0, 1, 0, 0, 1]
    model = MyDecisionTreeClassifier(max_features=1, random_state=3)

    model.fit(X, y)

    # Parity requires all three features along every path.
    root_type, root_feature, left, right = model.tree
    assert (root_type, root_feature) == ("Attribute", "att0")
    assert left[2][:2] == ["Attribute", "att1"]
    assert right[2][:2] == ["Attribute", "att2"]
    assert model.predict(X) == y


def test_entropy_split_matches_sklearn():
    """Both trees split on the second feature, which perfectly predicts the label."""
    X = [[0, 0], [1, 0], [0, 1], [1, 1]]
    y = [0, 0, 1, 1]
    model = MyDecisionTreeClassifier(max_features=2, random_state=9)
    reference = SklearnDecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=9)

    model.fit(X, y)
    reference.fit(X, y)

    assert model.tree[:2] == ["Attribute", "att1"]
    assert reference.tree_.feature[0] == 1
    assert model.predict(X) == reference.predict(X).tolist()


def test_forest_keeps_the_best_out_of_bag_trees(monkeypatch):
    """The two trees scoring 0.5 outrank the tree scoring 0 and the unscored tree."""
    X = [[0], [1], [2]]
    y = [0, 1, 1]
    first_good_sample = [[1]] * 3
    second_good_sample = [[2]] * 3
    draws = iter([
        ([[0]] * 3, [[1], [2]], [0, 0, 0], [1, 1]),
        (first_good_sample, [[0], [2]], [1, 1, 1], [0, 1]),
        (second_good_sample, [[0], [1]], [1, 1, 1], [0, 1]),
        (X, [], y, []),
    ])
    monkeypatch.setattr(myevaluation, "bootstrap_sample", lambda *args, **kwargs: next(draws))
    model = MyRandomForestClassifier(N=4, M=2, F=1, random_state=4)

    model.fit(X, y)

    assert model.oob_scores_ == [0.0, 0.5, 0.5, None]
    assert model.selected_indices_ == [1, 2]
    assert model.trees[0].X_train == first_good_sample
    assert model.trees[1].X_train == second_good_sample


def test_out_of_bag_accuracy_matches_sklearn(monkeypatch):
    """Use scikit-learn to score each interview tree on its own unused rows."""
    bootstrap = myevaluation.bootstrap_sample
    validation_sets = []

    def record_validation(X, y, random_state):
        X_sample, X_oob, y_sample, y_oob = bootstrap(X, y, random_state=random_state)
        validation_sets.append((X_oob, y_oob))
        return X_sample, X_oob, y_sample, y_oob

    monkeypatch.setattr(myevaluation, "bootstrap_sample", record_validation)
    model = MyRandomForestClassifier(N=20, M=20, F=2, random_state=7)

    model.fit(INTERVIEW_X, INTERVIEW_Y)

    assert len(validation_sets) == len(model.trees) == 20
    for index, tree in zip(model.selected_indices_, model.trees):
        X_oob, y_oob = validation_sets[index]
        expected_accuracy = sklearn_accuracy_score(y_oob, tree.predict(X_oob))
        assert model.oob_scores_[index] == expected_accuracy


def test_forest_predictions_match_sklearn_on_held_out_rows():
    """The third feature changes at test time. The first two determine the outcome."""
    X_train = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]] * 12
    X_test = [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]]
    expected = ["saved", "saved", "goal", "wide"]
    y_train = expected * 12
    model = MyRandomForestClassifier(N=31, M=9, F=2, random_state=9)
    reference = SklearnRandomForestClassifier(
        n_estimators=31, criterion="entropy", max_features=2, random_state=9
    )

    model.fit(X_train, y_train)
    reference.fit(X_train, y_train)

    assert model.classes_ == reference.classes_.tolist()
    assert model.predict(X_test) == expected
    assert reference.predict(X_test).tolist() == expected


def test_forest_majority_vote_and_tie():
    """Two yes votes win, and a tied vote goes to the first class."""
    model = MyRandomForestClassifier(N=3, M=3, F=1, random_state=3)
    model.fit([[0], [1]], ["yes", "no"])

    # Use three one-leaf trees so the votes are known in advance.
    model.trees = []
    for label in ["yes", "yes", "no"]:
        tree = MyDecisionTreeClassifier()
        tree.fit([[0]], [label])
        model.trees.append(tree)

    assert model.classes_ == ["no", "yes"]
    assert model.predict_proba([[0]]) == [[1 / 3, 2 / 3]]
    assert model.predict([[0]]) == ["yes"]

    model.trees.pop(0)
    assert model.predict([[0]]) == ["no"]
    assert model.predict([]) == []


def test_multiclass_vote_fractions_match_sklearn_encoding():
    """Average each tree's encoded votes to find the expected class fractions."""
    y = ["wide", "saved", "goal"] * 4
    model = MyRandomForestClassifier(N=45, M=45, F=1, random_state=3)
    model.fit([[0]] * len(y), y)

    X_test = [[0]]
    encoder = LabelBinarizer().fit(y)
    votes = [encoder.transform(tree.predict(X_test)) for tree in model.trees]
    expected = np.mean(votes, axis=0)

    assert model.classes_ == encoder.classes_.tolist()
    np.testing.assert_allclose(model.predict_proba(X_test), expected)
    assert model.predict(X_test) == encoder.inverse_transform(expected).tolist()


def test_forest_fit_is_reproducible():
    """Fitting with the same seed keeps the same seven interview trees."""
    first = MyRandomForestClassifier(N=20, M=7, F=2, random_state=7)
    second = MyRandomForestClassifier(N=20, M=7, F=2, random_state=7)

    first.fit(INTERVIEW_X, INTERVIEW_Y)
    second.fit(INTERVIEW_X, INTERVIEW_Y)

    assert len(first.oob_scores_) == 20
    assert len(first.trees) == 7
    assert first.selected_indices_ == second.selected_indices_
    assert [tree.tree for tree in first.trees] == [tree.tree for tree in second.trees]
    predictions = first.predict(INTERVIEW_X)
    assert predictions == second.predict(INTERVIEW_X)
    assert sklearn_accuracy_score(INTERVIEW_Y, predictions) > 0.65


def test_forest_refit_replaces_previous_labels():
    """A single new row replaces the old classes and leaves no OOB rows."""
    model = MyRandomForestClassifier(N=20, M=7, F=2, random_state=7)
    model.fit(INTERVIEW_X, INTERVIEW_Y)

    model.fit([[0, 0]], ["new"])

    assert model.classes_ == ["new"]
    assert model.oob_scores_ == [None] * 20
    assert model.selected_indices_ == list(range(7))
    assert model.predict([[0, 0]]) == ["new"]


@pytest.mark.parametrize("N, M, F", [(0, 1, 1), (2, 3, 1), (2, 0, 1), (2, 1, 0), (2, 1, 1.5)])
def test_forest_rejects_invalid_parameters(N, M, F):
    with pytest.raises(ValueError):
        MyRandomForestClassifier(N=N, M=M, F=F)


def test_forest_rejects_invalid_training_data():
    model = MyRandomForestClassifier(N=3, M=2, F=2, random_state=42)

    with pytest.raises(ValueError, match="nonempty"):
        model.fit([], [])
    with pytest.raises(ValueError, match="parallel"):
        model.fit([[0, 1]], [])
    with pytest.raises(ValueError, match="at least F"):
        model.fit([[0]], [1])
    with pytest.raises(ValueError, match="equal width"):
        model.fit([[0, 1], [1]], [0, 1])


def test_forest_rejects_invalid_prediction_data():
    model = MyRandomForestClassifier(N=3, M=2, F=2, random_state=42)

    with pytest.raises(ValueError, match="fit"):
        model.predict([[0, 0]])

    model.fit([[0, 0], [1, 1]], [0, 1])

    with pytest.raises(ValueError, match="features"):
        model.predict([[0]])
