"""Reproducible preprocessing and evaluation for the 2v2 shot study."""

from itertools import product

import numpy as np
import pandas as pd

from mysklearn import myevaluation, myutils
from mysklearn.myclassifiers import (
    MyDecisionTreeClassifier,
    MyDummyClassifier,
    MyKNeighborsClassifier,
    MyRandomForestClassifier,
)


SEEDS = (17, 31, 53, 71, 101)
CONTACT = ("goal_distance_uu", "goal_angle_rad", "contact_z_uu", "ball_speed_after_recorded")
BUILDUP = CONTACT + ("previous_touch", "previous_touch_gap_s", "ball_speed_before_recorded")
SCORE = BUILDUP + ("score_diff_before",)
BOOST_COLUMNS = ["shooter_boost", "shooter_boosting"]
FEATURES = {
    "Contact": CONTACT,
    "Buildup": BUILDUP,
    "Score": SCORE,
    "Coordinates": SCORE + ("contact_x_uu", "contact_y_uu"),
    "Boost": SCORE + tuple(BOOST_COLUMNS),
}
TREE_SETTINGS = tuple(product(("Contact", "Buildup", "Score", "Coordinates"), (3, 5, 8)))
# Hold two parameters constant on several rows to examine each parameter's effect.
FOREST_SETTINGS = (
    (20, 7, 2), (60, 7, 2), (160, 7, 2), (60, 21, 2), (160, 41, 2),
    (60, 21, 1), (60, 21, 3), (60, 21, 4), (160, 41, 4),
)
NEIGHBORS = (11, 31, 61)
METRICS = ["accuracy", "goal_precision", "goal_recall", "goal_f1", "balanced_accuracy"]
COUNTS = ["tn", "fp", "fn", "tp"]


def split_shots(shots, seed, grouped):
    """Return positional train and ~one-third test indices, stratified by goal."""
    labels = shots["goal"].tolist()
    if not grouped:
        return myevaluation.stratified_kfold_split(
            list(range(len(shots))), labels, n_splits=3, random_state=seed, shuffle=True
        )[0]

    # Pick the seeded match draw closest to one third of each class. This uses
    # only match IDs and labels for split balance, before any model fitting.
    counts = pd.crosstab(shots["match_id"], shots["goal"]).reindex(columns=[0, 1], fill_value=0)
    sizes = counts.to_numpy()
    rng = np.random.default_rng(seed)
    draws = [rng.choice(len(counts), round(len(counts) / 3), replace=False) for _ in range(128)]
    class_totals = sizes.sum(axis=0)
    target = class_totals / 3
    scale = np.maximum(class_totals, 1)
    closest = min(draws, key=lambda ids: np.abs((sizes[ids].sum(axis=0) - target) / scale).sum())
    test = shots["match_id"].isin(counts.index[closest]).to_numpy()
    return np.flatnonzero(~test).tolist(), np.flatnonzero(test).tolist()


def encode_shots(train, other, features, bins=None):
    """Fit transformations on train and return parallel model-ready row lists.

    Binned trees receive equal-frequency numeric categories. For kNN, scale
    numeric inputs to the training range and one-hot encode categorical ones.
    Missing touch gaps get a separate bin or a numeric missingness indicator.
    """
    left, right = [], []
    probabilities = np.arange(1, bins) / bins if bins is not None else None
    for feature in features:
        train_values, other_values = train[feature], other[feature]
        if feature in {"previous_touch", "shooter_boosting"}:
            if bins is not None:
                left.append(train_values.to_numpy())
                right.append(other_values.to_numpy())
            else:
                # Divide by sqrt(2) so a category change has distance at most one.
                for category in sorted(train_values.unique()):
                    left.append((train_values == category).to_numpy(dtype=float) / np.sqrt(2))
                    right.append((other_values == category).to_numpy(dtype=float) / np.sqrt(2))
            continue

        values = train_values.dropna()
        x, z = train_values.to_numpy(dtype=float), other_values.to_numpy(dtype=float)
        if bins is not None:
            boundaries = np.unique(values.quantile(probabilities))
            boundaries = boundaries[(boundaries > values.min()) & (boundaries < values.max())]
            left.append(np.where(np.isnan(x), -1, np.searchsorted(boundaries, x)))
            right.append(np.where(np.isnan(z), -1, np.searchsorted(boundaries, z)))
        else:
            low, high = values.min(), values.max()
            span = high - low if high > low else 1
            median = values.median()
            left.append(np.clip((np.where(np.isnan(x), median, x) - low) / span, 0, 1))
            right.append(np.clip((np.where(np.isnan(z), median, z) - low) / span, 0, 1))
            if feature == "previous_touch_gap_s":
                left.append(np.isnan(x))
                right.append(np.isnan(z))
    if bins is None:
        return np.column_stack(left).tolist(), np.column_stack(right).tolist()
    return [list(row) for row in zip(*left)], [list(row) for row in zip(*right)]


def score_predictions(actual, predicted):
    """Score predictions with class 1 (goal) as the positive class."""
    (tn, fp), (fn, tp) = myevaluation.confusion_matrix(actual, predicted, labels=[0, 1])
    recall = myevaluation.binary_recall_score(actual, predicted, labels=[0, 1], pos_label=1)
    return {
        "accuracy": myevaluation.accuracy_score(actual, predicted),
        "goal_precision": myevaluation.binary_precision_score(
            actual, predicted, labels=[0, 1], pos_label=1
        ),
        "goal_recall": recall,
        "goal_f1": myevaluation.binary_f1_score(actual, predicted, labels=[0, 1], pos_label=1),
        "balanced_accuracy": (recall + (tn / (tn + fp) if tn + fp else 0)) / 2,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def fit_and_score(model, X_train, X_other, y_train, y_other):
    """Fit on the supplied training portion and score on its companion split."""
    model.fit(X_train, y_train)
    return score_predictions(y_other, model.predict(X_other))


def _best(rows):
    """Prefer goal F1, then accuracy, then the declared order of candidates."""
    return max(rows, key=lambda row: (row["goal_f1"], row["accuracy"]))


def tune_models(train, validation, seed, protocol):
    """Select model settings using a single inner split of the outer remainder."""
    y_train, y_val = train.goal.tolist(), validation.goal.tolist()
    screen = []
    for features, bins in TREE_SETTINGS:
        X_train, X_val = encode_shots(train, validation, FEATURES[features], bins)
        scores = fit_and_score(MyDecisionTreeClassifier(), X_train, X_val, y_train, y_val)
        screen.append(dict(features=features, bins=bins, **scores))
    best_tree = _best(screen)

    # Use the same training-selected representation for the forest and normal tree.
    X_train, X_val = encode_shots(
        train, validation, FEATURES[best_tree["features"]], best_tree["bins"]
    )
    forest = []
    for N, M, F in FOREST_SETTINGS:
        model = MyRandomForestClassifier(N=N, M=M, F=F, random_state=seed)
        scores = fit_and_score(model, X_train, X_val, y_train, y_val)
        forest.append(dict(N=N, M=M, F=F, features=best_tree["features"],
                           bins=best_tree["bins"], **scores))

    X_train, X_val = encode_shots(train, validation, FEATURES[best_tree["features"]])
    knn = MyKNeighborsClassifier(n_neighbors=max(NEIGHBORS))
    knn.fit(X_train, y_train)
    _, neighbor_indices = knn.kneighbors(X_val)
    neighbors = []
    for k in NEIGHBORS:
        prediction = [myutils.most_frequent([y_train[index] for index in row[:k]])
                      for row in neighbor_indices]
        neighbors.append(dict(k=k, **score_predictions(y_val, prediction)))

    for rows in (screen, forest, neighbors):
        for row in rows:
            row.update(seed=seed, protocol=protocol)
    return best_tree, _best(forest), _best(neighbors), screen, forest, neighbors


def _compare_models(train, test, seed, protocol, settings):
    """Refit each chosen model on all remainder rows, then score the outer test."""
    tree, forest, knn = settings
    features, bins = tree["features"], tree["bins"]
    y_train, y_test = train.goal.tolist(), test.goal.tolist()
    X_train, X_test = encode_shots(train, test, FEATURES[features], bins)
    forest_model = MyRandomForestClassifier(
        N=forest["N"], M=forest["M"], F=forest["F"], random_state=seed
    )
    forest_model.fit(X_train, y_train)
    probabilities = [row[1] for row in forest_model.predict_proba(X_test)]
    models = [
        ("Random forest", score_predictions(
            y_test, [int(probability > 0.5) for probability in probabilities]
        )),
        ("Decision tree", fit_and_score(MyDecisionTreeClassifier(), X_train, X_test, y_train, y_test)),
        ("Majority baseline", fit_and_score(MyDummyClassifier(), X_train, X_test, y_train, y_test)),
    ]
    numeric_train, numeric_test = encode_shots(train, test, FEATURES[features])
    scores = fit_and_score(
        MyKNeighborsClassifier(knn["k"]), numeric_train, numeric_test, y_train, y_test
    )
    models.append(("kNN", scores))
    metrics = [
        dict(seed=seed, protocol=protocol, classifier=name, n_test=len(test),
             matches_test=test.match_id.nunique(), shared_matches=len(
                 set(train.match_id).intersection(test.match_id)
             ), features=features, bins=bins, N=forest["N"], M=forest["M"],
             F=forest["F"], k=knn["k"], **scores)
        for name, scores in models
    ]
    prediction = test[["match_id", "goal"]].assign(
        seed=seed, protocol=protocol, goal_vote=probabilities, training_goal_rate=np.mean(y_train)
    )
    return metrics, prediction.rename_axis("shot_row").reset_index()


def _compare_boost(train, test, seed, forest):
    """Compare paired feature sets on the same boost-observed match split."""
    train = train.dropna(subset=BOOST_COLUMNS)
    test = test.dropna(subset=BOOST_COLUMNS)
    y_train, y_test = train.goal.tolist(), test.goal.tolist()
    rows = []
    for features in ("Score", "Boost"):
        X_train, X_test = encode_shots(train, test, FEATURES[features], forest["bins"])
        model = MyRandomForestClassifier(
            N=forest["N"], M=forest["M"], F=forest["F"], random_state=seed
        )
        scores = fit_and_score(model, X_train, X_test, y_train, y_test)
        rows.append(dict(seed=seed, features=features, n_train=len(train), n_test=len(test),
                         matches_test=test.match_id.nunique(), **scores))
    return rows


def run_experiments(shots, progress=print):
    """Run five nested trials for each protocol and return exportable tables."""
    outer, feature_trials, forest_trials, knn_trials, predictions, boost = [], [], [], [], [], []
    for protocol, grouped in (("Stratified shots", False), ("Whole matches", True)):
        for seed in SEEDS:
            progress(f"{protocol}, seed {seed}")
            remainder, test_ids = split_shots(shots, seed, grouped)
            train, test = shots.iloc[remainder], shots.iloc[test_ids]
            inner_train, inner_val = split_shots(train, seed + 1000, grouped)
            tree, forest, knn, feature_rows, forest_rows, knn_rows = tune_models(
                train.iloc[inner_train], train.iloc[inner_val], seed, protocol
            )
            outer_rows, prediction = _compare_models(
                train, test, seed, protocol, (tree, forest, knn)
            )
            outer.extend(outer_rows)
            feature_trials.extend(feature_rows)
            forest_trials.extend(forest_rows)
            knn_trials.extend(knn_rows)
            predictions.append(prediction)
            if grouped:
                boost.extend(_compare_boost(train, test, seed, forest))
    return {
        "holdout_metrics": pd.DataFrame(outer),
        "feature_trials": pd.DataFrame(feature_trials),
        "forest_trials": pd.DataFrame(forest_trials),
        "knn_trials": pd.DataFrame(knn_trials),
        "forest_predictions": pd.concat(predictions, ignore_index=True),
        "boost_trials": pd.DataFrame(boost),
    }


def summarize_trials(rows, keys):
    """Summarize per-trial rates and add pooled confusion counts."""
    summary = rows.groupby(keys, sort=False).agg(
        **{metric: (metric, "mean") for metric in METRICS},
        accuracy_sd=("accuracy", "std"),
        goal_f1_sd=("goal_f1", "std"),
        **{count: (count, "sum") for count in COUNTS},
    )
    return summary.reset_index()


def calibration_table(predictions):
    """Group held-out vote fractions in fifths and compute the Brier score."""
    vote_bands = pd.cut(predictions["goal_vote"], np.linspace(0, 1, 6), include_lowest=True)
    bands = predictions.groupby(vote_bands, observed=True).agg(
        count=("goal", "size"), mean_vote=("goal_vote", "mean"), scoring_rate=("goal", "mean")
    )
    forest_loss = np.mean((predictions["goal"] - predictions["goal_vote"]) ** 2)
    baseline_loss = np.mean((predictions["goal"] - predictions["training_goal_rate"]) ** 2)
    return bands, forest_loss, baseline_loss
