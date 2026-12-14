"""
Programmer: Tom White
Course: CPSC 322 PA #6
Date: 12-8-2026
"""

import math
from collections import Counter
from numbers import Integral, Real
from statistics import mean

import numpy as np
from tabulate import tabulate

from mysklearn import myutils


def train_test_split(X, y, test_size=0.33, random_state=None, shuffle=True):
    """Split dataset into train and test sets based on a test set size.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X)
            The shape of y is n_samples
        test_size(float or int): float for proportion of dataset to be in test set (e.g. 0.33 for a 2:1 split)
            or int for absolute number of instances to be in test set (e.g. 5 for 5 instances in test set)
        random_state(int): integer used for seeding a random number generator for reproducible results
            Seeds a local NumPy random number generator.
        shuffle(bool): whether or not to randomize the order of the instances before splitting
            Shuffle the rows in X and y before splitting and be sure to maintain the parallel order of X and y!!

    Returns:
        X_train(list of list of obj): The list of training samples
        X_test(list of list of obj): The list of testing samples
        y_train(list of obj): The list of target y values for training (parallel to X_train)
        y_test(list of obj): The list of target y values for testing (parallel to X_test)

    Note:
        Loosely based on sklearn's train_test_split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
    """
    n_rows = len(X)
    if n_rows != len(y):
        raise ValueError("X and y must have the same number of rows.")
    if isinstance(test_size, Integral):
        n_test = test_size
    elif isinstance(test_size, Real) and 0 < test_size < 1:
        n_test = math.ceil(n_rows * test_size)
    else:
        raise ValueError("test_size must be an integer or a fraction between 0 and 1.")
    if not 0 < n_test < n_rows:
        raise ValueError("test_size must leave nonempty training and test sets.")

    if shuffle:
        indices = np.random.RandomState(random_state).permutation(n_rows).tolist()
        test_indices, train_indices = indices[:n_test], indices[n_test:]
    else:
        split_at = n_rows - n_test
        train_indices = range(split_at)
        test_indices = range(split_at, n_rows)

    return _select_split(X, y, train_indices, test_indices)


def _select_split(X, y, train_indices, test_indices):
    """Collect training and test rows and their parallel labels by index."""
    X_train = [X[index] for index in train_indices]
    X_test = [X[index] for index in test_indices]
    y_train = [y[index] for index in train_indices]
    y_test = [y[index] for index in test_indices]
    return X_train, X_test, y_train, y_test


def _fold_indices(n_rows, n_splits, random_state, shuffle):
    """Validate the fold count and return row indices in the requested order."""
    if not isinstance(n_splits, Integral) or not 2 <= n_splits <= n_rows:
        raise ValueError("n_splits must be between 2 and the number of rows.")
    if shuffle:
        return np.random.RandomState(random_state).permutation(n_rows).tolist()
    return list(range(n_rows))


def kfold_split(X, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into cross validation folds.

    Args:
        X(list of list of obj): The list of samples
            The shape of X is (n_samples, n_features)
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        The first n_samples % n_splits folds have size n_samples // n_splits + 1,
            other folds have size n_samples // n_splits, where n_samples is the number of samples
            (e.g. 11 samples and 4 splits, the sizes of the 4 folds are 3, 3, 3, 2 samples)
        Loosely based on sklearn's KFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
    """
    indices = _fold_indices(len(X), n_splits, random_state, shuffle)
    fold_size, extra_rows = divmod(len(X), n_splits)
    folds = []
    start = 0
    for fold_number in range(n_splits):
        end = start + fold_size + (fold_number < extra_rows)
        folds.append((indices[:start] + indices[end:], indices[start:end]))
        start = end
    return folds


def stratified_kfold_split(X, y, n_splits=5, random_state=None, shuffle=False):
    """Split dataset into stratified cross validation folds.

    Args:
        X(list of list of obj): The list of instances (samples).
            The shape of X is (n_samples, n_features)
        y(list of obj): The target y values (parallel to X).
            The shape of y is n_samples
        n_splits(int): Number of folds.
        random_state(int): integer used for seeding a random number generator for reproducible results
        shuffle(bool): whether or not to randomize the order of the instances before creating folds

    Returns:
        folds(list of 2-item tuples): The list of folds where each fold is defined as a 2-item tuple
            The first item in the tuple is the list of training set indices for the fold
            The second item in the tuple is the list of testing set indices for the fold

    Notes:
        Loosely based on sklearn's StratifiedKFold split():
            https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html#sklearn.model_selection.StratifiedKFold
    """
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    indices = _fold_indices(len(X), n_splits, random_state, shuffle)
    by_label = {}
    for index in indices:
        by_label.setdefault(y[index], []).append(index)

    test_folds = [[] for _ in range(n_splits)]
    fold_number = 0
    for label_indices in by_label.values():
        # continue the cycle between classes to balance overall fold sizes too
        for index in label_indices:
            test_folds[fold_number].append(index)
            fold_number = (fold_number + 1) % n_splits

    folds = []
    for test_indices in test_folds:
        test_set = set(test_indices)
        train_indices = [index for index in indices if index not in test_set]
        folds.append((train_indices, test_indices))
    return folds


def bootstrap_sample(X, y=None, n_samples=None, random_state=None):
    """Split dataset into bootstrapped training set and out of bag test set.

    Args:
        X(list of list of obj): The list of samples
        y(list of obj): The target y values (parallel to X)
            Default is None (in this case, the calling code only wants to sample X)
        n_samples(int): Number of samples to generate. If left to None (default) this is automatically
            set to the first dimension of X.
        random_state(int): integer used for seeding a random number generator for reproducible results

    Returns:
        X_sample(list of list of obj): The list of samples
        X_out_of_bag(list of list of obj): The list of "out of bag" samples (e.g. left-over samples)
        y_sample(list of obj): The list of target y values sampled (parallel to X_sample)
            None if y is None
        y_out_of_bag(list of obj): The list of target y values "out of bag" (parallel to X_out_of_bag)
            None if y is None
    Notes:
        Loosely based on sklearn's resample():
            https://scikit-learn.org/stable/modules/generated/sklearn.utils.resample.html
        Sample indexes of X with replacement, then build X_sample and X_out_of_bag
            as lists of instances using sampled indexes (use same indexes to build
            y_sample and y_out_of_bag)
    """
    n_rows = len(X)
    if y is not None and n_rows != len(y):
        raise ValueError("X and y must have the same number of rows.")
    if n_samples is None:
        n_samples = n_rows
    if not isinstance(n_samples, Integral) or n_samples < 0:
        raise ValueError("n_samples must be a nonnegative integer.")
    if n_samples > 0 and n_rows == 0:
        raise ValueError("Cannot draw samples from an empty dataset.")

    rng = np.random.RandomState(random_state)
    sample_indices = rng.choice(n_rows, size=n_samples, replace=True).tolist()
    sampled = set(sample_indices)
    out_of_bag_indices = [index for index in range(n_rows) if index not in sampled]

    if y is None:
        X_sample = [X[index] for index in sample_indices]
        X_out_of_bag = [X[index] for index in out_of_bag_indices]
        return X_sample, X_out_of_bag, None, None

    return _select_split(X, y, sample_indices, out_of_bag_indices)


def confusion_matrix(y_true, y_pred, labels):
    """Compute confusion matrix to evaluate the accuracy of a classification.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        labels(list of str): The list of all possible target y labels used to index the matrix

    Returns:
        matrix(list of list of int): Confusion matrix whose i-th row and j-th column entry
            indicates the number of samples with true label being i-th class
            and predicted label being j-th class. Pairs involving labels outside
            the given list are omitted.

    Notes:
        Loosely based on sklearn's confusion_matrix():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have the same length.")
    label_indices = {label: index for index, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for actual, prediction in zip(y_true, y_pred):
        if actual in label_indices and prediction in label_indices:
            matrix[label_indices[actual]][label_indices[prediction]] += 1
    return matrix


def accuracy_score(y_true, y_pred, normalize=True):
    """Compute the classification prediction accuracy score.

    Args:
        y_true(list of obj): The ground_truth target y values
            The shape of y is n_samples
        y_pred(list of obj): The predicted target y values (parallel to y_true)
            The shape of y is n_samples
        normalize(bool): If False, return the number of correctly classified samples.
            Otherwise, return the fraction of correctly classified samples.

    Returns:
        score(float): If normalize == True, return the fraction of correctly classified samples (float),
            else returns the number of correctly classified samples (int).

    Notes:
        Loosely based on sklearn's accuracy_score():
            https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
    """
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have the same length.")
    correct = sum(1 for actual, prediction in zip(y_true, y_pred) if actual == prediction)
    if not normalize:
        return correct
    if len(y_true) == 0:
        raise ValueError("Normalized accuracy requires at least one prediction.")
    return correct / len(y_true)


def random_subsample(X, y, n_repeats=10, test_size=1 / 3, random_state=None):
    """Yield (X_train, X_test, y_train, y_test) for independent random splits.

    Args:
        X (list): Samples to split.
        y (list): Labels parallel to X.
        n_repeats (int): Number of splits to draw.
        test_size (int or float): Test count or proportion passed to train_test_split.
        random_state (int or None): Seed for the sequence of splits.
    """
    rng = np.random.RandomState(random_state)
    for _ in range(n_repeats):
        yield train_test_split(X, y, test_size, random_state=rng.randint(2**31 - 1))


def bootstrap_method(X, y, n_repeats=10, random_state=None):
    """Yield (X_train, X_test, y_train, y_test) for independent bootstrap draws.

    Args:
        X (list): Training population and source of out-of-bag test rows.
        y (list): Labels parallel to X.
        n_repeats (int): Number of draws, each the size of the dataset.
        random_state (int or None): Seed for the sequence of draws.
    """
    rng = np.random.RandomState(random_state)
    for _ in range(n_repeats):
        yield bootstrap_sample(X, y, random_state=rng.randint(2**31 - 1))


def _predict_split(classifiers, split, scale):
    """Fit fresh classifiers on one split and return their test predictions."""
    X_train, X_test, y_train, _ = split
    if scale:
        minima, maxima = myutils.fit_min_max(X_train)
        X_train = myutils.min_max_transform(X_train, minima, maxima)
        X_test = myutils.min_max_transform(X_test, minima, maxima)

    predictions = {}
    for name, make_classifier in classifiers.items():
        classifier = make_classifier()
        classifier.fit(X_train, y_train)
        predictions[name] = classifier.predict(X_test)
    return predictions


def mean_split_accuracies(classifiers, splits, *, scale=False):
    """Return the mean of each classifier's test accuracies across splits.

    Args:
        classifiers (dict): Display names mapped to no-argument classifier factories.
        splits (iterable): Tuples of X_train, X_test, y_train, and y_test.
        scale (bool): Apply min-max scaling using each training set's bounds.

    Returns:
        dict: Classifier display names mapped to mean test accuracies.
    """
    scores = {name: [] for name in classifiers}
    for split in splits:
        y_test = split[3]
        for name, predictions in _predict_split(classifiers, split, scale).items():
            scores[name].append(accuracy_score(y_test, predictions))
    return {name: mean(accuracies) for name, accuracies in scores.items()}


def cross_val_predict(X, y, classifiers, folds, *, scale=False):
    """Return one out-of-fold prediction per row, in the original row order.

    Args:
        X (list): Samples to evaluate.
        y (list): Labels parallel to X.
        classifiers (dict): Display names mapped to no-argument classifier factories.
        folds (list): Training and test index pairs from a k-fold splitter.
        scale (bool): Apply min-max scaling using each training fold's bounds.

    Returns:
        dict: Classifier display names mapped to predictions parallel to y.
    """
    predictions = {name: [None] * len(y) for name in classifiers}
    for train_indices, test_indices in folds:
        split = _select_split(X, y, train_indices, test_indices)
        for name, fold_predictions in _predict_split(classifiers, split, scale).items():
            for index, prediction in zip(test_indices, fold_predictions):
                predictions[name][index] = prediction
    return predictions


def _label_counts(y_true, y_pred):
    """Count actual, predicted, and correctly predicted occurrences of each label."""
    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have the same length.")
    correct = Counter(actual for actual, predicted in zip(y_true, y_pred)
                      if actual == predicted)
    return Counter(y_true), Counter(y_pred), correct


def _divide(numerator, denominator):
    """Divide two counts, reporting 0.0 for an empty denominator."""
    return numerator / denominator if denominator else 0.0


def _scores(true_positives, actual_count, predicted_count):
    """Return the precision, recall, F1, and support for the given counts."""
    return {
        "precision": _divide(true_positives, predicted_count),
        "recall": _divide(true_positives, actual_count),
        "f1-score": _divide(2 * true_positives, actual_count + predicted_count),
        "support": actual_count,
    }


def _binary_scores(y_true, y_pred, labels, pos_label):
    """Evaluate one positive label, defaulting to the first available label."""
    actual, predicted, correct = _label_counts(y_true, y_pred)
    if pos_label is None:
        candidates = actual if labels is None else labels
        pos_label = next(iter(candidates), None)
    return _scores(correct[pos_label], actual[pos_label], predicted[pos_label])


def binary_precision_score(y_true, y_pred, labels=None, pos_label=None):
    """Return the fraction of predicted positives that were correct.

    Args:
        y_true (list): Actual labels in row order.
        y_pred (list): Predictions parallel to y_true.
        labels (list or None): Label order. Defaults to order of appearance in y_true.
        pos_label (object): Positive label. Defaults to the first label.

    Returns:
        float: Precision, or 0.0 when there are no predicted positives.
    """
    return _binary_scores(y_true, y_pred, labels, pos_label)["precision"]


def binary_recall_score(y_true, y_pred, labels=None, pos_label=None):
    """Return the fraction of actual positives that were found.

    Args:
        y_true (list): Actual labels in row order.
        y_pred (list): Predictions parallel to y_true.
        labels (list or None): Label order. Defaults to order of appearance in y_true.
        pos_label (object): Positive label. Defaults to the first label.

    Returns:
        float: Recall, or 0.0 when there are no actual positives.
    """
    return _binary_scores(y_true, y_pred, labels, pos_label)["recall"]


def binary_f1_score(y_true, y_pred, labels=None, pos_label=None):
    """Return the harmonic mean of precision and recall for the positive class.

    Args:
        y_true (list): Actual labels in row order.
        y_pred (list): Predictions parallel to y_true.
        labels (list or None): Label order. Defaults to order of appearance in y_true.
        pos_label (object): Positive label. Defaults to the first label.

    Returns:
        float: F1, or 0.0 when both precision and recall are zero.
    """
    return _binary_scores(y_true, y_pred, labels, pos_label)["f1-score"]


def classification_report(y_true, y_pred, labels=None, output_dict=False):
    """Summarize class scores and averages as a table or dictionary.

    Args:
        y_true (list): Actual labels in row order.
        y_pred (list): Predictions parallel to y_true.
        labels (list or None): Labels to include in order. Defaults to the
            distinct actual labels in order of appearance.
        output_dict (bool): Return the dictionary of unrounded values when true.

    Returns:
        str or dict: Per-label precision, recall, F1, and support, plus macro
            and weighted averages. A full report includes accuracy, and a
            report limited to a subset of labels includes a micro average.

    Notes:
        Based on the structure of sklearn's classification_report():
        https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
    """
    actual, predicted, correct = _label_counts(y_true, y_pred)
    labels = list(actual) if labels is None else list(dict.fromkeys(labels))
    class_scores = [_scores(correct[label], actual[label], predicted[label])
                    for label in labels]
    report = {str(label): scores for label, scores in zip(labels, class_scores)}
    support = sum(actual[label] for label in labels)

    if set(actual).union(predicted).issubset(labels):
        report["accuracy"] = _divide(sum(correct.values()), len(y_true))
    else:
        report["micro avg"] = _scores(sum(correct[label] for label in labels),
                                      support, sum(predicted[label] for label in labels))

    macro = {"support": support}
    weighted = {"support": support}
    for metric in ("precision", "recall", "f1-score"):
        macro[metric] = _divide(sum(scores[metric] for scores in class_scores), len(labels))
        weighted[metric] = _divide(
            sum(scores[metric] * scores["support"] for scores in class_scores), support
        )
    report["macro avg"] = macro
    report["weighted avg"] = weighted

    if output_dict:
        return report

    rows = []
    for name, scores in report.items():
        if name == "accuracy":
            rows.append([name, None, None, scores, support])
        else:
            rows.append([name, scores["precision"], scores["recall"],
                         scores["f1-score"], scores["support"]])
    headers = ["Label", "Precision", "Recall", "F1-score", "Support"]
    return tabulate(rows, headers=headers, floatfmt=".3f")


