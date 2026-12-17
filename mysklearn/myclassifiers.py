"""
Programmer: Tom White
Course: CPSC 322, PA #6
Date: 2026-12-8
"""
from collections import Counter
from itertools import count
import json
import math
from numbers import Integral
from pathlib import Path
from random import Random
import subprocess

import numpy as np

from mysklearn import myevaluation, myutils
from mysklearn.mysimplelinearregressor import MySimpleLinearRegressor


class MySimpleLinearRegressionClassifier:
    """Represents a simple linear regression classifier that discretizes
        predictions from a simple linear regressor (see MySimpleLinearRegressor).

    Attributes:
        discretizer(function): a function that discretizes a numeric value into
            a string label. The function's signature is func(obj) -> obj
        regressor(MySimpleLinearRegressor): the underlying regression model that
            fits a line to x and y data

    Notes:
        Terminology: instance = sample = row and attribute = feature = column
    """

    def __init__(self, discretizer, regressor=None):
        """Initializer for MySimpleLinearClassifier.

        Args:
            discretizer(function): a function that discretizes a numeric value into
                a string label. The function's signature is func(obj) -> obj
            regressor(MySimpleLinearRegressor): the underlying regression model that
                fits a line to x and y data (None if to be created in fit())
        """
        self.discretizer = discretizer
        self.regressor = regressor

    def fit(self, X_train, y_train):
        """Fits a simple linear regression line to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples
        """
        if self.regressor is None:
            self.regressor = MySimpleLinearRegressor()
        self.regressor.fit(X_train, y_train)

    def predict(self, X_test):
        """Makes predictions for test samples in X_test by applying discretizer
            to the numeric predictions from regressor.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        if self.regressor is None:
            raise ValueError("Call fit() before predict().")
        numeric_predictions = self.regressor.predict(X_test)
        predictions = []
        for value in numeric_predictions:
            predictions.append(self.discretizer(value))
        return predictions

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        if not X_train or len(X_train) != len(y_train):
            raise ValueError("Training features and labels must be nonempty and parallel.")
        if not isinstance(self.n_neighbors, int) or not 1 <= self.n_neighbors <= len(X_train):
            raise ValueError("n_neighbors must be between 1 and the training set size.")
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closest neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """
        if self.X_train is None:
            raise ValueError("Call fit() before kneighbors()")
        if not 1 <= self.n_neighbors <= len(self.X_train):
            raise ValueError("n_neighbors exceeds the available training instances")
        distances, neighbor_indices = [], []
        for instance in X_test:
            candidates = []
            for index in range(len(self.X_train)):
                distance = myutils.euclidean_distance(instance, self.X_train[index])
                candidates.append((distance, index))

            # Tuples sort by distance first, then by index if distances tie.
            candidates.sort()
            nearest_distances = []
            nearest_indices = []
            for i in range(self.n_neighbors):
                distance, index = candidates[i]
                nearest_distances.append(distance)
                nearest_indices.append(index)
            distances.append(nearest_distances)
            neighbor_indices.append(nearest_indices)
        return distances, neighbor_indices

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        _, neighbor_indices = self.kneighbors(X_test)
        predictions = []
        for neighbors in neighbor_indices:
            labels = []
            for index in neighbors:
                labels.append(self.y_train[index])
            predictions.append(myutils.most_frequent(labels))
        return predictions

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        self.most_common_label = myutils.most_frequent(y_train)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        if self.most_common_label is None:
            raise ValueError("Call fit() before predict().")
        predictions = []
        for instance in X_test:
            predictions.append(self.most_common_label)
        return predictions


class MyNaiveBayesClassifier:
    """Predict categorical labels using unsmoothed Naive Bayes.

    Attributes:
        priors (dict): Class labels mapped to their training probabilities.
        conditionals (dict): Class labels mapped to lists of probability tables,
            one per feature. Each table maps feature values to probabilities.
        n_features (int): Number of categorical features in the fitted data.

    Notes:
        Uses the categorical frequency estimates in Bramer, Principles of
        Data Mining, section 3.2. Numeric feature values are categories too.
    """

    def __init__(self):
        """Initialize an unfitted classifier."""
        self.priors = None
        self.conditionals = None
        self.n_features = None

    def fit(self, X_train, y_train):
        """Learn the class priors and probabilities for each category.

        Args:
            X_train (list of list): Nonempty rows of categorical values.
            y_train (list): Class labels parallel to X_train.
        """
        if len(X_train) == 0 or len(X_train) != len(y_train):
            raise ValueError("Training features and labels must be nonempty and parallel.")

        n_features = len(X_train[0])
        class_counts = Counter(y_train)
        feature_values = [dict() for _ in range(n_features)]
        by_class = {label: [Counter() for _ in range(n_features)]
                    for label in class_counts}

        for row, label in zip(X_train, y_train):
            if len(row) != n_features:
                raise ValueError("Training rows must have the same number of features.")
            for column, value in enumerate(row):
                feature_values[column][value] = None
                by_class[label][column][value] += 1

        priors = {}
        conditionals = {}
        for label, count in class_counts.items():
            priors[label] = count / len(y_train)
            tables = []
            for column, values in enumerate(feature_values):
                tables.append({value: by_class[label][column][value] / count
                               for value in values})
            conditionals[label] = tables

        self.priors = priors
        self.conditionals = conditionals
        self.n_features = n_features

    def predict(self, X_test):
        """Return the most likely class for each row in X_test.

        Unseen values contribute zero probability. When every class scores
        zero, predict the most common training label. Ties use the first
        encountered training label.

        Args:
            X_test (list of list): Rows with the fitted feature order.

        Returns:
            list: Predicted class labels in test row order.
        """
        if self.priors is None:
            raise ValueError("Call fit() before predict().")

        predictions = []
        default_label = max(self.priors, key=self.priors.get)
        for row in X_test:
            if len(row) != self.n_features:
                raise ValueError("Test rows must have the same features as the training rows.")
            best_label = default_label
            best_score = -math.inf
            for label, prior in self.priors.items():
                # Summing logs preserves the ranking even when products underflow.
                score = math.log(prior)
                for value, table in zip(row, self.conditionals[label]):
                    probability = table.get(value, 0.0)
                    if probability == 0.0:
                        score = -math.inf
                        break
                    score += math.log(probability)
                if score > best_score:
                    best_label = label
                    best_score = score
            predictions.append(best_label)
        return predictions


# Decision tree implementation reused from Tom White's PA7.

def _partition_rows(rows, column):
    """Group training rows by the value in the given feature column."""
    partitions = {}
    for row in rows:
        partitions.setdefault(row[column], []).append(row)
    return partitions


def _entropy(rows):
    """Compute the Shannon entropy of the class labels in a nonempty partition."""
    label_counts = Counter(row[-1] for row in rows)
    probabilities = [frequency / len(rows) for frequency in label_counts.values()]
    return -math.fsum(probability * math.log2(probability) for probability in probabilities)


def _select_split(rows, columns):
    """Return the column and partitions with the lowest weighted entropy."""
    best_entropy = math.inf
    for column in columns:
        partitions = _partition_rows(rows, column)
        weighted_entropy = math.fsum(
            len(partition) / len(rows) * _entropy(partition)
            for partition in partitions.values()
        )
        if weighted_entropy < best_entropy:
            best_entropy = weighted_entropy
            best_column = column
            best_partitions = partitions
    return best_column, best_partitions


def _tdidt(rows, columns, domains, parent_size, majorities, path=(),
           max_features=None, rng=None):
    """Induce a subtree and record each internal node's majority label."""
    label_counts = Counter(row[-1] for row in rows)
    majority = min(label_counts, key=lambda label: (-label_counts[label], str(label)))
    leaf = ["Leaf", majority, label_counts[majority], parent_size]
    if len(label_counts) == 1 or not columns:
        return leaf

    candidates = columns
    if max_features is not None and max_features < len(columns):
        candidates = sorted(rng.sample(columns, max_features))
    column, partitions = _select_split(rows, candidates)
    # Follow the course's backtracking rule when the chosen split has an empty branch.
    if len(partitions) != len(domains[column]):
        return leaf

    majorities[path] = majority
    node = ["Attribute", f"att{column}"]
    remaining = [index for index in columns if index != column]
    for value in domains[column]:
        child = _tdidt(
            partitions[value], remaining, domains, len(rows), majorities,
            path + (value,), max_features, rng,
        )
        node.append(["Value", value, child])
    return node


def _attribute_name(attribute, names):
    """Translate an att index to a supplied name when available."""
    if names is None:
        return attribute
    return names[int(attribute[3:])]


def _rules(node, names, class_name, conditions):
    """Yield the printable rule for each leaf under node."""
    if node[0] == "Leaf":
        premise = " AND ".join(conditions) if conditions else "TRUE"
        yield f"IF {premise} THEN {class_name} = {node[1]}"
        return

    attribute = _attribute_name(node[1], names)
    for _, value, child in node[2:]:
        yield from _rules(child, names, class_name, conditions + [f"{attribute} == {value}"])


def _write_dot_nodes(node, names, node_ids, lines):
    """Add the subtree's nodes and labeled edges to a top-to-bottom DOT graph."""
    node_id = f"N{next(node_ids)}"
    if node[0] == "Leaf":
        label = json.dumps(str(node[1]), ensure_ascii=False)
        lines.append(f"    {node_id} [label={label} shape=ellipse fillcolor=Honeydew];")
    else:
        label = json.dumps(str(_attribute_name(node[1], names)), ensure_ascii=False)
        lines.append(f"    {node_id} [label={label} shape=box fillcolor=LightBlue];")
        for _, value, child in node[2:]:
            child_id = _write_dot_nodes(child, names, node_ids, lines)
            edge_label = json.dumps(str(value), ensure_ascii=False)
            lines.append(f"    {node_id} -- {child_id} [label={edge_label}];")
    return node_id


class MyDecisionTreeClassifier:
    """Learn categorical decision trees using entropy-based TDIDT.

    Attributes:
        X_train (list of list): The categorical training rows.
        y_train (list): The class labels parallel to X_train.
        tree (list): The fitted tree of Attribute, Value, and Leaf lists.

    Notes:
        A leaf stores the predicted label, how many of its rows have that
        label, and the number of rows in its parent partition. TDIDT follows
        the course's Decision Trees Implementation and Attribute Selection notes.
    """

    def __init__(self, *, max_features=None, random_state=None):
        """Initialize a tree, optionally drawing feature candidates at each split."""
        if max_features is not None and (
            not isinstance(max_features, Integral) or isinstance(max_features, bool)
            or max_features < 1
        ):
            raise ValueError("max_features must be a positive integer or None.")
        self.max_features = max_features
        self.random_state = int(random_state) if isinstance(random_state, Integral) else random_state
        self.X_train = None
        self.y_train = None
        self.tree = None
        self._majorities = {}

    def fit(self, X_train, y_train):
        """Build a nested list tree using the training features and class labels.

        Args:
            X_train (list of list): Nonempty rows of categorical values.
            y_train (list): Class labels parallel to X_train.

        Entropy ties keep the first feature in input order. Majority ties
        choose the alphabetically first class label.
        """
        if len(X_train) == 0 or len(X_train) != len(y_train):
            raise ValueError("Training features and labels must be nonempty and parallel.")
        n_features = len(X_train[0])
        if any(len(row) != n_features for row in X_train):
            raise ValueError("Training rows must have the same number of features.")

        columns = list(range(n_features))
        domains = [sorted({row[index] for row in X_train}, key=str) for index in columns]
        rows = [list(row) + [label] for row, label in zip(X_train, y_train)]
        majorities = {}
        rng = Random(self.random_state) if self.max_features is not None else None
        tree = _tdidt(rows, columns, domains, len(rows), majorities,
                      max_features=self.max_features, rng=rng)
        self.X_train = X_train
        self.y_train = y_train
        self.tree = tree
        self._majorities = majorities

    def predict(self, X_test):
        """Predict a class for each row, using local majority for an unseen value.

        Args:
            X_test (list of list): Rows in the same feature order as training.

        Returns:
            list: Class labels parallel to X_test.
        """
        if self.tree is None:
            raise ValueError("Call fit() before predict().")
        n_features = len(self.X_train[0])
        predictions = []
        for row in X_test:
            if len(row) != n_features:
                raise ValueError("Test rows must have the same features as the training rows.")
            predictions.append(self._predict_row(row, self.tree, ()))
        return predictions

    def _predict_row(self, row, node, path):
        """Follow the fitted branches for a single row."""
        if node[0] == "Leaf":
            return node[1]
        value = row[int(node[1][3:])]
        for _, branch_value, child in node[2:]:
            if value == branch_value:
                return self._predict_row(row, child, path + (branch_value,))
        return self._majorities[path]

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Print an IF/THEN rule for every leaf in the fitted tree.

        Args:
            attribute_names (list of str or None): Display names in input order.
                Defaults to att0, att1, and so on.
            class_name (str): Display name for the predicted class.
        """
        if self.tree is None:
            raise ValueError("Call fit() before printing decision rules.")
        for rule in _rules(self.tree, attribute_names, class_name, []):
            print(rule)

    def visualize_tree(self, dot_fname, pdf_fname, attribute_names=None):
        """Write a DOT file and render it as a PDF with Graphviz dot.

        Args:
            dot_fname (str or Path): Destination for the DOT source.
            pdf_fname (str or Path): Destination for the rendered tree.
            attribute_names (list of str or None): Display names in input order.

        Notes:
            Uses the Graphviz command from the course's Visualization and
            Pruning guide. Each attribute and leaf gets its own node ID.
        """
        if self.tree is None:
            raise ValueError("Call fit() before visualizing a tree.")
        lines = [
            "graph DecisionTree {",
            "    rankdir=TB;",
            "    node [style=filled fontname=Helvetica];",
            "    edge [fontname=Helvetica];",
        ]
        _write_dot_nodes(self.tree, attribute_names, count(), lines)
        lines.append("}")
        dot_path = Path(dot_fname)
        pdf_path = Path(pdf_fname)
        dot_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        dot_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(["dot", "-Tpdf", "-o", str(pdf_path), str(dot_path)], check=True)


class MyRandomForestClassifier:
    """Train and vote with PA7-style categorical decision trees."""

    def __init__(self, N=None, M=None, F=None, random_state=None):
        """Set the number of candidates, retained trees, and features per split."""
        self.N = 100 if N is None else N
        self.M = 10 if M is None else M
        self.F = 2 if F is None else F
        for value in (self.N, self.M, self.F):
            if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
                raise ValueError("N, M, and F must be positive integers.")
        if self.M > self.N:
            raise ValueError("M cannot exceed N.")
        self.random_state = 0 if random_state is None else int(random_state)
        self.trees = []
        self.classes_ = None
        self.accuracies = []
        self.oob_scores_ = []
        self.selected_indices_ = []

    def fit(self, X_train, Y_train):
        """Build N bootstrap trees and keep the M with the best out-of-bag scores."""
        if len(X_train) == 0 or len(X_train) != len(Y_train):
            raise ValueError("Training rows and labels must be nonempty and parallel.")
        width = len(X_train[0])
        if width == 0 or any(len(row) != width for row in X_train):
            raise ValueError("Training rows must have the same nonzero number of features.")

        rng = Random(self.random_state)
        candidates, scores = [], []
        for _ in range(self.N):
            X_sample, X_oob, y_sample, y_oob = myevaluation.bootstrap_sample(
                X_train, Y_train, random_state=rng.getrandbits(32)
            )
            tree = MyDecisionTreeClassifier(max_features=self.F, random_state=rng.getrandbits(32))
            tree.fit(X_sample, y_sample)
            score = myevaluation.accuracy_score(y_oob, tree.predict(X_oob)) if y_oob else None
            candidates.append(tree)
            scores.append(score)

        # A missing score ranks below a measured zero. Ties keep generation order.
        ranked = sorted(range(self.N), key=lambda i: -1 if scores[i] is None else scores[i],
                        reverse=True)
        self.selected_indices_ = ranked[:self.M]
        self.trees = [candidates[index] for index in self.selected_indices_]
        self.accuracies = [scores[index] for index in self.selected_indices_]
        self.oob_scores_ = scores
        self.classes_ = sorted(dict.fromkeys(Y_train), key=str)

    def predict_proba(self, X_test):
        """Return each class's fraction of tree votes in classes_ order."""
        if self.classes_ is None:
            raise ValueError("Call fit() before predicting.")
        tree_predictions = [tree.predict(X_test) for tree in self.trees]
        fractions = []
        for votes in zip(*tree_predictions):
            counts = Counter(votes)
            fractions.append([counts[label] / len(votes) for label in self.classes_])
        return fractions

    def predict_probability(self, X_test):
        """Return the vote fractions as a NumPy array for earlier callers."""
        fractions = self.predict_proba(X_test)
        return np.asarray(fractions, dtype=float).reshape(-1, len(self.classes_))

    def predict(self, X_test):
        """Return the majority class, breaking ties in classes_ order."""
        return [max(zip(self.classes_, row), key=lambda entry: entry[1])[0]
                for row in self.predict_proba(X_test)]
