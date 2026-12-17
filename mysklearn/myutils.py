"""
Programmer: Tom White
Course: CPSC 322, Pa #5
Date: 2026-12-8
"""
import math

import numpy as np
from tabulate import tabulate

 # for the bin_cuttoff()
from bisect import bisect_right


def euclidean_distance(left, right):
    """Return the Euclidean distance between equal  length numeric vectors."""
    if len(left) != len(right):
        raise ValueError("Vectors must have the same number of features.")
    total = 0
    for i in range(len(left)):
        total += (left[i] - right[i]) ** 2
    return math.sqrt(total)


def most_frequent(values):
    """Return the mode; a tie is resolved by first appearance in values."""
    if not values:
        raise ValueError("Cannot find the most frequent label in an empty list.")

    counts = {}
    for value in values:
        if value not in counts:
            counts[value] = 0
        counts[value] += 1

    most_common = values[0]
    for value in counts:
        if counts[value] > counts[most_common]:
            most_common = value
    return most_common


def mpg_rating(mpg):
    """Map MPG to DOE ratings 1-10 without rounding fractional values."""
    lower_bounds = [14, 15, 17, 20, 24, 27, 31, 37, 45]
    rating = 1
    for bound in lower_bounds:
        if mpg >= bound:
            rating += 1
    return rating


def random_holdout(data, test_size=5, random_state=0):
    """Return train rows, test rows and held-out indices sampled without replacement."""
    if not 0 < test_size < len(data):
        raise ValueError("test_size must leave nonempty training and test sets.")
    rng = np.random.RandomState(random_state)
    test_indices = rng.choice(len(data), size=test_size, replace=False).tolist()

    train = []
    test = []
    for i in range(len(data)):
        if i not in test_indices:
            train.append(data[i][:])
    for i in test_indices:
        test.append(data[i][:])
    return train, test, test_indices


def select_columns(data, column_indices):
    """Extract features as lists while preserving the requested column order."""
    selected = []
    for row in data:
        new_row = []
        for index in column_indices:
            new_row.append(row[index])
        selected.append(new_row)
    return selected


def fit_min_max(X_train):
    """Learn column minima and maxima from training rows only."""
    if not X_train:
        raise ValueError("Scaling requires training rows.")
    minima = []
    maxima = []
    for column_index in range(len(X_train[0])):
        column = []
        for row in X_train:
            column.append(row[column_index])
        minima.append(min(column))
        maxima.append(max(column))
    return minima, maxima


def min_max_transform(data, minima, maxima):
    """Apply training bounds; constant features become zero.

    Test values outside the training range may fall outside [0, 1].
    """
    transformed = []
    for row in data:
        if len(row) != len(minima) or len(minima) != len(maxima):
            raise ValueError("Feature counts must match the scaling bounds.")
        scaled_row = []
        for i in range(len(row)):
            if maxima[i] == minima[i]:
                scaled_row.append(0.0)
            else:
                value = (row[i] - minima[i]) / (maxima[i] - minima[i])
                scaled_row.append(value)
        transformed.append(scaled_row)
    return transformed


def accuracy_score(y_true, y_pred):
    """Return the fraction of exactly matching labels in parallel nonempty lists."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must be nonempty and parallel.")
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct += 1
    return correct / len(y_true)


def format_accuracy_summary(accuracies):
    """Format a mapping of classifier names to accuracies as a results table."""
    rows = [[name, accuracy, 1 - accuracy]
            for name, accuracy in accuracies.items()]
    return tabulate(rows, headers=["Classifier", "Accuracy", "Error rate"],
                    floatfmt=".3f")


def format_confusion_matrix(matrix, labels):
    """Format counts with actual rows, predicted columns, and per-class recall.

    Args:
        matrix (list of list of int): A confusion matrix in label order.
        labels (list): Class labels used for both axes of the matrix.

    Returns:
        str: An aligned table, with a dash for recall when a class has no rows.
    """
    rows = []
    for index, counts in enumerate(matrix):
        total = sum(counts)
        recall = f"{counts[index] / total:.1%}" if total else "-"
        rows.append([labels[index], *counts, total, recall])
    headers = ["Actual / Predicted", *labels, "Total", "Recall"]
    return tabulate(rows, headers=headers, tablefmt="simple")


# Vinnie's Utils
# TODO: your reusable general-purpose functions here
def get_column(table, header, col_name):
    """
    Returns a column(list) given a table, header, and column name
    """
    col = []
    for j in table:
        col += [j[header.index(col_name)]]
    return col

def get_frequencies(table, header, col_name, col=None):
    """
    returns a dictionary of counts of unique values in a column
    uses get_column()
    """
    if col == None:
        col = get_column(table, header, col_name)
    counts = {}

    for i in col:
        if i not in counts:
            counts[i] = 1
        else:
            counts[i] += 1

    return counts


def group_by(table, header, group_by_col_name):
    """
    returns a list of rows from a table, 
    based on a given column name and what rows in the table match each value in the column
    returns a list of group titles
    """
    counts = get_frequencies(table, header, group_by_col_name)
    group_ttles = [u for u in counts]
    groups = [[] for u in counts]

    for u in counts:
        
        for j in table:
            if u == j[header.index(group_by_col_name)]:
                groups[group_ttles.index(u)] += [j]
    return group_ttles, groups

def bin_cutoff(values, n_bins):
    """
    Returns the cutoff points(list), given n bins and values
    """
    width = (max(values)-min(values))/n_bins
    cutoffs = [min(values) + i * width for i in range(n_bins)] + [max(values)]

    return cutoffs

def freq_bin(values,cutoff):
    """
    Returns the frequencies of each bin, given the values and cutoff points
    """
    frequencies = [0 for i in range(len(cutoff)-1)]
    # print(frequencies)

    for j in values:
        for i in range(len(cutoff)-1):
            if j >= cutoff[i] and j < cutoff[i+1]:
                frequencies[i] += 1
        if j == cutoff[-1]:
            frequencies[-1] += 1
    
                
    return frequencies

def what_vals_inwhatbins(values, cutoff):
    """
    returns bins(list of lists) given values and cutoff points
    """
    bins = [[] for i in range(len(cutoff)-1)]
    
    
    for i in values:
        for j in range(len(cutoff)-1):    
            if i >= cutoff[j] and i < cutoff[j+1]:
                bins[j] += [i]

        if i == cutoff[-1]:
            bins[-1] += [i]
    return bins

def bin_names(cutoffs):
    """
    returns bin names, where each bin name is "the lower cutoff - the higher cutoff"
    """
    names = []
    for i in range(len(cutoffs)-1):
        names += [f"{cutoffs[i]:.2f}-{cutoffs[i+1]:.2f}"]
    return names

def doe_mpg_discretizer(mpg):
    """
    Discretizes a single mpg value using the DOE mpg ratings.
    """
    if mpg >= 45:
        return 10
    elif mpg >= 37:
        return 9
    elif mpg >= 31:
        return 8
    elif mpg >= 27:
        return 7
    elif mpg >= 24:
        return 6
    elif mpg >= 20:
        return 5
    elif mpg >= 17:
        return 4
    elif mpg >= 15:
        return 3
    elif mpg >= 14:
        return 2
    else:
        return 1


def normalize_column(col, min_val=None, max_val=None):
    """
    Takes a column and normalizes it using the max and min values.
    """
    new_col = []
    if min_val is None:
        min_val = min(col)
    if max_val is None:
        max_val = max(col)

    for i in range(len(col)):
        new_val = (col[i]-min_val)/(max_val-min_val)
        new_col += [new_val]
    return new_col

def unnormalize_column(col,min_val= None, max_val=None):
    """
    Takes a normalized column, and reverts it back to its original values using the max and min values.
    """
    new_col = []
    if min_val is None:
        min_val = min(col)
    if max_val is None:
        max_val = max(col)

    for i in range(len(col)):
        new_val = (col[i])*(max_val-min_val) + min_val
        new_col += [new_val]
    return new_col

## back to toms utils
def discretize_values(value, cutoffs):
    if value is None or value == "":
        return "missing"

    value = float(value)
    if math.isnan(value):
        return "missing"

    if len(cutoffs) < 2:
        raise ValueError("Provide at least two cutoff points.")

    if cutoffs[0] == cutoffs[-1]:
        return "bin_0"

    # finds where the value belongs amound the boundaries, 
    # first line gives bin index, second keeps it within boundaris

    bin_index = bisect_right(cutoffs, value) - 1
    bin_index = max(0, min(bin_index, len(cutoffs) - 2))

    return f"bin_{bin_index}"
