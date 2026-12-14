"""Programmer: Tom White
Course: CPSC 322, PA #3
Date: 2026-10-15
Description: labeled matplot lib plots
"""

import matplotlib.pyplot as plt


def frequency_diagram(labels, frequencies, title, xlabel):
    """Display a basic bar chart showing the count for each category

    Args:
        labels (list): Ordered category labels
        frequencies (list of int): Count for each category
        title (str): Chart title.
        xlabel (str): Description of the categories.
    """
    plt.figure(figsize=(9, 4.5))
    positions = range(len(labels))
    plt.bar(positions, frequencies)
    plt.xticks(positions, labels, rotation=35)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of cars")
    plt.tight_layout()
    plt.show()


def histogram(values, title, xlabel):
    """Display a histogram with matplotlib's default of ten equal-width bins.

    Args:
        values (list of float): Numeric observations.
        title (str): Chart title.
        xlabel (str): Attribute name and units.
    """
    plt.figure(figsize=(7, 4.5))
    plt.hist(values, color="steelblue", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of cars")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()


def scatter_plot(x_values, y_values, title, xlabel, ylabel):
    """Display paired numeric observations as a scatter plot.

    Args:
        x_values (list of float): Horizontal coordinates.
        y_values (list of float): Matching vertical coordinates.
        title (str): Chart title.
        xlabel (str): Horizontal attribute name and units.
        ylabel (str): Vertical attribute name and units.
    """
    plt.figure(figsize=(7, 4.5))
    plt.scatter(x_values, y_values, s=24, alpha=0.65, color="steelblue")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def grouped_box_plot(labels, groups, title, xlabel, ylabel):
    """Display vertical box plots using default 1.5-IQR whiskers.

    Args:
        labels (list): Labels in group order.
        groups (list of list of float): Numeric observations for each group.
        title (str): Chart title.
        xlabel (str): Grouping attribute name.
        ylabel (str): Numeric attribute name and units.
    """
    _, axis = plt.subplots(figsize=(10, 5))
    axis.boxplot(groups)
    axis.set_xticks(range(1, len(labels) + 1), [str(label) for label in labels])
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()
