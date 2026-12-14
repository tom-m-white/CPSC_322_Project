"""Programmer: Tom White
Course: CPSC 322, Programming Assignment #7
Date: December 9, 2026
Check the tree structure, predictions, and printed decision rules.
"""

from mysklearn.myclassifiers import MyDecisionTreeClassifier


# Interview dataset, expected tree, and prediction inputs from the PA7
# prompt and the course's Attribute Selection lab.
# https://github.com/DataScienceAlgorithms/M4-Supervised-Learning/blob/main/C%20Attribute%20Selection.ipynb
INTERVIEW_X = [
    ["Senior", "Java", "no", "no"],
    ["Senior", "Java", "no", "yes"],
    ["Mid", "Python", "no", "no"],
    ["Junior", "Python", "no", "no"],
    ["Junior", "R", "yes", "no"],
    ["Junior", "R", "yes", "yes"],
    ["Mid", "R", "yes", "yes"],
    ["Senior", "Python", "no", "no"],
    ["Senior", "R", "yes", "no"],
    ["Junior", "Python", "yes", "no"],
    ["Senior", "Python", "yes", "yes"],
    ["Mid", "Python", "no", "yes"],
    ["Mid", "Java", "yes", "no"],
    ["Junior", "Python", "no", "yes"],
]
INTERVIEW_Y = [
    "False", "False", "True", "True", "True", "False", "True",
    "False", "True", "True", "True", "True", "True", "False",
]
INTERVIEW_TREE = [
    "Attribute", "att0",
    ["Value", "Junior", [
        "Attribute", "att3",
        ["Value", "no", ["Leaf", "True", 3, 5]],
        ["Value", "yes", ["Leaf", "False", 2, 5]],
    ]],
    ["Value", "Mid", ["Leaf", "True", 4, 14]],
    ["Value", "Senior", [
        "Attribute", "att2",
        ["Value", "no", ["Leaf", "False", 3, 5]],
        ["Value", "yes", ["Leaf", "True", 2, 5]],
    ]],
]

# iPhone dataset and test instances from the Decision Trees lab.
# https://github.com/DataScienceAlgorithms/M4-Supervised-Learning/blob/main/B%20Decision%20Trees.ipynb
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
# The root's weighted entropies are .805, .907, and .858, so split on standing.
# Standing 1 splits on job status. Only status 2 still needs credit.
# Standing 2 splits on credit. For excellent credit, job status 3 is absent.
# Backtracking picks no because the 2 no and 2 yes labels are tied.
IPHONE_TREE = [
    "Attribute", "att0",
    ["Value", 1, [
        "Attribute", "att1",
        ["Value", 1, ["Leaf", "yes", 1, 5]],
        ["Value", 2, [
            "Attribute", "att2",
            ["Value", "excellent", ["Leaf", "yes", 1, 2]],
            ["Value", "fair", ["Leaf", "no", 1, 2]],
        ]],
        ["Value", 3, ["Leaf", "no", 2, 5]],
    ]],
    ["Value", 2, [
        "Attribute", "att2",
        ["Value", "excellent", ["Leaf", "no", 2, 10]],
        ["Value", "fair", ["Leaf", "yes", 6, 10]],
    ]],
]


def test_decision_tree_classifier_fit():
    """Compare the entire fitted trees to the class example and iPhone desk check."""
    model = MyDecisionTreeClassifier()
    model.fit(INTERVIEW_X, INTERVIEW_Y)
    assert model.tree == INTERVIEW_TREE

    model.fit(IPHONE_X, IPHONE_Y)
    assert model.tree == IPHONE_TREE

    # A dataset that still clashes after its only split uses majority voting.
    model.fit([["same"], ["same"]], ["yes", "no"])
    assert model.tree == ["Attribute", "att0", ["Value", "same", ["Leaf", "no", 1, 2]]]


def test_decision_tree_classifier_predict():
    """Predict the two lab instances for each dataset and an unseen split value."""
    model = MyDecisionTreeClassifier()
    model.fit(INTERVIEW_X, INTERVIEW_Y)
    assert model.predict([
        ["Junior", "Java", "yes", "no"],
        ["Junior", "Java", "yes", "yes"],
    ]) == ["True", "False"]

    # The Senior branch has three False and two True training labels.
    assert model.predict([["Senior", "Java", "unknown", "no"]]) == ["False"]

    model.fit(IPHONE_X, IPHONE_Y)
    assert model.predict([[2, 2, "fair"], [1, 1, "excellent"]]) == ["yes", "yes"]
    assert model.predict([[2, 2, "excellent"]]) == ["no"]


def test_decision_tree_classifier_rules(capsys):
    """Check the default attribute names, custom names, and the root-leaf rule."""
    model = MyDecisionTreeClassifier()
    model.fit([["none"], ["foul"]], ["edible", "poisonous"])
    model.print_decision_rules()
    assert capsys.readouterr().out.splitlines() == [
        "IF att0 == foul THEN class = poisonous",
        "IF att0 == none THEN class = edible",
    ]

    model.print_decision_rules(["odor"], class_name="label")
    assert capsys.readouterr().out.splitlines() == [
        "IF odor == foul THEN label = poisonous",
        "IF odor == none THEN label = edible",
    ]

    model.fit([["none"], ["foul"]], ["edible", "edible"])
    model.print_decision_rules()
    assert capsys.readouterr().out == "IF TRUE THEN class = edible\n"
