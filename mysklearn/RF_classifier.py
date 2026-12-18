"""Keep the original classifier imports available for project notebooks."""

from mysklearn.myclassifiers import MyDecisionTreeClassifier as CategoricalDecisionTree
from mysklearn.myclassifiers import MyRandomForestClassifier


__all__ = ["MyDecisionTreeClassifier", "MyRandomForestClassifier"]


class MyDecisionTreeClassifier(CategoricalDecisionTree):
    """Use the PA7 tree with up to F randomly chosen candidates per split."""

    def __init__(self, F=None, random_state=None):
        self.F = 2 if F is None else F
        seed = 0 if random_state is None else random_state
        super().__init__(max_features=self.F, random_state=seed)
