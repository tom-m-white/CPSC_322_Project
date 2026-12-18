# Shot Quality in Rocket League 2v2

Tom White and Vincent, CPSC 322, Fall 2025

We predict whether an on-target shot scores using 3,813 shots from 232 recorded
Rocket League 2v2 matches. The report compares an entropy-based decision tree,
k-nearest neighbors (kNN), and a custom random forest against a majority-class
baseline. On held-out matches, kNN had the highest mean goal F1 (0.412), and
the random forest had the highest mean accuracy (70.0%).

## Run the project

Run these commands from the repository root. The notebook reads the included CSV.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

Open [EDA.ipynb](EDA.ipynb) in Jupyter or VS Code and run all cells. The five
repetitions for each split protocol and the forest settings up to 2,000 trees
take a few minutes. The notebook regenerates the result tables in `output/`.
To execute it from the terminal, run the following command from the repo root.

```sh
python -m jupyter nbconvert --to notebook --execute EDA.ipynb --output EDA.executed.ipynb --output-dir output --ExecutePreprocessor.timeout=900
```

## Project files

- [project_proposal.ipynb](project_proposal.ipynb) contains the original proposal.
- [rocket_league_2v2_shots.csv](rocket_league_2v2_shots.csv) contains the input dataset.
- [EDA.ipynb](EDA.ipynb) is the final report with figures, model comparisons, and conclusions.
- [mysklearn/](mysklearn/) contains the classifiers, evaluation, table, and plotting code.
- [tests/](tests/) contains the classifier and evaluation tests, including the forest tests.
- [Holdout results](output/holdout_summary.csv) and [forest tuning results](output/forest_tuning.csv) report mean scores and pooled confusion counts across repeated splits.

## Reused code and acknowledgments

- Tom White's PA6 supplies the simple regression classifier, kNN, dummy classifier,
  and Naive Bayes in myclassifiers.py, plus the classifier, evaluation, and
  classification-report tests.
- Tom White's PA7 supplies the decision tree and its tests, plus the latest
  myutils.py, myevaluation.py, and mypytable.py.
- Tom White's PA3 supplies plot_utils.py.
- The CSV came from the prior RL Stats Tracker project.
- [Psyonix Stats API documentation](https://www.rocketleague.com/developer/stats-api?lang=en)
  describes the source events.

The tests use scikit-learn as a reference for evaluation metrics.
