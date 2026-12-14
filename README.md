# Shot Quality in Rocket League 2v2

Tom and Vincent's CPSC 322 final project studies whether an on-target shot
scores and whether buildup, score difference, and shooter boost improve prediction.

## Run the starter

Open a terminal in this directory and run the following commands.

    python -m pip install -r requirements.txt
    python -m pytest -q

Open project_report.ipynb in VS Code or Jupyter and run all cells. Its initial
code checks the input data and runs a majority-class baseline. Complete the
remaining narrative sections and experiments as the project progresses.

To execute the notebook from the terminal, run this from the project directory.

    python -m jupyter nbconvert --to notebook --execute project_report.ipynb --output project_report.executed.ipynb --output-dir output

The required grading environment is continuumio/anaconda3:2024.06-1.
Local verification does not establish compatibility with that container.

## Project files

- project_proposal.ipynb contains the original proposal.
- rocket_league_2v2_shots.csv contains the fixed proposal dataset.
- project_report.ipynb is the executable starting point for the final report.
- mysklearn/ contains reused classifiers, evaluation, tables, and plotting.
- tests/ contains the original PA tests with descriptive filenames.
- output/ is reserved for experiment tables, predictions, and figures.

## Implementation order

1. Inspect missing values, shot distributions, and feature relationships.
2. Add reproducible stratified holdout evaluation and a whole-match comparison.
3. Discretize continuous features for the categorical tree and scale numeric
   features for kNN, fitting preprocessing on training data.
4. Write failing random forest tests before implementing each method.
5. Implement per-node random feature selection, bootstrap training,
   out-of-bag tree ranking, retention of the best M of N trees, and majority voting.
6. Compare decision tree, kNN, random forest, and the dummy baseline.
   Tune N, M, and F with repeated training/validation runs.
7. Compare feature sets and boost coverage, save results, and finish the report.

The random forest remains to be implemented. The notebook's baseline is fitted
to all labels as a data sanity check. Report held-out comparisons after adding
the evaluation pipeline. Boost is missing on many rows, so an initial complete
feature set can omit boost and later compare it on the covered subset.
Exclude match_id from predictor inputs and keep it for grouping shots.

## Reused code and acknowledgments

- Tom White's PA6 supplies the simple regression classifier, kNN, dummy classifier,
  and Naive Bayes in myclassifiers.py, plus the classifier, evaluation, and
  classification-report tests.
- Tom White's PA7 supplies the decision tree and its tests, plus the latest
  myutils.py, myevaluation.py, and mypytable.py.
- Tom White's PA3 supplies plot_utils.py.
- mysimplelinearregressor.py is the course-provided dependency used by the
  copied regression-classifier tests. Its instructor attribution is preserved.
  Original attribution in other source and test files is preserved as well.
- The CSV came from the prior RL Stats Tracker project. The proposal documents
  its extraction and the reused shot-matching and telemetry code.
- [Psyonix Stats API documentation](https://www.rocketleague.com/developer/stats-api?lang=en)
  describes the source events.

The tests use scikit-learn as a reference for evaluation metrics.
Preserve these acknowledgments and add additional sources used during the project.
