# Shot Quality in Rocket League 2v2

Tom White and Vincent, CPSC 322, Fall 2025

This project predicts whether a game-recorded on-target shot scores. It uses 3,813 shots from 232 Rocket League 2v2 matches captured by Tom White's RL Stats Tracker. A custom random forest, a single decision tree, and k-nearest neighbors are compared against a majority baseline.

On whole-match holdouts, kNN had the highest goal F1 (0.355) and the random forest had the highest accuracy (68.8%). The forest's raw vote fractions had a Brier score of 0.247, compared with 0.219 for the training scoring-rate baseline.

## Run the project

From the project root, install the packages, run the tests, and execute the report.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter nbconvert --to notebook --execute project_report.ipynb --output project_report.executed.ipynb --output-dir output --ExecutePreprocessor.timeout=600
```

You can also open `project_report.ipynb` in Jupyter and run all cells from the project directory. The experiment fits several thousand candidate trees and takes a few minutes. It uses the included CSV and fixed seeds. The tracker database and a running game are unnecessary.

To run with the grading image, mount this project directory as `/work`. In PowerShell, use these commands.

```powershell
docker run --rm --mount "type=bind,source=$($PWD.Path),target=/work" -w /work continuumio/anaconda3:2024.06-1 python -m pytest -q
docker run --rm --mount "type=bind,source=$($PWD.Path),target=/work" -w /work continuumio/anaconda3:2024.06-1 python -m jupyter nbconvert --to notebook --execute project_report.ipynb --output project_report.executed.ipynb --output-dir output --ExecutePreprocessor.timeout=600
```

## Project files

| Path | Contents |
| --- | --- |
| [project_proposal.ipynb](project_proposal.ipynb) | Research question, dataset, and proposed methods. |
| [project_report.ipynb](project_report.ipynb) | Final report with executable analysis and figures. |
| [output/project_report.executed.ipynb](output/project_report.executed.ipynb) | The report with code outputs and figures rendered. |
| [EDA.ipynb](EDA.ipynb) | Original exploratory work and the single-tree prototype. |
| [rocket_league_2v2_shots.csv](rocket_league_2v2_shots.csv) | Fixed input data. |
| [mysklearn/](mysklearn/) | Course implementations, the custom forest in `myclassifiers.py`, and the experiment in `shot_quality.py`. |
| [tests/](tests/) | Classifier, metric, random forest, and experiment tests. |
| [output/](output/) | Model results, validation trials, forest vote fractions, and [presentation slides](output/rocket_league_shot_quality.pptx). |

## Result tables

- `model_summary.csv` reports mean held-out scores, sample standard deviations across trials, and pooled confusion counts for each model and protocol.
- `holdout_metrics.csv` records the outer trials, test sizes, shared-match counts, settings selected for each split, and per-model results.
- `feature_trials.csv`, `forest_trials.csv`, and `knn_trials.csv` contain the inner-validation results for the settings in the report.
- `boost_trials.csv` compares the paired forest models on boost-observed shots in the whole-match splits.
- `forest_predictions.csv` contains per-shot vote fractions. `shot_row` is the zero-based CSV row index, excluding the header. A shot can appear in more than one trial.

The report cites the data, prior coursework, and software libraries. The data and extraction logic came from Tom White's previous RL Stats Tracker project. [Psyonix Rocket League Stats API](https://www.rocketleague.com/developer/stats-api)
