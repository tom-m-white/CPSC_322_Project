"""Guard the project evaluation against split and preprocessing regressions."""

from pathlib import Path

import pandas as pd
import pytest

from mysklearn.shot_quality import encode_shots, split_shots


def test_shot_and_match_validation_partitions():
    shots = pd.read_csv(Path(__file__).resolve().parents[1] / "rocket_league_2v2_shots.csv")
    for grouped in (False, True):
        train, test = split_shots(shots, seed=17, grouped=grouped)
        assert set(train).isdisjoint(test)
        assert sorted(train + test) == list(range(len(shots)))
        assert split_shots(shots, seed=17, grouped=grouped) == (train, test)
        assert shots.goal.iloc[test].mean() == pytest.approx(shots.goal.mean(), abs=0.02)
        if grouped:
            assert set(shots.match_id.iloc[train]).isdisjoint(shots.match_id.iloc[test])
            assert len(test) == pytest.approx(len(shots) / 3, rel=0.05)
        else:
            assert len(test) == len(shots) // 3


def test_preprocessing_uses_training_cutoffs_and_numeric_missing_indicators():
    train = pd.DataFrame({"previous_touch_gap_s": [1, 2, 3, None]})
    test = pd.DataFrame({"previous_touch_gap_s": [1000, None, 1.1]})
    features = ["previous_touch_gap_s"]
    _, binned = encode_shots(train, test, features, bins=2)
    assert binned == [[1], [-1], [0]]
    _, scaled = encode_shots(train, test, features)
    assert scaled[0] == [1.0, 0.0]
    assert scaled[1] == [0.5, 1.0]
    assert scaled[2] == pytest.approx([0.05, 0.0])
