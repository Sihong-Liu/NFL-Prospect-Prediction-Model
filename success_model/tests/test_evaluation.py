import numpy as np
import pandas as pd

from success_models.data import LABEL
from success_models.evaluation import compare_full_class, compare_within_position, scout_score, top_k_hits


def test_scout_score_ranks_early_picks_first_and_undrafted_last():
    scores = scout_score(pd.Series([1.0, 32.0, np.nan, 250.0]))
    assert list(scores.rank(ascending=False).astype(int)) == [1, 2, 4, 3]
    assert scores.iloc[2] == 0.0


def test_top_k_hits_counts_successful_players_in_top_k():
    frame = pd.DataFrame({"score": [0.9, 0.8, 0.1, 0.7], LABEL: [1, 0, 1, 1]})
    assert top_k_hits(frame, "score", 2) == 1
    assert top_k_hits(frame, "score", 3) == 2


def test_compare_within_position_reports_each_position_and_year():
    predictions = pd.DataFrame({
        "simple_pos": ["QB", "QB", "QB", "WR", "WR"],
        "year": [2018, 2018, 2018, 2018, 2018],
        LABEL: [1, 0, 0, 0, 1],
        "model": [0.9, 0.2, 0.1, 0.8, 0.3],
        "scout_score": [0.1, 1.0, 0.0, 0.5, 0.2],
    })
    table = compare_within_position(predictions, ["model", "scout_score"], k=1).set_index("position")
    assert table.loc["QB", "model_top_k_hits"] == 1
    assert table.loc["QB", "scout_score_top_k_hits"] == 0
    assert table.loc["QB", "model_average_precision"] == 1.0
    assert table.loc["WR", "successful_players"] == 1


def test_compare_full_class_uses_within_position_percentiles():
    predictions = pd.DataFrame({
        "simple_pos": ["QB", "QB", "WR", "WR"],
        "year": [2019, 2019, 2019, 2019],
        LABEL: [0, 0, 1, 0],
        "model": [0.9, 0.8, 0.3, 0.1],
        "scout_score": [1.0, 0.5, 0.0, 0.2],
    })
    table = compare_full_class(predictions, ["model"], k=2)
    assert table.loc[0, "model_top_k_hits"] == 1
    assert table.loc[0, "scout_score_top_k_hits"] == 0
