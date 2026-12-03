import numpy as np
import pandas as pd

from success_models.data import EXCLUDED, FEATURES, LABEL, POSITIONS, load_labeled, split_groups


def test_features_never_include_leaky_columns():
    assert len(FEATURES) == 32
    assert not set(FEATURES) & EXCLUDED


def test_real_file_has_every_feature_and_position():
    df = load_labeled("nfl_data_labeled.csv")
    assert set(FEATURES) <= set(df.columns)
    assert set(POSITIONS) == set(df["simple_pos"].unique())


def test_split_groups_drops_ungraded_rows_but_keeps_all_prospects():
    df = pd.DataFrame({
        "group": ["train", "train", "tune", "test", "prospect", "prospect"],
        LABEL: [1.0, np.nan, 0.0, 1.0, np.nan, np.nan],
    })
    splits = split_groups(df)
    assert [len(splits[g]) for g in ["train", "tune", "test", "prospect"]] == [1, 1, 1, 2]
    assert splits["train"][LABEL].dtype == int


def test_real_split_sizes_match_group_definition():
    splits = split_groups(load_labeled("nfl_data_labeled.csv"))
    assert splits["train"]["year"].between(1987, 2014).all()
    assert splits["tune"]["year"].between(2015, 2017).all()
    assert splits["test"]["year"].between(2018, 2019).all()
    assert [len(splits[g]) for g in ["train", "tune", "test"]] == [8580, 1761, 1241]
