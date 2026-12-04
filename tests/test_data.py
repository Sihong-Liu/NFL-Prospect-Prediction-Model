import numpy as np
import pandas as pd
import pytest

from success_models.data import EXCLUDED, FEATURES, LABEL, POSITIONS, load_labeled, split_groups


def test_features_never_include_leaky_columns():
    assert len(FEATURES) == 32
    assert not set(FEATURES) & EXCLUDED


def test_real_file_has_every_feature_and_position():
    df = load_labeled("nfl_data_labeled.csv")
    assert set(FEATURES) <= set(df.columns)
    assert set(POSITIONS) == set(df["simple_pos"].unique())


def test_split_groups_keeps_only_drafted_graded_rows_and_all_prospects():
    df = pd.DataFrame({
        "group": [group for group in ["train", "tune", "test"] for _ in range(4)]
                 + ["prospect", "prospect"],
        "drafted": [True, False, True, None] * 3 + [True, False],
        LABEL: [1.0, 0.0, np.nan, 0.0] * 3 + [np.nan, np.nan],
    })
    splits = split_groups(df)
    assert [len(splits[g]) for g in ["train", "tune", "test", "prospect"]] == [1, 1, 1, 2]
    for group in ["train", "tune", "test"]:
        assert splits[group]["drafted"].eq(True).all()
        assert splits[group][LABEL].notna().all()
        assert splits[group][LABEL].dtype == int
    pd.testing.assert_frame_equal(splits["prospect"], df[df["group"] == "prospect"])


def test_load_labeled_requires_drafted_column(tmp_path):
    path = tmp_path / "missing_drafted.csv"
    columns = FEATURES + [LABEL, "group", "simple_pos", "draft_pick", "year"]
    pd.DataFrame(columns=columns).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns.*drafted"):
        load_labeled(path)


def test_real_split_sizes_match_group_definition():
    splits = split_groups(load_labeled("nfl_data_labeled.csv"))
    assert splits["train"]["year"].between(1987, 2014).all()
    assert splits["tune"]["year"].between(2015, 2017).all()
    assert splits["test"]["year"].between(2018, 2019).all()
    assert [len(splits[g]) for g in ["train", "tune", "test"]] == [5156, 674, 452]


def test_real_training_and_evaluation_rows_are_drafted_and_labeled():
    df = load_labeled("nfl_data_labeled.csv")
    splits = split_groups(df)
    for group in ["train", "tune", "test"]:
        expected = df[df["group"].eq(group) & df["drafted"].eq(True) & df[LABEL].notna()]
        assert splits[group].index.equals(expected.index)
        assert splits[group]["drafted"].eq(True).all()
        assert splits[group][LABEL].notna().all()
        assert splits[group][LABEL].dtype == int
    pd.testing.assert_frame_equal(splits["prospect"], df[df["group"] == "prospect"])
