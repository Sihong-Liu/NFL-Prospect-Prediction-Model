import numpy as np
import pandas as pd

from success_models.data import FEATURES, LABEL
from success_models.modeling import best_spec, candidate_specs, feature_importance, fit_final, tune_position


def synthetic(rows, seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    frame[LABEL] = (frame["40_yard"] < -1.0).astype(int)
    frame.loc[::7, "shuttle"] = np.nan
    frame["college_tackles"] = np.nan
    return frame


def test_candidate_grid_has_six_trees_and_four_logistic_models():
    specs = list(candidate_specs())
    assert sum(spec["family"] == "tree" for spec in specs) == 6
    assert sum(spec["family"] == "logistic" for spec in specs) == 4


def test_tune_position_scores_every_candidate_on_tune_rows():
    tuning = tune_position(synthetic(300, 0), synthetic(120, 1))
    assert len(tuning) == 10
    assert tuning["tune_average_precision"].between(0, 1).all()
    assert tuning["tune_average_precision"].max() > 0.8


def test_best_spec_picks_highest_average_precision():
    tuning = pd.DataFrame([
        {"family": "tree", "model_name": "random_forest", "min_samples_leaf": 5, "C": np.nan, "tune_average_precision": 0.2},
        {"family": "tree", "model_name": "extra_trees", "min_samples_leaf": 10, "C": np.nan, "tune_average_precision": 0.4},
        {"family": "logistic", "model_name": "logistic_regression", "min_samples_leaf": np.nan, "C": 0.1, "tune_average_precision": 0.3},
    ])
    assert best_spec(tuning, "tree") == {"family": "tree", "model_name": "extra_trees", "min_samples_leaf": 10}
    assert best_spec(tuning, "logistic") == {"family": "logistic", "model_name": "logistic_regression", "C": 0.1}


def test_feature_importance_keeps_all_empty_columns_aligned():
    train, tune = synthetic(300, 0), synthetic(120, 1)
    tree = fit_final({"family": "tree", "model_name": "random_forest", "min_samples_leaf": 5}, train, tune)
    logistic = fit_final({"family": "logistic", "model_name": "logistic_regression", "C": 1.0}, train, tune)
    importance = feature_importance(tree, logistic).set_index("feature")
    assert list(importance.index) == FEATURES
    assert importance["tree_importance"].idxmax() == "40_yard"
    assert importance.loc["40_yard", "logistic_coefficient"] < 0


def test_fit_final_tree_predicts_single_threaded():
    tree = fit_final({"family": "tree", "model_name": "extra_trees", "min_samples_leaf": 5}, synthetic(300, 0), synthetic(120, 1))
    assert tree[-1].n_jobs == 1
