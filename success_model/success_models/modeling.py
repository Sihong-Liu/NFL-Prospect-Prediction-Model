import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from success_models.data import FEATURES, LABEL

RANDOM_STATE = 42
TREE_MODELS = {"random_forest": RandomForestClassifier, "extra_trees": ExtraTreesClassifier}
MIN_SAMPLES_LEAF_GRID = [2, 5, 10]
LOGISTIC_C_GRID = [0.01, 0.1, 1.0, 10.0]


def make_imputer():
    # Keep all-empty columns (e.g. ST college stats) so outputs stay aligned with FEATURES.
    return SimpleImputer(strategy="median", keep_empty_features=True)


def make_tree(model_name, min_samples_leaf):
    estimator = TREE_MODELS[model_name](
        n_estimators=300,
        min_samples_leaf=min_samples_leaf,
        max_features=0.8,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return make_pipeline(make_imputer(), estimator)


def make_logistic(C):
    return make_pipeline(
        make_imputer(),
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000),
    )


def candidate_specs():
    for model_name in TREE_MODELS:
        for min_samples_leaf in MIN_SAMPLES_LEAF_GRID:
            yield {"family": "tree", "model_name": model_name, "min_samples_leaf": min_samples_leaf}
    for C in LOGISTIC_C_GRID:
        yield {"family": "logistic", "model_name": "logistic_regression", "C": C}


def build(spec):
    if spec["family"] == "tree":
        return make_tree(spec["model_name"], spec["min_samples_leaf"])
    return make_logistic(spec["C"])


def fit(spec, rows):
    model = build(spec).fit(rows[FEATURES], rows[LABEL])
    if spec["family"] == "tree":
        # Parallel predict_proba sums trees in completion order, so probabilities would differ between runs.
        model[-1].set_params(n_jobs=1)
    return model


def tune_position(train, tune):
    rows = []
    for spec in candidate_specs():
        model = fit(spec, train)
        proba = model.predict_proba(tune[FEATURES])[:, 1]
        has_positive = tune[LABEL].sum() > 0
        rows.append({
            **spec,
            "train_rows": len(train),
            "train_successful": int(train[LABEL].sum()),
            "tune_rows": len(tune),
            "tune_successful": int(tune[LABEL].sum()),
            "tune_average_precision": average_precision_score(tune[LABEL], proba) if has_positive else np.nan,
        })
    return pd.DataFrame(rows)


def best_spec(tuning, family):
    rows = tuning[tuning["family"] == family].sort_values(
        "tune_average_precision", ascending=False, kind="stable", na_position="last"
    )
    best = rows.iloc[0]
    if family == "tree":
        return {"family": "tree", "model_name": best["model_name"], "min_samples_leaf": int(best["min_samples_leaf"])}
    return {"family": "logistic", "model_name": "logistic_regression", "C": float(best["C"])}


def fit_final(spec, train, tune):
    return fit(spec, pd.concat([train, tune]))


def feature_importance(tree_model, logistic_model):
    return pd.DataFrame({
        "feature": FEATURES,
        "tree_importance": tree_model[-1].feature_importances_,
        "logistic_coefficient": logistic_model[-1].coef_[0],
    })
