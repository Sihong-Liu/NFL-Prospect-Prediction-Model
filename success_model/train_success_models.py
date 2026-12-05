import argparse
from pathlib import Path

import joblib
import pandas as pd

from success_models.data import DEFAULT_DATA_PATH, FEATURES, LABEL, POSITIONS, load_labeled, split_groups
from success_models.evaluation import compare_full_class, compare_within_position, scout_score
from success_models.modeling import best_spec, feature_importance, fit_final, tune_position

ID_COLUMNS = ["player_id", "name", "year", "simple_pos", "drafted", "draft_pick", LABEL]
PROJECT_DIR = Path(__file__).resolve().parent


def score(frame, tree_model, logistic_model):
    scored = frame[ID_COLUMNS].copy()
    scored["tree_proba"] = tree_model.predict_proba(frame[FEATURES])[:, 1]
    scored["logistic_proba"] = logistic_model.predict_proba(frame[FEATURES])[:, 1]
    scored["scout_score"] = scout_score(frame["draft_pick"])
    return scored


def main(data_path, output_dir, model_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    splits = split_groups(load_labeled(data_path))

    tuning_tables, choices, importances, test_frames, prospect_frames = [], [], [], [], []
    for position in POSITIONS:
        part = {group: rows[rows["simple_pos"] == position] for group, rows in splits.items()}
        tuning = tune_position(part["train"], part["tune"])
        tuning.insert(0, "position", position)
        tuning_tables.append(tuning)

        tree_spec = best_spec(tuning, "tree")
        logistic_spec = best_spec(tuning, "logistic")
        tree_model = fit_final(tree_spec, part["train"], part["tune"])
        logistic_model = fit_final(logistic_spec, part["train"], part["tune"])
        joblib.dump(
            {"tree": tree_model, "logistic": logistic_model, "tree_spec": tree_spec,
             "logistic_spec": logistic_spec, "features": FEATURES},
            model_dir / f"{position}.joblib",
        )

        choices.append({
            "position": position,
            "tree_model": tree_spec["model_name"],
            "min_samples_leaf": tree_spec["min_samples_leaf"],
            "logistic_C": logistic_spec["C"],
        })
        importance = feature_importance(tree_model, logistic_model)
        importance.insert(0, "position", position)
        importances.append(importance)
        test_frames.append(score(part["test"], tree_model, logistic_model))
        prospect_frames.append(score(part["prospect"], tree_model, logistic_model))

    test_predictions = pd.concat(test_frames, ignore_index=True)
    prospects = pd.concat(prospect_frames, ignore_index=True)
    prospects["rank_in_position_class"] = (
        prospects.groupby(["simple_pos", "year"])["tree_proba"].rank(ascending=False, method="first").astype(int)
    )
    prospects = prospects.sort_values(["year", "simple_pos", "rank_in_position_class"])

    score_columns = ["tree_proba", "logistic_proba", "scout_score"]
    by_position = compare_within_position(test_predictions, score_columns, k=10)
    # Retain the drafted-only export for compatibility; all test rows are now drafted.
    by_position_drafted = compare_within_position(test_predictions[test_predictions["drafted"]], score_columns, k=10)
    full_class = compare_full_class(test_predictions, ["tree_proba", "logistic_proba"], k=20)

    pd.concat(tuning_tables, ignore_index=True).to_csv(output_dir / "tune_results.csv", index=False)
    pd.DataFrame(choices).to_csv(output_dir / "model_choices.csv", index=False)
    pd.concat(importances, ignore_index=True).to_csv(output_dir / "feature_importance.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    by_position.to_csv(output_dir / "scout_comparison_by_position.csv", index=False)
    by_position_drafted.to_csv(output_dir / "scout_comparison_by_position_drafted_only.csv", index=False)
    full_class.to_csv(output_dir / "scout_comparison_full_class.csv", index=False)
    prospects.to_csv(output_dir / "prospect_rankings.csv", index=False)

    hit_columns = [f"{column}_top_k_hits" for column in score_columns]
    print("Model choices:")
    print(pd.DataFrame(choices).to_string(index=False))
    print("\nTop-10 hits within position, summed over positions:")
    print(by_position.groupby("year")[["successful_players"] + hit_columns].sum().to_string())
    print("\nSame comparison, drafted players only:")
    print(by_position_drafted.groupby("year")[["successful_players"] + hit_columns].sum().to_string())
    print("\nTop-20 hits across each full class:")
    print(full_class.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train per-position success models and compare with draft order.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--model-dir", type=Path, default=PROJECT_DIR / "models")
    args = parser.parse_args()
    main(args.data, args.output_dir, args.model_dir)
