"""Rank drafted prospects with college stats using fitted sklearn pipelines."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

METADATA = ["player_id", "name", "year", "simple_pos", "draft_pick"]
NON_FEATURES = {"player_id", "name", "year", "group", "score", "level",
                "successful", "drafted", "draft_pick"}


def rank_prospects(data, model_paths):
    prospects = data.loc[
        data["group"].eq("prospect")
        & data["year"].between(2020, 2024)
        & data["drafted"].eq(True)
        & data["has_college_stats"].eq(1)
    ].copy()
    if prospects.empty:
        raise ValueError("No 2020–2024 drafted prospects with college stats.")
    if prospects["player_id"].isna().any() or prospects.duplicated(["year", "player_id"]).any():
        raise ValueError("Prospects must have a unique player ID within each draft year.")

    rankings = []
    for path in model_paths:
        pipeline = joblib.load(path)
        features = list(getattr(pipeline, "feature_names_in_", []))
        if not features or not hasattr(pipeline, "predict_proba"):
            raise ValueError(f"{path}: expected a fitted classifier pipeline with named features.")
        invalid = (set(features) - set(prospects.columns)) | (set(features) & NON_FEATURES)
        if invalid:
            raise ValueError(f"{path}: unavailable or disallowed inputs: {sorted(invalid)}")
        classes = list(pipeline.classes_)
        if len(classes) != 2 or 1 not in classes:
            raise ValueError(f"{path}: expected binary success labels with positive class 1.")
        probability = pipeline.predict_proba(prospects[features])[:, classes.index(1)]
        if not np.all(np.isfinite(probability) & (probability >= 0) & (probability <= 1)):
            raise ValueError(f"{path}: invalid success probability.")

        result = prospects[METADATA].copy()
        result["model"] = path.stem
        result["success_probability"] = probability
        result = result.sort_values(
            ["year", "success_probability", "player_id"], ascending=[True, False, True]
        )
        result["model_rank"] = result.groupby("year").cumcount() + 1
        rankings.append(result)

    return pd.concat(rankings, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("nfl_data_labeled.csv"))
    parser.add_argument("--models", type=Path, nargs="+", required=True,
                        help="Team-provided joblib pipelines with distinct filenames.")
    parser.add_argument("--output", type=Path, default=Path("prospect_rankings_2020_2024.csv"))
    args = parser.parse_args()
    if len({path.stem for path in args.models}) != len(args.models):
        parser.error("Model filenames must have distinct stems.")
    rankings = rank_prospects(pd.read_csv(args.data), args.models)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rankings.to_csv(args.output, index=False)
    print(f"Saved {len(rankings)} player-model rows to {args.output}")


if __name__ == "__main__":
    main()
