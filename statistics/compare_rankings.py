"""Compare position rankings with draft order for one prospect class."""
import argparse
from pathlib import Path

import pandas as pd


def compare(rankings, grades, year):
    players = rankings.loc[rankings["year"].eq(year)].rename(columns={"simple_pos": "position"})
    grades = grades.rename(columns={"draft_year": "year"})
    grades = grades.loc[grades["year"].eq(year)]
    keys = ["year", "position", "name"]
    joined = players.merge(
        grades[keys + ["college", "total_score_points", "grade"]],
        on=keys, how="outer", indicator=True, validate="one_to_one",
    )
    unmatched = joined.loc[joined["_merge"].ne("both"), keys + ["_merge"]]
    if joined.empty or not unmatched.empty:
        raise ValueError(f"Check class coverage and unmatched players for {year}:\n{unmatched}")
    drafted = joined.loc[joined["drafted"].eq(True)].copy()
    scores = {"draft_pick": "draft_rank", "tree_proba": "tree_rank",
              "logistic_proba": "logistic_rank", "total_score_points": "cole_rank"}
    if drafted.empty or drafted[list(scores)].isna().any().any() or drafted["draft_pick"].duplicated().any():
        raise ValueError("Check drafted players for missing scores or missing or duplicate picks.")
    for score, rank in scores.items():
        drafted[rank] = drafted.groupby("position")[score].rank(
            ascending=(score == "draft_pick"), method="average"
        )
    columns = keys + ["college", "grade"] + list(scores) + list(scores.values())
    return drafted.sort_values(["position", "draft_pick"])[columns], len(joined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table, matched = compare(pd.read_csv(args.rankings), pd.read_csv(args.grades), args.year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"{matched} matched prospects, {len(table)} drafted players across {table.position.nunique()} positions.")
