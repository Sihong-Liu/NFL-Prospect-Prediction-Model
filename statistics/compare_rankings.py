"""Compare position rankings with draft order for one or more prospect classes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = {"draft_pick": "draft_rank", "tree_proba": "tree_rank",
          "logistic_proba": "logistic_rank", "total_score_points": "cole_rank"}
EXPECTED_COUNTS = {2020: 209, 2021: 200, 2022: 208, 2023: 211, 2024: 231}


def compare(rankings, grades, year, draft_data=None):
    if draft_data is not None:
        return compare_verified(rankings, grades, draft_data, year)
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
    scores = SCORES
    if drafted.empty or drafted[list(scores)].isna().any().any() or drafted["draft_pick"].duplicated().any():
        raise ValueError("Check drafted players for missing scores or missing or duplicate picks.")
    for score, rank in scores.items():
        drafted[rank] = drafted.groupby("position")[score].rank(
            ascending=(score == "draft_pick"), method="average"
        )
    columns = keys + ["college", "grade"] + list(scores) + list(scores.values())
    return drafted.sort_values(["position", "draft_pick"])[columns], len(joined)


def compare_verified(rankings, grades, draft_data, year):
    """Resolve Cole by school and Kevin by player ID before joining drafted players.

    Joining only on name can assign an undrafted namesake's score to a draft pick.
    No name-only fallback, deduplication, imputation, or score averaging is allowed.
    """
    raw = draft_data.loc[draft_data["year"].eq(year)].rename(columns={"simple_pos": "position"})
    identity = ["year", "position", "name", "college"]
    ids = ["year", "player_id"]
    if raw.duplicated(identity).any():
        raise ValueError(f"Ambiguous raw name/school identities for {year}.")
    drafted_raw = raw.loc[raw["drafted"].eq(True) & raw["draft_pick"].notna()].copy()
    if (drafted_raw["player_id"].isna().any() or drafted_raw.duplicated(ids).any()
            or drafted_raw["draft_pick"].duplicated().any()):
        raise ValueError(f"Missing/duplicate raw player IDs or draft picks for {year}.")

    cole = grades.rename(columns={"draft_year": "year"})
    cole = cole.loc[cole["year"].eq(year), identity + ["total_score_points", "grade"]]
    cole = cole.merge(raw[identity + ["player_id", "drafted", "draft_pick"]],
                      on=identity, how="left", validate="one_to_one", indicator=True)
    if cole["_merge"].ne("both").any():
        raise ValueError(f"Unresolved Cole school identities for {year}:\n"
                         f"{cole.loc[cole['_merge'].ne('both'), identity]}")
    cole = cole.loc[cole["drafted"].eq(True) & cole["draft_pick"].notna()]

    kevin = rankings.loc[rankings["year"].eq(year) & rankings["drafted"].eq(True)
                         & rankings["draft_pick"].notna()].rename(columns={"simple_pos": "position"})
    if kevin["player_id"].isna().any() or kevin.duplicated(ids).any():
        raise ValueError(f"Missing or duplicate Kevin player IDs for {year}.")
    kevin = kevin.merge(drafted_raw[ids + ["name", "college", "position", "draft_pick"]],
                        on=ids, how="left", suffixes=("", "_raw"),
                        validate="one_to_one", indicator=True)
    mismatch = kevin["_merge"].ne("both")
    for column in ["name", "position", "draft_pick"]:
        mismatch |= kevin[column].ne(kevin[f"{column}_raw"])
    if mismatch.any():
        raise ValueError(f"Kevin metadata disagrees with raw draft identities for {year}:\n"
                         f"{kevin.loc[mismatch, ids + ['name', 'draft_pick']]}")
    columns = identity + ["player_id", "draft_pick", "tree_proba", "logistic_proba"]
    joined = kevin[columns].merge(cole[identity + ["player_id", "total_score_points", "grade"]],
                                  on=identity + ["player_id"], how="inner", validate="one_to_one")
    matched = len(joined)
    scores = joined[list(SCORES)].apply(pd.to_numeric, errors="coerce")
    joined = joined.loc[np.isfinite(scores.to_numpy(dtype=float)).all(axis=1)].copy()
    joined[list(SCORES)] = scores.loc[joined.index]
    if joined.empty or joined["draft_pick"].duplicated().any() or joined.duplicated(ids).any():
        raise ValueError(f"Empty comparison or duplicate player/pick for {year}.")
    if not joined["draft_pick"].gt(0).all() or not joined["draft_pick"].mod(1).eq(0).all():
        raise ValueError(f"Invalid actual draft picks for {year}.")
    for score, rank in SCORES.items():
        joined[rank] = joined.groupby("position")[score].rank(
            ascending=(score == "draft_pick"), method="average")
    columns = identity + ["player_id", "grade"] + list(SCORES) + list(SCORES.values())
    return joined.sort_values(["position", "draft_pick"])[columns], matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--years", type=int, nargs="+", help="Multiple draft years; requires --draft-data.")
    parser.add_argument("--draft-data", type=Path,
                        help="Raw semicolon-separated draft CSV for school/player-ID verification.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.years and not args.draft_data:
        parser.error("--years requires --draft-data to resolve same-name players safely.")
    if args.years and len(set(args.years)) != len(args.years):
        parser.error("--years must not contain duplicates.")
    rankings, grades = pd.read_csv(args.rankings), pd.read_csv(args.grades)
    raw = pd.read_csv(args.draft_data, sep=";", low_memory=False) if args.draft_data else None
    tables = []
    for year in sorted(args.years or [args.year]):
        table, matched = compare(rankings, grades, year, raw)
        if args.years and year in EXPECTED_COUNTS and len(table) != EXPECTED_COUNTS[year]:
            raise ValueError(f"Expected {EXPECTED_COUNTS[year]} covered drafted players for {year}; got {len(table)}.")
        tables.append(table)
        print(f"{year}: {matched} matched prospects, {len(table)} drafted players "
              f"across {table.position.nunique()} positions.")
    table = pd.concat(tables, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
