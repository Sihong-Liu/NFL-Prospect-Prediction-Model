from pathlib import Path

import pandas as pd

LABEL = "successful"
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "nfl_data_labeled.csv"

POSITIONS = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "ST"]

FEATURES = [
    "height", "weight", "hand_size", "arm_length",
    "40_yard", "bench_press", "vert_leap", "broad_jump", "shuttle",
    "college_games", "college_pass_yds", "college_pass_td", "college_pass_int",
    "college_pass_cmp_pct", "college_rush_yds", "college_rush_td",
    "college_rec_yds", "college_rec_td", "college_tackles", "college_sacks",
    "college_ints", "college_fumbles", "has_college_stats",
    "height_missing", "weight_missing", "hand_size_missing", "arm_length_missing",
    "40_yard_missing", "bench_press_missing", "vert_leap_missing",
    "broad_jump_missing", "shuttle_missing",
]

# Post-draft outcomes, scout opinion, identifiers and split columns: never model inputs.
EXCLUDED = {
    "player_id", "name", "year", "group", "score", "level", "successful",
    "drafted", "draft_pick", "simple_pos", "age",
}

GRADED_GROUPS = ["train", "tune", "test"]


def load_labeled(path=DEFAULT_DATA_PATH):
    df = pd.read_csv(Path(path))
    missing = [column for column in FEATURES + [LABEL, "group", "simple_pos", "drafted", "draft_pick", "year"]
               if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    df[FEATURES] = df[FEATURES].astype(float)
    return df


def split_groups(df):
    splits = {}
    for group in GRADED_GROUPS:
        rows = df[(df["group"] == group) & df["drafted"].eq(True) & df[LABEL].notna()].copy()
        rows[LABEL] = rows[LABEL].astype(int)
        splits[group] = rows
    splits["prospect"] = df[df["group"] == "prospect"].copy()
    return splits
