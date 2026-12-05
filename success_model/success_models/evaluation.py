import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from success_models.data import LABEL


def scout_score(draft_pick):
    """Higher is better: pick 1 scores 1.0, later picks approach 0, undrafted players score 0."""
    return (1.0 / draft_pick).fillna(0.0)


def top_k_hits(frame, score_column, k):
    ranked = frame.sort_values(score_column, ascending=False, kind="stable")
    return int(ranked.head(k)[LABEL].sum())


def compare_within_position(predictions, score_columns, k=10):
    rows = []
    for (position, year), group in predictions.groupby(["simple_pos", "year"]):
        has_positive = group[LABEL].sum() > 0
        row = {
            "position": position,
            "year": int(year),
            "players": len(group),
            "successful_players": int(group[LABEL].sum()),
            "k": k,
        }
        for column in score_columns:
            row[f"{column}_top_k_hits"] = top_k_hits(group, column, k)
            row[f"{column}_average_precision"] = (
                average_precision_score(group[LABEL], group[column]) if has_positive else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compare_full_class(predictions, model_columns, scout_column="scout_score", k=20):
    rows = []
    for year, group in predictions.groupby("year"):
        row = {"year": int(year), "players": len(group), "successful_players": int(group[LABEL].sum()), "k": k}
        for column in model_columns:
            # Position models are not on a shared probability scale, so rank by within-position percentile.
            percentile = group.groupby("simple_pos")[column].rank(pct=True, method="average")
            ranked = group.assign(_percentile=percentile).sort_values(
                ["_percentile", column], ascending=False, kind="stable"
            )
            row[f"{column}_top_k_hits"] = int(ranked.head(k)[LABEL].sum())
        row[f"{scout_column}_top_k_hits"] = top_k_hits(group, scout_column, k)
        rows.append(row)
    return pd.DataFrame(rows)
