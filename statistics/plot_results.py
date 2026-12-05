"""Plot test-set comparisons, feature importance, and 2024 scout rank agreement."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


def plot_comparison(path, output, top_k):
    data = pd.read_csv(path)
    data = data.loc[data["year"].isin([2018, 2019]) & data["top_k"].eq(top_k)]
    table = data.pivot(index="year", columns="method", values="successful_in_top_k")
    if list(table.index) != [2018, 2019] or table.shape[1] < 2 or table.isna().any().any():
        raise ValueError("Supply each comparison method for both test years at the chosen top_k.")
    if not table.ge(0).all().all() or not table.le(top_k).all().all():
        raise ValueError("Success counts must fall between zero and top_k.")
    ax = table.plot.bar(figsize=(8, 4), rot=0, width=0.75)
    ax.set(title=f"Successful players in the top {top_k}", xlabel="Draft year",
           ylabel="Players labeled successful", ylim=(0, top_k))
    ax.legend(title=None)
    ax.figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(ax.figure)


def plot_importance(path, output):
    data = pd.read_csv(path)
    groups = ["model"]
    if "position" in data:
        groups.append("position")
    panels = list(data.groupby(groups, dropna=False, sort=False))
    if not panels:
        raise ValueError("Supply at least one model's feature importance values.")
    fig, axes = plt.subplots(len(panels), figsize=(8, 3.8 * len(panels)), squeeze=False)
    for ax, (group, values) in zip(axes[:, 0], panels):
        top = values.loc[values["importance"].abs().nlargest(10).index].iloc[::-1]
        if top.empty:
            raise ValueError(f"No numeric importance values for {group}.")
        title = " / ".join(str(part) for part in group if pd.notna(part))
        ax.barh(top["feature"], top["importance"], color="#28657A")
        ax.axvline(0, color="#444444", linewidth=0.8)
        ax.set(title=title, xlabel="Feature importance")
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


SCOUT_MODELS = {
    "tree_rank": "Kevin \u2013 Tree",
    "logistic_rank": "Kevin \u2013 Logistic",
    "cole_rank": "Cole \u2013 Production",
}


def scout_comparison_table(data):
    """Validate the 2024 cohort and compare supplied ranks within each position."""
    rank_columns = ["draft_rank", *SCOUT_MODELS]
    required = ["year", "position", "name", *rank_columns]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing scout comparison columns: {', '.join(sorted(missing))}.")
    if not pd.to_numeric(data["year"], errors="coerce").eq(2024).all():
        raise ValueError("Scout comparison requires only year 2024, with no missing years.")
    for column in ["position", "name"]:
        if data[column].isna().any() or data[column].str.strip().eq("").any():
            raise ValueError(f"Scout comparison contains missing or blank {column} values.")
    names = data["name"].str.strip().str.casefold()
    if names.duplicated().any():
        duplicates = data.loc[names.duplicated(keep=False), "name"].unique()
        raise ValueError(f"Duplicate players in scout comparison: {', '.join(duplicates)}.")
    if len(data) != 231 or data["position"].nunique() != 8:
        raise ValueError(
            "Expected 231 players and 8 positions for 2024; "
            f"found {len(data)} players and {data['position'].nunique()} positions."
        )
    ranks = data[rank_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(ranks.to_numpy(dtype=float)).all() or not ranks.gt(0).all().all():
        raise ValueError("Rank columns must contain finite positive values, with no missing ranks.")

    rows = []
    for position, players in data.groupby("position", sort=True):
        group_ranks = ranks.loc[players.index]
        row = {"position": position, "n": len(players)}
        for model in SCOUT_MODELS:
            # Spearman uses average ranks for ties; never break ties or rank by row order.
            # A constant vector has undefined correlation, not zero agreement.
            if group_ranks[model].nunique() < 2 or group_ranks["draft_rank"].nunique() < 2:
                row[model] = float("nan")
            else:
                row[model] = group_ranks[model].corr(group_ranks["draft_rank"], method="spearman")
        rows.append(row)
    return pd.DataFrame(rows).set_index("position")


def plot_scout_comparison(path, output):
    table = scout_comparison_table(pd.read_csv(path))
    values = table[list(SCOUT_MODELS)].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, 6.8), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#E5E7EB")
    heatmap = ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect="auto")
    ax.set_xticks(range(len(SCOUT_MODELS)), labels=list(SCOUT_MODELS.values()), fontsize=11)
    ax.set_yticks(range(len(table)),
                  labels=[f"{position} (n={int(n)})" for position, n in table["n"].items()],
                  fontsize=11)
    ax.set(title="Agreement with NFL Draft Order by Position (2024)", ylabel="Position")
    ax.set_title(ax.get_title(), fontsize=14, pad=16)
    ax.tick_params(axis="both", length=0, pad=10)
    ax.set_xticks(np.arange(len(SCOUT_MODELS) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(table) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row in range(len(table)):
        for column in range(len(SCOUT_MODELS)):
            value = values[row, column]
            label = "N/A" if pd.isna(value) else f"{value:.2f}"
            color = "white" if pd.notna(value) and abs(value) >= 0.6 else "#202020"
            ax.text(column, row, label, ha="center", va="center", color=color, fontsize=12)
    colorbar = fig.colorbar(heatmap, ax=ax, ticks=[-1, -0.5, 0, 0.5, 1], pad=0.04)
    colorbar.set_label("Spearman rank correlation", labelpad=12)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Validated 2024 scout comparison: 231 players, 8 positions; no missing ranks or duplicate players.")
    print(table.rename(columns=SCOUT_MODELS).to_string(float_format=lambda value: f"{value:.4f}",
                                                     na_rep="N/A"))
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        help="CSV columns: year, method, top_k, successful_in_top_k.")
    parser.add_argument("--importance", type=Path,
                        help="CSV columns: model, feature, importance, and optional position.")
    parser.add_argument("--scout-comparison", type=Path,
                        help="2024 CSV: year, position, name, draft_rank, tree_rank, logistic_rank, cole_rank.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if not (args.comparison or args.importance or args.scout_comparison):
        parser.error("Pass --comparison, --importance, and/or --scout-comparison.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.comparison:
        plot_comparison(args.comparison, args.output_dir / "model_vs_draft_order.png", args.top_k)
    if args.importance:
        plot_importance(args.importance, args.output_dir / "feature_importance.png")
    if args.scout_comparison:
        plot_scout_comparison(args.scout_comparison, args.output_dir / "scout_comparison_2024.png")


if __name__ == "__main__":
    main()
