"""Plot test-set comparisons, feature importance, and annual scout rank agreement."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from compare_rankings import EXPECTED_COUNTS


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
CORRELATION_COLUMNS = {model: model.replace("_rank", "_spearman") for model in SCOUT_MODELS}


def scout_comparison_table(data, year=2024, expected_count=231):
    """Validate one annual cohort and compare supplied ranks within each position."""
    rank_columns = ["draft_rank", *SCOUT_MODELS]
    required = ["year", "position", "name", *rank_columns]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing scout comparison columns: {', '.join(sorted(missing))}.")
    if not pd.to_numeric(data["year"], errors="coerce").eq(year).all():
        raise ValueError(f"Scout comparison requires only year {year}, with no missing years.")
    for column in ["position", "name"]:
        if data[column].isna().any() or data[column].str.strip().eq("").any():
            raise ValueError(f"Scout comparison contains missing or blank {column} values.")
    if "player_id" in data:
        identities = data["player_id"].astype("string").str.strip()
        if identities.isna().any() or identities.eq("").any():
            raise ValueError("Missing player IDs in scout comparison.")
    else:
        identities = data["name"].str.strip().str.casefold()
    if identities.duplicated().any():
        duplicates = data.loc[identities.duplicated(keep=False), "name"].unique()
        raise ValueError(f"Duplicate players in scout comparison: {', '.join(duplicates)}.")
    if "draft_pick" in data and (data["draft_pick"].isna().any()
                                 or data["draft_pick"].duplicated().any()):
        raise ValueError(f"Missing or duplicate actual draft picks for {year}.")
    if len(data) != expected_count or data["position"].nunique() != 8:
        raise ValueError(
            f"Expected {expected_count} players and 8 positions for {year}; "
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
    draw_scout_heatmap(table, output, "Agreement with NFL Draft Order by Position (2024)")
    print("Validated 2024 scout comparison: 231 players, 8 positions; no missing ranks or duplicate players.")
    print(table.rename(columns=SCOUT_MODELS).to_string(float_format=lambda value: f"{value:.4f}",
                                                     na_rep="N/A"))
    print(f"Saved {output}")


def draw_scout_heatmap(table, output, title, valid_years=None):
    """Share the exact same palette and -1/0/1 normalization across both plots."""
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
    ax.set(title=title, ylabel="Position")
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
            if valid_years is not None and valid_years.iloc[row, column] < 5:
                label += f"\n({int(valid_years.iloc[row, column])}/5 years)"
            color = "white" if pd.notna(value) and abs(value) >= 0.6 else "#202020"
            ax.text(column, row, label, ha="center", va="center", color=color, fontsize=12)
    colorbar = fig.colorbar(heatmap, ax=ax, ticks=[-1, -0.5, 0, 0.5, 1], pad=0.04)
    colorbar.set_label("Spearman rank correlation" if valid_years is None
                       else "Mean annual Spearman correlation", labelpad=12)
    if valid_years is not None:
        fig.supxlabel("Equal weight per year; n = total matched drafted players. "
                      "Cells with fewer than 5 valid years show the count.", fontsize=9)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def annual_scout_comparison_table(data):
    """Calculate each year/position independently; do not pool annual ranks."""
    if set(data["year"].unique()) != set(EXPECTED_COUNTS):
        raise ValueError("The five-year comparison requires exactly 2020 through 2024.")
    tables = []
    for year, count in EXPECTED_COUNTS.items():
        table = scout_comparison_table(data.loc[data["year"].eq(year)], year, count).reset_index()
        table.insert(0, "year", year)
        tables.append(table)
    return pd.concat(tables, ignore_index=True).rename(columns=CORRELATION_COLUMNS)


def mean_annual_scout_comparison(annual):
    if annual.duplicated(["year", "position"]).any():
        raise ValueError("Each year/position must have exactly one annual coefficient row.")
    columns = list(CORRELATION_COLUMNS.values())
    groups = annual.groupby("position", sort=True)
    # Each row is one year, so mean() weights years equally, not by cohort size.
    means = groups[columns].mean()
    valid = groups[columns].count()
    summary = groups["n"].sum().to_frame().join(means)
    for column in columns:
        summary[column.replace("_spearman", "_valid_years")] = valid[column]
    return summary, valid


def plot_scout_comparison_multiyear(path, output_dir, reference):
    data = pd.read_csv(path)
    annual = annual_scout_comparison_table(data)
    old = scout_comparison_table(pd.read_csv(reference))
    new = annual.loc[annual["year"].eq(2024)].set_index("position")
    new_values = new[list(CORRELATION_COLUMNS.values())].to_numpy()
    old_values = old.loc[new.index, list(SCOUT_MODELS)].to_numpy()
    if (not new["n"].equals(old.loc[new.index, "n"])
            or not np.array_equal(new_values.round(2), old_values.round(2), equal_nan=True)):
        raise ValueError("2024 does not match the existing comparison at two decimals; "
                         "check cohort identities, filtering, and score ranks before plotting.")
    print("2024: all 24 coefficients match the existing comparison at two decimals.")
    summary, valid = mean_annual_scout_comparison(annual)
    annual_path = output_dir / "scout_comparison_annual_2020_2024.csv"
    summary_path = output_dir / "scout_comparison_mean_2020_2024.csv"
    image_path = output_dir / "scout_comparison_2020_2024.png"
    annual.to_csv(annual_path, index=False, na_rep="N/A")
    summary.to_csv(summary_path, index_label="position", na_rep="N/A")
    draw_scout_heatmap(
        summary.rename(columns={value: key for key, value in CORRELATION_COLUMNS.items()}),
        image_path,
        "Agreement with NFL Draft Order by Position (2020\u20132024)\n"
        "Mean Annual Spearman Correlation", valid_years=valid)
    print(summary.to_string(float_format=lambda value: f"{value:.4f}", na_rep="N/A"))
    for output in [annual_path, summary_path, image_path]:
        print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        help="CSV columns: year, method, top_k, successful_in_top_k.")
    parser.add_argument("--importance", type=Path,
                        help="CSV columns: model, feature, importance, and optional position.")
    parser.add_argument("--scout-comparison", type=Path,
                        help="2024 CSV: year, position, name, draft_rank, tree_rank, logistic_rank, cole_rank.")
    parser.add_argument("--scout-comparison-multiyear", type=Path,
                        help="Verified player comparison CSV covering 2020-2024.")
    parser.add_argument("--scout-reference", type=Path,
                        default=Path(__file__).with_name("comparison_2024.csv"),
                        help="Existing 2024 comparison used to check all 24 correlations.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if not (args.comparison or args.importance or args.scout_comparison or args.scout_comparison_multiyear):
        parser.error("Pass --comparison, --importance, --scout-comparison, or --scout-comparison-multiyear.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.comparison:
        plot_comparison(args.comparison, args.output_dir / "model_vs_draft_order.png", args.top_k)
    if args.importance:
        plot_importance(args.importance, args.output_dir / "feature_importance.png")
    if args.scout_comparison:
        plot_scout_comparison(args.scout_comparison, args.output_dir / "scout_comparison_2024.png")
    if args.scout_comparison_multiyear:
        plot_scout_comparison_multiyear(args.scout_comparison_multiyear, args.output_dir, args.scout_reference)


if __name__ == "__main__":
    main()
