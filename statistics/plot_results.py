"""Plot test-set comparisons, feature importance, and annual scout rank agreement."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter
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


def plot_test_precision(path, output):
    """Plot the exported full-class test hits divided by the CSV's k (20)."""
    models = {
        "tree_proba_top_k_hits": "Tree",
        "logistic_proba_top_k_hits": "Logistic Regression",
        "scout_score_top_k_hits": "Draft Order",
    }
    data = pd.read_csv(path)
    required = ["year", "k", *models]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing test precision columns: {', '.join(sorted(missing))}.")
    data = data[required].apply(pd.to_numeric, errors="coerce").sort_values("year")
    if data["year"].tolist() != [2018, 2019] or not data["k"].eq(20).all():
        raise ValueError("Supply exactly one row each for 2018 and 2019, with k=20.")
    hits = data[list(models)]
    if (not np.isfinite(hits.to_numpy(dtype=float)).all()
            or not hits.ge(0).all().all() or not hits.le(data["k"], axis=0).all().all()
            or not hits.mod(1).eq(0).all().all()):
        raise ValueError("Top-k hits must be finite integer counts between 0 and k.")
    precision = hits.div(data["k"], axis=0)
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    x = np.arange(len(data))
    width = 0.23
    for i, (column, label) in enumerate(models.items()):
        bars = ax.bar(x + (i - 1) * width, precision[column], width=width,
                      label=label, color=["#3574A6", "#278A83", "#D68A35"][i])
        ax.bar_label(bars, labels=[f"{int(hit)}/{int(k)}" for hit, k in zip(hits[column], data["k"])],
                     padding=4, fontsize=11)
    ax.set_xticks(x, labels=data["year"].astype(int).astype(str))
    ax.set(xlabel="Draft year", ylabel="Precision@20", ylim=(0, 1))
    ax.set_title("Test-set Precision@20 (2018\u20132019)", fontsize=15, pad=46)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    report = precision.rename(columns=models).set_axis(data["year"].astype(int), axis="index")
    print(report.to_string(float_format=lambda value: f"{value:.0%}"))
    print(f"Saved {output}")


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


def plot_position_importance(path, output_dir):
    """Plot top-five tree importances and signed logistic coefficients by position."""
    data = pd.read_csv(path)
    positions = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "ST"]
    metrics = ["tree_importance", "logistic_coefficient"]
    missing = set(["position", "feature", *metrics]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing position importance columns: {', '.join(sorted(missing))}.")
    if data[["position", "feature"]].isna().any().any() or data["feature"].str.strip().eq("").any():
        raise ValueError("Feature names and positions must not be missing or blank.")
    counts = data.groupby("position")["feature"].nunique()
    if (set(counts.index) != set(positions) or not counts.eq(32).all()
            or data.duplicated(["position", "feature"]).any()):
        raise ValueError("Expected exactly 9 positions, each with 32 unique feature rows.")
    data[metrics] = data[metrics].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(data[metrics].to_numpy(dtype=float)).all() or data["tree_importance"].lt(0).any():
        raise ValueError("Importances/coefficients must be finite; tree importances must be nonnegative.")
    print("Validated feature importance: 9 positions x 32 features = 288 rows; no duplicates or missing values.")
    configurations = [
        ("tree_importance", "Top 5 Tree Features by Position",
         "Ranked by tree importance; largest first.", "Tree feature importance",
         "tree_top5_features_by_position.png"),
        ("logistic_coefficient", "Top 5 Logistic Regression Features by Position",
         "Selected by absolute coefficient; signed values shown. Blue = positive; orange = negative.",
         "Logistic regression coefficient", "logistic_top5_features_by_position.png"),
    ]
    for metric, title, subtitle, xlabel, filename in configurations:
        signed = metric == "logistic_coefficient"
        fig, axes = plt.subplots(3, 3, figsize=(18, 11.5), layout="constrained")
        fig.suptitle(f"{title}\n{subtitle}", fontsize=16)
        for ax, position in zip(axes.flat, positions):
            group = data.loc[data["position"].eq(position)]
            selection = group[metric].abs() if signed else group[metric]
            top = group.assign(_selection=selection).sort_values(
                ["_selection", "feature"], ascending=[False, True]).head(5)
            colors = ["#D68A35" if signed and value < 0 else "#3574A6" for value in top[metric]]
            bars = ax.barh(np.arange(5), top[metric], color=colors, height=0.66)
            ax.set_yticks(np.arange(5), labels=top["feature"], fontsize=10.5)
            ax.invert_yaxis()
            ax.bar_label(bars, labels=[f"{value:+.3f}" if signed else f"{value:.3f}"
                                      for value in top[metric]], padding=4, fontsize=10)
            limit = max(top[metric].abs().max(), 0.01) * 1.35
            ax.set_xlim((-limit if signed else 0), limit)
            if signed:
                ax.axvline(0, color="#333333", linewidth=1)
            ax.set(title=position, xlabel=xlabel)
            ax.set_title(position, fontsize=13, fontweight="bold")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="x", labelsize=10)
            ax.tick_params(axis="y", length=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.2)
            ax.spines[["top", "right", "left"]].set_visible(False)
        fig.supxlabel("Panels use independent x-axis scales.", fontsize=10)
        output = output_dir / filename
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {output}")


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
    parser.add_argument("--test-precision", type=Path,
                        help="Full-class 2018/2019 comparison CSV with k=20 and model top-k hit counts.")
    parser.add_argument("--importance", type=Path,
                        help="CSV columns: model, feature, importance, and optional position.")
    parser.add_argument("--position-importance", type=Path,
                        help="9-position CSV: position, feature, tree_importance, logistic_coefficient.")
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
    if not (args.comparison or args.test_precision or args.importance or args.position_importance
            or args.scout_comparison or args.scout_comparison_multiyear):
        parser.error("Pass --comparison, --test-precision, --importance, --position-importance, "
                     "--scout-comparison, or --scout-comparison-multiyear.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.comparison:
        plot_comparison(args.comparison, args.output_dir / "model_vs_draft_order.png", args.top_k)
    if args.test_precision:
        plot_test_precision(args.test_precision, args.output_dir / "test_precision_at_20.png")
    if args.importance:
        plot_importance(args.importance, args.output_dir / "feature_importance.png")
    if args.position_importance:
        plot_position_importance(args.position_importance, args.output_dir)
    if args.scout_comparison:
        plot_scout_comparison(args.scout_comparison, args.output_dir / "scout_comparison_2024.png")
    if args.scout_comparison_multiyear:
        plot_scout_comparison_multiyear(args.scout_comparison_multiyear, args.output_dir, args.scout_reference)


if __name__ == "__main__":
    main()
