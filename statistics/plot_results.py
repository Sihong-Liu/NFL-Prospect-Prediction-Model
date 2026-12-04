"""Plot Cole's test-set comparison and Kevin's feature importance exports."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        help="CSV columns: year, method, top_k, successful_in_top_k.")
    parser.add_argument("--importance", type=Path,
                        help="CSV columns: model, feature, importance, and optional position.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if not (args.comparison or args.importance):
        parser.error("Pass --comparison, --importance, or both.")
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.comparison:
        plot_comparison(args.comparison, args.output_dir / "model_vs_draft_order.png", args.top_k)
    if args.importance:
        plot_importance(args.importance, args.output_dir / "feature_importance.png")


if __name__ == "__main__":
    main()
