from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def compute_method_averages(metrics_csv: Path) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, float]] = {}

    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"method", "total_matches", "inliers", "inlier_ratio"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns in CSV: {sorted(missing)}")

        for row in reader:
            method = (row.get("method") or "").strip().lower()
            if not method:
                continue

            agg = grouped.setdefault(
                method,
                {
                    "count": 0.0,
                    "sum_total_matches": 0.0,
                    "sum_inliers": 0.0,
                    "sum_inlier_ratio": 0.0,
                },
            )

            agg["count"] += 1.0
            agg["sum_total_matches"] += to_float(row.get("total_matches", "0"))
            agg["sum_inliers"] += to_float(row.get("inliers", "0"))
            agg["sum_inlier_ratio"] += to_float(row.get("inlier_ratio", "0"))

    averages: dict[str, dict[str, float]] = {}
    for method, agg in grouped.items():
        n = max(agg["count"], 1.0)
        averages[method] = {
            "avg_matches": agg["sum_total_matches"] / n,
            "avg_inliers": agg["sum_inliers"] / n,
            "avg_inlier_ratio": agg["sum_inlier_ratio"] / n,
        }

    return averages


def make_grouped_figure(averages: dict[str, dict[str, float]], output_path: Path) -> None:
    methods_order = [m for m in ["sift", "superpoint_nn", "superglue"] if m in averages]
    if len(methods_order) < 2:
        methods_order = sorted(averages.keys())

    label_map = {
        "sift": "SIFT",
        "superpoint_nn": "SuperPoint+NN",
        "superglue": "SuperGlue",
    }
    color_map = {
        "sift": "#4C78A8",
        "superpoint_nn": "#54A24B",
        "superglue": "#F58518",
    }

    labels = [label_map.get(m, m) for m in methods_order]
    colors = [color_map.get(m, "#999999") for m in methods_order]

    avg_inlier_ratio = [averages[m]["avg_inlier_ratio"] for m in methods_order]
    avg_inliers = [averages[m]["avg_inliers"] for m in methods_order]
    avg_matches = [averages[m]["avg_matches"] for m in methods_order]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.suptitle("Baseline Overall Comparison", fontsize=14, fontweight="bold")

    axes[0].bar(labels, avg_inlier_ratio, color=colors)
    axes[0].set_title("Avg Inlier Ratio")
    axes[0].set_ylabel("Value")
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    axes[1].bar(labels, avg_inliers, color=colors)
    axes[1].set_title("Avg Inliers")
    axes[1].set_ylabel("Count")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    axes[2].bar(labels, avg_matches, color=colors)
    axes[2].set_title("Avg Matches")
    axes[2].set_ylabel("Count")
    axes[2].grid(axis="y", linestyle="--", alpha=0.3)

    for ax in axes:
        for bar in ax.patches:
            y = bar.get_height()
            ax.annotate(
                f"{y:.3f}" if y < 10 else f"{y:.1f}",
                (bar.get_x() + bar.get_width() / 2, y),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
            )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create baseline comparison plots from metrics.csv")
    parser.add_argument("--input_csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument(
        "--output_plot",
        type=Path,
        default=Path("results/plots/baseline_overall_comparison.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    averages = compute_method_averages(args.input_csv)
    if not averages:
        raise RuntimeError("No rows found in metrics CSV")

    make_grouped_figure(averages, args.output_plot)
    print(f"Saved plot: {args.output_plot}")


if __name__ == "__main__":
    main()
