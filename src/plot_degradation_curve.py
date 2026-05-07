from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


CONDITIONS = ["blur_5", "blur_9", "jpeg_30", "jpeg_10"]
METHODS = ["sift", "superglue"]


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_method(method: str) -> str:
    return (method or "").strip().lower()


def extract_condition(pair_id: str) -> str | None:
    for cond in CONDITIONS:
        if f"__{cond}__" in (pair_id or ""):
            return cond
    return None


def compute_means(robustness_csv: Path) -> dict[str, dict[str, float]]:
    sums: dict[str, dict[str, float]] = {m: {c: 0.0 for c in CONDITIONS} for m in METHODS}
    counts: dict[str, dict[str, int]] = {m: {c: 0 for c in CONDITIONS} for m in METHODS}

    with robustness_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = normalize_method(row.get("method", ""))
            if method not in METHODS:
                continue

            cond = extract_condition(row.get("pair_id", ""))
            if cond is None:
                continue

            ratio = to_float(row.get("inlier_ratio", "0"))
            sums[method][cond] += ratio
            counts[method][cond] += 1

    means: dict[str, dict[str, float]] = {m: {} for m in METHODS}
    for method in METHODS:
        for cond in CONDITIONS:
            n = counts[method][cond]
            means[method][cond] = sums[method][cond] / n if n > 0 else float("nan")
    return means


def plot_curve(means: dict[str, dict[str, float]], output_plot: Path) -> None:
    x = list(range(len(CONDITIONS)))
    color_map = {"sift": "#4C78A8", "superglue": "#F58518"}
    label_map = {"sift": "SIFT", "superglue": "SuperGlue"}

    plt.figure(figsize=(9.4, 5.0))
    for method in METHODS:
        y = [means[method][c] for c in CONDITIONS]
        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2.3,
            markersize=6,
            color=color_map[method],
            label=label_map[method],
        )

    plt.xticks(x, CONDITIONS)
    plt.xlabel("Increasing Distortion Level")
    plt.ylabel("Inlier Ratio")
    plt.title("Degradation Curve: How Fast Matching Performance Breaks")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend()

    # Visual split between blur and compression regimes.
    plt.axvline(x=1.5, color="#666666", linestyle=":", linewidth=1)
    ymin, ymax = plt.ylim()
    plt.text(0.5, ymax - 0.03 * (ymax - ymin), "Blur", ha="center", va="top", fontsize=9)
    plt.text(2.5, ymax - 0.03 * (ymax - ymin), "JPEG Compression", ha="center", va="top", fontsize=9)

    plt.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_plot, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create degradation curve plot from robustness metrics")
    parser.add_argument("--robustness_csv", type=Path, default=Path("results/metrics_robustness.csv"))
    parser.add_argument("--output_plot", type=Path, default=Path("results/plots/degradation_curve_inlier_ratio.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    means = compute_means(args.robustness_csv)
    plot_curve(means, args.output_plot)
    print(f"Saved plot: {args.output_plot}")


if __name__ == "__main__":
    main()
