from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


CONDITIONS_ORDER = [
    "clean",
    "brightness_low",
    "brightness_high",
    "blur_5",
    "blur_9",
    "jpeg_30",
    "jpeg_10",
]

TRANSFORM_CONDITIONS = CONDITIONS_ORDER[1:]


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_method(method: str) -> str:
    m = (method or "").strip().lower()
    return m


def extract_condition(pair_id: str) -> str | None:
    for cond in TRANSFORM_CONDITIONS:
        if f"__{cond}__" in pair_id:
            return cond
    return None


def mean_inlier_ratio_by_method_baseline(metrics_csv: Path) -> dict[str, float]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = normalize_method(row.get("method", ""))
            if not method:
                continue
            ratio = to_float(row.get("inlier_ratio", "0"))
            sums[method] = sums.get(method, 0.0) + ratio
            counts[method] = counts.get(method, 0) + 1

    return {m: (sums[m] / max(counts[m], 1)) for m in sums}


def mean_inlier_ratio_by_method_condition(robustness_csv: Path) -> dict[str, dict[str, float]]:
    sums: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}

    with robustness_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = normalize_method(row.get("method", ""))
            if not method:
                continue

            pair_id = row.get("pair_id", "")
            cond = extract_condition(pair_id)
            if cond is None:
                continue

            ratio = to_float(row.get("inlier_ratio", "0"))
            sums.setdefault(method, {})[cond] = sums.setdefault(method, {}).get(cond, 0.0) + ratio
            counts.setdefault(method, {})[cond] = counts.setdefault(method, {}).get(cond, 0) + 1

    out: dict[str, dict[str, float]] = {}
    for method in sums:
        out[method] = {}
        for cond in sums[method]:
            out[method][cond] = sums[method][cond] / max(counts[method].get(cond, 0), 1)
    return out


def build_series(
    baseline_means: dict[str, float],
    robustness_means: dict[str, dict[str, float]],
) -> dict[str, list[float]]:
    methods = sorted(set(baseline_means.keys()).union(robustness_means.keys()))
    series: dict[str, list[float]] = {}

    for method in methods:
        vals: list[float] = []
        vals.append(baseline_means.get(method, float("nan")))
        for cond in TRANSFORM_CONDITIONS:
            vals.append(robustness_means.get(method, {}).get(cond, float("nan")))
        series[method] = vals

    return series


def plot_robustness(series: dict[str, list[float]], output_path: Path) -> None:
    x = list(range(len(CONDITIONS_ORDER)))

    plt.figure(figsize=(10.5, 5.2))
    color_map = {
        "sift": "#4C78A8",
        "superglue": "#F58518",
    }
    label_map = {
        "sift": "SIFT",
        "superglue": "SuperGlue",
    }

    for method, y in series.items():
        plt.plot(
            x,
            y,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=color_map.get(method, None),
            label=label_map.get(method, method),
        )

    plt.xticks(x, CONDITIONS_ORDER, rotation=20)
    plt.ylabel("Avg Inlier Ratio")
    plt.xlabel("Condition")
    plt.title("Robustness Comparison: Avg Inlier Ratio vs Condition")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot robustness comparison (Avg Inlier Ratio) for SIFT and SuperGlue."
    )
    parser.add_argument("--baseline_csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--robustness_csv", type=Path, default=Path("results/metrics_robustness.csv"))
    parser.add_argument(
        "--output_plot",
        type=Path,
        default=Path("results/plots/robustness_inlier_ratio.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_means = mean_inlier_ratio_by_method_baseline(args.baseline_csv)
    robustness_means = mean_inlier_ratio_by_method_condition(args.robustness_csv)

    if not baseline_means:
        raise RuntimeError("No baseline rows found")
    if not robustness_means:
        raise RuntimeError("No robustness rows found")

    series = build_series(baseline_means, robustness_means)
    plot_robustness(series, args.output_plot)
    print(f"Saved plot: {args.output_plot}")


if __name__ == "__main__":
    main()
