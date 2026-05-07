from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


GROUPS = ["clean", "blur", "illumination", "compression"]
METHODS = ["sift", "superglue"]


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_method(method: str) -> str:
    return (method or "").strip().lower()


def robust_group_from_pair_id(pair_id: str) -> str | None:
    pid = pair_id or ""
    if "__blur_" in pid:
        return "blur"
    if "__brightness_" in pid:
        return "illumination"
    if "__jpeg_" in pid:
        return "compression"
    return None


def load_clean_data(metrics_csv: Path) -> dict[str, list[float]]:
    out = {m: [] for m in METHODS}
    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = normalize_method(row.get("method", ""))
            if method not in out:
                continue
            out[method].append(to_float(row.get("inlier_ratio", "0")))
    return out


def load_robust_grouped_data(metrics_robustness_csv: Path) -> dict[str, dict[str, list[float]]]:
    out = {m: {"blur": [], "illumination": [], "compression": []} for m in METHODS}
    with metrics_robustness_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = normalize_method(row.get("method", ""))
            if method not in out:
                continue
            group = robust_group_from_pair_id(row.get("pair_id", ""))
            if group is None:
                continue
            out[method][group].append(to_float(row.get("inlier_ratio", "0")))
    return out


def plot_boxplot(
    clean_data: dict[str, list[float]],
    robust_data: dict[str, dict[str, list[float]]],
    output_path: Path,
) -> None:
    colors = {
        "clean": "#54A24B",
        "blur": "#4C78A8",
        "illumination": "#F58518",
        "compression": "#E45756",
    }

    fig, ax = plt.subplots(figsize=(10.8, 5.8))

    base_positions = {"sift": 1.0, "superglue": 2.0}
    offsets = {
        "clean": -0.27,
        "blur": -0.09,
        "illumination": 0.09,
        "compression": 0.27,
    }

    width = 0.14
    legend_handles = []

    for group in GROUPS:
        for method in METHODS:
            if group == "clean":
                values = clean_data.get(method, [])
            else:
                values = robust_data.get(method, {}).get(group, [])

            if not values:
                continue

            pos = base_positions[method] + offsets[group]
            bp = ax.boxplot(
                values,
                positions=[pos],
                widths=width,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "black", "linewidth": 1.2},
                whiskerprops={"linewidth": 1.0},
                capprops={"linewidth": 1.0},
            )

            for box in bp["boxes"]:
                box.set(facecolor=colors[group], alpha=0.75, edgecolor="#222222", linewidth=0.9)

        legend_handles.append(mpatches.Patch(color=colors[group], label=group.capitalize()))

    ax.set_xticks([base_positions["sift"], base_positions["superglue"]])
    ax.set_xticklabels(["SIFT", "SuperGlue"])
    ax.set_xlabel("Method")
    ax.set_ylabel("Inlier Ratio")
    ax.set_title("Stability Plot: Inlier Ratio Distribution by Method and Condition Group")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(handles=legend_handles, title="Condition Group", loc="best")

    ax.set_xlim(0.5, 2.5)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create stability box plot for inlier ratio.")
    parser.add_argument("--baseline_csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--robustness_csv", type=Path, default=Path("results/metrics_robustness.csv"))
    parser.add_argument(
        "--output_plot",
        type=Path,
        default=Path("results/plots/stability_inlier_ratio_boxplot.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    clean_data = load_clean_data(args.baseline_csv)
    robust_data = load_robust_grouped_data(args.robustness_csv)

    has_any = any(clean_data.get(m) for m in METHODS) or any(
        robust_data.get(m, {}).get(g) for m in METHODS for g in ["blur", "illumination", "compression"]
    )
    if not has_any:
        raise RuntimeError("No data found to plot")

    plot_boxplot(clean_data, robust_data, args.output_plot)
    print(f"Saved plot: {args.output_plot}")


if __name__ == "__main__":
    main()
