from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "y"}


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def summarize(metrics_csv: Path, output_csv: Path | None = None) -> list[dict[str, str]]:
    grouped: dict[str, dict[str, float]] = {}

    with metrics_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "method",
            "total_matches",
            "inliers",
            "inlier_ratio",
            "homography_success",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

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
                    "sum_success": 0.0,
                },
            )

            agg["count"] += 1.0
            agg["sum_total_matches"] += to_float(row.get("total_matches", "0"))
            agg["sum_inliers"] += to_float(row.get("inliers", "0"))
            agg["sum_inlier_ratio"] += to_float(row.get("inlier_ratio", "0"))
            agg["sum_success"] += 1.0 if parse_bool(row.get("homography_success", "False")) else 0.0

    summary_rows: list[dict[str, str]] = []
    for method in sorted(grouped.keys()):
        agg = grouped[method]
        n = max(agg["count"], 1.0)
        avg_matches = agg["sum_total_matches"] / n
        avg_inliers = agg["sum_inliers"] / n
        avg_inlier_ratio = agg["sum_inlier_ratio"] / n
        success_rate = agg["sum_success"] / n

        summary_rows.append(
            {
                "Method": method,
                "Avg Matches": f"{avg_matches:.4f}",
                "Avg Inliers": f"{avg_inliers:.4f}",
                "Avg Inlier Ratio": f"{avg_inlier_ratio:.6f}",
                "Success Rate": f"{success_rate:.6f}",
            }
        )

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "Method",
                    "Avg Matches",
                    "Avg Inliers",
                    "Avg Inlier Ratio",
                    "Success Rate",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    return summary_rows


def print_table(rows: list[dict[str, str]]) -> None:
    headers = ["Method", "Avg Matches", "Avg Inliers", "Avg Inlier Ratio", "Success Rate"]
    widths = {h: len(h) for h in headers}

    for row in rows:
        for h in headers:
            widths[h] = max(widths[h], len(row[h]))

    header_line = " | ".join(h.ljust(widths[h]) for h in headers)
    separator_line = "-+-".join("-" * widths[h] for h in headers)
    print(header_line)
    print(separator_line)
    for row in rows:
        print(" | ".join(row[h].ljust(widths[h]) for h in headers))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize per-method metrics from results/metrics.csv")
    parser.add_argument("--input_csv", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--output_csv", type=Path, default=Path("results/summary_metrics.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_rows = summarize(args.input_csv, args.output_csv)
    if not summary_rows:
        raise RuntimeError("No rows found to summarize")

    print_table(summary_rows)
    print(f"\nSaved summary CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
