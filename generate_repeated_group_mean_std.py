import argparse
import csv
import os
import statistics
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple


METRICS = ["macro_f1", "micro_f1", "samples_f1", "precision", "recall", "best_threshold"]


def read_csv_rows(path: str) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def agg_mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def list_seed_dirs(base_output_dir: str) -> List[str]:
    run_dirs: List[str] = []
    for name in sorted(os.listdir(base_output_dir)):
        path = os.path.join(base_output_dir, name)
        if os.path.isdir(path) and name.startswith("seed_"):
            run_dirs.append(path)
    return run_dirs


def aggregate_table(
    run_dirs: Iterable[str],
    relative_csv_path: str,
    key_fields: Sequence[str],
    out_csv: str,
) -> None:
    grouped = defaultdict(lambda: defaultdict(list))

    for run_dir in run_dirs:
        csv_path = os.path.join(run_dir, relative_csv_path)
        if not os.path.exists(csv_path):
            continue
        rows = read_csv_rows(csv_path)
        for row in rows:
            key = tuple(row[field] for field in key_fields)
            for metric in METRICS:
                val = row.get(metric, "")
                if val != "":
                    grouped[key][metric].append(float(val))

    fieldnames = list(key_fields) + ["n_runs"]
    for metric in METRICS:
        fieldnames.extend([f"{metric}_mean", f"{metric}_std"])

    out_rows = []
    for key, metric_map in grouped.items():
        row = {field: key[idx] for idx, field in enumerate(key_fields)}
        row["n_runs"] = len(metric_map.get("macro_f1", []))
        for metric in METRICS:
            m, s = agg_mean_std(metric_map.get(metric, []))
            row[f"{metric}_mean"] = m
            row[f"{metric}_std"] = s
        out_rows.append(row)

    out_rows.sort(key=lambda x: tuple(x[field] for field in key_fields))

    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate repeated-run bio_type and label-independent summaries into mean±std tables."
    )
    parser.add_argument(
        "--base-output-dir",
        type=str,
        default="outputs/repeated_runs",
        help="Base directory containing seed_xx outputs.",
    )
    parser.add_argument(
        "--bio-type-summary-file",
        type=str,
        default="outputs/repeated_runs/bio_type_mean_std.csv",
        help="Output CSV path for bio_type mean±std summary.",
    )
    parser.add_argument(
        "--label-independent-summary-file",
        type=str,
        default="outputs/repeated_runs/label_independent_mean_std.csv",
        help="Output CSV path for label-independent mean±std summary.",
    )
    args = parser.parse_args()

    run_dirs = list_seed_dirs(args.base_output_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No seed_xx subdirectories found under: {args.base_output_dir}")

    aggregate_table(
        run_dirs=run_dirs,
        relative_csv_path="summaries/all_routes_bio_type_summary.csv",
        key_fields=["route", "group_name", "train_style", "num_labels"],
        out_csv=args.bio_type_summary_file,
    )

    aggregate_table(
        run_dirs=run_dirs,
        relative_csv_path="summaries/all_routes_label_independent_summary.csv",
        key_fields=["route", "label_idx_local", "y_label_name"],
        out_csv=args.label_independent_summary_file,
    )

    print(f"[INFO] Used {len(run_dirs)} runs from {args.base_output_dir}")
    print(f"[INFO] Saved bio_type summary: {args.bio_type_summary_file}")
    print(f"[INFO] Saved label_independent summary: {args.label_independent_summary_file}")


if __name__ == "__main__":
    main()
