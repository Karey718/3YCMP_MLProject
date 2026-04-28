import argparse
import csv
import os
import statistics
import subprocess
import sys
from collections import defaultdict


def run_once(seed: int, output_dir: str):
    cmd = [
        sys.executable,
        "run_all_routes.py",
        "--seed", str(seed),
        "--deterministic",
        "--output-dir", output_dir,
    ]
    subprocess.run(cmd, check=True)


def read_overall_csv(path: str):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def agg_mean_std(values):
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def aggregate(run_dirs, out_csv):
    grouped = defaultdict(lambda: defaultdict(list))

    for run_dir in run_dirs:
        csv_path = os.path.join(run_dir, "summaries", "all_routes_overall_comparison.csv")
        rows = read_overall_csv(csv_path)
        for row in rows:
            key = (row["route"], row["train_style"], row["scope"])
            for metric in ["macro_f1", "micro_f1", "samples_f1", "precision", "recall", "best_threshold"]:
                if row.get(metric, "") != "":
                    grouped[key][metric].append(float(row[metric]))

    fieldnames = [
        "route", "train_style", "scope", "n_runs",
        "macro_f1_mean", "macro_f1_std",
        "micro_f1_mean", "micro_f1_std",
        "samples_f1_mean", "samples_f1_std",
        "precision_mean", "precision_std",
        "recall_mean", "recall_std",
        "best_threshold_mean", "best_threshold_std",
    ]

    out_rows = []
    for (route, train_style, scope), metric_map in grouped.items():
        row = {
            "route": route,
            "train_style": train_style,
            "scope": scope,
            "n_runs": len(metric_map.get("macro_f1", [])),
        }
        for metric in ["macro_f1", "micro_f1", "samples_f1", "precision", "recall", "best_threshold"]:
            m, s = agg_mean_std(metric_map.get(metric, []))
            row[f"{metric}_mean"] = m
            row[f"{metric}_std"] = s
        out_rows.append(row)

    out_rows.sort(key=lambda x: (x["train_style"], -x["macro_f1_mean"], -x["micro_f1_mean"]))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)



def main():
    parser = argparse.ArgumentParser(description="Run all routes repeatedly and summarize mean±std.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="Seed list for repeated runs.")
    parser.add_argument("--base-output-dir", type=str, default="outputs/repeated_runs", help="Directory for repeated run outputs.")
    parser.add_argument("--summary-file", type=str, default="outputs/repeated_runs/overall_mean_std.csv", help="Path for aggregated mean±std csv.")
    args = parser.parse_args()

    os.makedirs(args.base_output_dir, exist_ok=True)

    run_dirs = []
    for seed in args.seeds:
        out_dir = os.path.join(args.base_output_dir, f"seed_{seed}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"[INFO] Running seed={seed}, output_dir={out_dir}")
        run_once(seed=seed, output_dir=out_dir)
        run_dirs.append(out_dir)

    summary_dir = os.path.dirname(args.summary_file)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)
    aggregate(run_dirs=run_dirs, out_csv=args.summary_file)
    print(f"[INFO] Saved aggregated summary to: {args.summary_file}")


if __name__ == "__main__":
    main()
