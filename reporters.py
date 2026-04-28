import json
import os
from typing import Dict
import pandas as pd


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_route_report(
    route_name: str,
    base_dir: str,
    route_meta: Dict,
    label_metrics_df: pd.DataFrame,
    type_metrics_independent_df: pd.DataFrame,
    type_metrics_group_joint_df: pd.DataFrame,
    overall_metrics_df: pd.DataFrame,
):
    route_dir = os.path.join(base_dir, route_name)
    ensure_dir(route_dir)

    save_json(route_meta, os.path.join(route_dir, "route_meta.json"))
    label_metrics_df.to_csv(os.path.join(route_dir, "label_metrics_independent.csv"), index=False, encoding="utf-8-sig")
    type_metrics_independent_df.to_csv(os.path.join(route_dir, "bio_type_metrics_independent.csv"), index=False, encoding="utf-8-sig")
    type_metrics_group_joint_df.to_csv(os.path.join(route_dir, "bio_type_metrics_group_joint.csv"), index=False, encoding="utf-8-sig")
    overall_metrics_df.to_csv(os.path.join(route_dir, "overall_metrics.csv"), index=False, encoding="utf-8-sig")


def save_global_summaries(summary_dir: str, overall_route_comparison_df: pd.DataFrame, label_summary_df: pd.DataFrame, group_summary_df: pd.DataFrame):
    ensure_dir(summary_dir)
    overall_route_comparison_df.to_csv(os.path.join(summary_dir, "all_routes_overall_comparison.csv"), index=False, encoding="utf-8-sig")
    label_summary_df.to_csv(os.path.join(summary_dir, "all_routes_label_independent_summary.csv"), index=False, encoding="utf-8-sig")
    group_summary_df.to_csv(os.path.join(summary_dir, "all_routes_bio_type_summary.csv"), index=False, encoding="utf-8-sig")


def save_topk_summaries(topk_dir: str, overall_df: pd.DataFrame, label_df: pd.DataFrame, group_df: pd.DataFrame):
    ensure_dir(topk_dir)

    overall_top10 = overall_df.sort_values(["macro_f1", "micro_f1"], ascending=[False, False]).head(10).copy()
    overall_top10.insert(0, "rank", range(1, len(overall_top10) + 1))
    overall_top10.to_csv(os.path.join(topk_dir, "top10_overall_routes.csv"), index=False, encoding="utf-8-sig")

    group_top10 = (
        group_df.sort_values(["group_name", "macro_f1", "micro_f1"], ascending=[True, False, False])
        .groupby("group_name", as_index=False)
        .head(10)
        .copy()
    )
    group_top10["rank_in_group"] = group_top10.groupby("group_name")["macro_f1"].rank(method="first", ascending=False).astype(int)
    cols = ["rank_in_group"] + [c for c in group_top10.columns if c != "rank_in_group"]
    group_top10 = group_top10[cols]
    group_top10.to_csv(os.path.join(topk_dir, "top10_per_bio_type.csv"), index=False, encoding="utf-8-sig")

    label_top5 = (
        label_df.sort_values(["y_label_name", "macro_f1", "micro_f1"], ascending=[True, False, False])
        .groupby("y_label_name", as_index=False)
        .head(5)
        .copy()
    )
    label_top5["rank_in_label"] = label_top5.groupby("y_label_name")["macro_f1"].rank(method="first", ascending=False).astype(int)
    cols = ["rank_in_label"] + [c for c in label_top5.columns if c != "rank_in_label"]
    label_top5 = label_top5[cols]
    label_top5.to_csv(os.path.join(topk_dir, "top5_per_species_label.csv"), index=False, encoding="utf-8-sig")
