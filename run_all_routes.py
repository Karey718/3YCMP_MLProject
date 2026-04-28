import json
import os
import pandas as pd
import argparse

from config import DataConfig, TrainConfig, MultiTaskConfig, OutputConfig, ROUTES
from data_utils import load_and_preprocess_data
from taxonomies import build_bio_type_groups
from trainer import set_global_seed
from route_runner import (
    run_joint_once,
    run_independent,
    run_group_joint_per_type,
    build_group_independent_report,
    attach_label_names,
)
from reporters import ensure_dir, save_json, save_route_report, save_global_summaries, save_topk_summaries


def main():
    parser = argparse.ArgumentParser(description="Run all model routes.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for training.")
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", help="Enable deterministic torch algorithms.")
    parser.add_argument("--non-deterministic", dest="deterministic", action="store_false", help="Disable deterministic torch algorithms.")
    parser.set_defaults(deterministic=True)
    parser.add_argument("--output-dir", type=str, default="outputs", help="Base output directory.")
    args = parser.parse_args()

    set_global_seed(seed=args.seed, deterministic=args.deterministic)

    data_cfg = DataConfig(
        file_path="FHT_embedding_data.xlsx",
        s_cols=[1, 2],
        x_a_start_col=3,
        x_a_dim=64,
        x_e_dim=8,
        y_dim=48,
        test_size=0.2,
        random_state=42,
        remove_all_zero_rows=True,
        y_positive_threshold=0.0,
        use_excel_header_names=True,
    )

    train_cfg = TrainConfig(
        seed=args.seed,
        deterministic=args.deterministic,
        batch_size=64,
        epochs=30,
        lr=1e-3,
        weight_decay=1e-4,
        dropout=0.3,
        decision_threshold=0.5,
        early_stop_patience=8,
        num_workers=0,
    )

    multitask_cfg = MultiTaskConfig(
        alpha_reg=0.2,
        beta_cls=0.8,
    )

    output_cfg = OutputConfig(
        output_dir=args.output_dir,
        route_report_dir=os.path.join(args.output_dir, "route_reports"),
        summary_dir=os.path.join(args.output_dir, "summaries"),
        topk_dir=os.path.join(args.output_dir, "topk_selections"),
    )

    ensure_dir(output_cfg.output_dir)
    ensure_dir(output_cfg.route_report_dir)
    ensure_dir(output_cfg.summary_dir)
    ensure_dir(output_cfg.topk_dir)

    data = load_and_preprocess_data(data_cfg)

    if len(data.y_label_names) != 48:
        raise ValueError(
            f"当前保留的 Y 标签数量为 {len(data.y_label_names)}，"
            f"但 6 生物类型分组要求固定 48 个标签。"
            f"请检查输入数据的标签列定义是否正确。"
        )

    bio_group_map = build_bio_type_groups(data.y_label_names)

    save_json(data.meta, os.path.join(output_cfg.output_dir, "data_meta.json"))
    save_json(bio_group_map, os.path.join(output_cfg.output_dir, "bio_type_groups.json"))
    save_json(ROUTES, os.path.join(output_cfg.output_dir, "routes_config.json"))

    overall_rows = []
    all_label_rows = []
    all_group_rows = []

    for route_name, route_cfg in ROUTES.items():
        print("=" * 100)
        print(f"Running route: {route_name}")

        X_train = data.X_train[route_cfg["input_key"]]
        X_val = data.X_val[route_cfg["input_key"]]

        # 1) overall joint
        overall_joint_metrics, y_true_joint, y_pred_joint, y_prob_joint = run_joint_once(
            route_cfg=route_cfg,
            X_train=X_train,
            X_val=X_val,
            X_e_train=data.X_e_train_scaled,
            X_e_val=data.X_e_val_scaled,
            Y_train=data.Y_train,
            Y_val=data.Y_val,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )

        overall_joint_row = {
            "route": route_name,
            "scope": "overall",
            "train_style": "joint",
            "num_labels": data.Y_train.shape[1],
            **overall_joint_metrics,
        }
        overall_rows.append(overall_joint_row)

        # 2) overall independent + per-label
        overall_ind_metrics, y_true_ind, y_pred_ind, y_prob_ind, label_metrics_df = run_independent(
            route_cfg=route_cfg,
            X_train=X_train,
            X_val=X_val,
            X_e_train=data.X_e_train_scaled,
            X_e_val=data.X_e_val_scaled,
            Y_train=data.Y_train,
            Y_val=data.Y_val,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )

        overall_ind_row = {
            "route": route_name,
            "scope": "overall",
            "train_style": "independent",
            "num_labels": data.Y_train.shape[1],
            **overall_ind_metrics,
        }
        overall_rows.append(overall_ind_row)

        label_metrics_df = attach_label_names(label_metrics_df, data.y_label_names)
        label_metrics_df.insert(0, "route", route_name)
        all_label_rows.append(label_metrics_df)

        # 3) group independent report
        type_metrics_independent_df = build_group_independent_report(
            y_true_all=y_true_ind,
            y_pred_all=y_pred_ind,
            group_map=bio_group_map,
        )
        type_metrics_independent_df.insert(0, "route", route_name)

        # 4) 6 个生物类型 group_joint
        type_metrics_group_joint_df = run_group_joint_per_type(
            route_cfg=route_cfg,
            X_train=X_train,
            X_val=X_val,
            X_e_train=data.X_e_train_scaled,
            X_e_val=data.X_e_val_scaled,
            Y_train=data.Y_train,
            Y_val=data.Y_val,
            group_map=bio_group_map,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )
        type_metrics_group_joint_df.insert(0, "route", route_name)

        all_group_rows.append(type_metrics_independent_df)
        all_group_rows.append(type_metrics_group_joint_df)

        # 5) 该路线单独报告
        overall_metrics_df = pd.DataFrame([overall_joint_row, overall_ind_row])
        route_meta = {
            "decision_threshold_default": train_cfg.decision_threshold,
            "threshold_search_enabled": train_cfg.enable_threshold_search,
            "route": route_name,
            "input_key": route_cfg["input_key"],
            "mode": route_cfg["mode"],
            "y_label_names": data.y_label_names,
            "bio_group_map": bio_group_map,
        }

        save_route_report(
            route_name=route_name,
            base_dir=output_cfg.route_report_dir,
            route_meta=route_meta,
            label_metrics_df=label_metrics_df,
            type_metrics_independent_df=type_metrics_independent_df,
            type_metrics_group_joint_df=type_metrics_group_joint_df,
            overall_metrics_df=overall_metrics_df,
        )

    overall_route_comparison_df = pd.DataFrame(overall_rows)
    label_summary_df = pd.concat(all_label_rows, axis=0, ignore_index=True)
    group_summary_df = pd.concat(all_group_rows, axis=0, ignore_index=True)

    overall_route_comparison_df = overall_route_comparison_df.sort_values(
        ["train_style", "macro_f1", "micro_f1"],
        ascending=[True, False, False]
    )

    save_global_summaries(
        summary_dir=output_cfg.summary_dir,
        overall_route_comparison_df=overall_route_comparison_df,
        label_summary_df=label_summary_df,
        group_summary_df=group_summary_df,
    )

    save_topk_summaries(
        topk_dir=output_cfg.topk_dir,
        overall_df=overall_route_comparison_df,
        label_df=label_summary_df,
        group_df=group_summary_df,
    )

    print("\nDone.")
    print(f"Outputs saved to: {output_cfg.output_dir}")


if __name__ == "__main__":
    main()
