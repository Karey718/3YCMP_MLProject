from typing import Dict, List
import numpy as np
import pandas as pd

from trainer import (
    make_loader,
    train_classifier,
    eval_classifier,
    train_multitask,
    eval_multitask,
    train_conditional_multitask,
    eval_conditional_multitask,
    train_two_stage,
    eval_stage2,
    predict_stage1,
    select_threshold,
)
from metrics_utils import multilabel_metrics
from taxonomies import build_x_e_groups


def subset_y(Y: np.ndarray, cols: List[int]) -> np.ndarray:
    return Y[:, cols]


def make_pos_weight(Y_train: np.ndarray) -> np.ndarray:
    pos = Y_train.sum(axis=0)
    neg = Y_train.shape[0] - pos
    return (neg / (pos + 1e-6)).astype(np.float32)




def add_two_stage_xe_group_metrics(metrics: Dict, x_e_true: np.ndarray, x_e_pred: np.ndarray):
    metrics["reg_rmse_scaled"] = float(np.sqrt(np.mean((x_e_true - x_e_pred) ** 2)))
    x_e_groups = build_x_e_groups(x_e_true.shape[1])
    for group_name, cols in x_e_groups.items():
        yt = x_e_true[:, cols]
        yp = x_e_pred[:, cols]
        metrics[f"reg_rmse_scaled_{group_name}"] = float(np.sqrt(np.mean((yt - yp) ** 2)))

def run_joint_once(route_cfg: Dict, X_train, X_val, X_e_train, X_e_val, Y_train, Y_val, train_cfg, multitask_cfg):
    mode = route_cfg["mode"]
    pos_weight = make_pos_weight(Y_train)

    if mode == "classifier":
        model = train_classifier(
            X_train, Y_train, X_val, Y_val,
            input_dim=X_train.shape[1],
            out_dim=Y_train.shape[1],
            pos_weight=pos_weight,
            train_cfg=train_cfg,
        )
        val_loader = make_loader(X_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False)
        _, y_true, _, y_prob = eval_classifier(model, val_loader, train_cfg.decision_threshold)

    elif mode == "multitask":
        model = train_multitask(
            X_train, X_e_train, Y_train,
            X_val, X_e_val, Y_val,
            input_dim=X_train.shape[1],
            x_e_dim=X_e_train.shape[1],
            y_dim=Y_train.shape[1],
            pos_weight=pos_weight,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )
        val_loader = make_loader(X_val, X_e_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False)
        _, y_true, _, y_prob = eval_multitask(model, val_loader, train_cfg.decision_threshold)

    elif mode == "conditional_multitask":
        model = train_conditional_multitask(
            X_train, X_e_train, Y_train,
            X_val, X_e_val, Y_val,
            input_dim=X_train.shape[1],
            x_e_dim=X_e_train.shape[1],
            y_dim=Y_train.shape[1],
            pos_weight=pos_weight,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )
        val_loader = make_loader(X_val, X_e_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False)
        _, y_true, _, y_prob = eval_conditional_multitask(model, val_loader, train_cfg.decision_threshold)

    elif mode == "two_stage":
        stage1, stage2 = train_two_stage(
            X_train, X_e_train, Y_train,
            X_val, X_e_val, Y_val,
            input_dim=X_train.shape[1],
            x_e_dim=X_e_train.shape[1],
            y_dim=Y_train.shape[1],
            pos_weight=pos_weight,
            train_cfg=train_cfg,
        )
        X_e_val_pred = predict_stage1(stage1, X_val)
        X2_val = np.concatenate([X_val, X_e_val_pred], axis=1).astype(np.float32)
        val_loader = make_loader(X2_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False)
        _, y_true, _, y_prob = eval_stage2(stage2, val_loader, train_cfg.decision_threshold)

        stage1_metrics = {}
        add_two_stage_xe_group_metrics(stage1_metrics, X_e_val, X_e_val_pred)

    else:
        raise ValueError(f"未知 mode: {mode}")

    best_threshold, metrics = select_threshold(y_true, y_prob, train_cfg)
    if mode == "two_stage":
        metrics.update(stage1_metrics)
    y_pred = (y_prob >= best_threshold).astype(np.float32)
    return metrics, y_true, y_pred, y_prob


def run_independent(route_cfg: Dict, X_train, X_val, X_e_train, X_e_val, Y_train, Y_val, train_cfg, multitask_cfg):
    pred_cols = []
    prob_cols = []
    label_metrics_rows = []

    for i in range(Y_train.shape[1]):
        y_train_i = Y_train[:, i:i+1]
        y_val_i = Y_val[:, i:i+1]
        pos_weight = make_pos_weight(y_train_i)

        mode = route_cfg["mode"]

        if mode == "classifier":
            model = train_classifier(
                X_train, y_train_i, X_val, y_val_i,
                input_dim=X_train.shape[1],
                out_dim=1,
                pos_weight=pos_weight,
                train_cfg=train_cfg,
            )
            val_loader = make_loader(X_val, y_val_i, batch_size=train_cfg.batch_size, shuffle=False)
            _, y_true_i, _, y_prob_i = eval_classifier(model, val_loader, train_cfg.decision_threshold)

        elif mode == "multitask":
            model = train_multitask(
                X_train, X_e_train, y_train_i,
                X_val, X_e_val, y_val_i,
                input_dim=X_train.shape[1],
                x_e_dim=X_e_train.shape[1],
                y_dim=1,
                pos_weight=pos_weight,
                train_cfg=train_cfg,
                multitask_cfg=multitask_cfg,
            )
            val_loader = make_loader(X_val, X_e_val, y_val_i, batch_size=train_cfg.batch_size, shuffle=False)
            _, y_true_i, _, y_prob_i = eval_multitask(model, val_loader, train_cfg.decision_threshold)

        elif mode == "conditional_multitask":
            model = train_conditional_multitask(
                X_train, X_e_train, y_train_i,
                X_val, X_e_val, y_val_i,
                input_dim=X_train.shape[1],
                x_e_dim=X_e_train.shape[1],
                y_dim=1,
                pos_weight=pos_weight,
                train_cfg=train_cfg,
                multitask_cfg=multitask_cfg,
            )
            val_loader = make_loader(X_val, X_e_val, y_val_i, batch_size=train_cfg.batch_size, shuffle=False)
            _, y_true_i, _, y_prob_i = eval_conditional_multitask(model, val_loader, train_cfg.decision_threshold)

        elif mode == "two_stage":
            stage1, stage2 = train_two_stage(
                X_train, X_e_train, y_train_i,
                X_val, X_e_val, y_val_i,
                input_dim=X_train.shape[1],
                x_e_dim=X_e_train.shape[1],
                y_dim=1,
                pos_weight=pos_weight,
                train_cfg=train_cfg,
            )
            X_e_val_pred = predict_stage1(stage1, X_val)
            X2_val = np.concatenate([X_val, X_e_val_pred], axis=1).astype(np.float32)
            val_loader = make_loader(X2_val, y_val_i, batch_size=train_cfg.batch_size, shuffle=False)
            _, y_true_i, _, y_prob_i = eval_stage2(stage2, val_loader, train_cfg.decision_threshold)

            stage1_metrics_i = {}
            add_two_stage_xe_group_metrics(stage1_metrics_i, X_e_val, X_e_val_pred)

        else:
            raise ValueError(f"未知 mode: {mode}")

        best_threshold_i, metrics_i = select_threshold(y_true_i, y_prob_i, train_cfg)
        if mode == "two_stage":
            metrics_i.update(stage1_metrics_i)
        y_pred_i = (y_prob_i >= best_threshold_i).astype(np.float32)

        pred_cols.append(y_pred_i)
        prob_cols.append(y_prob_i)

        row = {
            "label_idx_local": i,
            "best_threshold": float(best_threshold_i),
            **metrics_i,
        }
        label_metrics_rows.append(row)

    y_pred = np.hstack(pred_cols)
    y_prob = np.hstack(prob_cols)
    best_threshold, overall_metrics = select_threshold(Y_val, y_prob, train_cfg)
    y_pred_global = (y_prob >= best_threshold).astype(np.float32)
    overall_metrics = {**overall_metrics, "best_threshold": float(best_threshold)}
    label_metrics_df = pd.DataFrame(label_metrics_rows)
    return overall_metrics, Y_val, y_pred_global, y_prob, label_metrics_df


def evaluate_group_metrics(y_true: np.ndarray, y_pred: np.ndarray, group_name: str, cols: List[int], style: str) -> Dict:
    yt = subset_y(y_true, cols)
    yp = subset_y(y_pred, cols)
    metrics = multilabel_metrics(yt, yp)
    return {
        "group_name": group_name,
        "train_style": style,
        "num_labels": len(cols),
        **metrics,
    }


def run_group_joint_per_type(route_cfg: Dict, X_train, X_val, X_e_train, X_e_val, Y_train, Y_val, group_map: Dict[str, List[int]], train_cfg, multitask_cfg):
    rows = []

    for group_name, cols in group_map.items():
        Y_train_g = subset_y(Y_train, cols)
        Y_val_g = subset_y(Y_val, cols)

        metrics_g, _, _, _ = run_joint_once(
            route_cfg=route_cfg,
            X_train=X_train,
            X_val=X_val,
            X_e_train=X_e_train,
            X_e_val=X_e_val,
            Y_train=Y_train_g,
            Y_val=Y_val_g,
            train_cfg=train_cfg,
            multitask_cfg=multitask_cfg,
        )

        rows.append({
            "group_name": group_name,
            "train_style": "group_joint",
            "num_labels": len(cols),
            **metrics_g,
        })

    return pd.DataFrame(rows)


def build_group_independent_report(y_true_all: np.ndarray, y_pred_all: np.ndarray, group_map: Dict[str, List[int]]) -> pd.DataFrame:
    rows = []
    for group_name, cols in group_map.items():
        rows.append(evaluate_group_metrics(
            y_true=y_true_all,
            y_pred=y_pred_all,
            group_name=group_name,
            cols=cols,
            style="independent",
        ))
    return pd.DataFrame(rows)


def attach_label_names(label_metrics_df: pd.DataFrame, y_label_names: List[str]) -> pd.DataFrame:
    df = label_metrics_df.copy()
    df["y_label_name"] = df["label_idx_local"].apply(lambda i: y_label_names[i])
    ordered_cols = ["label_idx_local", "y_label_name"] + [c for c in df.columns if c not in ["label_idx_local", "y_label_name"]]
    return df[ordered_cols]
