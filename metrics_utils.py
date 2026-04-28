from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


def ensure_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = ensure_2d(y_true).astype(int)
    y_pred = ensure_2d(y_pred).astype(int)

    tt = int(((y_true == 1) & (y_pred == 1)).sum())
    tf = int(((y_true == 1) & (y_pred == 0)).sum())
    ft = int(((y_true == 0) & (y_pred == 1)).sum())
    ff = int(((y_true == 0) & (y_pred == 0)).sum())

    return {
        "TT": tt,
        "TF": tf,
        "FT": ft,
        "FF": ff,
    }


def multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = ensure_2d(y_true)
    y_pred = ensure_2d(y_pred)

    counts = confusion_counts(y_true, y_pred)

    if y_true.shape[1] == 1:
        yt = y_true.ravel()
        yp = y_pred.ravel()

        prec = precision_score(yt, yp, zero_division=0)
        rec = recall_score(yt, yp, zero_division=0)
        f1 = f1_score(yt, yp, average="binary", zero_division=0)
        acc = accuracy_score(yt, yp)

        return {
            "macro_f1": float(f1),
            "micro_f1": float(f1),
            "samples_f1": float(f1),
            "precision": float(prec),
            "recall": float(rec),
            "exact_match_ratio": float(acc),
            "hamming_accuracy": float(acc),
            **counts,
        }

    exact_match = float(np.all(y_true == y_pred, axis=1).mean())
    hamming_acc = float((y_true == y_pred).mean())

    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "exact_match_ratio": exact_match,
        "hamming_accuracy": hamming_acc,
        **counts,
    }


def threshold_grid(train_cfg) -> np.ndarray:
    if not getattr(train_cfg, "enable_threshold_search", False):
        return np.array([float(train_cfg.decision_threshold)], dtype=np.float32)

    start = float(train_cfg.threshold_search_start)
    end = float(train_cfg.threshold_search_end)
    step = float(train_cfg.threshold_search_step)
    if step <= 0:
        raise ValueError("threshold_search_step 必须大于 0")

    thresholds = np.arange(start, end + 0.5 * step, step, dtype=np.float32)
    thresholds = np.clip(thresholds, 1e-6, 1 - 1e-6)
    return np.unique(thresholds)


def search_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, train_cfg) -> Tuple[float, Dict[str, float]]:
    y_true = ensure_2d(y_true)
    y_prob = ensure_2d(y_prob)

    metric_name = getattr(train_cfg, "threshold_search_metric", "macro_f1")
    best_threshold = float(train_cfg.decision_threshold)
    best_pred = (y_prob >= best_threshold).astype(np.float32)
    best_metrics = multilabel_metrics(y_true, best_pred)
    best_score = best_metrics[metric_name]

    for threshold in threshold_grid(train_cfg):
        pred = (y_prob >= threshold).astype(np.float32)
        metrics = multilabel_metrics(y_true, pred)
        score = metrics[metric_name]
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics

    best_metrics = dict(best_metrics)
    best_metrics["best_threshold"] = float(best_threshold)
    best_metrics["threshold_metric"] = metric_name
    best_metrics["threshold_metric_value"] = float(best_score)
    return best_threshold, best_metrics
