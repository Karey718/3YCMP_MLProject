import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def _build_rbf_features(S: np.ndarray, centers: np.ndarray, gamma: float) -> np.ndarray:
    diff = S[:, None, :] - centers[None, :, :]
    sq_dist = np.sum(diff * diff, axis=2)
    return np.exp(-gamma * sq_dist).astype(np.float32)


def _build_fourier_features(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    proj = S @ W.T
    return np.concatenate([np.sin(proj), np.cos(proj)], axis=1).astype(np.float32)


def _make_multilabel_stratify_key(Y: np.ndarray, min_count: int) -> Optional[np.ndarray]:
    keys = np.array(["".join(row.astype(int).astype(str)) for row in Y])
    uniq, cnt = np.unique(keys, return_counts=True)
    count_map = {u: int(c) for u, c in zip(uniq, cnt)}

    merged = np.array([
        k if count_map[k] >= min_count else "__RARE__"
        for k in keys
    ])

    uniq_m, cnt_m = np.unique(merged, return_counts=True)
    if len(uniq_m) < 2 or np.any(cnt_m < 2):
        pos_cnt = Y.sum(axis=1).astype(int)
        fallback = np.array([f"pc_{x}" for x in pos_cnt])
        uniq_f, cnt_f = np.unique(fallback, return_counts=True)
        if len(uniq_f) < 2 or np.any(cnt_f < 2):
            return None
        return fallback

    return merged


def _split_train_val_test_indices(Y: np.ndarray, data_cfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(Y))
    stratify_labels = None
    if data_cfg.enable_stratified_split:
        stratify_labels = _make_multilabel_stratify_key(Y, data_cfg.stratify_min_count)

    test_size = float(data_cfg.test_size)
    val_size = float(data_cfg.val_size)
    if test_size <= 0 or test_size >= 1:
        raise ValueError("test_size 必须在 (0, 1) 之间。")
    if val_size <= 0 or val_size >= 1:
        raise ValueError("val_size 必须在 (0, 1) 之间。")
    if test_size + val_size >= 1:
        raise ValueError("test_size + val_size 必须小于 1。")

    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=data_cfg.random_state,
        shuffle=True,
        stratify=stratify_labels,
    )

    val_ratio_in_train_val = val_size / (1.0 - test_size)

    stratify_train_val = None
    if stratify_labels is not None:
        stratify_train_val = stratify_labels[train_val_idx]
        uniq_tv, cnt_tv = np.unique(stratify_train_val, return_counts=True)
        if len(uniq_tv) < 2 or np.any(cnt_tv < 2):
            stratify_train_val = None

    train_idx_local, val_idx_local = train_test_split(
        np.arange(len(train_val_idx)),
        test_size=val_ratio_in_train_val,
        random_state=data_cfg.random_state,
        shuffle=True,
        stratify=stratify_train_val,
    )

    train_idx = train_val_idx[train_idx_local]
    val_idx = train_val_idx[val_idx_local]
    return train_idx, val_idx, test_idx


@dataclass
class PreprocessedData:
    X_train: Dict[str, np.ndarray]
    X_val: Dict[str, np.ndarray]
    X_test: Dict[str, np.ndarray]

    Y_train: np.ndarray
    Y_val: np.ndarray
    Y_test: np.ndarray

    X_e_train_raw: np.ndarray
    X_e_val_raw: np.ndarray
    X_e_test_raw: np.ndarray
    X_e_train_scaled: np.ndarray
    X_e_val_scaled: np.ndarray
    X_e_test_scaled: np.ndarray

    y_label_names: List[str]
    removed_y_label_names: List[str]
    kept_label_indices: np.ndarray
    removed_label_indices: np.ndarray

    scalers: Dict[str, Any]
    meta: Dict[str, Any]


def load_and_preprocess_data(data_cfg) -> PreprocessedData:
    if not os.path.exists(data_cfg.file_path):
        raise FileNotFoundError(f"找不到数据文件: {data_cfg.file_path}")

    df = pd.read_excel(data_cfg.file_path)

    x_a_cols = list(range(data_cfg.x_a_start_col, data_cfg.x_a_start_col + data_cfg.x_a_dim))
    x_e_cols = list(range(
        data_cfg.x_a_start_col + data_cfg.x_a_dim,
        data_cfg.x_a_start_col + data_cfg.x_a_dim + data_cfg.x_e_dim
    ))
    y_cols = list(range(
        data_cfg.x_a_start_col + data_cfg.x_a_dim + data_cfg.x_e_dim,
        data_cfg.x_a_start_col + data_cfg.x_a_dim + data_cfg.x_e_dim + data_cfg.y_dim
    ))
    s_cols = data_cfg.s_cols

    X_a = df.iloc[:, x_a_cols].values.astype(np.float32)
    X_e = df.iloc[:, x_e_cols].values.astype(np.float32)
    Y_raw = df.iloc[:, y_cols].values.astype(np.float32)
    S_raw = df.iloc[:, s_cols].values.astype(np.float32)

    if data_cfg.use_excel_header_names:
        y_label_names_all = df.columns[y_cols].tolist()
    else:
        y_label_names_all = [f"Y_{i:02d}" for i in range(data_cfg.y_dim)]

    Y = (Y_raw > data_cfg.y_positive_threshold).astype(np.float32)

    kept_label_indices = np.arange(Y.shape[1])
    removed_label_indices = np.array([], dtype=int)
    y_label_names = list(y_label_names_all)
    removed_y_label_names: List[str] = []

    if data_cfg.remove_all_zero_rows:
        row_keep_mask = Y.sum(axis=1) > 0
        X_a = X_a[row_keep_mask]
        X_e = X_e[row_keep_mask]
        S_raw = S_raw[row_keep_mask]
        Y = Y[row_keep_mask]

    train_idx, val_idx, test_idx = _split_train_val_test_indices(Y, data_cfg)

    X_a_train_raw, X_a_val_raw, X_a_test_raw = X_a[train_idx], X_a[val_idx], X_a[test_idx]
    X_e_train_raw, X_e_val_raw, X_e_test_raw = X_e[train_idx], X_e[val_idx], X_e[test_idx]
    S_train_raw, S_val_raw, S_test_raw = S_raw[train_idx], S_raw[val_idx], S_raw[test_idx]
    Y_train, Y_val, Y_test = Y[train_idx], Y[val_idx], Y[test_idx]

    scaler_X_a = StandardScaler()
    scaler_X_e = StandardScaler()
    scaler_S = StandardScaler()

    X_a_train = scaler_X_a.fit_transform(X_a_train_raw).astype(np.float32)
    X_a_val = scaler_X_a.transform(X_a_val_raw).astype(np.float32)
    X_a_test = scaler_X_a.transform(X_a_test_raw).astype(np.float32)

    X_e_train_scaled = scaler_X_e.fit_transform(X_e_train_raw).astype(np.float32)
    X_e_val_scaled = scaler_X_e.transform(X_e_val_raw).astype(np.float32)
    X_e_test_scaled = scaler_X_e.transform(X_e_test_raw).astype(np.float32)

    S_train_norm = scaler_S.fit_transform(S_train_raw).astype(np.float32)
    S_val_norm = scaler_S.transform(S_val_raw).astype(np.float32)
    S_test_norm = scaler_S.transform(S_test_raw).astype(np.float32)

    rng = np.random.RandomState(data_cfg.random_state)
    center_ids = rng.choice(
        S_train_norm.shape[0],
        size=min(data_cfg.s_rbf_num_centers, S_train_norm.shape[0]),
        replace=False,
    )
    rbf_centers = S_train_norm[center_ids]
    fourier_w = rng.normal(
        loc=0.0,
        scale=1.0 / max(data_cfg.s_fourier_sigma, 1e-6),
        size=(data_cfg.s_fourier_num_frequencies, S_train_norm.shape[1]),
    ).astype(np.float32)

    S_train_rbf = _build_rbf_features(S_train_norm, rbf_centers, data_cfg.s_rbf_gamma)
    S_val_rbf = _build_rbf_features(S_val_norm, rbf_centers, data_cfg.s_rbf_gamma)
    S_test_rbf = _build_rbf_features(S_test_norm, rbf_centers, data_cfg.s_rbf_gamma)

    S_train_fourier = _build_fourier_features(S_train_norm, fourier_w)
    S_val_fourier = _build_fourier_features(S_val_norm, fourier_w)
    S_test_fourier = _build_fourier_features(S_test_norm, fourier_w)

    S_train = np.concatenate([S_train_norm, S_train_rbf, S_train_fourier], axis=1).astype(np.float32)
    S_val = np.concatenate([S_val_norm, S_val_rbf, S_val_fourier], axis=1).astype(np.float32)
    S_test = np.concatenate([S_test_norm, S_test_rbf, S_test_fourier], axis=1).astype(np.float32)

    SX_a_train = np.concatenate([S_train, X_a_train], axis=1).astype(np.float32)
    SX_a_val = np.concatenate([S_val, X_a_val], axis=1).astype(np.float32)
    SX_a_test = np.concatenate([S_test, X_a_test], axis=1).astype(np.float32)

    SX_e_train = np.concatenate([S_train, X_e_train_scaled], axis=1).astype(np.float32)
    SX_e_val = np.concatenate([S_val, X_e_val_scaled], axis=1).astype(np.float32)
    SX_e_test = np.concatenate([S_test, X_e_test_scaled], axis=1).astype(np.float32)

    x_e_group_3to5 = [2, 3, 4]
    x_e_group_1to5 = [0, 1, 2, 3, 4]

    X_e_g1_train = X_e_train_scaled[:, x_e_group_3to5]
    X_e_g1_val = X_e_val_scaled[:, x_e_group_3to5]
    X_e_g1_test = X_e_test_scaled[:, x_e_group_3to5]

    X_e_g2_train = X_e_train_scaled[:, x_e_group_1to5]
    X_e_g2_val = X_e_val_scaled[:, x_e_group_1to5]
    X_e_g2_test = X_e_test_scaled[:, x_e_group_1to5]

    SX_e_g1_train = np.concatenate([S_train, X_e_g1_train], axis=1).astype(np.float32)
    SX_e_g1_val = np.concatenate([S_val, X_e_g1_val], axis=1).astype(np.float32)
    SX_e_g1_test = np.concatenate([S_test, X_e_g1_test], axis=1).astype(np.float32)

    SX_e_g2_train = np.concatenate([S_train, X_e_g2_train], axis=1).astype(np.float32)
    SX_e_g2_val = np.concatenate([S_val, X_e_g2_val], axis=1).astype(np.float32)
    SX_e_g2_test = np.concatenate([S_test, X_e_g2_test], axis=1).astype(np.float32)

    X_aX_e_train = np.concatenate([X_a_train, X_e_train_scaled], axis=1).astype(np.float32)
    X_aX_e_val = np.concatenate([X_a_val, X_e_val_scaled], axis=1).astype(np.float32)
    X_aX_e_test = np.concatenate([X_a_test, X_e_test_scaled], axis=1).astype(np.float32)

    X_aX_e_g1_train = np.concatenate([X_a_train, X_e_g1_train], axis=1).astype(np.float32)
    X_aX_e_g1_val = np.concatenate([X_a_val, X_e_g1_val], axis=1).astype(np.float32)
    X_aX_e_g1_test = np.concatenate([X_a_test, X_e_g1_test], axis=1).astype(np.float32)

    X_aX_e_g2_train = np.concatenate([X_a_train, X_e_g2_train], axis=1).astype(np.float32)
    X_aX_e_g2_val = np.concatenate([X_a_val, X_e_g2_val], axis=1).astype(np.float32)
    X_aX_e_g2_test = np.concatenate([X_a_test, X_e_g2_test], axis=1).astype(np.float32)

    SX_aX_e_train = np.concatenate([S_train, X_a_train, X_e_train_scaled], axis=1).astype(np.float32)
    SX_aX_e_val = np.concatenate([S_val, X_a_val, X_e_val_scaled], axis=1).astype(np.float32)
    SX_aX_e_test = np.concatenate([S_test, X_a_test, X_e_test_scaled], axis=1).astype(np.float32)

    SX_aX_e_g1_train = np.concatenate([S_train, X_a_train, X_e_g1_train], axis=1).astype(np.float32)
    SX_aX_e_g1_val = np.concatenate([S_val, X_a_val, X_e_g1_val], axis=1).astype(np.float32)
    SX_aX_e_g1_test = np.concatenate([S_test, X_a_test, X_e_g1_test], axis=1).astype(np.float32)

    SX_aX_e_g2_train = np.concatenate([S_train, X_a_train, X_e_g2_train], axis=1).astype(np.float32)
    SX_aX_e_g2_val = np.concatenate([S_val, X_a_val, X_e_g2_val], axis=1).astype(np.float32)
    SX_aX_e_g2_test = np.concatenate([S_test, X_a_test, X_e_g2_test], axis=1).astype(np.float32)


    X_train = {
        "X_a": X_a_train,
        "X_e": X_e_train_scaled,
        "X_e_g1": X_e_g1_train,
        "X_e_g2": X_e_g2_train,
        "S": S_train,
        "SX_a": SX_a_train,
        "SX_e": SX_e_train,
        "SX_e_g1": SX_e_g1_train,
        "SX_e_g2": SX_e_g2_train,
        "X_aX_e": X_aX_e_train,
        "X_aX_e_g1": X_aX_e_g1_train,
        "X_aX_e_g2": X_aX_e_g2_train,
        "SX_aX_e": SX_aX_e_train,
        "SX_aX_e_g1": SX_aX_e_g1_train,
        "SX_aX_e_g2": SX_aX_e_g2_train,
    }

    X_val = {
        "X_a": X_a_val,
        "X_e": X_e_val_scaled,
        "X_e_g1": X_e_g1_val,
        "X_e_g2": X_e_g2_val,
        "S": S_val,
        "SX_a": SX_a_val,
        "SX_e": SX_e_val,
        "SX_e_g1": SX_e_g1_val,
        "SX_e_g2": SX_e_g2_val,
        "X_aX_e": X_aX_e_val,
        "X_aX_e_g1": X_aX_e_g1_val,
        "X_aX_e_g2": X_aX_e_g2_val,
        "SX_aX_e": SX_aX_e_val,
        "SX_aX_e_g1": SX_aX_e_g1_val,
        "SX_aX_e_g2": SX_aX_e_g2_val,
    }

    X_test = {
        "X_a": X_a_test,
        "X_e": X_e_test_scaled,
        "X_e_g1": X_e_g1_test,
        "X_e_g2": X_e_g2_test,
        "S": S_test,
        "SX_a": SX_a_test,
        "SX_e": SX_e_test,
        "SX_e_g1": SX_e_g1_test,
        "SX_e_g2": SX_e_g2_test,
        "X_aX_e": X_aX_e_test,
        "X_aX_e_g1": X_aX_e_g1_test,
        "X_aX_e_g2": X_aX_e_g2_test,
        "SX_aX_e": SX_aX_e_test,
        "SX_aX_e_g1": SX_aX_e_g1_test,
        "SX_aX_e_g2": SX_aX_e_g2_test,
    }

    meta = {
        "n_samples_after_filter": int(len(Y)),
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "n_y_before_filter": int(data_cfg.y_dim),
        "n_y_after_filter": int(Y.shape[1]),
        "removed_y_count": int(len(removed_label_indices)),
        "removed_y_label_names": removed_y_label_names,
        "kept_y_label_names": y_label_names,
        "X_a_dim": int(X_a_train.shape[1]),
        "X_e_dim": int(X_e_train_scaled.shape[1]),
        "S_dim": int(S_train.shape[1]),
        "S_rbf_num_centers": int(rbf_centers.shape[0]),
        "S_fourier_num_frequencies": int(data_cfg.s_fourier_num_frequencies),
        "SX_a_dim": int(SX_a_train.shape[1]),
        "SX_e_dim": int(SX_e_train.shape[1]),
        "X_aX_e_dim": int(X_aX_e_train.shape[1]),
        "SX_aX_e_dim": int(SX_aX_e_train.shape[1]),
        "X_e_group_dims": {
            "x_e_group_3to5": int(X_e_g1_train.shape[1]),
            "x_e_group_1to5": int(X_e_g2_train.shape[1]),
        },
        "SX_e_group_dims": {
            "sx_e_group_3to5": int(SX_e_g1_train.shape[1]),
            "sx_e_group_1to5": int(SX_e_g2_train.shape[1]),
        },
        "X_aX_e_group_dims": {
            "X_aX_e_g1": int(X_aX_e_g1_train.shape[1]),
            "X_aX_e_g2": int(X_aX_e_g2_train.shape[1]),
        },
        "SX_aX_e_group_dims": {
            "SX_aX_e_g1": int(SX_aX_e_g1_train.shape[1]),
            "SX_aX_e_g2": int(SX_aX_e_g2_train.shape[1]),
        },
        "positive_ratio": {
            "train": float(Y_train.mean()),
            "val": float(Y_val.mean()),
            "test": float(Y_test.mean()),
        },
    }

    return PreprocessedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        Y_train=Y_train.astype(np.float32),
        Y_val=Y_val.astype(np.float32),
        Y_test=Y_test.astype(np.float32),
        X_e_train_raw=X_e_train_raw.astype(np.float32),
        X_e_val_raw=X_e_val_raw.astype(np.float32),
        X_e_test_raw=X_e_test_raw.astype(np.float32),
        X_e_train_scaled=X_e_train_scaled.astype(np.float32),
        X_e_val_scaled=X_e_val_scaled.astype(np.float32),
        X_e_test_scaled=X_e_test_scaled.astype(np.float32),
        y_label_names=y_label_names,
        removed_y_label_names=removed_y_label_names,
        kept_label_indices=kept_label_indices,
        removed_label_indices=removed_label_indices,
        scalers={
            "X_a": scaler_X_a,
            "X_e": scaler_X_e,
            "S": scaler_S,
            "S_rbf_centers": rbf_centers,
            "S_fourier_W": fourier_w,
        },
        meta=meta,
    )
