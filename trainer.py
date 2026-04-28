import copy
import numpy as np
import torch
import torch.nn as nn
import random
import os
from torch.utils.data import DataLoader, TensorDataset

from models import (
    MultiLabelClassifier,
    MultiTaskNet,
    ConditionalMultiTaskNet,
    Stage1Regressor,
    Stage2Classifier,
)
from metrics_utils import multilabel_metrics, ensure_2d, search_best_threshold
from taxonomies import build_x_e_groups


class AsymmetricUncertainLoss(nn.Module):
    def __init__(self, negative_weight=0.35, gamma_neg=2.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.negative_weight = negative_weight
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits, targets, pos_weight=None):
        targets = targets.float()
        probs = torch.sigmoid(logits)

        if self.clip is not None and self.clip > 0:
            neg_probs = torch.clamp(probs - self.clip, min=0.0, max=1.0)
        else:
            neg_probs = probs

        pos_term = targets * torch.log(torch.clamp(probs, min=self.eps))
        neg_term = (1.0 - targets) * torch.log(torch.clamp(1.0 - neg_probs, min=self.eps))

        if self.gamma_pos > 0:
            pos_term = pos_term * torch.pow(1.0 - probs, self.gamma_pos)
        if self.gamma_neg > 0:
            neg_term = neg_term * torch.pow(neg_probs, self.gamma_neg)

        if pos_weight is not None:
            pos_term = pos_term * pos_weight

        loss = -(pos_term + self.negative_weight * neg_term)
        return loss.mean()


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_global_seed(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # For CUDA>=10.2, CuBLAS needs this env var for reproducible results.
        # Must be set before running CUDA ops that rely on CuBLAS.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def make_loader(*arrays, batch_size=64, shuffle=False, num_workers=0, seed=None):
    tensors = [torch.tensor(x, dtype=torch.float32) for x in arrays]
    ds = TensorDataset(*tensors)
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def build_classifier_loss(pos_weight: np.ndarray, device, train_cfg):
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    return AsymmetricUncertainLoss(
        negative_weight=train_cfg.negative_weight,
        gamma_neg=train_cfg.asymmetric_gamma_neg,
        gamma_pos=train_cfg.asymmetric_gamma_pos,
        clip=train_cfg.asymmetric_clip,
    ), pos_weight_tensor


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, train_cfg):
    return search_best_threshold(y_true, y_prob, train_cfg)


def add_x_e_group_metrics(metrics: dict, x_e_true: np.ndarray, x_e_pred: np.ndarray):
    metrics["reg_rmse_scaled"] = float(np.sqrt(np.mean((x_e_true - x_e_pred) ** 2)))
    x_e_groups = build_x_e_groups(x_e_true.shape[1])
    for group_name, cols in x_e_groups.items():
        yt = x_e_true[:, cols]
        yp = x_e_pred[:, cols]
        metrics[f"reg_rmse_scaled_{group_name}"] = float(np.sqrt(np.mean((yt - yp) ** 2)))


def predict_stage1(model, X: np.ndarray):
    device = get_device()
    loader = make_loader(X, batch_size=512, shuffle=False)
    preds = []

    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            preds.append(model(xb).cpu().numpy())

    return np.vstack(preds)


def eval_stage1(model, val_loader):
    device = get_device()
    prob_list, true_list = [], []

    model.eval()
    with torch.no_grad():
        for xb, xeb in val_loader:
            xb = xb.to(device)
            xhat = model(xb).cpu().numpy()
            prob_list.append(xhat)
            true_list.append(xeb.numpy())

    x_pred = np.vstack(prob_list)
    x_true = np.vstack(true_list)
    rmse = float(np.sqrt(np.mean((x_true - x_pred) ** 2)))
    metrics = {"reg_rmse_scaled": rmse}
    add_x_e_group_metrics(metrics, x_true, x_pred)
    return metrics, x_true, x_pred


def eval_classifier(model, val_loader, threshold=0.5):
    device = get_device()
    prob_list, true_list = [], []

    model.eval()
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = model(xb)
            prob = torch.sigmoid(logits).cpu().numpy()
            prob_list.append(ensure_2d(prob))
            true_list.append(ensure_2d(yb.numpy()))

    y_prob = np.vstack(prob_list)
    y_true = np.vstack(true_list)
    y_pred = (y_prob >= threshold).astype(np.float32)
    metrics = multilabel_metrics(y_true, y_pred)
    return metrics, y_true, y_pred, y_prob


def train_classifier(
    X_train, Y_train, X_val, Y_val,
    input_dim: int,
    out_dim: int,
    pos_weight: np.ndarray,
    train_cfg,
):
    device = get_device()

    train_loader = make_loader(
        X_train, Y_train,
        batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers,
        seed=getattr(train_cfg, "seed", None),
    )
    val_loader = make_loader(X_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    model = MultiLabelClassifier(
        input_dim=input_dim,
        out_dim=out_dim,
        hidden_dims=(256, 128),
        dropout=train_cfg.dropout,
    ).to(device)

    criterion, pos_weight_tensor = build_classifier_loss(pos_weight, device, train_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_state = None
    best_score = -np.inf
    patience = 0

    for _ in range(train_cfg.epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb, pos_weight=pos_weight_tensor)
            loss.backward()
            optimizer.step()

        _, y_true, _, y_prob = eval_classifier(model, val_loader, train_cfg.decision_threshold)
        _, tuned_metrics = select_threshold(y_true, y_prob, train_cfg)
        score = tuned_metrics[train_cfg.threshold_search_metric]

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model


def eval_multitask(model, val_loader, threshold=0.5):
    device = get_device()
    prob_list, true_list = [], []
    x_e_true_list, x_e_pred_list = [], []

    model.eval()
    with torch.no_grad():
        for xb, xeb, yb in val_loader:
            xb = xb.to(device)
            x_e_hat, y_logits = model(xb)
            y_prob = torch.sigmoid(y_logits).cpu().numpy()

            prob_list.append(ensure_2d(y_prob))
            true_list.append(ensure_2d(yb.numpy()))
            x_e_true_list.append(xeb.numpy())
            x_e_pred_list.append(x_e_hat.cpu().numpy())

    y_prob = np.vstack(prob_list)
    y_true = np.vstack(true_list)
    y_pred = (y_prob >= threshold).astype(np.float32)
    x_e_true = np.vstack(x_e_true_list)
    x_e_pred = np.vstack(x_e_pred_list)

    metrics = multilabel_metrics(y_true, y_pred)
    add_x_e_group_metrics(metrics, x_e_true, x_e_pred)
    return metrics, y_true, y_pred, y_prob


def train_multitask(
    X_train, X_e_train, Y_train,
    X_val, X_e_val, Y_val,
    input_dim: int,
    x_e_dim: int,
    y_dim: int,
    pos_weight: np.ndarray,
    train_cfg,
    multitask_cfg,
):
    device = get_device()

    train_loader = make_loader(
        X_train, X_e_train, Y_train,
        batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers,
        seed=getattr(train_cfg, "seed", None),
    )
    val_loader = make_loader(X_val, X_e_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    model = MultiTaskNet(
        input_dim=input_dim,
        reg_out_dim=x_e_dim,
        cls_out_dim=y_dim,
        hidden_dims=(256, 128),
        dropout=train_cfg.dropout,
    ).to(device)

    reg_criterion = nn.MSELoss()
    cls_criterion, pos_weight_tensor = build_classifier_loss(pos_weight, device, train_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_state = None
    best_score = -np.inf
    patience = 0

    for _ in range(train_cfg.epochs):
        model.train()
        for xb, xeb, yb in train_loader:
            xb, xeb, yb = xb.to(device), xeb.to(device), yb.to(device)
            optimizer.zero_grad()

            x_e_pred, y_logits = model(xb)
            reg_loss = reg_criterion(x_e_pred, xeb)
            cls_loss = cls_criterion(y_logits, yb, pos_weight=pos_weight_tensor)
            loss = multitask_cfg.alpha_reg * reg_loss + multitask_cfg.beta_cls * cls_loss
            loss.backward()
            optimizer.step()

        _, y_true, _, y_prob = eval_multitask(model, val_loader, train_cfg.decision_threshold)
        _, tuned_metrics = select_threshold(y_true, y_prob, train_cfg)
        score = tuned_metrics[train_cfg.threshold_search_metric]

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model


def eval_conditional_multitask(model, val_loader, threshold=0.5):
    device = get_device()
    prob_list, true_list = [], []
    x_e_true_list, x_e_pred_list = [], []

    model.eval()
    with torch.no_grad():
        for xb, xeb, yb in val_loader:
            xb = xb.to(device)
            x_e_hat, y_logits = model(xb, use_pred_x_e=True)
            y_prob = torch.sigmoid(y_logits).cpu().numpy()

            prob_list.append(ensure_2d(y_prob))
            true_list.append(ensure_2d(yb.numpy()))
            x_e_true_list.append(xeb.numpy())
            x_e_pred_list.append(x_e_hat.cpu().numpy())

    y_prob = np.vstack(prob_list)
    y_true = np.vstack(true_list)
    y_pred = (y_prob >= threshold).astype(np.float32)
    x_e_true = np.vstack(x_e_true_list)
    x_e_pred = np.vstack(x_e_pred_list)

    metrics = multilabel_metrics(y_true, y_pred)
    add_x_e_group_metrics(metrics, x_e_true, x_e_pred)
    return metrics, y_true, y_pred, y_prob


def train_conditional_multitask(
    X_train, X_e_train, Y_train,
    X_val, X_e_val, Y_val,
    input_dim: int,
    x_e_dim: int,
    y_dim: int,
    pos_weight: np.ndarray,
    train_cfg,
    multitask_cfg,
):
    device = get_device()

    train_loader = make_loader(
        X_train, X_e_train, Y_train,
        batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers,
        seed=getattr(train_cfg, "seed", None),
    )
    val_loader = make_loader(X_val, X_e_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    model = ConditionalMultiTaskNet(
        input_dim=input_dim,
        x_e_dim=x_e_dim,
        y_dim=y_dim,
        hidden_dims=(256, 128),
        dropout=train_cfg.dropout,
    ).to(device)

    reg_criterion = nn.MSELoss()
    cls_criterion, pos_weight_tensor = build_classifier_loss(pos_weight, device, train_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_state = None
    best_score = -np.inf
    patience = 0

    for _ in range(train_cfg.epochs):
        model.train()
        for xb, xeb, yb in train_loader:
            xb, xeb, yb = xb.to(device), xeb.to(device), yb.to(device)
            optimizer.zero_grad()

            x_e_pred, y_logits = model(xb, x_e_input=xeb, use_pred_x_e=False)
            reg_loss = reg_criterion(x_e_pred, xeb)
            cls_loss = cls_criterion(y_logits, yb, pos_weight=pos_weight_tensor)
            loss = multitask_cfg.alpha_reg * reg_loss + multitask_cfg.beta_cls * cls_loss
            loss.backward()
            optimizer.step()

        _, y_true, _, y_prob = eval_conditional_multitask(model, val_loader, train_cfg.decision_threshold)
        _, tuned_metrics = select_threshold(y_true, y_prob, train_cfg)
        score = tuned_metrics[train_cfg.threshold_search_metric]

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model


def eval_stage2(stage2, val_loader, threshold=0.5):
    device = get_device()
    prob_list, true_list = [], []

    stage2.eval()
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = stage2(xb)
            prob = torch.sigmoid(logits).cpu().numpy()
            prob_list.append(ensure_2d(prob))
            true_list.append(ensure_2d(yb.numpy()))

    y_prob = np.vstack(prob_list)
    y_true = np.vstack(true_list)
    y_pred = (y_prob >= threshold).astype(np.float32)
    metrics = multilabel_metrics(y_true, y_pred)
    return metrics, y_true, y_pred, y_prob


def train_two_stage(
    X_train, X_e_train, Y_train,
    X_val, X_e_val, Y_val,
    input_dim: int,
    x_e_dim: int,
    y_dim: int,
    pos_weight: np.ndarray,
    train_cfg,
):
    device = get_device()

    stage1_loader = make_loader(
        X_train, X_e_train,
        batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers,
        seed=getattr(train_cfg, "seed", None),
    )
    stage1_val_loader = make_loader(X_val, X_e_val, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    stage1 = Stage1Regressor(input_dim=input_dim, out_dim=x_e_dim, hidden_dims=(256, 128), dropout=0.2).to(device)
    reg_criterion = nn.MSELoss()
    optimizer1 = torch.optim.Adam(stage1.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_stage1_state = None
    best_stage1_rmse = np.inf
    stage1_patience = 0

    for _ in range(train_cfg.epochs):
        stage1.train()
        for xb, xeb in stage1_loader:
            xb, xeb = xb.to(device), xeb.to(device)
            optimizer1.zero_grad()
            loss = reg_criterion(stage1(xb), xeb)
            loss.backward()
            optimizer1.step()

        stage1_metrics, _, _ = eval_stage1(stage1, stage1_val_loader)
        rmse = stage1_metrics["reg_rmse_scaled"]

        if rmse < best_stage1_rmse:
            best_stage1_rmse = rmse
            best_stage1_state = copy.deepcopy(stage1.state_dict())
            stage1_patience = 0
        else:
            stage1_patience += 1
            if stage1_patience >= train_cfg.early_stop_patience:
                break

    stage1.load_state_dict(best_stage1_state)

    X2_train = np.concatenate([X_train, X_e_train], axis=1).astype(np.float32)
    X_e_val_pred = predict_stage1(stage1, X_val)
    X2_val = np.concatenate([X_val, X_e_val_pred], axis=1).astype(np.float32)

    train_loader2 = make_loader(
        X2_train, Y_train,
        batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers,
        seed=getattr(train_cfg, "seed", None),
    )
    val_loader2 = make_loader(X2_val, Y_val, batch_size=train_cfg.batch_size, shuffle=False, num_workers=train_cfg.num_workers)

    stage2 = Stage2Classifier(input_dim=X2_train.shape[1], out_dim=y_dim, hidden_dims=(256, 128), dropout=train_cfg.dropout).to(device)
    cls_criterion, pos_weight_tensor = build_classifier_loss(pos_weight, device, train_cfg)
    optimizer2 = torch.optim.Adam(stage2.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_state = None
    best_score = -np.inf
    patience = 0

    for _ in range(train_cfg.epochs):
        stage2.train()
        for xb, yb in train_loader2:
            xb, yb = xb.to(device), yb.to(device)
            optimizer2.zero_grad()
            loss = cls_criterion(stage2(xb), yb, pos_weight=pos_weight_tensor)
            loss.backward()
            optimizer2.step()

        _, y_true, _, y_prob = eval_stage2(stage2, val_loader2, train_cfg.decision_threshold)
        _, tuned_metrics = select_threshold(y_true, y_prob, train_cfg)
        score = tuned_metrics[train_cfg.threshold_search_metric]

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(stage2.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                break

    stage2.load_state_dict(best_state)
    return stage1, stage2
