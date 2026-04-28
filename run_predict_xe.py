import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from config import DataConfig, TrainConfig, OutputConfig
from data_utils import load_and_preprocess_data
from models import Stage1Regressor
from trainer import make_loader, predict_stage1, get_device
from reporters import ensure_dir


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    return {"rmse": rmse, "mae": mae}


def train_regressor(X_train, X_e_train, X_val, X_e_val, train_cfg):
    device = get_device()

    train_loader = make_loader(X_train, X_e_train, batch_size=train_cfg.batch_size, shuffle=True, num_workers=train_cfg.num_workers)
    model = Stage1Regressor(input_dim=X_train.shape[1], out_dim=X_e_train.shape[1], hidden_dims=(256, 128), dropout=0.2).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    best_state = None
    best_rmse = np.inf
    patience = 0

    for _ in range(train_cfg.epochs):
        model.train()
        for xb, xeb in train_loader:
            xb, xeb = xb.to(device), xeb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), xeb)
            loss.backward()
            optimizer.step()

        pred = predict_stage1(model, X_val)
        rmse = np.sqrt(np.mean((pred - X_e_val) ** 2))

        if rmse < best_rmse:
            best_rmse = rmse
            best_state = model.state_dict()
            patience = 0
        else:
            patience += 1
            if patience >= train_cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    return model


def main():
    data_cfg = DataConfig(
        file_path="FHT_embedding_data.xlsx",
        s_cols=[1, 2],
        x_a_start_col=3,
        x_a_dim=64,
        x_e_dim=8,
        y_dim=48,
        remove_all_zero_rows=True,
        use_excel_header_names=True,
    )

    train_cfg = TrainConfig()
    output_cfg = OutputConfig()

    ensure_dir(output_cfg.summary_dir)

    data = load_and_preprocess_data(data_cfg)

    rows = []

    # X_a -> X_e
    model_1 = train_regressor(
        X_train=data.X_train["X_a"],
        X_e_train=data.X_e_train_scaled,
        X_val=data.X_val["X_a"],
        X_e_val=data.X_e_val_scaled,
        train_cfg=train_cfg,
    )
    pred_1_scaled = predict_stage1(model_1, data.X_val["X_a"])
    pred_1_raw = data.scalers["X_e"].inverse_transform(pred_1_scaled)
    m1 = regression_metrics(data.X_e_val_raw, pred_1_raw)
    rows.append({"route": "X_a_to_X_e", **m1})

    # S+X_a -> X_e
    model_2 = train_regressor(
        X_train=data.X_train["SX_a"],
        X_e_train=data.X_e_train_scaled,
        X_val=data.X_val["SX_a"],
        X_e_val=data.X_e_val_scaled,
        train_cfg=train_cfg,
    )
    pred_2_scaled = predict_stage1(model_2, data.X_val["SX_a"])
    pred_2_raw = data.scalers["X_e"].inverse_transform(pred_2_scaled)
    m2 = regression_metrics(data.X_e_val_raw, pred_2_raw)
    rows.append({"route": "SX_a_to_X_e", **m2})

    df = pd.DataFrame(rows)
    save_path = os.path.join(output_cfg.summary_dir, "x_e_regression_comparison.csv")
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(df)
    print(f"\nSaved to: {save_path}")


if __name__ == "__main__":
    main()