import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim

        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.ReLU(),
                nn.BatchNorm1d(h),
                nn.Dropout(dropout),
            ])
            prev = h

        self.net = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x):
        return self.net(x)


class MultiLabelClassifier(nn.Module):
    def __init__(self, input_dim: int, out_dim: int, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        self.encoder = MLPEncoder(input_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.head = nn.Linear(self.encoder.out_dim, out_dim)

    def forward(self, x):
        feat = self.encoder(x)
        return self.head(feat)


class MultiTaskNet(nn.Module):
    """
    X_a -> shared -> X_e_pred
    X_a -> shared -> Y_pred
    """
    def __init__(self, input_dim: int, reg_out_dim: int, cls_out_dim: int, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        self.shared = MLPEncoder(input_dim, hidden_dims=hidden_dims, dropout=dropout)
        hdim = self.shared.out_dim

        self.reg_head = nn.Sequential(
            nn.Linear(hdim, 64),
            nn.ReLU(),
            nn.Linear(64, reg_out_dim),
        )

        self.cls_head = nn.Sequential(
            nn.Linear(hdim, 64),
            nn.ReLU(),
            nn.Linear(64, cls_out_dim),
        )

    def forward(self, x):
        feat = self.shared(x)
        x_e_pred = self.reg_head(feat)
        y_logits = self.cls_head(feat)
        return x_e_pred, y_logits


class ConditionalMultiTaskNet(nn.Module):
    """
    X_a -> shared -> X_e_pred
    [shared, X_e_used] -> Y_pred
    """
    def __init__(self, input_dim: int, x_e_dim: int, y_dim: int, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        self.encoder = MLPEncoder(input_dim, hidden_dims=hidden_dims, dropout=dropout)
        hdim = self.encoder.out_dim

        self.reg_head = nn.Sequential(
            nn.Linear(hdim, 64),
            nn.ReLU(),
            nn.Linear(64, x_e_dim),
        )

        self.cls_head = nn.Sequential(
            nn.Linear(hdim + x_e_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, y_dim),
        )

    def forward(self, x, x_e_input=None, use_pred_x_e=False):
        feat = self.encoder(x)
        x_e_pred = self.reg_head(feat)

        if use_pred_x_e:
            x_e_used = x_e_pred
        else:
            if x_e_input is None:
                raise ValueError("use_pred_x_e=False 时必须提供 x_e_input")
            x_e_used = x_e_input

        cls_in = torch.cat([feat, x_e_used], dim=1)
        y_logits = self.cls_head(cls_in)
        return x_e_pred, y_logits


class Stage1Regressor(nn.Module):
    def __init__(self, input_dim: int, out_dim: int, hidden_dims=(256, 128), dropout=0.2):
        super().__init__()
        self.encoder = MLPEncoder(input_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.head = nn.Linear(self.encoder.out_dim, out_dim)

    def forward(self, x):
        feat = self.encoder(x)
        return self.head(feat)


class Stage2Classifier(nn.Module):
    def __init__(self, input_dim: int, out_dim: int, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        self.encoder = MLPEncoder(input_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.head = nn.Linear(self.encoder.out_dim, out_dim)

    def forward(self, x):
        feat = self.encoder(x)
        return self.head(feat)