import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

# =====================
# 1. 数据读取与处理
# =====================
file_path = "FHT_embedding_data.xlsx"
df = pd.read_excel(file_path)

# 提取列
col = 3
A_cols = list(range(col, col + 64))  # 64列
B_cols = list(range(col + 64, col + 72))  # 8列
C_cols = list(range(col + 72, col + 120))  # 48列

X = df.iloc[:, A_cols].values.astype(np.float32)
M = df.iloc[:, B_cols].values.astype(np.float32)
Y_raw = df.iloc[:, C_cols].values.astype(np.float32)


# 标签处理（正负分类）
Y = (Y_raw > 0).astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_val, M_train, M_val, Y_train, Y_val = train_test_split(
    X, M, Y, test_size=0.2, random_state=42
)

class MultiTaskDataset(Dataset):
    def __init__(self, X, M, Y):
        self.X = torch.tensor(X)
        self.M = torch.tensor(M)
        self.Y = torch.tensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.M[idx], self.Y[idx]


train_dataset = MultiTaskDataset(X_train, M_train, Y_train)
val_dataset = MultiTaskDataset(X_val, M_val, Y_val)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# 2. 模型定义
# =====================
class BaselineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 48)
        )

    def forward(self, x):
        return self.net(x)

class Stage1Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 8)
        )

    def forward(self, x):
        return self.net(x)

class Stage2Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64 + 8, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 48)
        )

    def forward(self, x):
        return self.net(x)

class MultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 共享层
        self.shared = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
        )

        # 回归头（预测B）
        self.reg_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )

        # 分类头（预测C）
        self.cls_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 48)
        )

    def forward(self, x):
        shared_feat = self.shared(x)

        m_pred = self.reg_head(shared_feat)
        y_logits = self.cls_head(shared_feat)

        return m_pred, y_logits

# =====================
# 3. 评估函数
# =====================

def evaluate_model(model, loader, is_stage2=False, stage1_model=None):
    model.eval()

    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, _, y in loader:
            x, y = x.to(device), y.to(device)

            if is_stage2:
                m_hat = stage1_model(x)
                x = torch.cat([x, m_hat], dim=1)

            logits = model(x)
            preds = (torch.sigmoid(logits) > 0.5).float()

            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)

    acc = (preds_all == targets_all).mean()
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)

    return acc, f1

def evaluate_multitask(model, loader, alpha=0.2, beta=0.8):
    model.eval()

    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    preds_all, targets_all = [], []
    total_loss = 0

    with torch.no_grad():
        for x, m, y in loader:
            x, m, y = x.to(device), m.to(device), y.to(device)

            m_pred, y_logits = model(x)

            loss = alpha * mse_loss(m_pred, m) + beta * bce_loss(y_logits, y)
            total_loss += loss.item()

            preds = (torch.sigmoid(y_logits) > 0.5).float()

            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)

    acc = (preds_all == targets_all).mean()
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)

    return total_loss / len(loader), acc, f1

# =====================
# 4. 训练函数
# =====================

def train_baseline():
    model = BaselineModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        model.train()
        for x, _, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    acc, f1 = evaluate_model(model, val_loader)
    return model, acc, f1


def train_multitask(alpha=0.2, beta=0.8):
    model = MultiTaskModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    for epoch in range(30):
        model.train()
        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)

            optimizer.zero_grad()
            m_pred, y_logits = model(x)

            loss = alpha * mse_loss(m_pred, m) + beta * bce_loss(y_logits, y)
            loss.backward()
            optimizer.step()

    _, acc, f1 = evaluate_multitask(model, val_loader, alpha, beta)
    return model, acc, f1


def train_stage1():
    model = Stage1Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(20):
        model.train()
        for x, m, _ in train_loader:
            x, m = x.to(device), m.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(x), m)
            loss.backward()
            optimizer.step()

    return model


def train_stage2(stage1_model):
    def build(loader):
        X_new, Y_new = [], []
        with torch.no_grad():
            for x, _, y in loader:
                x = x.to(device)
                m_hat = stage1_model(x)
                X_new.append(torch.cat([x, m_hat], dim=1).cpu())
                Y_new.append(y)
        return torch.cat(X_new), torch.cat(Y_new)

    X_train2, Y_train2 = build(train_loader)
    X_val2, Y_val2 = build(val_loader)

    train_dl = DataLoader(TensorDataset(X_train2, Y_train2), batch_size=64, shuffle=True)

    model = Stage2Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

    acc, f1 = evaluate_model(model, val_loader, True, stage1_model)
    return model, acc, f1


# =====================
# 主流程
# =====================

print("==== 开始训练 ====")

baseline_model, baseline_acc, baseline_f1 = train_baseline()
print(f"[Baseline]   Acc: {baseline_acc:.4f}, F1: {baseline_f1:.4f}")

multitask_model, multitask_acc, multitask_f1 = train_multitask()
print(f"[MultiTask]  Acc: {multitask_acc:.4f}, F1: {multitask_f1:.4f}")

stage1_model = train_stage1()
stage2_model, stage2_acc, stage2_f1 = train_stage2(stage1_model)
print(f"[Two-stage]  Acc: {stage2_acc:.4f}, F1: {stage2_f1:.4f}")

print("\n==== Comparison results ====")
print(f"Baseline   -> Acc: {baseline_acc:.4f}, F1: {baseline_f1:.4f}")
print(f"Multi-task -> Acc: {multitask_acc:.4f}, F1: {multitask_f1:.4f}")
print(f"Two-stage  -> Acc: {stage2_acc:.4f}, F1: {stage2_f1:.4f}")



