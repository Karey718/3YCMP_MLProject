import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report

# =====================
# 1. 数据读取与处理
# =====================
file_path = "FHT_embedding_data.xlsx"
df = pd.read_excel(file_path)

col = 3
A_cols = list(range(col, col + 64))  # 64列向量
B_cols = list(range(col + 64, col + 72))  # 8列测量数
C_cols = list(range(col + 72, col + 120))  # 48列结果

X = df.iloc[:, A_cols].values.astype(np.float32)
M = df.iloc[:, B_cols].values.astype(np.float32)
Y_raw = df.iloc[:, C_cols].values.astype(np.float32)

# 标签处理
Y = (Y_raw > 0).astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_val, M_train, M_val, Y_train, Y_val = train_test_split(
    X, M, Y, test_size=0.2, random_state=42
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# 2. Dataset
# =====================
class MultiLabelBaseDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X)
        self.Y = torch.tensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

class MultiTaskDataset(Dataset):
    def __init__(self, X, M, Y):
        self.X = torch.tensor(X)
        self.M = torch.tensor(M)
        self.Y = torch.tensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.M[idx], self.Y[idx]

base_train_dataset = MultiLabelBaseDataset(X_train, Y_train)
base_val_dataset = MultiLabelBaseDataset(X_val, Y_val)

base_train_loader = DataLoader(base_train_dataset, batch_size=64, shuffle=True)
base_val_loader = DataLoader(base_val_dataset, batch_size=64)

train_dataset = MultiTaskDataset(X_train, M_train, Y_train)
val_dataset = MultiTaskDataset(X_val, M_val, Y_val)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

# =====================
# 3. 计算 pos_weight
# =====================
def compute_pos_weight(Y_train):
    pos = np.sum(Y_train, axis=0)
    neg = Y_train.shape[0] - pos
    pos_weight = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32).to(device)
    return pos_weight

pos_weight = compute_pos_weight(Y_train)
bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
mse_loss_fn = nn.MSELoss()

# =====================
# 4. Baseline 模型
# =====================
class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 48)
        )

    def forward(self, x):
        return self.net(x)

# =====================
# Baseline 训练函数
# =====================
def train_baseline(epochs=30, lr=1e-3):
    model = Baseline().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for x, y in base_train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = bce_loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        if (epoch+1) % 5 == 0:
            acc, f1 = evaluate_baseline(model)
            print(f"Epoch {epoch+1}/{epochs} -> Acc: {acc:.4f}, F1: {f1:.4f}")

    return model

# =====================
# 5. Multi-task 模型
# =====================
class MultiTaskModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
        )
        # 回归头
        self.reg_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )
        # 分类头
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
# Multi-task 训练函数
# =====================
def train_multitask(alpha=0.2, beta=0.8, epochs=30, lr=1e-3):
    model = MultiTaskModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for x, m, y in train_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            optimizer.zero_grad()
            m_pred, y_logits = model(x)
            loss = alpha * mse_loss_fn(m_pred, m) + beta * bce_loss_fn(y_logits, y)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 5 == 0:
            loss_val, acc, f1 = evaluate_multitask(model)
            print(f"Epoch {epoch+1}/{epochs} -> Val Loss: {loss_val:.4f}, Acc: {acc:.4f}, F1: {f1:.4f}")
    return model

# =====================
# 6. Two-stage 模型
# =====================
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

# =====================
# Two-stage 训练函数
# =====================
def train_stage1(epochs=20, lr=1e-3):
    model = Stage1Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        for x, m, _ in train_loader:
            x, m = x.to(device), m.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), m)
            loss.backward()
            optimizer.step()
    return model

def train_stage2(stage1_model, epochs=20, lr=1e-3, threshold=0.2):
    # teacher forcing: 使用真实 M
    X_new, Y_new = [], []
    with torch.no_grad():
        for x, m, y in train_loader:
            x = x.to(device)
            X_new.append(torch.cat([x, m.to(device)], dim=1))
            Y_new.append(y.to(device))
    X_train2 = torch.cat(X_new)
    Y_train2 = torch.cat(Y_new)

    train_dl = DataLoader(TensorDataset(X_train2, Y_train2), batch_size=64, shuffle=True)
    model = Stage2Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch in range(epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
    return model

# =====================
# 7. 评估函数
# =====================
def evaluate_baseline(model, threshold=0.2):
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, y in base_val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = (torch.sigmoid(logits) > threshold).float()
            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)
    acc = (preds_all == targets_all).mean()
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    print(classification_report(targets_all, preds_all, zero_division=0))
    return acc, f1

def evaluate_multitask(model, threshold=0.2, alpha=0.2, beta=0.8):
    model.eval()
    total_loss = 0
    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, m, y in val_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            m_pred, y_logits = model(x)
            loss = alpha * mse_loss_fn(m_pred, m) + beta * bce_loss_fn(y_logits, y)
            total_loss += loss.item()
            preds = (torch.sigmoid(y_logits) > threshold).float()
            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)
    acc = (preds_all == targets_all).mean()
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    print(classification_report(targets_all, preds_all, zero_division=0))
    return total_loss / len(val_loader), acc, f1

def evaluate_two_stage(stage1_model, stage2_model, threshold=0.2):
    stage1_model.eval()
    stage2_model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, _, y in val_loader:
            x, y = x.to(device), y.to(device)
            m_hat = stage1_model(x)
            x2 = torch.cat([x, m_hat], dim=1)
            logits = stage2_model(x2)
            preds = (torch.sigmoid(logits) > threshold).float()
            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)
    acc = (preds_all == targets_all).mean()
    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    print(classification_report(targets_all, preds_all, zero_division=0))
    return acc, f1

# =====================
# 主流程
# =====================
print("==== Baseline训练 ====")
baseline_model = train_baseline()
bl_acc, bl_f1 = evaluate_baseline(baseline_model)
print(f"\nBaseline -> Acc: {bl_acc:.4f}, F1: {bl_f1:.4f}")

print("\n==== Multi-task 训练 ====")
multitask_model = train_multitask()
mt_loss, mt_acc, mt_f1 = evaluate_multitask(multitask_model)
print(f"Multi-task -> Loss: {mt_loss:.4f}, Acc: {mt_acc:.4f}, F1: {mt_f1:.4f}")

print("\n==== Two-stage 训练 ====")
stage1_model = train_stage1()
stage2_model = train_stage2(stage1_model)
ts_acc, ts_f1 = evaluate_two_stage(stage1_model, stage2_model)
print(f"Two-stage -> Acc: {ts_acc:.4f}, F1: {ts_f1:.4f}")

print("\n==== 最终结果 ====")
print(f"Baseline -> Acc: {bl_acc:.4f}, F1: {bl_f1:.4f}")
print(f"Multi-task -> Acc: {mt_acc:.4f}, F1: {mt_f1:.4f}")
print(f"Two-stage -> Acc: {ts_acc:.4f}, F1: {ts_f1:.4f}")