import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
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

# 标签处理：0/1
Y = (Y_raw > 0).astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_val, M_train, M_val, Y_train, Y_val = train_test_split(
    X, M, Y, test_size=0.2, random_state=42
)

# =====================
# 2. Dataset
# =====================
class MultiLabelDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X)
        self.Y = torch.tensor(Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

train_dataset = MultiLabelDataset(X_train, Y_train)
val_dataset = MultiLabelDataset(X_val, Y_val)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ImprovedBaseline(nn.Module):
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
# 4. 训练与评估函数
# =====================

def compute_pos_weight(Y_train):
    """为每个标签计算正样本权重"""
    pos = np.sum(Y_train, axis=0)
    neg = Y_train.shape[0] - pos
    pos_weight = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32).to(device)
    return pos_weight

pos_weight = compute_pos_weight(Y_train)

loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

def train_model(epochs=30, lr=1e-3):
    model = ImprovedBaseline().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        if (epoch+1) % 5 == 0:
            acc, f1 = evaluate_model(model)
            print(f"Epoch {epoch+1}/{epochs} -> Acc: {acc:.4f}, F1: {f1:.4f}")

    return model

def evaluate_model(model, threshold=0.2):
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = (torch.sigmoid(logits) > threshold).float()
            preds_all.append(preds.cpu().numpy())
            targets_all.append(y.cpu().numpy())

    preds_all = np.vstack(preds_all)
    targets_all = np.vstack(targets_all)

    f1 = f1_score(targets_all, preds_all, average="macro", zero_division=0)
    acc = (preds_all == targets_all).mean()

    print(classification_report(targets_all, preds_all, zero_division=0))
    return acc, f1


# =====================
# 5. 主流程
# =====================
print("==== 开始训练 ====")
model = train_model()
acc, f1 = evaluate_model(model)
print(f"\n最终结果 -> Acc: {acc:.4f}, F1: {f1:.4f}")
