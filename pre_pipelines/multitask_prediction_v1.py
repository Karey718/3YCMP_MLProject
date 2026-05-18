import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =====================
# 1. 数据读取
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

# =====================
# 2. 标签处理（正负分类）
# =====================

Y = (Y_raw > 0).astype(np.float32)

# =====================
# 3. 标准化（很重要）
# =====================

scaler = StandardScaler()
X = scaler.fit_transform(X)

# =====================
# 4. 划分数据
# =====================

X_train, X_val, M_train, M_val, Y_train, Y_val = train_test_split(
    X, M, Y, test_size=0.2, random_state=42
)

# =====================
# 5. Dataset定义
# =====================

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

# =====================
# 6. 模型定义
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MultiTaskModel().to(device)

# =====================
# 7. 损失函数
# =====================

mse_loss = nn.MSELoss()
bce_loss = nn.BCEWithLogitsLoss()

alpha = 0.2  # 测量任务权重
beta = 0.8  # 主任务权重

# =====================
# 8. 优化器
# =====================

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# =====================
# 9. 训练函数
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
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

    return model

def train_stage1():
    model = Stage1Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(20):
        model.train()
        for x, m, _ in train_loader:
            x, m = x.to(device), m.to(device)

            optimizer.zero_grad()
            pred = model(x)
            loss = loss_fn(pred, m)
            loss.backward()
            optimizer.step()

    return model

def build_stage2_data(stage1_model, loader):
    stage1_model.eval()

    X_list, Y_list = [], []

    with torch.no_grad():
        for x, _, y in loader:
            x = x.to(device)

            m_hat = stage1_model(x)
            new_x = torch.cat([x, m_hat], dim=1)

            X_list.append(new_x.cpu())
            Y_list.append(y)

    return torch.cat(X_list), torch.cat(Y_list)

def train_stage2(stage1_model):
    X_train2, Y_train2 = build_stage2_data(stage1_model, train_loader)
    X_val2, Y_val2 = build_stage2_data(stage1_model, val_loader)

    train_ds = torch.utils.data.TensorDataset(X_train2, Y_train2)
    val_ds = torch.utils.data.TensorDataset(X_val2, Y_val2)

    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)

    model = Stage2Model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(20):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

    return model

def train_epoch():
    model.train()
    total_loss = 0

    for x, m, y in train_loader:
        x, m, y = x.to(device), m.to(device), y.to(device)

        optimizer.zero_grad()

        m_pred, y_logits = model(x)

        loss_m = mse_loss(m_pred, m)
        loss_y = bce_loss(y_logits, y)

        loss = alpha * loss_m + beta * loss_y

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


# =====================
# 10. 验证函数
# =====================

def evaluate():
    model.eval()
    total_loss = 0

    correct = 0
    total = 0

    with torch.no_grad():
        for x, m, y in val_loader:
            x, m, y = x.to(device), m.to(device), y.to(device)

            m_pred, y_logits = model(x)

            loss_m = mse_loss(m_pred, m)
            loss_y = bce_loss(y_logits, y)
            loss = alpha * loss_m + beta * loss_y

            total_loss += loss.item()

            # 计算分类准确率
            preds = torch.sigmoid(y_logits) > 0.5
            correct += (preds == y).sum().item()
            total += y.numel()

    acc = correct / total
    return total_loss / len(val_loader), acc

def evaluate_model(model, loader, is_stage2=False, stage1_model=None):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, _, y in loader:
            x, y = x.to(device), y.to(device)

            if is_stage2:
                m_hat = stage1_model(x)
                x = torch.cat([x, m_hat], dim=1)

            logits = model(x)
            preds = torch.sigmoid(logits) > 0.5

            correct += (preds == y).sum().item()
            total += y.numel()

    return correct / total


# =====================
# 11. 训练循环
# =====================

epochs = 30

for epoch in range(epochs):
    train_loss = train_epoch()
    val_loss, val_acc = evaluate()

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    print("-" * 40)

# =====================
# 12. 保存模型
# =====================

torch.save(model.state_dict(), "multitask_model.pth")

# 1. Baseline
baseline_model = train_baseline()
baseline_acc = evaluate_model(baseline_model, val_loader)

# 2. Multi-task
multitask_acc = evaluate()[1]

# 3. Two-stage
stage1_model = train_stage1()
stage2_model = train_stage2(stage1_model)
stage2_acc = evaluate_model(stage2_model, val_loader, True, stage1_model)

# 输出结果
print("==== Comparison results ====")
print(f"Baseline:   {baseline_acc:.4f}")
print(f"Multi-task: {multitask_acc:.4f}")
print(f"Two-stage:  {stage2_acc:.4f}")