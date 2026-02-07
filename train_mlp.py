import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

# --------------------
# Model Definition
# --------------------
class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(128, 64, 32), dropout=0.2):
        super().__init__()
        layers = []
        dims = (input_dim, *hidden_dims)
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


# --------------------
# Data Loading & Prep
# --------------------
print("Loading dataset ...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# Rename columns to match CSV style
new_cols = {}
for col in df.columns:
    parts = col.split()
    if parts[0] == "mean":
        new_cols[col] = f"{parts[1]}_mean"
    elif parts[0] == "worst":
        new_cols[col] = f"{parts[1]}_worst"
    elif parts[1] == "error":
        new_cols[col] = f"{parts[0]}_se"
    else:
        new_cols[col] = col

df = df.rename(columns=new_cols)

# Target
le = LabelEncoder()
target_col = "diagnosis"
df[target_col] = le.fit_transform(np.array(["M" if t == 0 else "B" for t in data.target]))

X = df.drop(columns=[target_col])
y = df[target_col].values

# Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# To tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

# --------------------
# Train Config
# --------------------
input_dim = X.shape[1]
hidden_dims = (128, 64, 32)
dropout = 0.2
lr = 1e-3
weight_decay = 1e-4
max_epochs = 200
batch_size = 32
patience = 15

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(input_dim, hidden_dims, dropout).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

# Dataloaders
train_ds = torch.utils.data.TensorDataset(X_train_t, y_train_t)
val_ds = torch.utils.data.TensorDataset(X_val_t, y_val_t)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)

best_auc = -np.inf
best_state = None
no_improve = 0

print("Training MLP ...")
for epoch in range(1, max_epochs + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)

    # Validation
    model.eval()
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            all_logits.append(logits.cpu())
            all_targets.append(yb.cpu())
    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy()
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    val_loss = criterion(torch.tensor(logits), torch.tensor(targets)).item()
    val_auc = roc_auc_score(targets, probs)
    val_acc = accuracy_score(targets, preds)

    print(
        f"Epoch {epoch:03d} | loss={train_loss/len(train_ds):.4f} "
        f"val_loss={val_loss:.4f} val_auc={val_auc:.4f} val_acc={val_acc:.4f}"
    )

    # Early stopping on AUC
    if val_auc > best_auc + 1e-4:
        best_auc = val_auc
        best_state = model.state_dict()
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}, best AUC={best_auc:.4f}")
            break

# Load best state
if best_state is not None:
    model.load_state_dict(best_state)

# Final metrics
model.eval()
with torch.no_grad():
    logits = model(X_val_t.to(device)).cpu().numpy()
probs = 1 / (1 + np.exp(-logits))
preds = (probs >= 0.5).astype(int)
val_auc = roc_auc_score(y_val, probs)
val_acc = accuracy_score(y_val, preds)
print("Final Validation AUC:", round(val_auc, 4))
print("Final Validation Acc:", round(val_acc, 4))
print(classification_report(y_val, preds, target_names=["Benign", "Malignant"]))

# --------------------
# Save artifacts
# --------------------
save_dict = {
    "model_type": "torch_mlp",
    "state_dict": model.state_dict(),
    "input_dim": input_dim,
    "hidden_dims": hidden_dims,
    "dropout": dropout,
    "columns": X.columns.tolist(),
    "scaler": scaler,
    "label_encoder": le,
}

model_path = "breast_cancer_model.pkl"
joblib.dump(save_dict, model_path)
print(f"Saved Torch MLP to {model_path}")

data_path = "breast_cancer_data.csv"
df.to_csv(data_path, index_label="id")
print(f"Saved data to {data_path}")
