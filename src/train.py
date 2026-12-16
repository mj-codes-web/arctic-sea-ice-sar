import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from .data import IcebergDS
from .model import IcebergCNN


def predict_logits(model, dl, device):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, ab, _ in dl:
            out.append(model(xb.to(device), ab.to(device)).cpu())
    return torch.cat(out).numpy()


def train_fold(X, angle, y, tr_idx, va_idx, device, epochs=40, lr=1e-3, batch_size=32):
    """Train one model with a cosine schedule; returns the LAST-epoch model and val logits."""
    model = IcebergCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = DataLoader(IcebergDS(X, angle, y, tr_idx, augment=True), batch_size=batch_size, shuffle=True)
    va = DataLoader(IcebergDS(X, angle, y, va_idx), batch_size=64)
    for _ in range(epochs):
        model.train()
        for xb, ab, yb in tr:
            xb, ab, yb = xb.to(device), ab.to(device), yb.to(device)
            opt.zero_grad()
            criterion(model(xb, ab), yb).backward()
            opt.step()
        sched.step()
    return model, predict_logits(model, va, device)


def cross_validate(X, angle, y, device, n_splits=5, epochs=40, seed=42, save_dir=None):
    """Stratified k-fold. Returns out-of-fold logits for every sample."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype="float32")
    for k, (tr_idx, va_idx) in enumerate(skf.split(np.arange(len(y)), y)):
        model, logits = train_fold(X, angle, y, tr_idx, va_idx, device, epochs=epochs)
        oof[va_idx] = logits
        if save_dir:
            torch.save(model.state_dict(), f"{save_dir}/cnn_fold{k}.pt")
        p = 1 / (1 + np.exp(-logits))
        print(f"Fold {k+1} | AUC {roc_auc_score(y[va_idx], p):.3f} | acc {((p > 0.5) == y[va_idx]).mean():.3f}")
    return oof
