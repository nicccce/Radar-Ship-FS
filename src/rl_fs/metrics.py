"""Standardized evaluation metrics, downstream classifiers (LR / 3-seed MLP), redundancy, and stability."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


class ReportMLP(nn.Module):
    """Standard 3-layer MLP classifier (d -> 128 -> 64 -> 1, ReLU, Dropout 0.3)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_params(in_dim: int) -> tuple[int, int]:
    """Return trainable parameter counts (LR params, MLP params) for input dimension d."""
    lr_p = in_dim + 1
    mlp_p = (in_dim * 128 + 128) + (128 * 64 + 64) + (64 * 1 + 1)
    return lr_p, mlp_p


def train_eval_report_mlp(
    X_fit: np.ndarray,
    y_fit01: np.ndarray,
    X_val: np.ndarray,
    y_val01: np.ndarray,
    X_test: np.ndarray,
    y_test01: np.ndarray,
    *,
    lr: float = 1e-3,
    seed: int = 0,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> tuple[float, float, int]:
    """Train ReportMLP with validation early stopping and evaluate on the test set."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    model = ReportMLP(X_fit.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    X_f_t = torch.from_numpy(X_fit.astype(np.float32)).to(device)
    y_f_t = torch.from_numpy(y_fit01.astype(np.float32)).to(device)
    X_v_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
    y_v_t = torch.from_numpy(y_val01.astype(np.int64)).to(device)
    X_te_t = torch.from_numpy(X_test.astype(np.float32)).to(device)
    y_te_t = torch.from_numpy(y_test01.astype(np.int64)).to(device)

    n_fit = len(X_fit)
    best_val = -1.0
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        for s in range(0, n_fit, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_f_t[idx]), y_f_t[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v_pred = (model(X_v_t) >= 0.0).long()
            v_acc = float((v_pred == y_v_t).float().mean().item())

        if v_acc > best_val + 1e-6:
            best_val = v_acc
            best_ep = ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_pred = (model(X_te_t) >= 0.0).long()
        te_acc = float((te_pred == y_te_t).float().mean().item())
    return best_val, te_acc, best_ep


def eval_subset_report_mlp_3seed(
    X_train: np.ndarray,
    y_train01: np.ndarray,
    X_test: np.ndarray,
    y_test01: np.ndarray,
    subset_indices: Sequence[int],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Evaluate a feature subset using the 3-seed ReportMLP protocol (lr chosen on validation set)."""
    sub = list(subset_indices)
    sc = StandardScaler()
    X_fit = sc.fit_transform(X_train[fit_idx][:, sub])
    X_val = sc.transform(X_train[val_idx][:, sub])
    X_te = sc.transform(X_test[:, sub])

    y_fit = y_train01[fit_idx]
    y_val = y_train01[val_idx]

    best_lr = 1e-3
    best_v0 = -1.0
    for lr in (1e-3, 3e-4):
        v0, _, _ = train_eval_report_mlp(X_fit, y_fit, X_val, y_val, X_te, y_test01, lr=lr, seed=0, device=device)
        if v0 > best_v0:
            best_v0 = v0
            best_lr = lr

    te_accs = []
    val_accs = []
    for s in seeds:
        va, ta, _ = train_eval_report_mlp(X_fit, y_fit, X_val, y_val, X_te, y_test01, lr=best_lr, seed=s, device=device)
        val_accs.append(va)
        te_accs.append(ta)

    arr = np.asarray(te_accs, dtype=np.float64)
    return {
        "lr": best_lr,
        "val_mean": round(float(np.mean(val_accs)), 4),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=0)), 4),
        "per_seed": [round(float(x), 4) for x in te_accs],
    }


def eval_subset_lr(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    subset_indices: Sequence[int],
) -> dict:
    """Evaluate a feature subset using StandardScaler + LogisticRegression(C=1.0, lbfgs, max_iter=3000)."""
    sub = list(subset_indices)
    sc = StandardScaler()
    Xf = sc.fit_transform(X_fit[:, sub])
    Xt = sc.transform(X_test[:, sub])
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=42)
    clf.fit(Xf, y_fit)
    pred = clf.predict(Xt)
    acc = float(accuracy_score(y_test, pred))
    macro_f1 = float(f1_score(y_test, pred, average="macro"))
    return {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4), "pred": pred}


def compute_redundancy_stats(X_train: np.ndarray, subset_indices: Sequence[int]) -> dict:
    """Compute pairwise linear correlation statistics: avg|r|, max|r|, and |r|>0.8 pair ratio."""
    sub = list(subset_indices)
    n = len(sub)
    if n < 2:
        return {"avg_abs_r": 0.0, "max_abs_r": 0.0, "high_corr_gt08_pct": 0.0, "high_corr_gt08_count": 0, "n_pairs": 0}
    corr = np.abs(np.corrcoef(X_train[:, sub], rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    tri_i, tri_j = np.triu_indices(n, k=1)
    vals = corr[tri_i, tri_j]
    return {
        "avg_abs_r": round(float(vals.mean()), 4),
        "max_abs_r": round(float(vals.max()), 4),
        "high_corr_gt08_pct": round(float((vals > 0.8).mean() * 100.0), 2),
        "high_corr_gt08_count": int((vals > 0.8).sum()),
        "n_pairs": int(len(vals)),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval."""
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def kuncheva_index(s1: set[int], s2: set[int], D: int, k: int) -> float:
    """Compute Kuncheva corrected consistency index between two k-element subsets of D features."""
    r = len(s1 & s2)
    return float((r * D - k * k) / float(k * (D - k)))


def single_feature_acc_ranking(X_tr_scaled: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> list[int]:
    """Single-feature 5-fold CV LogisticRegression accuracy ranking baseline."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(skf.split(X_tr_scaled, y_tr))
    n_features = X_tr_scaled.shape[1]
    scores = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        col = X_tr_scaled[:, [j]]
        accs = []
        for tr_i, va_i in splits:
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=seed)
            clf.fit(col[tr_i], y_tr[tr_i])
            accs.append(accuracy_score(y_tr[va_i], clf.predict(col[va_i])))
        scores[j] = float(np.mean(accs))
    return np.argsort(-scores).tolist()
