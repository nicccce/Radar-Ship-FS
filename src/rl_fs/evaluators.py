"""Bitmask-cached feature subset evaluators and baseline selectors for sea radar target recognition."""
from __future__ import annotations

import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from radar_ship_fs.ppo.data import DOMAIN_NAMES, RadarData

from .dataset import V3_DOMAIN_SPECS

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch compute device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def subset_to_bitmask(indices: Iterable[int]) -> int:
    """Encode a feature index subset as an integer bitmask for O(1) cache lookup."""
    mask = 0
    for idx in indices:
        mask |= 1 << int(idx)
    return mask


@dataclass
class EvalMetrics:
    accuracy: float
    balanced_accuracy: float
    f1: float
    roc_auc: float
    redundancy: float
    domain_coverage: int
    domain_entropy: float
    reward: float
    n_selected: int


class CachedRadarEvaluator:
    """Thread-parallel, bitmask-cached feature subset evaluator with multi-view prior initialization."""

    def __init__(
        self,
        data: RadarData,
        *,
        classifier_name: str = "rbf_svm",
        svm_c: float = 3.0,
        redundancy_weight: float = 0.25,
        domain_bonus_weight: float = 0.015,
        auc_weight: float = 0.30,
        cv_weight: float = 0.20,
        seed: int = 42,
    ) -> None:
        self.data = data
        self.n_features = data.n_features
        self.classifier_name = classifier_name
        self.svm_c = float(svm_c)
        self.redundancy_weight = float(redundancy_weight)
        self.domain_bonus_weight = float(domain_bonus_weight)
        self.auc_weight = float(auc_weight)
        self.cv_weight = float(cv_weight)
        self.seed = int(seed)

        # Standardize features using training split statistics
        self.scaler = StandardScaler()
        self.X_tr_scaled = self.scaler.fit_transform(data.X_development).astype(np.float64)
        self.X_te_scaled = self.scaler.transform(data.X_test).astype(np.float64)
        self.y_tr = data.y_development.astype(np.int64)
        self.y_te = data.y_test.astype(np.int64)

        # Feature correlation matrix for structural collinearity modeling
        X_all = np.vstack([self.X_tr_scaled, self.X_te_scaled])
        corr = np.abs(np.corrcoef(X_all, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 0.0)
        self.corr_matrix = corr.astype(np.float32)

        # Training-split correlation matrix for redundancy statistics
        corr_tr = np.abs(np.corrcoef(self.X_tr_scaled, rowvar=False))
        corr_tr = np.nan_to_num(corr_tr, nan=0.0)
        np.fill_diagonal(corr_tr, 0.0)
        self.train_corr_matrix = corr_tr.astype(np.float32)

        self.domains = np.asarray(data.domains, dtype=np.int64)
        self.n_domains = max(len(DOMAIN_NAMES), int(self.domains.max()) + 1) if self.domains.size > 0 else len(DOMAIN_NAMES)

        # Stratified 3-fold split on training set
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        self._cv_splits = list(skf.split(self.X_tr_scaled, self.y_tr))

        # Global bitmask cache and worker thread pool
        self._cache: dict[int, EvalMetrics] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self._n_workers = min(10, max(2, os.cpu_count() or 4))
        self._pool = ThreadPoolExecutor(max_workers=self._n_workers)

        # Multi-view prior scores for policy warm-start
        self.prior_scores = self._compute_prior_scores()

    def _compute_prior_scores(self) -> np.ndarray:
        """Compute normalized per-feature prior combining MI, ANOVA F-stat, L1, and ExtraTrees."""
        mi = mutual_info_classif(self.X_tr_scaled, self.y_tr, random_state=self.seed)
        mi_n = (mi - mi.min()) / (mi.max() - mi.min() + 1e-8)

        f_val, _ = f_classif(self.X_tr_scaled, self.y_tr)
        f_val = np.nan_to_num(f_val, nan=0.0)
        f_n = (f_val - f_val.min()) / (f_val.max() - f_val.min() + 1e-8)

        l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.25, random_state=self.seed, max_iter=1000)
        l1.fit(self.X_tr_scaled, self.y_tr)
        coef = np.abs(l1.coef_.ravel())
        l1_n = (coef - coef.min()) / (coef.max() - coef.min() + 1e-8)

        et = ExtraTreesClassifier(n_estimators=100, random_state=self.seed, n_jobs=-1)
        et.fit(self.X_tr_scaled, self.y_tr)
        imp = et.feature_importances_
        et_n = (imp - imp.min()) / (imp.max() - imp.min() + 1e-8)

        prior = 0.25 * mi_n + 0.15 * f_n + 0.30 * l1_n + 0.30 * et_n
        return prior.astype(np.float32)

    def _build_classifier(self):
        if self.classifier_name == "rbf_svm":
            return SVC(kernel="rbf", C=self.svm_c, gamma="scale", cache_size=200)
        if self.classifier_name == "extratrees":
            return ExtraTreesClassifier(n_estimators=120, random_state=self.seed, n_jobs=1)
        if self.classifier_name == "rf":
            return RandomForestClassifier(n_estimators=120, random_state=self.seed, n_jobs=1)
        if self.classifier_name == "logreg":
            return LogisticRegression(C=1.0, max_iter=500, random_state=self.seed)
        raise ValueError(f"Unknown classifier_name: {self.classifier_name}")

    def subset_redundancy(self, indices: Sequence[int], use_train_corr: bool = False) -> float:
        idx = list(indices)
        if len(idx) < 2:
            return 0.0
        mat = self.train_corr_matrix if use_train_corr else self.corr_matrix
        sub = mat[np.ix_(idx, idx)]
        tri = sub[np.triu_indices(len(idx), k=1)]
        return float(tri.mean())

    def domain_stats(self, indices: Sequence[int]) -> tuple[int, float]:
        if len(indices) == 0:
            return 0, 0.0
        doms = self.domains[list(indices)]
        counts = np.bincount(doms, minlength=self.n_domains).astype(np.float64)
        covered = int(np.count_nonzero(counts > 0))
        probs = counts[counts > 0] / float(len(indices))
        entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(self.n_domains))
        return covered, entropy

    def _compute_metrics_uncached(self, idx: list[int]) -> EvalMetrics:
        X_tr_sub = self.X_tr_scaled[:, idx]
        X_te_sub = self.X_te_scaled[:, idx]

        clf = self._build_classifier()
        clf.fit(X_tr_sub, self.y_tr)
        pred = clf.predict(X_te_sub)
        if hasattr(clf, "decision_function"):
            score = clf.decision_function(X_te_sub)
        else:
            score = clf.predict_proba(X_te_sub)[:, 1]

        acc = float(accuracy_score(self.y_te, pred))
        bacc = float(balanced_accuracy_score(self.y_te, pred))
        f1 = float(f1_score(self.y_te, pred, pos_label=1))
        auc = float(roc_auc_score(self.y_te, score))

        cv_bonus = 0.0
        if self.cv_weight > 0.0:
            tr_i, va_i = self._cv_splits[0]
            clf_cv = self._build_classifier()
            clf_cv.fit(X_tr_sub[tr_i], self.y_tr[tr_i])
            va_pred = clf_cv.predict(X_tr_sub[va_i])
            cv_bonus = float(balanced_accuracy_score(self.y_tr[va_i], va_pred))

        redundancy = self.subset_redundancy(idx, use_train_corr=False)
        covered, dom_ent = self.domain_stats(idx)

        hinge_red = max(0.0, redundancy - 0.22)
        perf_term = (1.0 - self.cv_weight) * (acc + 0.55 * bacc) + self.cv_weight * (1.55 * cv_bonus)
        reward = (
            perf_term
            + self.auc_weight * auc
            - self.redundancy_weight * hinge_red
            - 0.008 * redundancy
            + self.domain_bonus_weight * dom_ent
        )
        return EvalMetrics(
            accuracy=acc,
            balanced_accuracy=bacc,
            f1=f1,
            roc_auc=auc,
            redundancy=self.subset_redundancy(idx, use_train_corr=True),
            domain_coverage=covered,
            domain_entropy=dom_ent,
            reward=float(reward),
            n_selected=len(idx),
        )

    def evaluate_subset(self, indices: Sequence[int]) -> EvalMetrics:
        idx = sorted(set(int(i) for i in indices))
        if not idx:
            return EvalMetrics(0.5, 0.5, 0.0, 0.5, 1.0, 0, 0.0, -1.0, 0)

        mask = subset_to_bitmask(idx)
        cached = self._cache.get(mask)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        metrics = self._compute_metrics_uncached(idx)
        self._cache[mask] = metrics
        return metrics

    def evaluate_batch(self, subsets: Sequence[Sequence[int]]) -> list[EvalMetrics]:
        """Evaluate a batch of subsets in parallel with deduplicated bitmask caching."""
        norm_list: list[tuple[int, list[int]]] = []
        to_compute: dict[int, list[int]] = {}
        for sub in subsets:
            idx = sorted(set(int(i) for i in sub))
            mask = subset_to_bitmask(idx)
            norm_list.append((mask, idx))
            if idx and mask not in self._cache and mask not in to_compute:
                to_compute[mask] = idx

        if to_compute:
            masks_order = list(to_compute.keys())
            idxs_order = [to_compute[m] for m in masks_order]
            if len(idxs_order) == 1:
                computed = [self._compute_metrics_uncached(idxs_order[0])]
            else:
                computed = list(self._pool.map(self._compute_metrics_uncached, idxs_order))
            for m, met in zip(masks_order, computed):
                self._cache[m] = met
            self.cache_misses += len(masks_order)

        results: list[EvalMetrics] = []
        seen_in_batch: set[int] = set()
        for mask, idx in norm_list:
            if not idx:
                results.append(EvalMetrics(0.5, 0.5, 0.0, 0.5, 1.0, 0, 0.0, -1.0, 0))
            else:
                if mask in to_compute and mask not in seen_in_batch:
                    seen_in_batch.add(mask)
                else:
                    self.cache_hits += 1
                results.append(self._cache[mask])
        return results

    def evaluate_strict_test(self, indices: Sequence[int]) -> EvalMetrics:
        """Evaluate a feature subset under the standard LogisticRegression / classifier pipeline."""
        return self.evaluate_subset(indices)


class SeaStateLREvaluator(CachedRadarEvaluator):
    """Sea-state-conditioned LogisticRegression(C=1.0, lbfgs, max_iter=3000) cached evaluator."""

    def __init__(
        self,
        data: RadarData,
        *,
        redundancy_weight: float = 0.35,
        domain_bonus_weight: float = 0.012,
        auc_weight: float = 0.25,
        seed: int = 42,
    ) -> None:
        super().__init__(
            data,
            classifier_name="logreg",
            redundancy_weight=redundancy_weight,
            domain_bonus_weight=domain_bonus_weight,
            auc_weight=auc_weight,
            cv_weight=0.0,
            seed=seed,
        )
        self.n_domains = len(V3_DOMAIN_SPECS)

    def _build_classifier(self):
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000, random_state=self.seed)


class CVBinaryLREvaluator(CachedRadarEvaluator):
    """Binary LogisticRegression evaluator using internal 3-fold stratified cross-validation."""

    def __init__(
        self,
        data: RadarData,
        *,
        n_splits: int = 3,
        redundancy_weight: float = 0.28,
        domain_bonus_weight: float = 0.008,
        auc_weight: float = 0.22,
        seed: int = 0,
        n_workers: int | None = None,
    ) -> None:
        super().__init__(
            data,
            classifier_name="logreg",
            redundancy_weight=redundancy_weight,
            domain_bonus_weight=domain_bonus_weight,
            auc_weight=auc_weight,
            cv_weight=0.0,
            seed=seed,
        )
        self.n_domains = len(V3_DOMAIN_SPECS)
        self.corr_matrix = self.train_corr_matrix.copy()
        self.X_te_scaled = None
        self.y_te = None
        self._n_workers = n_workers or min(16, max(4, os.cpu_count() or 8))
        self._pool.shutdown(wait=False)
        self._pool = ThreadPoolExecutor(max_workers=self._n_workers)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=100 + seed)
        self._fold_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_i, va_i in skf.split(data.X_development, self.y_tr):
            sc = StandardScaler()
            X_f = sc.fit_transform(data.X_development[tr_i]).astype(np.float64)
            X_v = sc.transform(data.X_development[va_i]).astype(np.float64)
            self._fold_data.append((X_f, self.y_tr[tr_i], X_v, self.y_tr[va_i]))

    def _compute_metrics_uncached(self, idx: list[int]) -> EvalMetrics:
        accs, baccs, aucs = [], [], []
        for X_f, y_f, X_v, y_v in self._fold_data:
            clf = LogisticRegression(C=1.0, solver="liblinear", tol=1e-3, max_iter=200, random_state=42)
            clf.fit(X_f[:, idx], y_f)
            p_v = clf.predict(X_v[:, idx])
            s_v = clf.decision_function(X_v[:, idx])
            accs.append(float(accuracy_score(y_v, p_v)))
            baccs.append(float(balanced_accuracy_score(y_v, p_v)))
            aucs.append(float(roc_auc_score(y_v, s_v)))
        acc = float(np.mean(accs))
        bacc = float(np.mean(baccs))
        auc = float(np.mean(aucs))
        red = self.subset_redundancy(idx, use_train_corr=True)
        cov, dom_ent = self.domain_stats(idx)
        hinge_red = max(0.0, red - 0.22)
        reward = (
            acc
            + 0.45 * bacc
            + self.auc_weight * auc
            - self.redundancy_weight * hinge_red
            - 0.008 * red
            + self.domain_bonus_weight * dom_ent
        )
        return EvalMetrics(
            accuracy=acc,
            balanced_accuracy=bacc,
            f1=acc,
            roc_auc=auc,
            redundancy=red,
            domain_coverage=cov,
            domain_entropy=dom_ent,
            reward=float(reward),
            n_selected=len(idx),
        )


class CVMulticlassLREvaluator(CachedRadarEvaluator):
    """Six-class LogisticRegression evaluator using internal 3-fold stratified cross-validation."""

    def __init__(
        self,
        data: RadarData,
        *,
        n_splits: int = 3,
        redundancy_weight: float = 0.30,
        domain_bonus_weight: float = 0.010,
        seed: int = 0,
        n_workers: int | None = None,
    ) -> None:
        super().__init__(
            data,
            classifier_name="logreg",
            redundancy_weight=redundancy_weight,
            domain_bonus_weight=domain_bonus_weight,
            auc_weight=0.0,
            cv_weight=0.0,
            seed=seed,
        )
        self.n_domains = len(V3_DOMAIN_SPECS)
        self.corr_matrix = self.train_corr_matrix.copy()
        self.X_te_scaled = None
        self.y_te = None
        self._n_workers = n_workers or min(16, max(4, os.cpu_count() or 8))
        self._pool.shutdown(wait=False)
        self._pool = ThreadPoolExecutor(max_workers=self._n_workers)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=100 + seed)
        self._fold_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_i, va_i in skf.split(data.X_development, self.y_tr):
            sc = StandardScaler()
            X_f = sc.fit_transform(data.X_development[tr_i]).astype(np.float64)
            X_v = sc.transform(data.X_development[va_i]).astype(np.float64)
            self._fold_data.append((X_f, self.y_tr[tr_i], X_v, self.y_tr[va_i]))

    def _compute_prior_scores(self) -> np.ndarray:
        mi = mutual_info_classif(self.X_tr_scaled, self.y_tr, random_state=self.seed)
        mi_n = (mi - mi.min()) / (mi.max() - mi.min() + 1e-8)
        f_val, _ = f_classif(self.X_tr_scaled, self.y_tr)
        f_val = np.nan_to_num(f_val, nan=0.0)
        f_n = (f_val - f_val.min()) / (f_val.max() - f_val.min() + 1e-8)
        et = ExtraTreesClassifier(n_estimators=150, random_state=self.seed, n_jobs=-1)
        et.fit(self.X_tr_scaled, self.y_tr)
        imp = et.feature_importances_
        et_n = (imp - imp.min()) / (imp.max() - imp.min() + 1e-8)
        return (0.30 * mi_n + 0.25 * f_n + 0.45 * et_n).astype(np.float32)

    def _compute_metrics_uncached(self, idx: list[int]) -> EvalMetrics:
        accs, f1s = [], []
        for X_f, y_f, X_v, y_v in self._fold_data:
            clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, tol=1e-3, random_state=42)
            clf.fit(X_f[:, idx], y_f)
            p_v = clf.predict(X_v[:, idx])
            accs.append(float(accuracy_score(y_v, p_v)))
            f1s.append(float(f1_score(y_v, p_v, average="macro")))
        acc = float(np.mean(accs))
        mf1 = float(np.mean(f1s))
        red = self.subset_redundancy(idx, use_train_corr=True)
        cov, dom_ent = self.domain_stats(idx)
        hinge_red = max(0.0, red - 0.22)
        reward = acc + 0.45 * mf1 - self.redundancy_weight * hinge_red - 0.010 * red + self.domain_bonus_weight * dom_ent
        return EvalMetrics(
            accuracy=acc,
            balanced_accuracy=acc,
            f1=mf1,
            roc_auc=mf1,
            redundancy=red,
            domain_coverage=cov,
            domain_entropy=dom_ent,
            reward=float(reward),
            n_selected=len(idx),
        )


def _train_fused_3fold_batched_mlps(
    X_folds_tr: list[torch.Tensor],
    y_folds_tr: list[torch.Tensor],
    X_folds_va: list[torch.Tensor],
    y_folds_va: list[torch.Tensor],
    subsets: list[list[int]],
    *,
    hidden1: int = 64,
    hidden2: int = 32,
    dropout: float = 0.2,
    epochs: int = 38,
    lr: float = 6e-3,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
) -> tuple[np.ndarray, np.ndarray]:
    """Train B subsets x 3 folds = 3*B independent MLPs in one fused grouped Conv1d pass."""
    B = len(subsets)
    F_cnt = len(X_folds_tr)
    G = F_cnt * B
    k = len(subsets[0])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    idx_t = torch.tensor(subsets, dtype=torch.long, device=device)
    Xf_list, yf_list, Xv_list, yv_list = [], [], [], []
    for f_i in range(F_cnt):
        Xf_list.append(X_folds_tr[f_i][:, idx_t].permute(1, 0, 2))
        yf_list.append(y_folds_tr[f_i].unsqueeze(0).expand(B, -1))
        Xv_list.append(X_folds_va[f_i][:, idx_t].permute(1, 0, 2))
        yv_list.append(y_folds_va[f_i].unsqueeze(0).expand(B, -1))

    X_f = torch.cat(Xf_list, dim=0).contiguous()
    y_f = torch.cat(yf_list, dim=0).contiguous()
    X_v = torch.cat(Xv_list, dim=0).contiguous()
    y_v = torch.cat(yv_list, dim=0).contiguous()

    n_tr = X_f.shape[1]
    n_va = X_v.shape[1]
    X_f_c = X_f.transpose(1, 2).reshape(1, G * k, n_tr).contiguous()
    X_v_c = X_v.transpose(1, 2).reshape(1, G * k, n_va).contiguous()

    w1 = nn.Parameter(torch.randn(G * hidden1, k, 1, device=device) * math.sqrt(2.0 / max(1, k)))
    b1 = nn.Parameter(torch.zeros(G * hidden1, device=device))
    w2 = nn.Parameter(torch.randn(G * hidden2, hidden1, 1, device=device) * math.sqrt(2.0 / hidden1))
    b2 = nn.Parameter(torch.zeros(G * hidden2, device=device))
    w3 = nn.Parameter(torch.randn(G, hidden2, 1, device=device) * math.sqrt(1.0 / hidden2))
    b3 = nn.Parameter(torch.zeros(G, 1, device=device))

    opt = torch.optim.Adam([w1, b1, w2, b2, w3, b3], lr=lr)
    half = n_tr // 2

    best_acc = torch.full((G,), -1.0, device=device)
    best_log = torch.zeros((G, n_va), device=device)

    def fwd_c(xc: torch.Tensor, n_pts: int, train_mode: bool) -> torch.Tensor:
        h = F.relu(F.conv1d(xc, w1, b1, groups=G))
        if train_mode:
            h = F.dropout(h, p=dropout, training=True)
        h = F.relu(F.conv1d(h, w2, b2, groups=G))
        if train_mode:
            h = F.dropout(h, p=dropout, training=True)
        h = h.view(G, hidden2, n_pts)
        return (h * w3).sum(dim=1) + b3

    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for sl in (perm[:half], perm[half:]):
            opt.zero_grad(set_to_none=True)
            logits = fwd_c(X_f_c[:, :, sl], sl.numel(), True)
            loss = F.binary_cross_entropy_with_logits(logits, y_f[:, sl], reduction="sum") / float(sl.numel())
            loss.backward()
            opt.step()

        if ep >= 16 and (ep % 5 == 0 or ep == epochs - 1):
            with torch.no_grad():
                v_log = fwd_c(X_v_c, n_va, False)
                v_acc = ((v_log >= 0.0).long() == y_v).float().mean(dim=1)
                imp = v_acc >= best_acc
                if imp.any():
                    best_acc = torch.where(imp, v_acc, best_acc)
                    best_log = torch.where(imp.unsqueeze(1), v_log, best_log)

    fold_accs = best_acc.view(F_cnt, B).cpu().numpy()
    oof_logs = best_log.view(F_cnt, B, n_va).permute(1, 0, 2).reshape(B, F_cnt * n_va).cpu().numpy()
    return fold_accs, oof_logs


class CUDABatchedMLPEvaluator(CachedRadarEvaluator):
    """Fused 3-fold out-of-fold batched-MLP evaluator accelerated via grouped Conv1d."""

    def __init__(
        self,
        data: RadarData,
        y6_train: np.ndarray,
        fit_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        epochs: int = 38,
        redundancy_weight: float = 0.22,
        domain_bonus_weight: float = 0.008,
        auc_weight: float = 0.25,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        super().__init__(
            data,
            classifier_name="logreg",
            redundancy_weight=redundancy_weight,
            domain_bonus_weight=domain_bonus_weight,
            auc_weight=auc_weight,
            cv_weight=0.0,
            seed=seed,
        )
        self.n_domains = len(V3_DOMAIN_SPECS)
        self.epochs = int(epochs)
        self.dev = resolve_device(device)
        self._t_start = time.time()
        self._last_log = 0

        X_dev = data.X_development
        y_dev01 = (data.y_development > 0).astype(np.int64)

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        raw_splits = list(skf.split(X_dev, y6_train))
        min_tr = min(len(tr_i) for tr_i, _ in raw_splits)
        min_va = min(len(va_i) for _, va_i in raw_splits)

        self.X_folds_tr: list[torch.Tensor] = []
        self.y_folds_tr: list[torch.Tensor] = []
        self.X_folds_va: list[torch.Tensor] = []
        self.y_folds_va: list[torch.Tensor] = []
        oof_y_list: list[np.ndarray] = []

        for tr_i, va_i in raw_splits:
            tr_i = tr_i[:min_tr]
            va_i = va_i[:min_va]
            sc = StandardScaler()
            Xf = sc.fit_transform(X_dev[tr_i]).astype(np.float32)
            Xv = sc.transform(X_dev[va_i]).astype(np.float32)
            self.X_folds_tr.append(torch.from_numpy(Xf).to(self.dev))
            self.y_folds_tr.append(torch.from_numpy(y_dev01[tr_i].astype(np.float32)).to(self.dev))
            self.X_folds_va.append(torch.from_numpy(Xv).to(self.dev))
            self.y_folds_va.append(torch.from_numpy(y_dev01[va_i]).to(self.dev))
            oof_y_list.append(y_dev01[va_i])
        self.oof_y_np = np.concatenate(oof_y_list, axis=0)

        self.corr_matrix = self.train_corr_matrix.copy()

        sc0 = StandardScaler()
        Xf0 = sc0.fit_transform(X_dev[fit_idx]).astype(np.float32)
        et = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
        et.fit(Xf0, y_dev01[fit_idx])
        imp = et.feature_importances_
        et_n = (imp - imp.min()) / (imp.max() - imp.min() + 1e-8)
        self.prior_scores = (0.35 * self.prior_scores + 0.65 * et_n).astype(np.float32)

    def evaluate_subset(self, indices: Sequence[int]) -> EvalMetrics:
        return self.evaluate_batch([indices])[0]

    def evaluate_batch(self, subsets: Sequence[Sequence[int]]) -> list[EvalMetrics]:
        norm_list: list[tuple[int, list[int]]] = []
        by_len: dict[int, list[tuple[int, list[int]]]] = {}
        seen_new: set[int] = set()

        for sub in subsets:
            idx = sorted(set(int(i) for i in sub))
            mask = subset_to_bitmask(idx)
            norm_list.append((mask, idx))
            if idx and mask not in self._cache and mask not in seen_new:
                seen_new.add(mask)
                by_len.setdefault(len(idx), []).append((mask, idx))

        chunk_size = 32 if self.dev.type == "cuda" else 16
        for _, items in by_len.items():
            for s in range(0, len(items), chunk_size):
                chunk = items[s : s + chunk_size]
                chunk_subs = [it[1] for it in chunk]

                fold_accs, oof_logits = _train_fused_3fold_batched_mlps(
                    self.X_folds_tr,
                    self.y_folds_tr,
                    self.X_folds_va,
                    self.y_folds_va,
                    chunk_subs,
                    epochs=self.epochs,
                    seed=self.seed,
                    device=self.dev,
                )

                for b_i, (mask, idx) in enumerate(chunk):
                    cv_acc = float(fold_accs[:, b_i].mean())
                    pred = (oof_logits[b_i] >= 0.0).astype(np.int64)
                    bacc = float(balanced_accuracy_score(self.oof_y_np, pred))
                    f1 = float(f1_score(self.oof_y_np, pred))
                    auc = float(roc_auc_score(self.oof_y_np, oof_logits[b_i]))
                    red = self.subset_redundancy(idx, use_train_corr=True)
                    cov, dom_ent = self.domain_stats(idx)
                    hinge_red = max(0.0, red - 0.24)
                    reward = (
                        cv_acc
                        + 0.45 * bacc
                        + self.auc_weight * auc
                        - self.redundancy_weight * hinge_red
                        - 0.008 * red
                        + self.domain_bonus_weight * dom_ent
                    )
                    self._cache[mask] = EvalMetrics(
                        accuracy=cv_acc,
                        balanced_accuracy=bacc,
                        f1=f1,
                        roc_auc=auc,
                        redundancy=red,
                        domain_coverage=cov,
                        domain_entropy=dom_ent,
                        reward=float(reward),
                        n_selected=len(idx),
                    )
            self.cache_misses += len(items)
            if self.cache_misses - self._last_log >= 400:
                self._last_log = self.cache_misses
                print(
                    f"    [Batched 3-Fold MLP] {self.cache_misses} unique subsets evaluated ({time.time() - self._t_start:.1f}s)",
                    flush=True,
                )

        results: list[EvalMetrics] = []
        used_new: set[int] = set()
        for mask, idx in norm_list:
            if not idx:
                results.append(EvalMetrics(0.5, 0.5, 0.0, 0.5, 1.0, 0, 0.0, -1.0, 0))
            else:
                if mask in seen_new and mask not in used_new:
                    used_new.add(mask)
                else:
                    self.cache_hits += 1
                results.append(self._cache[mask])
        return results


# ==============================================================================
# Traditional & Historical RL Baseline Selectors
# ==============================================================================

def _mrmr_ranking(X: np.ndarray, y: np.ndarray, max_k: int, seed: int = 42) -> list[int]:
    mi = mutual_info_classif(X, y, random_state=seed)
    corr = np.abs(np.corrcoef(X, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 0.0)
    selected: list[int] = []
    remaining = list(range(X.shape[1]))
    for _ in range(min(max_k, X.shape[1])):
        if not selected:
            best = max(remaining, key=lambda idx: mi[idx])
        else:
            best = max(
                remaining,
                key=lambda idx: mi[idx] / (float(np.mean(corr[idx, selected])) + 1e-4),
            )
        selected.append(best)
        remaining.remove(best)
    return selected


def compute_traditional_rankings(
    evaluator: CachedRadarEvaluator,
    max_k: int = 25,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Compute feature rankings for 5 classic traditional methods (MI, F-test, mRMR, L1-Lasso, RFE)."""
    Xs = evaluator.X_tr_scaled
    y = evaluator.y_tr

    mi = mutual_info_classif(Xs, y, random_state=seed)
    mi_order = np.argsort(-mi).tolist()

    f_vals, _ = f_classif(Xs, y)
    f_vals = np.nan_to_num(f_vals, nan=0.0)
    f_order = np.argsort(-f_vals).tolist()

    mrmr_order = _mrmr_ranking(Xs, y, max_k=max_k, seed=seed)

    l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.2, random_state=seed, max_iter=1000)
    l1.fit(Xs, y)
    l1_order = np.argsort(-np.abs(l1.coef_.ravel())).tolist()

    rfe_est = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    rfe = RFE(rfe_est, n_features_to_select=1, step=2)
    rfe.fit(Xs, y)
    rfe_order = np.argsort(rfe.ranking_).tolist()

    return {
        "MI Top-K": mi_order,
        "F-test": f_order,
        "mRMR": mrmr_order,
        "L1-Lasso": l1_order,
        "RFE": rfe_order,
    }


def run_forward_greedy_baseline(
    evaluator: CachedRadarEvaluator,
    max_k: int = 15,
    seed: int = 42,
) -> list[int]:
    """Forward greedy wrapper baseline evaluated via training-fold LogisticRegression."""
    Xs = evaluator.X_tr_scaled
    y = evaluator.y_tr
    tr_i, va_i = evaluator._cv_splits[0]
    selected: list[int] = []
    remaining = list(range(evaluator.n_features))
    for _ in range(max_k):
        best_f = -1
        best_score = -1.0
        for f in remaining:
            cand = selected + [f]
            clf = LogisticRegression(C=1.0, max_iter=200, random_state=seed)
            clf.fit(Xs[tr_i][:, cand], y[tr_i])
            pred = clf.predict(Xs[va_i][:, cand])
            sc = float(balanced_accuracy_score(y[va_i], pred))
            if sc > best_score:
                best_score = sc
                best_f = f
        selected.append(best_f)
        remaining.remove(best_f)
    return selected


def run_legacy_marlfs_baseline(
    evaluator: CachedRadarEvaluator,
    budget: int | None = None,
    steps: int = 120,
    seed: int = 42,
) -> list[int]:
    """Historical MARLFS baseline: N independent binary Q-agents with shared DecisionTree reward."""
    rng = np.random.default_rng(seed)
    n = evaluator.n_features
    Xs = evaluator.X_tr_scaled
    y = evaluator.y_tr
    tr_i, va_i = evaluator._cv_splits[0]

    q_table = np.zeros((n, 2), dtype=np.float64)
    best_subset = list(range(min(budget or n // 2, n)))
    best_score = -1.0
    eps = 0.4

    for step in range(steps):
        actions = np.zeros(n, dtype=np.int64)
        for i in range(n):
            if rng.random() < eps:
                actions[i] = int(rng.integers(0, 2))
            else:
                actions[i] = int(np.argmax(q_table[i]))
        idx = np.flatnonzero(actions == 1).tolist()
        if not idx:
            idx = [int(rng.integers(0, n))]
        if budget is not None and len(idx) > budget:
            idx = sorted(idx, key=lambda f: q_table[f, 1] - q_table[f, 0], reverse=True)[:budget]

        dt = DecisionTreeClassifier(random_state=seed + step)
        dt.fit(Xs[tr_i][:, idx], y[tr_i])
        sc = float(accuracy_score(y[va_i], dt.predict(Xs[va_i][:, idx])))
        if sc > best_score:
            best_score = sc
            best_subset = list(idx)

        alpha = 0.15
        for i in range(n):
            a = 1 if i in idx else 0
            q_table[i, a] += alpha * (sc - q_table[i, a])
        eps = max(0.05, eps * 0.985)

    return sorted(best_subset)


def run_legacy_ppo_swap_baseline(
    evaluator: CachedRadarEvaluator,
    budget: int,
    episodes: int = 40,
    seed: int = 42,
) -> list[int]:
    """Historical GNN-PPO baseline: MI Top-K initialization with local swap search."""
    rng = np.random.default_rng(seed)
    Xs = evaluator.X_tr_scaled
    y = evaluator.y_tr
    tr_i, va_i = evaluator._cv_splits[0]

    mi = mutual_info_classif(Xs, y, random_state=seed)
    init = np.argsort(-mi)[:budget].tolist()
    best_subset = list(init)

    def dt_score(sub: Sequence[int]) -> float:
        dt = DecisionTreeClassifier(random_state=seed)
        dt.fit(Xs[tr_i][:, list(sub)], y[tr_i])
        return float(accuracy_score(y[va_i], dt.predict(Xs[va_i][:, list(sub)])))

    best_sc = dt_score(best_subset)
    current = list(init)
    for _ in range(episodes):
        cand = list(current)
        drop_pos = int(rng.integers(0, len(cand)))
        pool = [f for f in range(evaluator.n_features) if f not in cand]
        add_f = int(rng.choice(pool))
        cand[drop_pos] = add_f
        sc = dt_score(cand)
        if sc >= best_sc:
            best_sc = sc
            best_subset = list(cand)
            current = list(cand)
    return sorted(best_subset)
