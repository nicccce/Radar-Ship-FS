"""Dataset loading, physical-domain mapping, and stratified split utilities for sea radar target recognition."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import StratifiedShuffleSplit

from radar_ship_fs.ppo.data import RadarData

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve dataset directory (explicit argument > RADAR_DATA_DIR env > bundled data/v3_261202)."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("RADAR_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    bundled = PROJECT_ROOT / "data" / "v3_261202"
    if bundled.is_dir():
        return bundled
    raise FileNotFoundError(
        f"Dataset directory not found at {bundled}. "
        "Please pass --data-dir or set the RADAR_DATA_DIR environment variable."
    )


# Seven physical feature domains (0-based raw feature indices)
V3_DOMAIN_SPECS = [
    ("time", "时域", 0, 19),
    ("frequency", "频域", 20, 30),
    ("time_frequency", "时频域", 31, 37),
    ("nonlinear", "非线性域", 38, 45),
    ("fractional", "分数阶变换域", 46, 47),
    ("pol_stat", "极化统计域", 48, 62),
    ("pol_corr", "极化相关域", 63, 74),
]
V3_DOMAIN_NAMES = tuple(s[0] for s in V3_DOMAIN_SPECS)
V3_DOMAIN_CN = {s[0]: s[1] for s in V3_DOMAIN_SPECS}


def raw0_to_domain_id(raw_idx0: int) -> int:
    """Map a 0-based raw feature index [0..74] to its physical domain ID [0..6]."""
    for d_id, (_, _, lo, hi) in enumerate(V3_DOMAIN_SPECS):
        if lo <= raw_idx0 <= hi:
            return d_id
    raise ValueError(f"Unknown feature index: {raw_idx0}")


def load_v3_feature_names(data_dir: str | Path | None = None) -> dict[int, str]:
    """Load 75-dimensional radar feature names from metadata CSV."""
    v3_dir = get_data_dir(data_dir)
    csv_path = v3_dir / "元数据" / "75维特征定义.csv"
    if not csv_path.is_file():
        return {i: f"f{i}" for i in range(75)}
    df = pd.read_csv(csv_path)
    idx_col = df.columns[0]
    name_col = df.columns[1]
    return {int(row[idx_col]): str(row[name_col]) for _, row in df.iterrows()}


def make_radar_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    valid_raw0: np.ndarray,
    names_map: dict[int, str],
) -> RadarData:
    """Construct a RadarData container from raw feature matrices and valid column indices."""
    return RadarData(
        X_development=X_train[:, valid_raw0].astype(np.float32),
        y_development=y_train.astype(np.int64),
        X_test=X_test[:, valid_raw0].astype(np.float32),
        y_test=y_test.astype(np.int64),
        domains=np.array([raw0_to_domain_id(int(c)) for c in valid_raw0], dtype=np.int64),
        original_feature_ids=valid_raw0.astype(np.int64),
        feature_names=tuple(names_map.get(int(c), f"f{c}") for c in valid_raw0),
        metadata={"dropped_feature_ids": sorted(set(range(75)) - set(int(c) for c in valid_raw0))},
    )


def load_v3_dataset(
    variant: str = "clean",
    data_dir: str | Path | None = None,
) -> tuple[RadarData, dict]:
    """Load binary classification dataset (clean or noise) along with scene metadata."""
    v3_dir = get_data_dir(data_dir)
    if variant == "clean":
        tr_path = v3_dir / "干净版" / "v3_binary.train.svm"
        te_path = v3_dir / "干净版" / "v3_binary.test.svm"
    elif variant == "noise":
        tr_path = v3_dir / "含噪版" / "v3_binary_noise.train.svm"
        te_path = v3_dir / "含噪版" / "v3_binary_noise.test.svm"
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    X_tr_sp, y_tr = load_svmlight_file(tr_path, zero_based=True, n_features=75)
    X_te_sp, y_te = load_svmlight_file(te_path, zero_based=True, n_features=75)
    X_tr_raw = X_tr_sp.toarray().astype(np.float32)
    X_te_raw = X_te_sp.toarray().astype(np.float32)
    y_tr = y_tr.astype(np.int64)
    y_te = y_te.astype(np.int64)

    # Filter constant zero-variance columns (clean: 74 valid; noise: 73 valid)
    stds = X_tr_raw.std(axis=0)
    valid_raw0 = np.flatnonzero(stds > 1e-12).astype(np.int64)
    names_map = load_v3_feature_names(v3_dir)

    meta_npz = np.load(v3_dir / "元数据" / "v3_metadata.npz", allow_pickle=True)
    train_idx = meta_npz["train_idx"]
    test_idx = meta_npz["test_idx"]
    wave_all = meta_npz["wave"]
    meta_rows = meta_npz["meta"]  # [target_kind, model_key, angle, wave, scr]

    meta_info = {
        "variant": variant,
        "valid_raw0": valid_raw0,
        "wave_train": wave_all[train_idx].astype(np.float64),
        "wave_test": wave_all[test_idx].astype(np.float64),
        "angle_train": meta_rows[train_idx, 2].astype(np.float64),
        "angle_test": meta_rows[test_idx, 2].astype(np.float64),
        "scr_train": meta_rows[train_idx, 4].astype(np.float64),
        "scr_test": meta_rows[test_idx, 4].astype(np.float64),
    }

    rd = RadarData(
        X_development=X_tr_raw[:, valid_raw0],
        y_development=y_tr,
        X_test=X_te_raw[:, valid_raw0],
        y_test=y_te,
        original_feature_ids=valid_raw0,
        feature_names=tuple(names_map.get(int(fid), f"f{fid}") for fid in valid_raw0),
        domains=np.asarray([raw0_to_domain_id(int(fid)) for fid in valid_raw0], dtype=np.int64),
        metadata={"source": f"v3_261202_{variant}", "n_valid": int(valid_raw0.size)},
    )
    return rd, meta_info


def load_v3_6class(variant: str, data_dir: str | Path | None = None) -> RadarData:
    """Load 6-class fine-grained target recognition dataset (clean or noise)."""
    v3_dir = get_data_dir(data_dir)
    if variant == "clean":
        tr_p = v3_dir / "干净版" / "sim_ship_cr_v16n_v3.train.svm"
        te_p = v3_dir / "干净版" / "sim_ship_cr_v16n_v3.test.svm"
    elif variant == "noise":
        tr_p = v3_dir / "含噪版" / "sim_ship_cr_v16n_v3_noise.train.svm"
        te_p = v3_dir / "含噪版" / "sim_ship_cr_v16n_v3_noise.test.svm"
    else:
        raise ValueError(f"Unsupported variant: {variant}")

    X_tr, y_tr = load_svmlight_file(tr_p, zero_based=True, n_features=75)
    X_te, y_te = load_svmlight_file(te_p, zero_based=True, n_features=75)
    X_tr = X_tr.toarray().astype(np.float64)
    X_te = X_te.toarray().astype(np.float64)
    valid_raw0 = np.flatnonzero(X_tr.std(axis=0) > 1e-12).astype(np.int64)
    names_map = load_v3_feature_names(v3_dir)
    return make_radar_data(X_tr, y_tr.astype(np.int64), X_te, y_te.astype(np.int64), valid_raw0, names_map)


def slice_radar_data(rd: RadarData, tr_mask: np.ndarray, te_mask: np.ndarray, tag: str) -> RadarData:
    """Slice a RadarData object by boolean train/test masks."""
    return RadarData(
        X_development=rd.X_development[tr_mask],
        y_development=rd.y_development[tr_mask],
        X_test=rd.X_test[te_mask],
        y_test=rd.y_test[te_mask],
        original_feature_ids=rd.original_feature_ids.copy(),
        feature_names=rd.feature_names,
        domains=rd.domains.copy(),
        metadata={**rd.metadata, "slice_tag": tag},
    )


def domain_dist_v3(subset: list[int], domains: np.ndarray) -> dict[str, int]:
    """Count selected features per physical domain (Chinese domain labels)."""
    counts = {V3_DOMAIN_CN[d]: 0 for d in V3_DOMAIN_NAMES}
    for i in subset:
        counts[V3_DOMAIN_CN[V3_DOMAIN_NAMES[int(domains[i])]]] += 1
    return counts


def get_fit_val_split(y6_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 4,354 fit / 484 validation split on 6-class labels (random_state=42)."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=484, random_state=42)
    fit_idx, val_idx = next(sss.split(np.zeros(len(y6_train)), y6_train))
    return fit_idx, val_idx
