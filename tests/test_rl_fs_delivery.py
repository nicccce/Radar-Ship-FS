"""Smoke tests for the Radar-RL-FS delivery package, configs, and core RL algorithms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_all_report_configs_valid() -> None:
    cfg_dir = PROJECT_ROOT / "configs"
    cfg_files = sorted(cfg_dir.glob("*.json"))
    assert len(cfg_files) == 9
    required_keys = {"name", "description", "task", "output_filename"}
    for p in cfg_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert required_keys.issubset(data.keys()), f"Missing keys in {p.name}"


def test_dataset_loader_and_domains() -> None:
    from rl_fs import V3_DOMAIN_SPECS, load_v3_dataset

    rd_c, meta_c = load_v3_dataset("clean")
    assert rd_c.X_development.shape == (4838, 74)
    assert rd_c.X_test.shape == (2074, 74)
    assert len(V3_DOMAIN_SPECS) == 7
    assert set(np.unique(meta_c["wave_test"]).tolist()) == {0.5, 3.0, 5.0, 7.0}

    rd_n, _ = load_v3_dataset("noise")
    assert rd_n.X_development.shape == (4838, 73)
    assert rd_n.X_test.shape == (2074, 73)


def test_cd_grpo_and_hd_marl_smoke() -> None:
    from rl_fs import CVBinaryLREvaluator, load_v3_dataset, run_cd_grpo_fs, run_hd_marl_fs

    rd, _ = load_v3_dataset("clean")
    # Subsample for fast unit test
    sub_rd = type(rd)(
        X_development=rd.X_development[:240],
        y_development=rd.y_development[:240],
        X_test=rd.X_test[:80],
        y_test=rd.y_test[:80],
        original_feature_ids=rd.original_feature_ids.copy(),
        feature_names=rd.feature_names,
        domains=rd.domains.copy(),
        metadata=dict(rd.metadata),
    )
    ev = CVBinaryLREvaluator(sub_rd, n_splits=3, seed=0, n_workers=2)
    r_cd = run_cd_grpo_fs(ev, budget=5, iterations=2, group_size=4, local_swap_interval=10, seed=0, device="cpu")
    assert len(r_cd.best_subset) == 5
    assert 0.0 <= r_cd.best_metrics.accuracy <= 1.0

    r_hd = run_hd_marl_fs(ev, budget=5, iterations=2, group_size=4, seed=0, device="cpu")
    assert len(r_hd.best_subset) == 5
    assert 0.0 <= r_hd.best_metrics.accuracy <= 1.0
