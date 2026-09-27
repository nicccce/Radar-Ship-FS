"""Regression checks for route E's physical-fit accounting and split-aware cache."""

from types import SimpleNamespace

import numpy as np

from run_joint_mask_svc import ParametricSVCScorer, split_id


def test_parametric_cache_distinguishes_c_gamma_and_inner_split():
    rng = np.random.default_rng(12)
    raw = rng.normal(size=(20, 5)).astype(np.float32)
    labels = np.array([-1, 1] * 10)
    folds = [
        {"fit": list(range(10)), "held_out": list(range(10, 20))},
        {"fit": list(range(10, 20)), "held_out": list(range(10))},
    ]
    data = SimpleNamespace(fold=0, final_ids=(1, 2, 3, 4, 5), inner_folds=folds)
    scorer = ParametricSVCScorer(raw, labels, data)
    first = scorer.score((0, 1), 1.0, 0.1)
    assert 0 <= first["objective"] <= 1
    assert 0 <= first["accuracy"] <= 1
    scorer.score((1, 0), 1.0, 0.1)
    scorer.score((0, 1), 3.0, 0.1)
    scorer.score((0, 1), 1.0, 0.2)
    assert scorer.costs()["requests"] == 4
    assert scorer.costs()["unique"] == 3
    assert scorer.costs()["cache_hits"] == 1
    assert scorer.costs()["physical_svc_fits"] == 6
    changed = SimpleNamespace(
        fold=0,
        final_ids=data.final_ids,
        inner_folds=[dict(fit=folds[0]["fit"], held_out=folds[0]["held_out"][::-1]), folds[1]],
    )
    assert split_id(data) != split_id(changed)
