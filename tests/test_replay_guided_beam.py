from types import SimpleNamespace

import numpy as np

from radar_ship_fs.feature_mapping import FeatureIndexMap
from run_replay_guided_beam import choose_beam, search_start


class Scorer:
    def __init__(self):
        self.requests = 0

    def score_many(self, subsets):
        self.requests += len(subsets)
        return [0.5 + sum(subset) / 10000 for subset in subsets]


def test_beam_retains_distant_declining_branch():
    data = SimpleNamespace(final_ids=tuple(range(1, 66)), mapping=FeatureIndexMap(tuple(range(1, 66))))
    rows = [
        dict(subset=(0, 1), score=0.9, parent_score=0.8),
        dict(subset=(0, 2), score=0.8, parent_score=0.7),
        dict(subset=(0, 3), score=0.7, parent_score=0.6),
        dict(subset=(0, 4), score=0.6, parent_score=0.7),
        dict(subset=(60, 61), score=0.5, parent_score=0.7),
    ]
    chosen = choose_beam(rows, data)
    assert [row["subset"] for row in chosen] == [(0, 1), (0, 2), (0, 3), (60, 61)]


def test_uniform_beam_uses_exact_budget_and_unique_legal_swaps():
    data = SimpleNamespace(final_ids=tuple(range(1, 66)), mapping=FeatureIndexMap(tuple(range(1, 66))))
    config = {"search": {"duplicate_resamples": 80}}
    start = tuple(range(32))
    scorer = Scorer()
    result, rows, pruning = search_start(
        "uniform_beam",
        "mi32",
        start,
        0.5,
        scorer,
        None,
        data,
        config,
        np.random.default_rng(123),
    )
    assert scorer.requests == 72
    assert len(rows) == len({tuple(row["subset"]) for row in rows}) == 72
    assert len(pruning) == 3
    assert [row["depth"] for row in rows].count(1) == 8
    assert [row["depth"] for row in rows].count(2) == 32
    assert [row["depth"] for row in rows].count(3) == 32
    assert all(len(row["subset"]) == 32 for row in rows)
    assert result["effective_unique_candidates"] == 72
    assert result["best_at_8"] <= result["best_at_40"] <= result["best_at_72"]
