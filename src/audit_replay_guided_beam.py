#!/usr/bin/env python3
"""Deterministically reconstruct all 09A proposal attempts without fitting classifiers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import run_block_rewrite as base
from run_replay_guided_beam import (
    ARM_CODE,
    ARMS,
    CONFIG,
    common_starts,
    load_models,
    search_start,
)


class RecordedScorer:
    def __init__(self, scores):
        self.scores = scores
        self.cache = {}

    def score_many(self, subsets):
        return [self.scores[tuple(subset)] for subset in subsets]


def main():
    config = base.load_config(CONFIG)
    root = Path(config["output"]["root"])
    raw, labels = base.load_train(config)
    folds, _ = base.prepare_all_folds(raw, labels, config, root, 1)
    torch.set_num_threads(1)
    totals = dict(accepted=0, rejected_duplicate=0, cases=0)
    for fold, data in folds.items():
        for seed in config["experiment"]["seeds"]:
            path = root / "cases" / f"fold-{fold}-seed-{seed}"
            case = base.read_json(path / "case.json")
            logged = [json.loads(line) for line in (path / "candidates.jsonl").open()]
            agents, states = load_models(data, config, fold, seed)
            starts, _ = common_starts(data, seed, fold, states["replay"])
            assert {name: list(subset) for name, subset in starts.items()} == {
                name: row["selected_clean_indices_0based"] for name, row in case["starts"].items()
            }
            attempts_all = []
            for arm in ARMS:
                agent = (
                    agents["plain" if arm == "plain_beam" else "replay"] if arm != "uniform_beam" else None
                )
                for start_index, (name, subset) in enumerate(starts.items()):
                    expected = [row for row in logged if row["arm"] == arm and row["start"] == name]
                    scores = {tuple(row["subset"]): row["inner_j"] for row in expected}
                    scores[subset] = case["starts"][name]["inner_j"]
                    scorer = RecordedScorer(scores)
                    torch.manual_seed(seed + 100 * fold + 10000 * ARM_CODE[arm] + 1000 * start_index)
                    rng = np.random.default_rng(
                        np.random.SeedSequence([seed, fold, ARM_CODE[arm], start_index, 20260923])
                    )
                    attempts = []
                    _, reproduced, _ = search_start(
                        arm, name, subset, scores[subset], scorer, agent, data, config, rng, attempts
                    )
                    assert len(reproduced) == len(expected) == 72
                    for actual, old in zip(reproduced, expected):
                        assert actual["subset"] == old["subset"]
                        assert actual["action"] == old["action"]
                        assert abs(actual["inner_j"] - old["inner_j"]) < 1e-12
                    accepted_index = 0
                    for attempt in attempts:
                        if attempt["accepted"]:
                            original = expected[accepted_index]
                            accepted_index += 1
                            attempt.update(
                                request=original["request"],
                                inner_j=original["inner_j"],
                                candidate_requests=1,
                                cache_hit=original["cache_hit"],
                                classifier_fits=original["classifier_fits"],
                            )
                            totals["accepted"] += 1
                        else:
                            attempt.update(
                                request=None,
                                inner_j=None,
                                candidate_requests=0,
                                cache_hit=False,
                                classifier_fits=0,
                            )
                            totals["rejected_duplicate"] += 1
                        attempts_all.append(attempt | base.subset_payload(attempt["subset"], data))
                    assert accepted_index == 72
            base.write_jsonl(path / "proposal_attempts.jsonl", attempts_all)
            base.write_json(
                path / "proposal_audit.json",
                dict(
                    exact_candidate_sequence_reproduced=True,
                    accepted=sum(row["accepted"] for row in attempts_all),
                    rejected_duplicate=sum(not row["accepted"] for row in attempts_all),
                    classifier_fits_added=0,
                    outer_calls=0,
                ),
            )
            totals["cases"] += 1
            print(f"audited fold={fold} seed={seed}", flush=True)
    base.write_json(
        root / "proposal-audit-summary.json", totals | dict(classifier_fits_added=0, outer_calls=0)
    )


if __name__ == "__main__":
    main()
