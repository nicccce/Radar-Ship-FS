#!/usr/bin/env python3
"""Single allowed 09A revision: second fixed inner split on each arm's top five."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import run_block_rewrite as base
from run_replay_guided_beam import ARMS, CONFIG, key


def second_inner_folds(data, labels):
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026092301 + data.fold)
    result = []
    for fit_local, held_local in splitter.split(data.train_rows, labels[data.train_rows]):
        result.append(
            dict(
                fit=data.train_rows[fit_local].astype(int).tolist(),
                held_out=data.train_rows[held_local].astype(int).tolist(),
            )
        )
    return result


def candidate_pool(case, path, arm):
    scores = {}
    for row in case["starts"].values():
        subset = tuple(row["selected_clean_indices_0based"])
        scores[subset] = float(row["inner_j"])
    with (path / "candidates.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["arm"] != arm:
                continue
            subset = tuple(row["selected_clean_indices_0based"])
            score = float(row["inner_j"])
            if subset in scores and abs(scores[subset] - score) > 1e-12:
                raise AssertionError("conflicting first-split J")
            scores[subset] = score
    return scores


def main():
    config = base.load_config(CONFIG)
    root = Path(config["output"]["root"])
    cases = [base.read_json(path) for path in sorted((root / "cases").glob("*/case.json"))]
    if len(cases) != 6:
        raise RuntimeError("first round incomplete")
    deltas = []
    for case in cases:
        ends = {row["arm"]: row for row in case["endpoints"]}
        deltas.append(
            dict(
                fold=case["fold"],
                seed=case["seed"],
                inner_pp=100 * (ends["replay_beam"]["inner_j"] - ends["uniform_beam"]["inner_j"]),
                outer_pp=100
                * (
                    ends["replay_beam"]["outer"]["balanced_accuracy"]
                    - ends["uniform_beam"]["outer"]["balanced_accuracy"]
                ),
            )
        )
    mean_inner = float(np.mean([row["inner_pp"] for row in deltas]))
    mean_outer = float(np.mean([row["outer_pp"] for row in deltas]))
    if not (mean_inner > 0 and mean_outer <= 0):
        raise RuntimeError("second-split revision is not triggered by first-round results")
    base.write_json(
        root / "revision-decision.json",
        dict(
            revision="second_fixed_inner_split_top5",
            allowed_revision_count=1,
            second_split_random_state_base=2026092301,
            paired=deltas,
            mean_inner_pp=mean_inner,
            mean_outer_pp=mean_outer,
            original_results_preserved=True,
        ),
    )
    raw, labels = base.load_train(config)
    folds, _ = base.prepare_all_folds(raw, labels, config, root, 8)
    revised = []
    for case in cases:
        fold, seed = case["fold"], case["seed"]
        path = root / "cases" / f"fold-{fold}-seed-{seed}"
        data = folds[fold]
        second = second_inner_folds(data, labels)
        # Each arm has its own cache and the same five-candidate evaluation rule.
        arm_results = []
        for arm in ARMS:
            first = candidate_pool(case, path, arm)
            top = sorted(first, key=lambda subset: (-first[subset], key(subset, data)))[:5]
            scorer = base.SVCScorer(raw, labels, replace(data, inner_folds=second), 8)
            second_values = scorer.score_many(top)
            candidates = []
            for subset, second_j in zip(top, second_values):
                candidates.append(
                    base.subset_payload(subset, data)
                    | dict(
                        first_inner_j=first[subset],
                        second_inner_j=second_j,
                        mean_inner_j=(first[subset] + second_j) / 2,
                        candidate_requests=1,
                        classifier_fits=3,
                    )
                )
            selected = min(
                candidates,
                key=lambda row: (-row["mean_inner_j"], tuple(row["selected_original_feature_ids_1based"])),
            )
            arm_results.append(
                dict(
                    arm=arm,
                    top5=candidates,
                    selected=selected,
                    outer=base.endpoint_metrics(raw, labels, data, selected["selected_clean_indices_0based"]),
                    second_split_costs=scorer.costs(),
                )
            )
        base.write_json(
            path / "revision.json",
            dict(
                fold=fold,
                seed=seed,
                second_split_random_state=2026092301 + fold,
                second_inner_folds=second,
                outer_calls_during_ranking=0,
                arm_results=arm_results,
            ),
        )
        ends = {row["arm"]: row for row in arm_results}
        values = {arm: ends[arm]["outer"]["balanced_accuracy"] for arm in ARMS}
        revised.append(
            dict(
                fold=fold,
                seed=seed,
                **values,
                replay_minus_uniform_pp=100 * (values["replay_beam"] - values["uniform_beam"]),
                replay_minus_plain_pp=100 * (values["replay_beam"] - values["plain_beam"]),
                replay_minus_rollout_pp=100 * (values["replay_beam"] - values["replay_rollout"]),
            )
        )
        print(f"revised fold={fold} seed={seed}", flush=True)
    base.write_csv(root / "revision-paired.csv", revised)
    base.write_json(
        root / "revision-summary.json",
        dict(
            cases=6,
            second_split_candidate_requests=6 * 4 * 5,
            second_split_classifier_fits=sum(
                row["second_split_costs"]["classifier_fit_count"]
                for path in sorted((root / "cases").glob("*/revision.json"))
                for row in base.read_json(path)["arm_results"]
            ),
            outer_endpoint_fits=6 * 4,
            means={
                column: float(np.mean([row[column] for row in revised]))
                for column in revised[0]
                if column not in ("fold", "seed")
            },
            positive_vs_uniform=sum(row["replay_minus_uniform_pp"] > 0 for row in revised),
        ),
    )


if __name__ == "__main__":
    main()
