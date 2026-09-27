#!/usr/bin/env python3
"""09B route C: train-only complementary SVC ensemble pilot."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from run_block_rewrite import load_config, load_train, read_json, sha256, write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def svc():
    return SVC(kernel="rbf", C=1.0, gamma=1.0 / 65.0,
               class_weight="balanced", probability=False, tol=1e-3,
               cache_size=256, max_iter=-1, shrinking=True)


def fit_scores(raw, labels, fit_rows, held_rows, columns, bootstrap_seed=None):
    fit_rows = np.asarray(fit_rows, dtype=int)
    held_rows = np.asarray(held_rows, dtype=int)
    if bootstrap_seed is not None:
        fit_rows = np.random.default_rng(bootstrap_seed).choice(fit_rows, len(fit_rows), replace=True)
    scaler = StandardScaler().fit(raw[fit_rows][:, columns])
    model = svc().fit(scaler.transform(raw[fit_rows][:, columns]), labels[fit_rows])
    return model.decision_function(scaler.transform(raw[held_rows][:, columns]))


def pool_from_archive(path, size, top_count):
    archive = {}
    for line in path.open():
        row = json.loads(line)
        mask = tuple(row["selected_clean_indices_0based"])
        if len(mask) != 32 or any(i < 0 or i >= 65 for i in mask):
            raise AssertionError("invalid 08B clean mask")
        archive[mask] = max(float(row["score"]), archive.get(mask, -np.inf))
    if len(archive) < size:
        raise AssertionError("08B archive is too small")
    ranked = sorted(archive, key=lambda mask: (-archive[mask], mask))
    selected = ranked[:top_count]
    remaining = ranked[top_count:]
    # Half the pool protects strong archive masks; the rest trades a small
    # archive-score penalty for Hamming distance from already selected masks.
    scores = np.array([archive[m] for m in ranked])
    spread = max(float(np.quantile(scores, .9) - np.quantile(scores, .1)), 1e-6)
    while len(selected) < size:
        def key(mask):
            distance = min(len(set(mask).symmetric_difference(other)) / 64 for other in selected)
            quality = (archive[mask] - scores[-1]) / spread
            return (0.65 * distance + 0.35 * quality, archive[mask], mask)
        chosen = max(remaining, key=key)
        selected.append(chosen)
        remaining.remove(chosen)
    return selected, [archive[m] for m in selected], len(archive)


def oof_scores(raw, labels, train_rows, masks, final_ids, splits, *, bagging=False, seed=0):
    local_index = {int(row): i for i, row in enumerate(train_rows)}
    matrix = np.full((len(masks), len(train_rows)), np.nan, dtype=np.float64)
    for model_index, mask in enumerate(masks):
        columns = np.asarray(final_ids)[list(mask)] - 1
        for split_index, (fit, held) in enumerate(splits):
            boot = seed + 101 * model_index + split_index if bagging else None
            score = fit_scores(raw, labels, fit, held, columns, boot)
            matrix[model_index, [local_index[int(row)] for row in held]] = score
    if not np.isfinite(matrix).all():
        raise AssertionError("OOF score matrix has missing rows")
    return matrix


def scales(matrix):
    return np.maximum(np.quantile(np.abs(matrix), .9, axis=1), 1e-9)


def metrics(y, decision):
    pred = np.where(decision >= 0, 1, -1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
        "recall_negative": float(recall_score(y, pred, pos_label=-1)),
        "recall_positive": float(recall_score(y, pred, pos_label=1)),
    }


class Combinations:
    def __init__(self, y, normalized_scores, budget):
        self.y = y
        self.scores = normalized_scores
        self.budget = budget
        self.cache = {}
        self.requests = 0
        self.hits = 0

    def evaluate(self, members):
        key = tuple(sorted(int(i) for i in members))
        if len(key) != len(set(key)) or not 1 <= len(key) <= 3:
            raise AssertionError("invalid combination")
        if self.requests >= self.budget:
            return None
        self.requests += 1
        if key in self.cache:
            self.hits += 1
        else:
            self.cache[key] = metrics(self.y, self.scores[list(key)].mean(axis=0))
        return self.cache[key]["balanced_accuracy"]

    def costs(self):
        return {"requests": self.requests, "unique_combinations": len(self.cache),
                "cache_hits": self.hits}


def choose_best(cache, minimum_size=1):
    return min((key for key in cache if len(key) >= minimum_size),
               key=lambda key: (-cache[key]["balanced_accuracy"], len(key), key))


def greedy_search(y, normalized, start, budget):
    counter = Combinations(y, normalized, budget)
    counter.evaluate((start,))
    current = (start,)
    trace = []
    for _ in range(2):
        options = []
        for candidate in range(len(normalized)):
            if candidate in current:
                continue
            combo = tuple(sorted((*current, candidate)))
            score = counter.evaluate(combo)
            if score is not None:
                options.append((score, combo))
        if not options:
            break
        current = min(options, key=lambda x: (-x[0], x[1]))[1]
        trace.append({"members": list(current), "oof_bacc": counter.cache[current]["balanced_accuracy"]})
    return choose_best(counter.cache), counter, trace


def random_search(y, normalized, start, budget, seed):
    counter = Combinations(y, normalized, budget)
    rng = np.random.default_rng(seed)
    candidates = [i for i in range(len(normalized)) if i != start]
    while counter.requests < budget:
        count = 1 if counter.requests % 2 == 0 else 2
        combo = (start, *rng.choice(candidates, count, replace=False).tolist())
        counter.evaluate(combo)
    return choose_best(counter.cache, 2), counter


def action_features(y, normalized, masks, current, candidates, single_bacc):
    base = normalized[list(current)].mean(axis=0)
    wrong = np.sign(base) != y
    selected = set().union(*(set(masks[i]) for i in current))
    features = []
    for i in candidates:
        candidate = normalized[i]
        fixes = float(np.mean((candidate * y > 0)[wrong])) if wrong.any() else 0.0
        breaks = float(np.mean((candidate * y < 0)[~wrong])) if (~wrong).any() else 0.0
        disagreement = float(np.mean(np.sign(candidate) != np.sign(base)))
        distance = 1.0 - len(set(masks[i]) & selected) / len(set(masks[i]) | selected)
        features.append([single_bacc[i], fixes, breaks, disagreement, distance,
                         float(np.mean(np.abs(candidate))), float(len(current) == 2)])
    return np.asarray(features)


def rl_search(y, normalized, masks, start, budget, seed, lr, temperature):
    """Two-step policy gradient; each action reward is OOF BAcc increment."""
    rng = np.random.default_rng(seed)
    counter = Combinations(y, normalized, budget)
    counter.evaluate((start,))
    single = np.array([metrics(y, row)["balanced_accuracy"] for row in normalized])
    weights = np.zeros(7)
    baselines = np.zeros(2)
    trace = []
    while counter.requests < budget:
        current = (start,)
        for step in range(2):
            if counter.requests >= budget:
                break
            candidates = [i for i in range(len(masks)) if i not in current]
            features = action_features(y, normalized, masks, current, candidates, single)
            logits = (features @ weights) / temperature
            logits -= logits.max()
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum()
            action = int(rng.choice(len(candidates), p=probabilities))
            next_members = tuple(sorted((*current, candidates[action])))
            old = metrics(y, normalized[list(current)].mean(axis=0))["balanced_accuracy"]
            new = counter.evaluate(next_members)
            reward = float(new - old)
            advantage = reward - baselines[step]
            weights += lr * advantage * (features[action] - probabilities @ features) / temperature
            baselines[step] = 0.95 * baselines[step] + 0.05 * reward
            trace.append({"members": list(next_members), "reward": reward,
                          "oof_bacc": new, "cache_hit": next_members in counter.cache and
                          sum(1 for row in trace if row["members"] == list(next_members)) > 0})
            current = next_members
    return choose_best(counter.cache, 2), counter, trace, weights.tolist()


def outer_scores(raw, labels, train_rows, validation_rows, masks, final_ids,
                 *, bagging=False, seed=0):
    out = []
    for i, mask in enumerate(masks):
        columns = np.asarray(final_ids)[list(mask)] - 1
        boot = seed + 101 * i if bagging else None
        out.append(fit_scores(raw, labels, train_rows, validation_rows, columns, boot))
    return np.asarray(out)


def run_case(raw, labels, cfg, fold, seed):
    start_time = time.perf_counter()
    root = Path(cfg["output_root"])
    case_dir = root / "cases" / f"fold-{fold}-seed-{seed}"
    case_dir.mkdir(parents=True, exist_ok=True)
    archive_path = Path(cfg["archive_root"]) / f"fold-{fold}-seed-{seed}-replay_ppo" / "subsets.jsonl"
    context_path = Path("experiments/improvement_replay_ppo_v1/contexts") / f"outer-fold-{fold}.json"
    context = read_json(context_path)
    train_rows = np.asarray(context["outer_train_rows"], dtype=int)
    validation_rows = np.asarray(context["outer_validation_rows"], dtype=int)
    final_ids = np.asarray(context["final_feature_ids_1based"], dtype=int)
    if len(final_ids) != 65 or set(train_rows) & set(validation_rows):
        raise AssertionError("bad outer context")
    masks, archive_scores, archive_size = pool_from_archive(
        archive_path, int(cfg["pool_size"]), int(cfg["top_score_count"]))
    pool_hash = digest([list(mask) for mask in masks])
    write_json(case_dir / "pool.json", {"pool_hash": pool_hash, "masks": [list(m) for m in masks],
        "archive_scores": archive_scores, "archive_unique_masks": archive_size,
        "archive_path": str(archive_path), "archive_sha256": sha256(archive_path),
        "selection": "top 24 archive J, then score/Hamming diversity to 72"})
    oof_seed = int(cfg["oof_seed_base"]) + fold * 100 + seed % 100
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=oof_seed)
    splits = [
        (train_rows[fit], train_rows[held])
        for fit, held in splitter.split(train_rows, labels[train_rows])
    ]
    old_held = [set(s["held_out"]) for s in context["inner_folds"]]
    if any(set(held) == old for _, held in splits for old in old_held):
        raise AssertionError("OOF reused archive scoring split")
    split_record = [{"fit": fit.tolist(), "held_out": held.tolist()} for fit, held in splits]
    split_hash = digest(split_record)
    write_json(case_dir / "oof-splits.json", {"random_state": oof_seed,
        "split_hash": split_hash, "splits": split_record,
        "row_order": train_rows.tolist(), "archive_inner_split_different": True})
    oof = oof_scores(raw, labels, train_rows, masks, final_ids, splits)
    scale = scales(oof)
    normalized = oof / scale[:, None]
    np.savez_compressed(case_dir / "oof-cache.npz", row_ids=train_rows, labels=labels[train_rows],
                        raw_decision=oof.astype(np.float32), scale=scale,
                        normalized_decision=normalized.astype(np.float32))
    y = labels[train_rows]
    singles = [metrics(y, row) for row in normalized]
    ranking = sorted(range(len(masks)), key=lambda i: (-singles[i]["balanced_accuracy"], i))
    best = ranking[0]
    top3 = tuple(ranking[:3])
    budget = int(cfg["combination_budget"])
    greedy, greedy_counter, greedy_trace = greedy_search(y, normalized, best, budget)
    random, random_counter = random_search(y, normalized, best, budget,
        seed + int(cfg["random_seed_salt"]) + fold * 1000)
    gate_delta_pp = 100 * (greedy_counter.cache[greedy]["balanced_accuracy"] -
                           singles[best]["balanced_accuracy"])
    gate_passed = gate_delta_pp >= float(cfg["rl_gate_bacc_pp"])
    rl_counter = None
    rl_trace = []
    rl_weights = None
    if gate_passed:
        rl, rl_counter, rl_trace, rl_weights = rl_search(
            y, normalized, masks, best, budget, seed + fold * 1000 + 973,
            float(cfg["rl_learning_rate"]), float(cfg["rl_temperature"]))
    # Fixed, equal weights for every arm; each member's scale was fitted on
    # outer-train OOF rows. No outer row enters weight or scale selection.
    arms = {f"top{i+1}_single": (ranking[i],) for i in range(3)}
    arms.update({"top3_ensemble": top3, "random": random, "greedy": greedy})
    if gate_passed:
        arms["rl"] = rl
    all65 = tuple(range(65))
    bag_masks = [all65] * 3
    bag_oof = oof_scores(raw, labels, train_rows, bag_masks, final_ids, splits,
                         bagging=True, seed=seed + fold * 1000 + 17000)
    bag_scale = scales(bag_oof)
    bag_oof_metric = metrics(y, (bag_oof / bag_scale[:, None]).mean(axis=0))
    # All train-only choices are now frozen. Outer rows are first passed to SVC here.
    used_ids = sorted(set(itertools.chain.from_iterable(arms.values())))
    outer_matrix = outer_scores(raw, labels, train_rows, validation_rows,
                                [masks[i] for i in used_ids], final_ids)
    outer_by_id = dict(zip(used_ids, outer_matrix))
    arm_results = {}
    for name, members in arms.items():
        decision = np.mean([outer_by_id[i] / scale[i] for i in members], axis=0)
        arm_results[name] = {
            "member_pool_indices": list(members),
            "member_masks_clean_0based": [list(masks[i]) for i in members],
            "member_masks_original_1based": [[int(final_ids[j]) for j in masks[i]] for i in members],
            "model_count": len(members), "inference_feature_values": sum(len(masks[i]) for i in members),
            "inference_svc_calls": len(members), "oof": metrics(y, normalized[list(members)].mean(axis=0)),
            "outer": metrics(labels[validation_rows], decision),
        }
    bag_outer = outer_scores(raw, labels, train_rows, validation_rows, bag_masks,
                             final_ids, bagging=True, seed=seed + fold * 1000 + 17000)
    arm_results["all65_bootstrap_bagging"] = {
        "member_pool_indices": None, "member_masks_clean_0based": [list(all65)] * 3,
        "member_masks_original_1based": [final_ids.tolist()] * 3,
        "model_count": 3, "inference_feature_values": 195, "inference_svc_calls": 3,
        "oof": bag_oof_metric,
        "outer": metrics(labels[validation_rows], (bag_outer / bag_scale[:, None]).mean(axis=0)),
    }
    result = {
        "fold": fold, "seed": seed, "status": "complete", "source_test_open_count": 0,
        "pool_hash": pool_hash, "oof_split_hash": split_hash, "archive_sha256": sha256(archive_path),
        "best_single_pool_index": best, "top3_single_pool_indices": list(top3),
        "greedy_gate_delta_pp": gate_delta_pp, "rl_gate_passed": gate_passed,
        "rl_skipped_reason": None if gate_passed else "greedy OOF gain below 0.1 pp",
        "score_scaling": "per-model 90th percentile absolute OOF decision score",
        "combination_weights": "equal, 1/model_count; fixed before outer evaluation",
        "arms": arm_results,
        "combination_costs": {"greedy": greedy_counter.costs(), "random": random_counter.costs(),
                              "rl": rl_counter.costs() if rl_counter else None},
        "svc_fits": {"pool_oof": len(masks) * 3, "bagging_oof": 9,
                     "outer_pool": len(used_ids), "outer_bagging": 3,
                     "total": len(masks) * 3 + 9 + len(used_ids) + 3},
        "wall_seconds": time.perf_counter() - start_time,
    }
    write_json(case_dir / "search-trace.json", {"greedy": greedy_trace,
        "rl": rl_trace, "rl_policy_weights": rl_weights,
        "rl_algorithm": "two-step online softmax policy gradient; per-action OOF BAcc increment reward"})
    write_json(case_dir / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v16n/complementary_ensemble_v1.toml")
    parser.add_argument("--one-case", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    base = load_config(cfg["base_config"])
    raw, labels = load_train(base)
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    results = []
    cases = list(itertools.product(cfg["folds"], cfg["seeds"]))
    if args.one_case:
        cases = cases[:1]
    for fold, seed in cases:
        path = root / "cases" / f"fold-{fold}-seed-{seed}" / "result.json"
        result = (
            read_json(path) if path.exists() and not args.force
            else run_case(raw, labels, cfg, fold, seed)
        )
        results.append(result)
        print(f"fold={fold} seed={seed} gate={result['rl_gate_passed']} "
              f"gain={result['greedy_gate_delta_pp']:.4f}pp "
              f"greedy_outer={100*result['arms']['greedy']['outer']['balanced_accuracy']:.4f}%",
              flush=True)
    write_json(root / "summary.json", {"cases": results, "complete": len(results) == 4,
        "source_test_open_count": 0})


if __name__ == "__main__":
    sys.exit(main())
