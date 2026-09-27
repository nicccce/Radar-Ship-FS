#!/usr/bin/env python3
"""09B route A: train a variable-K policy and compare equal-budget searches.

Only the frozen source-train folds are loaded. Outer validation is evaluated
after all inner-score searches and endpoint choices have finished.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

import run_block_rewrite as base

CONFIG = Path("configs/v16n/variable_k_rl_v1.toml")
OLD = Path("experiments/improvement_replay_ppo_v1/cases/base")
ARMS = ("rl", "random", "greedy")
TYPES = ("ADD", "DELETE", "SWAP", "STOP")


def old_checkpoint(fold: int, seed: int) -> Path:
    return OLD / f"fold-{fold}-seed-{seed}-replay_ppo/checkpoint.pt"


def old_run(fold: int, seed: int) -> Path:
    return old_checkpoint(fold, seed).parent / "run.json"


def rank_key(mask: tuple[int, ...], score: float, data) -> tuple:
    return (-score, tuple(data.final_ids[i] for i in mask))


def common_starts(data, fold: int, seed: int):
    state = torch.load(old_checkpoint(fold, seed), map_location="cpu")
    training = {
        tuple(mask): float(row["score"])
        for mask, row in state["archive"].items()
        if row["first_phase"] == "training"
    }
    if not training:
        raise AssertionError("08B training archive is empty")
    elite = min(training, key=lambda mask: rank_key(mask, training[mask], data))
    starts = {
        "mi32": data.mi32,
        "elite32": elite,
        "all65": tuple(range(len(data.final_ids))),
    }
    assert len(starts["mi32"]) == len(starts["elite32"]) == 32
    assert len(starts["all65"]) == 65
    return starts, state


def legal_types(mask: tuple[int, ...], min_k: int, max_k: int):
    k = len(mask)
    return (k < max_k, k > min_k, k > 0 and k < 65, True)


def apply(mask: tuple[int, ...], action: tuple[str, int | None, int | None],
          min_k: int, max_k: int) -> tuple[int, ...]:
    kind, remove, add = action
    selected = set(mask)
    if kind not in TYPES or not legal_types(mask, min_k, max_k)[TYPES.index(kind)]:
        raise ValueError(f"illegal action {action} at K={len(mask)}")
    if kind in ("DELETE", "SWAP"):
        if remove not in selected:
            raise ValueError("remove index absent")
        selected.remove(remove)
    if kind in ("ADD", "SWAP"):
        if add in mask or add is None or not 0 <= add < 65:
            raise ValueError("add index already present or out of range")
        selected.add(add)
    result = tuple(sorted(selected))
    if not min_k <= len(result) <= max_k:
        raise AssertionError("K constraint violated")
    return result


def random_action(mask, rng, min_k, max_k):
    kinds = [kind for kind, legal in zip(TYPES, legal_types(mask, min_k, max_k)) if legal]
    kind = str(rng.choice(kinds))
    selected = np.asarray(mask, dtype=int)
    outside = np.setdiff1d(np.arange(65), selected, assume_unique=True)
    remove = int(rng.choice(selected)) if kind in ("DELETE", "SWAP") else None
    add = int(rng.choice(outside)) if kind in ("ADD", "SWAP") else None
    return kind, remove, add


class VariableKPolicy(nn.Module):
    """Fresh actor-critic with masked operation, remove, and add heads."""

    def __init__(self, mi: np.ndarray, hidden: int):
        super().__init__()
        self.register_buffer("mi", torch.as_tensor(mi, dtype=torch.float32))
        self.body = nn.Sequential(nn.Linear(65 * 2 + 3, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.kind = nn.Linear(hidden, 4)
        self.remove = nn.Linear(hidden, 65)
        self.add = nn.Linear(hidden, 65)
        self.value = nn.Linear(hidden, 1)

    def forward(self, mask: tuple[int, ...], score: float, best: float):
        bits = torch.zeros(65)
        bits[list(mask)] = 1.0
        extras = torch.tensor([len(mask) / 65, score, best], dtype=torch.float32)
        latent = self.body(torch.cat((bits, self.mi, extras)))
        return self.kind(latent), self.remove(latent), self.add(latent), self.value(latent).squeeze()

    def sample(self, mask, score, best, min_k, max_k):
        kind_logits, remove_logits, add_logits, value = self.forward(mask, score, best)
        legal = torch.tensor(legal_types(mask, min_k, max_k))
        kind_dist = Categorical(logits=kind_logits.masked_fill(~legal, -1e9))
        kind_index = kind_dist.sample()
        kind = TYPES[int(kind_index)]
        logp, entropy = kind_dist.log_prob(kind_index), kind_dist.entropy()
        selected = torch.zeros(65, dtype=torch.bool)
        selected[list(mask)] = True
        remove = add = None
        if kind in ("DELETE", "SWAP"):
            dist = Categorical(logits=remove_logits.masked_fill(~selected, -1e9))
            choice = dist.sample()
            remove = int(choice)
            logp, entropy = logp + dist.log_prob(choice), entropy + dist.entropy()
        if kind in ("ADD", "SWAP"):
            dist = Categorical(logits=add_logits.masked_fill(selected, -1e9))
            choice = dist.sample()
            add = int(choice)
            logp, entropy = logp + dist.log_prob(choice), entropy + dist.entropy()
        return (kind, remove, add), logp, value, entropy


def payload(mask, score, data):
    return base.subset_payload(mask, data) | {"K": len(mask), "inner_j": float(score)}


def search_start(arm, start_name, start, start_score, raw, labels, data, config,
                 fold, seed, case_dir, jobs, policy=None, optimizer=None, smoke=False):
    search = config["search"]
    min_k, max_k = int(search["min_k"]), int(search["max_k"])
    batch_size = int(search["batch_size"])
    target = 8 if smoke else int(search["unique_per_start"])
    train_target = 8 if smoke else int(search["training_unique_per_start"])
    if target % batch_size or train_target % batch_size:
        raise ValueError("budgets must be whole batches")
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, fold, ARMS.index(arm), list(("mi32", "elite32", "all65")).index(start_name), 20260923]
    ))
    scorer = base.SVCScorer(raw, labels, data, jobs)
    scorer.preload({start: start_score})
    archive = {start: float(start_score)}
    current = start
    rows, attempts, updates = [], [], []
    duplicate_count = stop_count = 0
    started = time.perf_counter()
    while len(rows) < target:
        phase = "training" if len(rows) < train_target else "frozen"
        if arm == "rl":
            policy.train(phase == "training")
        parent = current
        parent_score = archive[parent]
        best_before = max(archive.values())
        proposals = []
        local_seen = set()
        stopped = False
        for attempt_no in range(int(search["max_attempts_per_batch"])):
            if len(proposals) == batch_size:
                break
            if arm == "rl":
                with torch.set_grad_enabled(phase == "training"):
                    action, logp, value, entropy = policy.sample(
                        parent, parent_score, best_before, min_k, max_k
                    )
            else:
                action = random_action(parent, rng, min_k, max_k)
                logp = value = entropy = None
            child = apply(parent, action, min_k, max_k)
            stop = action[0] == "STOP"
            repeated = child in archive or child in local_seen
            attempts.append({
                "phase": phase, "parent": list(parent), "action": action,
                "subset": list(child), "stop": stop, "duplicate": repeated,
            })
            if stop:
                stop_count += 1
                stopped = True
                continue
            if repeated:
                duplicate_count += 1
                continue
            local_seen.add(child)
            proposals.append((action, child, logp, value, entropy))
        if len(proposals) != batch_size:
            raise RuntimeError(f"{arm}/{start_name}: could not fill unique batch")
        children = [item[1] for item in proposals]
        before = scorer.costs()
        scores = scorer.score_many(children)
        delta = base.cost_delta(before, scorer.costs())
        if delta["classifier_fit_count"] != 3 * batch_size or delta["cache_hits"]:
            raise AssertionError("a new-unique batch had a cache hit")
        for (action, child, _, _, _), score in zip(proposals, scores):
            archive[child] = float(score)
            rows.append({
                "arm": arm, "start": start_name, "phase": phase,
                "request": len(rows) + 1, "parent": list(parent),
                "parent_inner_j": parent_score, "action": action,
                "subset": list(child), "K": len(child), "inner_j": float(score),
                "classifier_fits": 3,
                "original_feature_ids_1based": list(data.mapping.clean_indices_to_original_ids_1based(child)),
            })
        if arm == "rl" and phase == "training":
            rewards = torch.tensor([100 * (score - parent_score) for score in scores], dtype=torch.float32)
            logps = torch.stack([item[2] for item in proposals])
            values = torch.stack([item[3] for item in proposals])
            entropies = torch.stack([item[4] for item in proposals])
            advantage = rewards - values.detach()
            loss = -(logps * advantage).mean() + 0.5 * (values - rewards).square().mean()
            loss -= float(config["policy"]["entropy_coef"]) * entropies.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            updates.append({"after_unique": len(rows), "loss": float(loss.detach()),
                            "mean_reward_pp": float(rewards.mean())})
        if arm == "random":
            current = children[int(rng.integers(batch_size))]
        else:
            current = min(children + [parent], key=lambda mask: rank_key(mask, archive[mask], data))
        if stopped or len(rows) % 32 == 0:
            current = min(archive, key=lambda mask: rank_key(mask, archive[mask], data))
        if len(rows) % 80 == 0 or len(rows) == target:
            print(f"f{fold} s{seed} {arm}/{start_name}: {len(rows)}/{target} unique", flush=True)
    if scorer.fit_count != 3 * target or scorer.requests != target:
        raise AssertionError("incorrect candidate cost")
    winner = min(archive, key=lambda mask: rank_key(mask, archive[mask], data))
    result = {
        "arm": arm, "start": start_name, "start_endpoint": payload(start, start_score, data),
        "endpoint": payload(winner, archive[winner], data),
        "new_unique_masks": target, "candidate_requests": scorer.requests,
        "proposal_attempts": len(attempts), "duplicate_proposals": duplicate_count,
        "stop_proposals": stop_count, "physical_svc_fits": scorer.fit_count,
        "score_fit_seconds": scorer.fit_seconds, "wall_seconds": time.perf_counter() - started,
        "updates": updates,
        "best_by_k": [payload(min((mask for mask in archive if len(mask) == k),
                                 key=lambda mask: rank_key(mask, archive[mask], data)),
                              max(archive[mask] for mask in archive if len(mask) == k), data)
                      for k in sorted({len(mask) for mask in archive})],
    }
    stem = f"{arm}-{start_name}"
    base.write_jsonl(case_dir / f"{stem}-candidates.jsonl", rows)
    base.write_jsonl(case_dir / f"{stem}-attempts.jsonl", attempts)
    return result


def run_case(raw, labels, data, config, fold, seed, root, jobs, smoke=False):
    case_dir = root / "cases" / f"fold-{fold}-seed-{seed}"
    case_dir.mkdir(parents=True, exist_ok=True)
    starts, state = common_starts(data, fold, seed)
    start_scorer = base.SVCScorer(raw, labels, data, jobs)
    start_scores = dict(zip(starts, start_scorer.score_many(list(starts.values()))))
    assert abs(start_scores["elite32"] - float(state["archive"][starts["elite32"]]["score"])) < 1e-12
    mi = np.asarray(data.graph.mutual_information, dtype=float)
    mi = (mi - mi.mean()) / (mi.std() + 1e-8)
    torch.manual_seed(seed + fold * 100)
    policy = VariableKPolicy(mi, int(config["policy"]["hidden_dim"]))
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(config["policy"]["learning_rate"]))
    rows = []
    started = time.perf_counter()
    for arm in ARMS:
        for name, mask in starts.items():
            rows.append(search_start(arm, name, mask, start_scores[name], raw, labels, data,
                                     config, fold, seed, case_dir, jobs,
                                     policy if arm == "rl" else None,
                                     optimizer if arm == "rl" else None, smoke))
    # Search and all choices are frozen before any outer call.
    assert all(row["new_unique_masks"] == (8 if smoke else 320) for row in rows)
    assert all(row["physical_svc_fits"] == 3 * row["new_unique_masks"] for row in rows)
    if smoke:
        result = {"fold": fold, "seed": seed, "starts": {name: payload(mask, start_scores[name], data)
                  for name, mask in starts.items()}, "arms": rows,
                  "outer_calls_during_search": 0,
                  "source_test_open_count": 0, "wall_seconds": time.perf_counter() - started}
        base.write_json(case_dir / "smoke.json", result)
        return result
    old = base.read_json(old_run(fold, seed))["endpoints"]["main"]
    old_mask = tuple(old["selected_clean_indices_0based"])
    reference_scorer = base.SVCScorer(raw, labels, data, jobs)
    old_j = reference_scorer.score_many([old_mask])[0]
    mi_order = np.lexsort((np.asarray(data.final_ids), -np.asarray(data.graph.mutual_information)))
    mi_masks = [tuple(sorted(int(i) for i in mi_order[:k])) for k in range(16, 66)]
    mi_scores = reference_scorer.score_many(mi_masks)
    mi_scan = [payload(mask, score, data) for mask, score in zip(mi_masks, mi_scores)]
    mi_best = min(mi_scan, key=lambda row: (-row["inner_j"], row["selected_original_feature_ids_1based"]))
    selected = {}
    for arm in ARMS:
        chosen = min((row for row in rows if row["arm"] == arm),
                     key=lambda row: (-row["endpoint"]["inner_j"],
                                      row["endpoint"]["selected_original_feature_ids_1based"]))
        selected[arm] = chosen["endpoint"] | {"selected_start": chosen["start"]}
    # The following is the first use of the outer-validation rows.
    outer_cache = {}
    def outer(mask):
        mask = tuple(mask)
        if mask not in outer_cache:
            outer_cache[mask] = base.endpoint_metrics(raw, labels, data, mask)
        return outer_cache[mask]
    for arm, endpoint in selected.items():
        endpoint["outer"] = outer(endpoint["selected_clean_indices_0based"])
    old_endpoint = payload(old_mask, old_j, data) | {"outer": outer(old_mask)}
    all_endpoint = payload(starts["all65"], start_scores["all65"], data) | {"outer": outer(starts["all65"])}
    mi_best["outer"] = outer(mi_best["selected_clean_indices_0based"])
    case = {
        "fold": fold, "seed": seed, "starts": {name: payload(mask, start_scores[name], data)
                for name, mask in starts.items()}, "start_scorer_costs": start_scorer.costs(),
        "arms": rows, "selected": selected, "old_08b_k32": old_endpoint,
        "old_08b_historical_requests": 1440, "all65": all_endpoint,
        "mi_k_scan": mi_scan, "mi_k_scan_best": mi_best,
        "reference_scorer_costs": reference_scorer.costs(),
        "outer_calls_during_search": 0, "outer_endpoint_fits": len(outer_cache),
        "source_test_open_count": 0, "wall_seconds": time.perf_counter() - started,
        "checkpoint_sha256": base.sha256(old_checkpoint(fold, seed)),
    }
    base.write_json(case_dir / "case.json", case)
    return case


def report(root, config):
    cases = [base.read_json(root / "cases" / f"fold-{fold}-seed-{seed}" / "case.json")
             for fold in config["experiment"]["outer_folds"]
             for seed in config["experiment"]["seeds"]]
    rows = []
    for case in cases:
        for arm, endpoint in case["selected"].items():
            bacc = endpoint["outer"]["balanced_accuracy"]
            random_b = case["selected"]["random"]["outer"]["balanced_accuracy"]
            greedy_b = case["selected"]["greedy"]["outer"]["balanced_accuracy"]
            old_b = case["old_08b_k32"]["outer"]["balanced_accuracy"]
            all_b = case["all65"]["outer"]["balanced_accuracy"]
            costs = [row for row in case["arms"] if row["arm"] == arm]
            rows.append({"fold": case["fold"], "seed": case["seed"], "arm": arm,
                         "selected_start": endpoint["selected_start"], "K": endpoint["K"],
                         "inner_j": endpoint["inner_j"], **endpoint["outer"],
                         "candidate_requests": sum(row["candidate_requests"] for row in costs),
                         "unique_masks": sum(row["new_unique_masks"] for row in costs),
                         "proposal_attempts": sum(row["proposal_attempts"] for row in costs),
                         "duplicate_proposals": sum(row["duplicate_proposals"] for row in costs),
                         "stop_proposals": sum(row["stop_proposals"] for row in costs),
                         "physical_svc_fits": sum(row["physical_svc_fits"] for row in costs),
                         "wall_seconds": sum(row["wall_seconds"] for row in costs),
                         "minus_best_simple_pp": 100 * (bacc - max(random_b, greedy_b)),
                         "minus_old_08b_pp": 100 * (bacc - old_b),
                         "minus_all65_pp": 100 * (bacc - all_b)})
    base.write_csv(root / "endpoints.csv", rows)
    folds = []
    for fold in config["experiment"]["outer_folds"]:
        for arm in ARMS:
            group = [row for row in rows if row["fold"] == fold and row["arm"] == arm]
            folds.append({"fold": fold, "arm": arm,
                          "outer_bacc": float(np.mean([row["balanced_accuracy"] for row in group])),
                          "outer_accuracy": float(np.mean([row["accuracy"] for row in group])),
                          "inner_j": float(np.mean([row["inner_j"] for row in group])),
                          "K": float(np.mean([row["K"] for row in group]))})
    base.write_csv(root / "fold_means.csv", folds)
    rl = [row for row in rows if row["arm"] == "rl"]
    summary = {"cases": len(cases), "fold_means": folds,
               "means": {arm: float(np.mean([row["balanced_accuracy"] for row in rows if row["arm"] == arm]))
                         for arm in ARMS},
               "rl_minus_best_simple_pp": float(np.mean([row["minus_best_simple_pp"] for row in rl])),
               "rl_minus_old_08b_pp": float(np.mean([row["minus_old_08b_pp"] for row in rl])),
               "rl_minus_all65_pp": float(np.mean([row["minus_all65_pp"] for row in rl])),
               "rl_better_than_both_simple_cases": sum(row["minus_best_simple_pp"] > 0 for row in rl),
               "rl_all65_endpoint_cases": sum(row["K"] == 65 for row in rl),
               "physical_svc_fits_search": sum(row["physical_svc_fits"] for row in rows),
               "historical_08b_requests": 1440 * len(cases)}
    paired = []
    k_rows = []
    for case in cases:
        selected = case["selected"]
        rl_b = selected["rl"]["outer"]["balanced_accuracy"]
        random_b = selected["random"]["outer"]["balanced_accuracy"]
        greedy_b = selected["greedy"]["outer"]["balanced_accuracy"]
        old_b = case["old_08b_k32"]["outer"]["balanced_accuracy"]
        all_b = case["all65"]["outer"]["balanced_accuracy"]
        paired.append({
            "fold": case["fold"], "seed": case["seed"],
            "rl_bacc": rl_b, "random_bacc": random_b, "greedy_bacc": greedy_b,
            "old_08b_bacc": old_b, "all65_bacc": all_b,
            "mi_k_scan_best_bacc": case["mi_k_scan_best"]["outer"]["balanced_accuracy"],
            "rl_minus_random_pp": 100 * (rl_b - random_b),
            "rl_minus_greedy_pp": 100 * (rl_b - greedy_b),
            "rl_minus_old_08b_pp": 100 * (rl_b - old_b),
            "rl_minus_all65_pp": 100 * (rl_b - all_b),
        })
        for branch in case["arms"]:
            for point in branch["best_by_k"]:
                k_rows.append({"fold": case["fold"], "seed": case["seed"],
                               "arm": branch["arm"], "start": branch["start"],
                               "K": point["K"], "best_inner_j": point["inner_j"]})
    base.write_csv(root / "paired.csv", paired)
    base.write_csv(root / "j_by_k.csv", k_rows)
    summary["reference_means"] = {
        "old_08b_k32": float(np.mean([case["old_08b_k32"]["outer"]["balanced_accuracy"] for case in cases])),
        "all65": float(np.mean([case["all65"]["outer"]["balanced_accuracy"] for case in cases])),
        "mi_k_scan_best": float(np.mean([
            case["mi_k_scan_best"]["outer"]["balanced_accuracy"] for case in cases
        ])),
    }
    summary["total_costs"] = {
        "new_unique_masks": sum(row["unique_masks"] for row in rows),
        "proposal_attempts": sum(row["proposal_attempts"] for row in rows),
        "duplicate_proposals": sum(row["duplicate_proposals"] for row in rows),
        "stop_proposals": sum(row["stop_proposals"] for row in rows),
        "start_svc_fits": sum(case["start_scorer_costs"]["classifier_fit_count"] for case in cases),
        "reference_svc_fits": sum(case["reference_scorer_costs"]["classifier_fit_count"] for case in cases),
        "outer_svc_fits": sum(case["outer_endpoint_fits"] for case in cases),
        "case_wall_seconds": sum(case["wall_seconds"] for case in cases),
    }
    base.write_json(root / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "run", "report"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    config = base.load_config(args.config)
    if float(config["scorer"]["C"]) != 1 or abs(float(config["scorer"]["gamma"]) - 1/65) > 1e-15:
        raise ValueError("v1 requires C=1, gamma=1/65; reparameterize both scorers before changing")
    root = Path(config["output"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    base.write_json(root / "config.json", {"config": config, "config_sha256": base.sha256(args.config)})
    if args.stage == "report":
        print(report(root, config))
        return
    torch.set_num_threads(int(config["policy"]["torch_threads"]))
    raw, labels = base.load_train(config)
    folds = [0] if args.stage == "smoke" else config["experiment"]["outer_folds"]
    for fold in folds:
        data = base.prepare_fold(raw, labels, config, int(fold), root)
        seeds = config["experiment"]["seeds"][:1] if args.stage == "smoke" else config["experiment"]["seeds"]
        for seed in seeds:
            name = "smoke.json" if args.stage == "smoke" else "case.json"
            if (root / "cases" / f"fold-{fold}-seed-{seed}" / name).exists():
                continue
            print(f"{args.stage}: fold={fold} seed={seed}", flush=True)
            run_case(raw, labels, data, config, int(fold), int(seed), root, args.jobs,
                     smoke=args.stage == "smoke")
    if args.stage == "run":
        print(report(root, config))


if __name__ == "__main__":
    main()
