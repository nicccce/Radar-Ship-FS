#!/usr/bin/env python3
"""Frozen 08B policy proposals under the 09A source-train-only beam protocol."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import run_block_rewrite as base
from radar_ship_fs.ppo.block_rewrite import MacroObservation, apply_macro_action

CONFIG = Path("configs/v16n/replay_guided_beam_v1.toml")
OLD = Path("experiments/improvement_replay_ppo_v1")
ARMS = ("replay_beam", "plain_beam", "uniform_beam", "replay_rollout")
ARM_CODE = {arm: i for i, arm in enumerate(ARMS)}


def checkpoint(fold: int, seed: int, method: str) -> Path:
    return OLD / "cases/base" / f"fold-{fold}-seed-{seed}-{method}" / "checkpoint.pt"


def mask(subset: tuple[int, ...], n: int) -> np.ndarray:
    result = np.zeros(n, dtype=np.float32)
    result[list(subset)] = 1.0
    return result


def key(subset: tuple[int, ...], data) -> tuple[int, ...]:
    return tuple(data.final_ids[index] for index in subset)


def better(items: dict[tuple[int, ...], float], data) -> tuple[int, ...]:
    return min(items, key=lambda subset: (-items[subset], key(subset, data)))


def load_models(data, config, fold, seed):
    agents = {}
    states = {}
    for name, method in (("replay", "replay_ppo"), ("plain", "plain_single_ppo")):
        path = checkpoint(fold, seed, method)
        state = torch.load(path, map_location="cpu")
        if state["phase"] != "complete" or state["model_state"] is None:
            raise RuntimeError(f"incomplete checkpoint: {path}")
        agent = base._build_agent(data.graph, "single_ppo", config, torch.device("cpu"))
        agent.model.load_state_dict(state["model_state"], strict=True)
        agent.model.eval()
        agent.model.requires_grad_(False)
        agents[name] = agent
        states[name] = state
    return agents, states


def common_starts(data, seed, fold, replay_state):
    training = {
        subset: float(row["score"])
        for subset, row in replay_state["archive"].items()
        if row["first_phase"] == "training"
    }
    if not training:
        raise AssertionError("no training archive")
    elite = better(training, data)
    random = base.random_starts(1, len(data.final_ids), 32, seed, fold, 20260923)[0]
    starts = {"mi32": data.mi32, "random32": random, "elite32": elite}
    assert all(len(set(value)) == 32 for value in starts.values())
    return starts, training


def proposal(parent, arm, agent, rng, n_features, progress):
    if arm == "uniform_beam":
        remove = int(rng.choice(parent["subset"]))
        remaining = np.setdiff1d(np.arange(n_features), np.asarray(parent["subset"]), assume_unique=True)
        add = int(rng.choice(remaining))
        action = (remove, add)
    else:
        obs = MacroObservation(mask(parent["subset"], n_features), progress, parent["score"], parent["best"])
        action = tuple(int(v) for v in agent.act_many([obs])[0][0])
    child = apply_macro_action(parent["subset"], action, n_features)
    return action, child


def choose_beam(children, data):
    """Keep three best and a lower-scoring child maximally distant from them."""
    ranked = sorted(children, key=lambda row: (-row["score"], key(row["subset"], data)))
    selected = ranked[:3]
    lower = [row for row in ranked[3:] if row["score"] < row["parent_score"]]
    if lower:

        def distance(row):
            item = set(row["subset"])
            return min(len(item.symmetric_difference(set(top["subset"]))) for top in selected)

        fourth = min(lower, key=lambda row: (-distance(row), key(row["subset"], data)))
    else:
        fourth = ranked[3]
    return selected + [fourth]


def search_start(arm, start_name, start, start_j, scorer, agent, data, config, rng, attempts=None):
    n = len(data.final_ids)
    rows, pruning = [], []
    seen = {start}
    scores = {start: start_j}
    root = dict(subset=start, score=start_j, best=start_j)
    best_curve = []
    fallbacks = duplicate_attempts = 0
    started = time.perf_counter()
    if arm == "replay_rollout":
        for trajectory in range(9):
            parent = root
            for step in range(8):
                action, child = proposal(parent, arm, agent, rng, n, step / 8)
                if attempts is not None:
                    attempts.append(
                        dict(
                            arm=arm,
                            start=start_name,
                            depth=step + 1,
                            parent=list(parent["subset"]),
                            action=list(action),
                            subset=list(child),
                            accepted=True,
                            source="policy",
                        )
                    )
                cached = child in getattr(scorer, "cache", {})
                score = scorer.score_many([child])[0]
                repeated = child in seen
                seen.add(child)
                scores[child] = score
                next_parent = dict(subset=child, score=score, best=max(parent["best"], score))
                rows.append(
                    dict(
                        start=start_name,
                        arm=arm,
                        request=len(rows) + 1,
                        depth=step + 1,
                        trajectory=trajectory,
                        parent=list(parent["subset"]),
                        action=list(action),
                        subset=list(child),
                        inner_j=score,
                        candidate_requests=1,
                        cache_hit=cached,
                        classifier_fits=0 if cached else 3,
                        repeated=repeated,
                        source="policy",
                        parent_j=parent["score"],
                        path_best_j=next_parent["best"],
                    )
                )
                best_curve.append(max(scores.values()))
                parent = next_parent
    else:
        beam = [root]
        for depth in range(1, 4):
            children = []
            for parent_index, parent in enumerate(beam):
                local = []
                resamples = 0
                while len(local) < 8:
                    action, child = proposal(parent, arm, agent, rng, n, (depth - 1) / 8)
                    if attempts is not None:
                        attempts.append(
                            dict(
                                arm=arm,
                                start=start_name,
                                depth=depth,
                                parent=list(parent["subset"]),
                                action=list(action),
                                subset=list(child),
                                accepted=child not in seen,
                                source="policy" if agent else "uniform",
                            )
                        )
                    if child not in seen:
                        seen.add(child)
                        local.append((action, child, "policy" if agent else "uniform"))
                        continue
                    duplicate_attempts += 1
                    resamples += 1
                    if resamples >= int(config["search"]["duplicate_resamples"]):
                        break
                while len(local) < 8:
                    action, child = proposal(parent, "uniform_beam", None, rng, n, (depth - 1) / 8)
                    if attempts is not None:
                        attempts.append(
                            dict(
                                arm=arm,
                                start=start_name,
                                depth=depth,
                                parent=list(parent["subset"]),
                                action=list(action),
                                subset=list(child),
                                accepted=child not in seen,
                                source="uniform_fallback",
                            )
                        )
                    if child in seen:
                        duplicate_attempts += 1
                        continue
                    seen.add(child)
                    fallbacks += 1
                    local.append((action, child, "uniform_fallback"))
                cached = [child in getattr(scorer, "cache", {}) for _, child, _ in local]
                values = scorer.score_many([child for _, child, _ in local])
                for (action, child, source), score, cache_hit in zip(local, values, cached):
                    scores[child] = score
                    node = dict(
                        subset=child,
                        score=score,
                        best=max(parent["best"], score),
                        parent_score=parent["score"],
                    )
                    children.append(node)
                    rows.append(
                        dict(
                            start=start_name,
                            arm=arm,
                            request=len(rows) + 1,
                            depth=depth,
                            parent_index=parent_index,
                            parent=list(parent["subset"]),
                            action=list(action),
                            subset=list(child),
                            inner_j=score,
                            candidate_requests=1,
                            cache_hit=cache_hit,
                            classifier_fits=0 if cache_hit else 3,
                            repeated=False,
                            source=source,
                            parent_j=parent["score"],
                            path_best_j=node["best"],
                        )
                    )
                    best_curve.append(max(scores.values()))
            beam = choose_beam(children, data)
            pruning.append(
                dict(
                    start=start_name,
                    arm=arm,
                    depth=depth,
                    retained=[
                        base.subset_payload(row["subset"], data) | {"inner_j": row["score"]} for row in beam
                    ],
                )
            )
    assert len(rows) == 72
    if arm != "replay_rollout":
        assert len(scores) == 73
    winner = better(scores, data)
    return (
        dict(
            start=start_name,
            arm=arm,
            start_subset=base.subset_payload(start, data),
            start_inner_j=start_j,
            endpoint=base.subset_payload(winner, data),
            endpoint_inner_j=scores[winner],
            new_request_best_inner_j=max(value for subset, value in scores.items() if subset != start),
            effective_unique_candidates=len(scores) - 1,
            proposal_duplicate_attempts=duplicate_attempts,
            uniform_fallbacks=fallbacks,
            fallback_rate=fallbacks / 72,
            best_at_8=best_curve[7],
            best_at_40=best_curve[39],
            best_at_72=best_curve[71],
            wall_seconds=time.perf_counter() - started,
        ),
        rows,
        pruning,
    )


def run_case(raw, labels, data, config, fold, seed, root, jobs, smoke=False):
    torch.set_num_threads(int(config["ppo"]["torch_threads"]))
    agents, states = load_models(data, config, fold, seed)
    starts, training = common_starts(data, seed, fold, states["replay"])
    start_scorer = base.SVCScorer(raw, labels, data, jobs)
    start_scores = dict(zip(starts, start_scorer.score_many(list(starts.values()))))
    assert abs(start_scores["elite32"] - training[starts["elite32"]]) < 1e-12
    case_dir = root / "cases" / f"fold-{fold}-seed-{seed}"
    case_dir.mkdir(parents=True, exist_ok=True)
    base.write_json(
        case_dir / "starts.json",
        {
            name: base.subset_payload(subset, data) | {"inner_j": start_scores[name]}
            for name, subset in starts.items()
        },
    )
    if smoke:
        # All six pairs are loaded; one real depth-one, eight-candidate beam per fold.
        scorer = base.SVCScorer(raw, labels, data, jobs)
        scorer.preload({starts["mi32"]: start_scores["mi32"]})
        rng = np.random.default_rng(np.random.SeedSequence([seed, fold, 20260923]))
        first = dict(subset=starts["mi32"], score=start_scores["mi32"], best=start_scores["mi32"])
        rows = []
        for arm in ARMS[:3]:
            for _ in range(8):
                action, child = proposal(
                    first,
                    arm,
                    agents["plain" if arm == "plain_beam" else "replay"] if arm != "uniform_beam" else None,
                    rng,
                    len(data.final_ids),
                    0.0,
                )
                j = scorer.score_many([child])[0]
                rows.append(
                    dict(arm=arm, action=list(action), subset=base.subset_payload(child, data), inner_j=j)
                )
        assert scorer.requests == 24
        base.write_json(
            case_dir / "smoke.json",
            dict(
                starts=base.read_json(case_dir / "starts.json"),
                candidates=rows,
                costs=scorer.costs(),
                outer_calls_during_search=0,
                checkpoint_hashes={
                    name: base.sha256(checkpoint(fold, seed, method))
                    for name, method in (("replay", "replay_ppo"), ("plain", "plain_single_ppo"))
                },
            ),
        )
        return
    arm_rows, proposals, prunes, costs = [], [], [], {}
    for arm in ARMS:
        scorer = base.SVCScorer(raw, labels, data, jobs)
        scorer.preload({subset: start_scores[name] for name, subset in starts.items()})
        agent = agents["plain" if arm == "plain_beam" else "replay"] if arm != "uniform_beam" else None
        for start_index, (name, subset) in enumerate(starts.items()):
            torch.manual_seed(seed + 100 * fold + 10000 * ARM_CODE[arm] + 1000 * start_index)
            rng = np.random.default_rng(
                np.random.SeedSequence([seed, fold, ARM_CODE[arm], start_index, 20260923])
            )
            before = scorer.costs()
            result, new_rows, new_prunes = search_start(
                arm, name, subset, start_scores[name], scorer, agent, data, config, rng
            )
            delta = base.cost_delta(before, scorer.costs())
            result["costs"] = delta
            arm_rows.append(result)
            proposals += new_rows
            prunes += new_prunes
        costs[arm] = scorer.costs()
    # Search is complete here. Outer labels are used only for selected endpoints.
    outer_cache = {}

    def outer(subset):
        value = tuple(subset)
        if value not in outer_cache:
            outer_cache[value] = base.endpoint_metrics(raw, labels, data, value)
        return outer_cache[value]

    for row in arm_rows:
        row["start_outer"] = outer(row["start_subset"]["selected_clean_indices_0based"])
        row["outer"] = outer(row["endpoint"]["selected_clean_indices_0based"])
        row["delta_inner_j"] = row["endpoint_inner_j"] - row["start_inner_j"]
        row["delta_outer_bacc"] = row["outer"]["balanced_accuracy"] - row["start_outer"]["balanced_accuracy"]
    endpoints = []
    for arm in ARMS:
        selected = min(
            (row for row in arm_rows if row["arm"] == arm),
            key=lambda row: (
                -row["endpoint_inner_j"],
                tuple(row["endpoint"]["selected_original_feature_ids_1based"]),
            ),
        )
        endpoints.append(
            dict(
                fold=fold,
                seed=seed,
                arm=arm,
                selected_start=selected["start"],
                endpoint=selected["endpoint"],
                inner_j=selected["endpoint_inner_j"],
                outer=selected["outer"],
                old_archive_best_inner_j=max(
                    float(row["score"]) for row in states["replay"]["archive"].values()
                ),
                old_training_best_inner_j=max(training.values()),
                new_requests_best_inner_j=max(
                    row["new_request_best_inner_j"] for row in arm_rows if row["arm"] == arm
                ),
                combined_best_inner_j=max(
                    max(float(row["score"]) for row in states["replay"]["archive"].values()),
                    max(row["new_request_best_inner_j"] for row in arm_rows if row["arm"] == arm),
                ),
            )
        )
    old_run = base.read_json(checkpoint(fold, seed, "replay_ppo").parent / "run.json")
    base.write_json(
        case_dir / "case.json",
        dict(
            fold=fold,
            seed=seed,
            checkpoint_hashes={
                name: base.sha256(checkpoint(fold, seed, method))
                for name, method in (("replay", "replay_ppo"), ("plain", "plain_single_ppo"))
            },
            starts=base.read_json(case_dir / "starts.json"),
            start_costs=start_scorer.costs(),
            arm_costs=costs,
            outer_endpoint_fits=len(outer_cache),
            outer_calls_during_search=0,
            historical_replay_training_cost=states["replay"]["case_cost"],
            historical_plain_training_cost=states["plain"]["case_cost"],
            old_08b_main=old_run["endpoints"]["main"],
            starts_results=arm_rows,
            endpoints=endpoints,
        ),
    )
    base.write_jsonl(
        case_dir / "candidates.jsonl", (row | base.subset_payload(row["subset"], data) for row in proposals)
    )
    base.write_jsonl(case_dir / "pruning.jsonl", prunes)


def report(root, config):
    cases = [base.read_json(path) for path in sorted((root / "cases").glob("*/case.json"))]
    if len(cases) != 6:
        raise RuntimeError(f"expected six completed cases, got {len(cases)}")
    endpoint_rows = [
        dict(fold=c["fold"], seed=c["seed"], arm=e["arm"], inner_j=e["inner_j"], **e["outer"])
        for c in cases
        for e in c["endpoints"]
    ]
    base.write_csv(root / "endpoints.csv", endpoint_rows)
    paired = []
    for case in cases:
        values = {row["arm"]: row["outer"]["balanced_accuracy"] for row in case["endpoints"]}
        replay = values["replay_beam"]
        old = case["old_08b_main"]["outer"]["balanced_accuracy"]
        static = base.read_json(OLD / "static_references.json")
        all_svc = static[str(case["fold"])]["endpoints"]["all_svc"]["outer"]["balanced_accuracy"]
        paired.append(
            dict(
                fold=case["fold"],
                seed=case["seed"],
                replay_beam=replay,
                uniform_beam=values["uniform_beam"],
                plain_beam=values["plain_beam"],
                replay_rollout=values["replay_rollout"],
                old_08b_main=old,
                all_svc=all_svc,
                replay_minus_uniform_pp=100 * (replay - values["uniform_beam"]),
                replay_minus_plain_pp=100 * (replay - values["plain_beam"]),
                replay_minus_rollout_pp=100 * (replay - values["replay_rollout"]),
                replay_minus_old_pp=100 * (replay - old),
                replay_minus_all_svc_pp=100 * (replay - all_svc),
            )
        )
    base.write_csv(root / "paired.csv", paired)
    base.write_json(
        root / "summary.json",
        dict(
            cases=6,
            means={
                name: float(np.mean([row[name] for row in paired]))
                for name in paired[0]
                if name not in ("fold", "seed")
            },
            positive_vs_uniform=sum(row["replay_minus_uniform_pp"] > 0 for row in paired),
            total_candidate_requests=sum(
                c["arm_costs"][arm]["candidate_requests"] for c in cases for arm in ARMS
            ),
            total_classifier_fits=sum(
                c["arm_costs"][arm]["classifier_fit_count"] for c in cases for arm in ARMS
            ),
            total_outer_endpoint_fits=sum(c["outer_endpoint_fits"] for c in cases),
            total_start_fits=sum(c["start_costs"]["classifier_fit_count"] for c in cases),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "run", "report"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    config = base.load_config(args.config)
    root = Path(config["output"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    base.write_json(root / "config.json", dict(config=config, config_sha256=base.sha256(args.config)))
    if args.stage == "report":
        report(root, config)
        return
    raw, labels = base.load_train(config)
    folds, _ = base.prepare_all_folds(raw, labels, config, root, args.jobs)
    for fold, data in folds.items():
        for seed in config["experiment"]["seeds"]:
            filename = "smoke.json" if args.stage == "smoke" else "case.json"
            path = root / "cases" / f"fold-{fold}-seed-{seed}" / filename
            if path.exists():
                continue
            print(f"{args.stage}: fold={fold} seed={seed}", flush=True)
            run_case(raw, labels, data, config, fold, seed, root, args.jobs, smoke=args.stage == "smoke")
    if args.stage == "run":
        report(root, config)


if __name__ == "__main__":
    main()
