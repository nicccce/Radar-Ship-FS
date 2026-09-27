#!/usr/bin/env python3
"""09B route B: sample-wise sequential masked inference on source-train only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.distributions import Categorical

import run_block_rewrite as base

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
N_GROUPS = 7
N_STATES = 1 << N_GROUPS
N_FEATURES = 65
MAX_K = 64


def load_config():
    with (ROOT / "configs/v16n/dynamic_sample_rl_v1.toml").open("rb") as f:
        return tomllib.load(f)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def fold_data(raw, labels, fold):
    context = base.read_json(ROOT / f"experiments/k32_reward_robustness_v1/contexts/outer-fold-{fold}.json")
    train = np.asarray(context["outer_train_rows"], dtype=int)
    val = np.asarray(context["outer_validation_rows"], dtype=int)
    assert not np.intersect1d(train, val).size
    ids, _ = base.clean_on_outer_train(raw[train])
    ids = np.asarray(ids, dtype=int)
    assert len(ids) == N_FEATURES
    assert ids.tolist() == context["final_feature_ids_1based"]
    xtr = raw[train][:, ids - 1]
    # This ranking uses this outer-train only, before any outer evaluation.
    mi = mutual_info_classif(xtr, labels[train], random_state=20260923 + fold)
    order = np.lexsort((ids, -mi)).astype(int)
    probe = order[:8]
    groups = [order[8 + 8 * g:16 + 8 * g] for g in range(N_GROUPS)]
    assert all(len(g) == 8 for g in groups)
    assert len(set(np.concatenate([probe, *groups]).tolist())) == MAX_K
    return train, val, ids, xtr, probe, groups, mi


def masks_for(probe, groups):
    masks = np.zeros((N_STATES, N_FEATURES), dtype=np.float32)
    masks[:, probe] = 1
    for state in range(N_STATES):
        for g in range(N_GROUPS):
            if state & (1 << g):
                masks[state, groups[g]] = 1
    assert masks.sum(axis=1).max() == MAX_K
    return masks


def visible(x, mask):
    """The only classifier/actor value channel; hidden coordinates are exact zero."""
    mask = np.broadcast_to(mask, x.shape)
    values = x * mask
    return np.concatenate((values, mask, 1 - mask), axis=-1).astype(np.float32)


class Classifier(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * N_FEATURES, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


def train_classifier(x, y, masks, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Classifier(int(cfg["hidden"]))
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    count = np.bincount(y, minlength=2)
    weights = torch.as_tensor(len(y) / (2 * count), dtype=torch.float32)
    nsteps = 0
    started = time.perf_counter()
    model.train()
    for _ in range(int(cfg["epochs"])):
        for rows in np.array_split(rng.permutation(len(y)), math.ceil(len(y) / int(cfg["batch_size"]))):
            # Random group masks, plus exact K32 states; probe is always public.
            states = rng.integers(N_STATES, size=len(rows))
            fixed = rng.random(len(rows)) < 0.2
            states[fixed] = 7
            inp = torch.from_numpy(visible(x[rows], masks[states]))
            logits = model(inp)
            target = torch.as_tensor(y[rows], dtype=torch.long)
            loss = nn.functional.cross_entropy(logits, target, weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            nsteps += 1
    model.eval()
    return model, {"fit_seconds": time.perf_counter() - started, "optimizer_steps": nsteps,
                   "training_rows": len(y)}


@torch.no_grad()
def prediction_table(model, x, masks, batch=512):
    table = np.empty((len(x), N_STATES, 2), dtype=np.float32)
    for state in range(N_STATES):
        mask = masks[state]
        for start in range(0, len(x), batch):
            end = min(len(x), start + batch)
            logits = model(torch.from_numpy(visible(x[start:end], mask)))
            table[start:end, state] = logits.softmax(-1).numpy()
    return table


def actor_input(x, states, masks, probs):
    idx = np.arange(len(states))
    mask = masks[states]
    obs = visible(x, mask)
    # The actor sees only public values, mask/missing bits, classifier output, and step.
    step = np.fromiter((int(s).bit_count() for s in states), dtype=np.float32, count=len(states))
    return np.concatenate((obs, probs[idx, states], (step / N_GROUPS)[:, None]), axis=1).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(3 * N_FEATURES + 3, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, N_GROUPS + 1)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.body(obs)
        return self.actor(h), self.critic(h).squeeze(-1)


def legal_logits(logits, states, min_acquisitions):
    legal = np.ones((len(states), N_GROUPS + 1), dtype=bool)
    for g in range(N_GROUPS):
        legal[:, g] = (states & (1 << g)) == 0
    legal[:, -1] = np.fromiter((int(s).bit_count() >= min_acquisitions for s in states),
                              dtype=bool, count=len(states))
    return logits.masked_fill(~torch.from_numpy(legal), -1e9)


def sample_episodes(policy, x, probs, y, masks, cfg, rng, learn, max_groups=None):
    n = len(y)
    states = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    decisions = np.zeros(n, dtype=np.int8)
    logps, values, entropies, owners = [], [], [], []
    for _ in range(N_GROUPS + 1):
        active = np.flatnonzero(~done)
        if not len(active):
            break
        obs = torch.from_numpy(actor_input(x[active], states[active], masks, probs[active]))
        logits, value = policy(obs)
        dist = Categorical(logits=legal_logits(logits, states[active], int(cfg["min_acquisitions"])))
        action = dist.sample() if learn else dist.logits.argmax(-1)
        chosen = action.numpy()
        decisions[active] += 1
        if learn:
            logps.append(dist.log_prob(action))
            values.append(value)
            entropies.append(dist.entropy())
            owners.append(active)
        stop = chosen == N_GROUPS
        done[active[stop]] = True
        for g in range(N_GROUPS):
            take = active[chosen == g]
            states[take] |= 1 << g
        done[active[states[active] == N_STATES - 1]] = True
        if max_groups is not None:
            done[active[[int(states[j]).bit_count() >= max_groups for j in active]]] = True
    assert done.all() and decisions.min() >= int(cfg["min_acquisitions"])
    k = 8 + 8 * np.fromiter((int(s).bit_count() for s in states), dtype=int, count=n)
    assert k.max() <= MAX_K
    pred = probs[np.arange(n), states].argmax(-1)
    class_counts = np.bincount(y, minlength=2)
    weights = len(y) / (2 * class_counts[y])
    ptrue = probs[np.arange(n), states, y].clip(1e-5, 1)
    reward = weights * np.log(ptrue) - float(cfg["cost_per_feature"]) * (k - 8)
    if learn:
        rewards = torch.from_numpy(reward.astype(np.float32))
        actor_losses, critic_losses, ent = [], [], []
        for lp, v, entropy, owner in zip(logps, values, entropies, owners):
            advantage = rewards[owner] - v
            actor_losses.append(-(lp * advantage.detach()).mean())
            critic_losses.append(advantage.square().mean())
            ent.append(entropy.mean())
        loss = torch.stack(actor_losses).mean() + 0.5 * torch.stack(critic_losses).mean()
        loss -= float(cfg["entropy"]) * torch.stack(ent).mean()
        return states, k, pred, float(reward.mean()), loss, decisions
    return states, k, pred, float(reward.mean()), None, decisions


def train_policy(x, probs, y, masks, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = ActorCritic(int(cfg["hidden"]))
    opt = torch.optim.Adam(policy.parameters(), lr=float(cfg["learning_rate"]))
    started = time.perf_counter()
    for _ in range(int(cfg["updates"])):
        rows = rng.choice(len(y), size=int(cfg["batch_size"]), replace=True)
        _, _, _, _, loss, _ = sample_episodes(policy, x[rows], probs[rows], y[rows], masks, cfg, rng, True)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1)
        opt.step()
    policy.eval()
    with torch.no_grad():
        _, k, pred, reward, _, decisions = sample_episodes(policy, x, probs, y, masks, cfg, rng, False)
    return policy, {"fit_seconds": time.perf_counter() - started, "updates": int(cfg["updates"]),
                    "oof_mean_k": float(k.mean()), "oof_reward": reward,
                    "oof_bacc": float(balanced_accuracy_score(y, pred)),
                    "oof_min_decisions": int(decisions.min())}


def sequential_gate(probs, x, masks, mode, gate=None, threshold=None, min_acquisitions=2):
    states = np.zeros(len(x), dtype=np.int64)
    active = np.ones(len(x), dtype=bool)
    for step in range(N_GROUPS + 1):
        rows = np.flatnonzero(active)
        if not len(rows):
            break
        if step >= min_acquisitions:
            if mode == "supervised":
                obs = actor_input(x[rows], states[rows], masks, probs[rows])
                stop = gate.predict(obs).astype(bool)
            else:
                stop = probs[rows, states[rows]].max(axis=1) >= threshold
            active[rows[stop]] = False
            rows = rows[~stop]
        if step == N_GROUPS:
            active[rows] = False
        else:
            states[rows] |= 1 << step
    return states


def train_supervised_gate(x, probs, y, masks, cost, min_acquisitions):
    # Training labels use OOF true-class log loss on *future* fixed-order states.
    # Features used by the fitted gate remain strictly observable at decision time.
    ladder = np.asarray([sum(1 << g for g in range(step)) for step in range(N_GROUPS + 1)])
    n = len(y)
    classes = np.bincount(y, minlength=2)
    weights = n / (2 * classes[y])
    utility = np.stack([weights * np.log(probs[np.arange(n), s, y].clip(1e-5, 1))
                        - cost * (8 * step) for step, s in enumerate(ladder)], axis=1)
    rows, target = [], []
    for step in range(min_acquisitions, N_GROUPS):
        state = np.full(n, ladder[step], dtype=int)
        rows.append(actor_input(x, state, masks, probs))
        target.append((utility[:, step] >= utility[:, step + 1:].max(axis=1)).astype(int))
    xx = np.concatenate(rows)
    yy = np.concatenate(target)
    if len(np.unique(yy)) < 2:
        return ConstantGate(int(yy[0])), {"positive_rate": float(yy.mean()), "fit_seconds": 0}
    started = time.perf_counter()
    gate = LogisticRegression(max_iter=200, class_weight="balanced", random_state=0).fit(xx, yy)
    return gate, {"positive_rate": float(yy.mean()), "fit_seconds": time.perf_counter() - started}


class ConstantGate:
    def __init__(self, value):
        self.value = value

    def predict(self, x):
        return np.full(len(x), self.value)


def metric(y, pred, k):
    rec = recall_score(y, pred, labels=[0, 1], average=None)
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)), "recall_negative": float(rec[0]),
            "recall_positive": float(rec[1]), "mean_k": float(np.mean(k)),
            "p10_k": float(np.percentile(k, 10)), "p50_k": float(np.median(k)),
            "p90_k": float(np.percentile(k, 90))}


def svc_ref(xtr, ytr, xv, cols):
    scaler = StandardScaler().fit(xtr[:, cols])
    model = SVC(C=1, gamma=1 / 65, class_weight="balanced").fit(scaler.transform(xtr[:, cols]), ytr)
    return model.predict(scaler.transform(xv[:, cols]))


def case(raw, labels, cfg, fold, seed, smoke=False):
    started = time.perf_counter()
    train, val, ids, xtr, probe, groups, mi = fold_data(raw, labels, fold)
    masks = masks_for(probe, groups)
    # Smoke uses a real fold with reduced optimizer work; no validation is accessed
    # until all training-only checks and models have finished.
    class_cfg = dict(cfg["classifier"])
    policy_cfg = dict(cfg["policy"])
    if smoke:
        class_cfg["epochs"] = 2
        policy_cfg["updates"] = 4
    ytr = (labels[train] == 1).astype(int)
    oof = np.empty((len(train), N_STATES, 2), dtype=np.float32)
    oof_count = np.zeros(len(train), dtype=int)
    costs = []
    split = StratifiedKFold(n_splits=int(class_cfg["oof_splits"]), shuffle=True, random_state=seed)
    for split_id, (fit, held) in enumerate(split.split(xtr, ytr)):
        scaler = StandardScaler().fit(xtr[fit])
        model, cost = train_classifier(scaler.transform(xtr[fit]).astype(np.float32), ytr[fit], masks,
                                       class_cfg, seed + 100 + split_id)
        oof[held] = prediction_table(model, scaler.transform(xtr[held]).astype(np.float32), masks)
        oof_count[held] += 1
        costs.append(cost)
    assert np.all(oof_count == 1), "policy reward must use exactly one held-out prediction"
    # Explicit mutation checks: changing any hidden coordinate has no effect on either input.
    example = np.zeros((1, N_FEATURES), dtype=np.float32)
    hidden = np.flatnonzero(masks[0] == 0)
    altered = example.copy()
    altered[0, hidden] = 1234
    assert np.array_equal(visible(example, masks[0]), visible(altered, masks[0]))
    assert np.array_equal(actor_input(example, np.array([0]), masks, oof[:1]),
                          actor_input(altered, np.array([0]), masks, oof[:1]))
    assert np.array_equal(masks[0, hidden], np.zeros(len(hidden)))
    if smoke:
        altered_raw = raw.copy()
        altered_labels = labels.copy()
        altered_raw[val] += 1000
        altered_labels[val] *= -1
        train2, val2, ids2, xtr2, probe2, groups2, mi2 = fold_data(
            altered_raw, altered_labels, fold)
        assert np.array_equal(train, train2) and np.array_equal(val, val2)
        assert np.array_equal(ids, ids2) and np.array_equal(xtr, xtr2)
        assert np.array_equal(probe, probe2) and all(np.array_equal(a, b) for a, b in zip(groups, groups2))
        assert np.array_equal(mi, mi2)
        for state in range(N_STATES):
            trial = np.arange(N_FEATURES, dtype=np.float32)[None, :]
            changed = trial.copy()
            changed[:, masks[state] == 0] = 9999
            assert np.array_equal(visible(trial, masks[state]), visible(changed, masks[state]))
            st = np.array([state])
            assert np.array_equal(actor_input(trial, st, masks, oof[:1]),
                                  actor_input(changed, st, masks, oof[:1]))
    outer_used_during_training = False
    scaler = StandardScaler().fit(xtr)
    full, full_cost = train_classifier(scaler.transform(xtr).astype(np.float32), ytr, masks,
                                       class_cfg, seed + 500)
    policy_choices = []
    for cost_coefficient in policy_cfg.get("cost_grid", [policy_cfg["cost_per_feature"]]):
        choice_cfg = dict(policy_cfg)
        choice_cfg["cost_per_feature"] = float(cost_coefficient)
        candidate, candidate_cost = train_policy(scaler.transform(xtr).astype(np.float32), oof,
                                                  ytr, masks, choice_cfg, seed + 1000)
        policy_choices.append((candidate, candidate_cost, float(cost_coefficient)))
    target_k = float(policy_cfg.get("target_mean_k", 32))
    policy, policy_cost, selected_cost = min(
        policy_choices,
        key=lambda choice: (abs(choice[1]["oof_mean_k"] - target_k),
                            -choice[1]["oof_bacc"], abs(choice[2])),
    )
    policy_cfg["cost_per_feature"] = selected_cost
    policy.eval()
    full.eval()
    checkpoint_dir = ROOT / cfg["output"] / ("smoke" if smoke else "cases") / f"fold-{fold}-seed-{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": policy.state_dict(), "classifier": full.state_dict(),
                "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                "masks": masks, "probe": probe, "groups": groups,
                "selected_cost_per_feature": selected_cost}, checkpoint_dir / "frozen_models.pt")
    policy_cost = dict(policy_cost)
    policy_cost["selected_cost_per_feature"] = selected_cost
    policy_cost["cost_sweep"] = [dict(cost_per_feature=c,
                                     oof_mean_k=record["oof_mean_k"],
                                     oof_bacc=record["oof_bacc"],
                                     fit_seconds=record["fit_seconds"])
                                for _, record, c in policy_choices]
    policy_cost["total_sweep_fit_seconds"] = sum(record["fit_seconds"] for _, record, _ in policy_choices)
    policy_cost["total_sweep_updates"] = sum(record["updates"] for _, record, _ in policy_choices)
    gate, gate_cost = train_supervised_gate(scaler.transform(xtr).astype(np.float32), oof, ytr,
                                           masks, float(cfg["gate"]["cost_per_feature"]),
                                           int(policy_cfg["min_acquisitions"]))
    # Tune the confidence cutoff on OOF predictions to the requested K32 cost.
    thresholds = np.linspace(.5, .999, 101)
    scaled_train = scaler.transform(xtr).astype(np.float32)
    threshold = min(thresholds, key=lambda t: abs(
        8 + 8 * np.mean([int(s).bit_count() for s in sequential_gate(
            oof, scaled_train, masks, "confidence", threshold=t,
            min_acquisitions=int(policy_cfg["min_acquisitions"]))]) - 32))
    assert not outer_used_during_training
    # Freeze all learned objects and thresholds before reading outer values or labels.
    xv = raw[val][:, ids - 1]
    yv = (labels[val] == 1).astype(int)
    scaled_val = scaler.transform(xv).astype(np.float32)
    outer_probs = prediction_table(full, scaled_val, masks)
    methods = {}
    states_rl, k_rl, pred_rl, _, _, decisions = sample_episodes(policy, scaled_val, outer_probs, yv,
                                                                 masks, policy_cfg, np.random.default_rng(seed), False)
    budget_curve = []
    budget_predictions = {}
    for cap in range(int(policy_cfg["min_acquisitions"]), N_GROUPS + 1):
        cap_states, cap_k, cap_pred, _, _, _ = sample_episodes(
            policy, scaled_val, outer_probs, yv, masks, policy_cfg,
            np.random.default_rng(seed), False, max_groups=cap)
        budget_curve.append({"max_k": 8 + 8 * cap, **metric(yv, cap_pred, cap_k)})
        budget_predictions[cap] = (cap_states, cap_pred)
    assert np.array_equal(budget_predictions[N_GROUPS][0], states_rl)
    states = {"rl": states_rl, "fixed_k32": np.full(len(val), 7, dtype=int),
              "supervised_gate": sequential_gate(outer_probs, scaled_val, masks, "supervised", gate=gate,
                                                   min_acquisitions=int(policy_cfg["min_acquisitions"])),
              "confidence_gate": sequential_gate(outer_probs, scaled_val, masks, "confidence",
                                                   threshold=threshold,
                                                   min_acquisitions=int(policy_cfg["min_acquisitions"]))}
    rng = np.random.default_rng(seed + 2000)
    random_states = np.zeros(len(val), dtype=int)
    for i in range(len(val)):
        for g in rng.choice(N_GROUPS, size=3, replace=False):
            random_states[i] |= 1 << int(g)
    states["random_acquisition"] = random_states
    for method, state in states.items():
        k = 8 + 8 * np.asarray([int(s).bit_count() for s in state])
        pred = outer_probs[np.arange(len(val)), state].argmax(-1)
        methods[method] = metric(yv, pred, k)
    # The old SVC systems are separate architecture references.
    mi32 = np.concatenate((probe, *groups[:3]))
    old_run = ROOT / f"experiments/improvement_replay_ppo_v1/cases/base/fold-{fold}-seed-{seed}-replay_ppo/run.json"
    old_mask = base.read_json(old_run)["endpoints"]["frozen"]["selected_clean_indices_0based"]
    for name, cols in (("svc_mi32", mi32), ("svc_08b_k32", old_mask), ("svc_all65", np.arange(N_FEATURES))):
        pred = svc_ref(xtr, ytr, xv, np.asarray(cols, dtype=int))
        methods[name] = metric(yv, pred, np.full(len(val), len(cols)))
    paired = {name: methods["rl"]["balanced_accuracy"] - methods[name]["balanced_accuracy"]
              for name in methods if name != "rl"}
    rows = []
    for i, row in enumerate(val):
        item = {"source_train_row": int(row), "true_label": int(labels[row]),
                "rl_decisions": int(decisions[i])}
        for name, state in states.items():
            s = int(state[i])
            item[f"{name}_k"] = 8 + 8 * s.bit_count()
            item[f"{name}_state"] = s
            item[f"{name}_prediction"] = int(outer_probs[i, s].argmax() * 2 - 1)
        for cap, (cap_state, cap_pred) in budget_predictions.items():
            item[f"rl_cap_{8 + 8 * cap}_k"] = 8 + 8 * int(cap_state[i]).bit_count()
            item[f"rl_cap_{8 + 8 * cap}_prediction"] = int(cap_pred[i] * 2 - 1)
        rows.append(item)
    result = {"fold": fold, "seed": seed, "smoke": smoke, "methods": methods, "paired_bacc": paired,
              "mi_probe_clean_indices": probe.tolist(), "groups_clean_indices": [g.tolist() for g in groups],
              "mi_probe_original_ids": ids[probe].tolist(), "outer_train_rows": len(train),
              "outer_validation_rows": len(val), "oof_coverage": int(oof_count.sum()),
              "hidden_value_invariance": True, "outer_used_during_training": outer_used_during_training,
              "min_rl_decisions_outer": int(decisions.min()), "confidence_threshold": float(threshold), "budget_curve": budget_curve,
              "costs": {"oof_classifiers": costs, "full_classifier": full_cost,
                        "policy": policy_cost, "supervised_gate": gate_cost,
                        "classifier_fits": 3, "svc_fits": 3,
                        "wall_seconds": time.perf_counter() - started}}
    return result, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config()
    raw, labels = base.load_train(cfg)
    out = ROOT / cfg["output"]
    out.mkdir(parents=True, exist_ok=True)
    cases = [(0, int(cfg["seeds"][0]))] if args.smoke else [(f, s) for f in cfg["folds"] for s in cfg["seeds"]]
    if args.fold is not None:
        cases = [c for c in cases if c[0] == args.fold]
    if args.seed is not None:
        cases = [c for c in cases if c[1] == args.seed]
    for fold, seed in cases:
        print(f"Starting fold={fold} seed={seed} smoke={args.smoke}", flush=True)
        result, rows = case(raw, labels, cfg, fold, seed, args.smoke)
        dest = out / ("smoke" if args.smoke else "cases") / f"fold-{fold}-seed-{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / "result.json", result)
        with (dest / "samples.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Completed fold={fold} seed={seed}: RL BAcc={result['methods']['rl']['balanced_accuracy']:.4f}, "
              f"mean K={result['methods']['rl']['mean_k']:.2f}, wall={result['costs']['wall_seconds']:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
