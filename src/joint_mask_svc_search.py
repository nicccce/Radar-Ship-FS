"""Equal-fit discrete mask and SVC joint search for 09B route E."""

from __future__ import annotations

import itertools
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

import run_block_rewrite as base
import run_joint_mask_svc as core

ARMS = ("rl", "random", "greedy")
OPS = ("ADD", "DELETE", "SWAP", "STOP")
STARTS = ("mi32", "old_08b_k32", "all65")


def gamma_value(index, k):
    return (0.5 / k, 1.0 / k, 2.0 / k, core.BASE_G)[index]


def legal_ops(mask, minimum, maximum):
    k = len(mask)
    return (k < maximum, k > minimum, k > 0 and k < 65, True)


def move(mask, action, minimum, maximum):
    op, remove, add, cd, gd = action
    selected = set(mask)
    if not legal_ops(mask, minimum, maximum)[OPS.index(op)]:
        raise ValueError("illegal operation")
    if op in ("DELETE", "SWAP"):
        selected.remove(remove)
    if op in ("ADD", "SWAP"):
        if add in selected or add in mask:
            raise ValueError("illegal add")
        selected.add(add)
    result = tuple(sorted(selected))
    return result, cd, gd


def context(mask, ci, gi, score, best, mi):
    bits = torch.zeros(65)
    bits[list(mask)] = 1
    return torch.cat([bits, mi, torch.tensor([len(mask) / 65, ci / 3, gi / 3, score, best])])


class JointPolicy(nn.Module):
    def __init__(self, mi, hidden):
        super().__init__()
        self.register_buffer("mi", torch.as_tensor(mi, dtype=torch.float32))
        self.body = nn.Sequential(nn.Linear(135, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.op = nn.Linear(hidden, 4)
        self.remove = nn.Linear(hidden, 65)
        self.add = nn.Linear(hidden, 65)
        self.c_step = nn.Linear(hidden, 3)
        self.g_step = nn.Linear(hidden, 3)
        self.value = nn.Linear(hidden, 1)

    def sample(self, mask, ci, gi, score, best, minimum, maximum):
        h = self.body(context(mask, ci, gi, score, best, self.mi))
        selected = torch.zeros(65, dtype=torch.bool)
        selected[list(mask)] = True
        op_dist = Categorical(
            logits=self.op(h).masked_fill(~torch.tensor(legal_ops(mask, minimum, maximum)), -1e9)
        )
        oi = op_dist.sample()
        op = OPS[int(oi)]
        logp = op_dist.log_prob(oi)
        entropy = op_dist.entropy()
        remove = add = None
        if op in ("DELETE", "SWAP"):
            dist = Categorical(logits=self.remove(h).masked_fill(~selected, -1e9))
            sample = dist.sample()
            remove = int(sample)
            logp = logp + dist.log_prob(sample)
            entropy = entropy + dist.entropy()
        if op in ("ADD", "SWAP"):
            dist = Categorical(logits=self.add(h).masked_fill(selected, -1e9))
            sample = dist.sample()
            add = int(sample)
            logp = logp + dist.log_prob(sample)
            entropy = entropy + dist.entropy()
        for head, index in ((self.c_step, ci), (self.g_step, gi)):
            allowed = torch.tensor([index > 0, True, index < 3])
            dist = Categorical(logits=head(h).masked_fill(~allowed, -1e9))
            sample = dist.sample()
            if head is self.c_step:
                cd = int(sample) - 1
            else:
                gd = int(sample) - 1
            logp = logp + dist.log_prob(sample)
            entropy = entropy + dist.entropy()
        return (op, remove, add, cd, gd), logp, entropy, self.value(h).squeeze()


def random_action(mask, ci, gi, rng, minimum, maximum):
    op = str(rng.choice([a for a, ok in zip(OPS, legal_ops(mask, minimum, maximum)) if ok]))
    inside = np.asarray(mask)
    outside = np.setdiff1d(np.arange(65), inside, assume_unique=True)
    remove = int(rng.choice(inside)) if op in ("DELETE", "SWAP") else None
    add = int(rng.choice(outside)) if op in ("ADD", "SWAP") else None
    cd = int(rng.choice([-1, 0, 1] if 0 < ci < 3 else ([0, 1] if ci == 0 else [-1, 0])))
    gd = int(rng.choice([-1, 0, 1] if 0 < gi < 3 else ([0, 1] if gi == 0 else [-1, 0])))
    return op, remove, add, cd, gd


def greedy_actions(mask, ci, gi, mi_rank, minimum, maximum):
    selected = set(mask)
    inside = sorted(mask, key=lambda i: (mi_rank[i], i))
    outside = sorted(set(range(65)) - selected, key=lambda i: (-mi_rank[i], i))
    actions = []
    for step in (-1, 1):
        if 0 <= ci + step <= 3:
            actions.append(("STOP", None, None, step, 0))
        if 0 <= gi + step <= 3:
            actions.append(("STOP", None, None, 0, step))
    if len(mask) < maximum:
        actions.extend(("ADD", None, add, 0, 0) for add in outside[:8])
    if len(mask) > minimum:
        actions.extend(("DELETE", remove, None, 0, 0) for remove in inside[:8])
    if outside:
        actions.extend(
            ("SWAP", remove, add, 0, 0) for remove, add in itertools.product(inside[:4], outside[:4])
        )
    return actions


def tuple_point(mask, ci, gi, config):
    return mask, float(config["scorer"]["C_grid"][ci]), float(gamma_value(gi, len(mask)))


def run_arm(arm, masks, raw, labels, data, config, seed, case_dir, smoke):
    target = int(
        config["joint"]["smoke_requests_per_arm"] if smoke else config["joint"]["unique_requests_per_arm"]
    )
    if target % 3:
        raise ValueError("budget must divide evenly across three starts")
    each = target // 3
    minimum, maximum = int(config["joint"]["min_k"]), int(config["joint"]["max_k"])
    scorer = core.ParametricSVCScorer(raw, labels, data)
    mi = np.asarray(data.graph.mutual_information, dtype=float)
    mi_scaled = (mi - mi.mean()) / (mi.std() + 1e-8)
    torch.manual_seed(seed + 1000 * data.fold)
    policy = JointPolicy(mi_scaled, int(config["joint"]["hidden_dim"])) if arm == "rl" else None
    optimizer = (
        torch.optim.Adam(policy.parameters(), lr=float(config["joint"]["learning_rate"])) if policy else None
    )
    rng = np.random.default_rng(np.random.SeedSequence([seed, data.fold, ARMS.index(arm), 20260923]))
    candidates = []
    per_start = []
    started = time.perf_counter()
    for name in STARTS:
        mask = masks[name]
        ci, gi = 1, 3  # old C=1, gamma=1/65, exactly
        initial = scorer.score(mask, core.BASE_C, core.BASE_G)
        current = initial["objective"]
        best = current
        archive = [core.point(mask, core.BASE_C, core.BASE_G, initial, data) | {"start": name}]
        seen = {scorer.key(mask, core.BASE_C, core.BASE_G)}
        attempts = duplicates = 0
        pending = []
        greedy_cycles = 0
        while len(archive) - 1 < each:
            attempts += 1
            if attempts > each * 500:
                raise RuntimeError("search exhausted proposals")
            if arm == "greedy":
                if not pending:
                    pending = (
                        greedy_actions(mask, ci, gi, mi, minimum, maximum)
                        if greedy_cycles == 0
                        else [random_action(mask, ci, gi, rng, minimum, maximum) for _ in range(32)]
                    )
                    greedy_cycles += 1
                action = pending.pop(0)
                logp = entropy = value = None
            elif arm == "random":
                action = random_action(mask, ci, gi, rng, minimum, maximum)
                logp = entropy = value = None
            else:
                action, logp, entropy, value = policy.sample(mask, ci, gi, current, best, minimum, maximum)
            newmask, cd, gd = move(mask, action, minimum, maximum)
            newci, newgi = ci + cd, gi + gd
            subset, C, gamma = tuple_point(newmask, newci, newgi, config)
            key = scorer.key(subset, C, gamma)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            result = scorer.score(subset, C, gamma)
            score = result["objective"]
            row = core.point(subset, C, gamma, result, data) | {
                "start": name,
                "action": action,
                "parent_inner_bacc": current,
            }
            archive.append(row)
            candidates.append(row)
            if arm == "rl":
                # Online actor-critic update: reward is a held-out inner-CV improvement.
                reward = float(np.clip(100 * (score - current), -2, 2))
                advantage = torch.tensor(reward) - value
                loss = -logp * advantage.detach() + 0.5 * advantage.square() - 0.001 * entropy
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 5)
                optimizer.step()
                if score >= current:
                    mask, ci, gi, current = newmask, newci, newgi, score
            elif arm == "random":
                mask, ci, gi, current = newmask, newci, newgi, score
            else:
                # Coordinate greedy advances only to a better scored neighbor.
                if score > current:
                    mask, ci, gi, current = newmask, newci, newgi, score
                    pending = []
                    greedy_cycles = 0
            best = max(best, score)
        per_start.append(
            dict(
                start=name,
                endpoint=core.winner(archive),
                unique_requests=each,
                attempts=attempts,
                duplicates=duplicates,
            )
        )
    assert scorer.fits == 3 * (target + 3)
    end = core.winner([r["endpoint"] for r in per_start])
    result = dict(
        arm=arm,
        endpoint=end,
        per_start=per_start,
        costs=scorer.costs(),
        unique_search_requests=target,
        physical_search_fits=3 * target,
        common_start_fits=9,
        wall_seconds=time.perf_counter() - started,
    )
    base.write_jsonl(case_dir / f"{arm}-candidates.jsonl", candidates)
    return result


def run_case(raw, labels, data, config, fold, seed, root, smoke=False):
    grid_case = base.read_json(root / "cases" / f"fold-{fold}-seed-{seed}" / "case.json")
    masks, _ = core.frozen_masks(data, fold, seed)
    case_dir = root / ("joint_smoke" if smoke else "joint_cases") / f"fold-{fold}-seed-{seed}"
    case_dir.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm in ARMS:
        print(f"joint {arm}: fold={fold} seed={seed}", flush=True)
        arms[arm] = run_arm(arm, masks, raw, labels, data, config, seed, case_dir, smoke)
    # Every endpoint is frozen using only inner-CV scores before any outer fit.
    for arm in ARMS:
        p = arms[arm]["endpoint"]
        arms[arm]["outer"] = base.endpoint_metrics(
            raw, labels, data, p["selected_clean_indices_0based"], C=p["C"], gamma=p["gamma"]
        )
    simple = max(arms["random"]["outer"]["balanced_accuracy"], arms["greedy"]["outer"]["balanced_accuracy"])
    arms["rl"]["minus_best_simple_pp"] = 100 * (arms["rl"]["outer"]["balanced_accuracy"] - simple)
    case = dict(
        fold=fold,
        seed=seed,
        arms=arms,
        grid_selected=grid_case["selected"],
        outer_calls_during_search=0,
        source_test_open_count=0,
        total_search_fits=sum(a["physical_search_fits"] for a in arms.values()),
        total_start_fits=sum(a["common_start_fits"] for a in arms.values()),
        outer_fits=3,
    )
    base.write_json(case_dir / "case.json", case)
    return case


def report(root, config):
    cases = [
        base.read_json(root / "joint_cases" / f"fold-{fold}-seed-{seed}" / "case.json")
        for fold in config["experiment"]["outer_folds"]
        for seed in config["experiment"]["seeds"]
    ]
    rows = []
    for case in cases:
        simple = max(case["arms"][a]["outer"]["balanced_accuracy"] for a in ("random", "greedy"))
        grid_system = core.winner(list(case["grid_selected"].values()))
        for arm in ARMS:
            a = case["arms"][arm]
            p = a["endpoint"]
            rows.append(
                dict(
                    fold=case["fold"],
                    seed=case["seed"],
                    arm=arm,
                    start=p["start"],
                    mask=p["selected_clean_indices_0based"],
                    K=p["K"],
                    C=p["C"],
                    gamma=p["gamma"],
                    inner_bacc=p["inner_bacc"],
                    inner_accuracy=p["inner_accuracy"],
                    outer_bacc=a["outer"]["balanced_accuracy"],
                    outer_accuracy=a["outer"]["accuracy"],
                    outer_recall_negative=a["outer"]["recall_negative"],
                    outer_recall_positive=a["outer"]["recall_positive"],
                    candidate_requests=a["unique_search_requests"],
                    physical_search_fits=a["physical_search_fits"],
                    total_physical_fits=a["costs"]["physical_svc_fits"],
                    minus_best_simple_pp=100 * (a["outer"]["balanced_accuracy"] - simple),
                    minus_grid_system_pp=100
                    * (a["outer"]["balanced_accuracy"] - grid_system["outer"]["balanced_accuracy"]),
                )
            )
    base.write_csv(root / "joint_endpoints.csv", rows)
    summary = dict(
        cases=len(cases),
        arm_means={
            arm: {
                "outer_bacc": float(np.mean([r["outer_bacc"] for r in rows if r["arm"] == arm])),
                "outer_accuracy": float(np.mean([r["outer_accuracy"] for r in rows if r["arm"] == arm])),
            }
            for arm in ARMS
        },
        rl_minus_best_simple_pp=float(np.mean([r["minus_best_simple_pp"] for r in rows if r["arm"] == "rl"])),
        rl_minus_grid_system_pp=float(np.mean([r["minus_grid_system_pp"] for r in rows if r["arm"] == "rl"])),
        by_fold=[
            dict(
                fold=f,
                rl_minus_best_simple_pp=float(
                    np.mean([r["minus_best_simple_pp"] for r in rows if r["fold"] == f and r["arm"] == "rl"])
                ),
            )
            for f in config["experiment"]["outer_folds"]
        ],
        total_search_fits=sum(c["total_search_fits"] for c in cases),
        total_start_fits=sum(c["total_start_fits"] for c in cases),
        total_outer_fits=sum(c["outer_fits"] for c in cases),
    )
    base.write_json(root / "joint_summary.json", summary)
    return summary
