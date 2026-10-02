"""CD-GRPO-FS: Synergy-Aware Domain-Guided GRPO with Niching Archive & 2-Swap.

Core algorithmic components:
1. Low-Rank Pairwise Synergy Matrix (U @ V.T) inside the autoregressive pointer network to explicitly
   capture higher-order nonlinear feature complementarity alongside collinearity suppression.
2. Hinge soft-constraint composite reward (enforcing redundancy <= 0.22 without suppressing peak Acc/AUC).
3. Diverse Niching Elite Archive (enforcing Jaccard <= 0.72 across stored elite basins) + Cosine Cyclic
   Temperature Restarts to escape local optima.
4. Parallel LOO-guided 1-Swap + Policy-Guided 2-Swap Joint Block Refinement + Cross-K Curriculum Seeds.
5. Full `--device auto/cpu/cuda` PyTorch abstraction + O(1) bitmask parallel evaluation cache.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .evaluators import CachedRadarEvaluator, EvalMetrics, resolve_device, subset_to_bitmask


@dataclass
class RLSearchResult:
    algorithm: str
    budget: int
    seed: int
    best_subset: list[int]
    best_metrics: EvalMetrics
    history: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    unique_evals: int = 0
    cache_hits: int = 0
    diverse_elites: list[list[int]] = field(default_factory=list)


class SynergyPointerPolicy(nn.Module):
    """Autoregressive collinearity- & synergy-aware pointer policy for feature subset construction."""

    def __init__(
        self,
        n_features: int,
        n_domains: int,
        domains: np.ndarray,
        prior_scores: np.ndarray,
        corr_matrix: np.ndarray,
        hidden_dim: int = 56,
        synergy_rank: int = 8,
        prior_init_scale: float = 1.4,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_domains = n_domains
        self.synergy_rank = synergy_rank

        dom_onehot = np.eye(n_domains, dtype=np.float32)[domains]
        mean_corr = corr_matrix.mean(axis=1, keepdims=True).astype(np.float32)
        static_x = np.concatenate(
            [prior_scores[:, None].astype(np.float32), dom_onehot, mean_corr], axis=1
        )
        self.register_buffer("static_x", torch.from_numpy(static_x))
        self.register_buffer("domains_t", torch.from_numpy(domains.astype(np.int64)))
        self.register_buffer("corr_t", torch.from_numpy(corr_matrix.astype(np.float32)))
        self.register_buffer("eye_n", torch.eye(n_features, dtype=torch.float32))

        p_norm = (prior_scores - prior_scores.mean()) / (prior_scores.std() + 1e-6)
        self.base_logits = nn.Parameter(torch.from_numpy((p_norm * prior_init_scale).astype(np.float32)))

        # Low-rank symmetric pairwise synergy embeddings: learns positive nonlinear interactions.
        self.syn_u = nn.Parameter(torch.randn(n_features, synergy_rank) * 0.08)
        self.syn_v = nn.Parameter(torch.randn(n_features, synergy_rank) * 0.08)
        self.synergy_scale = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

        self.corr_penalty_weight = nn.Parameter(torch.tensor(1.55, dtype=torch.float32))
        self.domain_sat_weight = nn.Parameter(torch.tensor(0.38, dtype=torch.float32))

        in_dim = static_x.shape[1] + 5  # [max_corr, mean_corr, dom_ratio, synergy, progress]
        self.context_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.context_net[-1].weight, std=0.05)
        nn.init.zeros_(self.context_net[-1].bias)

    def synergy_matrix(self) -> torch.Tensor:
        raw = (self.syn_u @ self.syn_v.t() + self.syn_v @ self.syn_u.t()) / math.sqrt(self.synergy_rank)
        return raw * (1.0 - self.eye_n)

    def step_logits(
        self,
        selected_mask: torch.Tensor,
        step_idx: int,
        budget: int,
    ) -> torch.Tensor:
        B, N = selected_mask.shape
        device = selected_mask.device

        if step_idx == 0:
            max_corr = torch.zeros((B, N), device=device, dtype=torch.float32)
            mean_corr = torch.zeros((B, N), device=device, dtype=torch.float32)
            dom_ratio = torch.zeros((B, N), device=device, dtype=torch.float32)
            syn_score = torch.zeros((B, N), device=device, dtype=torch.float32)
        else:
            sel_f = selected_mask.float()
            mean_corr = (sel_f @ self.corr_t) / float(step_idx)
            expanded_corr = self.corr_t.unsqueeze(0).expand(B, N, N)
            masked_corr = expanded_corr.masked_fill(~selected_mask.unsqueeze(1), 0.0)
            max_corr = masked_corr.max(dim=-1).values

            dom_onehot = F.one_hot(self.domains_t, num_classes=self.n_domains).float()
            dom_counts = sel_f @ dom_onehot
            dom_ratio = (dom_counts[:, self.domains_t]) / float(max(1, budget))

            # Higher-order learned pairwise synergy to currently selected subset S_t
            syn_mat = self.synergy_matrix()
            syn_score = (sel_f @ syn_mat) / float(step_idx)

        progress = torch.full((B, N), float(step_idx) / float(max(1, budget)), device=device)
        static_exp = self.static_x.unsqueeze(0).expand(B, N, -1)
        dyn_feat = torch.stack([max_corr, mean_corr, dom_ratio, syn_score, progress], dim=-1)
        inp = torch.cat([static_exp, dyn_feat], dim=-1)

        ctx_delta = self.context_net(inp).squeeze(-1)
        logits = (
            self.base_logits.unsqueeze(0)
            + ctx_delta
            + self.synergy_scale * syn_score
            - F.softplus(self.corr_penalty_weight) * max_corr
            - F.softplus(self.domain_sat_weight) * dom_ratio
        )
        logits = logits.masked_fill(selected_mask, -1e9)
        return logits

    def sample_group(
        self,
        group_size: int,
        budget: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.base_logits.device
        selected_mask = torch.zeros((group_size, self.n_features), dtype=torch.bool, device=device)
        actions = torch.zeros((group_size, budget), dtype=torch.long, device=device)
        sum_logp = torch.zeros(group_size, dtype=torch.float32, device=device)
        sum_ent = torch.zeros(group_size, dtype=torch.float32, device=device)

        for t in range(budget):
            logits = self.step_logits(selected_mask, t, budget) / max(0.15, temperature)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            act = torch.distributions.Categorical(probs=probs).sample()
            actions[:, t] = act
            sum_logp = sum_logp + log_probs.gather(1, act.unsqueeze(1)).squeeze(1)
            sum_ent = sum_ent - (probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
            selected_mask = selected_mask.scatter(1, act.unsqueeze(1), True)

        return actions, sum_logp, sum_ent

    def evaluate_trajectories(
        self,
        actions: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, budget = actions.shape
        device = actions.device
        selected_mask = torch.zeros((B, self.n_features), dtype=torch.bool, device=device)
        sum_logp = torch.zeros(B, dtype=torch.float32, device=device)
        sum_ent = torch.zeros(B, dtype=torch.float32, device=device)

        for t in range(budget):
            logits = self.step_logits(selected_mask, t, budget) / max(0.15, temperature)
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            act = actions[:, t]
            sum_logp = sum_logp + log_probs.gather(1, act.unsqueeze(1)).squeeze(1)
            sum_ent = sum_ent - (probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
            selected_mask = selected_mask.scatter(1, act.unsqueeze(1), True)

        return sum_logp, sum_ent


def _jaccard(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / float(max(1, len(sa | sb)))


def run_cd_grpo_fs(
    evaluator: CachedRadarEvaluator,
    budget: int,
    *,
    iterations: int = 44,
    group_size: int = 24,
    lr: float = 0.038,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.014,
    sil_coef: float = 0.20,
    elite_size: int = 10,
    local_swap_interval: int = 6,
    local_swap_candidates: int = 22,
    seed_subsets: Sequence[Sequence[int]] | None = None,
    seed: int = 42,
    device: str = "auto",
) -> RLSearchResult:
    """Run Synergy-enhanced CD-GRPO-FS with diverse niching archive & 2-Swap refinement."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = resolve_device(device)

    start_misses = evaluator.cache_misses
    start_hits = evaluator.cache_hits

    policy = SynergyPointerPolicy(
        n_features=evaluator.n_features,
        n_domains=evaluator.n_domains,
        domains=evaluator.domains,
        prior_scores=evaluator.prior_scores,
        corr_matrix=evaluator.corr_matrix,
        hidden_dim=56,
        synergy_rank=8,
        prior_init_scale=1.4,
    ).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    # Global Elite Archive: bitmask -> (reward, sorted_subset, EvalMetrics)
    elite_archive: dict[int, tuple[float, list[int], EvalMetrics]] = {}

    def register_elite(subset_order: Sequence[int], metrics: EvalMetrics) -> None:
        sub = sorted(set(int(x) for x in subset_order))
        if len(sub) != budget:
            return
        mask = subset_to_bitmask(sub)
        if mask not in elite_archive or metrics.reward > elite_archive[mask][0]:
            elite_archive[mask] = (metrics.reward, sub, metrics)
            if len(elite_archive) > elite_size * 3:
                sorted_keys = sorted(elite_archive.keys(), key=lambda m: elite_archive[m][0], reverse=True)
                for k in sorted_keys[elite_size * 2 :]:
                    del elite_archive[k]

    def get_diverse_elites(max_count: int = 5, max_jaccard: float = 0.72) -> list[tuple[float, list[int], EvalMetrics]]:
        ordered = sorted(elite_archive.values(), key=lambda x: x[0], reverse=True)
        chosen: list[tuple[float, list[int], EvalMetrics]] = []
        for item in ordered:
            if all(_jaccard(item[1], c[1]) <= max_jaccard for c in chosen):
                chosen.append(item)
                if len(chosen) >= max_count:
                    break
        if not chosen and ordered:
            chosen.append(ordered[0])
        return chosen

    def get_best_elite() -> tuple[list[int], EvalMetrics]:
        best_mask = max(elite_archive.keys(), key=lambda m: elite_archive[m][0])
        _, sub, met = elite_archive[best_mask]
        return sub, met

    # Optional Cross-K Curriculum Seeding (evaluate & inject curriculum warm-start subsets)
    if seed_subsets:
        valid_seeds = [sorted(set(int(x) for x in s)) for s in seed_subsets if len(set(s)) == budget]
        if valid_seeds:
            seed_mets = evaluator.evaluate_batch(valid_seeds)
            for s, m in zip(valid_seeds, seed_mets):
                register_elite(s, m)

    def _policy_candidate_ranking(kept: list[int], remaining: list[int]) -> list[int]:
        with torch.no_grad():
            aff = policy.base_logits.detach().cpu().numpy()
            syn_mat = policy.synergy_matrix().detach().cpu().numpy()
        scores = []
        for f in remaining:
            max_r = float(evaluator.corr_matrix[f, kept].max()) if kept else 0.0
            syn = float(syn_mat[f, kept].mean()) if kept else 0.0
            sc = float(aff[f]) + 0.7 * syn - 0.85 * max_r + 0.35 * float(evaluator.prior_scores[f])
            scores.append((sc, f))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scores]

    def policy_guided_1swap(base_subset: list[int], max_rounds: int = 3, top_add: int = 24) -> tuple[list[int], EvalMetrics]:
        """Parallel LOO + Policy-Synergy 1-Swap refinement."""
        cur = list(base_subset)
        cur_met = evaluator.evaluate_subset(cur)
        for _ in range(max_rounds):
            wo_list = [[x for idx_p, x in enumerate(cur) if idx_p != pos] for pos in range(len(cur))]
            wo_mets = evaluator.evaluate_batch(wo_list)
            loo_drops = sorted([(cur_met.reward - wo_mets[pos].reward, pos) for pos in range(len(cur))], key=lambda x: x[0])

            cur_set = set(cur)
            remaining = [f for f in range(evaluator.n_features) if f not in cur_set]
            trials: list[list[int]] = []
            # Check weakest 4 positions (or all positions when K <= 8)
            n_drop = len(cur) if len(cur) <= 8 else min(5, len(cur))
            for _, drop_pos in loo_drops[:n_drop]:
                kept = [x for idx_p, x in enumerate(cur) if idx_p != drop_pos]
                ranked_add = _policy_candidate_ranking(kept, remaining)
                for add_f in ranked_add[:top_add]:
                    t = list(cur)
                    t[drop_pos] = add_f
                    trials.append(t)
            if not trials:
                break
            tmets = evaluator.evaluate_batch(trials)
            bi = int(np.argmax([m.reward for m in tmets]))
            if tmets[bi].reward > cur_met.reward + 1e-6:
                cur = sorted(trials[bi])
                cur_met = tmets[bi]
                register_elite(cur, cur_met)
            else:
                break
        return cur, cur_met

    def policy_guided_2swap(base_subset: list[int], top_pool: int = 16) -> tuple[list[int], EvalMetrics]:
        """Policy-Guided 2-Feature Joint Block Swap to escape 1-Swap saddle points."""
        cur = list(base_subset)
        cur_met = evaluator.evaluate_subset(cur)
        if len(cur) < 3:
            return cur, cur_met

        wo_list = [[x for idx_p, x in enumerate(cur) if idx_p != pos] for pos in range(len(cur))]
        wo_mets = evaluator.evaluate_batch(wo_list)
        loo_drops = sorted([(cur_met.reward - wo_mets[pos].reward, pos) for pos in range(len(cur))], key=lambda x: x[0])

        # Drop the 2 weakest features simultaneously and test top policy-synergy pairs
        weak_positions = [pos for _, pos in loo_drops[: min(3, len(cur))]]
        cur_set = set(cur)
        remaining = [f for f in range(evaluator.n_features) if f not in cur_set]

        trials: list[list[int]] = []
        drop_pairs = [(weak_positions[0], weak_positions[1])]
        if len(weak_positions) >= 3:
            drop_pairs.append((weak_positions[0], weak_positions[2]))

        for p1, p2 in drop_pairs:
            kept = [x for idx_p, x in enumerate(cur) if idx_p not in (p1, p2)]
            ranked = _policy_candidate_ranking(kept, remaining)[:top_pool]
            for i in range(len(ranked)):
                for j in range(i + 1, len(ranked)):
                    a1, a2 = ranked[i], ranked[j]
                    # Avoid redundant twin additions
                    if evaluator.corr_matrix[a1, a2] > 0.78:
                        continue
                    trials.append(sorted(kept + [a1, a2]))

        if trials:
            # Cap batch size cleanly for fast CPU execution
            if len(trials) > 180:
                trials = trials[:180]
            tmets = evaluator.evaluate_batch(trials)
            bi = int(np.argmax([m.reward for m in tmets]))
            if tmets[bi].reward > cur_met.reward + 1e-6:
                cur = sorted(trials[bi])
                cur_met = tmets[bi]
                register_elite(cur, cur_met)
                # Follow up with quick 1-swap polish in the newly discovered basin.
                cur, cur_met = policy_guided_1swap(cur, max_rounds=2, top_add=24)
        return cur, cur_met

    history: list[dict] = []
    half_it = max(1, iterations // 2)

    for it in range(1, iterations + 1):
        # Two-cycle cosine temperature restart: explores fresh basins in cycle 2.
        if it <= half_it:
            c_frac = (it - 1) / max(1, half_it - 1)
            temp = 0.48 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * c_frac))
        else:
            c_frac = (it - half_it - 1) / max(1, iterations - half_it - 1)
            temp = 0.42 + 0.72 * 0.5 * (1.0 + math.cos(math.pi * c_frac))

        # 1. Sample G trajectories without replacement
        with torch.no_grad():
            actions, old_logp, _ = policy.sample_group(group_size, budget, temperature=temp)

        actions_np = actions.cpu().numpy()
        batch_subsets = [[int(x) for x in actions_np[g].tolist()] for g in range(group_size)]
        batch_mets = evaluator.evaluate_batch(batch_subsets)

        rewards = np.array([m.reward for m in batch_mets], dtype=np.float32)
        baccs = np.array([m.balanced_accuracy for m in batch_mets], dtype=np.float32)
        for sub_order, met in zip(batch_subsets, batch_mets):
            register_elite(sub_order, met)

        # 2. Critic-Free GRPO Group Relative Advantage
        r_mean = float(rewards.mean())
        r_std = float(rewards.std())
        adv_t = torch.from_numpy((rewards - r_mean) / (r_std + 1e-5)).to(dev)

        # Sample diverse niches from Pareto Elite Archive for Self-Imitation Learning
        diverse_elites = get_diverse_elites(max_count=4, max_jaccard=0.75)
        elite_actions_list = []
        for _, esub, _ in diverse_elites:
            perm = list(esub)
            rng.shuffle(perm)
            elite_actions_list.append(perm)
        elite_actions_t = torch.tensor(elite_actions_list, dtype=torch.long, device=dev)

        # 3. GRPO Clipped Update + Diverse Elite SIL + Entropy Regularization
        for _ in range(ppo_epochs):
            new_logp, ent = policy.evaluate_trajectories(actions, temperature=temp)
            ratio = torch.exp((new_logp - old_logp).clamp(-6.0, 6.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            grpo_loss = -torch.min(surr1, surr2).mean()

            elite_logp, _ = policy.evaluate_trajectories(elite_actions_t, temperature=1.0)
            sil_loss = -(elite_logp / float(budget)).mean()

            ent_bonus = (ent / float(budget)).mean()
            loss = grpo_loss + sil_coef * sil_loss - entropy_coef * ent_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=2.0)
            optimizer.step()

        # 4. Periodic 1-Swap Refinement & Mid/Final 2-Swap Basin-Jumping
        if it % local_swap_interval == 0:
            cur_best_sub, _ = get_best_elite()
            policy_guided_1swap(cur_best_sub, max_rounds=2, top_add=local_swap_candidates)
        if it == half_it:
            # Mid-training 2-swap jump on top diverse elites
            for _, esub, _ in get_diverse_elites(max_count=2, max_jaccard=0.72):
                policy_guided_2swap(esub, top_pool=14)
        elif it == iterations:
            # Final deep polish: 1-Swap + 2-Swap across top-3 diverse elite basins.
            for _, esub, _ in get_diverse_elites(max_count=3, max_jaccard=0.72):
                sub_p, _ = policy_guided_1swap(esub, max_rounds=4, top_add=32)
                policy_guided_2swap(sub_p, top_pool=16)

        best_sub, best_met = get_best_elite()
        history.append(
            {
                "iteration": it,
                "group_mean_reward": r_mean,
                "group_max_reward": float(rewards.max()),
                "group_mean_bacc": float(baccs.mean()),
                "elite_reward": best_met.reward,
                "elite_bacc": best_met.balanced_accuracy,
                "elite_acc": best_met.accuracy,
                "elite_auc": best_met.roc_auc,
                "elite_redundancy": best_met.redundancy,
                "elite_domains": best_met.domain_coverage,
                "unique_evals": evaluator.cache_misses - start_misses,
            }
        )

    best_sub, best_met = get_best_elite()
    top_div = [item[1] for item in get_diverse_elites(max_count=5, max_jaccard=0.75)]
    return RLSearchResult(
        algorithm="CD-GRPO-FS",
        budget=budget,
        seed=seed,
        best_subset=sorted(best_sub),
        best_metrics=best_met,
        history=history,
        elapsed_seconds=time.time() - t0,
        unique_evals=evaluator.cache_misses - start_misses,
        cache_hits=evaluator.cache_hits - start_hits,
        diverse_elites=top_div,
    )
