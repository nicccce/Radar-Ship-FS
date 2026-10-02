"""HD-MARL-FS: Attention-Communicating Hierarchical Domain MARL with Counterfactual Owen Credit.

Core algorithmic components:
1. Cross-Domain Attention Communication: Each physical-domain agent
   observes the already-selected global context from peer domain agents (cross-domain collinearity +
   learned low-rank cross-domain synergy projection) instead of selecting blindly in isolation.
2. Exact Leave-One-Domain-Out (LODO / Owen) Counterfactual Credit Assignment for each active domain agent.
3. Diverse Niching Elite Archive + Self-Imitation Learning + Cooperative Cross-Domain Swap Refinement
  .
4. Full `--device auto/cpu/cuda` PyTorch support + parallel bitmask caching.
"""
from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cd_grpo_fs import RLSearchResult, _jaccard
from .evaluators import CachedRadarEvaluator, EvalMetrics, resolve_device, subset_to_bitmask


class AttentionDomainAgent(nn.Module):
    """Physical-domain policy agent with cross-domain message passing & collinearity awareness."""

    def __init__(
        self,
        domain_feature_indices: Sequence[int],
        prior_scores: np.ndarray,
        full_corr_matrix: np.ndarray,
        n_total_features: int,
        comm_dim: int = 8,
    ) -> None:
        super().__init__()
        self.feature_indices = list(domain_feature_indices)
        self.n_local = len(self.feature_indices)
        p = prior_scores[self.feature_indices]
        p_norm = (p - p.mean()) / (p.std() + 1e-6) if self.n_local > 1 else np.zeros_like(p)
        self.logits = nn.Parameter(torch.from_numpy((p_norm * 1.35).astype(np.float32)))
        self.corr_penalty = nn.Parameter(torch.tensor(1.35, dtype=torch.float32))
        self.comm_scale = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))

        # Local query embeddings for cross-domain attention communication
        self.local_q = nn.Parameter(torch.randn(self.n_local, comm_dim) * 0.08)
        # Rows = local features, Cols = all N global features
        self.register_buffer(
            "corr_to_global",
            torch.from_numpy(full_corr_matrix[self.feature_indices, :].astype(np.float32)),
        )

    def _step_adj_logits(
        self,
        global_selected: list[int],
        shared_global_k: torch.Tensor,  # [N, comm_dim]
        mask: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        device = self.logits.device
        if not global_selected:
            pen = torch.zeros(self.n_local, device=device)
            comm_bonus = torch.zeros(self.n_local, device=device)
        else:
            sel_t = torch.tensor(global_selected, dtype=torch.long, device=device)
            pen = self.corr_to_global[:, sel_t].max(dim=1).values * F.softplus(self.corr_penalty)
            # Cross-domain attention message from peer agents' selected features
            peer_ctx = shared_global_k[sel_t].mean(dim=0)  # [comm_dim]
            comm_bonus = (self.local_q @ peer_ctx) / math.sqrt(shared_global_k.shape[1])
            comm_bonus = self.comm_scale * comm_bonus

        adj = (self.logits + comm_bonus - pen) / max(0.2, temperature)
        return adj.masked_fill(mask, -1e9)

    def sample_local(
        self,
        k_m: int,
        global_selected_so_far: list[int],
        shared_global_k: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[list[int], torch.Tensor]:
        if k_m <= 0 or self.n_local == 0:
            return [], torch.zeros((), device=self.logits.device)
        k_m = min(k_m, self.n_local)
        mask = torch.zeros(self.n_local, dtype=torch.bool, device=self.logits.device)
        chosen: list[int] = []
        running_global = list(global_selected_so_far)
        logp_sum = torch.zeros((), device=self.logits.device)

        for _ in range(k_m):
            adj = self._step_adj_logits(running_global, shared_global_k, mask, temperature)
            lp = F.log_softmax(adj, dim=-1)
            act = int(torch.distributions.Categorical(probs=lp.exp()).sample().item())
            chosen.append(act)
            running_global.append(self.feature_indices[act])
            logp_sum = logp_sum + lp[act]
            mask = mask.clone()
            mask[act] = True

        return chosen, logp_sum

    def log_prob_local(
        self,
        local_indices: Sequence[int],
        global_selected_before: list[int],
        shared_global_k: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        if not local_indices:
            return torch.zeros((), device=self.logits.device)
        mask = torch.zeros(self.n_local, dtype=torch.bool, device=self.logits.device)
        running_global = list(global_selected_before)
        logp_sum = torch.zeros((), device=self.logits.device)
        for act in local_indices:
            adj = self._step_adj_logits(running_global, shared_global_k, mask, temperature)
            lp = F.log_softmax(adj, dim=-1)
            logp_sum = logp_sum + lp[int(act)]
            running_global.append(self.feature_indices[int(act)])
            mask = mask.clone()
            mask[int(act)] = True
        return logp_sum


class DomainCoordinatorAgent(nn.Module):
    """High-level coordinator allocating total budget K across radar physical domains."""

    def __init__(self, domain_capacities: Sequence[int], domain_priors: Sequence[float]) -> None:
        super().__init__()
        self.capacities = [int(c) for c in domain_capacities]
        self.n_domains = len(self.capacities)
        p = np.asarray(domain_priors, dtype=np.float32)
        p_norm = (p - p.mean()) / (p.std() + 1e-6)
        self.domain_logits = nn.Parameter(torch.from_numpy((p_norm * 0.85).astype(np.float32)))
        self.saturation_decay = nn.Parameter(torch.tensor(0.50, dtype=torch.float32))

    def sample_allocation(self, budget: int, temperature: float = 1.0) -> tuple[list[int], torch.Tensor]:
        counts = [0] * self.n_domains
        logp_sum = torch.zeros((), device=self.domain_logits.device)
        for _ in range(budget):
            counts_t = torch.tensor(counts, dtype=torch.float32, device=self.domain_logits.device)
            cap_t = torch.tensor(self.capacities, dtype=torch.float32, device=self.domain_logits.device)
            full_mask = counts_t >= cap_t
            adj = (self.domain_logits - F.softplus(self.saturation_decay) * counts_t) / max(0.25, temperature)
            adj = adj.masked_fill(full_mask, -1e9)
            lp = F.log_softmax(adj, dim=-1)
            d = int(torch.distributions.Categorical(probs=lp.exp()).sample().item())
            counts[d] += 1
            logp_sum = logp_sum + lp[d]
        return counts, logp_sum

    def log_prob_allocation(self, target_counts: Sequence[int], temperature: float = 1.0) -> torch.Tensor:
        counts = [0] * self.n_domains
        logp_sum = torch.zeros((), device=self.domain_logits.device)
        seq = []
        rem = list(target_counts)
        while sum(rem) > 0:
            for d in range(self.n_domains):
                if rem[d] > 0:
                    seq.append(d)
                    rem[d] -= 1
        for d in seq:
            counts_t = torch.tensor(counts, dtype=torch.float32, device=self.domain_logits.device)
            cap_t = torch.tensor(self.capacities, dtype=torch.float32, device=self.domain_logits.device)
            full_mask = counts_t >= cap_t
            adj = (self.domain_logits - F.softplus(self.saturation_decay) * counts_t) / max(0.25, temperature)
            adj = adj.masked_fill(full_mask, -1e9)
            lp = F.log_softmax(adj, dim=-1)
            logp_sum = logp_sum + lp[d]
            counts[d] += 1
        return logp_sum


def run_hd_marl_fs(
    evaluator: CachedRadarEvaluator,
    budget: int,
    *,
    iterations: int = 38,
    group_size: int = 16,
    lr: float = 0.045,
    sil_coef: float = 0.22,
    elite_size: int = 8,
    seed_subsets: Sequence[Sequence[int]] | None = None,
    seed: int = 42,
    device: str = "auto",
) -> RLSearchResult:
    """Run Attention-Communicating HD-MARL-FS (Physical-Domain Agents + 1 Coordinator + Owen Credit)."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = resolve_device(device)

    start_misses = evaluator.cache_misses
    start_hits = evaluator.cache_hits

    active_domains = []
    domain_agents = nn.ModuleList()
    domain_caps = []
    domain_priors = []
    global_to_domain_local: dict[int, tuple[int, int]] = {}
    comm_dim = 8

    for d_id in range(evaluator.n_domains):
        feats = np.flatnonzero(evaluator.domains == d_id).tolist()
        if not feats:
            continue
        agent_idx = len(active_domains)
        active_domains.append(d_id)
        domain_caps.append(len(feats))
        top_p = np.sort(evaluator.prior_scores[feats])[::-1][: min(2, len(feats))]
        domain_priors.append(float(top_p.mean()))
        domain_agents.append(
            AttentionDomainAgent(feats, evaluator.prior_scores, evaluator.corr_matrix, evaluator.n_features, comm_dim=comm_dim)
        )
        for loc_i, gf in enumerate(feats):
            global_to_domain_local[gf] = (agent_idx, loc_i)

    n_agents = len(domain_agents)
    coordinator = DomainCoordinatorAgent(domain_caps, domain_priors).to(dev)
    domain_agents = domain_agents.to(dev)
    shared_global_k = nn.Parameter(torch.randn(evaluator.n_features, comm_dim, device=dev) * 0.08)

    optimizer = torch.optim.Adam(
        list(coordinator.parameters()) + list(domain_agents.parameters()) + [shared_global_k],
        lr=lr,
    )

    elite_archive: dict[int, tuple[float, list[int], EvalMetrics]] = {}

    def register_elite(sub: Sequence[int], met: EvalMetrics) -> None:
        s = sorted(set(int(x) for x in sub))
        if len(s) != budget:
            return
        mask = subset_to_bitmask(s)
        if mask not in elite_archive or met.reward > elite_archive[mask][0]:
            elite_archive[mask] = (met.reward, s, met)
            if len(elite_archive) > elite_size * 3:
                keys = sorted(elite_archive.keys(), key=lambda m: elite_archive[m][0], reverse=True)
                for k in keys[elite_size * 2 :]:
                    del elite_archive[k]

    def get_diverse_elites(max_count: int = 4) -> list[tuple[float, list[int], EvalMetrics]]:
        ordered = sorted(elite_archive.values(), key=lambda x: x[0], reverse=True)
        chosen: list[tuple[float, list[int], EvalMetrics]] = []
        for item in ordered:
            if all(_jaccard(item[1], c[1]) <= 0.75 for c in chosen):
                chosen.append(item)
                if len(chosen) >= max_count:
                    break
        if not chosen and ordered:
            chosen.append(ordered[0])
        return chosen

    def get_best_elite() -> tuple[list[int], EvalMetrics]:
        bm = max(elite_archive.keys(), key=lambda m: elite_archive[m][0])
        _, sub, met = elite_archive[bm]
        return sub, met

    if seed_subsets:
        valid_seeds = [sorted(set(int(x) for x in s)) for s in seed_subsets if len(set(s)) == budget]
        if valid_seeds:
            smets = evaluator.evaluate_batch(valid_seeds)
            for s, m in zip(valid_seeds, smets):
                register_elite(s, m)

    def cooperative_cross_domain_refine(base_sub: list[int], max_rounds: int = 3, top_add: int = 24) -> None:
        """Cooperative cross-domain swap guided by domain agent logits & peer correlation."""
        cur = list(base_sub)
        cur_met = evaluator.evaluate_subset(cur)
        for _ in range(max_rounds):
            wo_list = [cur[:pos] + cur[pos + 1 :] for pos in range(len(cur))]
            wo_mets = evaluator.evaluate_batch(wo_list)
            loo = sorted([(cur_met.reward - wo_mets[pos].reward, pos) for pos in range(len(cur))], key=lambda x: x[0])

            cur_set = set(cur)
            agent_scores = {}
            with torch.no_grad():
                for m in range(n_agents):
                    l_np = domain_agents[m].logits.detach().cpu().numpy()
                    for loc_i, gf in enumerate(domain_agents[m].feature_indices):
                        agent_scores[gf] = float(l_np[loc_i])

            trials = []
            n_drop = len(cur) if len(cur) <= 8 else min(4, len(cur))
            for _, drop_pos in loo[:n_drop]:
                kept = [x for idx_p, x in enumerate(cur) if idx_p != drop_pos]
                cands = []
                for gf in range(evaluator.n_features):
                    if gf in cur_set:
                        continue
                    max_r = float(evaluator.corr_matrix[gf, kept].max()) if kept else 0.0
                    sc = agent_scores.get(gf, 0.0) - 0.85 * max_r + 0.45 * float(evaluator.prior_scores[gf])
                    cands.append((sc, gf))
                cands.sort(key=lambda x: x[0], reverse=True)
                for _, add_f in cands[:top_add]:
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

    history: list[dict] = []
    half_it = max(1, iterations // 2)

    for it in range(1, iterations + 1):
        if it <= half_it:
            c_frac = (it - 1) / max(1, half_it - 1)
            temp = 0.50 + 0.78 * 0.5 * (1.0 + math.cos(math.pi * c_frac))
        else:
            c_frac = (it - half_it - 1) / max(1, iterations - half_it - 1)
            temp = 0.45 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * c_frac))

        group_allocs: list[list[int]] = []
        group_local_choices: list[list[list[int]]] = []
        group_global_prefixes: list[list[list[int]]] = []
        group_global_subsets: list[list[int]] = []
        group_rewards = np.zeros(group_size, dtype=np.float32)
        group_agent_rewards = np.zeros((group_size, n_agents), dtype=np.float32)

        # 1. Cooperative sequential communication rollout across Coordinator + Physical-Domain Agents
        with torch.no_grad():
            for g in range(group_size):
                alloc, _ = coordinator.sample_allocation(budget, temperature=temp)
                local_choices = []
                prefixes = []
                global_sub: list[int] = []
                for m in range(n_agents):
                    prefixes.append(list(global_sub))
                    loc_idx, _ = domain_agents[m].sample_local(alloc[m], global_sub, shared_global_k, temperature=temp)
                    local_choices.append(loc_idx)
                    global_sub.extend([domain_agents[m].feature_indices[i] for i in loc_idx])
                group_allocs.append(alloc)
                group_local_choices.append(local_choices)
                group_global_prefixes.append(prefixes)
                group_global_subsets.append(global_sub)

        group_mets = evaluator.evaluate_batch(group_global_subsets)
        for g, (sub, met) in enumerate(zip(group_global_subsets, group_mets)):
            register_elite(sub, met)
            group_rewards[g] = met.reward

        # 2. Exact Leave-One-Domain-Out (LODO / Owen) Counterfactual Credit Assignment
        order_g = np.argsort(-group_rewards)
        cf_indices = order_g[: min(4, group_size)].tolist()
        cf_requests: list[tuple[int, int, list[int]]] = []
        for g in cf_indices:
            alloc = group_allocs[g]
            for m in range(n_agents):
                if alloc[m] == 0:
                    continue
                dom_feats = set(domain_agents[m].feature_indices[i] for i in group_local_choices[g][m])
                without_m = [f for f in group_global_subsets[g] if f not in dom_feats]
                if without_m:
                    cf_requests.append((g, m, without_m))

        cf_mets = evaluator.evaluate_batch([req[2] for req in cf_requests]) if cf_requests else []
        cf_lookup = {(req[0], req[1]): met.reward for req, met in zip(cf_requests, cf_mets)}
        for g in range(group_size):
            r_joint = float(group_rewards[g])
            for m in range(n_agents):
                if (g, m) in cf_lookup:
                    delta_m = r_joint - cf_lookup[(g, m)]
                    group_agent_rewards[g, m] = 0.60 * r_joint + 0.40 * delta_m
                else:
                    group_agent_rewards[g, m] = r_joint

        # 3. Group-Normalized Multi-Agent Policy Gradient + Diverse Elite Self-Imitation
        coord_adv = (group_rewards - group_rewards.mean()) / (group_rewards.std() + 1e-5)
        loss_coord = torch.zeros((), device=dev)
        loss_agents = torch.zeros((), device=dev)
        for g in range(group_size):
            lp_c = coordinator.log_prob_allocation(group_allocs[g], temperature=temp)
            loss_coord = loss_coord - float(coord_adv[g]) * lp_c
            for m in range(n_agents):
                if not group_local_choices[g][m]:
                    continue
                col = group_agent_rewards[:, m]
                adv_m = float((group_agent_rewards[g, m] - col.mean()) / (col.std() + 1e-5))
                lp_m = domain_agents[m].log_prob_local(
                    group_local_choices[g][m],
                    group_global_prefixes[g][m],
                    shared_global_k,
                    temperature=temp,
                )
                loss_agents = loss_agents - adv_m * lp_m

        loss_coord = loss_coord / float(group_size)
        loss_agents = loss_agents / float(group_size)

        top_elites = get_diverse_elites(max_count=3)
        sil_loss = torch.zeros((), device=dev)
        for _, esub, _ in top_elites:
            e_alloc = [0] * n_agents
            e_locals: list[list[int]] = [[] for _ in range(n_agents)]
            for gf in esub:
                m_idx, loc_i = global_to_domain_local[gf]
                e_alloc[m_idx] += 1
                e_locals[m_idx].append(loc_i)
            sil_loss = sil_loss - coordinator.log_prob_allocation(e_alloc, temperature=1.0) / float(budget)
            prefix: list[int] = []
            for m in range(n_agents):
                if e_locals[m]:
                    sil_loss = (
                        sil_loss
                        - domain_agents[m].log_prob_local(e_locals[m], prefix, shared_global_k, temperature=1.0)
                        / float(budget)
                    )
                    prefix.extend([domain_agents[m].feature_indices[i] for i in e_locals[m]])
        sil_loss = sil_loss / float(len(top_elites))

        total_loss = (loss_coord + loss_agents) / float(budget) + sil_coef * sil_loss
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(coordinator.parameters()) + list(domain_agents.parameters()) + [shared_global_k], max_norm=2.0
        )
        optimizer.step()

        # 4. Periodic & Final Cooperative Cross-Domain Swap Refinement
        if it % 6 == 0:
            cur_best, _ = get_best_elite()
            cooperative_cross_domain_refine(cur_best, max_rounds=2, top_add=20)
        elif it == iterations:
            for _, esub, _ in get_diverse_elites(max_count=3):
                cooperative_cross_domain_refine(esub, max_rounds=4, top_add=30)

        best_sub, best_met = get_best_elite()
        history.append(
            {
                "iteration": it,
                "group_mean_reward": float(group_rewards.mean()),
                "group_max_reward": float(group_rewards.max()),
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
    top_div = [item[1] for item in get_diverse_elites(max_count=4)]
    return RLSearchResult(
        algorithm="HD-MARL-FS",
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
