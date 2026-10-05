"""SSC-GRPO-FS: Sea-State-Conditioned Contextual GRPO for Adaptive Radar Feature Selection.

Constructs sea-state-conditioned feature combinations via a unified contextual policy.

Key architectural innovations:
1. Single Unified Contextual Policy pi_theta(S | e):
   - Encodes radar environmental state e = (sea_state, grazing_angle, SCR) via ConditionEncoder.
   - Applies FiLM (Feature-wise Linear Modulation) to dynamically shift per-feature base affinities,
     domain preferences, and synergy interactions conditioned on the active sea state e.
2. Multi-Sea-State Episodic GRPO Training:
   - In every RL iteration, samples G distinct K-feature subsets per sea state e in {e1, e2, e3, e4},
     computes intra-sea-state group-relative advantages A_g^(e) = (R_g^(e) - mean) / (std + eps),
     and performs joint critic-free clipped policy optimization + per-sea-state Elite Self-Imitation.
3. Zero-Retraining Inference Adaptation:
   - Given any observed sea-state vector e at test time, outputs the optimal clutter-resilient
     feature subset S*(e) in milliseconds.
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

from .cd_grpo_fs import _jaccard
from .evaluators import CachedRadarEvaluator, EvalMetrics, resolve_device, subset_to_bitmask


@dataclass
class SeaStateAdaptiveResult:
    algorithm: str
    budget: int
    seed: int
    per_condition_subsets: dict[str, list[int]]
    per_condition_metrics: dict[str, EvalMetrics]
    history: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    total_unique_evals: int = 0
    total_cache_hits: int = 0


class SeaStateConditionedPolicy(nn.Module):
    """Unified contextual autoregressive pointer policy pi_theta(S | e) with FiLM modulation."""

    def __init__(
        self,
        n_features: int,
        n_domains: int,
        env_dim: int,
        domains: np.ndarray,
        prior_matrix: np.ndarray,      # [E, N] per-condition normalized prior scores
        corr_tensor: np.ndarray,       # [E, N, N] per-condition correlation matrices
        cond_dim: int = 32,
        hidden_dim: int = 56,
        synergy_rank: int = 8,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_domains = n_domains
        self.env_dim = env_dim
        self.synergy_rank = synergy_rank

        dom_onehot = np.eye(n_domains, dtype=np.float32)[domains]  # [N, D]
        self.register_buffer("dom_onehot", torch.from_numpy(dom_onehot))
        self.register_buffer("domains_t", torch.from_numpy(domains.astype(np.int64)))
        self.register_buffer("prior_mat", torch.from_numpy(prior_matrix.astype(np.float32)))
        self.register_buffer("corr_tensor", torch.from_numpy(corr_tensor.astype(np.float32)))
        self.register_buffer("eye_n", torch.eye(n_features, dtype=torch.float32))

        # Shared base feature logits + Sea-state Condition Encoder -> FiLM (gamma, beta) modulation.
        self.shared_base_logits = nn.Parameter(torch.zeros(n_features, dtype=torch.float32))
        self.prior_weight = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))

        self.cond_encoder = nn.Sequential(
            nn.Linear(env_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        # FiLM heads: modulate feature affinities & physical-domain bias directly from sea-state e
        self.film_feature_bias = nn.Linear(cond_dim, n_features)
        self.film_domain_bias = nn.Linear(cond_dim, n_domains)
        self.film_corr_gate = nn.Linear(cond_dim, 1)
        nn.init.normal_(self.film_feature_bias.weight, std=0.08)
        nn.init.zeros_(self.film_feature_bias.bias)
        nn.init.normal_(self.film_domain_bias.weight, std=0.08)
        nn.init.zeros_(self.film_domain_bias.bias)

        # Shared low-rank synergy matrix modulated by condition embedding
        self.syn_u = nn.Parameter(torch.randn(n_features, synergy_rank) * 0.08)
        self.syn_v = nn.Parameter(torch.randn(n_features, synergy_rank) * 0.08)
        self.film_syn_gate = nn.Linear(cond_dim, synergy_rank)

        self.corr_penalty_base = nn.Parameter(torch.tensor(1.45, dtype=torch.float32))
        self.domain_sat_weight = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        # Contextual dynamic scorer: [prior_e(1), dom_onehot(D), mean_corr_e(1), max_corr(1), mean_sel_corr(1), dom_ratio(1), syn(1), progress(1), cond_proj(8)]
        self.cond_proj = nn.Linear(cond_dim, 8)
        in_dim = 1 + n_domains + 6 + 8
        self.context_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.context_net[-1].weight, std=0.05)
        nn.init.zeros_(self.context_net[-1].bias)

    def _cond_synergy_matrix(self, z_e: torch.Tensor) -> torch.Tensor:
        # Gate the rank-r synergy factors according to sea state z_e
        gate = 1.0 + 0.5 * torch.tanh(self.film_syn_gate(z_e))  # [r]
        u_mod = self.syn_u * gate.unsqueeze(0)
        raw = (u_mod @ self.syn_v.t() + self.syn_v @ u_mod.t()) / math.sqrt(self.synergy_rank)
        return raw * (1.0 - self.eye_n)

    def step_logits(
        self,
        selected_mask: torch.Tensor,  # [B, N] bool
        cond_idx: int,
        env_vec: torch.Tensor,        # [env_dim]
        step_idx: int,
        budget: int,
    ) -> torch.Tensor:
        B, N = selected_mask.shape
        device = selected_mask.device

        z_e = self.cond_encoder(env_vec)  # [cond_dim]
        prior_e = self.prior_mat[cond_idx]  # [N]
        p_norm = (prior_e - prior_e.mean()) / (prior_e.std() + 1e-6)
        corr_e = self.corr_tensor[cond_idx]  # [N, N]
        mean_corr_global = corr_e.mean(dim=1)  # [N]

        feat_bias_e = self.film_feature_bias(z_e)  # [N]
        dom_bias_e = self.film_domain_bias(z_e)[self.domains_t]  # [N]
        corr_pen_w = F.softplus(self.corr_penalty_base + self.film_corr_gate(z_e).squeeze(-1))
        syn_mat = self._cond_synergy_matrix(z_e)

        if step_idx == 0:
            max_corr = torch.zeros((B, N), device=device)
            mean_sel_corr = torch.zeros((B, N), device=device)
            dom_ratio = torch.zeros((B, N), device=device)
            syn_score = torch.zeros((B, N), device=device)
        else:
            sel_f = selected_mask.float()
            mean_sel_corr = (sel_f @ corr_e) / float(step_idx)
            exp_corr = corr_e.unsqueeze(0).expand(B, N, N)
            max_corr = exp_corr.masked_fill(~selected_mask.unsqueeze(1), 0.0).max(dim=-1).values
            dom_counts = sel_f @ self.dom_onehot  # [B, D]
            dom_ratio = dom_counts[:, self.domains_t] / float(max(1, budget))
            syn_score = (sel_f @ syn_mat) / float(step_idx)

        progress = torch.full((B, N, 1), float(step_idx) / float(max(1, budget)), device=device)
        cond_feat = self.cond_proj(z_e).view(1, 1, -1).expand(B, N, -1)
        static_part = torch.cat(
            [
                prior_e.view(1, N, 1).expand(B, N, 1),
                self.dom_onehot.unsqueeze(0).expand(B, N, -1),
                mean_corr_global.view(1, N, 1).expand(B, N, 1),
            ],
            dim=-1,
        )
        dyn_part = torch.stack([max_corr, mean_sel_corr, dom_ratio, syn_score], dim=-1)
        inp = torch.cat([static_part, dyn_part, progress, cond_feat], dim=-1)

        ctx_delta = self.context_net(inp).squeeze(-1)
        logits = (
            self.shared_base_logits.unsqueeze(0)
            + self.prior_weight * p_norm.unsqueeze(0)
            + feat_bias_e.unsqueeze(0)
            + dom_bias_e.unsqueeze(0)
            + ctx_delta
            + 0.65 * syn_score
            - corr_pen_w * max_corr
            - F.softplus(self.domain_sat_weight) * dom_ratio
        )
        return logits.masked_fill(selected_mask, -1e9)

    def sample_group(
        self,
        group_size: int,
        budget: int,
        cond_idx: int,
        env_vec: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = self.shared_base_logits.device
        selected_mask = torch.zeros((group_size, self.n_features), dtype=torch.bool, device=device)
        actions = torch.zeros((group_size, budget), dtype=torch.long, device=device)
        sum_logp = torch.zeros(group_size, dtype=torch.float32, device=device)
        sum_ent = torch.zeros(group_size, dtype=torch.float32, device=device)

        for t in range(budget):
            logits = self.step_logits(selected_mask, cond_idx, env_vec, t, budget) / max(0.18, temperature)
            lp = F.log_softmax(logits, dim=-1)
            probs = lp.exp()
            act = torch.distributions.Categorical(probs=probs).sample()
            actions[:, t] = act
            sum_logp = sum_logp + lp.gather(1, act.unsqueeze(1)).squeeze(1)
            sum_ent = sum_ent - (probs * lp.clamp(min=-30.0)).sum(dim=-1)
            selected_mask = selected_mask.scatter(1, act.unsqueeze(1), True)
        return actions, sum_logp, sum_ent

    def evaluate_trajectories(
        self,
        actions: torch.Tensor,
        cond_idx: int,
        env_vec: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, budget = actions.shape
        device = actions.device
        selected_mask = torch.zeros((B, self.n_features), dtype=torch.bool, device=device)
        sum_logp = torch.zeros(B, dtype=torch.float32, device=device)
        sum_ent = torch.zeros(B, dtype=torch.float32, device=device)

        for t in range(budget):
            logits = self.step_logits(selected_mask, cond_idx, env_vec, t, budget) / max(0.18, temperature)
            lp = F.log_softmax(logits, dim=-1)
            probs = lp.exp()
            act = actions[:, t]
            sum_logp = sum_logp + lp.gather(1, act.unsqueeze(1)).squeeze(1)
            sum_ent = sum_ent - (probs * lp.clamp(min=-30.0)).sum(dim=-1)
            selected_mask = selected_mask.scatter(1, act.unsqueeze(1), True)
        return sum_logp, sum_ent


def run_ssc_grpo_fs(
    condition_codes: Sequence[str],
    env_vectors: Sequence[np.ndarray],
    evaluators: dict[str, CachedRadarEvaluator],
    budget: int,
    *,
    iterations: int = 34,
    group_size: int = 20,
    lr: float = 0.032,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.012,
    sil_coef: float = 0.22,
    local_swap_interval: int = 6,
    seed: int = 42,
    device: str = "auto",
) -> SeaStateAdaptiveResult:
    """Train one unified sea-state-conditioned RL policy pi_theta(S | e) across all sea states."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    dev = resolve_device(device)

    n_conds = len(condition_codes)
    ref_ev = evaluators[condition_codes[0]]
    n_features = ref_ev.n_features
    n_domains = ref_ev.n_domains
    env_dim = len(env_vectors[0])

    prior_matrix = np.stack([evaluators[c].prior_scores for c in condition_codes], axis=0)
    corr_tensor = np.stack([evaluators[c].corr_matrix for c in condition_codes], axis=0)
    env_tensors = [torch.from_numpy(v.astype(np.float32)).to(dev) for v in env_vectors]

    start_misses = {c: evaluators[c].cache_misses for c in condition_codes}
    start_hits = {c: evaluators[c].cache_hits for c in condition_codes}

    policy = SeaStateConditionedPolicy(
        n_features=n_features,
        n_domains=n_domains,
        env_dim=env_dim,
        domains=ref_ev.domains,
        prior_matrix=prior_matrix,
        corr_tensor=corr_tensor,
    ).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    # Per-sea-state Pareto Elite Archive: code -> {bitmask: (reward, sorted_subset, EvalMetrics)}
    archives: dict[str, dict[int, tuple[float, list[int], EvalMetrics]]] = {c: {} for c in condition_codes}

    def register_elite(code: str, sub: Sequence[int], met: EvalMetrics) -> None:
        s = sorted(set(int(x) for x in sub))
        if len(s) != budget:
            return
        m = subset_to_bitmask(s)
        arc = archives[code]
        if m not in arc or met.reward > arc[m][0]:
            arc[m] = (met.reward, s, met)
            if len(arc) > 20:
                keys = sorted(arc.keys(), key=lambda x: arc[x][0], reverse=True)
                for k in keys[12:]:
                    del arc[k]

    def get_diverse(code: str, max_count: int = 3) -> list[tuple[float, list[int], EvalMetrics]]:
        ordered = sorted(archives[code].values(), key=lambda x: x[0], reverse=True)
        out: list[tuple[float, list[int], EvalMetrics]] = []
        for item in ordered:
            if all(_jaccard(item[1], o[1]) <= 0.72 for o in out):
                out.append(item)
                if len(out) >= max_count:
                    break
        if not out and ordered:
            out.append(ordered[0])
        return out

    def get_best(code: str) -> tuple[list[int], EvalMetrics]:
        arc = archives[code]
        bm = max(arc.keys(), key=lambda m: arc[m][0])
        _, sub, met = arc[bm]
        return sub, met

    def policy_conditioned_swap(code: str, cond_idx: int, base_sub: list[int], max_rounds: int = 2, top_add: int = 20) -> None:
        ev = evaluators[code]
        cur = list(base_sub)
        cur_met = ev.evaluate_subset(cur)
        with torch.no_grad():
            z_e = policy.cond_encoder(env_tensors[cond_idx])
            aff = (
                policy.shared_base_logits
                + policy.film_feature_bias(z_e)
                + policy.film_domain_bias(z_e)[policy.domains_t]
            ).detach().cpu().numpy()
            syn_mat = policy._cond_synergy_matrix(z_e).detach().cpu().numpy()

        for _ in range(max_rounds):
            wo_list = [cur[:p] + cur[p + 1 :] for p in range(len(cur))]
            wo_mets = ev.evaluate_batch(wo_list)
            loo = sorted([(cur_met.reward - wo_mets[p].reward, p) for p in range(len(cur))], key=lambda x: x[0])

            cur_set = set(cur)
            rem = [f for f in range(n_features) if f not in cur_set]
            trials = []
            for _, drop_p in loo[: min(4, len(cur))]:
                kept = [x for idx_p, x in enumerate(cur) if idx_p != drop_p]
                cands = []
                for f in rem:
                    max_r = float(ev.corr_matrix[f, kept].max()) if kept else 0.0
                    syn = float(syn_mat[f, kept].mean()) if kept else 0.0
                    sc = float(aff[f]) + 0.65 * syn - 0.85 * max_r + 0.55 * float(ev.prior_scores[f])
                    cands.append((sc, f))
                cands.sort(key=lambda x: x[0], reverse=True)
                for _, add_f in cands[:top_add]:
                    t = list(cur)
                    t[drop_p] = add_f
                    trials.append(t)
            if not trials:
                break
            tmets = ev.evaluate_batch(trials)
            bi = int(np.argmax([m.reward for m in tmets]))
            if tmets[bi].reward > cur_met.reward + 1e-6:
                cur = sorted(trials[bi])
                cur_met = tmets[bi]
                register_elite(code, cur, cur_met)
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
            temp = 0.44 + 0.66 * 0.5 * (1.0 + math.cos(math.pi * c_frac))

        # 1. Sample trajectories & compute intra-sea-state rewards across all sea-state contexts
        rollouts = []
        cond_mean_rewards = {}
        for c_idx, code in enumerate(condition_codes):
            ev = evaluators[code]
            with torch.no_grad():
                actions, old_lp, _ = policy.sample_group(group_size, budget, c_idx, env_tensors[c_idx], temperature=temp)
            acts_np = actions.cpu().numpy()
            subs = [[int(x) for x in acts_np[g].tolist()] for g in range(group_size)]
            mets = ev.evaluate_batch(subs)
            rews = np.array([m.reward for m in mets], dtype=np.float32)
            for s, m in zip(subs, mets):
                register_elite(code, s, m)
            adv_t = torch.from_numpy((rews - rews.mean()) / (rews.std() + 1e-5)).to(dev)
            cond_mean_rewards[code] = float(rews.mean())

            elites = get_diverse(code, max_count=3)
            e_list = []
            for _, esub, _ in elites:
                perm = list(esub)
                rng.shuffle(perm)
                e_list.append(perm)
            e_t = torch.tensor(e_list, dtype=torch.long, device=dev)
            rollouts.append((c_idx, code, actions, old_lp, adv_t, e_t))

        # 2. Joint Multi-Sea-State GRPO + Contextual Self-Imitation Policy Update
        for _ in range(ppo_epochs):
            total_loss = torch.zeros((), device=dev)
            for c_idx, code, actions, old_lp, adv_t, e_t in rollouts:
                new_lp, ent = policy.evaluate_trajectories(actions, c_idx, env_tensors[c_idx], temperature=temp)
                ratio = torch.exp((new_lp - old_lp).clamp(-6.0, 6.0))
                grpo_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t).mean()
                e_lp, _ = policy.evaluate_trajectories(e_t, c_idx, env_tensors[c_idx], temperature=1.0)
                sil_loss = -(e_lp / float(budget)).mean()
                ent_bonus = (ent / float(budget)).mean()
                total_loss = total_loss + (grpo_loss + sil_coef * sil_loss - entropy_coef * ent_bonus)

            total_loss = total_loss / float(n_conds)
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=2.0)
            optimizer.step()

        # 3. Periodic & Final Conditioned Local Swap Refinement
        if it % local_swap_interval == 0:
            for c_idx, code in enumerate(condition_codes):
                bsub, _ = get_best(code)
                policy_conditioned_swap(code, c_idx, bsub, max_rounds=2, top_add=18)
        elif it == iterations:
            for c_idx, code in enumerate(condition_codes):
                for _, esub, _ in get_diverse(code, max_count=2):
                    policy_conditioned_swap(code, c_idx, esub, max_rounds=3, top_add=26)

        row = {"iteration": it}
        acc_list = []
        for code in condition_codes:
            _, bm = get_best(code)
            row[f"{code}_elite_acc"] = bm.accuracy
            row[f"{code}_group_rew"] = cond_mean_rewards[code]
            acc_list.append(bm.accuracy)
        row["mean_elite_acc"] = float(np.mean(acc_list))
        history.append(row)

    per_sub = {}
    per_met = {}
    for code in condition_codes:
        s, m = get_best(code)
        per_sub[code] = sorted(s)
        per_met[code] = m

    tot_unique = sum(evaluators[c].cache_misses - start_misses[c] for c in condition_codes)
    tot_hits = sum(evaluators[c].cache_hits - start_hits[c] for c in condition_codes)

    return SeaStateAdaptiveResult(
        algorithm="SSC-GRPO-FS",
        budget=budget,
        seed=seed,
        per_condition_subsets=per_sub,
        per_condition_metrics=per_met,
        history=history,
        elapsed_seconds=time.time() - t0,
        total_unique_evals=tot_unique,
        total_cache_hits=tot_hits,
    )
