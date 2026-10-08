"""Unified configuration-driven experiment runner for sea radar RL feature selection.

Supports all evaluation experiments aligned with the final report:
  - e1_binary         : Global binary classification sweep (clean / noise) with traditional & RL baselines
  - e1_stability      : Stratified Bootstrap stability evaluation (Kuncheva index, D=72, top-16)
  - e2_e3_sixclass    : Independent 6-class recognition & feature redundancy analysis
  - e6_env_slices     : Multi-factor environment slices (wave height, angle, SCR) with Wilson 95% CIs
  - e7_seastate_high_low : High/Low sea-state adaptive feature selection (clean K=10 & noise K=16)
  - e7_seastate_4level   : Four-level effective wave height adaptive feature selection (noise K=16)
  - e8_mlp_classifier : Deep MLP classifier evaluation (3 RL seeds x 3 MLP seeds)
  - e9_common_input   : Common-input benchmark comparing LR/MLP against open-source time-series models
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.datasets import load_svmlight_file
from sklearn.metrics import confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from radar_ship_fs.ppo.data import RadarData  # noqa: E402
from rl_fs import (  # noqa: E402
    CUDABatchedMLPEvaluator,
    CVBinaryLREvaluator,
    CVMulticlassLREvaluator,
    SeaStateLREvaluator,
    compute_redundancy_stats,
    compute_traditional_rankings,
    count_params,
    domain_dist_v3,
    eval_subset_lr,
    eval_subset_report_mlp_3seed,
    get_data_dir,
    get_fit_val_split,
    kuncheva_index,
    load_v3_6class,
    load_v3_dataset,
    load_v3_feature_names,
    make_radar_data,
    resolve_device,
    run_cd_grpo_fs,
    run_hd_marl_fs,
    run_legacy_marlfs_baseline,
    run_legacy_ppo_swap_baseline,
    run_ssc_grpo_fs,
    single_feature_acc_ranking,
    slice_radar_data,
    wilson_ci,
)


def agg_stats(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std(ddof=0)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "per_seed": [round(float(x), 4) for x in vals],
    }


def save_json(out_path: Path, payload: dict[str, Any]) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


# ==============================================================================
# E1: Global Binary Classification Sweep (Clean / Noise)
# ==============================================================================

def run_e1_binary(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    variant = str(cfg.get("variant", "clean"))
    seeds = tuple(int(s) for s in cfg.get("seeds", [0, 1, 2]))
    budgets_cd = [int(k) for k in cfg.get("budgets_cd", [6, 10, 15, 17, 18, 19, 22, 25, 37])]
    budgets_hd = [int(k) for k in cfg.get("budgets_hd", [6, 10, 15, 17, 19, 22, 25, 37])]
    include_traditional = bool(cfg.get("include_traditional", True))
    include_hd_and_hist = bool(cfg.get("include_hd_and_historical_rl", True))

    v3_dir = get_data_dir(data_dir)
    rd, _ = load_v3_dataset(variant, data_dir=v3_dir)
    meta = np.load(v3_dir / "元数据" / "v3_metadata.npz", allow_pickle=True)
    y6_tr = meta["y6"][meta["train_idx"]].astype(np.int64)
    fit_idx, _ = get_fit_val_split(y6_tr)

    out_path = out_dir / str(cfg.get("output_filename", f"e1_binary_{variant}.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", f"e1_binary_{variant}"),
        "variant": variant,
        "seeds": list(seeds),
        "n_train": int(rd.X_development.shape[0]),
        "n_test": int(rd.X_test.shape[0]),
        "n_features": int(rd.n_features),
        "all_features": {
            "test_acc_4838": eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, list(range(rd.n_features)))["accuracy"],
            "test_acc_4354": eval_subset_lr(rd.X_development[fit_idx], rd.y_development[fit_idx], rd.X_test, rd.y_test, list(range(rd.n_features)))["accuracy"],
            "redundancy": compute_redundancy_stats(rd.X_development, list(range(rd.n_features))),
        },
        "traditional_baselines": {},
        "budgets": {},
    }

    if include_traditional:
        ev_trad = SeaStateLREvaluator(rd, seed=42)
        max_k = max(budgets_cd + budgets_hd)
        trad_rankings = compute_traditional_rankings(ev_trad, max_k=max_k, seed=42)
        trad_rankings["Single-Feature Ranking"] = single_feature_acc_ranking(ev_trad.X_tr_scaled, ev_trad.y_tr, seed=42)
        for k in sorted(set(budgets_cd + budgets_hd)):
            out["traditional_baselines"][str(k)] = {}
            for m_name, ranking in trad_rankings.items():
                sub = ranking[:k]
                te = eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, sub)
                red = compute_redundancy_stats(rd.X_development, sub)
                out["traditional_baselines"][str(k)][m_name] = {
                    "test_acc_4838": te["accuracy"],
                    "avg_abs_r": red["avg_abs_r"],
                }

    # CD-GRPO-FS across specified budgets
    for k in budgets_cd:
        print(f"\n--- [E1 {variant} CD-GRPO-FS] K={k} (seeds={seeds}) ---", flush=True)
        seed_runs = []
        for s in seeds:
            ev = CVBinaryLREvaluator(rd, n_splits=3, redundancy_weight=0.28, seed=s)
            iters = int(cfg.get("cd_iterations_small_k", 30)) if k <= 2 else int(cfg.get("cd_iterations", 46))
            gsize = int(cfg.get("cd_group_size_small_k", 20)) if k <= 2 else int(cfg.get("cd_group_size", 24))
            res = run_cd_grpo_fs(
                ev,
                budget=k,
                iterations=iters,
                group_size=gsize,
                local_swap_interval=int(cfg.get("local_swap_interval", 8)),
                local_swap_candidates=int(cfg.get("local_swap_candidates", 20)),
                seed=s * 100 + k,
                device="cpu",
            )
            sub = sorted(res.best_subset)
            te_4838 = eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, sub)
            te_4354 = eval_subset_lr(rd.X_development[fit_idx], rd.y_development[fit_idx], rd.X_test, rd.y_test, sub)
            red = compute_redundancy_stats(rd.X_development, sub)
            cov, _ = ev.domain_stats(sub)
            run_rec = {
                "seed": s,
                "cv_acc": round(res.best_metrics.accuracy, 4),
                "cv_reward": round(res.best_metrics.reward, 4),
                "test_acc_4838": te_4838["accuracy"],
                "test_acc_4354": te_4354["accuracy"],
                "redundancy": red,
                "domain_coverage": int(cov),
                "domain_distribution": domain_dist_v3(sub, rd.domains),
                "selected_clean_indices": sub,
                "selected_code_ids_0based": [int(rd.original_feature_ids[i]) for i in sub],
                "selected_feature_names": [str(rd.feature_names[i]) for i in sub],
                "elapsed_seconds": round(res.elapsed_seconds, 2),
            }
            seed_runs.append(run_rec)
            print(
                f"  seed={s}: CV={run_rec['cv_acc']*100:.2f}% -> Test(4838)={te_4838['accuracy']*100:.2f}% "
                f"Test(4354)={te_4354['accuracy']*100:.2f}% avg|r|={red['avg_abs_r']:.3f} ({res.elapsed_seconds:.1f}s)",
                flush=True,
            )
        cv_best = max(seed_runs, key=lambda r: r["cv_reward"])
        out["budgets"].setdefault(str(k), {})["cd_grpo_fs"] = {
            "test_acc_4838": agg_stats([r["test_acc_4838"] for r in seed_runs]),
            "test_acc_4354": agg_stats([r["test_acc_4354"] for r in seed_runs]),
            "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in seed_runs]),
            "cv_selected_rep": cv_best,
            "runs": seed_runs,
        }
        save_json(out_path, out)

    # HD-MARL-FS and historical RL baselines (MARLFS, GNN-PPO)
    if include_hd_and_hist:
        for k in budgets_hd:
            print(f"\n--- [E1 {variant} HD-MARL-FS & Historical RL] K={k} (seeds={seeds}) ---", flush=True)
            for m_key in ("hd_marl_fs", "marlfs_hist", "gnn_ppo_hist"):
                seed_runs = []
                for s in seeds:
                    ev = CVBinaryLREvaluator(rd, n_splits=3, redundancy_weight=0.28, seed=s)
                    t_m = time.time()
                    if m_key == "hd_marl_fs":
                        res = run_hd_marl_fs(
                            ev,
                            budget=k,
                            iterations=int(cfg.get("hd_iterations", 40)),
                            group_size=int(cfg.get("hd_group_size", 16)),
                            seed=s * 100 + k,
                            device="cpu",
                        )
                        sub = sorted(res.best_subset)
                        cv_acc = res.best_metrics.accuracy
                        cv_rew = res.best_metrics.reward
                    elif m_key == "marlfs_hist":
                        sub = sorted(run_legacy_marlfs_baseline(ev, budget=k, steps=160, seed=s * 100 + k))
                        met = ev.evaluate_subset(sub)
                        cv_acc = met.accuracy
                        cv_rew = met.reward
                    else:
                        sub = sorted(run_legacy_ppo_swap_baseline(ev, budget=k, episodes=80, seed=s * 100 + k))
                        met = ev.evaluate_subset(sub)
                        cv_acc = met.accuracy
                        cv_rew = met.reward
                    te_4838 = eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, sub)
                    red = compute_redundancy_stats(rd.X_development, sub)
                    seed_runs.append({
                        "seed": s,
                        "cv_acc": round(float(cv_acc), 4),
                        "cv_reward": round(float(cv_rew), 4),
                        "test_acc_4838": te_4838["accuracy"],
                        "redundancy": red,
                        "selected_clean_indices": sub,
                        "selected_code_ids_0based": [int(rd.original_feature_ids[i]) for i in sub],
                        "elapsed_seconds": round(time.time() - t_m, 2),
                    })
                cv_best = max(seed_runs, key=lambda r: r["cv_reward"])
                out["budgets"].setdefault(str(k), {})[m_key] = {
                    "test_acc_4838": agg_stats([r["test_acc_4838"] for r in seed_runs]),
                    "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in seed_runs]),
                    "cv_selected_rep": cv_best,
                    "runs": seed_runs,
                }
                print(
                    f"  >>> {m_key:12s} {variant} K={k}: "
                    f"CV-rep={cv_best['test_acc_4838']*100:.2f}% | "
                    f"Mean={out['budgets'][str(k)][m_key]['test_acc_4838']['mean']*100:.2f}% +/- "
                    f"{out['budgets'][str(k)][m_key]['test_acc_4838']['std']*100:.2f}%",
                    flush=True,
                )
            save_json(out_path, out)

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# E1 Stability: Stratified Bootstrap Kuncheva Consistency (Table 2-11)
# ==============================================================================

def run_e1_stability(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    meta = np.load(v3_dir / "元数据" / "v3_metadata.npz", allow_pickle=True)
    tr_idx = meta["train_idx"]
    scr_tr = meta["meta"][tr_idx, 4].astype(np.float64)
    y6_tr = meta["y6"][tr_idx].astype(np.int64)

    Xc_sp, yc = load_svmlight_file(v3_dir / "干净版" / "v3_binary.train.svm", zero_based=True, n_features=75)
    Xn_sp, yn = load_svmlight_file(v3_dir / "含噪版" / "v3_binary_noise.train.svm", zero_based=True, n_features=75)
    Xc, Xn = Xc_sp.toarray().astype(np.float64), Xn_sp.toarray().astype(np.float64)
    yc, yn = yc.astype(np.int64), yn.astype(np.int64)

    scr_levels = [int(x) for x in cfg.get("scr_levels", [-12, 0, 12])]
    mask_d = np.ones(75, dtype=bool)
    for scr_val in scr_levels:
        m = np.isclose(scr_tr, float(scr_val))
        mask_d &= (Xc[m].std(axis=0) > 1e-12) & (Xn[m].std(axis=0) > 1e-12)
    common_raw0 = np.flatnonzero(mask_d).astype(np.int64)
    D = len(common_raw0)
    k = int(cfg.get("top_k", 16))
    n_boot = int(cfg.get("n_bootstraps", 10))
    names_map = load_v3_feature_names(v3_dir)

    out_path = out_dir / str(cfg.get("output_filename", "e1_stability.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", "e1_stability"),
        "D": D,
        "top_k": k,
        "n_bootstraps": n_boot,
        "conditions": {},
        "cross_clean_noise": {},
    }
    saved_sets: dict[tuple[str, int], list[set[int]]] = {}

    for variant, X_mat, y_vec in [("clean", Xc, yc), ("noise", Xn, yn)]:
        for scr_val in scr_levels:
            m_scr = np.isclose(scr_tr, float(scr_val))
            X_slice, y_slice, y6_slice = X_mat[m_scr], y_vec[m_scr], y6_tr[m_scr]
            n_slice = int(m_scr.sum())

            boot_sets: list[set[int]] = []
            freq = np.zeros(D, dtype=np.int64)

            for b in range(n_boot):
                rng = np.random.default_rng(1000 + b)
                b_indices = [
                    rng.choice(np.flatnonzero(y6_slice == c), size=int((y6_slice == c).sum()), replace=True)
                    for c in np.unique(y6_slice)
                ]
                b_idx = np.concatenate(b_indices)
                rng.shuffle(b_idx)

                rd_b = make_radar_data(X_slice[b_idx], y_slice[b_idx], X_slice[:16], y_slice[:16], common_raw0, names_map)
                ev_b = CVBinaryLREvaluator(rd_b, n_splits=3, redundancy_weight=0.25, seed=b)
                res_b = run_cd_grpo_fs(
                    ev_b,
                    budget=k,
                    iterations=int(cfg.get("iterations", 26)),
                    group_size=int(cfg.get("group_size", 18)),
                    local_swap_interval=int(cfg.get("local_swap_interval", 7)),
                    local_swap_candidates=int(cfg.get("local_swap_candidates", 16)),
                    seed=b,
                    device="cpu",
                )
                sel = set(int(i) for i in res_b.best_subset)
                boot_sets.append(sel)
                for f_i in sel:
                    freq[f_i] += 1

            saved_sets[(variant, scr_val)] = boot_sets
            k_vals = [kuncheva_index(boot_sets[i], boot_sets[j], D, k) for i in range(n_boot) for j in range(i + 1, n_boot)]
            mean_k = float(np.mean(k_vals))
            n_ge08 = int((freq >= int(0.8 * n_boot)).sum())

            key = f"{variant}_scr{scr_val}"
            out["conditions"][key] = {
                "variant": variant,
                "scr_db": scr_val,
                "n_train": n_slice,
                "mean_kuncheva": round(mean_k, 3),
                "freq_ge_08_count": n_ge08,
                "freq_ge_08_code_ids_0based": [int(common_raw0[i]) for i in np.flatnonzero(freq >= int(0.8 * n_boot))],
                "selection_counts": {int(common_raw0[i]): int(freq[i]) for i in range(D) if freq[i] > 0},
            }
            print(f"  [E1 Stability {variant:5s} SCR={scr_val:3d}dB N={n_slice}] Kuncheva={mean_k:.3f} | freq>=0.8: {n_ge08}", flush=True)
            save_json(out_path, out)

    for scr_val in scr_levels:
        c_sets, n_sets = saved_sets[("clean", scr_val)], saved_sets[("noise", scr_val)]
        out["cross_clean_noise"][f"scr{scr_val}"] = {
            "mean_jaccard": round(float(np.mean([len(a & b) / float(len(a | b)) for a, b in zip(c_sets, n_sets)])), 3),
            "mean_kuncheva": round(float(np.mean([kuncheva_index(a, b, D, k) for a, b in zip(c_sets, n_sets)])), 3),
        }
    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# E2 & E3: Independent 6-Class Recognition & Feature Redundancy
# ==============================================================================

def run_e2_e3_sixclass(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    seeds = tuple(int(s) for s in cfg.get("seeds", [0, 1, 2]))
    meta = np.load(v3_dir / "元数据" / "v3_metadata.npz", allow_pickle=True)
    y6_tr_meta = meta["y6"][meta["train_idx"]].astype(np.int64)
    fit_idx, _ = get_fit_val_split(y6_tr_meta)

    out_path = out_dir / str(cfg.get("output_filename", "e2_e3_sixclass.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", "e2_e3_sixclass"),
        "seeds": list(seeds),
        "table_2_14": {},
        "tables_2_15_2_16_6class_n15": {},
    }

    main_budgets = cfg.get("main_budgets", {"clean": 36, "noise": 26})
    redundancy_k = int(cfg.get("redundancy_k", 15))

    for variant, main_k in [("clean", int(main_budgets["clean"])), ("noise", int(main_budgets["noise"]))]:
        rd6 = load_v3_6class(variant, data_dir=v3_dir)
        all_4354 = eval_subset_lr(rd6.X_development[fit_idx], rd6.y_development[fit_idx], rd6.X_test, rd6.y_test, list(range(rd6.n_features)))
        rd6_fit = RadarData(
            X_development=rd6.X_development[fit_idx],
            y_development=rd6.y_development[fit_idx],
            X_test=rd6.X_test,
            y_test=rd6.y_test,
            domains=rd6.domains,
            original_feature_ids=rd6.original_feature_ids,
            feature_names=rd6.feature_names,
            metadata=dict(rd6.metadata),
        )

        runs_main = []
        for s in seeds:
            ev6 = CVMulticlassLREvaluator(rd6_fit, n_splits=3, redundancy_weight=0.30, seed=s)
            res = run_cd_grpo_fs(
                ev6,
                budget=main_k,
                iterations=int(cfg.get("iterations", 42)),
                group_size=int(cfg.get("group_size", 22)),
                local_swap_interval=8,
                local_swap_candidates=20,
                seed=s * 100 + main_k,
                device="cpu",
            )
            sub = sorted(res.best_subset)
            ev_t = eval_subset_lr(rd6.X_development[fit_idx], rd6.y_development[fit_idx], rd6.X_test, rd6.y_test, sub)
            red = compute_redundancy_stats(rd6.X_development[fit_idx], sub)
            cm = confusion_matrix(rd6.y_test, ev_t["pred"], labels=[1, 2, 3, 4, 5, 6]).tolist()
            pcf1 = [round(float(x), 4) for x in f1_score(rd6.y_test, ev_t["pred"], labels=[1, 2, 3, 4, 5, 6], average=None)]
            runs_main.append({
                "seed": s,
                "cv_acc": round(res.best_metrics.accuracy, 4),
                "cv_reward": round(res.best_metrics.reward, 4),
                "test_acc": ev_t["accuracy"],
                "macro_f1": ev_t["macro_f1"],
                "per_class_f1": pcf1,
                "confusion_matrix": cm,
                "redundancy": red,
                "selected_code_ids_0based": [int(rd6.original_feature_ids[i]) for i in sub],
                "elapsed_seconds": round(res.elapsed_seconds, 2),
            })
            print(
                f"  [E2 6-Class {variant} n={main_k} seed={s}] CV={res.best_metrics.accuracy*100:.2f}% -> "
                f"Test={ev_t['accuracy']*100:.2f}% MacroF1={ev_t['macro_f1']:.4f} Red={red['avg_abs_r']:.3f}",
                flush=True,
            )

        out["table_2_14"][variant] = {
            "budget": main_k,
            "all_features_4354": {"acc": all_4354["accuracy"], "macro_f1": all_4354["macro_f1"]},
            "cd_grpo_6class": {
                "test_acc": agg_stats([r["test_acc"] for r in runs_main]),
                "macro_f1": agg_stats([r["macro_f1"] for r in runs_main]),
                "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in runs_main]),
                "cv_selected_rep": max(runs_main, key=lambda r: r["cv_reward"]),
                "runs": runs_main,
            },
        }

        runs_15 = []
        for s in seeds:
            ev6 = CVMulticlassLREvaluator(rd6_fit, n_splits=3, redundancy_weight=0.35, seed=s)
            res15 = run_cd_grpo_fs(
                ev6,
                budget=redundancy_k,
                iterations=int(cfg.get("iterations", 42)),
                group_size=int(cfg.get("group_size", 22)),
                local_swap_interval=8,
                local_swap_candidates=20,
                seed=s * 100 + redundancy_k,
                device="cpu",
            )
            sub15 = sorted(res15.best_subset)
            ev15 = eval_subset_lr(rd6.X_development[fit_idx], rd6.y_development[fit_idx], rd6.X_test, rd6.y_test, sub15)
            red15 = compute_redundancy_stats(rd6.X_development, sub15)
            runs_15.append({
                "seed": s,
                "cv_reward": round(res15.best_metrics.reward, 4),
                "test_acc": ev15["accuracy"],
                "macro_f1": ev15["macro_f1"],
                "redundancy": red15,
                "selected_code_ids_0based": [int(rd6.original_feature_ids[i]) for i in sub15],
            })
            print(
                f"  [E3 6-Class {variant} n={redundancy_k} seed={s}] Acc={ev15['accuracy']*100:.2f}% | "
                f"avg|r|={red15['avg_abs_r']:.3f} | max|r|={red15['max_abs_r']:.3f} | |r|>0.8={red15['high_corr_gt08_pct']:.1f}%",
                flush=True,
            )

        out["tables_2_15_2_16_6class_n15"][variant] = {
            "test_acc": agg_stats([r["test_acc"] for r in runs_15]),
            "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in runs_15]),
            "max_abs_r": agg_stats([r["redundancy"]["max_abs_r"] for r in runs_15]),
            "high_corr_gt08_pct": agg_stats([r["redundancy"]["high_corr_gt08_pct"] for r in runs_15]),
            "cv_selected_rep": max(runs_15, key=lambda r: r["cv_reward"]),
            "runs": runs_15,
        }
        save_json(out_path, out)

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# E6: Environment Factor Slices & Table 2-13 Transfer
# ==============================================================================

def run_e6_env_slices(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    clean_file = out_dir / str(cfg.get("e1_clean_file", "e1_binary_clean.json"))
    noise_file = out_dir / str(cfg.get("e1_noise_file", "e1_binary_noise.json"))

    if not clean_file.is_file() or not noise_file.is_file():
        raise FileNotFoundError(
            f"E6 requires E1 results ({clean_file.name} and {noise_file.name}). "
            "Run configs/e1_binary_clean.json and configs/e1_binary_noise.json first."
        )

    s_c = json.loads(clean_file.read_text(encoding="utf-8"))
    s_n = json.loads(noise_file.read_text(encoding="utf-8"))

    e6: dict[str, Any] = {}
    for variant, shard, budget in [("clean", s_c, int(cfg.get("clean_budget", 10))), ("noise", s_n, int(cfg.get("noise_budget", 16)))]:
        rd, meta_info = load_v3_dataset(variant, data_dir=v3_dir)
        rep = shard["budgets"][str(budget)]["cd_grpo_fs"]["cv_selected_rep"]
        sub_rep = rep["selected_clean_indices"]
        pred_rep = eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, sub_rep)["pred"]
        pred_seeds = [
            eval_subset_lr(rd.X_development, rd.y_development, rd.X_test, rd.y_test, r["selected_clean_indices"])["pred"]
            for r in shard["budgets"][str(budget)]["cd_grpo_fs"]["runs"]
        ]

        factors = {
            "wave": (meta_info["wave_test"], [0.5, 3.0, 5.0, 7.0]),
            "angle": (meta_info["angle_test"], [10.0, 30.0, 50.0, 60.0]),
            "scr": (meta_info["scr_test"], [-18.0, -12.0, -6.0, 0.0, 6.0, 12.0]),
        }
        f_res = {}
        for fname, (arr, levels) in factors.items():
            slices = []
            rep_accs, mean_accs = [], []
            for lv in levels:
                m = np.isclose(arr, lv)
                n_s = int(m.sum())
                k_rep = int((pred_rep[m] == rd.y_test[m]).sum())
                lo, hi = wilson_ci(k_rep, n_s)
                a_rep = k_rep / float(n_s)
                s_accs = [float((p[m] == rd.y_test[m]).mean()) for p in pred_seeds]
                rep_accs.append(a_rep)
                mean_accs.append(float(np.mean(s_accs)))
                slices.append({
                    "level": lv,
                    "n": n_s,
                    "cv_rep": {"correct": k_rep, "acc": round(a_rep, 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4)},
                    "3seed_stats": agg_stats(s_accs),
                })
            f_res[fname] = {
                "cv_rep_range": [round(min(rep_accs), 4), round(max(rep_accs), 4)],
                "3seed_mean_range": [round(min(mean_accs), 4), round(max(mean_accs), 4)],
                "slices": slices,
            }
            print(
                f"  [E6 {variant:5s} {fname:5s}] rep={min(rep_accs)*100:.2f}%~{max(rep_accs)*100:.2f}% | "
                f"mean={min(mean_accs)*100:.2f}%~{max(mean_accs)*100:.2f}%",
                flush=True,
            )
        e6[variant] = {"budget": budget, "factors": f_res}

    # Table 2-13 Binary -> 6-Class Transfer
    rd6_c, rd6_n = load_v3_6class("clean", data_dir=v3_dir), load_v3_6class("noise", data_dir=v3_dir)
    t213 = {}
    for variant, rd6, shard, k in [("clean", rd6_c, s_c, 22), ("noise", rd6_n, s_n, 21)]:
        if str(k) not in shard.get("budgets", {}):
            continue
        runs_tr = []
        for r in shard["budgets"][str(k)]["cd_grpo_fs"]["runs"]:
            ev6 = eval_subset_lr(rd6.X_development, rd6.y_development, rd6.X_test, rd6.y_test, r["selected_clean_indices"])
            runs_tr.append({"seed": r["seed"], "acc": ev6["accuracy"], "macro_f1": ev6["macro_f1"]})
        t213[f"{variant}_n{k}"] = {
            "acc": agg_stats([x["acc"] for x in runs_tr]),
            "macro_f1": agg_stats([x["macro_f1"] for x in runs_tr]),
            "runs": runs_tr,
        }

    out_path = out_dir / str(cfg.get("output_filename", "e6_env_slices.json"))
    out = {
        "experiment": cfg.get("name", "e6_env_slices"),
        "e6_slices_table_2_18": e6,
        "table_2_13_transfer": t213,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(out_path, out)
    return out


# ==============================================================================
# E7 (Part 1): High/Low Sea-State Grouping (Table 2-20)
# ==============================================================================

def run_e7_seastate_high_low(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    out_path = out_dir / str(cfg.get("output_filename", "e7_seastate_high_low.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", "e7_seastate_high_low"),
        "clean_k10": {},
        "noise_k16": {},
    }

    # --- 1) Clean High/Low Sea-State (K=10) ---
    if cfg.get("run_clean", True):
        seeds_c = tuple(int(s) for s in cfg.get("clean_seeds", [0, 1, 2]))
        budget_c = int(cfg.get("clean_budget", 10))
        print(f"\n=== [E7 High/Low Sea-State] Clean K={budget_c} (seeds={seeds_c}) ===", flush=True)
        rd, meta = load_v3_dataset("clean", data_dir=v3_dir)
        tr_low, te_low = meta["wave_train"] <= 3.0, meta["wave_test"] <= 3.0
        tr_high, te_high = meta["wave_train"] >= 5.0, meta["wave_test"] >= 5.0
        rd_low = slice_radar_data(rd, tr_low, te_low, "clean_low")
        rd_high = slice_radar_data(rd, tr_high, te_high, "clean_high")

        all_idx = list(range(rd.n_features))
        all_low = eval_subset_lr(rd_low.X_development, rd_low.y_development, rd_low.X_test, rd_low.y_test, all_idx)["accuracy"]
        all_high = eval_subset_lr(rd_high.X_development, rd_high.y_development, rd_high.X_test, rd_high.y_test, all_idx)["accuracy"]

        ssc_runs, hd_runs, static_runs = [], [], []
        codes_2 = ["low_ss", "high_ss"]
        env_vecs_2 = [np.array([0.25, 1.0, 0.0], dtype=np.float32), np.array([0.85, 0.0, 1.0], dtype=np.float32)]

        for s in seeds_c:
            ev_low = CVBinaryLREvaluator(rd_low, n_splits=3, redundancy_weight=0.28, seed=s)
            ev_high = CVBinaryLREvaluator(rd_high, n_splits=3, redundancy_weight=0.28, seed=s)
            ev_glob = CVBinaryLREvaluator(rd, n_splits=3, redundancy_weight=0.28, seed=s)

            r_st = run_cd_grpo_fs(ev_glob, budget=budget_c, iterations=38, group_size=22, local_swap_interval=8, local_swap_candidates=18, seed=s * 50 + budget_c, device="cpu")
            sub_st = sorted(r_st.best_subset)
            st_l = eval_subset_lr(rd_low.X_development, rd_low.y_development, rd_low.X_test, rd_low.y_test, sub_st)["accuracy"]
            st_h = eval_subset_lr(rd_high.X_development, rd_high.y_development, rd_high.X_test, rd_high.y_test, sub_st)["accuracy"]
            static_runs.append({"seed": s, "low_acc": st_l, "high_acc": st_h, "mean_acc": round(0.5 * (st_l + st_h), 4), "subset": sub_st})

            r_ssc = run_ssc_grpo_fs(
                condition_codes=codes_2,
                env_vectors=env_vecs_2,
                evaluators={"low_ss": ev_low, "high_ss": ev_high},
                budget=budget_c,
                iterations=36,
                group_size=22,
                local_swap_interval=7,
                seed=s * 50 + 10,
                device="cpu",
            )
            sub_l = sorted(r_ssc.per_condition_subsets["low_ss"])
            sub_h = sorted(r_ssc.per_condition_subsets["high_ss"])
            a_l = eval_subset_lr(rd_low.X_development, rd_low.y_development, rd_low.X_test, rd_low.y_test, sub_l)["accuracy"]
            a_h = eval_subset_lr(rd_high.X_development, rd_high.y_development, rd_high.X_test, rd_high.y_test, sub_h)["accuracy"]
            ov = len(set(sub_l) & set(sub_h))
            red_l = compute_redundancy_stats(rd_low.X_development, sub_l)["avg_abs_r"]
            red_h = compute_redundancy_stats(rd_high.X_development, sub_h)["avg_abs_r"]
            cv_mean = 0.5 * (r_ssc.per_condition_metrics["low_ss"].reward + r_ssc.per_condition_metrics["high_ss"].reward)
            ssc_runs.append({
                "seed": s,
                "cv_reward_mean": round(float(cv_mean), 4),
                "low_acc": a_l,
                "high_acc": a_h,
                "mean_acc": round(0.5 * (a_l + a_h), 4),
                "overlap": ov,
                "low_red": red_l,
                "high_red": red_h,
                "low_code_ids": [int(rd.original_feature_ids[i]) for i in sub_l],
                "high_code_ids": [int(rd.original_feature_ids[i]) for i in sub_h],
                "low_domains": domain_dist_v3(sub_l, rd.domains),
                "high_domains": domain_dist_v3(sub_h, rd.domains),
            })

            r_hl = run_hd_marl_fs(ev_low, budget=budget_c, iterations=34, group_size=16, seed=s * 50 + 20, device="cpu")
            r_hh = run_hd_marl_fs(ev_high, budget=budget_c, iterations=34, group_size=16, seed=s * 50 + 21, device="cpu")
            sh_l, sh_h = sorted(r_hl.best_subset), sorted(r_hh.best_subset)
            hl_a = eval_subset_lr(rd_low.X_development, rd_low.y_development, rd_low.X_test, rd_low.y_test, sh_l)["accuracy"]
            hh_a = eval_subset_lr(rd_high.X_development, rd_high.y_development, rd_high.X_test, rd_high.y_test, sh_h)["accuracy"]
            hd_runs.append({"seed": s, "low_acc": hl_a, "high_acc": hh_a, "mean_acc": round(0.5 * (hl_a + hh_a), 4), "overlap": len(set(sh_l) & set(sh_h))})
            print(
                f"  [clean_k10 seed={s}] Static=({st_l*100:.2f}%/{st_h*100:.2f}%) | "
                f"SSC-HD-MARL=({hl_a*100:.2f}%/{hh_a*100:.2f}%) | "
                f"SSC-GRPO=({a_l*100:.2f}%/{a_h*100:.2f}%, ov={ov}/{budget_c})",
                flush=True,
            )

        out["clean_k10"] = {
            "all_features": {"low_acc": all_low, "high_acc": all_high, "mean_acc": round(0.5 * (all_low + all_high), 4)},
            "static_cd_grpo": {
                "low_acc": agg_stats([r["low_acc"] for r in static_runs]),
                "high_acc": agg_stats([r["high_acc"] for r in static_runs]),
                "mean_acc": agg_stats([r["mean_acc"] for r in static_runs]),
            },
            "ssc_hd_marl": {
                "low_acc": agg_stats([r["low_acc"] for r in hd_runs]),
                "high_acc": agg_stats([r["high_acc"] for r in hd_runs]),
                "mean_acc": agg_stats([r["mean_acc"] for r in hd_runs]),
                "overlap_per_seed": [r["overlap"] for r in hd_runs],
            },
            "ssc_grpo_fs": {
                "low_acc": agg_stats([r["low_acc"] for r in ssc_runs]),
                "high_acc": agg_stats([r["high_acc"] for r in ssc_runs]),
                "mean_acc": agg_stats([r["mean_acc"] for r in ssc_runs]),
                "overlap_per_seed": [r["overlap"] for r in ssc_runs],
                "cv_selected_rep": max(ssc_runs, key=lambda r: r["cv_reward_mean"]),
                "runs": ssc_runs,
            },
        }
        save_json(out_path, out)

    # --- 2) Noisy High/Low Sea-State (K=16) ---
    if cfg.get("run_noise", True):
        seed_n = int(cfg.get("noise_seed", 42))
        budget_n = int(cfg.get("noise_budget", 16))
        device_n = str(cfg.get("device", "auto"))
        print(f"\n=== [E7 High/Low Sea-State] Noise K={budget_n} (seed={seed_n}) ===", flush=True)
        rd, meta = load_v3_dataset("noise", data_dir=v3_dir)
        tr_low, te_low = meta["wave_train"] <= 3.0, meta["wave_test"] <= 3.0
        tr_high, te_high = meta["wave_train"] >= 5.0, meta["wave_test"] >= 5.0

        ev_low = SeaStateLREvaluator(slice_radar_data(rd, tr_low, te_low, "noise_low"), seed=seed_n)
        ev_high = SeaStateLREvaluator(slice_radar_data(rd, tr_high, te_high, "noise_high"), seed=seed_n)
        all_idx = list(range(rd.n_features))
        all_low = ev_low.evaluate_strict_test(all_idx)
        all_high = ev_high.evaluate_strict_test(all_idx)

        ev_global = SeaStateLREvaluator(rd, seed=seed_n)
        res_static = run_cd_grpo_fs(ev_global, budget=budget_n, iterations=26, group_size=18, seed=seed_n, device=device_n)
        st_low = ev_low.evaluate_strict_test(res_static.best_subset)
        st_high = ev_high.evaluate_strict_test(res_static.best_subset)

        codes_2 = ["low_ss", "high_ss"]
        env_vecs_2 = [np.array([0.25, 1.0, 0.0], dtype=np.float32), np.array([0.85, 0.0, 1.0], dtype=np.float32)]
        res_ssc2 = run_ssc_grpo_fs(
            condition_codes=codes_2,
            env_vectors=env_vecs_2,
            evaluators={"low_ss": ev_low, "high_ss": ev_high},
            budget=budget_n,
            iterations=int(cfg.get("noise_ssc_iterations", 32)),
            group_size=int(cfg.get("noise_ssc_group_size", 20)),
            local_swap_interval=int(cfg.get("noise_ssc_local_swap_interval", 6)),
            seed=seed_n,
            device=device_n,
        )
        m_low = res_ssc2.per_condition_metrics["low_ss"]
        m_high = res_ssc2.per_condition_metrics["high_ss"]
        sub_low = res_ssc2.per_condition_subsets["low_ss"]
        sub_high = res_ssc2.per_condition_subsets["high_ss"]
        overlap = len(set(sub_low) & set(sub_high))

        r_ml = run_hd_marl_fs(ev_low, budget=budget_n, iterations=24, group_size=14, seed=seed_n, device=device_n)
        r_mh = run_hd_marl_fs(ev_high, budget=budget_n, iterations=24, group_size=14, seed=seed_n + 1, device=device_n)

        out["noise_k16"] = {
            "budget": budget_n,
            "n_low_test": int(te_low.sum()),
            "n_high_test": int(te_high.sum()),
            "all_features": {"low_acc": round(all_low.accuracy, 4), "high_acc": round(all_high.accuracy, 4), "mean_acc": round(0.5 * (all_low.accuracy + all_high.accuracy), 4)},
            "static_cd_grpo": {"low_acc": round(st_low.accuracy, 4), "high_acc": round(st_high.accuracy, 4), "mean_acc": round(0.5 * (st_low.accuracy + st_high.accuracy), 4), "overlap": f"{budget_n}/{budget_n}"},
            "ssc_hd_marl": {
                "low_acc": round(r_ml.best_metrics.accuracy, 4),
                "high_acc": round(r_mh.best_metrics.accuracy, 4),
                "mean_acc": round(0.5 * (r_ml.best_metrics.accuracy + r_mh.best_metrics.accuracy), 4),
                "overlap": f"{len(set(r_ml.best_subset) & set(r_mh.best_subset))}/{budget_n}",
            },
            "ssc_grpo_fs": {
                "low_acc": round(m_low.accuracy, 4),
                "high_acc": round(m_high.accuracy, 4),
                "mean_acc": round(0.5 * (m_low.accuracy + m_high.accuracy), 4),
                "overlap": f"{overlap}/{budget_n}",
                "low_red": round(m_low.redundancy, 4),
                "high_red": round(m_high.redundancy, 4),
                "low_code_ids": [int(rd.original_feature_ids[i]) for i in sub_low],
                "high_code_ids": [int(rd.original_feature_ids[i]) for i in sub_high],
                "low_names": [str(rd.feature_names[i]) for i in sub_low],
                "high_names": [str(rd.feature_names[i]) for i in sub_high],
                "low_domains": domain_dist_v3(sub_low, rd.domains),
                "high_domains": domain_dist_v3(sub_high, rd.domains),
            },
        }
        print(
            f"  [noise_k16] Static=({st_low.accuracy*100:.2f}%/{st_high.accuracy*100:.2f}%) | "
            f"SSC-HD-MARL=({r_ml.best_metrics.accuracy*100:.2f}%/{r_mh.best_metrics.accuracy*100:.2f}%) | "
            f"SSC-GRPO=({m_low.accuracy*100:.2f}%/{m_high.accuracy*100:.2f}%, ov={overlap}/{budget_n})",
            flush=True,
        )

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# E7 (Part 2): Four-Level Effective Wave Height Adaptive RL (Table 2-21)
# ==============================================================================

def run_e7_seastate_4level(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    seed = int(cfg.get("seed", 42))
    budget_4 = int(cfg.get("budget", 16))
    device = str(cfg.get("device", "auto"))
    waves = [float(w) for w in cfg.get("waves", [0.5, 3.0, 5.0, 7.0])]
    w_codes = [f"Hs_{w:.1f}m" for w in waves]
    w_labels = ["H_s=0.5m (1-2级低海况)", "H_s=3.0m (3-4级中海况)", "H_s=5.0m (5级高海况)", "H_s=7.0m (6级极高海况)"]

    print(f"\n=== [E7 4-Level Wave Height Adaptive RL] Noise K={budget_4} (seed={seed}) ===", flush=True)
    rd_n, meta_n = load_v3_dataset("noise", data_dir=v3_dir)
    w_evs: dict[str, SeaStateLREvaluator] = {}
    for w, wc in zip(waves, w_codes):
        tr_m = np.isclose(meta_n["wave_train"], w)
        te_m = np.isclose(meta_n["wave_test"], w)
        w_evs[wc] = SeaStateLREvaluator(slice_radar_data(rd_n, tr_m, te_m, wc), seed=seed)

    env_vecs_4 = []
    for i, w in enumerate(waves):
        oh = np.zeros(4, dtype=np.float32)
        oh[i] = 1.0
        wind_u = 6.35 * np.sqrt(w)
        env_vecs_4.append(np.concatenate([[w / 7.0, wind_u / 17.0], oh]).astype(np.float32))

    ev_global_n = SeaStateLREvaluator(rd_n, seed=seed)
    trad_n = compute_traditional_rankings(ev_global_n, max_k=18, seed=seed)
    sf_n = single_feature_acc_ranking(ev_global_n.X_tr_scaled, ev_global_n.y_tr, seed=seed)

    methods_4: list[dict[str, Any]] = []

    def eval_static_4(name: str, cat: str, sub: list[int], tag: str = "固定子集") -> None:
        per_w = {}
        for wc in w_codes:
            m = w_evs[wc].evaluate_strict_test(sub)
            per_w[wc] = {"accuracy": round(m.accuracy, 4), "roc_auc": round(m.roc_auc, 4), "redundancy": round(m.redundancy, 4)}
        mean_acc = round(float(np.mean([per_w[wc]["accuracy"] for wc in w_codes])), 4)
        mean_auc = round(float(np.mean([per_w[wc]["roc_auc"] for wc in w_codes])), 4)
        mean_red = round(float(np.mean([per_w[wc]["redundancy"] for wc in w_codes])), 4)
        methods_4.append({"category": cat, "method": name, "adaptive_tag": tag, "per_wave": per_w, "mean_accuracy": mean_acc, "mean_auc": mean_auc, "mean_redundancy": mean_red})
        s_str = " | ".join(f"{wc}={per_w[wc]['accuracy']*100:.2f}%" for wc in w_codes)
        print(f"  {name:28s}: {s_str} | Mean={mean_acc*100:.2f}%", flush=True)

    eval_static_4(f"全特征逻辑回归 ({rd_n.n_features}维)", "全特征参照", list(range(rd_n.n_features)), "全量输入")
    for tn in ["MI Top-K", "F-test", "mRMR", "L1-Lasso", "RFE"]:
        eval_static_4(tn, "传统方法", trad_n[tn][:budget_4])
    eval_static_4("单特征准确率排序", "传统方法", sf_n[:budget_4])

    lm4 = run_legacy_marlfs_baseline(ev_global_n, budget=budget_4, steps=90, seed=seed)
    eval_static_4("MARLFS", "既有 RL 基线", lm4)
    lp4 = run_legacy_ppo_swap_baseline(ev_global_n, budget=budget_4, episodes=45, seed=seed)
    eval_static_4("GNN-PPO", "既有 RL 基线", lp4)

    res_st4 = run_cd_grpo_fs(ev_global_n, budget=budget_4, iterations=30, group_size=20, seed=seed, device=device)
    eval_static_4("Static CD-GRPO-FS", "静态 RL 消融", res_st4.best_subset)

    marl4_pw, marl4_subs = {}, {}
    for idx_w, wc in enumerate(w_codes):
        rm = run_hd_marl_fs(
            w_evs[wc],
            budget=budget_4,
            iterations=int(cfg.get("hd_iterations", 26)),
            group_size=int(cfg.get("hd_group_size", 14)),
            seed=seed + idx_w * 11,
            device=device,
        )
        marl4_subs[wc] = rm.best_subset
        mm = rm.best_metrics
        marl4_pw[wc] = {"accuracy": round(mm.accuracy, 4), "roc_auc": round(mm.roc_auc, 4), "redundancy": round(mm.redundancy, 4)}
    m4_mean = round(float(np.mean([marl4_pw[wc]["accuracy"] for wc in w_codes])), 4)
    methods_4.append({
        "category": "本文方法",
        "method": "SSC-HD-MARL-FS",
        "adaptive_tag": "海况自适应",
        "per_wave": marl4_pw,
        "mean_accuracy": m4_mean,
        "mean_auc": round(float(np.mean([marl4_pw[wc]["roc_auc"] for wc in w_codes])), 4),
        "mean_redundancy": round(float(np.mean([marl4_pw[wc]["redundancy"] for wc in w_codes])), 4),
        "domain_distributions": {wc: domain_dist_v3(marl4_subs[wc], rd_n.domains) for wc in w_codes},
    })
    print("  " + f"{'SSC-HD-MARL-FS':28s}: " + " | ".join(f"{wc}={marl4_pw[wc]['accuracy']*100:.2f}%" for wc in w_codes) + f" | Mean={m4_mean*100:.2f}%", flush=True)

    res_ssc4 = run_ssc_grpo_fs(
        condition_codes=w_codes,
        env_vectors=env_vecs_4,
        evaluators=w_evs,
        budget=budget_4,
        iterations=int(cfg.get("ssc_iterations", 34)),
        group_size=int(cfg.get("ssc_group_size", 22)),
        local_swap_interval=int(cfg.get("ssc_local_swap_interval", 6)),
        seed=seed,
        device=device,
    )
    ssc4_pw = {}
    for wc in w_codes:
        m = res_ssc4.per_condition_metrics[wc]
        ssc4_pw[wc] = {"accuracy": round(m.accuracy, 4), "roc_auc": round(m.roc_auc, 4), "redundancy": round(m.redundancy, 4)}
    s4_mean = round(float(np.mean([ssc4_pw[wc]["accuracy"] for wc in w_codes])), 4)
    methods_4.append({
        "category": "本文方法",
        "method": "SSC-GRPO-FS",
        "adaptive_tag": "海况条件策略",
        "per_wave": ssc4_pw,
        "mean_accuracy": s4_mean,
        "mean_auc": round(float(np.mean([ssc4_pw[wc]["roc_auc"] for wc in w_codes])), 4),
        "mean_redundancy": round(float(np.mean([ssc4_pw[wc]["redundancy"] for wc in w_codes])), 4),
        "selected_code_ids_0based": {wc: [int(rd_n.original_feature_ids[i]) for i in res_ssc4.per_condition_subsets[wc]] for wc in w_codes},
        "selected_feature_names": {wc: [str(rd_n.feature_names[i]) for i in res_ssc4.per_condition_subsets[wc]] for wc in w_codes},
        "domain_distributions": {wc: domain_dist_v3(res_ssc4.per_condition_subsets[wc], rd_n.domains) for wc in w_codes},
    })
    print("  " + f"{'SSC-GRPO-FS':28s}: " + " | ".join(f"{wc}={ssc4_pw[wc]['accuracy']*100:.2f}%" for wc in w_codes) + f" | Mean={s4_mean*100:.2f}%", flush=True)

    cross_mat = []
    for src in w_codes:
        sub = res_ssc4.per_condition_subsets[src]
        cross_mat.append([round(w_evs[dst].evaluate_strict_test(sub).accuracy, 4) for dst in w_codes])

    out_path = out_dir / str(cfg.get("output_filename", "e7_seastate_4level.json"))
    out = {
        "experiment": cfg.get("name", "e7_seastate_4level"),
        "budget": budget_4,
        "waves": waves,
        "wave_codes": w_codes,
        "wave_labels": w_labels,
        "methods": methods_4,
        "cross_wave_matrix": cross_mat,
        "ssc_history": res_ssc4.history,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(out_path, out)
    return out


# ==============================================================================
# E8: Deep MLP Classifier Comparison (Table 2-22)
# ==============================================================================

def run_e8_mlp(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None, device_str: str = "auto") -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    device = resolve_device(device_str)
    seeds = tuple(int(s) for s in cfg.get("rl_seeds", [0, 1, 2]))
    meta = np.load(v3_dir / "元数据" / "v3_metadata.npz", allow_pickle=True)
    y6_tr = meta["y6"][meta["train_idx"]].astype(np.int64)
    fit_idx, val_idx = get_fit_val_split(y6_tr)

    out_path = out_dir / str(cfg.get("output_filename", "e8_mlp_classifier.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", "e8_mlp_classifier"),
        "rl_seeds": list(seeds),
        "conditions": {},
    }

    conditions = cfg.get("conditions", [{"variant": "clean", "budget": 10}, {"variant": "noise", "budget": 10}, {"variant": "noise", "budget": 16}])
    for item in conditions:
        variant = str(item["variant"])
        budget = int(item["budget"])
        print(f"\n=== [E8 Deep MLP Classifier] {variant.upper()} K={budget} | Device={device} ===", flush=True)
        rd, _ = load_v3_dataset(variant, data_dir=v3_dir)
        y_tr01 = (rd.y_development > 0).astype(np.int64)
        y_te01 = (rd.y_test > 0).astype(np.int64)

        all_mlp = eval_subset_report_mlp_3seed(rd.X_development, y_tr01, rd.X_test, y_te01, list(range(rd.n_features)), fit_idx, val_idx, device=device)
        all_lr = eval_subset_lr(rd.X_development[fit_idx], rd.y_development[fit_idx], rd.X_test, rd.y_test, list(range(rd.n_features)))["accuracy"]

        rl_runs = []
        all_9_scores = []
        for s in seeds:
            ev = CUDABatchedMLPEvaluator(rd, y6_tr, fit_idx, val_idx, epochs=int(cfg.get("mlp_search_epochs", 38)), redundancy_weight=0.22, seed=s, device=str(device))
            res = run_cd_grpo_fs(
                ev,
                budget=budget,
                iterations=int(cfg.get("iterations", 34)),
                group_size=int(cfg.get("group_size", 24)),
                local_swap_interval=8,
                local_swap_candidates=16,
                seed=s * 100 + budget,
                device="cpu",
            )
            cands = res.diverse_elites[:3] if res.diverse_elites else [res.best_subset]
            best_c = None
            for cand in cands:
                c_s = sorted(cand)
                em = eval_subset_report_mlp_3seed(rd.X_development, y_tr01, rd.X_test, y_te01, c_s, fit_idx, val_idx, device=device)
                cv_a = float(ev.evaluate_subset(c_s).accuracy)
                if best_c is None or (em["val_mean"], cv_a) > (best_c["mlp"]["val_mean"], best_c["cv_acc"]):
                    best_c = {"subset": c_s, "mlp": em, "cv_acc": round(cv_a, 4)}

            sub = best_c["subset"]
            em = best_c["mlp"]
            lr_a = eval_subset_lr(rd.X_development[fit_idx], rd.y_development[fit_idx], rd.X_test, rd.y_test, sub)["accuracy"]
            red = compute_redundancy_stats(rd.X_development[fit_idx], sub)
            all_9_scores.extend(em["per_seed"])
            rl_runs.append({
                "rl_seed": s,
                "cv_acc": best_c["cv_acc"],
                "val_mlp_mean": em["val_mean"],
                "test_mlp": em,
                "test_lr_4354": lr_a,
                "redundancy": red,
                "selected_code_ids_0based": [int(rd.original_feature_ids[i]) for i in sub],
                "selected_feature_names": [str(rd.feature_names[i]) for i in sub],
                "elapsed_seconds": round(res.elapsed_seconds, 2),
            })
            print(
                f"  [E8 {variant} K={budget} rl_seed={s}] ValMLP={em['val_mean']*100:.2f}% -> "
                f"TestMLP={em['mean']*100:.2f}% +/- {em['std']*100:.2f}% | LR={lr_a*100:.2f}% | avg|r|={red['avg_abs_r']:.3f}",
                flush=True,
            )

        val_best_rl = max(rl_runs, key=lambda r: (r["val_mlp_mean"], r["cv_acc"]))
        out["conditions"][f"{variant}_K{budget}"] = {
            "all_features": {"lr_4354": all_lr, "mlp": all_mlp},
            "across_3_rl_seeds_mean": agg_stats([r["test_mlp"]["mean"] for r in rl_runs]),
            "across_9_runs_pooled": agg_stats(all_9_scores),
            "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in rl_runs]),
            "val_selected_rl_seed": val_best_rl,
            "rl_runs": rl_runs,
        }
        save_json(out_path, out)

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# E9: Common Input Benchmark (Table 2-24)
# ==============================================================================

def run_e9_common_input(cfg: dict[str, Any], out_dir: Path, data_dir: Path | None = None, device_str: str = "auto") -> dict[str, Any]:
    t0 = time.time()
    v3_dir = get_data_dir(data_dir)
    device = resolve_device(device_str)
    seeds = tuple(int(s) for s in cfg.get("rl_seeds", [0, 1, 2]))

    npz = np.load(v3_dir / "E9共同输入" / "features.npz", allow_pickle=True)
    tr_idx, te_idx = npz["train_idx"], npz["test_idx"]
    y6_all = npz["y6"].astype(np.int64)
    y_bin_all = np.where(y6_all <= 3, 1, -1).astype(np.int64)
    y_tr_bin, y_te_bin = y_bin_all[tr_idx], y_bin_all[te_idx]
    y_tr01, y_te01 = (y_tr_bin > 0).astype(np.int64), (y_te_bin > 0).astype(np.int64)
    y6_tr = y6_all[tr_idx]
    fit_idx, val_idx = get_fit_val_split(y6_tr)
    names_map = load_v3_feature_names(v3_dir)

    out_path = out_dir / str(cfg.get("output_filename", "e9_common_input.json"))
    out: dict[str, Any] = {
        "experiment": cfg.get("name", "e9_common_input"),
        "rl_seeds": list(seeds),
        "conditions": {},
    }

    cond_list = cfg.get(
        "conditions",
        [
            {"name": "clean", "matrix_key": "X_clean", "budget": 10},
            {"name": "noise", "matrix_key": "X_noise", "budget": 16},
        ],
    )
    for item in cond_list:
        cond_name = str(item["name"])
        mat_key = str(item["matrix_key"])
        budget = int(item["budget"])
        print(f"\n=== [E9 Common Input] {cond_name.upper()} K={budget} | Device={device} ===", flush=True)
        X_all = npz[mat_key].astype(np.float64)
        X_tr_raw, X_te_raw = X_all[tr_idx], X_all[te_idx]
        valid_raw0 = np.flatnonzero(X_tr_raw.std(axis=0) > 1e-12).astype(np.int64)
        rd = make_radar_data(X_tr_raw, y_tr_bin, X_te_raw, y_te_bin, valid_raw0, names_map)
        rd_fit_only = make_radar_data(X_tr_raw[fit_idx], y_tr_bin[fit_idx], X_tr_raw[val_idx], y_tr_bin[val_idx], valid_raw0, names_map)

        all_lr = eval_subset_lr(rd.X_development[fit_idx], y_tr_bin[fit_idx], rd.X_test, y_te_bin, list(range(rd.n_features)))["accuracy"]
        all_mlp = eval_subset_report_mlp_3seed(rd.X_development, y_tr01, rd.X_test, y_te01, list(range(rd.n_features)), fit_idx, val_idx, device=device)

        lr_runs = []
        for s in seeds:
            ev_lr = CVBinaryLREvaluator(rd_fit_only, n_splits=3, redundancy_weight=0.28, seed=s)
            res_lr = run_cd_grpo_fs(ev_lr, budget=budget, iterations=46, group_size=24, local_swap_interval=8, local_swap_candidates=20, seed=s * 100 + budget, device="cpu")
            sub = sorted(res_lr.best_subset)
            te_lr = eval_subset_lr(rd.X_development[fit_idx], y_tr_bin[fit_idx], rd.X_test, y_te_bin, sub)["accuracy"]
            te_mlp = eval_subset_report_mlp_3seed(rd.X_development, y_tr01, rd.X_test, y_te01, sub, fit_idx, val_idx, device=device)
            red = compute_redundancy_stats(rd.X_development[fit_idx], sub)
            lr_runs.append({
                "rl_seed": s,
                "cv_acc": round(res_lr.best_metrics.accuracy, 4),
                "cv_reward": round(res_lr.best_metrics.reward, 4),
                "test_lr": te_lr,
                "test_mlp": te_mlp,
                "redundancy": red,
                "selected_code_ids_0based": [int(rd.original_feature_ids[i]) for i in sub],
            })
            print(f"  [E9 {cond_name} LR-RL seed={s}] TestLR={te_lr*100:.2f}% | TestMLP={te_mlp['mean']*100:.2f}% | avg|r|={red['avg_abs_r']:.3f}", flush=True)

        mlp_runs = []
        all_9_scores = []
        for s in seeds:
            ev_m = CUDABatchedMLPEvaluator(rd, y6_tr, fit_idx, val_idx, epochs=38, redundancy_weight=0.22, seed=s, device=str(device))
            res_m = run_cd_grpo_fs(ev_m, budget=budget, iterations=34, group_size=24, local_swap_interval=8, local_swap_candidates=16, seed=s * 100 + 50 + budget, device="cpu")
            cands = res_m.diverse_elites[:3] if res_m.diverse_elites else [res_m.best_subset]
            best_c = None
            for cand in cands:
                c_s = sorted(cand)
                em = eval_subset_report_mlp_3seed(rd.X_development, y_tr01, rd.X_test, y_te01, c_s, fit_idx, val_idx, device=device)
                cv_a = float(ev_m.evaluate_subset(c_s).accuracy)
                if best_c is None or (em["val_mean"], cv_a) > (best_c["mlp"]["val_mean"], best_c["cv_acc"]):
                    best_c = {"subset": c_s, "mlp": em, "cv_acc": round(cv_a, 4)}
            sub = best_c["subset"]
            em = best_c["mlp"]
            te_lr = eval_subset_lr(rd.X_development[fit_idx], y_tr_bin[fit_idx], rd.X_test, y_te_bin, sub)["accuracy"]
            red = compute_redundancy_stats(rd.X_development[fit_idx], sub)
            all_9_scores.extend(em["per_seed"])
            mlp_runs.append({
                "rl_seed": s,
                "cv_acc": best_c["cv_acc"],
                "val_mlp_mean": em["val_mean"],
                "test_mlp": em,
                "test_lr": te_lr,
                "redundancy": red,
                "selected_code_ids_0based": [int(rd.original_feature_ids[i]) for i in sub],
            })
            print(
                f"  [E9 {cond_name} MLP-RL seed={s}] ValMLP={em['val_mean']*100:.2f}% -> "
                f"TestMLP={em['mean']*100:.2f}% +/- {em['std']*100:.2f}% | avg|r|={red['avg_abs_r']:.3f}",
                flush=True,
            )

        lr_p, mlp_p = count_params(budget)
        out["conditions"][cond_name] = {
            "budget": budget,
            "lr_params": lr_p,
            "mlp_params": mlp_p,
            "all_features": {"lr_4354": all_lr, "mlp": all_mlp},
            "cd_grpo_lr": {
                "test_lr": agg_stats([r["test_lr"] for r in lr_runs]),
                "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in lr_runs]),
                "cv_selected_rep": max(lr_runs, key=lambda r: r["cv_reward"]),
                "runs": lr_runs,
            },
            "cd_grpo_mlp": {
                "across_3_rl_seeds_mean": agg_stats([r["test_mlp"]["mean"] for r in mlp_runs]),
                "across_9_runs_pooled": agg_stats(all_9_scores),
                "avg_abs_r": agg_stats([r["redundancy"]["avg_abs_r"] for r in mlp_runs]),
                "val_selected_rl_seed": max(mlp_runs, key=lambda r: (r["val_mlp_mean"], r["cv_acc"])),
                "runs": mlp_runs,
            },
        }
        save_json(out_path, out)

    out["elapsed_seconds"] = round(time.time() - t0, 2)
    save_json(out_path, out)
    return out


# ==============================================================================
# Dispatcher
# ==============================================================================

def run_from_config(
    cfg_path: Path,
    *,
    out_dir: Path | None = None,
    data_dir: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    task = str(cfg["task"])
    target_out = out_dir or (PROJECT_ROOT / "results" / "runs")
    target_out.mkdir(parents=True, exist_ok=True)

    if task == "e1_binary":
        return run_e1_binary(cfg, target_out, data_dir=data_dir)
    if task == "e1_stability":
        return run_e1_stability(cfg, target_out, data_dir=data_dir)
    if task == "e2_e3_sixclass":
        return run_e2_e3_sixclass(cfg, target_out, data_dir=data_dir)
    if task == "e6_env_slices":
        return run_e6_env_slices(cfg, target_out, data_dir=data_dir)
    if task == "e7_seastate_high_low":
        if device != "auto" and "device" not in cfg:
            cfg = {**cfg, "device": device}
        return run_e7_seastate_high_low(cfg, target_out, data_dir=data_dir)
    if task == "e7_seastate_4level":
        if device != "auto" and "device" not in cfg:
            cfg = {**cfg, "device": device}
        return run_e7_seastate_4level(cfg, target_out, data_dir=data_dir)
    if task == "e8_mlp_classifier":
        return run_e8_mlp(cfg, target_out, data_dir=data_dir, device_str=device)
    if task == "e9_common_input":
        return run_e9_common_input(cfg, target_out, data_dir=data_dir, device_str=device)
    raise ValueError(f"Unknown experiment task: {task}")
