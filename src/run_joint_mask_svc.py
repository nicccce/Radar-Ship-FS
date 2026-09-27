#!/usr/bin/env python3
"""09B route E: source-train-only SVC grid and conditional joint search."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import time
from pathlib import Path

import numpy as np

import run_block_rewrite as base
from run_variable_k_rl import old_checkpoint, old_run

CONFIG = Path("configs/v16n/joint_mask_svc_v1.toml")
BASE_C, BASE_G = 1.0, 1.0 / 65.0


def split_id(data):
    h = hashlib.sha256()
    h.update(np.asarray(data.final_ids, dtype=np.int32).tobytes())
    for split in data.inner_folds:
        for part in ("fit", "held_out"):
            h.update(np.asarray(split[part], dtype=np.int32).tobytes())
    return f"outer-{data.fold}-inner-{h.hexdigest()[:16]}"


class ParametricSVCScorer:
    """Physical inner fits are charged once per (mask,C,gamma,split-id)."""

    def __init__(self, raw, labels, data):
        self.raw, self.labels, self.data = raw, labels, data
        self.split_id = split_id(data)
        self.cache = {}
        self.requests = 0
        self.hits = 0
        self.fits = 0
        self.fit_seconds = 0.0

    def key(self, mask, C, gamma):
        mask = tuple(sorted(int(i) for i in mask))
        if not mask or mask[0] < 0 or mask[-1] >= len(self.data.final_ids) or len(set(mask)) != len(mask):
            raise ValueError("invalid clean mask")
        if C <= 0 or gamma <= 0:
            raise ValueError("SVC hyperparameters must be positive")
        return mask, float(C), float(gamma), self.split_id

    def score(self, mask, C, gamma):
        key = self.key(mask, C, gamma)
        self.requests += 1
        if key not in self.cache:
            result = base.SVCScorer.score_one(
                self.raw,
                self.labels,
                self.data.final_ids,
                key[0],
                self.data.inner_folds,
                C=key[1],
                gamma=key[2],
            )
            self.cache[key] = result
            self.fits += result["classifier_fit_count"]
            self.fit_seconds += result["fit_seconds"]
        else:
            self.hits += 1
        return self.cache[key]

    def costs(self):
        return dict(
            requests=self.requests,
            unique=len(self.cache),
            cache_hits=self.hits,
            physical_svc_fits=self.fits,
            fit_seconds=self.fit_seconds,
        )


def grid(mask, config):
    k = len(mask)
    gammas = list(dict.fromkeys([factor / k for factor in config["scorer"]["gamma_factors"]] + [BASE_G]))
    return list(itertools.product(config["scorer"]["C_grid"], gammas))


def point(mask, C, gamma, score, data, gamma_name=None):
    return dict(
        **base.subset_payload(mask, data),
        K=len(mask),
        C=C,
        gamma=gamma,
        gamma_name=gamma_name,
        inner_bacc=score["objective"],
        inner_accuracy=score["accuracy"],
    )


def winner(rows):
    return min(
        rows,
        key=lambda r: (
            -r["inner_bacc"],
            -r["inner_accuracy"],
            r["selected_original_feature_ids_1based"],
            r["C"],
            r["gamma"],
        ),
    )


def frozen_masks(data, fold, seed):
    old = base.read_json(old_run(fold, seed))["endpoints"]["main"]
    masks = dict(
        mi32=data.mi32,
        old_08b_k32=tuple(old["selected_clean_indices_0based"]),
        all65=tuple(range(len(data.final_ids))),
    )
    assert len(masks["mi32"]) == len(masks["old_08b_k32"]) == 32
    assert len(masks["all65"]) == 65
    return masks, base.sha256(old_checkpoint(fold, seed))


def run_grid_case(raw, labels, data, config, fold, seed, root, smoke=False):
    out = root / ("smoke" if smoke else "cases") / f"fold-{fold}-seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    masks, checkpoint_hash = frozen_masks(data, fold, seed)
    scorer = ParametricSVCScorer(raw, labels, data)
    rows = []
    selected = {}
    for name, mask in masks.items():
        choices = []
        for C, gamma in grid(mask, config):
            result = scorer.score(mask, C, gamma)
            row = dict(mask_name=name, **point(mask, C, gamma, result, data))
            rows.append(row)
            choices.append(row)
        selected[name] = winner(choices).copy()
        baseline_score = scorer.score(mask, BASE_C, BASE_G)
        selected[name]["baseline_inner_bacc"] = baseline_score["objective"]
        selected[name]["baseline_inner_accuracy"] = baseline_score["accuracy"]
        selected[name]["inner_gain_pp"] = 100 * (selected[name]["inner_bacc"] - baseline_score["objective"])
    # No outer-validation rows are passed to any scorer before all grid choices freeze.
    assert scorer.fits == 3 * len(scorer.cache)
    for name, row in selected.items():
        mask = masks[name]
        row["outer"] = base.endpoint_metrics(raw, labels, data, mask, C=row["C"], gamma=row["gamma"])
        row["baseline_outer"] = base.endpoint_metrics(raw, labels, data, mask, C=BASE_C, gamma=BASE_G)
        row["outer_gain_pp"] = 100 * (
            row["outer"]["balanced_accuracy"] - row["baseline_outer"]["balanced_accuracy"]
        )
    case = dict(
        fold=fold,
        seed=seed,
        split_id=scorer.split_id,
        checkpoint_sha256=checkpoint_hash,
        grid=rows,
        selected=selected,
        costs=scorer.costs(),
        outer_fits=6,
        outer_calls_during_selection=0,
        source_test_open_count=0,
    )
    base.write_json(out / "case.json", case)
    base.write_csv(out / "grid.csv", rows)
    return case


def grid_report(root, config):
    cases = [
        base.read_json(root / "cases" / f"fold-{f}-seed-{s}" / "case.json")
        for f in config["experiment"]["outer_folds"]
        for s in config["experiment"]["seeds"]
    ]
    rows = []
    for case in cases:
        for name, p in case["selected"].items():
            rows.append(
                dict(
                    fold=case["fold"],
                    seed=case["seed"],
                    mask_name=name,
                    K=p["K"],
                    mask=p["selected_clean_indices_0based"],
                    C=p["C"],
                    gamma=p["gamma"],
                    inner_bacc=p["inner_bacc"],
                    inner_accuracy=p["inner_accuracy"],
                    baseline_inner_bacc=p["baseline_inner_bacc"],
                    inner_gain_pp=p["inner_gain_pp"],
                    outer_bacc=p["outer"]["balanced_accuracy"],
                    outer_accuracy=p["outer"]["accuracy"],
                    baseline_outer_bacc=p["baseline_outer"]["balanced_accuracy"],
                    baseline_outer_accuracy=p["baseline_outer"]["accuracy"],
                    outer_gain_pp=p["outer_gain_pp"],
                    physical_svc_fits=case["costs"]["physical_svc_fits"],
                )
            )
    base.write_csv(root / "grid_endpoints.csv", rows)
    systems = []
    for case in cases:
        chosen = winner(list(case["selected"].values()))
        systems.append(
            {
                "fold": case["fold"],
                "seed": case["seed"],
                "mask_name": chosen["mask_name"],
                "K": chosen["K"],
                "C": chosen["C"],
                "gamma": chosen["gamma"],
                "mask": chosen["selected_clean_indices_0based"],
                "inner_bacc": chosen["inner_bacc"],
                "outer_bacc": chosen["outer"]["balanced_accuracy"],
                "outer_accuracy": chosen["outer"]["accuracy"],
            }
        )
    base.write_csv(root / "grid_system.csv", systems)
    by_fold = []
    for fold in config["experiment"]["outer_folds"]:
        part = [r for r in rows if r["fold"] == fold]
        by_fold.append(
            dict(
                fold=fold,
                mean_inner_gain_pp=float(np.mean([r["inner_gain_pp"] for r in part])),
                max_inner_gain_pp=max(r["inner_gain_pp"] for r in part),
                mean_outer_gain_pp=float(np.mean([r["outer_gain_pp"] for r in part])),
            )
        )
    result = dict(
        cases=len(cases),
        grid_system_mean_outer_bacc=float(np.mean([r["outer_bacc"] for r in systems])),
        by_fold=by_fold,
        total_inner_fits=sum(c["costs"]["physical_svc_fits"] for c in cases),
        total_outer_fits=sum(c["outer_fits"] for c in cases),
    )
    base.write_json(root / "grid_summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("smoke", "grid", "report", "joint-smoke", "joint", "joint-report"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    config = base.load_config(args.config)
    root = Path(config["output"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    base.write_json(root / "config.json", dict(config=config, config_sha256=base.sha256(args.config)))
    if args.stage == "report":
        print(grid_report(root, config))
        return
    if args.stage == "joint-report":
        from joint_mask_svc_search import report

        print(report(root, config))
        return
    raw, labels = base.load_train(config)
    if args.stage.startswith("joint"):
        from joint_mask_svc_search import report as joint_report
        from joint_mask_svc_search import run_case as run_joint_case

        if any(
            x["max_inner_gain_pp"] < float(config["joint"]["min_inner_headroom_pp"])
            for x in grid_report(root, config)["by_fold"]
        ):
            raise RuntimeError("joint search gate failed: no >=0.2 pp inner gain in both folds")
    folds = (
        config["experiment"]["outer_folds"][:1]
        if args.stage in ("smoke", "joint-smoke")
        else config["experiment"]["outer_folds"]
    )
    for fold in folds:
        data = base.prepare_fold(raw, labels, config, int(fold), root)
        seeds = (
            config["experiment"]["seeds"][:1]
            if args.stage in ("smoke", "joint-smoke")
            else config["experiment"]["seeds"]
        )
        for seed in seeds:
            folder = {
                "smoke": "smoke",
                "grid": "cases",
                "joint-smoke": "joint_smoke",
                "joint": "joint_cases",
            }[args.stage]
            out = root / folder / f"fold-{fold}-seed-{seed}" / "case.json"
            if out.exists():
                continue
            started = time.perf_counter()
            print(f"{args.stage}: fold={fold} seed={seed}", flush=True)
            if args.stage.startswith("joint"):
                case = run_joint_case(
                    raw, labels, data, config, int(fold), int(seed), root, args.stage == "joint-smoke"
                )
                print(
                    f"  joint {case['total_search_fits']} search fits, {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
            else:
                case = run_grid_case(
                    raw, labels, data, config, int(fold), int(seed), root, args.stage == "smoke"
                )
                print(
                    f"  grid {case['costs']['physical_svc_fits']} fits, {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    if args.stage == "grid":
        print(grid_report(root, config))
    if args.stage == "joint":
        print(joint_report(root, config))


if __name__ == "__main__":
    main()
