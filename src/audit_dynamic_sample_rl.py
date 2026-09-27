#!/usr/bin/env python3
"""Validate and summarize frozen 09B route B case artifacts."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/dynamic_sample_rl_v1"
REPORT = ROOT / "documents/research-plan/09b-dynamic-sample-rl-v1-results.md"
METHODS = ("rl", "fixed_k32", "supervised_gate", "confidence_gate", "random_acquisition")


def pct(value):
    return f"{100 * value:.2f}%"


def main():
    case_files = sorted((BASE / "cases").glob("fold-*-seed-*/result.json"))
    assert len(case_files) == 4, f"expected 4 cases, got {len(case_files)}"
    results = []
    curves = []
    budget_curves = []
    for result_file in case_files:
        result = json.loads(result_file.read_text())
        with (result_file.parent / "samples.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        fold, seed = result["fold"], result["seed"]
        assert len(rows) == result["outer_validation_rows"]
        assert result["outer_used_during_training"] is False
        assert result["hidden_value_invariance"] is True
        assert result["oof_coverage"] == result["outer_train_rows"]
        assert result["min_rl_decisions_outer"] >= 2
        context = json.loads((ROOT / f"experiments/k32_reward_robustness_v1/contexts/outer-fold-{fold}.json").read_text())
        train = set(context["outer_train_rows"])
        valid = set(context["outer_validation_rows"])
        actual = [int(row["source_train_row"]) for row in rows]
        assert not (train & valid)
        assert set(actual) == valid and len(set(actual)) == len(actual)
        y = np.asarray([int(row["true_label"]) for row in rows])
        for method in METHODS:
            pred = np.asarray([int(row[f"{method}_prediction"]) for row in rows])
            k = np.asarray([int(row[f"{method}_k"]) for row in rows])
            state = np.asarray([int(row[f"{method}_state"]) for row in rows])
            assert np.all(k == 8 + 8 * np.asarray([int(s).bit_count() for s in state]))
            assert np.all((k >= 8) & (k <= 64))
            assert abs(balanced_accuracy_score(y, pred) - result["methods"][method]["balanced_accuracy"]) < 1e-12
            assert abs(accuracy_score(y, pred) - result["methods"][method]["accuracy"]) < 1e-12
            assert abs(k.mean() - result["methods"][method]["mean_k"]) < 1e-12
            if method == "rl":
                assert min(int(row["rl_decisions"]) for row in rows) >= 2
                for kval in sorted(set(k)):
                    use = k == kval
                    classes = set(y[use])
                    curves.append({"fold": fold, "seed": seed, "method": method,
                                   "realized_k": int(kval), "n": int(use.sum()),
                                   "bacc": float(balanced_accuracy_score(y[use], pred[use]))
                                   if classes == {-1, 1} else None,
                                   "accuracy": float(accuracy_score(y[use], pred[use]))})
        assert (result_file.parent / "frozen_models.pt").is_file()
        for point in result["budget_curve"]:
            cap = int(point["max_k"])
            pred = np.asarray([int(row[f"rl_cap_{cap}_prediction"]) for row in rows])
            k = np.asarray([int(row[f"rl_cap_{cap}_k"]) for row in rows])
            assert np.all(k <= cap)
            assert abs(balanced_accuracy_score(y, pred) - point["balanced_accuracy"]) < 1e-12
            assert abs(accuracy_score(y, pred) - point["accuracy"]) < 1e-12
            assert abs(k.mean() - point["mean_k"]) < 1e-12
            budget_curves.append({"fold": fold, "seed": seed, "max_k": cap,
                                  "mean_k": float(k.mean()), "bacc": point["balanced_accuracy"],
                                  "accuracy": point["accuracy"]})
        for method, delta in result["paired_bacc"].items():
            assert abs(delta - (result["methods"]["rl"]["balanced_accuracy"]
                                 - result["methods"][method]["balanced_accuracy"])) < 1e-12
        results.append(result)
    with (BASE / "paired.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "seed", "control", "rl_minus_control_bacc_pp"])
        writer.writeheader()
        for result in results:
            for control, difference in result["paired_bacc"].items():
                writer.writerow({"fold": result["fold"], "seed": result["seed"],
                                 "control": control, "rl_minus_control_bacc_pp": 100 * difference})
    # Fold means are averaged across two seeds, then the two development folds are equal-weighted.
    means = {method: {key: float(np.mean([r["methods"][method][key] for r in results]))
                      for key in ("balanced_accuracy", "accuracy", "mean_k", "p10_k", "p50_k", "p90_k")}
             for method in results[0]["methods"]}
    strongest = max((m for m in METHODS if m != "rl"),
                    key=lambda m: means[m]["balanced_accuracy"])
    summary = {"cases": len(results), "folds": [0, 1],
               "seeds": [2026092501, 2026092502], "means": means,
               "strongest_shared_classifier_control": strongest,
               "rl_minus_strongest_control_bacc_pp": 100 * (means["rl"]["balanced_accuracy"]
                                                                - means[strongest]["balanced_accuracy"]),
               "total_classifier_fits": sum(r["costs"]["classifier_fits"] for r in results),
               "total_svc_fits": sum(r["costs"]["svc_fits"] for r in results),
               "total_policy_updates": sum(r["costs"]["policy"].get("total_sweep_updates",
                                                       r["costs"]["policy"]["updates"]) for r in results),
               "total_wall_seconds": sum(r["costs"]["wall_seconds"] for r in results)}
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (BASE / "realized_k_curve.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=curves[0].keys())
        writer.writeheader()
        writer.writerows(curves)
    with (BASE / "budget_curve.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=budget_curves[0].keys())
        writer.writeheader()
        writer.writerows(budget_curves)
    lines = ["# 09B 路线 B：逐样本动态选择与停止（开发 pilot）", "",
             "日期：2026-09-23。只使用 source-train。fold 0/1 × seed 2026092501/2026092502。两折均已用于开发，结果不是独立确认。", "",
             "## 结论", "",
             f"修订后 RL 平均 K={means['rl']['mean_k']:.2f}，outer BAcc={pct(means['rl']['balanced_accuracy'])}，"
             f"Accuracy={pct(means['rl']['accuracy'])}。同一共享分类器上最强简单对照为 {strongest}，"
             f"BAcc={pct(means[strongest]['balanced_accuracy'])}，配对均值差"
             f"{summary['rl_minus_strongest_control_bacc_pp']:+.2f} pp。", "",
             "初版固定成本系数 0.012 导致四个 case 的训练内与 outer RL 均在 K24 停止。"
             "依计划只修订一次：在各 case outer-train 内用交叉拟合预测，从预设成本系数网格"
             "[-0.002, 0, 0.0015, 0.003, 0.006, 0.012] 选 OOF 平均 K 最接近 32 的策略；"
             "平手以 OOF BAcc 决定。初版原始产物保留在 cases_initial。"
             "修订后 fold0 两个 seed 接近 K32，fold1 两个 seed 仍固定 K24；"
             "训练内网格在 fold1 只出现 K24 或 K64，因此平均 K 目标未全面达到。", "",
             "## 协议与隔离", "",
             "每个 outer-train 单独重算 65 维清洗映射与 MI 排名。同折统一公开 MI K8，"
             "其余按 MI 顺序组成七个预定义 K8 组（最多 K64，剩余一列不在动作空间）。"
             "策略 observation 为已公开数值、mask、显式缺失指示、共享分类器两类概率和步数。"
             "未获取值严格乘 mask 为零。actor-critic 序贯训练，至少两次获取决策后才允许 STOP；"
             "终局回报为类别加权的留出 log 概率减 K 成本。每个 outer-train 内 2-fold 分类器"
             "只预测对应 held-out 样本以训练策略和监督 gate；完整 outer-train 另训同架构分类器"
             "用于全部共享分类器 outer 对照。outer-validation 仅在策略、gate、阈值冻结后读取。", "",
             "随机获取臂取三个不同的 K8 组，成本固定 K32。监督 gate 与置信度 gate 按 MI 组顺序获取；"
             "置信阈值只在 OOF 上选接近 K32。固定 K32 使用前三个组。旧 RBF-SVC 的 MI K32、"
             "08B K32 和 All65 是系统参照，分类器架构不同。没有场景或环境标签。", "",
             "## Outer case 结果", "",
             "| fold | seed | RL BAcc / Acc / K均值 [p10,p50,p90] | 固定K32 | 监督gate | 置信gate | 随机获取 | 旧08B SVC K32 | SVC All65 | RL−最强共享对照 |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        m = r["methods"]
        strongest_case = max((m[name]["balanced_accuracy"] for name in METHODS if name != "rl"))
        lines.append(f"| {r['fold']} | {r['seed']} | {pct(m['rl']['balanced_accuracy'])} / "
                     f"{pct(m['rl']['accuracy'])} / {m['rl']['mean_k']:.1f} "
                     f"[{m['rl']['p10_k']:.0f},{m['rl']['p50_k']:.0f},{m['rl']['p90_k']:.0f}] | "
                     f"{pct(m['fixed_k32']['balanced_accuracy'])} | "
                     f"{pct(m['supervised_gate']['balanced_accuracy'])} | "
                     f"{pct(m['confidence_gate']['balanced_accuracy'])} | "
                     f"{pct(m['random_acquisition']['balanced_accuracy'])} | "
                     f"{pct(m['svc_08b_k32']['balanced_accuracy'])} | "
                     f"{pct(m['svc_all65']['balanced_accuracy'])} | "
                     f"{100 * (m['rl']['balanced_accuracy'] - strongest_case):+.2f} pp |")
    lines += ["", "四 case 等权均值："]
    for name in METHODS + ("svc_mi32", "svc_08b_k32", "svc_all65"):
        m = means[name]
        lines.append(f"- {name}: BAcc {pct(m['balanced_accuracy'])}，Accuracy {pct(m['accuracy'])}，平均 K {m['mean_k']:.2f}。")
    lines += ["", "## 训练内成本与曲线", "",
              f"四 case 共训练共享分类器 {summary['total_classifier_fits']} 次（每 case 两个交叉拟合、一个全训练），"
              f"系统参照 SVC {summary['total_svc_fits']} 次；成本系数搜索共 {summary['total_policy_updates']} 次 actor-critic 更新，"
              f"case 墙钟合计 {summary['total_wall_seconds']:.1f} 秒。逐 case 训练秒数、所选系数、"
              "OOF BAcc 与 K 可在 result.json 查看。", "",
              "下表通过对同一冻结 RL 策略施加预定最大 K 截止值，得到 outer 平均 K–BAcc 曲线。"
              "这些点只用于描述成本，不用 outer 重新选择策略或截止值。逐样本 cap 预测已保存。", "",
              "| fold | seed | K上限 | 实际平均K | BAcc | Accuracy |",
              "|---:|---:|---:|---:|---:|---:|"]
    for point in budget_curves:
        lines.append(f"| {point['fold']} | {point['seed']} | {point['max_k']} | "
                     f"{point['mean_k']:.2f} | {pct(point['bacc'])} | {pct(point['accuracy'])} |")
    lines += ["", "下表为 RL **实际停在该 K 的样本条件 BAcc**；不同 K 行的样本难度不同，"
              "不能据此挑 outer K。", "",
              "| fold | seed | 实际 K | 样本数 | 条件 BAcc |",
              "|---:|---:|---:|---:|---:|"]
    for curve in curves:
        lines.append(f"| {curve['fold']} | {curve['seed']} | {curve['realized_k']} | "
                     f"{curve['n']} | {pct(curve['bacc']) if curve['bacc'] is not None else 'N/A（单类）'} |")
    lines += ["", "## 验证与解释边界", "",
              "one-case smoke 使用 fold0/seed2026092501 的真实数据和短训练，确认隐藏列扰动不改变"
              "策略与分类器输入、每个 outer-train 样本仅有一次 held-out 分类预测、outer 行与训练行无交集、"
              "outer 训练期零调用。四个正式 case 的逐样本记录经独立汇总脚本重算 BAcc、Accuracy、K、"
              "配对差值与行集合，均通过。", "",
              "当前数据没有可用的场景/环境标签；结果只检验样本条件化。"
              "若部署时 65 维已一次性计算，K 表示动态推理或动态 mask 的使用维度，"
              "不代表传感器测量节约。两折已经用于开发，且没有可核实的 scene-disjoint 划分；"
              "不把四个 seed case 当四次独立泛化检验。", "",
              "复现：`/root/miniconda/envs/dl-lab/bin/python src/run_dynamic_sample_rl.py`；"
              "审计：`/root/miniconda/envs/dl-lab/bin/python src/audit_dynamic_sample_rl.py`。"
              "独立配置包含 source-train SHA-256 与 frozen outer partition SHA-256；"
              "原始配置、首版配置、每 case JSON、逐样本 CSV、配对差值 CSV、"
              "预算曲线 CSV、冻结模型权重与标准化参数位于"
              " `experiments/dynamic_sample_rl_v1/`。", ""]
    REPORT.write_text("\n".join(lines))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
