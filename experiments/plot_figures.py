"""Generate publication figures for Section 2.2.5 experimental validation."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "figures"
FONT_PATH = PROJECT_ROOT / "data" / "fonts" / "SourceHanSansCN-Normal.otf"


def configure_font() -> None:
    if FONT_PATH.is_file():
        fm.fontManager.addfont(str(FONT_PATH))
        prop = fm.FontProperties(fname=str(FONT_PATH))
        plt.rcParams["font.sans-serif"] = [prop.get_name(), "SimHei", "Microsoft YaHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["savefig.dpi"] = 300


def plot_fig1_global() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.7), gridspec_kw={"wspace": 0.20})

    clean_k = [10, 15, 17, 19, 22]
    clean_data = {
        "MI Top-K": [82.21, 92.00, 93.73, 94.07, 96.09],
        "单特征准确率排序": [93.01, 94.17, 94.31, 94.36, 94.41],
        "L1-Lasso": [98.12, 99.13, 99.13, 99.23, 99.28],
        "RFE": [98.94, 98.94, 99.08, 99.23, 99.18],
        "MARLFS": [96.62, 94.65, 96.53, 97.93, 98.12],
        "GNN-PPO": [96.62, 96.91, 97.49, 98.55, 97.73],
        "DFS": [95.32, 98.07, 98.36, 98.46, 98.36],
        "HD-MARL-FS": [98.75, 98.60, 98.94, 98.89, 99.23],
        "CD-GRPO-FS": [98.51, 98.79, 98.84, 99.18, 99.13],
    }

    noise_k = [6, 10, 12, 16, 23]
    noise_data = {
        "MI Top-K": [78.83, 78.74, 78.83, 78.11, 86.02],
        "单特征准确率排序": [78.54, 78.45, 78.06, 78.06, 87.32],
        "L1-Lasso": [85.15, 85.82, 85.54, 87.13, 87.22],
        "RFE": [85.54, 86.26, 86.16, 87.70, 87.08],
        "MARLFS": [84.14, 85.39, 85.63, 86.07, 87.51],
        "GNN-PPO": [78.16, 85.20, 85.54, 86.69, 86.69],
        "DFS": [83.37, 84.67, 87.32, 87.51, 86.89],
        "HD-MARL-FS": [87.13, 87.75, 87.70, 87.32, 87.08],
        "CD-GRPO-FS": [87.46, 87.56, 87.75, 87.80, 87.95],
    }

    styles = [
        ("MI Top-K", "#E377C2", "d", ":", 1.4, 4.8, 2),
        ("单特征准确率排序", "#17BECF", "<", "-.", 1.6, 5.2, 3),
        ("L1-Lasso", "#2CA02C", "v", "--", 1.5, 5.0, 4),
        ("RFE", "#9467BD", "D", "--", 1.5, 4.8, 4),
        ("MARLFS", "#BCBD22", "X", ":", 1.5, 5.0, 3),
        ("GNN-PPO", "#8C564B", "P", ":", 1.5, 5.0, 3),
        ("DFS", "#1F77B4", "^", "-", 2.2, 6.8, 8),
        ("HD-MARL-FS", "#FF7F0E", "s", "-", 2.3, 6.2, 9),
        ("CD-GRPO-FS", "#D62728", "o", "-", 2.6, 7.0, 10),
    ]

    for ax, ks, data, all_acc, title, ylim in [
        (axes[0], clean_k, clean_data, 99.13, "(a) 干净仿真数据（74 维有效特征）", (81.0, 100.6)),
        (axes[1], noise_k, noise_data, 87.51, "(b) 含噪仿真数据（73 维有效特征）", (76.0, 90.0)),
    ]:
        ax.axhline(all_acc, color="#222222", ls="-.", lw=1.6, label="全特征逻辑回归", zorder=6)
        for name, col, mk, ls, lw, ms, z in styles:
            ys = data[name]
            ax.plot(ks, ys, label=name, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, zorder=z)
            if name == "CD-GRPO-FS":
                for idx, (x, y) in enumerate(zip(ks, ys)):
                    dy = 8 if not (title.startswith("(a)") and idx == 0) else 10
                    ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, dy),
                                ha="center", fontsize=8.0, fontweight="bold", color="#99000D")
            elif name == "DFS":
                for idx, (x, y) in enumerate(zip(ks, ys)):
                    dy = -14 if not (title.startswith("(b)") and idx == 4) else -15
                    ax.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, dy),
                                ha="center", fontsize=7.6, color="#1F77B4",
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6), zorder=11)
        ax.set_title(title, fontsize=11.8, fontweight="bold", pad=10)
        ax.set_xlabel("特征数量 $K$", fontsize=10.5)
        ax.set_ylabel("测试准确率 (%)", fontsize=10.5)
        ax.set_xticks(ks)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, facecolor="#FAFAFA", fontsize=8.8, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle("干净与含噪仿真数据全局二分类多方法准确率对比", fontsize=13.2, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.18, wspace=0.20)
    p = OUT_DIR / "fig_v3_1_global_vs_dfs.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_fig2_e7_high_low() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"wspace": 0.22})

    methods = [
        ("全特征", "#555555"),
        ("单特征准确率排序", "#17BECF"),
        ("Static CD-GRPO-FS", "#7F7F7F"),
        ("DFS", "#1F77B4"),
        ("SSC-HD-MARL-FS", "#FF7F0E"),
        ("SSC-GRPO-FS", "#D62728"),
    ]
    clean_vals = [
        [99.01, 98.77, 98.89],
        [94.38, 93.77, 94.07],
        [98.55, 98.80, 98.68],
        [97.44, 96.32, 96.88],
        [98.22, 98.30, 98.26],
        [98.13, 97.92, 98.02],
    ]
    noise_vals = [
        [87.08, 88.11, 87.60],
        [78.60, 77.64, 78.12],
        [87.38, 88.40, 87.89],
        [85.40, 87.17, 86.29],
        [87.77, 89.72, 88.74],
        [88.66, 89.81, 89.24],
    ]

    xs = np.arange(3)
    x_labels = ["低海况 ($H_s \\leq 3$ m)\n测试 1014 场景", "高海况 ($H_s \\geq 5$ m)\n测试 1060 场景", "高低海况均值"]
    w = 0.125

    for ax, mat, title, ylim in [
        (axes[0], clean_vals, "(a) 干净仿真数据（$K=10$）", (92.0, 100.5)),
        (axes[1], noise_vals, "(b) 含噪仿真数据（$K=16$）", (75.0, 92.5)),
    ]:
        for i, ((lbl, col), vals) in enumerate(zip(methods, mat)):
            off = (i - (len(methods) - 1) / 2.0) * w
            bars = ax.bar(xs + off, vals, width=w * 0.92, color=col, label=lbl, edgecolor="white")
            if i in (3, 5):
                for b, v in zip(bars, vals):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 0.16,
                        f"{v:.2f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        fontweight="bold" if i == 5 else "normal",
                        color="#99000D" if i == 5 else "#1F77B4",
                    )
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=9.6, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_ylabel("测试准确率 (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.8, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("高低海况条件下的多方法特征选择准确率对比", fontsize=13.2, fontweight="bold", y=0.98)
    fig.subplots_adjust(bottom=0.18, top=0.86)
    p = OUT_DIR / "fig_v3_2_e7_high_low_seastate.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_fig4_redundancy() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"wspace": 0.24, "width_ratios": [1.35, 1.0]})

    # (a) Binary multi-method avg|r|
    ax0 = axes[0]
    groups = ["干净二分类 ($K=10$)", "含噪二分类 ($K=16$)"]
    xs = np.arange(2)
    bars_cfg = [
        ("单特征准确率排序", [0.649, 0.474], "#17BECF"),
        ("L1-Lasso", [0.398, 0.261], "#2CA02C"),
        ("RFE", [0.297, 0.269], "#9467BD"),
        ("GNN-PPO", [0.263, 0.244], "#8C564B"),
        ("MARLFS", [0.202, 0.159], "#BCBD22"),
        ("DFS", [0.394, 0.324], "#1F77B4"),
        ("HD-MARL-FS", [0.214, 0.151], "#FF7F0E"),
        ("CD-GRPO-FS", [0.206, 0.106], "#D62728"),
    ]
    w = 0.098
    for i, (lbl, vals, col) in enumerate(bars_cfg):
        off = (i - (len(bars_cfg) - 1) / 2.0) * w
        bars = ax0.bar(xs + off, vals, width=w * 0.90, color=col, label=lbl, edgecolor="white")
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if i >= 6 else "normal",
                     color="#99000D" if i == 7 else "#222222", rotation=45)
    ax0.set_xticks(xs)
    ax0.set_xticklabels(groups, fontsize=10.5, fontweight="bold")
    ax0.set_ylim(0, 0.78)
    ax0.set_ylabel("平均绝对相关系数 avg$|r|$", fontsize=10.5)
    ax0.set_title("(a) 二分类多方法平均线性冗余度对比", fontsize=11.5, fontweight="bold")
    ax0.legend(ncol=4, fontsize=8.0, loc="upper right", frameon=True)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # (b) 6-class n=15 avg|r| + high-corr pair pct annotations
    ax1 = axes[1]
    groups6 = ["干净六分类 ($n=15$)", "含噪六分类 ($n=15$)"]
    xs6 = np.arange(2)
    w6 = 0.22
    cfg6 = [
        ("单特征准确率排序", [0.494, 0.454], ["15.2%", "14.3%"], "#17BECF"),
        ("DFS", [0.282, 0.190], ["1.9%", "4.8%"], "#1F77B4"),
        ("CD-GRPO-FS", [0.221, 0.136], ["1.9%", "1.9%"], "#D62728"),
    ]
    for i, (lbl, vals, pcts, col) in enumerate(cfg6):
        off = (i - 1.0) * w6
        bars = ax1.bar(xs6 + off, vals, width=w6 * 0.88, color=col, label=lbl, edgecolor="white")
        for b, v, pct in zip(bars, vals, pcts):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.3f}\n({pct})", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold" if i == 2 else "normal",
                     color="#99000D" if i == 2 else "#222222")
    ax1.set_xticks(xs6)
    ax1.set_xticklabels(groups6, fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 0.62)
    ax1.set_ylabel("平均绝对相关系数 avg$|r|$（括号为 $|r|>0.8$ 占比）", fontsize=9.8)
    ax1.set_title("(b) 六分类固定预算冗余度与高相关特征对占比", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.6, loc="upper right", frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("跨任务多方法特征子集线性冗余度对比", fontsize=13.2, fontweight="bold", y=1.00)
    p = OUT_DIR / "fig_v3_4_redundancy_convergence.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_fig5_e8_mlp() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"wspace": 0.20})

    # (a) Clean
    ax0 = axes[0]
    labels_c = ["全特征\n(74维)+LR", "全特征\n(74维)+MLP", "DFS-10\n+LR", "DFS-10\n+MLP", "CD-GRPO\n(10维)+LR", "CD-GRPO\n(10维)+MLP"]
    vals_c = [99.08, 99.61, 95.27, 95.66, 98.55, 99.08]
    errs_c = [0.0, 0.04, 0.0, 0.08, 0.0, 0.04]
    cols_c = ["#888888", "#333333", "#6BAED6", "#1F77B4", "#FF9896", "#D62728"]

    xs0 = np.arange(len(labels_c))
    bars0 = ax0.bar(xs0, vals_c, yerr=errs_c, capsize=4, width=0.56, color=cols_c, edgecolor="white")
    ax0.axhline(99.61, color="#444444", ls="--", lw=1.1, alpha=0.7, zorder=1)
    for i, (b, v, e) in enumerate(zip(bars0, vals_c, errs_c)):
        txt = f"{v:.2f}%\n(±{e:.2f})" if e > 0 else f"{v:.2f}%"
        ax0.text(b.get_x() + b.get_width() / 2.0, v + e + 0.14, txt, ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold" if i == 5 else "normal",
                 color="#99000D" if i == 5 else "#222222",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6), zorder=6)
    ax0.set_xticks(xs0)
    ax0.set_xticklabels(labels_c, fontsize=8.8)
    ax0.set_ylim(94.0, 100.7)
    ax0.set_ylabel("测试准确率 (%)", fontsize=10.5)
    ax0.set_title("(a) 干净仿真数据（10 维 vs 74 维全特征）", fontsize=11.5, fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # (b) Noise
    ax1 = axes[1]
    labels_n = ["全特征\n(73维)+LR", "全特征\n(73维)+MLP", "DFS-16\n+LR", "DFS-16\n+MLP", "CD-GRPO\n(16维)+LR", "CD-GRPO\n(16维)+MLP", "CD-GRPO\n(10维)+MLP"]
    vals_n = [87.66, 89.71, 87.51, 89.49, 87.70, 89.49, 90.12]
    errs_n = [0.0, 0.22, 0.0, 0.07, 0.0, 0.10, 0.24]
    cols_n = ["#888888", "#333333", "#6BAED6", "#1F77B4", "#FDBE85", "#FF7F0E", "#D62728"]

    xs1 = np.arange(len(labels_n))
    bars1 = ax1.bar(xs1, vals_n, yerr=errs_n, capsize=4, width=0.58, color=cols_n, edgecolor="white")
    ax1.axhline(89.71, color="#444444", ls="--", lw=1.1, alpha=0.7, zorder=1)
    for i, (b, v, e) in enumerate(zip(bars1, vals_n, errs_n)):
        txt = f"{v:.2f}%\n(±{e:.2f})" if e > 0 else f"{v:.2f}%"
        ax1.text(b.get_x() + b.get_width() / 2.0, v + e + 0.12, txt, ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold" if i == 6 else "normal",
                 color="#99000D" if i == 6 else "#222222",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6), zorder=6)
    ax1.set_xticks(xs1)
    ax1.set_xticklabels(labels_n, fontsize=8.4)
    ax1.set_ylim(86.2, 91.4)
    ax1.set_ylabel("测试准确率 (%)", fontsize=10.5)
    ax1.set_title("(b) 含噪仿真数据（10/16 维 vs 73 维全特征）", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("E8 深度分类器（MLP）与逻辑回归下的多方法特征选择对比", fontsize=13.2, fontweight="bold", y=0.99)
    p = OUT_DIR / "fig_v3_5_rl_vs_dfs_mlp.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_fig6_e9_common_input() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.5), gridspec_kw={"wspace": 0.22})

    ts_labels = ["iTransformer\n(多普勒)", "iTransformer\n(复数IQ)", "TimesNet\n(多普勒)", "TimesNet\n(复数IQ)", "ModernTCN\n(多普勒)", "ModernTCN\n(复数IQ)"]
    clean_ts = [94.15, 85.99, 93.51, 93.31, 93.52, 92.53]
    clean_ts_err = [0.38, 0.70, 0.44, 0.39, 0.19, 0.45]

    noise_ts = [79.65, 52.31, 79.77, 52.44, 78.59, 53.12]
    noise_ts_err = [0.99, 0.34, 0.73, 0.92, 1.19, 0.71]

    bar_cols = ["#6BAED6", "#BDD7E7", "#74C476", "#BAE4B3", "#9E9AC8", "#CBC9E2"]
    xs = np.arange(len(ts_labels))

    cfgs = [
        (axes[0], clean_ts, clean_ts_err, "(a) 干净数据共同输入对比（$K=10$）", (82.0, 101.2),
         [
             ("全特征 + MLP (99.49%)", 99.49, 0.16, "#444444", ":", 1.5),
             ("CD-GRPO-FS + MLP (99.21%±0.08%)", 99.21, 0.08, "#D62728", "-", 2.4),
             ("CD-GRPO-FS + LR (98.65%)", 98.65, 0.0, "#FF7F0E", "--", 1.8),
             ("DFS + MLP (97.44%±0.40%)", 97.44, 0.40, "#1F77B4", "-.", 1.9),
             ("DFS + LR (96.58%)", 96.58, 0.0, "#17BECF", "--", 1.5),
         ]),
        (axes[1], noise_ts, noise_ts_err, "(b) 含噪数据共同输入对比（$K=16$）", (45.0, 96.5),
         [
             ("CD-GRPO-FS + MLP (90.82%±0.18%)", 90.82, 0.18, "#D62728", "-", 2.4),
             ("全特征 + MLP (90.23%)", 90.23, 0.14, "#444444", ":", 1.5),
             ("DFS + MLP (89.81%±0.05%)", 89.81, 0.05, "#1F77B4", "-.", 1.9),
             ("CD-GRPO-FS + LR (88.43%)", 88.43, 0.0, "#FF7F0E", "--", 1.8),
             ("DFS + LR (87.85%)", 87.85, 0.0, "#17BECF", "--", 1.5),
         ]),
    ]

    for ax, vals, errs, title, ylim, lines in cfgs:
        bars = ax.bar(xs, vals, yerr=errs, capsize=3.5, width=0.56, color=bar_cols, edgecolor="white", zorder=3)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2.0, v + e + (0.28 if ylim[0] > 70 else 0.8),
                    f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0, color="#222222")
        for lbl, y, std, col, ls, lw in lines:
            ax.axhline(y, color=col, ls=ls, lw=lw, label=lbl, zorder=5)
            if std > 0 and ("MLP" in lbl) and ("全特征" not in lbl):
                ax.axhspan(y - std, y + std, color=col, alpha=0.12, zorder=4)
        ax.set_xticks(xs)
        ax.set_xticklabels(ts_labels, fontsize=8.4)
        ax.set_ylim(*ylim)
        ax.set_ylabel("测试准确率 (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(ncol=2, fontsize=7.9, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, facecolor="#FAFAFA")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("E9 共同输入下手工特征管线与开源时序模型测试准确率对比", fontsize=13.2, fontweight="bold", y=1.00)
    fig.subplots_adjust(bottom=0.25, top=0.88)
    p = OUT_DIR / "fig_v3_6_e9_common_input.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_font()
    for fn in [plot_fig1_global, plot_fig2_e7_high_low, plot_fig4_redundancy, plot_fig5_e8_mlp, plot_fig6_e9_common_input]:
        out = fn()
        print("Saved:", out)


if __name__ == "__main__":
    main()
