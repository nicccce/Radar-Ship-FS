"""Generate sleek, compact, publication-grade main architecture flowcharts
(PNG 300 DPI + editable SVG) for the two proposed RL feature selection methods:
  1. CD-GRPO-FS / SSC-GRPO-FS
  2. HD-MARL-FS / SSC-HD-MARL-FS

Design principles:
- Compact single-column A4 aspect ratio (11.8 x 6.4 in) with large readable fonts.
- Integrated wide block-arrows bridging stages horizontally (no stubby connectors).
- Clean chevron wedges & flush-docked layers for internal top-to-bottom flow (no noisy micro-arrows).
- Strict zero-crossing feedback routing.
- 2-row readable 7-domain grid in Method 1 Stage 1; single unified quota chevron + docked attention bus in Method 2 Stage 2.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "figures"
FONT_PATH = PROJECT_ROOT / "data" / "fonts" / "SourceHanSansCN-Normal.otf"

# Exact 7 physical domain colors matching fig_v3_3
DOMAIN_SPECS = [
    ("D1 时域", "时域", "#4E79A7"),
    ("D2 频域", "频域", "#F28E2B"),
    ("D3 时频域", "时频域", "#E15759"),
    ("D4 非线性域", "非线性域", "#76B7B2"),
    ("D5 分数阶变换域", "分数阶域", "#59A14F"),
    ("D6 极化统计域", "极化统计域", "#EDC948"),
    ("D7 极化相关域", "极化相关域", "#B07AA1"),
]


def configure_fonts() -> None:
    font_path = FONT_PATH
    if font_path.is_file():
        fm.fontManager.addfont(str(font_path))
        prop = fm.FontProperties(fname=str(font_path))
        plt.rcParams["font.sans-serif"] = [prop.get_name(), "Microsoft YaHei", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["svg.fonttype"] = "none"


def draw_panel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    badge: str,
    facecolor: str,
    edgecolor: str,
    title_bg: str,
    zorder: int = 1,
) -> None:
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.22,rounding_size=1.1",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.55,
        zorder=zorder,
    )
    ax.add_patch(outer)

    hh = 3.7
    header = FancyBboxPatch(
        (x + 0.14, y + h - hh - 0.08),
        w - 0.28,
        hh,
        boxstyle="round,pad=0.08,rounding_size=0.85",
        facecolor=title_bg,
        edgecolor="none",
        zorder=zorder + 1,
    )
    ax.add_patch(header)

    cx, cy = x + 1.95, y + h - hh / 2.0 - 0.08
    ax.add_patch(mpatches.Circle((cx, cy), radius=1.18, facecolor="white", edgecolor="none", zorder=zorder + 2))
    ax.text(cx, cy, badge, ha="center", va="center", fontsize=10.2, fontweight="bold", color=title_bg, zorder=zorder + 3)
    ax.text(x + 3.75, cy, title, ha="left", va="center", fontsize=10.7, fontweight="bold", color="white", zorder=zorder + 3)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    body_lines: list[str] | None = None,
    facecolor: str = "white",
    edgecolor: str = "#CBD5E1",
    title_color: str = "#1E293B",
    body_color: str = "#334155",
    linewidth: float = 1.3,
    linestyle: str = "-",
    title_size: float = 9.7,
    body_size: float = 8.8,
    accent_bar: str | None = None,
    header_fill: str | None = None,
    zorder: int = 4,
    line_spacing: float = 1.42,
    body_y_offset: float = 0.0,
) -> None:
    shadow = FancyBboxPatch(
        (x + 0.22, y - 0.22),
        w,
        h,
        boxstyle="round,pad=0.14,rounding_size=0.7",
        facecolor="#94A3B8",
        alpha=0.13,
        edgecolor="none",
        zorder=zorder - 1,
    )
    ax.add_patch(shadow)

    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.14,rounding_size=0.7",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(card)

    top_cursor = y + h - 0.35
    if header_fill and title:
        hh = 2.75
        hbar = FancyBboxPatch(
            (x + 0.05, y + h - hh),
            w - 0.1,
            hh,
            boxstyle="round,pad=0.05,rounding_size=0.58",
            facecolor=header_fill,
            edgecolor="none",
            zorder=zorder + 1,
        )
        ax.add_patch(hbar)
        ax.text(
            x + w / 2.0,
            y + h - hh / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 2,
        )
        top_cursor = y + h - hh - 0.35
    elif accent_bar:
        bar = FancyBboxPatch(
            (x + 0.05, y + h - 0.62),
            w - 0.1,
            0.64,
            boxstyle="round,pad=0.02,rounding_size=0.35",
            facecolor=accent_bar,
            edgecolor="none",
            zorder=zorder + 1,
        )
        ax.add_patch(bar)
        if title:
            ax.text(
                x + w / 2.0,
                y + h - 1.9,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                zorder=zorder + 2,
            )
            top_cursor = y + h - 2.95
    elif title:
        ax.text(
            x + w / 2.0,
            y + h - 1.6,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 2,
        )
        top_cursor = y + h - 2.85

    if body_lines:
        body_text = "\n".join(body_lines)
        avail_h = top_cursor - (y + 0.3)
        mid_y = y + 0.3 + avail_h / 2.0 + body_y_offset
        ax.text(
            x + w / 2.0,
            mid_y,
            body_text,
            ha="center",
            va="center",
            fontsize=body_size,
            color=body_color,
            linespacing=line_spacing,
            zorder=zorder + 2,
        )


def draw_block_arrow_right(
    ax: plt.Axes,
    x1: float,
    x2: float,
    yc: float,
    body_h: float = 4.6,
    head_len: float = 1.65,
    head_overhang: float = 1.25,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#4E79A7",
    label: str = "",
    textcolor: str = "#1E3A5F",
    fontsize: float = 8.0,
    open_left: bool = True,
    linewidth: float = 1.5,
    linestyle: str = "-",
    zorder: int = 8,
) -> None:
    """Draw a wide integrated horizontal block arrow fused seamlessly to its source."""
    xm = x2 - head_len
    hb = body_h / 2.0
    hh = hb + head_overhang
    x_fill = x1 - 0.22 if open_left else x1
    fill_pts = [
        (x_fill, yc - hb),
        (xm, yc - hb),
        (xm, yc - hh),
        (x2, yc),
        (xm, yc + hh),
        (xm, yc + hb),
        (x_fill, yc + hb),
    ]
    ax.add_patch(Polygon(fill_pts, closed=True, facecolor=facecolor, edgecolor="none", zorder=zorder))

    if open_left:
        outline = [
            (x1, yc + hb),
            (xm, yc + hb),
            (xm, yc + hh),
            (x2, yc),
            (xm, yc - hh),
            (xm, yc - hb),
            (x1, yc - hb),
        ]
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        ax.plot(xs, ys, color=edgecolor, linewidth=linewidth, linestyle=linestyle, solid_capstyle="butt", solid_joinstyle="round", zorder=zorder + 1)
    else:
        ax.add_patch(Polygon(fill_pts, closed=True, facecolor="none", edgecolor=edgecolor, linewidth=linewidth, linestyle=linestyle, joinstyle="round", zorder=zorder + 1))

    if label:
        tx = x1 + (xm - x1) * 0.54
        ax.text(tx, yc, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=textcolor, zorder=zorder + 2)


def draw_block_arrow_down(
    ax: plt.Axes,
    xc: float,
    y_top: float,
    y_bot: float,
    body_w: float = 12.6,
    head_len: float = 1.15,
    head_overhang: float = 1.6,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#B45309",
    label: str = "",
    textcolor: str = "#92400E",
    fontsize: float = 8.0,
    open_top: bool = True,
    linewidth: float = 1.35,
    zorder: int = 8,
) -> None:
    """Draw a sleek wide downward block arrow fused seamlessly to its upper card."""
    ym = y_bot + head_len
    wb = body_w / 2.0
    wh = wb + head_overhang
    y_fill = y_top + 0.22 if open_top else y_top
    fill_pts = [
        (xc - wb, y_fill),
        (xc + wb, y_fill),
        (xc + wb, ym),
        (xc + wh, ym),
        (xc, y_bot),
        (xc - wh, ym),
        (xc - wb, ym),
    ]
    ax.add_patch(Polygon(fill_pts, closed=True, facecolor=facecolor, edgecolor="none", zorder=zorder))
    if open_top:
        outline = [
            (xc - wb, y_top),
            (xc - wb, ym),
            (xc - wh, ym),
            (xc, y_bot),
            (xc + wh, ym),
            (xc + wb, ym),
            (xc + wb, y_top),
        ]
        ax.plot([p[0] for p in outline], [p[1] for p in outline], color=edgecolor, linewidth=linewidth, solid_capstyle="butt", solid_joinstyle="round", zorder=zorder + 1)
    else:
        ax.add_patch(Polygon(fill_pts, closed=True, facecolor="none", edgecolor=edgecolor, linewidth=linewidth, joinstyle="round", zorder=zorder + 1))
    if label:
        ty = (y_top + ym) / 2.0 + 0.05
        ax.text(xc, ty, label, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=textcolor, zorder=zorder + 2)


def draw_chevron_down(ax: plt.Axes, xc: float, yc: float, w: float = 2.0, h: float = 0.85, color: str = "#B45309", zorder: int = 9) -> None:
    """Subtle clean downward flow chevron (replaces stubby vertical micro-arrows)."""
    pts = [(xc - w / 2.0, yc + h / 2.0), (xc + w / 2.0, yc + h / 2.0), (xc, yc - h / 2.0)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", alpha=0.82, zorder=zorder))


def draw_chevron_right(ax: plt.Axes, xc: float, yc: float, w: float = 0.85, h: float = 1.85, color: str = "#475569", zorder: int = 9) -> None:
    """Subtle clean rightward flow chevron between horizontally adjacent cards."""
    pts = [(xc - w / 2.0, yc + h / 2.0), (xc - w / 2.0, yc - h / 2.0), (xc + w / 2.0, yc)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", alpha=0.85, zorder=zorder))


def draw_chevron_left(ax: plt.Axes, xc: float, yc: float, w: float = 0.85, h: float = 1.85, color: str = "#8E44AD", zorder: int = 9) -> None:
    """Subtle clean leftward flow chevron."""
    pts = [(xc + w / 2.0, yc + h / 2.0), (xc + w / 2.0, yc - h / 2.0), (xc - w / 2.0, yc)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", alpha=0.88, zorder=zorder))


def draw_ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 1.8,
    ls: str = "-",
    zorder: int = 10,
) -> None:
    if len(points) < 2:
        return
    if len(points) > 2:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arr = FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>,head_length=0.52,head_width=0.30",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=12.5,
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_tag(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    facecolor: str = "white",
    edgecolor: str = "#94A3B8",
    textcolor: str = "#334155",
    fontsize: float = 8.2,
    pad: float = 0.24,
    zorder: int = 14,
) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=textcolor,
        bbox=dict(boxstyle=f"round,pad={pad},rounding_size=0.35", facecolor=facecolor, edgecolor=edgecolor, linewidth=0.95),
        zorder=zorder,
    )


# =============================================================================
# FIGURE 1: CD-GRPO-FS / SSC-GRPO-FS (Zero-Overlap, Integrated Block Arrows)
# =============================================================================
def build_method1_figure() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.8, 6.1), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(2.5, 56)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(50, 54.0, "CD-GRPO-FS / SSC-GRPO-FS 总体架构图", ha="center", va="center", fontsize=13.6, fontweight="bold", color="#0F172A")

    # -------------------------------------------------------------------------
    # Stage 1: Merged Feature Library + Multi-View Priors (Top) & Sea-State FiLM (Bottom)
    # -------------------------------------------------------------------------
    draw_panel(ax, 1.0, 11.2, 23.4, 40.4, "特征先验与海况编码", "1", "#F2F6FB", "#4E79A7", "#365F8D")

    # Card 1a: 7 Physical Domains (2 rows) + Multi-View Priors & Correlation Matrix
    draw_card(
        ax,
        2.0,
        26.6,
        21.4,
        20.4,
        title="多域特征库 $\\mathcal{F}$ 与统计先验",
        edgecolor="#4E79A7",
        header_fill="#DCE8F5",
        title_color="#1E3A5F",
        title_size=9.3,
    )
    ax.text(12.7, 42.6, "七大物理域候选特征", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#334155", zorder=7)
    # Row 1: 4 domain pills (时域, 频域, 时频域, 非线性域)
    row1 = DOMAIN_SPECS[:4]
    w1, g1, x0_1 = 4.75, 0.35, 2.52
    for i, (_, short, col) in enumerate(row1):
        rx = x0_1 + i * (w1 + g1)
        ax.add_patch(FancyBboxPatch((rx, 38.4), w1, 2.75, boxstyle="round,pad=0.06,rounding_size=0.4", facecolor=col, edgecolor="none", zorder=7))
        ax.text(rx + w1 / 2.0, 39.77, short, ha="center", va="center", fontsize=7.3, fontweight="bold", color="white", zorder=8)
    # Row 2: 3 wider domain pills centered (分数阶域, 极化统计域, 极化相关域)
    row2 = DOMAIN_SPECS[4:]
    w2, g2, x0_2 = 6.25, 0.58, 2.72
    for i, (_, short, col) in enumerate(row2):
        rx = x0_2 + i * (w2 + g2)
        ax.add_patch(FancyBboxPatch((rx, 34.6), w2, 2.75, boxstyle="round,pad=0.06,rounding_size=0.4", facecolor=col, edgecolor="none", zorder=7))
        tcol = "#1E293B" if i == 1 else "white"
        ax.text(rx + w2 / 2.0, 35.97, short, ha="center", va="center", fontsize=7.3, fontweight="bold", color=tcol, zorder=8)

    # Clean divider + derived statistical priors inside Card 1a
    ax.plot([3.2, 22.2], [33.1, 33.1], color="#CBD5E1", lw=1.0, ls="--", zorder=7)
    ax.text(
        12.7,
        30.0,
        "离线提取统计先验\n多视图先验 $p(e)$ · 相关矩阵 $R(e)$",
        ha="center",
        va="center",
        fontsize=8.25,
        color="#334155",
        linespacing=1.45,
        zorder=7,
    )

    # Card 1b: Sea-State Conditioning (SSC FiLM)
    draw_card(
        ax,
        2.0,
        12.4,
        21.4,
        12.6,
        title="海况条件 FiLM 调制 (SSC)",
        body_lines=[
            "$e=(H_s, U) \\to \\mathrm{Encoder} \\to z_e$",
            "生成特征/域偏置与协同/相关门控",
        ],
        facecolor="#FFF8F8",
        edgecolor="#C0392B",
        linestyle="--",
        linewidth=1.45,
        header_fill="#FADBD8",
        title_color="#922B21",
        title_size=9.2,
        body_size=8.35,
        line_spacing=1.50,
    )

    # -------------------------------------------------------------------------
    # Stage 2: Synergy- & Collinearity-Aware Autoregressive Pointer Policy
    # -------------------------------------------------------------------------
    draw_panel(ax, 28.6, 11.2, 33.4, 40.4, "协同去冗余自回归指针策略 $\\pi_\\theta(S\\mid e)$", "2", "#FFFBF4", "#D97706", "#B45309")

    # Top Row (2 side-by-side cards)
    draw_card(
        ax,
        29.6,
        38.4,
        14.8,
        8.6,
        title="动态共线性与域饱和",
        body_lines=["$\\max_{j\\in S_t}|R_{ij}|$ 与域占比 $r_d$"],
        edgecolor="#D97706",
        header_fill="#FEF3C7",
        title_color="#92400E",
        title_size=9.1,
        body_size=8.35,
    )
    draw_card(
        ax,
        45.6,
        38.4,
        14.8,
        8.6,
        title="低秩特征协同矩阵",
        body_lines=["$S_{\\mathrm{syn}}(z_e) \\to$ 互补分 $\\bar{s}_i$"],
        edgecolor="#C0392B",
        header_fill="#FDE8E8",
        title_color="#991B1B",
        title_size=9.1,
        body_size=8.35,
    )

    # Clean downward flow chevrons aligned directly over narrowed Card 2b (x = 29.6 .. 57.0)
    draw_chevron_down(ax, 37.0, 37.1, color="#D97706")
    draw_chevron_down(ax, 51.3, 37.1, color="#C0392B")

    # Middle Card (narrowed to leave dedicated corridor on right for t -> t+1 loop!)
    draw_card(
        ax,
        29.6,
        25.2,
        27.4,
        10.6,
        title="上下文指针打分网络",
        body_lines=[
            "融合先验、FiLM 调制、高阶协同与冗余抑制",
            "输出候选特征得分 $\\ell_t$（已选特征屏蔽）",
        ],
        facecolor="#FFFFFF",
        edgecolor="#B45309",
        header_fill="#FDE68A",
        title_color="#78350F",
        title_size=9.4,
        body_size=8.25,
        line_spacing=1.48,
    )

    draw_chevron_down(ax, 43.3, 23.9, color="#B45309")

    # Bottom Card (narrowed to match Card 2b cleanly)
    draw_card(
        ax,
        29.6,
        12.4,
        27.4,
        10.2,
        title="无放回自回归组采样 ($t = 1 \\to K$)",
        body_lines=[
            "余弦退火温度重启 $\\tau_t$ · Softmax 采样",
            "并行生成 $G$ 条轨迹 $\\{S_g\\}_{g=1}^G$",
        ],
        edgecolor="#D97706",
        header_fill="#FEF3C7",
        title_color="#92400E",
        title_size=9.4,
        body_size=8.35,
        line_spacing=1.45,
    )

    # Dedicated roomy autoregressive loop in the right bay (x = 57.2 .. 61.8) — non-overlapping layout
    draw_ortho_arrow(ax, [(57.2, 17.5), (59.6, 17.5), (59.6, 30.5), (57.2, 30.5)], color="#D97706", lw=1.6, ls="--")
    draw_tag(ax, 59.6, 24.0, "迭代\n$t\\!+\\!1$", facecolor="#FFFBEB", edgecolor="#D97706", textcolor="#92400E", fontsize=7.1, pad=0.18)

    # -------------------------------------------------------------------------
    # Stage 3: Evaluation, GRPO Optimization, Niching Archive & Swap Refinement
    # -------------------------------------------------------------------------
    draw_panel(ax, 66.2, 11.2, 31.8, 40.4, "GRPO 优化与局部精修", "3", "#F2FAF5", "#27AE60", "#1E8449")

    # Top Card: Parallel Bitmask-Cached Evaluator
    draw_card(
        ax,
        67.3,
        39.6,
        29.6,
        7.4,
        title="位掩码缓存并行评估",
        body_lines=["下游分类器 + 复合回报 $R(S_g, e)$"],
        edgecolor="#27AE60",
        header_fill="#D5F5E3",
        title_color="#145A32",
        title_size=9.4,
        body_size=8.55,
    )

    # Downward chevrons into the 2 parallel sub-tracks (Policy Update vs Elite Refinement)
    draw_chevron_down(ax, 74.0, 38.3, color="#1E8449")
    draw_chevron_down(ax, 90.0, 38.3, color="#8E44AD")

    # Left Track: Unified GRPO Policy Update (exits cleanly straight down!)
    draw_card(
        ax,
        67.3,
        12.4,
        13.4,
        24.6,
        title="GRPO 策略优化",
        body_lines=[
            "组内标准化",
            "相对优势 $A_g^{(e)}$",
            "──────",
            "截断策略损失",
            "$\\mathcal{L}_{\\mathrm{GRPO}}^{\\mathrm{clip}}$",
            "──────",
            "联合自模仿目标",
            "$\\mathcal{L}(\\theta)$ 更新参数",
        ],
        edgecolor="#1E8449",
        header_fill="#C8E6C9",
        title_color="#145A32",
        title_size=9.3,
        body_size=8.25,
        line_spacing=1.42,
    )

    # Right Track: 3 clean stacked tiers (Archive -> LOO Swap -> Optimal Output)
    draw_card(
        ax,
        83.1,
        29.8,
        13.8,
        7.2,
        title="生态位精英归档",
        body_lines=["Jaccard 去重 $\\mathcal{A}_{\\mathrm{elite}}$"],
        facecolor="#FAF6FD",
        edgecolor="#8E44AD",
        header_fill="#EBDEF0",
        title_color="#4A235A",
        title_size=9.0,
        body_size=8.2,
    )
    draw_chevron_down(ax, 90.0, 28.6, color="#7D3C98")

    draw_card(
        ax,
        83.1,
        20.4,
        13.8,
        7.0,
        title="并行 LOO 精修",
        body_lines=["1-Swap / 2-Swap 跳鞍点"],
        facecolor="#FAF6FD",
        edgecolor="#7D3C98",
        header_fill="#E8DAEF",
        title_color="#4A235A",
        title_size=9.0,
        body_size=7.6,
    )
    draw_chevron_down(ax, 90.0, 19.2, color="#1B4F72")

    draw_card(
        ax,
        83.1,
        12.4,
        13.8,
        5.6,
        body_lines=["最优组合 $S^*(e)$", "低冗余 · 零重训切换"],
        facecolor="#1B4F72",
        edgecolor="#154360",
        body_color="#FFFFFF",
        body_size=8.35,
        line_spacing=1.38,
    )

    # Clean horizontal SIL chevron from Archive -> GRPO
    draw_chevron_left(ax, 81.9, 33.4, w=1.0, h=2.0, color="#8E44AD")
    ax.text(81.9, 35.5, "SIL", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#6C3483", zorder=11)

    # -------------------------------------------------------------------------
    # Integrated Wide Block Arrows fused directly to Card 1a/1b & Stage 2!
    # -------------------------------------------------------------------------
    # Card 1a (facecolor=#FFFFFF, edgecolor=#4E79A7, right edge = 23.54) -> Stage 2
    draw_block_arrow_right(
        ax,
        23.54,
        28.9,
        36.8,
        body_h=4.8,
        head_len=1.75,
        head_overhang=1.35,
        facecolor="#FFFFFF",
        edgecolor="#4E79A7",
        label="先验\n输入",
        textcolor="#1E3A5F",
        fontsize=7.6,
        open_left=True,
        linewidth=1.30,
    )
    # Card 1b (facecolor=#FFF8F8, edgecolor=#C0392B dashed, right edge = 23.54) -> Stage 2
    draw_block_arrow_right(
        ax,
        23.54,
        28.9,
        18.7,
        body_h=4.6,
        head_len=1.75,
        head_overhang=1.35,
        facecolor="#FFF8F8",
        edgecolor="#C0392B",
        label="FiLM\n调制",
        textcolor="#922B21",
        fontsize=7.6,
        open_left=True,
        linewidth=1.45,
        linestyle="--",
    )
    # Stage 2 (right edge = 28.6 + 33.4 + 0.22 = 62.22) -> Stage 3 (left edge = 65.98)
    draw_block_arrow_right(
        ax,
        62.22,
        66.6,
        31.2,
        body_h=5.2,
        head_len=1.75,
        head_overhang=1.35,
        facecolor="#FFFBF4",
        edgecolor="#D97706",
        label="$\\{S_g\\}$",
        textcolor="#92400E",
        fontsize=8.6,
        open_left=True,
        linewidth=1.55,
    )

    # -------------------------------------------------------------------------
    # Bottom Feedback Loops — non-crossing routing
    # -------------------------------------------------------------------------
    # 1. Green GRPO + SIL Policy Gradient Loop: Stage 3 (x=74.0) -> y=7.6 -> Stage 2 (x=45.0)
    draw_ortho_arrow(
        ax,
        [(74.0, 11.2), (74.0, 7.6), (45.0, 7.6), (45.0, 11.15)],
        color="#1E8449",
        lw=2.1,
    )
    draw_tag(ax, 59.5, 7.6, "GRPO + SIL 策略梯度更新 $\\theta$", facecolor="#EAFAF1", edgecolor="#1E8449", textcolor="#145A32", fontsize=8.4)

    # 2. Orange Policy Guidance to LOO Swap: Stage 2 (x=36.0) -> y=4.4 -> far-right lane x=99.1 -> LOO Swap right edge!
    draw_ortho_arrow(
        ax,
        [(36.0, 11.2), (36.0, 4.4), (99.1, 4.4), (99.1, 23.9), (97.1, 23.9)],
        color="#D97706",
        lw=1.6,
        ls="-.",
    )
    draw_tag(ax, 66.5, 4.4, "策略亲和度与协同矩阵 $S_{\\mathrm{syn}}$ 引导 LOO 局部交换", facecolor="#FFFBEB", edgecolor="#D97706", textcolor="#92400E", fontsize=8.0)

    png_path = OUT_DIR / "fig_method1_cd_ssc_grpo_fs.png"
    svg_path = OUT_DIR / "fig_method1_cd_ssc_grpo_fs.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return png_path, svg_path


# =============================================================================
# FIGURE 2: HD-MARL-FS / SSC-HD-MARL-FS (Zero Double-Arrows, Integrated Blocks)
# =============================================================================
def build_method2_figure() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(11.8, 5.95), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(3.8, 56)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(50, 54.0, "HD-MARL-FS / SSC-HD-MARL-FS 总体架构图", ha="center", va="center", fontsize=13.6, fontweight="bold", color="#0F172A")

    # -------------------------------------------------------------------------
    # Stage 1: Unified Twin Layout with Method 1 (Feature Library + Priors / Sea-State & Domain Split)
    # -------------------------------------------------------------------------
    draw_panel(ax, 1.0, 11.2, 23.0, 40.4, "特征先验与物理域解耦", "1", "#F2F6FB", "#4E79A7", "#365F8D")

    # Card 1a: Exact visual twin of Method 1 Card 1a
    draw_card(
        ax,
        2.0,
        26.6,
        21.0,
        20.4,
        title="多域特征库 $\\mathcal{F}$ 与统计先验",
        edgecolor="#4E79A7",
        header_fill="#DCE8F5",
        title_color="#1E3A5F",
        title_size=9.3,
    )
    ax.text(12.5, 42.6, "七大物理域候选特征", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#334155", zorder=7)
    row1 = DOMAIN_SPECS[:4]
    w1, g1, x0_1 = 4.65, 0.34, 2.52
    for i, (_, short, col) in enumerate(row1):
        rx = x0_1 + i * (w1 + g1)
        ax.add_patch(FancyBboxPatch((rx, 38.4), w1, 2.75, boxstyle="round,pad=0.06,rounding_size=0.4", facecolor=col, edgecolor="none", zorder=7))
        ax.text(rx + w1 / 2.0, 39.77, short, ha="center", va="center", fontsize=7.25, fontweight="bold", color="white", zorder=8)
    row2 = DOMAIN_SPECS[4:]
    w2, g2, x0_2 = 6.12, 0.56, 2.74
    for i, (_, short, col) in enumerate(row2):
        rx = x0_2 + i * (w2 + g2)
        ax.add_patch(FancyBboxPatch((rx, 34.6), w2, 2.75, boxstyle="round,pad=0.06,rounding_size=0.4", facecolor=col, edgecolor="none", zorder=7))
        tcol = "#1E293B" if i == 1 else "white"
        ax.text(rx + w2 / 2.0, 35.97, short, ha="center", va="center", fontsize=7.25, fontweight="bold", color=tcol, zorder=8)

    ax.plot([3.1, 21.9], [33.1, 33.1], color="#CBD5E1", lw=1.0, ls="--", zorder=7)
    ax.text(
        12.5,
        30.0,
        "离线提取统计先验\n多视图先验 $p(e)$ · 相关矩阵 $R(e)$",
        ha="center",
        va="center",
        fontsize=8.15,
        color="#334155",
        linespacing=1.45,
        zorder=7,
    )

    # Card 1b: Sea-State Routing & Physical Domain Subspace Parameters
    draw_card(
        ax,
        2.0,
        12.4,
        21.0,
        12.6,
        title="海况工况与域先验解耦",
        body_lines=[
            "海况路由 $e=(H_s, U)$ · 预算 $K$",
            "7 域子空间：容量 $C_m$ · 域先验 $p_m$",
        ],
        facecolor="#F8FBFF",
        edgecolor="#4E79A7",
        linestyle="-",
        linewidth=1.35,
        header_fill="#DCE8F5",
        title_color="#1E3A5F",
        title_size=9.2,
        body_size=7.75,
        line_spacing=1.50,
    )

    # -------------------------------------------------------------------------
    # Stage 2: Hierarchical Coordinator + Docked Attention Bus & 7 Domain Agents
    # -------------------------------------------------------------------------
    draw_panel(ax, 28.0, 11.2, 36.2, 40.4, "分层协同与跨物理域注意力通信", "2", "#FFFBF4", "#D97706", "#B45309")

    # Top-level Coordinator (compact height = 6.9 so bottom 7-agent half has balanced spacing)
    draw_card(
        ax,
        29.1,
        40.1,
        34.0,
        6.9,
        title="顶层：物理域预算协调智能体 $\\pi_\\phi$",
        body_lines=["饱和衰减自回归分配 $\\longrightarrow$ 配额向量 $\\mathbf{k}=(k_1,\\dots,k_7)$"],
        facecolor="#FFFFFF",
        edgecolor="#B45309",
        header_fill="#FDE68A",
        title_color="#78350F",
        title_size=9.3,
        body_size=8.25,
    )

    # Compact fused downward block arrow (total height = 2.65 units)
    draw_block_arrow_down(
        ax,
        46.1,
        y_top=39.96,
        y_bot=37.30,
        body_w=12.4,
        head_len=0.95,
        head_overhang=1.75,
        facecolor="#FFFFFF",
        edgecolor="#B45309",
        label="分发配额 $\\mathbf{k}$",
        textcolor="#92400E",
        fontsize=8.05,
        open_top=True,
        linewidth=1.30,
    )

    # Bottom-level 7 Attention Domain Agents Container (height = 24.6)
    ax.add_patch(
        FancyBboxPatch(
            (29.1, 12.4),
            34.0,
            24.6,
            boxstyle="round,pad=0.14,rounding_size=0.7",
            facecolor="#FFFDF9",
            edgecolor="#D97706",
            linewidth=1.35,
            zorder=3,
        )
    )
    ax.text(
        46.1,
        35.55,
        "底层：七大物理域注意力智能体 $\\{\\pi_{\\psi_m}\\}_{m=1}^7$",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#92400E",
        zorder=5,
    )

    # Docked Shared Attention Bus with generous vertical breathing room
    ax.add_patch(
        FancyBboxPatch(
            (29.9, 30.1),
            32.4,
            3.5,
            boxstyle="round,pad=0.08,rounding_size=0.45",
            facecolor="#FEF2F2",
            edgecolor="#DC2626",
            linewidth=1.25,
            linestyle="--",
            zorder=5,
        )
    )
    ax.text(
        46.1,
        31.85,
        "共享跨物理域注意力总线（全局键 $K_{\\mathrm{global}}$ + 已选上下文 $S_{<m}$）",
        ha="center",
        va="center",
        fontsize=7.35,
        fontweight="bold",
        color="#991B1B",
        zorder=6,
    )

    # 4 Compact Agent Cards with roomy height & clean docking pins
    agent_specs = [
        (29.9, 7.0, "Agent 1", ["时域", "采 $k_1$ 维"], "#4E79A7"),
        (38.0, 7.0, "Agent 2", ["频域", "采 $k_2$ 维"], "#F28E2B"),
        (46.1, 8.1, "Agent 3–6", ["其余四域", "各采 $k_m$ 维"], "#59A14F"),
        (55.3, 7.0, "Agent 7", ["极化相关", "采 $k_7$ 维"], "#B07AA1"),
    ]
    for ax_x, aw, atitle, blines, acol in agent_specs:
        cx_a = ax_x + aw / 2.0
        ax.plot([cx_a, cx_a], [30.05, 29.0], color="#DC2626", lw=1.6, ls=":", zorder=6)
        ax.add_patch(mpatches.Circle((cx_a, 30.05), radius=0.25, facecolor="#DC2626", edgecolor="none", zorder=7))
        draw_card(
            ax,
            ax_x,
            19.6,
            aw,
            9.2,
            title=atitle,
            body_lines=blines,
            facecolor="white",
            edgecolor=acol,
            accent_bar=acol,
            title_color="#1E293B",
            title_size=8.6,
            body_size=8.0,
            line_spacing=1.42,
            zorder=5,
        )

    # Clean rightward chevrons indicating sequential turn-by-turn selection
    draw_chevron_right(ax, 37.45, 24.2, w=0.72, h=1.7, color="#475569")
    draw_chevron_right(ax, 45.55, 24.2, w=0.72, h=1.7, color="#475569")
    draw_chevron_right(ax, 54.75, 24.2, w=0.72, h=1.7, color="#475569")

    # Flush bottom mechanism strip with generous padding
    draw_card(
        ax,
        29.9,
        13.4,
        32.4,
        4.4,
        body_lines=["步进打分：本地亲和度 + 注意力跨域协同 $-$ 跨域最大相关抑制"],
        facecolor="#FEFCE8",
        edgecolor="#CA8A04",
        body_color="#422006",
        body_size=7.75,
        zorder=5,
    )

    # -------------------------------------------------------------------------
    # Stage 3: Clean Two-Track Flow (matching hd_marl_fs.py)
    #   Left Track:  LODO Counterfactual Credit -> Two-Level Policy Update -> Feedback Loop
    #   Right Track: Elite Archive (feeds SIL to Left) -> Cross-Domain LOO Swap -> Optimal S*(e)
    # -------------------------------------------------------------------------
    draw_panel(ax, 68.4, 11.2, 30.4, 40.4, "反事实信度与协同精修", "3", "#F2FAF5", "#27AE60", "#1E8449")

    # Card 3a: Joint Evaluation (clean 2 lines, balanced equation spacing)
    draw_card(
        ax,
        69.5,
        39.4,
        28.2,
        7.6,
        title="联合子集并行评估",
        body_lines=[
            "拼接联合子集 $S_g = S_{g,1} \\cup \\cdots \\cup S_{g,7}$",
            "位掩码缓存评估联合回报 $R_{\\mathrm{joint}}(S_g)$",
        ],
        edgecolor="#27AE60",
        header_fill="#D5F5E3",
        title_color="#145A32",
        title_size=9.35,
        body_size=8.05,
        line_spacing=1.38,
    )

    # Branch chevrons directly from Evaluation into Left (Policy Training) & Right (Elite Archive)
    draw_chevron_down(ax, 75.8, 38.2, color="#1E8449")
    draw_chevron_down(ax, 91.4, 38.2, color="#8E44AD")

    # --- LEFT TRACK: LODO Counterfactual Credit -> Two-Level Policy Update ---
    draw_card(
        ax,
        69.5,
        26.4,
        12.6,
        10.6,
        title="LODO 反事实信度",
        body_lines=[
            "Top-4 逐域消融",
            "边际贡献 $\\Delta_{g,m}$",
            "混合回报 $r_{g,m}$",
        ],
        facecolor="#FFFFFF",
        edgecolor="#1E8449",
        linewidth=1.45,
        header_fill="#A9DFBF",
        title_color="#0E4B28",
        title_size=8.8,
        body_size=7.95,
        line_spacing=1.38,
    )
    draw_chevron_down(ax, 75.8, 25.15, color="#1E8449")

    draw_card(
        ax,
        69.5,
        12.4,
        12.6,
        11.6,
        title="双层策略更新",
        body_lines=[
            "顶层 $A_g^{\\mathrm{coord}} \\to \\phi$",
            "底层 $A_{g,m} \\to \\psi_m$",
            "联合 $\\mathcal{L}_{\\mathrm{SIL}}$ 与 $K_{\\mathrm{global}}$",
        ],
        edgecolor="#1E8449",
        header_fill="#D4EFDF",
        title_color="#145A32",
        title_size=8.8,
        body_size=7.8,
        line_spacing=1.38,
    )

    # --- RIGHT TRACK: Niching Elite Archive -> Cross-Domain LOO Swap -> Final Output ---
    draw_card(
        ax,
        85.1,
        29.4,
        12.6,
        7.6,
        title="生态位精英归档",
        body_lines=[
            "Jaccard 去重 $\\mathcal{A}_{\\mathrm{elite}}$",
            "反解为 $\\mathbf{k}^*,\\; S_m^*$",
        ],
        facecolor="#FAF6FD",
        edgecolor="#8E44AD",
        header_fill="#EBDEF0",
        title_color="#4A235A",
        title_size=8.75,
        body_size=7.75,
        line_spacing=1.35,
    )
    draw_chevron_down(ax, 91.4, 28.2, color="#7D3C98")

    draw_card(
        ax,
        85.1,
        20.2,
        12.6,
        6.8,
        title="跨物理域 LOO 精修",
        body_lines=["弱特征定位与跨域替换"],
        facecolor="#FAF6FD",
        edgecolor="#7D3C98",
        header_fill="#E8DAEF",
        title_color="#4A235A",
        title_size=8.5,
        body_size=7.5,
    )
    draw_chevron_down(ax, 91.4, 19.0, color="#1B4F72")

    draw_card(
        ax,
        85.1,
        12.4,
        12.6,
        5.5,
        body_lines=["最优组合 $S^*(e)$", "低冗余 · 跨域互补"],
        facecolor="#1B4F72",
        edgecolor="#154360",
        body_color="#FFFFFF",
        body_size=8.05,
        line_spacing=1.38,
    )

    # Clean dashed purple SIL signal in generous 3.0-unit center channel (x = 82.1 .. 85.1)
    draw_ortho_arrow(
        ax,
        [(84.95, 32.2), (83.6, 32.2), (83.6, 18.2), (82.25, 18.2)],
        color="#8E44AD",
        lw=1.55,
        ls="--",
    )
    draw_tag(ax, 83.6, 25.2, "SIL", facecolor="#FAF6FD", edgecolor="#8E44AD", textcolor="#6C3483", fontsize=6.9, pad=0.14)

    # -------------------------------------------------------------------------
    # Integrated Wide Block Arrows fused directly to Card 1a/1b & Stage 2!
    # -------------------------------------------------------------------------
    # Card 1a (facecolor=#FFFFFF, edgecolor=#4E79A7, right edge = 23.14) -> Stage 2
    draw_block_arrow_right(
        ax,
        23.14,
        28.3,
        36.8,
        body_h=4.8,
        head_len=1.75,
        head_overhang=1.35,
        facecolor="#FFFFFF",
        edgecolor="#4E79A7",
        label="先验\n输入",
        textcolor="#1E3A5F",
        fontsize=7.6,
        open_left=True,
        linewidth=1.30,
    )
    # Card 1b (facecolor=#F8FBFF, edgecolor=#4E79A7, right edge = 23.14) -> Stage 2
    draw_block_arrow_right(
        ax,
        23.14,
        28.3,
        18.7,
        body_h=4.6,
        head_len=1.75,
        head_overhang=1.35,
        facecolor="#F8FBFF",
        edgecolor="#4E79A7",
        label="7 域\n解耦",
        textcolor="#1E3A5F",
        fontsize=7.6,
        open_left=True,
        linewidth=1.35,
    )
    # Stage 2 (right edge = 28.0 + 36.2 + 0.22 = 64.42) -> Stage 3 (left edge = 68.18)
    draw_block_arrow_right(
        ax,
        64.42,
        68.8,
        31.2,
        body_h=5.4,
        head_len=1.8,
        head_overhang=1.4,
        facecolor="#FFFBF4",
        edgecolor="#D97706",
        label="$\\{S_g\\}$",
        textcolor="#92400E",
        fontsize=8.6,
        open_left=True,
        linewidth=1.55,
    )

    # -------------------------------------------------------------------------
    # Bottom Feedback Loop — unified feedback loop
    # -------------------------------------------------------------------------
    draw_ortho_arrow(
        ax,
        [(75.8, 11.2), (75.8, 6.6), (46.1, 6.6), (46.1, 11.15)],
        color="#1E8449",
        lw=2.1,
    )
    draw_tag(
        ax,
        60.95,
        6.6,
        "双层反事实策略梯度更新",
        facecolor="#EAFAF1",
        edgecolor="#1E8449",
        textcolor="#145A32",
        fontsize=8.5,
        pad=0.28,
    )

    png_path = OUT_DIR / "fig_method2_hd_marl_fs.png"
    svg_path = OUT_DIR / "fig_method2_hd_marl_fs.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return png_path, svg_path


def main() -> None:
    configure_fonts()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1_png, p1_svg = build_method1_figure()
    p2_png, p2_svg = build_method2_figure()
    print("Generated Method 1 flowchart:", p1_png, p1_svg)
    print("Generated Method 2 flowchart:", p2_png, p2_svg)


if __name__ == "__main__":
    main()
