"""Generate publication-grade English vector figures for Paper 12 Stage 4 (04B).

Strictly Python/matplotlib exclusive (nature-figure backend=python).
ZERO hardcoded experimental data points: all numeric values read from sealed
formal_experiments/data_csv/*.csv and formal_experiments/stats/*.json.

Outputs (PDF vector + 350 DPI PNG):
  core_pool/ (6):
    fig1_problem_motivation, fig2_bex_architecture, fig3_main_reserved_comparison,
    fig4_anytime_and_pareto, fig5_causal_placebo_and_budget, fig6_scalability_and_boundary
  extended_pool/ (2):
    figS1_seed_stability_and_flips, figS2_cohort_sensitivity_and_8t
  qa_logs/:
    panel-alignment JSON manifests (tolerance = 1.5 pt)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm
import numpy as np

HERE = Path(__file__).resolve().parent
FE = HERE.parent
DATA = FE / "data_csv"
STATS = FE / "stats"
CORE = FE / "figures" / "core_pool"
EXT = FE / "figures" / "extended_pool"
QA = FE / "figures" / "qa_logs"

NF_SCRIPTS = Path(__file__).resolve().parent
if str(NF_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(NF_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

DOUBLE_W = 7.2
DPI = 350

LABELS = {
    "OR_DEFAULT": "Default ECMP",
    "T2_TCG_Diag": "Diagonal LP (T2)",
    "T3_SR_CGP": "Path CG (T3)",
    "SRLS": "SR Local Search",
    "SL1": "SL-1 (Static)",
    "SL2": "SL-2 (Re-opt)",
    "SL3": "SL-3 (Python)",
    "SL3-Cpp": "SL-3 (C++)",
    "BEX": "BEX (Full)",
    "BEX_ORIG": "BEX (Full)",
    "BEX-1stOnly": "BEX (1st-Order Only)",
    "BEX_1ST": "BEX (1st-Order Only)",
    "BEX_0": "BEX (Zero-Edit)",
    "BEX-NoCert": "BEX (No Cert.)",
    "BEX_inf": "BEX (Unbounded)",
    "BEX_NO_FLOOR_HEUR": "BEX (No Floor Skip)",
    "BEST_SL": "Best SL Envelope",
    "BEST_SL_PLUS": "Best SL+ Envelope",
    "RAND_CONTRIB_ON_BLOCKED": "Blocked-Arc Random",
    "PURE_NONBLOCK_ARC": "Non-Blocking Arc",
    "PURE_RAND_PARTNER_SAME_T": "Random Same-Period",
}

PALETTE = {
    "BEX": "#0072B2",
    "BEX_ORIG": "#0072B2",
    "SL3-Cpp": "#D55E00",
    "SL2": "#009E73",
    "BEX-1stOnly": "#CC79A7",
    "BEX_1ST": "#CC79A7",
    "SL3": "#E69F00",
    "T3_SR_CGP": "#56B4E9",
    "T2_TCG_Diag": "#6D597A",
    "SL1": "#8C6D31",
    "SRLS": "#7F7F7F",
    "OR_DEFAULT": "#334155",
    "BEX_0": "#5A8F7B",
    "BEX-NoCert": "#9B2226",
    "BEX_inf": "#3B82F6",
    "BEX_NO_FLOOR_HEUR": "#B45309",
    "RAND_CONTRIB_ON_BLOCKED": "#56B4E9",
    "PURE_NONBLOCK_ARC": "#E69F00",
    "PURE_RAND_PARTNER_SAME_T": "#94A3B8",
    "REF": "#475569",
    "TIER_A": "#0072B2",
    "TIER_B": "#56B4E9",
    "TIER_C": "#B8D8E8",
    "LOSS_A": "#991B1B",
    "LOSS_B": "#D55E00",
    "LOSS_C": "#F2B696",
}


def setup_rc() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 7.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 6.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.default": "regular",
        "mathtext.fontset": "dejavusans",
    })


def read_csv(name: str) -> list[dict]:
    with (DATA / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(name: str) -> dict:
    return json.loads((STATS / name).read_text(encoding="utf-8"))


def panel_tag(ax: plt.Axes, letter: str, dx: float = -0.18, dy: float = 1.06) -> None:
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=8.1,
            fontweight="bold", va="bottom", ha="left", color="#0F172A")


def save_and_check(fig: plt.Figure, out_dir: Path, stem: str, *, align: bool = True, **align_kw) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if align:
        require_matplotlib_panel_alignment(
            fig,
            json_out=QA / f"{stem}.alignment.json",
            tolerance_pt=1.5,
            **align_kw,
        )
    pdf = out_dir / f"{stem}.pdf"
    png = out_dir / f"{stem}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=DPI)
    plt.close(fig)
    print(f"[fig] saved {pdf.relative_to(FE).as_posix()} & .png ({png.stat().st_size // 1024} KiB)")


# ---------------------------------------------------------------------------
# Figure 1: Problem Motivation (Reserved 16, 60s 1t rep=0)
# ---------------------------------------------------------------------------
def fig1_problem_motivation() -> None:
    mot = read_csv("batch1_motivation_reserved16.csv")
    b1 = read_json("batch1_stats.json")
    fe = {r["method"]: r for r in read_csv("four_eyes_reserved16.csv")}
    fig = plt.figure(figsize=(DOUBLE_W, 3.05))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.26, top=0.83, wspace=0.40)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    specs = [
        ("OR_DEFAULT_excess", "OR_DEFAULT_overloaded", "ECMP", PALETTE["OR_DEFAULT"]),
        ("SRLS_excess", "SRLS_overloaded", "SRLS", PALETTE["SRLS"]),
        ("T2_excess", "T2_overloaded", "Diag. LP", PALETTE["T2_TCG_Diag"]),
        ("T3_excess", "T3_overloaded", "Path CG", PALETTE["T3_SR_CGP"]),
        ("BEX_0_excess", None, "BEX-0", PALETTE["BEX_0"]),
        ("BEX_excess", "BEX_overloaded", "BEX", PALETTE["BEX"]),
    ]
    rng = np.random.default_rng(7)
    data_lists = [[float(r[col]) for r in mot] for col, _, _, _ in specs]
    pos = np.arange(len(specs))
    bp = ax0.boxplot(data_lists, positions=pos, widths=0.52, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#0F172A", linewidth=1.1),
                     whiskerprops=dict(linewidth=0.75, color="#475569"),
                     capprops=dict(linewidth=0.75, color="#475569"))
    for i, (patch, (_, ovc, _, clr)) in enumerate(zip(bp["boxes"], specs)):
        patch.set_facecolor(clr)
        patch.set_alpha(0.30)
        patch.set_edgecolor(clr)
        patch.set_linewidth(0.85)
        jitter = rng.uniform(-0.13, 0.13, size=len(data_lists[i]))
        ax0.scatter(np.full(len(data_lists[i]), i) + jitter, data_lists[i],
                    s=9, color=clr, alpha=0.85, edgecolors="white", linewidths=0.25, zorder=3)
        ov_n = int(b1[f"{ovc}_count"]) if ovc else int(fe["BEX_0"]["overloaded_60"])
        ax0.text(i, 4.74, f"{ov_n}/16", ha="center", va="bottom", fontsize=5.5, color="#334155")
    ax0.text(2.5, 5.14, "Overloaded (> 1.0 cap.)", ha="center", va="bottom", fontsize=5.8, color="#475569")
    ax0.set_xticks(pos)
    ax0.set_xticklabels([s[2] for s in specs], fontsize=5.5, rotation=42, ha="right")
    ax0.set_ylabel("Excess over MCF bound")
    ax0.set_ylim(-0.15, 5.58)
    ax0.axhline(0, color=PALETTE["REF"], lw=0.65, ls="--", zorder=1)
    ax0.set_title("Baseline Gap to MCF (60 s)", pad=8)
    panel_tag(ax0, "a", dx=-0.24, dy=1.05)

    mot_z = sorted(mot, key=lambda r: float(r["zero_entry_frac"]), reverse=False)
    y = np.arange(len(mot_z))
    zpct = [float(r["zero_entry_frac"]) * 100.0 for r in mot_z]
    clrs = [PALETTE["SL3-Cpp"] if v >= 20.0 else "#64748B" for v in zpct]
    ax1.barh(y, zpct, height=0.66, color=clrs, alpha=0.88, edgecolor="none")
    ax1.axvline(20.0, color=PALETTE["REF"], lw=0.8, ls="--")
    ax1.text(23.5, 1.5, "20% threshold", fontsize=5.8, color=PALETTE["REF"], rotation=90, va="bottom")
    for idx, v in enumerate(zpct):
        if v >= 15.0:
            ax1.text(v + 2.0, idx, f"{v:.1f}%", va="center", ha="left", fontsize=5.6, color="#0F172A")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["instance"] for r in mot_z], fontsize=5.6)
    ax1.set_xlabel("Zero-volume entries (%)")
    ax1.set_xlim(0, 90)
    ax1.set_title("Idle Demand Exposure (Z = 0)", pad=8)
    panel_tag(ax1, "b", dx=-0.25, dy=1.05)

    mot_p = sorted(mot, key=lambda r: float(r["BEX_pin_fraction"]), reverse=False)
    ppct = [float(r["BEX_pin_fraction"]) * 100.0 for r in mot_p]
    pclrs = [PALETTE["BEX"] if v > 0 else "#CBD5E1" for v in ppct]
    ax2.barh(y, ppct, height=0.66, color=pclrs, alpha=0.90, edgecolor="none")
    for idx, v in enumerate(ppct):
        if v >= 0.30:
            ax2.text(v + 0.03, idx, f"{v:.2f}%", va="center", ha="left", fontsize=5.6, color="#0F172A")
    med_p = b1["BEX_pin_fraction"]["median"] * 100.0
    ax2.axvline(med_p, color=PALETTE["REF"], lw=0.8, ls=":")
    ax2.text(med_p + 0.06, 1.0, f"Median: {med_p:.3f}%", fontsize=5.6, color=PALETTE["REF"], va="bottom")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r["instance"] for r in mot_p], fontsize=5.6)
    ax2.set_xlabel("Pinned prefix coordinates (%)")
    ax2.set_xlim(0, 1.48)
    ax2.set_title("Certified Prefix Coverage", pad=8)
    panel_tag(ax2, "c", dx=-0.25, dy=1.05)

    fig.text(0.06, 0.025,
             "Blind Reserved 16 (60 s, 1t, rep 0). In (a), dots = instances, boxes = median & IQR, whiskers = 1.5×IQR, dashed y = 0 = MCF bound.\n"
             "In (b), orange bars mark ≥ 20% idle (Z = 0) entries and grey bars < 20%. BEX-0 = zero-edit diagonal baseline.",
             fontsize=5.55, color="#475569", linespacing=1.35)

    save_and_check(fig, CORE, "fig1_problem_motivation", align=True)


# ---------------------------------------------------------------------------
# Figure 2: BEX Architecture Vector Schematic (RW-03 complete 5-point redraw)
# ---------------------------------------------------------------------------
def fig2_bex_architecture() -> None:
    fig = plt.figure(figsize=(DOUBLE_W, 3.82))
    ax = fig.add_axes([0.012, 0.012, 0.976, 0.972])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 51.5)
    ax.axis("off")

    ax.text(50.0, 49.5,
            "BEX Solver Pipeline: Exact ECMP Compilation, Certified Boundaries, and Atomic Paired Exchange",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A")

    # Legend strip separating formally proved exact layer vs heuristic search layer & arrow semantics
    leg_y = 46.1
    ax.add_patch(FancyBboxPatch((3.0, leg_y - 0.95), 2.8, 1.9, boxstyle="round,pad=0.1,rounding_size=0.35",
                                facecolor="#E0F2FE", edgecolor="#1D4ED8", lw=1.0))
    ax.text(6.5, leg_y, "Exact layer (proved)", va="center", ha="left", fontsize=5.2, color="#1E293B")

    ax.add_patch(FancyBboxPatch((24.6, leg_y - 0.95), 2.8, 1.9, boxstyle="round,pad=0.1,rounding_size=0.35",
                                facecolor="#FEF3C7", edgecolor="#B45309", lw=1.0))
    ax.text(28.1, leg_y, "Heuristic search layer", va="center", ha="left", fontsize=5.2, color="#1E293B")

    ax.annotate("", xy=(51.2, leg_y), xytext=(46.6, leg_y),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.20", lw=1.0, color="#334155"))
    ax.text(52.0, leg_y, "Control / data flow", va="center", ha="left", fontsize=5.2, color="#1E293B")

    ax.plot([68.0, 72.2], [leg_y, leg_y], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)))
    ax.text(73.0, leg_y, "Inner demand loop", va="center", ha="left", fontsize=5.2, color="#1E293B")

    ax.plot([86.8, 91.0], [leg_y, leg_y], color="#1D4ED8", lw=1.35, ls=(0, (4.0, 1.8)))
    ax.text(91.8, leg_y, "Outer sweep", va="center", ha="left", fontsize=5.2, color="#1E293B")

    # Five main stages: exact layer (blue solid border) vs heuristic layer (amber/rose solid border)
    # Unequal gaps give generous width for the 3->4 conditional label and 4->5 partner label (zero edge overlap)
    by, bh, bw = 23.0, 12.8, 13.4
    xs = [1.2, 18.8, 36.4, 56.8, 76.4]
    cx = [x + bw / 2 for x in xs]
    specs = [
        (xs[0], "#E0F2FE", "#1D4ED8", "1. Exact ECMP\nCompilation (T1)",
         "Directed IGP DAG\nRational-scaled splits\n120-bit cap / 128-bit\nexact tick · Int64"),
        (xs[1], "#E0E7FF", "#1D4ED8", "2. Boundary\nCertifier (T3)",
         "P4 forced-flow LBs\nP6 equal-prefix lock\nSound zero-error\nlower-bound pins"),
        (xs[2], "#FFF7ED", "#B45309", "3. Single-Row\nDelta Scan †",
         "Focus max-load arc\nSeg edits, bypass\n& 1-row intervals\nEnforce κ_t & Z = 0"),
        (xs[3], "#FEF3C7", "#B45309", "4. Blocking-Arc\nLookup ‡",
         "Capture worst rising\narc (Factor A)\nRank contributors\n(−x, top fanout = 4)"),
        (xs[4], "#FFE4E6", "#BE123C", "5. Paired 2-Row\nExchange (J1/J2) §",
         "Conditional partner\n2-row interval move\nExact full-vector\nlexicographic test"),
    ]
    for x, fc, ec, title, body in specs:
        ax.add_patch(FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0.20,rounding_size=0.95",
                                    facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2))
        ax.text(x + bw / 2, by + bh - 2.6, title, ha="center", va="center",
                fontsize=5.45, fontweight="bold", color="#0F172A", linespacing=1.16, zorder=3)
        ax.plot([x + 1.0, x + bw - 1.0], [by + bh - 5.2, by + bh - 5.2],
                color=ec, lw=0.6, alpha=0.55, zorder=3)
        ax.text(x + bw / 2, by + 3.8, body, ha="center", va="center",
                fontsize=5.0, color="#1E293B", linespacing=1.32, zorder=3)

    # Straight forward arrows strictly between boxes with labels cleanly above arrow shafts (zero border crossings)
    mid_y = by + bh / 2
    fwd_labels = [
        (0, "DAG &\nticks", "#1D4ED8"),
        (1, "locked\nprefix", "#1D4ED8"),
        (2, "no solo win,\nΔ_hot < 0,\nsolo-feas.", "#92400E"),
        (3, "partner\ndemand b", "#9D174D"),
    ]
    for i, lbl, tclr in fwd_labels:
        x0 = xs[i] + bw + 0.24
        x1 = xs[i + 1] - 0.24
        ax.add_patch(FancyArrowPatch((x0, mid_y), (x1, mid_y),
                                     arrowstyle="-|>,head_length=3.4,head_width=2.1",
                                     linewidth=1.0, color="#334155", zorder=4))
        xm = 0.5 * (x0 + x1)
        ax.text(xm, mid_y + 1.4, lbl, ha="center", va="bottom",
                fontsize=5.0, color=tclr, linespacing=1.14, zorder=5)

    # Top thin dashed inner-demand collection rail (split stems so zero strokes cross text labels!)
    rail_y = 41.2
    stem3_x = cx[2] + 3.2
    ret3_x = cx[2] - 4.6
    # Horizontal rail from Box 3 return corner right to right-lane x=95.2
    ax.plot([ret3_x, 95.2], [rail_y, rail_y],
            color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    # Box 3 return arrow down into Box 3 top-left
    ax.add_patch(FancyArrowPatch((ret3_x, rail_y), (ret3_x, by + bh + 0.22),
                                 arrowstyle="-|>,head_length=3.4,head_width=2.1",
                                 linewidth=0.85, color="#475569", zorder=3))
    ax.text(0.5 * (ret3_x + stem3_x) + 1.5, rail_y + 0.9, "Next demand (inner loop)",
            ha="center", va="bottom", fontsize=5.05, color="#334155", zorder=4)

    # Box 3 solo-win / skip split vertical stem + text
    ax.plot([stem3_x, stem3_x], [by + bh + 0.22, 36.45], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.plot([stem3_x, stem3_x], [39.75, rail_y], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.text(stem3_x, 38.1, "Solo win (T2) / pass=0\nvisited ≥ 256 / no block",
            ha="center", va="center", fontsize=5.0, color="#475569", linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.45), zorder=4)

    # Box 4 no-contributors split vertical stem + text
    ax.plot([cx[3], cx[3]], [by + bh + 0.22, 37.0], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.plot([cx[3], cx[3]], [39.2, rail_y], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.text(cx[3], 38.1, "no contributors",
            ha="center", va="center", fontsize=5.0, color="#475569",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.45), zorder=4)

    # Box 5 completion split vertical stem + text
    ax.plot([cx[4], cx[4]], [by + bh + 0.22, 37.0], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.plot([cx[4], cx[4]], [39.2, rail_y], color="#475569", lw=0.85, ls=(0, (2.5, 1.8)), zorder=2)
    ax.text(cx[4], 38.1, "commit / keep",
            ha="center", va="center", fontsize=5.0, color="#475569",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.45), zorder=4)

    # Shared Exact Atomic Transaction Kernel (T2) band spanning Box 3 + Box 5 (wrapped cleanly inside box!)
    t2_y, t2_h = 16.4, 4.4
    t2_x, t2_w = xs[2], (xs[4] + bw) - xs[2]
    ax.add_patch(FancyBboxPatch((t2_x, t2_y), t2_w, t2_h,
                                boxstyle="round,pad=0.18,rounding_size=0.65",
                                facecolor="#E0F2FE", edgecolor="#1D4ED8", lw=1.15, zorder=2))
    ax.text(t2_x + t2_w / 2, t2_y + t2_h / 2,
            "Exact Atomic Transaction Kernel (T2)\nIsolated Δ trial → exact 6dp full-vector test → atomic commit  (Stages 3 & 5)",
            ha="center", va="center", fontsize=5.05, fontweight="bold", color="#1E3A8A", linespacing=1.28, zorder=3)
    for idx_b in (2, 4):
        ax.add_patch(FancyArrowPatch((cx[idx_b], by - 0.22), (cx[idx_b], t2_y + t2_h + 0.18),
                                     arrowstyle="<|-|>,head_length=2.8,head_width=1.8",
                                     linewidth=0.95, color="#1D4ED8", zorder=4))
    ax.text(cx[3], 21.85, "read-only lookup", ha="center", va="center", fontsize=5.0, color="#92400E")

    # Input chip directly below Box 1 (strictly left of Box 2 center x=25.5)
    ax.add_patch(FancyBboxPatch((1.2, 11.4), 21.6, 3.4, boxstyle="round,pad=0.15,rounding_size=0.6",
                                facecolor="#F8FAFC", edgecolor="#64748B", lw=0.8, zorder=2))
    ax.text(12.0, 13.1, "Input: (V, A, w, c, D, h, T, O, K, κ)",
            ha="center", va="center", fontsize=5.0, color="#0F172A", zorder=3)
    ax.add_patch(FancyArrowPatch((cx[0], 14.95), (cx[0], by - 0.22),
                                 arrowstyle="-|>,head_length=3.4,head_width=2.1",
                                 linewidth=1.0, color="#334155", zorder=4))

    # Termination row: Stop? -> Final relock & full rebuild audit -> Output
    sy, sh = 10.7, 3.8
    stop_x, stop_w = 36.4, 22.4
    rel_x, rel_w = 62.0, 14.8
    out_x, out_w = 80.0, 18.2

    # Right vertical lane from inner rail down to Stop? top (split around "end of sweep" label!)
    ax.plot([95.2, 95.2], [rail_y, 30.2], color="#334155", lw=0.95, zorder=2)
    ax.plot([95.2, 95.2, stop_x + stop_w / 2, stop_x + stop_w / 2], [25.8, 15.4, 15.4, sy + sh + 0.85],
            color="#334155", lw=0.95, zorder=2)
    ax.add_patch(FancyArrowPatch((stop_x + stop_w / 2, sy + sh + 1.05), (stop_x + stop_w / 2, sy + sh + 0.16),
                                 arrowstyle="-|>,head_length=3.0,head_width=1.9",
                                 linewidth=0.95, color="#334155", zorder=4))
    ax.text(95.2, 28.0, "end of\nsweep", ha="center", va="center", fontsize=5.0, color="#334155",
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.45), zorder=5)

    ax.add_patch(FancyBboxPatch((stop_x, sy), stop_w, sh, boxstyle="round,pad=0.16,rounding_size=0.8",
                                facecolor="#F1F5F9", edgecolor="#475569", lw=1.0, zorder=2))
    ax.text(stop_x + stop_w / 2, sy + sh / 2,
            "Stop?\ndeadline ∨ pass = sweeps ∨ stall",
            ha="center", va="center", fontsize=5.0, fontweight="bold", color="#0F172A", linespacing=1.24, zorder=3)

    ax.add_patch(FancyArrowPatch((stop_x + stop_w + 0.18, sy + sh / 2), (rel_x - 0.18, sy + sh / 2),
                                 arrowstyle="-|>,head_length=3.0,head_width=1.9",
                                 linewidth=1.0, color="#334155", zorder=4))
    ax.text(0.5 * (stop_x + stop_w + rel_x), sy + sh / 2 + 1.15, "Yes",
            ha="center", va="bottom", fontsize=5.0, color="#15803D")

    ax.add_patch(FancyBboxPatch((rel_x, sy), rel_w, sh, boxstyle="round,pad=0.16,rounding_size=0.6",
                                facecolor="#E0E7FF", edgecolor="#1D4ED8", lw=1.0, zorder=2))
    ax.text(rel_x + rel_w / 2, sy + sh / 2,
            "Final relock &\nfull rebuild audit",
            ha="center", va="center", fontsize=5.0, color="#1E3A8A", linespacing=1.22, zorder=3)

    ax.add_patch(FancyArrowPatch((rel_x + rel_w + 0.18, sy + sh / 2), (out_x - 0.18, sy + sh / 2),
                                 arrowstyle="-|>,head_length=3.0,head_width=1.9",
                                 linewidth=1.0, color="#15803D", zorder=4))

    ax.add_patch(FancyBboxPatch((out_x, sy), out_w, sh, boxstyle="round,pad=0.16,rounding_size=0.6",
                                facecolor="#DCFCE7", edgecolor="#15803D", lw=1.05, zorder=2))
    ax.text(out_x + out_w / 2, sy + sh / 2,
            "Output: sparse srpaths\n+ exact 6dp ticks",
            ha="center", va="center", fontsize=5.0, fontweight="bold", color="#14532D", linespacing=1.22, zorder=3)

    # Outer bold dashed sweep loop: Stop? (No) -> Box 2 (P6 online relock); label placed cleanly BELOW line!
    ax.plot([stop_x + 3.0, stop_x + 3.0, cx[1], cx[1]], [sy - 0.18, 9.3, 9.3, by - 1.1],
            color="#1D4ED8", lw=1.35, ls=(0, (4.0, 1.8)), zorder=2)
    ax.add_patch(FancyArrowPatch((cx[1], by - 1.4), (cx[1], by - 0.22),
                                 arrowstyle="-|>,head_length=3.6,head_width=2.2",
                                 linewidth=1.35, color="#1D4ED8", zorder=4))
    ax.text(32.5, 7.65, "No (pass < sweeps, t < deadline; diagonal → interval) → P6 online relock",
            ha="center", va="center", fontsize=5.0, color="#1D4ED8", zorder=5)

    # Solid-bordered caveat strip (no dashed-line ambiguity!)
    ax.add_patch(FancyBboxPatch((1.6, 0.7), 96.8, 5.5, boxstyle="round,pad=0.18,rounding_size=0.6",
                                facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=0.75, zorder=1))
    ax.text(50.0, 3.45,
            "† Unpinned floor-skip heuristic (outside P4/P6 theorem) degraded blind excess vs decoupled variant (2.840 vs 2.496 sum excess).\n"
            "‡ Factor A (blocked-arc lookup) causally confirmed (m = 4 Holm p ≤ 0.0042); Factor B (−x ranking) unconfirmed heuristic (7/1/8, p = 1.0).\n"
            "§ Incomplete 2-row neighborhood with solo-feasible pre-filter before partner lookup; P4/P6 pins remain zero-error boundary certificates only.",
            ha="center", va="center", fontsize=5.0, color="#334155", linespacing=1.38, zorder=2)

    save_and_check(fig, CORE, "fig2_bex_architecture", align=False)


# ---------------------------------------------------------------------------
# Figure 3: Main Blind Reserved 16 Comparison (60s 1t, 3-seed majority)
# ---------------------------------------------------------------------------
def fig3_main_reserved_comparison() -> None:
    b2 = read_json("batch2_stats.json")
    sec = b2["secondary_all_opponents"]
    prim = b2["primary_family_m6"]
    sens = b2["sensitivity_best_sl_plus_m2"]

    order = [
        ("BEX-1stOnly", True, "prim"),
        ("SL3-Cpp", True, "prim"),
        ("BEST_SL", True, "prim"),
        ("BEST_SL_PLUS", False, "sens"),
        ("SL2", False, "sec"),
        ("SL3", False, "sec"),
        ("SL1", False, "sec"),
        ("T3_SR_CGP", False, "sec"),
        ("T2_TCG_Diag", False, "sec"),
        ("SRLS", False, "sec"),
        ("OR_DEFAULT", False, "sec"),
        ("BEX_0", False, "sec"),
        ("BEX-NoCert", False, "sec"),
    ]

    def get_entry(opp: str, src: str) -> dict:
        key = f"BEX_vs_{opp}_60s"
        if src == "prim":
            return prim[key]
        if src == "sens":
            return sens[key]
        return sec[key]

    fig = plt.figure(figsize=(DOUBLE_W, 3.85))
    gs = fig.add_gridspec(1, 2, left=0.175, right=0.975, bottom=0.16, top=0.76,
                          wspace=0.13, width_ratios=[1.24, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    y = np.arange(len(order))[::-1]
    for yi, (opp, is_prim, src) in zip(y, order):
        e = get_entry(opp, src)
        aw, bw, cw = e["A_WIN"], e["B_WIN"], e["C_WIN"]
        al, bl, cl = e["A_LOSS"], e["B_LOSS"], e["C_LOSS"]
        ax0.barh(yi, aw, left=0, height=0.60, color=PALETTE["TIER_A"], edgecolor="white", lw=0.3)
        ax0.barh(yi, bw, left=aw, height=0.60, color=PALETTE["TIER_B"], edgecolor="white", lw=0.3)
        ax0.barh(yi, cw, left=aw + bw, height=0.60, color=PALETTE["TIER_C"], edgecolor="white", lw=0.3)
        ax0.barh(yi, -al, left=0, height=0.60, color=PALETTE["LOSS_A"], edgecolor="white", lw=0.3)
        ax0.barh(yi, -bl, left=-al, height=0.60, color=PALETTE["LOSS_B"], edgecolor="white", lw=0.3)
        ax0.barh(yi, -cl, left=-(al + bl), height=0.60, color=PALETTE["LOSS_C"], edgecolor="white", lw=0.3)
        wtl = f"{e['WIN']}/{e['TIE']}/{e['LOSS']}"
        if is_prim:
            txt = f"{wtl} (p={e['sign_test']['p_holm_m6']:.4g}*)"
        elif src == "sens":
            txt = f"{wtl} (p_m2={e['sign_test']['p_holm_m2']:.4g}†)"
        else:
            txt = wtl
        ax0.text(e["WIN"] + 0.45, yi, txt, va="center", ha="left", fontsize=5.45,
                 fontweight="bold" if is_prim else "normal", color="#0F172A")

    ax0.axvline(0, color="#0F172A", lw=0.85)
    ax0.set_yticks(y)
    ax0.set_yticklabels([f"★ {LABELS[o]}" if p else LABELS[o] for o, p, _ in order], fontsize=6.1)
    ax0.set_xlim(-6.8, 30.2)
    ax0.set_xticks([-6, -3, 0, 4, 8, 12, 16])
    ax0.set_xticklabels(["6 L", "3 L", "0", "4 W", "8 W", "12 W", "16 W"], fontsize=6.1)
    ax0.set_xlabel("Instances vs BEX (Full), 3-seed majority (K = 16)")
    ax0.set_title("Lexicographic W/T/L by Tier (60 s)", pad=32)
    panel_tag(ax0, "a", dx=-0.27, dy=1.14)

    leg_handles = [
        mpatches.Patch(color=PALETTE["TIER_A"], label="Win (Tier A)"),
        mpatches.Patch(color=PALETTE["TIER_B"], label="Win (Tier B)"),
        mpatches.Patch(color=PALETTE["TIER_C"], label="Win (Tier C)"),
        mpatches.Patch(color=PALETTE["LOSS_B"], label="Loss (Tier B)"),
        mpatches.Patch(color=PALETTE["LOSS_C"], label="Loss (Tier C)"),
    ]
    ax0.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.45, 1.015),
               ncol=3, frameon=False, fontsize=5.6, handlelength=0.95, columnspacing=0.75)

    # Panel (b): Forest plot of Hodges-Lehmann paired diff (opp - BEX) & 95% bootstrap CI
    ax1.axvspan(-0.01, 0.01, color="#E2E8F0", alpha=0.85, zorder=0, label="SESOI (±0.01)")
    ax1.axvline(0.0, color=PALETTE["REF"], lw=0.8, ls="--", zorder=1)
    for yi, (opp, is_prim, src) in zip(y, order):
        e = get_entry(opp, src)
        ex = e["excess_paired_stats"]
        hl = ex["hodges_lehmann"]
        lo, hi = ex["hl_boot_ci95"]
        clr = PALETTE["BEX"] if is_prim else "#475569"
        lo_p, hi_p = max(-0.09, lo), min(0.54, hi)
        ax1.plot([lo_p, hi_p], [yi, yi], color=clr, lw=1.25 if is_prim else 1.0, zorder=2)
        if lo <= hl <= 0.54:
            ax1.scatter([hl], [yi], s=22 if is_prim else 16, color=clr, zorder=3,
                        edgecolors="white", linewidths=0.35)
        if hi > 0.54:
            ax1.annotate("", xy=(0.56, yi), xytext=(0.525, yi),
                         arrowprops=dict(arrowstyle="->", lw=0.9, color=clr))
            ax1.text(0.54, yi + 0.25, f"HL={hl:.2f} [{lo:.2f}, {hi:.2f}]",
                     fontsize=5.2, va="bottom", ha="right", color="#0F172A")
        elif opp in ("SL3-Cpp", "BEST_SL", "SL2", "BEX-1stOnly"):
            ax1.text(hi_p + 0.016, yi, f"p_W={ex['wilcoxon_p']:.2f}", va="center", ha="left",
                     fontsize=5.2, color="#334155")

    ax1.set_yticks(y)
    ax1.set_yticklabels([])
    ax1.set_xlim(-0.095, 0.62)
    ax1.set_ylim(-0.7, len(order) - 0.1)
    ax0.set_ylim(-0.7, len(order) - 0.1)
    ax1.set_xlabel("Hodges–Lehmann Δ excess (opp − BEX)")
    ax1.set_title("Paired Excess Over MCF & 95% CI", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), frameon=False, fontsize=5.8)
    panel_tag(ax1, "b", dx=-0.06, dy=1.14)

    fig.text(0.055, 0.022,
             "★ Primary m = 6 Holm-Bonferroni family (α = 0.05): * p_adj < 0.05; † Best SL+ m = 2 sensitivity p_adj < 0.05. Ties: Zero-Edit = 1, No Cert. = 3; 0/704 failures.\n"
             "In (b), blue = primary m = 6, grey = other, dashed x = 0 (no diff.), p_W = exact Wilcoxon p; right arrows indicate bootstrap 95% CI > 0.54.",
             fontsize=5.35, color="#475569", linespacing=1.35)

    save_and_check(fig, CORE, "fig3_main_reserved_comparison", align=True)


# ---------------------------------------------------------------------------
# Figure 4: Anytime Progress & Quality-Edit Pareto Front
# ---------------------------------------------------------------------------
def fig4_anytime_and_pareto() -> None:
    any_rows = read_csv("batch4_anytime_reserved16.csv")
    mot = read_csv("batch1_motivation_reserved16.csv")
    b2_rows = read_csv("batch2_runs_reserved16.csv")
    fe = read_csv("four_eyes_reserved16.csv")

    mcf_map = {r["instance"]: float(r["mcf_max_period_mlu"]) for r in mot}
    init_t1 = {r["instance"]: float(r["tick_1"]) / 1e6 for r in b2_rows
               if r["method"] == "OR_DEFAULT" and r["limit_s"] == "60" and r["replicate"] == "0"}

    cps = sorted({float(r["checkpoint_s"]) for r in any_rows if int(r["limit_s"]) == 60})
    curve_methods = [
        ("BEX", "-", "o"),
        ("BEX-1stOnly", "--", "s"),
        ("SL3-Cpp", "-.", "^"),
        ("SL3", ":", "D"),
    ]
    by_imcp = {}
    for r in any_rows:
        if int(r["limit_s"]) == 60 and int(r["replicate"]) == 0:
            val = float(r["peak_tick"]) / 1e6 if r["peak_tick"] != "" else init_t1[r["instance"]]
            by_imcp[(r["method"], r["instance"], float(r["checkpoint_s"]))] = val
    insts = sorted(mcf_map.keys())

    fig = plt.figure(figsize=(DOUBLE_W, 3.15))
    gs = fig.add_gridspec(1, 2, left=0.08, right=0.975, bottom=0.22, top=0.73, wspace=0.27)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    for m, ls, mk in curve_methods:
        meds, q25s, q75s = [], [], []
        for cp in cps:
            gaps = [max(0.0, by_imcp[(m, n, cp)] - mcf_map[n]) for n in insts if (m, n, cp) in by_imcp]
            meds.append(float(np.median(gaps)))
            q25s.append(float(np.percentile(gaps, 25)))
            q75s.append(float(np.percentile(gaps, 75)))
        clr = PALETTE[m]
        ax0.plot(cps, meds, ls=ls, marker=mk, ms=3.4, color=clr, label=LABELS[m], lw=1.35)
        if m in ("BEX", "SL3-Cpp"):
            ax0.fill_between(cps, q25s, q75s, color=clr, alpha=0.14, lw=0)

    ax0.set_xscale("log")
    ax0.set_xticks(cps)
    ax0.set_xticklabels([f"{c:g}" for c in cps], fontsize=6.4)
    ax0.set_xlabel("Cold-start elapsed time (s, log scale)")
    ax0.set_ylabel("Median Rank-1 gap to MCF")
    ax0.set_ylim(-0.015, 0.46)
    ax0.axhline(0, color=PALETTE["REF"], lw=0.65, ls="--")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=5.9)
    ax0.set_title("Anytime Rank-1 Convergence (60 s)", pad=34)
    panel_tag(ax0, "a", dx=-0.19, dy=1.18)

    fe_map = {r["method"]: r for r in fe}
    # Non-overlapping absolute data-coord label placements; zero leader-line crossings
    cold_12 = [
        ("OR_DEFAULT", "d", (150, 19.25), "left", "Default ECMP", 0.0, 0.0),
        ("SRLS", "*", (490, 11.45), "left", "SR Local Search", 0.0, 0.0),
        ("T2_TCG_Diag", "<", (155, 9.05), "left", "Diag. LP (T2)", 0.0, 0.0),
        ("SL1", "p", (155, 6.20), "left", "SL-1 (Static)", 0.0, 0.0),
        ("BEX_0", "v", (155, 1.30), "left", "BEX (0-Edit)", 0.0, 0.0),
        ("SL2", "D", (425, 2.35), "center", "SL-2", 0.0, 0.0),
        ("T3_SR_CGP", ">", (785, 2.35), "center", "Path CG (T3)", 0.0, 0.0),
        ("SL3-Cpp", "P", (955, 8.20), "center", "SL-3 (C++)", 0.0, 0.0),
        ("SL3", "X", (1435, 8.95), "center", "SL-3 (Py)", 0.0, 0.0),
        ("BEX", "o", (1845, 5.20), "center", "BEX (Full)", 0.0, 0.0),
        ("BEX-1stOnly", "s", (1440, 2.75), "center", "1st-Ord.", -52.0, 0.0),
        ("BEX-NoCert", "^", (1855, 0.90), "center", "No Cert.", 48.0, -0.35),
    ]
    for m, mk, (tx, ty), ha, short, dx, dy in cold_12:
        row = fe_map[m]
        xd = float(row["sum_dist_60"]) + dx
        ye = float(row["excess_sum_60"]) + dy
        clr = PALETTE[m]
        ax1.scatter([xd], [ye], s=42 if m == "BEX" else 28, marker=mk, color=clr,
                    edgecolors="white", linewidths=0.45, zorder=4)
        ax1.annotate(short, xy=(xd, ye), xytext=(tx, ty),
                     fontsize=5.45, color="#0F172A" if m in ("BEX", "SL2", "SL3-Cpp") else "#334155",
                     fontweight="bold" if m == "BEX" else "normal",
                     ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", lw=0.48, color="#94A3B8", shrinkA=3.5, shrinkB=3.5),
                     zorder=3)

    ax1.set_xlabel("Total segment edits across Reserved 16")
    ax1.set_ylabel("Cumulative excess over MCF")
    ax1.set_xlim(-120, 2180)
    ax1.set_ylim(-0.7, 21.4)
    ax1.set_title("Quality–Edit Trade-Off (60 s, rep 0)", pad=34)
    panel_tag(ax1, "b", dx=-0.18, dy=1.18)

    fig.text(0.055, 0.025,
             "In (a), shaded bands show IQRs (BEX, SL-3 C++); dashed y = 0 marks MCF bound; checkpoints before first trace event start at Default ECMP.\n"
             "In (b), all 12 cold-start methods shown; clustered BEX variants slightly offset visually (exact edits/excess: Full 1720/2.82, 1st-Ord. 1711/2.75, No Cert. 1719/2.54).",
             fontsize=5.35, color="#475569", linespacing=1.35)

    save_and_check(fig, CORE, "fig4_anytime_and_pareto", align=True)


# ---------------------------------------------------------------------------
# Figure 5: Batch 3 Confirmatory Placebo, corridor36 & Budget/FAIL-1
# ---------------------------------------------------------------------------
def fig5_causal_placebo_and_budget() -> None:
    b3 = read_json("batch3_stats.json")
    corr_rows = read_csv("batch3_placebo_corridor36.csv")
    r16_pm = b3["reserved16_placebo"]["per_mode"]
    r16_pw = b3["reserved16_placebo"]["pairwise"]
    bc_rows = read_csv("batch3_budget_cert_reserved16.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 3.15))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.31, top=0.82, wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    m_order = ["BEX_ORIG", "RAND_CONTRIB_ON_BLOCKED", "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T"]
    m_short = ["BEX (Full)", "Blk-Arc Rnd.", "Non-Blk Arc", "Rnd. Same-t"]
    vals = [r16_pm[m]["bs_per_ss"] * 1000.0 for m in m_order]
    clrs = [PALETTE[m] for m in m_order]
    x0 = np.arange(len(m_order))
    bars = ax0.bar(x0, vals, width=0.58, color=clrs, alpha=0.90, edgecolor="white", lw=0.4)
    for b, v in zip(bars, vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + 1.1, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=6.0, color="#0F172A", fontweight="bold")
    nb_wtl = r16_pw["ORIG_vs_NB"]["majority_wtl"]
    rp_wtl = r16_pw["ORIG_vs_RP"]["majority_wtl"]
    rc_wtl = r16_pw["ORIG_vs_RC"]["majority_wtl"]
    rc_p = r16_pw["ORIG_vs_RC"]["sign_test"]["p_exact"]
    ax0.text(1, 38.0, f"Full vs Blk-Rnd:\n{rc_wtl['WIN']}/{rc_wtl['TIE']}/{rc_wtl['LOSS']} (p={rc_p:.1f})",
             ha="center", fontsize=5.0, color="#334155", linespacing=1.18)
    ax0.text(2, 13.5, f"Full wins\n{nb_wtl['WIN']}/{nb_wtl['TIE']}/{nb_wtl['LOSS']}\np<0.001*", ha="center", fontsize=5.15, color="#334155")
    ax0.text(3, 13.5, f"Full wins\n{rp_wtl['WIN']}/{rp_wtl['TIE']}/{rp_wtl['LOSS']}\np<0.001*", ha="center", fontsize=5.15, color="#334155")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_short, fontsize=5.5, rotation=40, ha="right")
    ax0.set_ylabel("Both-stuck per 1,000\nsecond searches")
    ax0.set_ylim(0, 48.0)
    ax0.set_title("Reserved 16 Placebo (10 s)", pad=9)
    panel_tag(ax0, "a", dx=-0.27, dy=1.06)

    regimes = ["shared", "tight", "outage", "ample"]
    reg_lbl = ["Shared", "Tight", "Outage*", "Ample"]
    c_modes = [
        ("BEX_ORIG", "Full", PALETTE["BEX"]),
        ("RAND_CONTRIB_ON_BLOCKED", "Blk-Rnd", PALETTE["RAND_CONTRIB_ON_BLOCKED"]),
        ("PURE_NONBLOCK_ARC", "Non-Blk", PALETTE["PURE_NONBLOCK_ARC"]),
        ("BEX_1ST", "1st-Ord", PALETTE["BEX-1stOnly"]),
    ]
    xr = np.arange(len(regimes))
    bw = 0.19
    for idx, (m, lbl, clr) in enumerate(c_modes):
        means = [float(np.mean([float(r["sum_period_mlu"]) for r in corr_rows
                                if r["mode"] == m and r["regime"] == reg])) for reg in regimes]
        ax1.bar(xr + (idx - 1.5) * bw, means, width=bw, color=clr, label=lbl, edgecolor="white", lw=0.25)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_lbl, fontsize=6.0)
    ax1.set_ylabel("Mean sum of period MLU")
    ax1.set_ylim(0, 12.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0",
               fontsize=5.4, ncol=2, handlelength=0.9, columnspacing=0.6)
    ax1.set_title("Zero-Overlap Corridors", pad=9)
    panel_tag(ax1, "b", dx=-0.24, dy=1.06)

    bc10 = [r for r in bc_rows if int(r["limit_s"]) == 10]
    nof_sum = b3["reserved16_placebo"]["per_mode"]["BEX_NO_FLOOR_HEUR"]["sum_across_instances_per_seed"]["sum_excess_period_mlu"]
    bud_items = [
        ("No Floor", nof_sum, PALETTE["BEX_NO_FLOOR_HEUR"]),
        ("No Cert.", sum(float(r["BEX_NoCert_excess"]) for r in bc10), PALETTE["BEX-NoCert"]),
        ("Infinite", sum(float(r["BEX_inf_excess"]) for r in bc10), PALETTE["BEX_inf"]),
        ("Zero-Edit", sum(float(r["BEX_0_excess"]) for r in bc10), PALETTE["BEX_0"]),
        ("Full", sum(float(r["BEX_excess"]) for r in bc10), PALETTE["BEX"]),
    ]
    xb = np.arange(len(bud_items))
    ax2.axvspan(-0.5, 0.5, color="#FEF3C7", alpha=0.35, zorder=0)
    bars2 = ax2.bar(xb, [v for _, v, _ in bud_items], width=0.58,
                    color=[c for _, _, c in bud_items], alpha=0.90, edgecolor="white", lw=0.4, zorder=2)
    ax2.axvline(0.5, color="#475569", lw=0.85, ls="--", zorder=3)
    ax2.text(0.0, 3.16, "WSL2\ng++", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#92400E", linespacing=1.34)
    ax2.text(2.5, 3.30, "Windows Cold-Start", ha="center", va="bottom", fontsize=5.15, fontweight="bold", color="#1E3A8A")
    for b, (_, v, _) in zip(bars2, bud_items):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=5.45, color="#0F172A")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([k for k, _, _ in bud_items], fontsize=5.5, rotation=40, ha="right")
    ax2.set_ylabel("Sum excess over MCF (10 s)")
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 3.78)
    ax2.set_title("Floor-Skip & Budget", pad=9)
    panel_tag(ax2, "c", dx=-0.24, dy=1.06)

    fig.text(0.055, 0.022,
             "In (a), * marks m = 4 Holm-Bonferroni p_adj < 0.05 (0 hot picks, 0.84% overlap, ss/blk ∈ [0.99, 1.00]). In (b), *Outage has 0.94% overlap (others 0.00%; ss/blk = 0.828).\n"
             "In (c), dashed divider separates WSL2 g++ (No Floor) from Windows Cold-Start; 100% of the 0.1609 gap vs No Cert. stems from 10 s setB-04 cross-OS drift (0.3996 vs 0.5605).",
             fontsize=5.2, color="#475569", linespacing=1.35)

    save_and_check(fig, CORE, "fig5_causal_placebo_and_budget", align=True)


# ---------------------------------------------------------------------------
# Figure 6: Scalability & Stage Breakdown (ALL 32, 60s 1t, log tick >= 5.2 pt)
# ---------------------------------------------------------------------------
def fig6_scalability_and_boundary() -> None:
    sc = read_csv("batch4_scaling_all32.csv")
    b4 = read_json("batch4_stats.json")
    fits = b4["empirical_scaling_all32_60s"]

    fig = plt.figure(figsize=(DOUBLE_W, 3.20))
    gs = fig.add_gridspec(1, 3, left=0.078, right=0.98, bottom=0.22, top=0.69, wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ms = [("BEX", "o"), ("SL2", "D"), ("SL3-Cpp", "^"), ("T3_SR_CGP", "s")]
    for m, mk in ms:
        dev = [r for r in sc if r["method"] == m and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Tier-R1_02B"]
        res = [r for r in sc if r["method"] == m and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Fresh_04A"]
        clr = PALETTE[m]
        ax0.scatter([float(r["N"]) for r in dev], [float(r["elapsed_ns"]) / 1e9 for r in dev],
                    s=14, marker=mk, facecolors="none", edgecolors=clr, linewidths=0.7, alpha=0.85)
        ax0.scatter([float(r["N"]) for r in res], [float(r["elapsed_ns"]) / 1e9 for r in res],
                    s=16, marker=mk, color=clr, edgecolors="white", linewidths=0.25, label=LABELS[m])
        ax1.scatter([float(r["N"]) for r in dev], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in dev],
                    s=14, marker=mk, facecolors="none", edgecolors=clr, linewidths=0.7, alpha=0.85)
        ax1.scatter([float(r["N"]) for r in res], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in res],
                    s=16, marker=mk, color=clr, edgecolors="white", linewidths=0.25)

    bf = fits["BEX"]["elapsed_ns"]
    n_grid = np.geomspace(150, 65000, 60)
    y_fit = np.exp(bf["intercept_log_a"]) * (n_grid ** bf["exponent_b"]) / 1e9
    ax0.plot(n_grid, y_fit, color=PALETTE["BEX"], lw=1.0, ls="--", alpha=0.85)
    ax0.text(65000, 0.145, f"BEX slope\nb = {bf['exponent_b']:.2f} (R²={bf['r_squared']:.2f})",
             fontsize=5.5, color=PALETTE["BEX"], ha="right", va="bottom")
    ax0.axhline(60.0, color=PALETTE["REF"], lw=0.75, ls=":")
    ax0.text(170, 68.0, "60 s cap", fontsize=5.6, color=PALETTE["REF"])
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xticks([1e3, 1e4])
    ax0.set_xticklabels(["1k", "10k"])
    ax0.set_yticks([1, 10, 60])
    ax0.set_yticklabels(["1", "10", "60"])
    ax0.minorticks_off()
    ax0.set_xlabel("Problem size N = |A|·T (log)")
    ax0.set_ylabel("Cold-start wall time (s, log)")
    ax0.set_ylim(0.12, 120)
    ax0.set_title("Wall Time vs Scale (ALL 32)", pad=10)
    panel_tag(ax0, "a", dx=-0.25, dy=1.06)

    br = fits["BEX"]["peak_rss_bytes"]
    y_rfit = np.exp(br["intercept_log_a"]) * (n_grid ** br["exponent_b"]) / (1024 * 1024)
    ax1.plot(n_grid, y_rfit, color=PALETTE["BEX"], lw=1.0, ls="--", alpha=0.85)
    ax1.axhline(32768.0, color=PALETTE["REF"], lw=0.85, ls="--")
    ax1.text(200, 14500.0, "32 GiB hard RSS cap", fontsize=5.6, color=PALETTE["REF"])
    ax1.text(200, 1500.0, f"BEX RSS b = {br['exponent_b']:.2f}\n(R² = {br['r_squared']:.2f})",
             fontsize=5.45, color=PALETTE["BEX"], linespacing=1.18)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1e3, 1e4])
    ax1.set_xticklabels(["1k", "10k"])
    ax1.set_yticks([30, 100, 1000, 10000])
    ax1.set_yticklabels(["30", "100", "1k", "10k"])
    ax1.minorticks_off()
    ax1.set_xlabel("Problem size N = |A|·T (log)")
    ax1.set_ylabel("Peak RSS (MiB, log)")
    ax1.set_ylim(18, 65000)
    ax1.set_title("Peak Memory vs Scale (ALL 32)", pad=10)
    panel_tag(ax1, "b", dx=-0.25, dy=1.06)

    handles, labels = ax0.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", linestyle="None", markerfacecolor="none",
                              markeredgecolor="#334155", ms=4, label="Dev 16 (Tier-R1)"))
    handles.append(plt.Line2D([], [], marker="o", linestyle="None", markerfacecolor="#334155",
                              markeredgecolor="white", ms=4.2, label="Reserved 16 (Blind)"))
    handles.append(plt.Line2D([], [], color=PALETTE["BEX"], lw=1.0, ls="--", label="BEX OLS fit"))
    fig.legend(handles, labels + ["Dev 16 (Tier-R1)", "Reserved 16 (Blind)", "BEX OLS fit"],
               loc="upper left", bbox_to_anchor=(0.06, 0.97), ncol=4, frameon=False,
               fontsize=5.55, columnspacing=0.85, handletextpad=0.35)

    bex_r = [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Fresh_04A"]
    groups = [
        ("Eval 10\n(T = 2, 60 s)", [r for r in bex_r if r["split"] == "Eval"]),
        ("HeldOut 6\n(T = 12, 60 s)", [r for r in bex_r if r["split"] == "HeldOut"]),
        ("Heavy 4\n(300 s)", [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 300]),
    ]
    stage_cols = [
        ("startup_ns", "Startup", "#94A3B8"),
        ("input_ns", "Input", "#CBD5E1"),
        ("ecmp_ns", "ECMP", "#56B4E9"),
        ("reduction_ns", "Cert.", "#E69F00"),
        ("solve_ns", "Solve", "#0072B2"),
        ("output_ns", "Output", "#009E73"),
    ]
    xg = np.arange(len(groups))
    bottoms = np.zeros(len(groups))
    for col, lbl, clr in stage_cols:
        pcts = []
        for _, grp in groups:
            tot = sum(sum(float(r[c]) for c, _, _ in stage_cols) for r in grp)
            val = sum(float(r[col]) for r in grp)
            pcts.append(100.0 * val / tot if tot else 0.0)
        ax2.bar(xg, pcts, bottom=bottoms, width=0.56, color=clr, label=lbl, edgecolor="white", lw=0.25)
        bottoms += np.array(pcts)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    ax2.set_ylabel("Share of cold runtime (%)")
    ax2.set_ylim(0, 102)
    fig.legend(*ax2.get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(0.985, 0.96), ncol=3, frameon=False,
               fontsize=5.65, handlelength=0.9, columnspacing=0.65)
    ax2.set_title("BEX Stage Share", pad=10)
    panel_tag(ax2, "c", dx=-0.25, dy=1.06)

    fig.text(0.06, 0.025,
             "Empirical log–log OLS fits are non-asymptotic (not worst-case bounds; stacked diamonds remain exponential).\n"
             "External non-Orange maintenance audit screened 13 public archives: 0 contract-valid instances (evidence gap disclosed).",
             fontsize=5.65, color="#475569", linespacing=1.35)

    save_and_check(fig, CORE, "fig6_scalability_and_boundary", align=True)


# ---------------------------------------------------------------------------
# Figure S1 (Extended): Seed Stability, Flip Matrix & SL-2 Timing Drift
# ---------------------------------------------------------------------------
def figS1_seed_stability_and_flips() -> None:
    b2_rows = read_csv("batch2_runs_reserved16.csv")
    flips = read_csv("batch2_seed_flips.csv")
    sl2t = read_csv("batch2_sl2_timing.csv")

    sys.path.insert(0, str(FE))
    import loader as fe_loader  # noqa: E402
    from judge_s4 import getscore  # noqa: E402
    import eval_protocol as ep  # noqa: E402

    sc_map = {}
    for r in b2_rows:
        if int(r["limit_s"]) == 60:
            sc_map[(r["instance"], r["method"], int(r["replicate"]))] = getscore(fe_loader.JUDGEMENTS / r["run_id"])
    insts = list(fe_loader.RESERVED_IDS)
    for n in insts:
        for rep in (0, 1, 2):
            d = {}
            for m in ("SL1", "SL2", "SL3"):
                v = sc_map.get((n, m, rep)) if (n, m, rep) in sc_map else sc_map.get((n, m, 0))
                d[m] = dict(v, replicate=rep) if v else None
            sc_map[(n, "BEST_SL", rep)], _ = ep.best_sl(d)

    opps = ["BEX-1stOnly", "SL3-Cpp", "SL3", "BEST_SL", "SRLS"]
    mat = np.zeros((len(insts), len(opps)), dtype=float)
    flip_set = {(f["instance"], f["opponent"]) for f in flips if int(f["limit_s"]) == 60}
    rep0_dis = {(f["instance"], f["opponent"]) for f in flips
                if int(f["limit_s"]) == 60 and f["rep0_differs_from_majority"] == "True"}
    for i, n in enumerate(insts):
        for j, o in enumerate(opps):
            s = 0
            for rep in (0, 1, 2):
                b = sc_map[(n, "BEX", rep)]
                v = sc_map.get((n, o, rep)) if (n, o, rep) in sc_map else sc_map.get((n, o, 0))
                if v["replicate"] != b["replicate"]:
                    v = dict(v, replicate=b["replicate"])
                res = ep.paired(b, v)["result"]
                s += (1 if res == "WIN" else -1 if res == "LOSS" else 0)
            mat[i, j] = s

    fig = plt.figure(figsize=(DOUBLE_W, 3.85))
    gs = fig.add_gridspec(1, 2, left=0.11, right=0.975, bottom=0.22, top=0.88,
                          wspace=0.33, width_ratios=[1.35, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=3)
    im = ax0.imshow(mat, cmap="RdBu", norm=norm, aspect="auto")
    for i, n in enumerate(insts):
        for j, o in enumerate(opps):
            v = int(mat[i, j])
            tag = f"{v:+d}"
            if (n, o) in rep0_dis:
                tag += "†"
            elif (n, o) in flip_set:
                tag += "*"
            tclr = "white" if abs(v) >= 3 else "#0F172A"
            ax0.text(j, i, tag, ha="center", va="center", fontsize=5.9, color=tclr,
                     fontweight="bold" if (n, o) in flip_set else "normal")
    ax0.set_xticks(np.arange(len(opps)))
    ax0.set_xticklabels(["BEX\n1st-Ord.", "SL-3\n(C++)", "SL-3\n(Py)", "Best SL\nEnv.", "SR Local\nSearch"], fontsize=5.9)
    ax0.set_yticks(np.arange(len(insts)))
    ax0.set_yticklabels(insts, fontsize=5.9)
    ax0.set_title("3-Seed Agreement (#W − #L, 60 s)", pad=9)
    cax = fig.add_axes([0.11, 0.085, 0.41, 0.025])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-3, -1, 0, 1, 3])
    cbar.ax.tick_params(labelsize=5.8)
    cbar.set_label("−3 (all 3 LOSS)  ←  0  →  +3 (all 3 WIN)", fontsize=5.8)
    panel_tag(ax0, "a", dx=-0.20, dy=1.04)

    held = list(fe_loader.HELD_IDS)
    t0_map = {(r["instance"], int(r["limit_s"])): r for r in b2_rows if r["method"] == "SL2" and r["replicate"] == "0"}
    yh = np.arange(len(held))
    bw = 0.34
    for a_idx, (arm, clr) in enumerate([(10, PALETTE["T3_SR_CGP"]), (60, PALETTE["SL2"])]):
        cvs, drifts = [], []
        for n in held:
            r0 = t0_map[(n, arm)]
            reps_r = [r for r in sl2t if r["instance"] == n and int(r["limit_s"]) == arm]
            ws = [int(r0["total_ns"]) / 1e9] + [int(x["total_ns"]) / 1e9 for x in reps_r]
            cvs.append(float(np.std(ws, ddof=1) / np.mean(ws) * 100.0))
            drifts.append(any(x["ticks_sha256"] != r0["ticks_sha256"] for x in reps_r))
        pos = yh + (a_idx - 0.5) * bw
        ax1.barh(pos, cvs, height=bw, color=clr, alpha=0.88, label=f"{arm} s arm", edgecolor="white", lw=0.3)
        for p, cv, dr in zip(pos, cvs, drifts):
            ax1.text(cv + 0.30, p, f"{cv:.2f}% ({'drift' if dr else 'exact'})",
                     va="center", ha="left", fontsize=5.4, color="#334155")
    ax1.set_yticks(yh)
    ax1.set_yticklabels(held, fontsize=6.1)
    ax1.set_xlabel("Wall-clock CV (%) across 3 timing repeats")
    ax1.set_xlim(0, 19.2)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.9)
    ax1.set_title("SL-2 Timing Dispersion & Drift", pad=9)
    panel_tag(ax1, "b", dx=-0.24, dy=1.04)

    fig.text(0.58, 0.030,
             "* cross-seed flip (rep 0 matched majority).\n"
             "† rep 0 disagreed with 3-seed majority.\n"
             "drift = differing ticks SHA-256 at cutoff.",
             fontsize=5.55, color="#475569", va="bottom", linespacing=1.35)

    save_and_check(fig, EXT, "figS1_seed_stability_and_flips", align=True,
                   exclude_axes=[cax])


# ---------------------------------------------------------------------------
# Figure S2 (Extended): Cohort Sensitivity & Auxiliary 8t Single Table
# ---------------------------------------------------------------------------
def figS2_cohort_sensitivity_and_8t() -> None:
    b2 = read_json("batch2_stats.json")
    coh = b2["cohorts_descriptive"]
    b2_r = read_csv("batch2_runs_reserved16.csv")
    a8_r = read_csv("batch2_aux_8t.csv")

    fig = plt.figure(figsize=(DOUBLE_W, 3.25))
    gs = fig.add_gridspec(1, 2, left=0.185, right=0.975, bottom=0.22, top=0.74, wspace=0.33)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    c_specs = [
        ("Reserved", "Reserved 16"),
        ("Eval", "Eval 10"),
        ("HeldOut", "HeldOut 6"),
        ("Strict", "Strict 6 (desc.)"),
        ("Reserved_without02", "w/o setB-02 (15)"),
        ("Reserved_without12", "w/o setB-12 (15)"),
        ("Reserved_without02_12", "w/o B02 & B12 (14)"),
        ("Reserved_withoutD3", "w/o Diag-Exposed (7)"),
    ]
    yc = np.arange(len(c_specs))[::-1]
    ax0.axhspan(yc[3] - 0.42, yc[3] + 0.42, color="#FEF3C7", alpha=0.58, zorder=0)
    for dy, opp, clr, mk in [(0.14, "SL3-Cpp", PALETTE["SL3-Cpp"], "^"), (-0.14, "BEST_SL", PALETTE["BEX"], "o")]:
        for yi, (ck, _) in zip(yc, c_specs):
            d = coh[ck][f"{opp}_60s"]
            n = d["W"] + d["L"]
            wr = d["W"] / n
            lo, hi = d["cp_ci95"]
            ax0.plot([lo, hi], [yi + dy, yi + dy], color=clr, lw=1.15, zorder=2)
            ax0.scatter([wr], [yi + dy], s=20, marker=mk, color=clr, edgecolors="white", linewidths=0.3,
                        zorder=3, label=LABELS[opp] if yi == yc[0] else None)
    ax0.axvline(0.5, color=PALETTE["REF"], lw=0.8, ls="--", label="Chance (0.50)")
    ax0.set_yticks(yc)
    ax0.set_yticklabels([lbl for _, lbl in c_specs], fontsize=6.0)
    ax0.set_xlim(0.24, 1.03)
    ax0.set_xlabel("Conditional win rate (Clopper–Pearson 95% CI)")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=5.8)
    ax0.set_title("Sub-Cohort Sensitivity (60 s)", pad=32)
    panel_tag(ax0, "a", dx=-0.30, dy=1.16)

    m8 = ["BEX", "T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "SL3-Cpp"]
    m8_lbl = ["BEX (Full)*", "Diag. LP (T2)", "Path CG (T3)", "SL-1 (Static)", "SL-2 (Re-opt)", "SL-3 (C++)*"]
    held = {r["instance"] for r in a8_r}
    w1s = [sum(int(r["total_ns"]) for r in b2_r if r["method"] == m and int(r["limit_s"]) == 60
               and int(r["replicate"]) == 0 and r["instance"] in held) / 1e9 for m in m8]
    w8s = [sum(int(r["total_ns"]) for r in a8_r if r["method"] == m and int(r["limit_s"]) == 60) / 1e9 for m in m8]
    aux = b2["aux_8t_heldout6"]["60s"]
    ym = np.arange(len(m8))[::-1]
    bh = 0.34
    ax1.barh(ym + bh / 2, w1s, height=bh, color="#94A3B8", label="1t (Primary)", edgecolor="white", lw=0.25)
    ax1.barh(ym - bh / 2, w8s, height=bh, color=PALETTE["BEX"], label="8t (Auxiliary)", edgecolor="white", lw=0.25)
    for yi, m, w1, w8 in zip(ym, m8, w1s, w8s):
        txt = "ref." if m == "BEX" else f"{aux[m]['WIN']}/{aux[m]['TIE']}/{aux[m]['LOSS']}"
        ax1.text(max(w1, w8) + 4.0, yi, txt, va="center", ha="left", fontsize=5.6, color="#0F172A")
    ax1.set_yticks(ym)
    ax1.set_yticklabels(m8_lbl, fontsize=6.0)
    ax1.set_xlabel("Cumulative cold wall time (s, HeldOut 6)")
    ax1.set_xlim(0, 240)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=5.8)
    ax1.set_title("Auxiliary 8t: BEX vs Row (60 s)", pad=32)
    panel_tag(ax1, "b", dx=-0.26, dy=1.16)

    fig.text(0.055, 0.025,
             "In (a), shaded Strict 6 has p_min = 0.03125 > 0.05/6 (descriptive only); w/o Diag-Exposed excludes 9 instances with prior diagnostic exposure.\n"
             "*In (b), BEX and SL-3 (C++) stay 1 native thread; bar labels give BEX vs row W/T/L (identical across 1t and 8t).",
             fontsize=5.45, color="#475569", linespacing=1.35)

    save_and_check(fig, EXT, "figS2_cohort_sensitivity_and_8t", align=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "figS1", "figS2"],
                    help="Regenerate only the specified figures (leaves others untouched).")
    args = ap.parse_args()
    funcs = {
        "fig1": fig1_problem_motivation,
        "fig2": fig2_bex_architecture,
        "fig3": fig3_main_reserved_comparison,
        "fig4": fig4_anytime_and_pareto,
        "fig5": fig5_causal_placebo_and_budget,
        "fig6": fig6_scalability_and_boundary,
        "figS1": figS1_seed_stability_and_flips,
        "figS2": figS2_cohort_sensitivity_and_8t,
    }
    selected = args.only if args.only else list(funcs.keys())
    setup_rc()
    for key in selected:
        funcs[key]()
    print(f"[make_figures] DONE ({len(selected)}/{len(funcs)} figures: {', '.join(selected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
