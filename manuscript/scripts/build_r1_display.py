"""Build publication text from frozen tables and vector-PDF text operators.

No solver or data generator is imported. Only manuscript/publication/ is written.
The untouched P7 files first pass the original data/figure checks. A clean bundle
then needs only the resulting tables and figures, with no editing tools.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
import numpy as np
from PIL import Image
import pymupdf

MS = Path(__file__).resolve().parents[1]
PUB = MS / "publication"
FE = MS.parent / "formal_experiments"
CORE = FE / "figures" / "core_pool"
FIG1_ORIG_SHA = "24d5ad60b7d093607d2e2e53e0cc84af95116323c0a0477ab7d8f16cb5988132"
FIG1_DATA = {
    "mot": ("data_csv/batch1_motivation_reserved16.csv", "b0993ec20d5569d2930bcc15b288ccd2ed1f7f118b589ea9bc5a82514fcb3a95"),
    "b1": ("stats/batch1_stats.json", "515c1f5a95fa3e8859cf1ca5c54061734138f33441618a47c0a16910ace69cd0"),
    "fe": ("data_csv/four_eyes_reserved16.csv", "5898e0552cf7a6c93e87bdd34f5f814c0b6ad9482262bd5a23a4bda937c2af7c"),
}
FIG2_ORIG_SHA = "d9c583a219aa305b323de7209ce6f3fe60c4b1d759abb7eadcf1802271cb621c"
FIG2_SRC = MS / "assets" / "fig2_bex_architecture_src.png"
FIG2_SRC_SHA = "a0e1b8596227c8f0c8f09fae3a8eefc84a6f892f5ef85b1647ead5ac45d1bccb"
FIG3_ORIG_SHA = "183380050fe39ce2310360d44a054e37c4845e43aa39a39de2df4c9620c5c1c6"
FIG3_DATA = ("stats/batch2_stats.json", "6d8e5ff73a2becdeb9fc941dc5a12b3ee65989c80e7f128ba74ce71fc5f32f9b")
FIG4_ORIG_SHA = "2329cfb927a499fed791e25f6e2b78923a039aced8bbffc0557fc631b30d951e"
FIG4_DATA = {
    "any": ("data_csv/batch4_anytime_reserved16.csv", "73d8549a403120275e1c4a5bf4aa6f2501b9d55bb7596d159188b5cccf847fad"),
    "mot": ("data_csv/batch1_motivation_reserved16.csv", "b0993ec20d5569d2930bcc15b288ccd2ed1f7f118b589ea9bc5a82514fcb3a95"),
    "b2": ("data_csv/batch2_runs_reserved16.csv", "2b76d8963d646bfa2823402b044b743212513f0bf223397c1ece77dc17e412b7"),
    "fe": ("data_csv/four_eyes_reserved16.csv", "5898e0552cf7a6c93e87bdd34f5f814c0b6ad9482262bd5a23a4bda937c2af7c"),
}
FIG6_ORIG_SHA = "a92ad29b9b54955574c26d6efa0de3d2ae78da336eab6f0533991ca4d0d9a80f"
FIG6_DATA = {
    "sc": ("data_csv/batch4_scaling_all32.csv", "f8858db9b435f053ef05614b5a676251fe5e3447d4d0ecfaad884695848f0265"),
    "b4": ("stats/batch4_stats.json", "b3ad36e884677b223f835452c1298a0f41a079ac9da5382504d116d06a533e90"),
}
FIGURES = {}
TABLES = {
    "en": "27776315ecab0998663e83a75c5d83c5d53376c6068140419ee92d9f15aa4ea6",
    "zh": "2bad1225550e34c3e8c0adcb976a22e2228a083dbe4d1f5887217cb8fba614ab",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def locked(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"Unexpected input {path.name}")
    return data


def figure(name):
    """Edit only specified text operators in these signed PDFs, retaining all paths."""
    term, digest = FIGURES[name]
    with pymupdf.open(stream=locked(CORE / name, digest), filetype="pdf") as doc:
        page = doc[0]
        before = page.get_text()
        require(before.count(term) == 1, f"Ambiguous PDF text in {name}")
        ref, = page.get_contents()
        stream = doc.xref_stream(ref)

        # These particular Type0 fonts use one UTF-16BE glyph per TJ entry.
        # Strip only those glyphs and their intervening spacing adjustments.
        kern = rb"\s+-?\d+(?:\.\d+)?\s+"
        glyphs = [re.escape(b"(\x00" + (b"\\" if ch in "()" else b"") + ch.encode("ascii") + b")")
                  for ch in term]
        pattern = kern.join(glyphs)
        pattern = kern + pattern if term.startswith(" ") else pattern + kern
        match, = re.finditer(pattern, stream)
        first = stream.rfind(b"BT", 0, match.start())
        require(first > stream.rfind(b"ET", 0, match.start()), "Unexpected text object")
        expected = stream[:match.start()] + b" " + stream[match.end():]
        visible = before.replace(term, "")
        doc.update_stream(ref, expected, compress=True)
        result = doc.tobytes(no_new_id=True)
    with pymupdf.open(stream=result, filetype="pdf") as check:
        require(check[0].read_contents() == expected, f"PDF operators changed in {name}")
        require(check[0].get_text() == visible, f"Unexpected text change in {name}")
    return result


def _rain_offsets(vals: list[float], x_cands: tuple[float, ...] = (0.0, 0.055, -0.055, 0.105, -0.105),
                  min_dist: float = 0.088, y_scale: float = 1.05) -> np.ndarray:
    """Deterministic 2D-clearance beeswarm offsets without diagonal staircases."""
    offsets = np.zeros(len(vals), dtype=float)
    placed: list[tuple[float, float]] = []

    # Lay exact zero ties in one clean symmetric horizontal row first
    zero_idxs = [i for i, v in enumerate(vals) if v == 0.0]
    if zero_idxs:
        k = len(zero_idxs)
        z_xs = np.array([0.0]) if k == 1 else np.linspace(-0.105, 0.105, k)
        for idx, ox in zip(zero_idxs, z_xs):
            offsets[idx] = float(ox)
            placed.append((float(ox), 0.0))

    # Place remaining points from highest y down, picking the first candidate with
    # adequate Euclidean clearance (or maximizing minimum clearance when crowded)
    nonzero_idxs = sorted((i for i, v in enumerate(vals) if v != 0.0), key=lambda i: (-vals[i], i))
    for idx in nonzero_idxs:
        yv = float(vals[idx])
        best_x = 0.0
        best_clr = -1.0
        for cx in x_cands:
            if not placed:
                best_x = cx
                break
            dmin = min(((cx - px) ** 2 + ((yv - py) * y_scale) ** 2) ** 0.5 for px, py in placed)
            if dmin >= min_dist:
                best_x = cx
                break
            if dmin > best_clr:
                best_clr = dmin
                best_x = cx
        offsets[idx] = best_x
        placed.append((best_x, yv))
    return offsets


def fig1_publication() -> bytes:
    """Deterministically rebuild Figure 1 as a true vector PDF from locked frozen data."""
    locked(CORE / "fig1_problem_motivation.pdf", FIG1_ORIG_SHA)
    mot_raw = locked(FE / FIG1_DATA["mot"][0], FIG1_DATA["mot"][1]).decode("utf-8")
    b1_raw = locked(FE / FIG1_DATA["b1"][0], FIG1_DATA["b1"][1]).decode("utf-8")
    fe_raw = locked(FE / FIG1_DATA["fe"][0], FIG1_DATA["fe"][1]).decode("utf-8")

    mot = list(csv.DictReader(io.StringIO(mot_raw)))
    b1 = json.loads(b1_raw)
    fe_map = {r["method"]: r for r in csv.DictReader(io.StringIO(fe_raw))}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#334155",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.default": "regular",
        "mathtext.fontset": "dejavusans",
    })

    fig = plt.figure(figsize=(7.2, 3.09))
    gs = fig.add_gridspec(
        1, 3,
        left=0.068, right=0.978, bottom=0.195, top=0.875,
        wspace=0.50, width_ratios=[1.26, 0.96, 0.96],
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # ---- Panel (a): Baseline Gap to MCF (60 s) ----
    specs = [
        ("OR_DEFAULT_excess", "OR_DEFAULT_overloaded", "ECMP", "#334155"),
        ("SRLS_excess", "SRLS_overloaded", "SRLS", "#64748B"),
        ("T2_excess", "T2_overloaded", "Diag. LP", "#7B5E86"),
        ("T3_excess", "T3_overloaded", "Path CG", "#3B82C4"),
        ("BEX_0_excess", None, "BEX-0", "#2E8B6E"),
        ("BEX_excess", "BEX_overloaded", "BEX", "#0376B8"),
    ]
    data_lists = [[float(r[col]) for r in mot] for col, _, _, _ in specs]
    pos = np.arange(len(specs))

    # Subtle horizontal grid + y=0 MCF dashed line
    for ytick in (1, 2, 3, 4, 5):
        ax0.axhline(ytick, color="#E2E8F0", lw=0.5, zorder=0)
    ax0.axhline(0.0, color="#94A3B8", lw=0.9, ls="--", zorder=1)

    # Light-blue highlight behind BEX-0 and BEX, stopping cleanly below top rounded card
    ax0.add_patch(Rectangle(
        (3.50, -0.22), 2.02, 4.58,
        facecolor="#EEF6FF", edgecolor="none", zorder=0.5,
    ))

    # Split each method column into left half (box + continuous top-layer I-beam)
    # and right half (refined non-overlapping beeswarm dots)
    box_shift = -0.16
    pts_shift = 0.18
    box_pos = pos + box_shift
    bp = ax0.boxplot(
        data_lists, positions=box_pos, widths=0.28, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#1E293B", linewidth=1.60, solid_capstyle="butt"),
        whiskerprops=dict(linewidth=1.25, color="#334155", solid_capstyle="butt"),
        capprops=dict(linewidth=1.45, color="#334155", solid_capstyle="butt"),
        zorder=2.0,
    )
    cap_half = 0.16  # total cap width 0.32 > box width 0.28; equal length top & bottom
    for i, (patch, med_line, (_, _, _, clr)) in enumerate(zip(bp["boxes"], bp["medians"], specs)):
        x_box = float(box_pos[i])
        # Subtle translucent box interior behind border & I-beam
        patch.set_facecolor(to_rgba(clr, 0.20))
        patch.set_edgecolor("none")
        patch.set_zorder(2.0)

        # Crisp opaque box outline
        ax0.add_patch(PathPatch(
            patch.get_path(), facecolor="none", edgecolor=clr,
            linewidth=1.05, zorder=4.2,
        ))

        # Standard outer whiskers (outside Q25--Q75 only, keeping box interior clean around median)
        for w_line in (bp["whiskers"][2 * i], bp["whiskers"][2 * i + 1]):
            w_line.set_visible(True)
            w_line.set_color(clr)
            w_line.set_linewidth(1.25)
            w_line.set_solid_capstyle("butt")
            w_line.set_zorder(4.6)

        # Topmost equal-length long caps & unified-color median across ALL 6 columns
        for c_line in (bp["caps"][2 * i], bp["caps"][2 * i + 1]):
            c_line.set_xdata([x_box - cap_half, x_box + cap_half])
            c_line.set_color(clr)
            c_line.set_linewidth(1.45)
            c_line.set_solid_capstyle("butt")
            c_line.set_zorder(4.7)
        med_line.set_color(clr)
        med_line.set_linewidth(1.60)
        med_line.set_zorder(4.8)

        # Right-side refined beeswarm scatter (completely clear of box & I-beam)
        vals = data_lists[i]
        dx = _rain_offsets(vals)
        ax0.scatter(
            np.full(len(vals), i + pts_shift) + dx, vals,
            s=7.5, color=clr, alpha=0.82,
            edgecolors="white", linewidths=0.35, zorder=3.2,
        )

    # Clean white rounded header card for overload counts
    ax0.add_patch(FancyBboxPatch(
        (-0.44, 4.70), 5.88, 0.85,
        boxstyle="round,pad=0.02,rounding_size=0.09",
        facecolor="white", edgecolor="#CBD5E1", linewidth=0.75, zorder=5.0,
    ))
    ax0.text(
        2.5, 5.29, "Overloaded (> 1.0 cap.)",
        ha="center", va="center", fontsize=7.0, fontweight="bold",
        color="#0F172A", zorder=5.5,
    )
    for i, (_, ovc, _, _) in enumerate(specs):
        ov_n = int(b1[f"{ovc}_count"]) if ovc else int(fe_map["BEX_0"]["overloaded_60"])
        is_high = ov_n >= 4
        ax0.text(
            i, 4.91, f"{ov_n}/16",
            ha="center", va="center", fontsize=6.9,
            fontweight="bold" if is_high else "normal",
            color="#B45309" if is_high else "#475569", zorder=5.5,
        )

    ax0.set_xlim(-0.55, 5.58)
    ax0.set_ylim(-0.22, 5.72)
    ax0.set_yticks([0, 1, 2, 3, 4, 5])
    ax0.set_xticks(pos)
    ax0.set_xticklabels([s[2] for s in specs], rotation=34, ha="right", rotation_mode="anchor")
    for idx, tick_lbl in enumerate(ax0.get_xticklabels()):
        if idx >= 4:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#0F172A")
    ax0.set_ylabel("Excess over MCF bound", labelpad=4)
    ax0.set_title("(a) Baseline Gap to MCF (60 s)", pad=9, loc="center", color="#0F172A")

    # ---- Panel (b): Idle Demand Exposure (Z = 0) ----
    mot_z = sorted(mot, key=lambda r: float(r["zero_entry_frac"]), reverse=True)
    y = np.arange(len(mot_z))
    zpct = [float(r["zero_entry_frac"]) * 100.0 for r in mot_z]
    zclrs = ["#E45B07" if v >= 20.0 else "#7C8EA6" for v in zpct]

    ax1.barh(y, np.full(len(y), 85.0), height=0.68, color="#F1F5F9", edgecolor="none", zorder=0)
    ax1.barh(y, zpct, height=0.68, color=zclrs, edgecolor="none", zorder=2)
    ax1.axvline(20.0, color="#475569", lw=0.95, ls="--", zorder=3)
    ax1.text(
        22.6, 10.6, "20% threshold",
        fontsize=6.9, color="#334155", rotation=90, va="center", ha="left",
        bbox=dict(boxstyle="square,pad=0.10", facecolor="#F8FAFC", edgecolor="none", alpha=0.85),
        zorder=3.5,
    )
    for idx, v in enumerate(zpct):
        if v >= 20.0:
            ax1.text(v + 2.0, idx, f"{v:.1f}%", va="center", ha="left", fontsize=7.0, color="#B45309", zorder=4)
        elif v >= 1.9:
            ax1.text(v + 1.8, idx, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, color="#64748B", zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["instance"] for r in mot_z], fontsize=7.0, color="#1E293B")
    ax1.invert_yaxis()
    ax1.set_ylim(len(y) - 0.35, -0.65)
    ax1.set_xlim(0, 88)
    ax1.set_xticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("Zero-volume entries (%)", labelpad=5)
    ax1.set_title("(b) Idle Demand Exposure (Z = 0)", pad=9, loc="center", x=0.44, color="#0F172A")

    # ---- Panel (c): Certified Prefix Coverage ----
    mot_p = sorted(mot, key=lambda r: float(r["BEX_pin_fraction"]), reverse=True)
    ppct = [float(r["BEX_pin_fraction"]) * 100.0 for r in mot_p]

    ax2.barh(y, np.full(len(y), 1.44), height=0.68, color="#F1F5F9", edgecolor="none", zorder=0)
    ax2.barh(y, ppct, height=0.68, color="#0376B8", edgecolor="none", zorder=2)
    for idx, v in enumerate(ppct):
        if v >= 0.30:
            ax2.text(v + 0.03, idx, f"{v:.2f}%", va="center", ha="left", fontsize=7.0, color="#075985", zorder=4)

    med_p = b1["BEX_pin_fraction"]["median"] * 100.0
    zero_n = sum(1 for v in ppct if v == 0.0)
    ax2.axvline(med_p, color="#334155", lw=0.9, ls="--", zorder=3)
    ax2.annotate(
        f"Median: {med_p:.3f}%\n({zero_n}/{len(ppct)} at 0%)",
        xy=(med_p + 0.015, 12.0), xytext=(0.24, 12.0),
        va="center", ha="left", fontsize=6.8, color="#334155",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", linewidth=0.7),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color="#334155", lw=0.8),
        zorder=4.5,
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels([r["instance"] for r in mot_p], fontsize=7.0, color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_ylim(len(y) - 0.35, -0.65)
    ax2.set_xlim(0, 1.48)
    ax2.set_xticks([0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax2.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00", "1.25"])
    ax2.set_xlabel("Pinned prefix coordinates (%)", labelpad=5)
    ax2.set_title("(c) Certified Prefix Coverage", pad=9, loc="center", x=0.41, color="#0F172A")

    buf = io.BytesIO()
    fig.savefig(
        buf, format="pdf",
        metadata={"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    plt.close(fig)
    result = buf.getvalue()

    with pymupdf.open(stream=result, filetype="pdf") as chk:
        require(len(chk) == 1, "fig1 must be single-page PDF")
        txt = chk[0].get_text()
        require("Blind" not in txt and "blind" not in txt and "rep 0" not in txt,
                "Forbidden label leaked into fig1")
        for token in ("9/16", "4/16", "69.4%", "20.7%", "1.13%", f"Median: {med_p:.3f}%"):
            require(token in txt, f"Missing expected label {token} in fig1")
    return result


def fig2_publication() -> bytes:
    """Wrap the locked high-resolution Figure 2 PNG into a deterministic lossless PDF 1.4."""
    locked(CORE / "fig2_bex_architecture.pdf", FIG2_ORIG_SHA)
    png_bytes = locked(FIG2_SRC, FIG2_SRC_SHA)
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    dpi = 300.0
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_axis_off()
    ax.imshow(im, interpolation="nearest", aspect="equal")
    buf = io.BytesIO()
    fig.savefig(
        buf, format="pdf", dpi=dpi,
        metadata={"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    plt.close(fig)
    result = buf.getvalue()
    with pymupdf.open(stream=result, filetype="pdf") as chk:
        require(len(chk) == 1, "fig2 must be single-page PDF")
        require(len(chk[0].get_images()) == 1, "fig2 must embed exactly one image")
        require(result.startswith(b"%PDF-1.4"), "fig2 must be PDF 1.4 for pdflatex compatibility")
    return result


def fig3_publication() -> bytes:
    """Publication-grade pure-vector Figure 3 built from locked frozen stats JSON."""
    locked(CORE / "fig3_main_reserved_comparison.pdf", FIG3_ORIG_SHA)
    b2 = json.loads(locked(FE / FIG3_DATA[0], FIG3_DATA[1]).decode("utf-8"))
    sec = b2["secondary_all_opponents"]
    prim = b2["primary_family_m6"]
    sens = b2["sensitivity_best_sl_plus_m2"]

    labels = {
        "OR_DEFAULT": "Default ECMP",
        "T2_TCG_Diag": "Diagonal LP (T2)",
        "T3_SR_CGP": "Path CG (T3)",
        "SRLS": "SR Local Search",
        "SL1": "SL-1 (Static)",
        "SL2": "SL-2 (Re-opt)",
        "SL3": "SL-3 (Python)",
        "SL3-Cpp": "SL-3 (C++)",
        "BEX-1stOnly": "BEX (1st-Order Only)",
        "BEX_0": "BEX (Zero-Edit)",
        "BEX-NoCert": "BEX (No Cert.)",
        "BEST_SL": "Best SL Envelope",
        "BEST_SL_PLUS": "Best SL+ Envelope",
    }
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

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#334155",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.labelsize": 7.4,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(7.2, 3.65), facecolor="white")
    gs = fig.add_gridspec(1, 2, left=0.195, right=0.985, bottom=0.135, top=0.79,
                          wspace=0.11, width_ratios=[1.26, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    y = np.arange(len(order))[::-1]
    ylim_lo, ylim_hi = -0.68, len(order) - 0.32  # top = 12.68

    # Soft blue primary-family highlight band & subtle group dividers across BOTH panels
    for ax in (ax0, ax1):
        ax.axhspan(9.5, ylim_hi, facecolor="#EEF6FF", edgecolor="none", zorder=0.2)
        ax.axhline(9.5, color="#CBD5E1", lw=0.85, ls="--", zorder=0.6)
        ax.axhline(1.5, color="#CBD5E1", lw=0.85, ls="--", zorder=0.6)

    # Panel (a): Lexicographic W/T/L stacked bars by impact tier
    win_a, win_b, win_c = "#0072B2", "#56B4E9", "#B8D8E8"
    loss_a, loss_b, loss_c = "#991B1B", "#D55E00", "#F2B696"
    for yi, (opp, is_prim, src) in zip(y, order):
        e = get_entry(opp, src)
        aw, bw, cw = e["A_WIN"], e["B_WIN"], e["C_WIN"]
        al, bl, cl = e["A_LOSS"], e["B_LOSS"], e["C_LOSS"]
        ax0.barh(yi, aw, left=0, height=0.62, color=win_a, edgecolor="white", lw=0.4, zorder=2.0)
        ax0.barh(yi, bw, left=aw, height=0.62, color=win_b, edgecolor="white", lw=0.4, zorder=2.0)
        ax0.barh(yi, cw, left=aw + bw, height=0.62, color=win_c, edgecolor="white", lw=0.4, zorder=2.0)
        ax0.barh(yi, -al, left=0, height=0.62, color=loss_a, edgecolor="white", lw=0.4, zorder=2.0)
        ax0.barh(yi, -bl, left=-al, height=0.62, color=loss_b, edgecolor="white", lw=0.4, zorder=2.0)
        ax0.barh(yi, -cl, left=-(al + bl), height=0.62, color=loss_c, edgecolor="white", lw=0.4, zorder=2.0)
        wtl = f"{e['WIN']}/{e['TIE']}/{e['LOSS']}"
        if is_prim:
            txt = f"{wtl} (p={e['sign_test']['p_holm_m6']:.4g}*)"
        elif src == "sens":
            txt = f"{wtl} ($p_{{m2}}$={e['sign_test']['p_holm_m2']:.4g}†)"
        else:
            txt = wtl
        ax0.text(
            e["WIN"] + 0.55, yi, txt,
            va="center", ha="left", fontsize=6.4,
            fontweight="bold" if is_prim else "normal",
            color="#0F172A", zorder=3.0,
        )

    ax0.axvline(0, color="#0F172A", lw=0.95, zorder=2.8)
    ax0.set_yticks(y)
    ytick_labels = [f"★ {labels[o]}" if p else labels[o] for o, p, _ in order]
    ax0.set_yticklabels(ytick_labels, fontsize=6.8)
    for tick_lbl, (_, is_prim, _) in zip(ax0.get_yticklabels(), order):
        if is_prim:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#0F172A")
    ax0.set_xlim(-6.6, 33.0)
    ax0.set_xticks([-6, -3, 0, 4, 8, 12, 16])
    ax0.set_xticklabels(["6 L", "3 L", "0", "4 W", "8 W", "12 W", "16 W"], fontsize=6.8)
    ax0.set_ylim(ylim_lo, ylim_hi)
    ax0.set_xlabel(r"Instances vs. BEX (Full), 3-seed majority ($n_{\mathrm{inst}} = 16$)", labelpad=5)
    ax0.set_title("(a) Lexicographic W/T/L by Tier (60 s)", pad=28, color="#0F172A")

    leg_a = [
        Patch(facecolor=win_a, edgecolor="none", label="Win (Tier A)"),
        Patch(facecolor=win_b, edgecolor="none", label="Win (Tier B)"),
        Patch(facecolor=win_c, edgecolor="none", label="Win (Tier C)"),
        Patch(facecolor=loss_b, edgecolor="none", label="Loss (Tier B)"),
        Patch(facecolor=loss_c, edgecolor="none", label="Loss (Tier C)"),
    ]
    ax0.legend(
        handles=leg_a, loc="lower center", bbox_to_anchor=(0.46, 1.015),
        ncol=3, frameon=False, fontsize=6.15, handlelength=0.95, columnspacing=0.95,
        handletextpad=0.38, labelspacing=0.35,
    )

    # Panel (b): Forest plot with UNIFIED deep slate-navy color across all 13 rows
    fp_clr = "#334155"
    ax1.axvspan(-0.01, 0.01, color="#E2E8F0", alpha=0.88, zorder=0.5)
    ax1.axvline(0.0, color="#475569", lw=0.85, ls="--", zorder=1.0)
    for yi, (opp, _, src) in zip(y, order):
        e = get_entry(opp, src)
        ex = e["excess_paired_stats"]
        hl = ex["hodges_lehmann"]
        lo, hi = ex["hl_boot_ci95"]
        lo_p, hi_p = max(-0.09, lo), min(0.54, hi)
        ax1.plot([lo_p, hi_p], [yi, yi], color=fp_clr, lw=1.25, solid_capstyle="round", zorder=2.2)
        if lo <= hl <= 0.54:
            ax1.scatter([hl], [yi], s=22, color=fp_clr, edgecolors="white", linewidths=0.45, zorder=3.0)
        if hi > 0.54:
            ax1.annotate(
                "", xy=(0.568, yi), xytext=(0.525, yi),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=1.05, color=fp_clr),
                zorder=2.5,
            )
            ax1.text(
                0.535, yi + 0.25, f"HL={hl:.2f} [{lo:.2f}, {hi:.2f}]",
                fontsize=6.1, va="bottom", ha="right", color="#0F172A", zorder=3.5,
            )
        elif opp in ("SL3-Cpp", "BEST_SL", "SL2", "BEX-1stOnly"):
            ax1.text(
                hi_p + 0.017, yi, f"$p_W$={ex['wilcoxon_p']:.2f}",
                va="center", ha="left", fontsize=6.2, color="#1E293B", zorder=3.5,
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels([])
    ax1.set_xlim(-0.095, 0.61)
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax1.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"], fontsize=6.8)
    ax1.set_ylim(ylim_lo, ylim_hi)
    ax1.set_xlabel("Hodges–Lehmann Δ excess (opp − BEX)", labelpad=5)
    ax1.set_title("(b) Paired Excess Over MCF & 95% CI", pad=28, color="#0F172A")

    leg_b = [
        Patch(facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=0.5, label="SESOI (±0.01)"),
        Patch(facecolor="#EEF6FF", edgecolor="#BFDBFE", lw=0.6, label="Primary family (★)"),
        Line2D([0], [0], color=fp_clr, lw=1.25, marker="o", markersize=4.4,
               markerfacecolor=fp_clr, markeredgecolor="white", markeredgewidth=0.4,
               label="HL Δ & 95% CI"),
    ]
    ax1.legend(
        handles=leg_b, loc="lower center", bbox_to_anchor=(0.46, 1.028),
        ncol=3, frameon=False, fontsize=5.75, handlelength=1.05, columnspacing=1.05,
        handletextpad=0.38,
    )

    buf = io.BytesIO()
    fig.savefig(
        buf, format="pdf",
        metadata={"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    plt.close(fig)
    result = buf.getvalue()

    with pymupdf.open(stream=result, filetype="pdf") as chk:
        require(len(chk) == 1, "fig3 must be single-page PDF")
        txt = chk[0].get_text()
        require("Blind" not in txt and "blind" not in txt and "rep 0" not in txt,
                "Forbidden label leaked into fig3")
        for token in ("16/0/0", "15/0/1", "13/0/3", "SESOI", "Primary family"):
            require(token in txt, f"Missing expected label {token} in fig3")
    return result


def fig4_publication() -> bytes:
    """Publication-grade pure-vector Figure 4 with broken y-axis, family palette & exact zoom inset."""
    locked(CORE / "fig4_anytime_and_pareto.pdf", FIG4_ORIG_SHA)
    any_rows = list(csv.DictReader(io.StringIO(locked(FE / FIG4_DATA["any"][0], FIG4_DATA["any"][1]).decode("utf-8"))))
    mot = list(csv.DictReader(io.StringIO(locked(FE / FIG4_DATA["mot"][0], FIG4_DATA["mot"][1]).decode("utf-8"))))
    b2_rows = list(csv.DictReader(io.StringIO(locked(FE / FIG4_DATA["b2"][0], FIG4_DATA["b2"][1]).decode("utf-8"))))
    fe = list(csv.DictReader(io.StringIO(locked(FE / FIG4_DATA["fe"][0], FIG4_DATA["fe"][1]).decode("utf-8"))))

    mcf_map = {r["instance"]: float(r["mcf_max_period_mlu"]) for r in mot}
    init_t1 = {
        r["instance"]: float(r["tick_1"]) / 1e6
        for r in b2_rows
        if r["method"] == "OR_DEFAULT" and r["limit_s"] == "60" and r["replicate"] == "0"
    }
    cps = sorted({float(r["checkpoint_s"]) for r in any_rows if int(r["limit_s"]) == 60})
    by_imcp = {}
    for r in any_rows:
        if int(r["limit_s"]) == 60 and int(r["replicate"]) == 0:
            val = float(r["peak_tick"]) / 1e6 if r["peak_tick"] != "" else init_t1[r["instance"]]
            by_imcp[(r["method"], r["instance"], float(r["checkpoint_s"]))] = val
    insts = sorted(mcf_map.keys())
    fe_map = {r["method"]: (float(r["sum_dist_60"]), float(r["excess_sum_60"])) for r in fe}

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#334155",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.labelsize": 7.3,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(7.2, 3.18), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, left=0.082, right=0.985, bottom=0.15, top=0.79,
        wspace=0.26, width_ratios=[1.0, 1.08],
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    # ---- Panel (a): Anytime Rank-1 Convergence (60 s, seed 0) ----
    ax0.grid(axis="y", color="#F1F5F9", linewidth=0.7, zorder=0)
    curve_specs = [
        ("BEX", "BEX (Full)", "#0376B8", "-", "o", 1.65, 3.8),
        ("BEX-1stOnly", "BEX (1st-Order Only)", "#60A5FA", "--", "s", 1.3, 3.2),
        ("SL3-Cpp", "SL-3 (C++)", "#EA580C", "-.", "^", 1.35, 3.6),
        ("SL3", "SL-3 (Python)", "#F59E0B", ":", "D", 1.2, 3.0),
    ]
    for m, lbl, clr, ls, mk, lw, ms in curve_specs:
        meds, q25s, q75s = [], [], []
        for cp in cps:
            gaps = [max(0.0, by_imcp[(m, n, cp)] - mcf_map[n]) for n in insts if (m, n, cp) in by_imcp]
            meds.append(float(np.median(gaps)))
            q25s.append(float(np.percentile(gaps, 25)))
            q75s.append(float(np.percentile(gaps, 75)))
        if m in ("BEX", "SL3-Cpp"):
            ax0.fill_between(cps, q25s, q75s, color=clr, alpha=0.14, lw=0, zorder=1.0)
        ax0.plot(cps, meds, ls=ls, marker=mk, ms=ms, color=clr, label=lbl, lw=lw, zorder=2.5)

    ax0.axhline(0, color="#475569", lw=0.8, ls="--", zorder=1.2)
    ax0.set_xscale("log")
    ax0.set_xticks(cps)
    ax0.set_xticklabels([f"{c:g}" for c in cps], fontsize=6.5)
    ax0.minorticks_off()
    ax0.set_xlim(0.21, 70.0)
    ax0.set_ylim(-0.018, 0.46)
    ax0.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax0.set_xlabel("Cold-start elapsed time (s, log scale)", labelpad=5)
    ax0.set_ylabel("Median Rank-1 gap to MCF", labelpad=4)
    ax0.set_title("(a) Anytime Rank-1 Convergence (60 s)", pad=28, color="#0F172A")
    ax0.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.015),
        ncol=2, frameon=False, fontsize=5.95, columnspacing=1.0,
        handlelength=1.8, handletextpad=0.45, labelspacing=0.35,
    )

    # ---- Panel (b): Minimalist 3-color scatter (continuous axes, callout card, zero clutter) ----
    c_bex, c_sl, c_lit = "#0376B8", "#EA580C", "#64748B"
    ax1.grid(axis="y", color="#F1F5F9", linewidth=0.7, zorder=0)
    ax1.set_xlim(-130, 2030)
    ax1.set_ylim(0.0, 12.2)
    ax1.set_xticks([0, 500, 1000, 1500, 2000])
    ax1.set_yticks([0, 2, 4, 6, 8, 10, 12])

    # Subtle horizontal dashed reference linking BEX-0 and BEX (Full) at comparable excess
    b0x, b0y = fe_map["BEX_0"]
    bfx, bfy = fe_map["BEX"]
    ax1.plot([b0x, bfx], [b0y, bfy], color="#CBD5E1", lw=0.95, ls="--", zorder=1.0)

    # Plot strictly 3 colors, all circles, at exact true coordinates (zero fake offsets)
    # Lit. baselines (cool slate)
    for m in ("SRLS", "T2_TCG_Diag", "T3_SR_CGP"):
        xd, ye = fe_map[m]
        ax1.scatter([xd], [ye], s=36, marker="o", color=c_lit,
                    edgecolors="white", linewidths=0.5, zorder=3.5)

    # SL baselines (vivid orange)
    for m in ("SL1", "SL2", "SL3-Cpp", "SL3"):
        xd, ye = fe_map[m]
        ax1.scatter([xd], [ye], s=42 if m == "SL2" else 36, marker="o", color=c_sl,
                    edgecolors="white", linewidths=0.5, zorder=3.6)

    # BEX family (cobalt blue: solid big circles for BEX-0 & Full; crisp open rings for 1st-Ord & No Cert)
    ax1.scatter([b0x], [b0y], s=54, marker="o", color=c_bex,
                edgecolors="white", linewidths=0.6, zorder=4.2)
    ax1.scatter([bfx], [bfy], s=58, marker="o", color=c_bex,
                edgecolors="white", linewidths=0.6, zorder=4.2)
    for m in ("BEX-1stOnly", "BEX-NoCert"):
        xd, ye = fe_map[m]
        ax1.scatter([xd], [ye], s=34, marker="o", facecolors="white",
                    edgecolors=c_bex, linewidths=1.25, zorder=4.4)

    # Direct clean labels right beside each dot (no spiderweb leader lines!)
    ax1.text(fe_map["SRLS"][0] + 68, fe_map["SRLS"][1], "SR Local Search",
             va="center", ha="left", fontsize=5.85, color="#334155")
    ax1.text(fe_map["T2_TCG_Diag"][0] + 65, fe_map["T2_TCG_Diag"][1] + 0.30, "Diag. LP (T2)",
             va="bottom", ha="left", fontsize=5.85, color="#334155")
    ax1.text(fe_map["SL1"][0] + 65, fe_map["SL1"][1] - 0.30, "SL-1 (Static)",
             va="top", ha="left", fontsize=5.85, color="#334155")
    ax1.text(fe_map["SL2"][0], fe_map["SL2"][1] - 0.62, "SL-2",
             va="top", ha="center", fontsize=6.0, fontweight="bold", color="#9A3412")
    ax1.text(fe_map["T3_SR_CGP"][0], fe_map["T3_SR_CGP"][1] + 0.56, "Path CG (T3)",
             va="bottom", ha="center", fontsize=5.85, color="#334155")
    ax1.text(fe_map["SL3-Cpp"][0], fe_map["SL3-Cpp"][1] - 0.62, "SL-3 (C++)",
             va="top", ha="center", fontsize=5.95, fontweight="bold", color="#9A3412")
    ax1.text(fe_map["SL3"][0], fe_map["SL3"][1] + 0.56, "SL-3 (Py)",
             va="bottom", ha="center", fontsize=5.85, color="#334155")
    ax1.text(b0x + 70, b0y + 0.52, "BEX-0 (Zero-Edit)",
             va="bottom", ha="left", fontsize=6.0, fontweight="bold", color="#075985")

    # Quiet off-scale reference pill top-right for Default ECMP (0, 19.25)
    ox, oy = fe_map["OR_DEFAULT"]
    ax1.text(
        1970, 11.45,
        f"↑ Default ECMP (off-scale): {int(ox)} edits, {oy:.2f} excess",
        va="center", ha="right", fontsize=5.55, color="#475569",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65),
        zorder=3.0,
    )

    # Subtle directional cue in lower-left open corner
    ax1.text(
        95, 1.02, "Better ↙",
        fontsize=6.1, fontweight="bold", color="#075985", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.65),
        zorder=2.5,
    )

    # Single crisp rounded callout card directly above the clustered budgeted BEX variants
    b1x, b1y = fe_map["BEX-1stOnly"]
    bnx, bny = fe_map["BEX-NoCert"]
    card_x, card_y, card_w, card_h = 1085, 6.95, 920, 2.95
    ax1.plot([1718, 1718], [3.22, card_y], color="#94A3B8", lw=0.85, zorder=2.0)
    ax1.add_patch(FancyBboxPatch(
        (card_x, card_y), card_w, card_h,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor="white", edgecolor="#CBD5E1", linewidth=0.8,
        mutation_aspect=0.006, zorder=4.2,
    ))
    ax1.text(card_x + card_w / 2, card_y + card_h - 0.50,
             "Budgeted BEX (edits / excess)",
             ha="center", va="center", fontsize=5.3, fontweight="bold", color="#0F172A", zorder=4.6)
    rows_card = [
        (card_y + 1.80, True,  f"Full: {int(bfx):,} / {bfy:.2f}"),
        (card_y + 1.15, False, f"1st-Ord.: {int(b1x):,} / {b1y:.2f}"),
        (card_y + 0.50, False, f"No Cert.: {int(bnx):,} / {bny:.2f}"),
    ]
    for ry, filled, rtxt in rows_card:
        if filled:
            ax1.scatter([card_x + 115], [ry], s=22, marker="o", color=c_bex,
                        edgecolors="white", linewidths=0.35, zorder=4.6)
        else:
            ax1.scatter([card_x + 115], [ry], s=18, marker="o", facecolors="white",
                        edgecolors=c_bex, linewidths=1.1, zorder=4.6)
        ax1.text(card_x + 175, ry, rtxt, ha="left", va="center",
                 fontsize=5.35, color="#1E293B", fontweight="bold" if filled else "normal", zorder=4.6)

    ax1.set_xlabel("Total segment edits across Reserved 16", labelpad=5)
    ax1.set_ylabel("Cumulative excess over MCF", labelpad=4)
    ax1.set_title("(b) Quality–Edit Trade-Off (60 s, seed 0)", pad=28, color="#0F172A")
    leg_b = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=4.8, markerfacecolor=c_bex,
               markeredgecolor="white", markeredgewidth=0.35, label="BEX family"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=4.6, markerfacecolor=c_sl,
               markeredgecolor="white", markeredgewidth=0.35, label="SL baselines"),
        Line2D([0], [0], linestyle="none", marker="o", markersize=4.6, markerfacecolor=c_lit,
               markeredgecolor="white", markeredgewidth=0.35, label="Lit. baselines"),
    ]
    ax1.legend(
        handles=leg_b, loc="lower center", bbox_to_anchor=(0.49, 1.04),
        ncol=3, frameon=False, fontsize=5.95, columnspacing=1.05, handletextpad=0.35,
    )

    buf = io.BytesIO()
    fig.savefig(
        buf, format="pdf",
        metadata={"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    plt.close(fig)
    result = buf.getvalue()

    with pymupdf.open(stream=result, filetype="pdf") as chk:
        require(len(chk) == 1, "fig4 must be single-page PDF")
        txt = chk[0].get_text()
        require("Blind" not in txt and "blind" not in txt and "rep 0" not in txt,
                "Forbidden label leaked into fig4")
        for token in ("Default ECMP", "BEX-0", "SL-2", "Better", "seed 0"):
            require(token in txt, f"Missing expected label {token} in fig4")
    return result


def fig6_publication() -> bytes:
    """Publication-grade pure-vector Figure 6: hero-backdrop scaling and 4-stage breakdown."""
    locked(CORE / "fig6_scalability_and_boundary.pdf", FIG6_ORIG_SHA)
    sc = list(csv.DictReader(io.StringIO(locked(FE / FIG6_DATA["sc"][0], FIG6_DATA["sc"][1]).decode("utf-8"))))
    b4 = json.loads(locked(FE / FIG6_DATA["b4"][0], FIG6_DATA["b4"][1]).decode("utf-8"))
    fits = b4["empirical_scaling_all32_60s"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#334155",
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "axes.labelsize": 7.1,
        "axes.titlesize": 7.9,
        "axes.titleweight": "bold",
        "mathtext.default": "regular",
        "mathtext.fontset": "dejavusans",
    })

    fig = plt.figure(figsize=(7.2, 3.05), facecolor="white")
    gs = fig.add_gridspec(
        1, 3, left=0.068, right=0.985, bottom=0.175, top=0.735,
        wspace=0.33, width_ratios=[1.12, 1.12, 0.86],
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    bex_clr = "#0376B8"
    baselines = [
        ("T3_SR_CGP", "Path CG (T3)", "s", "#64748B", 13, 11, 0.54, 0.34, 2.1),
        ("SL3-Cpp", "SL-3 (C++)", "^", "#0F766E", 15, 13, 0.56, 0.36, 2.2),
        ("SL2", "SL-2 (Re-opt)", "D", "#EA580C", 15, 13, 0.58, 0.38, 2.3),
    ]

    for ax in (ax0, ax1):
        ax.grid(True, which="major", color="#F1F5F9", lw=0.7, zorder=0)

    # Plot calm recessed baseline clouds first
    for m, _lbl, mk, clr, s_res, s_dev, a_res, a_dev, zo in baselines:
        dev = [r for r in sc if r["method"] == m and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Tier-R1_02B"]
        res = [r for r in sc if r["method"] == m and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Fresh_04A"]
        ax0.scatter([float(r["N"]) for r in dev], [float(r["elapsed_ns"]) / 1e9 for r in dev],
                    s=s_dev, marker=mk, facecolors="none", edgecolors=clr, linewidths=0.65, alpha=a_dev, zorder=zo)
        ax0.scatter([float(r["N"]) for r in res], [float(r["elapsed_ns"]) / 1e9 for r in res],
                    s=s_res, marker=mk, color=clr, edgecolors="white", linewidths=0.30, alpha=a_res, zorder=zo + 0.05)
        ax1.scatter([float(r["N"]) for r in dev], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in dev],
                    s=s_dev, marker=mk, facecolors="none", edgecolors=clr, linewidths=0.65, alpha=a_dev, zorder=zo)
        ax1.scatter([float(r["N"]) for r in res], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in res],
                    s=s_res, marker=mk, color=clr, edgecolors="white", linewidths=0.30, alpha=a_res, zorder=zo + 0.05)

    # Hero BEX OLS lines and points on top
    n_grid = np.geomspace(150, 65000, 60)
    bf = fits["BEX"]["elapsed_ns"]
    br = fits["BEX"]["peak_rss_bytes"]
    y_fit = np.exp(bf["intercept_log_a"]) * (n_grid ** bf["exponent_b"]) / 1e9
    y_rfit = np.exp(br["intercept_log_a"]) * (n_grid ** br["exponent_b"]) / (1024 * 1024)
    ax0.plot(n_grid, y_fit, color=bex_clr, lw=1.55, ls="--", alpha=0.90, zorder=3.5)
    ax1.plot(n_grid, y_rfit, color=bex_clr, lw=1.55, ls="--", alpha=0.90, zorder=3.5)

    bex_dev = [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Tier-R1_02B"]
    bex_res = [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Fresh_04A"]
    ax0.scatter([float(r["N"]) for r in bex_dev], [float(r["elapsed_ns"]) / 1e9 for r in bex_dev],
                s=20, marker="o", facecolors="white", edgecolors=bex_clr, linewidths=1.0, alpha=0.82, zorder=4.0)
    ax0.scatter([float(r["N"]) for r in bex_res], [float(r["elapsed_ns"]) / 1e9 for r in bex_res],
                s=25, marker="o", color=bex_clr, edgecolors="white", linewidths=0.45, alpha=0.96, zorder=4.5)
    ax1.scatter([float(r["N"]) for r in bex_dev], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in bex_dev],
                s=20, marker="o", facecolors="white", edgecolors=bex_clr, linewidths=1.0, alpha=0.82, zorder=4.0)
    ax1.scatter([float(r["N"]) for r in bex_res], [float(r["peak_rss_bytes"]) / (1024 * 1024) for r in bex_res],
                s=25, marker="o", color=bex_clr, edgecolors="white", linewidths=0.45, alpha=0.96, zorder=4.5)

    # Compute dynamic summary highlights strictly from locked 60 s rows
    bex_all = bex_dev + bex_res
    bex_max_t = max(float(r["elapsed_ns"]) / 1e9 for r in bex_all)
    bex_to = sum(1 for r in bex_all if float(r["elapsed_ns"]) / 1e9 >= 55.0)
    rss_by_mi = {
        (r["method"], r["instance"]): float(r["peak_rss_bytes"]) / (1024 * 1024)
        for r in sc if int(r["limit_s"]) == 60
    }
    all_insts = sorted({r["instance"] for r in bex_all})
    lp_wins = sum(
        1 for inst in all_insts
        if rss_by_mi[("BEX", inst)] < rss_by_mi[("SL2", inst)]
        and rss_by_mi[("BEX", inst)] < rss_by_mi[("T3_SR_CGP", inst)]
    )
    max_inst = max(bex_all, key=lambda r: float(r["N"]))["instance"]
    bex_max_rss = rss_by_mi[("BEX", max_inst)]
    top_max_rss = max(rss_by_mi[(m, max_inst)] for m in ("SL2", "SL3-Cpp", "T3_SR_CGP"))
    ram_ratio = top_max_rss / bex_max_rss

    # Panel (a) axes & annotations
    ax0.axhline(60.0, color="#64748B", lw=0.9, ls=":", zorder=1.2)
    ax0.text(
        135, 69.0,
        f"60 s cap  ·  BEX: {bex_to}/{len(bex_all)} timeout (max {bex_max_t:.1f} s)",
        fontsize=5.25, color="#334155", va="bottom", ha="left", zorder=5.0,
    )
    ax0.text(
        78000, 0.16,
        f"BEX OLS fit\nb = {bf['exponent_b']:.2f} (R² = {bf['r_squared']:.2f})",
        fontsize=5.4, fontweight="bold", color="#075985", ha="right", va="bottom",
        linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.65),
        zorder=5.0,
    )
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlim(115, 92000)
    ax0.set_ylim(0.13, 122)
    ax0.set_xticks([200, 1000, 10000, 60000])
    ax0.set_xticklabels(["200", "1k", "10k", "60k"])
    ax0.set_yticks([0.2, 1, 10, 60])
    ax0.set_yticklabels(["0.2", "1", "10", "60"])
    ax0.minorticks_off()
    ax0.set_xlabel(r"Problem size $N = |A|\cdot T$ (log)", labelpad=4)
    ax0.set_ylabel("Cold-start wall time (s, log)", labelpad=3)
    ax0.set_title("(a) Wall Time vs. Scale (ALL 32)", pad=9, color="#0F172A")

    # Panel (b) axes & annotations (y-axis freed from 32 GiB ceiling)
    ax1.text(
        0.50, 0.935,
        "↑ 32 GiB RSS cap (off-scale; >100× BEX max)",
        transform=ax1.transAxes,
        fontsize=5.15, color="#475569", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.65),
        zorder=5.0,
    )
    ax1.text(
        150, 790,
        f"BEX OLS: b = {br['exponent_b']:.2f} (R² = {br['r_squared']:.2f})\n"
        f"Lower RSS vs. LP/CG on {lp_wins}/{len(all_insts)}",
        fontsize=5.15, fontweight="bold", color="#075985", ha="left", va="center",
        linespacing=1.24,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.65),
        zorder=5.0,
    )
    ax1.plot([72000, 92000], [bex_max_rss, bex_max_rss], color="#0376B8", lw=0.75, alpha=0.8, zorder=4.6)
    ax1.plot([72000, 92000], [top_max_rss, top_max_rss], color="#0376B8", lw=0.75, alpha=0.8, zorder=4.6)
    ax1.annotate(
        "", xy=(88000, top_max_rss), xytext=(88000, bex_max_rss),
        arrowprops=dict(arrowstyle="<->,head_length=0.26,head_width=0.15", color="#0376B8", lw=1.05),
        zorder=4.8,
    )
    y_mid = (bex_max_rss * top_max_rss) ** 0.5
    ax1.text(
        105000, y_mid,
        f"{ram_ratio:.1f}× less RAM",
        fontsize=5.15, fontweight="bold", color="#075985",
        ha="left", va="center", rotation=90, zorder=5.0,
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(115, 160000)
    ax1.set_ylim(20, 4100)
    ax1.set_xticks([200, 1000, 10000, 60000])
    ax1.set_xticklabels(["200", "1k", "10k", "60k"])
    ax1.set_yticks([30, 100, 300, 1000])
    ax1.set_yticklabels(["30", "100", "300", "1k"])
    ax1.minorticks_off()
    ax1.set_xlabel(r"Problem size $N = |A|\cdot T$ (log)", labelpad=4)
    ax1.set_ylabel("Peak RSS (MiB, log)", labelpad=3)
    ax1.set_title("(b) Peak Memory vs. Scale (ALL 32)", pad=9, color="#0F172A")

    # Shared compact 2-row legend above Panels (a)-(b), column-major for ncol=4
    leg_ab = [
        Line2D([0], [0], linestyle="none", marker="o", ms=5.0, markerfacecolor=bex_clr,
               markeredgecolor="white", markeredgewidth=0.4, label="BEX (Full)"),
        Line2D([0], [0], linestyle="none", marker="o", ms=4.6, markerfacecolor="#334155",
               markeredgecolor="white", markeredgewidth=0.35, label="Reserved 16"),
        Line2D([0], [0], linestyle="none", marker="D", ms=4.2, markerfacecolor="#EA580C",
               markeredgecolor="white", markeredgewidth=0.3, alpha=0.72, label="SL-2 (Re-opt)"),
        Line2D([0], [0], linestyle="none", marker="o", ms=4.4, markerfacecolor="white",
               markeredgecolor="#334155", markeredgewidth=0.95, label="Dev 16"),
        Line2D([0], [0], linestyle="none", marker="^", ms=4.5, markerfacecolor="#0F766E",
               markeredgecolor="white", markeredgewidth=0.3, alpha=0.72, label="SL-3 (C++)"),
        Line2D([0], [0], color=bex_clr, lw=1.55, ls="--", label="BEX OLS fit"),
        Line2D([0], [0], linestyle="none", marker="s", ms=4.1, markerfacecolor="#64748B",
               markeredgecolor="white", markeredgewidth=0.3, alpha=0.72, label="Path CG (T3)"),
    ]
    fig.legend(
        handles=leg_ab, loc="upper center", bbox_to_anchor=(0.385, 0.965),
        ncol=4, frameon=False, fontsize=5.8, columnspacing=0.95,
        handletextpad=0.35, labelspacing=0.45,
    )

    # Panel (c): 4-stage cold-start share (Solve anchored at y=0, direct % labels)
    bex_r = [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 60 and r["provenance_tier"] == "Fresh_04A"]
    groups = [
        ("Eval 10\n(T=2, 60 s)", [r for r in bex_r if r["split"] == "Eval"]),
        ("HeldOut 6\n(T=12, 60 s)", [r for r in bex_r if r["split"] == "HeldOut"]),
        ("Heavy 4\n(300 s)", [r for r in sc if r["method"] == "BEX" and int(r["limit_s"]) == 300]),
    ]
    raw_cols = ("startup_ns", "input_ns", "ecmp_ns", "reduction_ns", "solve_ns", "output_ns")
    stages = [
        (("solve_ns",), "Solve", "#0376B8"),
        (("ecmp_ns",), "ECMP", "#56B4E9"),
        (("reduction_ns",), "Cert.", "#EA580C"),
        (("startup_ns", "input_ns", "output_ns"), "I/O & Setup", "#CBD5E1"),
    ]
    ax2.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)
    xg = np.arange(len(groups))
    bottoms = np.zeros(len(groups))
    stage_pcts = {}
    for cols, lbl, clr in stages:
        pcts = []
        for _, grp in groups:
            tot = sum(sum(float(r[c]) for c in raw_cols) for r in grp)
            val = sum(sum(float(r[c]) for c in cols) for r in grp)
            pcts.append(100.0 * val / tot if tot else 0.0)
        stage_pcts[lbl] = pcts
        ax2.bar(xg, pcts, bottom=bottoms, width=0.54, color=clr,
                edgecolor="white", lw=0.4, label=lbl, zorder=2.5)
        bottoms += np.array(pcts)

    for i, (sp, ip) in enumerate(zip(stage_pcts["Solve"], stage_pcts["I/O & Setup"])):
        ax2.text(xg[i], sp / 2.0, f"{sp:.1f}%", ha="center", va="center",
                 fontsize=5.75, fontweight="bold", color="white", zorder=3.5)
        if ip >= 10.0:
            ax2.text(xg[i], 100.0 - ip / 2.0, f"{ip:.1f}%", ha="center", va="center",
                     fontsize=5.2, color="#334155", zorder=3.5)

    ov_pcts = [e + c for e, c in zip(stage_pcts["ECMP"], stage_pcts["Cert."])]
    ax2.text(
        1.0, 107.8,
        f"ECMP + Cert.: {min(ov_pcts):.1f}–{max(ov_pcts):.1f}%",
        fontsize=5.2, fontweight="bold", color="#075985", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.65),
        zorder=5.0,
    )
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=5.85)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Share of cold runtime (%)", labelpad=3)
    ax2.set_title("(c) BEX Stage Share", pad=9, color="#0F172A")

    fig.legend(
        *ax2.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.865, 0.965),
        ncol=2, frameon=False, fontsize=5.8, handlelength=0.95,
        columnspacing=0.75, handletextpad=0.35, labelspacing=0.45,
    )

    buf = io.BytesIO()
    fig.savefig(
        buf, format="pdf",
        metadata={"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"},
    )
    plt.close(fig)
    result = buf.getvalue()

    with pymupdf.open(stream=result, filetype="pdf") as chk:
        require(len(chk) == 1, "fig6 must be single-page PDF")
        txt = chk[0].get_text()
        require("Blind" not in txt and "blind" not in txt and "Tier-R1" not in txt,
                "Forbidden label leaked into fig6")
        for token in ("0.98", "0.91", "0.37", "0.81", "32 GiB", "85.5%", "93.4%", "93.0%",
                      "I/O & Setup", "Dev 16", "Reserved 16",
                      "0/32 timeout", "37.4 s", "32/32", "4.7×", "ECMP + Cert."):
            require(token in txt, f"Missing expected label {token} in fig6")
    return result


def tables(lang):
    src = MS / "generated" / f"generated_tables_{lang}.tex"
    original = locked(src, TABLES[lang]).decode("utf-8")
    s = original.replace("by manuscript/scripts/build_paper_data.py", "for publication")
    if lang == "en":
        wording = [
            ("blind Reserved~16", "Reserved~16"),
            ("fresh blind runs", "frozen-protocol runs"),
            ("Reserved (all blind)", "Reserved (full cohort)"),
            ("Holdout (16,", "Reserved (16,"),
            ("Post-blind", "Post-evaluation"), ("post-blind", "post-evaluation"),
            (r"Purified $2\times 2$ causal placebo results isolating Factor~A",
             r"Partner policies ($2$ on-arc rules $\times$ $2$ controls) for Factor~A"),
            ("from Factor~B (descending $-x$ contributor ranking)",
             "and a within-arc test of Factor~B (descending flow $x$ vs. uniform sampling)"),
            ("Factor~A: confirmed", "Factor~A: supported"),
            ("Factor~B: not supp.", "B: no gain detected"),
            ("Factor~B: neutral", "B: no gain detected"),
            ("partner-search-per-blocked ratios", "searches per blocked event relative to Full,"),
            ("search ratios $", "search ratios relative to Full $"),
            ("$11/0/3$ ($p=0.0574$)", "$11/0/3$ (unadjusted $p=0.0574$)"),
            ("Wall (RSS) gives total", "Wall (RSS) uses the same seed and gives total"),
            ("sum over 16 instances, replicate~0", "sum over 16 instances, seed~0"),
            ("60~s, 1~thread, replicate~0; combining", "60~s, 1~thread, seed~0; combining"),
            ("Manipulation checks on R16", "Protocol integrity checks on R16"),
            ("single deterministic replicate", "single deterministic seed"),
            ("Complete CPU and memory compute ledger for the frozen", "CPU time and peak memory for the frozen"),
            ("SL-3 (C++) exits early via hardcoded stagnation stopping (WAIT$=15$~s, VNS$=50$), explaining its identical 10~s and 60~s excess",
             "SL-3 (C++) retains its stagnation rule (WAIT$=15$~s, VNS$=50$). At 10~s and 60~s it recorded the same excess"),
            (r"exhibits a near-flat total/solve slope \emph{not} because it hits the 60~s wall cap, but due to hardcoded stagnation early-stopping (WAIT$=15$~s, VNS$=50$): across all 32 instances, elapsed time lies in",
             "finishes below the 60~s cap. The near-flat slopes are consistent with its stopping rule (WAIT$=15$~s, VNS$=50$). Across all 32 instances, elapsed time through output lies in"),
            (r"the $\Theta(2^{\min(d,61)})$ stacked-diamond recursion bound",
             r"the $\Theta(2^s)$ call count on admitted diamond chains with $s\le61$"),
            ("SetA uses $T=2, K=6$ (1 outage/period); SetB uses $T=12, K=8$ (11 equal-budget transitions).",
             "SetA uses $T=2, K=6$ (1 outage in the non-nominal period); SetB uses $T=12, K=8$ (11 equal-budget non-nominal transitions)."),
            ("Outages/p (Tot.) = scheduled outages per period (total across all periods).",
             "Outages/p (Tot.) = scheduled outages per non-nominal period (nominal period has no outages; total across all non-nominal periods)."),
            ("and setB-10, 12. Removing",
             "and setB-10, 12 (leaving the six lower-exposure instances plus the archive-exposed instance). Removing"),
            ("SL-3 (Py) ran replicate~0 only at 300~s). Excess, Edits, and serial Wall (RSS) use replicate~0.",
             "SL-3 (Py) ran seed~0 only at 300~s). Excess, Edits, and serial Wall (RSS) use seed~0."),
            ("Excess (rep 0) & Edits (rep 0)",
             "Excess (seed 0) & Edits (seed 0)"),
            ("SL-3 (Py) ran replicate~0 only.",
             "SL-3 (Py) ran seed~0 only, and VBS/VBS+ reuse that seed across all three seeds when computing majority votes."),
            ("60~s replicate~0 metrics", "60~s seed~0 metrics"),
            ("development instances (replicate~0)", "development instances (seed~0)"),
            ("across replicates 0, 1, and 2). Seven rows across two instances (setA-20 and setB-12) show replicate~0 disagreeing",
             "across seeds 0, 1, and 2). Seven rows across two instances (setA-20 and setB-12) show seed~0 disagreeing"),
            (r"rep 0 & rep 1 & rep 2 & Maj-3 & rep 0 $\ne$ Maj",
             r"seed 0 & seed 1 & seed 2 & Maj-3 & seed 0 $\ne$ Maj"),
            ("frozen 904-cell matrix", "frozen 904-run matrix"),
            ("Combines read-only frozen replicate~0 with two fresh cold-start replicates (1 and 2).",
             "Combines read-only frozen seed~0 with two fresh cold-start repeats (1 and 2)."),
            (r"relative to the frozen baseline replicate and distinct solution hashes relative to replicate~0 across replicates~1--2 were observed, confirming HiGHS path/wall-clock sensitivity without altering any paired W/T/L outcome. Prov.\ = provenance version; L/L/W = Loss/Loss/Win across replicates~0, 1, 2.",
             r"relative to the frozen baseline run and distinct solution hashes relative to seed~0 across repeats~1--2 were observed, confirming HiGHS path/wall-clock sensitivity without changing any majority-vote W/T/L outcome across these four groups. Prov.\ = provenance version; L/L/W = Loss/Loss/Win across repeats~0, 1, 2."),
            ("(1~thread, replicate~0, Windows cold start)", "(1~thread, seed~0, Windows cold start)"),
            ("Zero contract-valid instances were found; zero synthetic or post-hoc outage tickets were fabricated to pad the sample.",
             "None of the screened archives met all inclusion criteria; no synthetic or post-hoc outage annotations were used."),
            (r"(external protocol \S9.2)", "(archived external-audit specification, Section~9.2)"),
            ("Authenticated portals (RENATER, DFN) were respected without circumvention.",
             "Authenticated portals (RENATER, DFN) were excluded due to access restrictions."),
            ("EXEMPT REPRODUCIBILITY CROSSWALK: Mapping between academic terms used in the main manuscript and raw identifiers in the frozen repository archive (underscores retained strictly for exact artifact lookup).",
             "Reproducibility crosswalk mapping manuscript terms to verbatim identifiers in the frozen repository archive for exact artifact lookup."),
            ("total $15{,}233.14$~CPU-s $=4.2314 / 8.0$~CPU-h",
             "total $15{,}233.14$~CPU-s ($4.2314$~CPU-h out of an $8.0$~CPU-h budget)"),
            ("Non-isochronous external reference against the best published MLU",
             "External reference under non-matched conditions against the best published MLU"),
            ("removing unpinned threshold skips.",
             "removing unpinned floor skips; Extend Skips = omitted unpinned pricing evaluations in Full."),
            (r"Note: Signed tick difference is opponent minus BEX (positive favors BEX).",
             r"Note: Rank (first differing rank), $\Delta$ ticks, and Tier report the lowest-indexed seed matching the majority outcome. Signed tick difference is opponent minus BEX (positive favors BEX)."),
            ("Because placebo variants ran under WSL2", "Because these ablation variants ran under WSL2"),
        ]
    else:
        wording = [
            ("盲测 Reserved~16", "Reserved~16"), ("16 盲测例", "16 个保留例"),
            ("Reserved（全部盲测）", "Reserved（全组）"), ("盲测16", "保留16"),
            ("盲测推断", "确认性推断"), ("盲测后", "评估后"),
            ("在Reserved~16", "在 Reserved~16"),
            ("为Reserved~16", "为 Reserved~16"),
            ("与Reserved~16", "与 Reserved~16"),
            ("零流违约", "零流违例"),
            ("互阻成对改进", "互阻配对"),
            (r"净化 $2\times 2$ 因果安慰剂对照结果（区分因子~A 阻塞弧贡献者定位与因子~B $-x$ 降序排序）",
             r"伙伴策略对照（因子~A 为 $2$ 种阻塞弧策略 $\times$ $2$ 种对照，因子~B 在弧内比较按流量 $x$ 降序与均匀抽样）"),
            ("覆盖Reserved", "覆盖 Reserved"),
            ("因子~A：证实", "因子~A：支持"), ("因子~B：中性", "B：未检出收益"),
            ("因子~B：未支持", "B：未检出收益"),
            ("非阻塞/随机对照的每阻塞伙伴搜索比为", "每次受阻触发搜索数相对完整版的比值为非阻塞/随机对照"),
            ("搜索比位于", "相对完整版的搜索比位于"),
            ("$11/0/3$（$p=0.0574$）", "$11/0/3$（未校正 $p=0.0574$）"),
            ("Wall (RSS) 为", "Wall (RSS) 为同一种子下"),
            ("16 例总和，编号 0", "16 例总和，种子 0"),
            ("60~s，单线程，编号~0", "60~s，单线程，种子~0"),
            ("R16 操控检验", "R16 实验条件核查"),
            ("单个确定性重复", "单个确定性种子"),
            ("因硬编码停滞早停（WAIT$=15$~s，VNS$=50$）致 10~s", "保留原停滞规则（WAIT$=15$~s，VNS$=50$）。其 10~s"),
            ("平坦斜率源于硬编码停滞早停", "近乎平坦的斜率与其停滞规则一致"),
            ("全部 32 例耗时位于", "全部 32 例从冷启动至输出完成的耗时位于"),
            ("，而非触及 60~s 上限。", "，均未触及 60~s 上限。"),
            (r"$\Theta(2^{\min(d,61)})$ 叠接菱形递归界", r"通过准入的串联菱形调用数 $\Theta(2^s)$，$s\le61$"),
            ("断链/期（总）表示每期计划断链数（及全期总数）；",
             "断链/期（总）表示每个非标称期（标称期无断链）的计划断链数（及全部非标称期总数）；"),
            ("曝光子队列敏感性表", "既往接触子队列敏感性表"),
            ("括注首位回退数 PRR", "括注峰值负载退化数（PRR）"),
            ("严格低暴露子集", "低接触子集"),
            (r"严格低暴露$^{\dagger}$", r"低接触子集$^{\dagger}$"),
            ("去除诊断暴露例", "去除诊断接触例"),
            ("9 个诊断暴露例", "9 个诊断接触例（余下为六个低接触算例及仅存档接触算例）"),
            ("仅运行编号~0）。超额和、编辑数及串行墙钟（RSS）均取编号~0。",
             "仅运行种子~0）。超额和、编辑数及串行墙钟（RSS）均取种子~0。"),
            ("SL-3（Py）仅运行编号~0。",
             "SL-3（Py）仅运行种子~0，VBS 与 VBS+ 在计算三随机种子多数决时复用该结果。"),
            ("历史暴露开发例编号 0", "历史接触开发例种子 0"),
            ("在编号~0、1、2 上的结果）。两个算例（setA-20 与 setB-12）共 7 行出现编号~0 与三随机种子多数决不符。",
             "在种子~0、1、2 上的结果）。两个算例（setA-20 与 setB-12）共 7 行出现种子~0 与三随机种子多数决不符。"),
            (r"编号 0 & 编号 1 & 编号 2 & 多数决 & 编号 0 偏离 & 首位位次 & $\Delta$ ticks",
             r"种子 0 & 种子 1 & 种子 2 & 多数决 & 种子 0 偏离 & 分歧位次 & $\Delta$ tick"),
            ("不改写冻结 904 格主表", "不改写冻结 904 次运行主表"),
            ("相对于冻结基线编号~0 均出现零次多数决翻转，且编号~1--2 的解哈希均不同于编号~0，表明 HiGHS 存在路径与墙钟敏感性但不改变任何配对 W/T/L 胜负。来源指协议版本；L/L/W 表示编号~0、1、2 依次为负/负/胜。",
             "相对于冻结基线种子~0 均出现零次多数决翻转，且重复~1--2 的解哈希均不同于种子~0，表明 HiGHS 存在路径与墙钟敏感性但不改变四组探索性复测中的任何多数决 W/T/L 结果。来源指协议版本；L/L/W 表示重复~0、1、2 依次为负/负/胜。"),
            ("仅落后于 setA-04 与 setA-16。",
             "仅在 setA-04 与 setA-16 上落后（具体微单位差见上表对应行）。"),
            ("单线程，编号~0，Windows 冷启动", "单线程，种子~0，Windows 冷启动"),
            ("移除未锁阈值跳过", "移除未锁下界跳过；扩展跳过数记录 BEX（完整版）在候选段定价扩展中略过的未锁坐标评估次数"),
            (r"注：有符号 tick 差为对手减 BEX（正值利于 BEX）；",
             r"注：分歧位次、$\Delta$ tick 与档位均取自与多数决一致的首个随机种子；有符号 tick 差为对手减 BEX（正值利于 BEX）；"),
            ("0 例合格，零造假。", "0 例满足全部纳入标准，未使用合成或事后构造的断链标注。"),
            (r"冻结外部检验契约 \S9.2", "复现归档中的外部维护审计契约（第~9.2 节）"),
            ("遇登录墙门户（RENATER、DFN）均止步未绕过。",
             "需要登录授权的门户（RENATER、DFN）因访问限制未纳入。"),
            ("【豁免复现映射表】正文学术术语与冻结代码仓库原始制品 ID 的精确对照（本表豁免禁用下划线规则以供复现检索）。",
             "复现标识符对照表：正文学术术语与冻结代码仓库原始制品 ID 的精确对应（原样保留标识符以便精确检索）。"),
            ("非等时外部参考表（不同限时/硬件/判分器，不作等时对比；",
             "非对等评测条件下的外部参考表（不同限时、硬件与判分精度，不作等时速度对比；"),
            ("因安慰剂变体运行于 WSL2", "因该消融变体运行于 WSL2"),
        ]
    for old, new in wording:
        require(old in s, f"Missing wording: {old}")
        s = s.replace(old, new)
    # Keep the context inside the first float, even when TeX moves Table 2.
    s = s.replace(r"\end{table}", "\\primaryContext\n\\end{table}", 1)
    # Keep the two reproducibility tables near their section and the references.
    intro, tail = s.split(r"\newcommand{\tabSuppCrosswalk}", 1)
    s = intro + r"\newcommand{\tabSuppCrosswalk}" + tail.replace(
        r"\begin{table}[htbp]", r"\begin{table}[!htb]"
    )
    # Only line breaking in the narrow narrative columns changes.
    s = re.sub(r"p\{(\d+\.\d+cm)\}", r">{\\raggedright\\arraybackslash}p{\1}", s)
    require(re.findall(r"\d+(?:\.\d+)?", original) == re.findall(r"\d+(?:\.\d+)?", s),
            f"Numeric drift in {lang}")
    require(not re.search(r"(?i)\bblind\b(?! spots)|盲测|holdout", s), f"Old exposure label in {lang}")
    # Generated data sources end with a spare blank line. Publish one terminal LF.
    return (s.rstrip("\n") + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    args = parser.parse_args()
    outputs = {f"generated_tables_{lang}.tex": tables(lang) for lang in TABLES}
    outputs["fig1_problem_motivation.pdf"] = fig1_publication()
    outputs["fig2_bex_architecture.pdf"] = fig2_publication()
    outputs["fig3_main_reserved_comparison.pdf"] = fig3_publication()
    outputs["fig4_anytime_and_pareto.pdf"] = fig4_publication()
    outputs["fig6_scalability_and_boundary.pdf"] = fig6_publication()
    outputs.update({name: figure(name) for name in FIGURES})
    if not args.check:
        PUB.mkdir(exist_ok=True)
    for name, data in outputs.items():
        target = PUB / name
        if not args.check:
            target.write_bytes(data)
        require(target.read_bytes() == data, f"Publication copy differs: {name}")
        print(name, hashlib.sha256(data).hexdigest())
    print("DISPLAY PASS: 2 numeric streams identical; 5 publication PDFs verified (fig1/fig3/fig4/fig6 vector-redesigned from locked data; fig2 high-res PDF 1.4 from locked asset)")


if __name__ == "__main__":
    main()
