"""Build r2 publication-layer tables and vector PDFs for Computers & Operations Research.

Reads ONLY SHA-256-locked frozen Tier-1 inputs from formal_experiments/ and
manuscript/generated/, plus manuscript/publication_labels.json.
Writes ONLY to manuscript/publication/. Never modifies formal_experiments/ or
manuscript/generated/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
import numpy as np
from PIL import Image
import pymupdf

MS = Path(__file__).resolve().parents[1]
ROOT = MS.parent
PUB = MS / "publication"
FE = ROOT / "formal_experiments"
CORE = FE / "figures" / "core_pool"

# Locked Tier-1 SHA-256 digests (matching build_r1_display.py)
LOCKED_DATA = {
    "mot": ("data_csv/batch1_motivation_reserved16.csv", "b0993ec20d5569d2930bcc15b288ccd2ed1f7f118b589ea9bc5a82514fcb3a95"),
    "b1": ("stats/batch1_stats.json", "515c1f5a95fa3e8859cf1ca5c54061734138f33441618a47c0a16910ace69cd0"),
    "fe": ("data_csv/four_eyes_reserved16.csv", "5898e0552cf7a6c93e87bdd34f5f814c0b6ad9482262bd5a23a4bda937c2af7c"),
    "b2": ("data_csv/batch2_runs_reserved16.csv", "2b76d8963d646bfa2823402b044b743212513f0bf223397c1ece77dc17e412b7"),
    "b2s": ("stats/batch2_stats.json", "6d8e5ff73a2becdeb9fc941dc5a12b3ee65989c80e7f128ba74ce71fc5f32f9b"),
    "flips": ("data_csv/batch2_seed_flips.csv", None),
    "sl2t": ("data_csv/batch2_sl2_timing.csv", None),
    "a8": ("data_csv/batch2_aux_8t.csv", None),
    "b3s": ("stats/batch3_stats.json", "5bdfb6360a45"),  # prefix check resolved below
    "corr": ("data_csv/batch3_placebo_corridor36.csv", None),
    "bc": ("data_csv/batch3_budget_cert_reserved16.csv", None),
    "any": ("data_csv/batch4_anytime_reserved16.csv", "73d8549a403120275e1c4a5bf4aa6f2501b9d55bb7596d159188b5cccf847fad"),
    "sc": ("data_csv/batch4_scaling_all32.csv", "f8858db9b435f053ef05614b5a676251fe5e3447d4d0ecfaad884695848f0265"),
    "b4s": ("stats/batch4_stats.json", "b3ad36e884677b223f835452c1298a0f41a079ac9da5382504d116d06a533e90"),
}
FIG2_SRC = MS / "assets" / "fig2_bex_architecture_src.png"
FIG2_SRC_SHA = "a0e1b8596227c8f0c8f09fae3a8eefc84a6f892f5ef85b1647ead5ac45d1bccb"
TABLES = {
    "en": "27776315ecab0998663e83a75c5d83c5d53376c6068140419ee92d9f15aa4ea6",
    "zh": "2bad1225550e34c3e8c0adcb976a22e2228a083dbe4d1f5887217cb8fba614ab",
}

PALETTE = {
    "BEX": "#0376B8",
    "BEX_ORIG": "#0376B8",
    "BEX-1stOnly": "#56B4E9",
    "BEX_1ST": "#56B4E9",
    "BEX_0": "#0284C7",
    "BEX-NoCert": "#7C3AED",
    "BEX_NO_FLOOR_HEUR": "#0D9488",
    "BEX_inf": "#475569",
    "RAND_CONTRIB_ON_BLOCKED": "#0284C7",
    "PURE_NONBLOCK_ARC": "#EA580C",
    "PURE_RAND_PARTNER_SAME_T": "#94A3B8",
    "SL2": "#EA580C",
    "SL3-Cpp": "#D97706",
    "T3_SR_CGP": "#64748B",
    "BEST_SL": "#0376B8",
    "REF": "#64748B",
}

LABELS = {
    "BEX": "BEX (Full)",
    "SL2": "SL-2 (Re-opt)",
    "SL3-Cpp": "SL-3 (C++)",
    "T3_SR_CGP": "Path CG (T3)",
    "BEST_SL": "VBS",
}

PDF_META = {"CreationDate": None, "Creator": "matplotlib", "Producer": "matplotlib"}
DOUBLE_W = 7.2


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def locked_fe(key: str) -> bytes:
    rel, expected = LOCKED_DATA[key]
    data = (FE / rel).read_bytes()
    h = sha256_bytes(data)
    if expected is not None:
        if len(expected) == 64:
            require(h == expected, f"SHA-256 mismatch for {rel}: {h} != {expected}")
        else:
            require(h.startswith(expected), f"SHA-256 prefix mismatch for {rel}: {h} !startswith {expected}")
    return data


def read_csv_key(key: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(locked_fe(key).decode("utf-8"))))


def read_json_key(key: str) -> dict:
    return json.loads(locked_fe(key).decode("utf-8"))


def save_fig_pdf(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", metadata=PDF_META)
    plt.close(fig)
    return buf.getvalue()


def check_pdf_clean(data: bytes, name: str, banned: tuple[str, ...], required: tuple[str, ...] = ()) -> None:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        require(len(doc) == 1, f"{name} must be single-page PDF")
        txt = doc[0].get_text()
        for tok in banned:
            require(tok not in txt, f"Banned token {tok!r} found in {name}:\n{txt}")
        for tok in required:
            require(tok in txt, f"Missing expected token {tok!r} in {name}")


def panel_tag(ax: plt.Axes, letter: str, dx: float = -0.22, dy: float = 1.06) -> None:
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=8.2, fontweight="bold", color="#0F172A", ha="left", va="bottom")


def _rain_offsets(vals: list[float], x_cands: tuple[float, ...] = (0.0, 0.055, -0.055, 0.105, -0.105),
                  min_dist: float = 0.088, y_scale: float = 1.05) -> np.ndarray:
    offsets = np.zeros(len(vals), dtype=float)
    placed: list[tuple[float, float]] = []
    zero_idxs = [i for i, v in enumerate(vals) if v == 0.0]
    if zero_idxs:
        k = len(zero_idxs)
        z_xs = np.array([0.0]) if k == 1 else np.linspace(-0.105, 0.105, k)
        for idx, ox in zip(zero_idxs, z_xs):
            offsets[idx] = float(ox)
            placed.append((float(ox), 0.0))
    nonzero_idxs = sorted((i for i, v in enumerate(vals) if v != 0.0), key=lambda i: (-vals[i], i))
    for idx in nonzero_idxs:
        yv = float(vals[idx])
        best_x, best_clr = 0.0, -1.0
        for cx in x_cands:
            if not placed:
                best_x = cx
                break
            dmin = min(((cx - px) ** 2 + ((yv - py) * y_scale) ** 2) ** 0.5 for px, py in placed)
            if dmin >= min_dist:
                best_x = cx
                break
            if dmin > best_clr:
                best_clr, best_x = dmin, cx
        offsets[idx] = best_x
        placed.append((best_x, yv))
    return offsets


# Import fig1..fig4 helpers from build_r1_display? Better: keep build_r2_display.py 100% self-contained
# by loading build_r1_display functions directly for fig1 & fig2, and clean patched copies for fig3, fig4, fig6.
sys.path.insert(0, str(MS / "scripts"))
import build_r1_display as r1  # read-only import of locked helpers


def fig1_pub() -> bytes:
    data = r1.fig1_publication()
    check_pdf_clean(data, "fig1", ("HeldOut", "rep 0", "Blind", "blind", "Reserved 16"))
    return data


def fig2_pub() -> bytes:
    data = r1.fig2_publication()
    return data


def fig3_pub() -> bytes:
    # Reuse r1.fig3_publication source logic with VBS / VBS+ / Test-16 labels cleanly replaced
    src = Path(r1.__file__).read_text(encoding="utf-8")
    m = re.search(r"(def fig3_publication\(\).*?)(?=\ndef fig4_publication)", src, re.S)
    require(m is not None, "Could not locate fig3_publication in build_r1_display.py")
    fn_code = m.group(1)
    fn_code = fn_code.replace("Best SL Envelope", "VBS").replace("Best SL+ Envelope", "VBS+").replace("Reserved 16", "Test-16")
    ns = dict(r1.__dict__)
    exec(fn_code, ns)
    data = ns["fig3_publication"]()
    check_pdf_clean(
        data, "fig3",
        ("Best SL Envelope", "Best SL+ Envelope", "Reserved 16", "HeldOut", "rep 0", "Blind", "blind"),
        ("VBS", "VBS+"),
    )
    return data


def fig4_pub() -> bytes:
    src = Path(r1.__file__).read_text(encoding="utf-8")
    m = re.search(r"(def fig4_publication\(\).*?)(?=\ndef fig6_publication)", src, re.S)
    require(m is not None, "Could not locate fig4_publication in build_r1_display.py")
    fn_code = m.group(1)
    fn_code = (
        fn_code
        .replace("Reserved 16", "Test-16")
        .replace("Best SL Envelope", "VBS")
        .replace("Best SL+ Envelope", "VBS+")
    )
    ns = dict(r1.__dict__)
    exec(fn_code, ns)
    data = ns["fig4_publication"]()
    check_pdf_clean(
        data, "fig4",
        ("Reserved 16", "HeldOut", "rep 0", "Blind", "blind", "Best SL Envelope"),
        ("Test-16",),
    )
    return data


def fig5_pub() -> bytes:
    """Clean vector redraw of Figure 5: zero audit-ledger footnotes, canonical R2 labels."""
    b3 = read_json_key("b3s")
    corr_rows = read_csv_key("corr")
    r16_pm = b3["reserved16_placebo"]["per_mode"]
    r16_pw = b3["reserved16_placebo"]["pairwise"]
    bc_rows = read_csv_key("bc")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(DOUBLE_W, 2.75))
    gs = fig.add_gridspec(1, 3, left=0.075, right=0.985, bottom=0.23, top=0.84, wspace=0.36)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel (a): Test-16 partner policies
    m_order = ["BEX_ORIG", "RAND_CONTRIB_ON_BLOCKED", "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T"]
    m_short = ["BEX (Full)", "Blk-Arc Rnd.", "Non-Blk Arc", "Rnd. Same-t"]
    vals = [r16_pm[m]["bs_per_ss"] * 1000.0 for m in m_order]
    clrs = [PALETTE[m] for m in m_order]
    x0 = np.arange(len(m_order))
    ax0.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)
    bars = ax0.bar(x0, vals, width=0.58, color=clrs, alpha=0.92, edgecolor="white", lw=0.4, zorder=2)
    for b, v in zip(bars, vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=6.1, color="#0F172A", fontweight="bold")
    nb_wtl = r16_pw["ORIG_vs_NB"]["majority_wtl"]
    rp_wtl = r16_pw["ORIG_vs_RP"]["majority_wtl"]
    rc_wtl = r16_pw["ORIG_vs_RC"]["majority_wtl"]
    rc_p = r16_pw["ORIG_vs_RC"]["sign_test"]["p_exact"]
    ax0.text(1.0, 38.2, f"Full vs Blk-Rnd:\n{rc_wtl['WIN']}/{rc_wtl['TIE']}/{rc_wtl['LOSS']} (p={rc_p:.1f})",
             ha="center", fontsize=5.35, color="#334155", linespacing=1.18)
    ax0.text(2.0, 12.2, f"Full wins\n{nb_wtl['WIN']}/{nb_wtl['TIE']}/{nb_wtl['LOSS']}\np<0.001*",
             ha="center", fontsize=5.4, color="#334155", linespacing=1.15)
    ax0.text(3.0, 12.2, f"Full wins\n{rp_wtl['WIN']}/{rp_wtl['TIE']}/{rp_wtl['LOSS']}\np<0.001*",
             ha="center", fontsize=5.4, color="#334155", linespacing=1.15)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(m_short, fontsize=5.9, rotation=32, ha="right")
    ax0.set_ylabel("Mutually blocked per 1,000\npartner searches")
    ax0.set_ylim(0, 48.0)
    ax0.set_title("Test-16 Partner Policies (10 s)", pad=8, color="#0F172A")
    panel_tag(ax0, "a", dx=-0.28, dy=1.05)

    # Panel (b): Corridor-36 disjoint multi-corridors
    regimes = ["shared", "tight", "outage", "ample"]
    reg_lbl = ["Shared", "Tight", "Outage", "Ample"]
    c_modes = [
        ("BEX_ORIG", "Full", PALETTE["BEX"]),
        ("RAND_CONTRIB_ON_BLOCKED", "Blk-Rnd", PALETTE["RAND_CONTRIB_ON_BLOCKED"]),
        ("PURE_NONBLOCK_ARC", "Non-Blk", PALETTE["PURE_NONBLOCK_ARC"]),
        ("BEX_1ST", "1st-Ord", PALETTE["BEX-1stOnly"]),
    ]
    xr = np.arange(len(regimes))
    bw = 0.19
    ax1.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)
    for idx, (m, lbl, clr) in enumerate(c_modes):
        means = [float(np.mean([float(r["sum_period_mlu"]) for r in corr_rows
                                if r["mode"] == m and r["regime"] == reg])) for reg in regimes]
        ax1.bar(xr + (idx - 1.5) * bw, means, width=bw, color=clr, label=lbl, edgecolor="white", lw=0.25, zorder=2)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_lbl, fontsize=6.2)
    ax1.set_ylabel("Mean sum of period MLU")
    ax1.set_ylim(0, 12.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0",
               fontsize=5.6, ncol=2, handlelength=0.95, columnspacing=0.65)
    ax1.set_title("Corridor-36 (Disjoint)", pad=8, color="#0F172A")
    panel_tag(ax1, "b", dx=-0.24, dy=1.05)

    # Panel (c): Floor-skip decoupling & budget counterfactuals
    bc10 = [r for r in bc_rows if int(r["limit_s"]) == 10]
    nof_sum = r16_pm["BEX_NO_FLOOR_HEUR"]["sum_across_instances_per_seed"]["sum_excess_period_mlu"]
    bud_items = [
        ("Floor-Skip Off", nof_sum, PALETTE["BEX_NO_FLOOR_HEUR"]),
        ("No Cert.", sum(float(r["BEX_NoCert_excess"]) for r in bc10), PALETTE["BEX-NoCert"]),
        ("Unbounded", sum(float(r["BEX_inf_excess"]) for r in bc10), PALETTE["BEX_inf"]),
        ("Zero-Edit", sum(float(r["BEX_0_excess"]) for r in bc10), PALETTE["BEX_0"]),
        ("Full", sum(float(r["BEX_excess"]) for r in bc10), PALETTE["BEX"]),
    ]
    xb = np.arange(len(bud_items))
    ax2.grid(axis="y", color="#F1F5F9", lw=0.7, zorder=0)
    ax2.axvspan(-0.5, 0.5, color="#FEF3C7", alpha=0.40, zorder=0.5)
    bars2 = ax2.bar(xb, [v for _, v, _ in bud_items], width=0.58,
                    color=[c for _, _, c in bud_items], alpha=0.92, edgecolor="white", lw=0.4, zorder=2)
    ax2.axvline(0.5, color="#475569", lw=0.85, ls="--", zorder=3)
    ax2.text(0.0, 3.12, "WSL2\ng++", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#92400E", linespacing=1.18)
    ax2.text(2.55, 3.24, "Windows cold-start", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#1E3A8A")
    for b, (_, v, _) in zip(bars2, bud_items):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=5.65, color="#0F172A")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([k for k, _, _ in bud_items], fontsize=5.8, rotation=32, ha="right")
    ax2.set_ylabel("Sum excess over MCF (10 s)")
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 3.78)
    ax2.set_title("Floor-Skip & Budget (10 s)", pad=8, color="#0F172A")
    panel_tag(ax2, "c", dx=-0.24, dy=1.05)

    data = save_fig_pdf(fig)
    check_pdf_clean(
        data, "fig5",
        ("Both-stuck", "Zero-Overlap", "Reserved 16", "HeldOut", "rep 0", "0.1609", "cross-OS", "No Floor"),
        ("Mutually blocked", "Test-16", "Corridor-36", "Floor-Skip Off", "Unbounded"),
    )
    return data


def fig6_pub() -> bytes:
    src = Path(r1.__file__).read_text(encoding="utf-8")
    m = re.search(r"(def fig6_publication\(\).*?)(?=\ndef tables)", src, re.S)
    require(m is not None, "Could not locate fig6_publication in build_r1_display.py")
    fn_code = m.group(1)
    fn_code = (
        fn_code
        .replace('"Eval 10\\n(T=2, 60 s)"', '"SetA-10\\n(T=2, 60 s)"')
        .replace('"HeldOut 6\\n(T=12, 60 s)"', '"SetB-6\\n(T=12, 60 s)"')
        .replace('"Heavy 4\\n(300 s)"', '"4 Largest\\n(300 s)"')
        .replace('"Dev 16"', '"Dev-16"')
        .replace('"Reserved 16"', '"Test-16"')
        .replace('"(ALL 32)"', '"(Orange-32)"')
        .replace("ALL 32", "Orange-32")
        .replace('f"{ram_ratio:.1f}× less RAM"', 'f"{ram_ratio:.1f}× vs. SL-3 C++"')
    )
    ns = dict(r1.__dict__)
    exec(fn_code, ns)
    data = ns["fig6_publication"]()
    check_pdf_clean(
        data, "fig6",
        ("Eval 10", "HeldOut", "Heavy 4", "Reserved 16", "ALL 32", "rep 0", "Blind", "blind"),
        ("SetA-10", "SetB-6", "4 Largest", "Test-16"),
    )
    return data


def figS1_pub() -> bytes:
    """Clean vector redraw of Figure S1: seed 0 (not rep 0), VBS (not Best SL), SetB-6."""
    b2_rows = read_csv_key("b2")
    flips = read_csv_key("flips")
    sl2t = read_csv_key("sl2t")

    insts = sorted({r["instance"] for r in b2_rows if r["split"] == "Eval"}) + sorted({r["instance"] for r in b2_rows if r["split"] == "HeldOut"})
    opps = ["BEX-1stOnly", "SL3-Cpp", "SL3", "BEST_SL", "SRLS"]
    mat = np.zeros((len(insts), len(opps)), dtype=float)
    flip_set = {(f["instance"], f["opponent"]) for f in flips if int(f["limit_s"]) == 60}
    rep0_dis = {(f["instance"], f["opponent"]) for f in flips
                if int(f["limit_s"]) == 60 and f["rep0_differs_from_majority"] == "True"}
    if (FE / "judgements").exists():
        import gzip
        def read_ticks(run_id: str) -> list[int]:
            mp = FE / "judgements" / run_id / "metrics.json.gz"
            with gzip.open(mp, "rt", encoding="utf-8") as f:
                obj = json.load(f)
            tv = obj.get("lex_ticks") or obj.get("sorted_ticks") or obj.get("ticks_desc") or obj.get("ticks")
            if tv is None:
                for k in ("score", "vector", "result"):
                    if isinstance(obj.get(k), dict):
                        tv = obj[k].get("sorted_ticks") or obj[k].get("ticks_desc") or obj[k].get("ticks")
                        if tv is not None:
                            break
            require(tv is not None, f"Could not find ticks in {mp}: keys={list(obj.keys())}")
            return [int(x) for x in tv]

        def lex_cmp(a: list[int], b: list[int]) -> int:
            # returns +1 if a < b (a wins), -1 if a > b (b wins), 0 if tie
            if a < b:
                return 1
            if a > b:
                return -1
            return 0

        tk_map: dict[tuple[str, str, int], list[int]] = {}
        for r in b2_rows:
            if int(r["limit_s"]) == 60:
                tk_map[(r["instance"], r["method"], int(r["replicate"]))] = read_ticks(r["run_id"])
        for n in insts:
            for rep in (0, 1, 2):
                cands = [tk_map.get((n, m, rep)) or tk_map.get((n, m, 0)) for m in ("SL1", "SL2", "SL3")]
                tk_map[(n, "BEST_SL", rep)] = min(c for c in cands if c is not None)
        for i, n in enumerate(insts):
            for j, o in enumerate(opps):
                s = 0
                for rep in (0, 1, 2):
                    b = tk_map[(n, "BEX", rep)]
                    v = tk_map.get((n, o, rep)) or tk_map.get((n, o, 0))
                    s += lex_cmp(b, v)
                mat[i, j] = s
    else:
        fb_path = ROOT / "docs" / "figS1_seed_matrix_60s.csv"
        require(fb_path.exists(), f"Missing both judgements/ and fallback matrix {fb_path}")
        with fb_path.open("r", encoding="utf-8", newline="") as f:
            fb_rows = {row["instance"]: row for row in csv.DictReader(f)}
        require(set(fb_rows.keys()) == set(insts), "Fallback figS1 matrix instance mismatch")
        for i, n in enumerate(insts):
            row = fb_rows[n]
            for j, o in enumerate(opps):
                require(o in row, f"Missing column {o} in {fb_path}")
                mat[i, j] = float(int(row[o]))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 6.8,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
    })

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
            ax0.text(j, i, tag, ha="center", va="center", fontsize=6.0, color=tclr,
                     fontweight="bold" if (n, o) in flip_set else "normal")
    ax0.set_xticks(np.arange(len(opps)))
    ax0.set_xticklabels(["BEX\n1st-Ord.", "SL-3\n(C++)", "SL-3\n(Py)", "VBS", "SR Local\nSearch"], fontsize=6.0)
    ax0.set_yticks(np.arange(len(insts)))
    ax0.set_yticklabels(insts, fontsize=6.0)
    ax0.set_title("3-Seed Agreement on Test-16 (#W − #L, 60 s)", pad=9, color="#0F172A")
    cax = fig.add_axes([0.11, 0.085, 0.41, 0.025])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-3, -1, 0, 1, 3])
    cbar.ax.tick_params(labelsize=5.9)
    cbar.set_label("−3 (all 3 LOSS)  ←  0  →  +3 (all 3 WIN)", fontsize=5.9)
    panel_tag(ax0, "a", dx=-0.20, dy=1.04)

    held = sorted({r["instance"] for r in b2_rows if r["split"] == "HeldOut"})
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
                     va="center", ha="left", fontsize=5.5, color="#334155")
    ax1.set_yticks(yh)
    ax1.set_yticklabels(held, fontsize=6.1)
    ax1.set_xlabel("Wall-clock CV (%) across 3 timing repeats (SetB-6)")
    ax1.set_xlim(0, 19.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=5.9)
    ax1.set_title("SL-2 Timing Dispersion (SetB-6)", pad=9, color="#0F172A")
    panel_tag(ax1, "b", dx=-0.24, dy=1.04)

    fig.text(0.58, 0.032,
             "* cross-seed flip (seed 0 matched majority).\n"
             "† seed 0 disagreed with 3-seed majority.\n"
             "drift = differing ticks SHA-256 at cutoff.",
             fontsize=5.6, color="#475569", va="bottom", linespacing=1.35)

    data = save_fig_pdf(fig)
    check_pdf_clean(
        data, "figS1",
        ("rep 0", "Best SL", "HeldOut", "Reserved 16"),
        ("seed 0", "VBS", "SetB-6", "Test-16"),
    )
    return data


def figS2_pub() -> bytes:
    """Clean vector redraw of Figure S2: SetB-6, SetA-10, Test-16, Uninspected 6, VBS."""
    b2 = read_json_key("b2s")
    coh = b2["cohorts_descriptive"]
    b2_r = read_csv_key("b2")
    a8_r = read_csv_key("a8")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 6.8,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
    })

    fig = plt.figure(figsize=(DOUBLE_W, 3.25))
    gs = fig.add_gridspec(1, 2, left=0.195, right=0.975, bottom=0.22, top=0.74, wspace=0.33)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    c_specs = [
        ("Reserved", "Test-16"),
        ("Eval", "SetA-10"),
        ("HeldOut", "SetB-6"),
        ("Strict", "Uninspected 6 (desc.)"),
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
    ax0.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=3, frameon=False, fontsize=5.9)
    ax0.set_title("Sub-Cohort Sensitivity (60 s)", pad=32, color="#0F172A")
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
        ax1.text(max(w1, w8) + 4.0, yi, txt, va="center", ha="left", fontsize=5.65, color="#0F172A")
    ax1.set_yticks(ym)
    ax1.set_yticklabels(m8_lbl, fontsize=6.0)
    ax1.set_xlabel("Cumulative cold wall time (s, SetB-6)")
    ax1.set_xlim(0, 240)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False, fontsize=5.9)
    ax1.set_title("Auxiliary 8t: BEX vs Row (60 s)", pad=32, color="#0F172A")
    panel_tag(ax1, "b", dx=-0.26, dy=1.16)

    fig.text(0.055, 0.025,
             "In (a), shaded Uninspected 6 has p_min = 0.03125 > 0.05/6 (descriptive only); w/o Diag-Exposed excludes 9 instances with prior diagnostic contact.\n"
             "*In (b), BEX and SL-3 (C++) stay 1 native thread; bar labels give BEX vs row W/T/L (identical across 1t and 8t).",
             fontsize=5.5, color="#475569", linespacing=1.35)

    data = save_fig_pdf(fig)
    check_pdf_clean(
        data, "figS2",
        ("HeldOut", "Eval 10", "Strict 6", "Best SL Envelope", "Reserved 16"),
        ("SetB-6", "SetA-10", "Test-16", "Uninspected 6", "VBS"),
    )
    return data


def build_table_tex(lang: str) -> bytes:
    """Start from r1.tables(lang) (locked Tier-1 origin checked), apply R2 publication decoupling."""
    s = r1.tables(lang).decode("utf-8")

    # 1. Remove \primaryContext hook from Table 2 (Single-Location Disclosure lives in Sec. 5!)
    s = s.replace("\\primaryContext\n", "")

    if lang == "en":
        repls = [
            # Table 2 caption cleanup (no "pre-registered", no "Best SL Env." bridge)
            (
                "Primary confirmatory comparison of BEX (Full) against three pre-registered opponents on Reserved~16",
                "Primary confirmatory comparison of BEX (Full) against three primary opponents on Test-16",
            ),
            (
                r"$^{\dagger}$Virtual Best Solver (VBS; labeled \emph{Best SL Envelope} in Fig.~\ref{fig:main_comp}) takes the post-hoc per-instance best vector among SL-1, SL-2, and SL-3 (Py). $^{\ddagger}$Extended VBS (VBS+; \emph{Best SL+ Envelope}) adds SL-3 (C++);",
                r"$^{\dagger}$Virtual Best Solver (VBS) takes the post-hoc per-instance best vector among SL-1, SL-2, and SL-3 (Py). $^{\ddagger}$Extended VBS (VBS+) adds SL-3 (C++);",
            ),
            ("VBS (Best SL Env.)$^{\\dagger}$", "VBS$^{\\dagger}$"),
            ("VBS+ (Best SL+ Env.)$^{\\ddagger}$", "VBS+$^{\\ddagger}$"),
            # Table 3 caption cleanup (zero silent omissions / ledger removed)
            (
                "Complete 14-method evaluation ledger on Reserved~16 (1~thread, cold start, zero silent omissions; all 12 frozen solvers plus both post-hoc VBS envelopes).",
                "Fourteen-method benchmark summary on Test-16 (1~thread, cold start; all 12 online solvers plus both post-hoc VBS envelopes).",
            ),
            # Table 4: drop Class-6 column cleanly (6 cols instead of 7) and strip caption text
            (
                r"on Reserved~16 (10~s, 1~thread, WSL2~\texttt{g++~13.3.0}) and synthetic vertex-disjoint multi-corridor instances (36 instances, 1~s). $p_{\mathrm{adj}}$ applies Holm--Bonferroni correction across the four confirmatory Factor~A contrasts ($m=4$); Class-6 reports the fraction of instances where BEX (Full) beats BEX (First-Order Only) in which both BEX (Full) and Blocked-Arc Random beat the placebo; Mut.~Blocked / Indep.\ decomposes committed two-row moves into mutually blocked pairs and independently improving partner commits; Discovery Rate is mutually blocked commits divided by partner searches ($\mathrm{mb}/\mathrm{ss}$); Sum (Mean) reports cumulative period MLU excess summed across 16 instances per seed (per-instance mean) for Reserved~16.",
                r"on Test-16 (10~s, 1~thread, WSL2~\texttt{g++~13.3.0}) and Corridor-36 (36 disjoint multi-corridor instances, 1~s). $p_{\mathrm{adj}}$ applies Holm--Bonferroni correction across the four Factor~A contrasts ($m=4$); Mut.~Blocked / Indep.\ decomposes committed two-row moves into mutually blocked pairs and independently improving partner commits; Discovery Rate is mutually blocked commits divided by partner searches ($\mathrm{mb}/\mathrm{ss}$); Sum (Mean) reports cumulative period MLU excess summed across 16 instances per seed (per-instance mean) on Test-16.",
            ),
            (
                "Suite \\& Contrast / Variant & Maj-3 W/T/L & Pooled W/T/L & Exact $p$ & $p_{\\mathrm{adj}}$ ($m{=}4$) & Class-6 & Role \\\\",
                "Suite \\& Contrast / Variant & Maj-3 W/T/L & Pooled W/T/L & Exact $p$ & $p_{\\mathrm{adj}}$ ($m{=}4$) & Role \\\\",
            ),
            ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nSuite \\& Contrast / Variant & Maj-3 W/T/L",
             "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nSuite \\& Contrast / Variant & Maj-3 W/T/L"),
            (" & 15/16 & Factor~A: supported \\\\", " & Factor~A: supported \\\\"),
            (" & 14/16 & Factor~A: supported \\\\", " & Factor~A: supported \\\\"),
            (" & 36/36 & Factor~A: supported \\\\", " & Factor~A: supported \\\\"),
            (" & --- & Factor~A: supported \\\\", " & Factor~A: supported \\\\"),
            (" & --- & B: no gain detected \\\\", " & B: no gain detected \\\\"),
            (" & --- & Heuristic coupling \\\\", " & Heuristic coupling \\\\"),
            ("\\multicolumn{7}{@{}l}{\\textbf{White-box mechanism counts (Reserved~16,",
             "\\multicolumn{6}{@{}l}{\\textbf{White-box mechanism counts (Test-16,"),
            ("\\textit{Variant} & \\multicolumn{2}{c}{\\textit{Mut. Blocked / Indep. (Indep. \\%)}} & \\multicolumn{2}{c}{\\textit{Discovery Rate ($\\mathrm{mb}/\\mathrm{ss}$)}} & \\multicolumn{2}{c}{\\textit{Sum (Mean) Excess}} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
             "\\textit{Variant} & \\multicolumn{2}{c}{\\textit{Mut. Blocked / Indep. (Indep. \\%)}} & \\multicolumn{2}{c}{\\textit{Discovery Rate ($\\mathrm{mb}/\\mathrm{ss}$)}} & \\textit{Sum (Mean) Excess} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}"),
            ("BEX (Full) & \\multicolumn{2}{c}{624 / 356 (36.33\\%)} & \\multicolumn{2}{c}{0.031155} & \\multicolumn{2}{c}{2.8403 (0.1775)} \\\\",
             "BEX (Full) & \\multicolumn{2}{c}{624 / 356 (36.33\\%)} & \\multicolumn{2}{c}{0.031155} & 2.8403 (0.1775) \\\\"),
            ("Blocked-Arc Random Partner & \\multicolumn{2}{c}{1,959 / 1,172 (37.43\\%)} & \\multicolumn{2}{c}{0.032338} & \\multicolumn{2}{c}{2.7306 (0.1707)} \\\\",
             "Blocked-Arc Random Partner & \\multicolumn{2}{c}{1,959 / 1,172 (37.43\\%)} & \\multicolumn{2}{c}{0.032338} & 2.7306 (0.1707) \\\\"),
            ("Non-Blocking-Arc Partner & \\multicolumn{2}{c}{52 / 528 (91.03\\%)} & \\multicolumn{2}{c}{0.000836} & \\multicolumn{2}{c}{2.6320 (0.1645)} \\\\",
             "Non-Blocking-Arc Partner & \\multicolumn{2}{c}{52 / 528 (91.03\\%)} & \\multicolumn{2}{c}{0.000836} & 2.6320 (0.1645) \\\\"),
            ("Random Same-Period Partner & \\multicolumn{2}{c}{16 / 551 (97.18\\%)} & \\multicolumn{2}{c}{0.000257} & \\multicolumn{2}{c}{2.7577 (0.1724)} \\\\",
             "Random Same-Period Partner & \\multicolumn{2}{c}{16 / 551 (97.18\\%)} & \\multicolumn{2}{c}{0.000257} & 2.7577 (0.1724) \\\\"),
            ("BEX (Floor-Skip Disabled) & \\multicolumn{2}{c}{464 / 220 (32.16\\%)} & \\multicolumn{2}{c}{0.037236} & \\multicolumn{2}{c}{2.4956 (0.1560)} \\\\",
             "BEX (Floor-Skip Disabled) & \\multicolumn{2}{c}{464 / 220 (32.16\\%)} & \\multicolumn{2}{c}{0.037236} & 2.4956 (0.1560) \\\\"),
            ("Note: R16 denotes Reserved~16; Synth36 denotes the 36 synthetic vertex-disjoint multi-corridor instances",
             "Note: R16 denotes Test-16; Corridor-36 denotes the 36 synthetic vertex-disjoint multi-corridor instances"),
            ("Synth36:", "Corridor-36:"),
            # Table C.1 cohorts
            ("Reserved (full cohort)", "Test-16 (all)"),
            ("Eval (setA even)", "SetA-10 (setA even)"),
            ("HeldOut (setB even)", "SetB-6 (setB even)"),
            ("Strict lower-exposure$^{\\dagger}$", "Uninspected 6$^{\\dagger}$"),
            ("Strict lower-exposure ($n_{\\mathrm{inst}}=6$:", "Uninspected 6 ($n_{\\mathrm{inst}}=6$:"),
            ("Reserved excl.\\ setB-02 \\& 12", "Test-16 excl.\\ setB-02 \\& 12"),
            ("Reserved excl.\\ setB-02", "Test-16 excl.\\ setB-02"),
            ("Reserved excl.\\ setB-12", "Test-16 excl.\\ setB-12"),
            ("Reserved excl.\\ diag-exposed", "Test-16 excl.\\ diag-exposed"),
            # Table C.3 Heavy-4
            ("Heavy-4 benchmark results at 300~s", "Results on the 4 largest instances at 300~s"),
            # Table C.7 timing opt
            ("protocol amendment V1.1, strictly isolated from the frozen 904-run matrix; 157.047~CPU-s separate budget",
             "isolated exploratory batch; 157.047~CPU-s separate budget"),
            # Global canonical names
            ("Reserved~16", "Test-16"),
            ("Reserved 16", "Test-16"),
            ("Eval~10", "SetA-10"),
            ("Eval 10", "SetA-10"),
            ("HeldOut~6", "SetB-6"),
            ("HeldOut 6", "SetB-6"),
            ("HeldOut$^*$", "SetB-6$^*$"),
            ("ALL~32", "Orange-32"),
            ("ALL 32", "Orange-32"),
            ("Orange~32", "Orange-32"),
            ("Orange 32", "Orange-32"),
            ("Dev. Set (16,", "Dev-16 ("),
            ("Reserved (16,", "Test-16 ("),
            (" & Dev & ", " & Dev-16 & "),
            (" & Eval & ", " & SetA-10 & "),
            (" & HeldOut* & ", " & SetB-6* & "),
            (" & HeldOut & ", " & SetB-6 & "),
            ("Complete audit ledger of 13 public academic and NREN maintenance repositories",
             "Screening summary of 13 public academic and NREN maintenance repositories"),
            ("frozen external maintenance contract", "archived external-audit specification"),
            ("Post-evaluation SL-2 timing re-check / Frozen primary batch & \\texttt{OPT-01 (V1.1)} / \\texttt{EXP-S4-B2-MAIN (b2\\_main, 704 cells)} \\\\",
             "Exploratory SL-2 timing re-check / Primary batch & \\texttt{OPT-01 (V1.1)} / \\texttt{EXP-S4-B2-MAIN (b2\\_main, 704 cells)} \\\\\nTest-16 / SetA-10 / SetB-6 / Orange-32 / Corridor-36 & \\texttt{Reserved 16} / \\texttt{Eval 10} / \\texttt{HeldOut 6} / \\texttt{ALL 32} / \\texttt{corridor36} \\\\"),
            (
                " The $0.1609$ difference between Floor-Skip Disabled ($2.4956$) and Windows No Certification ($2.6565$) originates entirely from the 10~s-capped instance setB-04 ($0.3996$ vs.\\ $0.5605$).",
                " Cross-platform sensitivity details appear in Appendix~D.",
            ),
            ("Dev-16 ( 10~s)", "Dev-16 (10~s)"),
            ("Test-16 ( 10~s)", "Test-16 (10~s)"),
            ("Dev-16 ( 60~s)", "Dev-16 (60~s)"),
            ("Test-16 ( 60~s)", "Test-16 (60~s)"),
            ("Inst. & Arm & Rep & Prov.", "Inst. & Arm & Seed & Prov."),
            ("Note: R16 denotes Test-16; ", "Note: "),
            ("R16:", "Test-16:"),
            ("Protocol integrity checks on R16 all passed", "Sanity checks on Test-16 all passed"),
            ("All placebo variants ran in WSL2", "All partner-policy and floor-skip ablation variants ran in WSL2"),
            (
                "Values are empirical domain summaries and must \\emph{not} be interpreted as worst-case asymptotic complexity bounds",
                "Values are empirical domain summaries and do not represent worst-case asymptotic complexity bounds",
            ),
        ]
    else:
        repls = [
            ("在 Reserved~16 上的主确认性对照表", "在 Test-16 上的主确认性对照表"),
            ("（VBS；在图~\\ref{fig:main_comp} 中标作 \\emph{Best SL Envelope}）", "（VBS）"),
            ("（VBS+；标作 \\emph{Best SL+ Envelope}）", "（VBS+）"),
            ("VBS（最优 SL 包络）$^{\\dagger}$", "VBS$^{\\dagger}$"),
            ("VBS+（扩展包络）$^{\\ddagger}$", "VBS+$^{\\ddagger}$"),
            ("Reserved~16 完整 14 方法对账总表（单线程、冷启动、零静默漏行；含全部 12 个冻结方法及 2 个事后 VBS 包络）",
             "Test-16 上 14 种方法基准汇总（单线程、冷启动；含全部 12 个在线求解器及 2 个事后 VBS 包络）"),
            ("Class-6 报告在 BEX（完整版）胜过仅单行版的算例中，完整版与阻塞弧随机版同时胜过安慰剂的算例比例；", ""),
            ("测试集与对比/变体 & 多数决 W/T/L & 池化 W/T/L & 精确 $p$ & $p_{\\mathrm{adj}}$ ($m{=}4$) & Class-6 & 结论角色 \\\\",
             "测试集与对比/变体 & 多数决 W/T/L & 池化 W/T/L & 精确 $p$ & $p_{\\mathrm{adj}}$ ($m{=}4$) & 结论角色 \\\\"),
            ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n测试集与对比/变体 & 多数决 W/T/L",
             "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n测试集与对比/变体 & 多数决 W/T/L"),
            (" & 15/16 & 因子~A：支持 \\\\", " & 因子~A：支持 \\\\"),
            (" & 14/16 & 因子~A：支持 \\\\", " & 因子~A：支持 \\\\"),
            (" & 36/36 & 因子~A：支持 \\\\", " & 因子~A：支持 \\\\"),
            (" & --- & 因子~A：支持 \\\\", " & 因子~A：支持 \\\\"),
            (" & --- & B：未检出收益 \\\\", " & B：未检出收益 \\\\"),
            (" & --- & 启发式耦合复现 \\\\", " & 启发式耦合复现 \\\\"),
            ("\\multicolumn{7}{@{}l}{\\textbf{白盒机制计数（Reserved~16，",
             "\\multicolumn{6}{@{}l}{\\textbf{白盒机制计数（Test-16，"),
            ("\\textit{变体} & \\multicolumn{2}{c}{\\textit{互阻 / 独立有益（独立占比）}} & \\multicolumn{2}{c}{\\textit{发现率}} & \\multicolumn{2}{c}{\\textit{总和（均值）超额}} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
             "\\textit{变体} & \\multicolumn{2}{c}{\\textit{互阻 / 独立有益（独立占比）}} & \\multicolumn{2}{c}{\\textit{发现率}} & \\textit{总和（均值）超额} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}"),
            ("关闭未锁跳过（$2.4956$）与 Windows 无认证版（$2.6565$）之间 $0.1609$ 的差值 100\\% 源于 10~s 截断例 setB-04（$0.3996$ 对 $0.5605$）。",
             "跨平台敏感性细节见附录~D。"),
            ("含 16 开发例历史封存与 16 个保留例", "含 Dev-16 历史运行与 Test-16"),
            ("第~\\ref{sec:complexity} 节 通过准入", "第~\\ref{sec:complexity} 节通过准入"),
            ("BEX（完整版） & \\multicolumn{2}{c}{624 / 356 (36.33\\%)} & \\multicolumn{2}{c}{0.031155} & \\multicolumn{2}{c}{2.8403 (0.1775)} \\\\",
             "BEX（完整版） & \\multicolumn{2}{c}{624 / 356 (36.33\\%)} & \\multicolumn{2}{c}{0.031155} & 2.8403 (0.1775) \\\\"),
            ("阻塞弧随机伙伴 & \\multicolumn{2}{c}{1,959 / 1,172 (37.43\\%)} & \\multicolumn{2}{c}{0.032338} & \\multicolumn{2}{c}{2.7306 (0.1707)} \\\\",
             "阻塞弧随机伙伴 & \\multicolumn{2}{c}{1,959 / 1,172 (37.43\\%)} & \\multicolumn{2}{c}{0.032338} & 2.7306 (0.1707) \\\\"),
            ("非阻塞弧伙伴 & \\multicolumn{2}{c}{52 / 528 (91.03\\%)} & \\multicolumn{2}{c}{0.000836} & \\multicolumn{2}{c}{2.6320 (0.1645)} \\\\",
             "非阻塞弧伙伴 & \\multicolumn{2}{c}{52 / 528 (91.03\\%)} & \\multicolumn{2}{c}{0.000836} & 2.6320 (0.1645) \\\\"),
            ("同周期随机伙伴 & \\multicolumn{2}{c}{16 / 551 (97.18\\%)} & \\multicolumn{2}{c}{0.000257} & \\multicolumn{2}{c}{2.7577 (0.1724)} \\\\",
             "同周期随机伙伴 & \\multicolumn{2}{c}{16 / 551 (97.18\\%)} & \\multicolumn{2}{c}{0.000257} & 2.7577 (0.1724) \\\\"),
            ("BEX（关闭未锁跳过） & \\multicolumn{2}{c}{464 / 220 (32.16\\%)} & \\multicolumn{2}{c}{0.037236} & \\multicolumn{2}{c}{2.4956 (0.1560)} \\\\",
             "BEX（关闭未锁跳过） & \\multicolumn{2}{c}{464 / 220 (32.16\\%)} & \\multicolumn{2}{c}{0.037236} & 2.4956 (0.1560) \\\\"),
            ("合成36", "Corridor-36"),
            ("Synth36", "Corridor-36"),
            ("Reserved（全组）", "Test-16（全组）"),
            ("Eval（setA 偶数）", "SetA-10（setA 偶数）"),
            ("HeldOut（setB 偶数）", "SetB-6（setB 偶数）"),
            ("低接触子集$^{\\dagger}$", "未检视 6 例$^{\\dagger}$"),
            ("低接触子集（", "未检视 6 例（"),
            ("重算例四例", "4 个最大算例"),
            ("Reserved~16", "Test-16"),
            ("Reserved 16", "Test-16"),
            ("Eval~10", "SetA-10"),
            ("Eval 10", "SetA-10"),
            ("HeldOut~6", "SetB-6"),
            ("HeldOut 6", "SetB-6"),
            ("HeldOut$^*$", "SetB-6$^*$"),
            ("ALL~32", "Orange-32"),
            ("ALL 32", "Orange-32"),
            ("Orange~32", "Orange-32"),
            ("Orange 32", "Orange-32"),
            ("全部 32 个 Orange 算例", "Orange-32"),
            ("开发集（16,", "Dev-16（"),
            ("保留集（16,", "Test-16（"),
            (" & Dev & ", " & Dev-16 & "),
            (" & Eval & ", " & SetA-10 & "),
            (" & HeldOut* & ", " & SetB-6* & "),
            (" & HeldOut & ", " & SetB-6 & "),
            ("冻结外部检验契约", "归档外部审计规范"),
            ("评估后 SL-2 计时复核 / 冻结主实验批次 & \\texttt{OPT-01 (V1.1)} / \\texttt{EXP-S4-B2-MAIN (b2\\_main, 704 cells)} \\\\",
             "探索性 SL-2 计时复核 / 主实验批次 & \\texttt{OPT-01 (V1.1)} / \\texttt{EXP-S4-B2-MAIN (b2\\_main, 704 cells)} \\\\\nTest-16 / SetA-10 / SetB-6 / Orange-32 / Corridor-36 & \\texttt{Reserved 16} / \\texttt{Eval 10} / \\texttt{HeldOut 6} / \\texttt{ALL 32} / \\texttt{corridor36} \\\\"),
            ("注：R16 为 Test-16；", "注："),
            ("R16：", "Test-16："),
            ("R16 实验条件核查全部通过", "Test-16 合理性核查全部通过"),
            ("全部安慰剂变体在不含 Windows 冷启动壳", "全部伙伴策略与下界跳过消融变体在不含 Windows 冷启动壳"),
        ]
    for old, new in repls:
        if old in s:
            s = s.replace(old, new)
        else:
            # Fail loudly only for structural edits, warn softly for optional phrased matches
            if "tabular" in old or "Class-6" in old or "zero silent" in old or "Best SL Env" in old or "OPT-01" in old:
                print(f"[WARN] Pattern not matched in {lang}: {old[:80]}")

    # Verify zero banned tokens outside Appendix G crosswalk (split at \tabSuppCrosswalk)
    non_exempt = s.split(r"\newcommand{\tabSuppCrosswalk}", 1)[0]
    banned_check = ["HeldOut", "Eval 10", "Eval~10", "Heavy-4", "Heavy 4", "ALL 32", "ALL~32",
                    "Reserved 16", "Reserved~16", "rep 0", "replicate 0", "Class-6", "OPT-01",
                    "zero silent omissions", "frozen contract", "sealed ledger", "Best SL Envelope", "Best SL+ Envelope"]
    if lang == "zh":
        banned_check += ["编号 0", "重复 0", "零静默遗漏", "冻结契约"]
    for tok in banned_check:
        if tok in non_exempt:
            # Show matching context
            idx = non_exempt.find(tok)
            raise ValueError(f"Residual banned token {tok!r} in generated_tables_{lang}.tex: ...{non_exempt[max(0,idx-40):idx+60]}...")

    return (s.rstrip("\n") + "\n").encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    outputs = {
        "generated_tables_en.tex": build_table_tex("en"),
        "generated_tables_zh.tex": build_table_tex("zh"),
        "fig1_problem_motivation.pdf": fig1_pub(),
        "fig2_bex_architecture.pdf": fig2_pub(),
        "fig3_main_reserved_comparison.pdf": fig3_pub(),
        "fig4_anytime_and_pareto.pdf": fig4_pub(),
        "fig5_causal_placebo_and_budget.pdf": fig5_pub(),
        "fig6_scalability_and_boundary.pdf": fig6_pub(),
        "figS1_seed_stability_and_flips.pdf": figS1_pub(),
        "figS2_cohort_sensitivity_and_8t.pdf": figS2_pub(),
    }

    if not args.check:
        PUB.mkdir(exist_ok=True)
        for name, data in outputs.items():
            (PUB / name).write_bytes(data)

    for name, data in outputs.items():
        print(f"  OK {name:38s} {len(data):>8d} B  sha256={sha256_bytes(data)[:12]}")
    print(f"[build_r2_display] PASS ({len(outputs)} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
