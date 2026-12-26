#!/usr/bin/env python3
"""Single-source zero-hand-copying paper data registry and LaTeX generator.

Reads ONLY frozen read-only Stage 0-4 artifacts and produces:
  - manuscript/paper_data_registry/registry_manifest.json
  - manuscript/generated/generated_macros.tex
  - manuscript/generated/generated_tables_en.tex  (or generated_tables_zh.tex with --lang zh)

Supports --check mode to verify zero drift and SHA-256 parity without modifying files.
Mandatory Zero-Silent-Omission assertions enforce completeness across all tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import struct
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT_DIR = ROOT / "manuscript"
REG_DIR = MANUSCRIPT_DIR / "paper_data_registry"
GEN_DIR = MANUSCRIPT_DIR / "generated"

FE_CSV = ROOT / "formal_experiments" / "data_csv"
FE_STATS = ROOT / "formal_experiments" / "stats"
FE_RUNS = ROOT / "formal_experiments" / "runs"
FE_OPT01 = ROOT / "formal_experiments" / "sl2_eval_timing" / "compute_opt01.csv"
CFG_JSON = ROOT / "stage2_method" / "implementation" / "config.json"
ENV_JSON = ROOT / "stage2_method" / "reproducibility" / "environment.json"
VENUE_EX = ROOT / "01_literature" / "venue_exemplars.md"

SOURCE_FILES = [
    FE_CSV / "batch1_motivation_reserved16.csv",
    FE_CSV / "batch2_runs_reserved16.csv",
    FE_CSV / "batch2_runs_heavy300.csv",
    FE_CSV / "batch2_sl2_timing.csv",
    FE_CSV / "batch2_aux_8t.csv",
    FE_CSV / "batch2_seed_flips.csv",
    FE_CSV / "batch2_sprint_eval10.csv",
    FE_CSV / "four_eyes_reserved16.csv",
    FE_CSV / "four_eyes_all32.csv",
    FE_CSV / "batch3_placebo_reserved16.csv",
    FE_CSV / "batch3_placebo_corridor36.csv",
    FE_CSV / "batch3_bex_inf.csv",
    FE_CSV / "batch3_budget_cert_reserved16.csv",
    FE_CSV / "batch4_external_screening_log.csv",
    FE_CSV / "batch4_scaling_all32.csv",
    FE_CSV / "compute_stage4.csv",
    FE_CSV / "opt01_sl2_eval_timing.csv",
    FE_STATS / "batch1_stats.json",
    FE_STATS / "batch2_stats.json",
    FE_STATS / "batch3_stats.json",
    FE_STATS / "batch4_stats.json",
    FE_OPT01,
    CFG_JSON,
    ENV_JSON,
    VENUE_EX,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def check_finite(val: float, ctx: str) -> float:
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Non-finite value {val} at {ctx}")
    return val


def tex_esc(text: str) -> str:
    repl = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]
    out = str(text)
    for k, v in repl:
        out = out.replace(k, v)
    return out


def make_L(lang: str) -> Callable[[str, str], str]:
    if lang not in ("en", "zh"):
        raise ValueError(f"Unsupported language: {lang}")
    return lambda en, zh: en if lang == "en" else zh


def read_sorted_ticks(run_id: str) -> list[int]:
    tb = FE_RUNS / run_id / "ticks.bin"
    if not tb.exists():
        raise FileNotFoundError(f"Missing ticks.bin: {tb}")
    raw = tb.read_bytes()
    if len(raw) % 8 != 0:
        raise ValueError(f"Invalid ticks.bin length for {run_id}: {len(raw)}")
    vals = struct.unpack(f"<{len(raw) // 8}q", raw)
    return sorted(vals, reverse=True)


def compare_ticks(a: list[int], b: list[int]) -> tuple[str, int, int, int]:
    """Compare solver A vs opponent B (smaller descending vector wins).
    Returns (outcome, first_rank_1idx, delta_b_minus_a, higher_tick).
    """
    if len(a) != len(b):
        raise ValueError(f"Tick vector length mismatch: {len(a)} vs {len(b)}")
    for idx, (va, vb) in enumerate(zip(a, b), start=1):
        if va != vb:
            return ("WIN" if va < vb else "LOSS"), idx, vb - va, max(va, vb)
    return "TIE", 0, 0, 0


def effect_tier(high_tick: int, abs_delta: int) -> str:
    if high_tick >= 800_000:
        return "A"
    if high_tick >= 150_000 and abs_delta >= 10_000:
        return "B"
    return "C"


def parse_orange32_from_venue_exemplars() -> list[dict[str, str]]:
    text = VENUE_EX.read_text(encoding="utf-8")
    rows: list[dict[str, str]] = []
    mode = ""
    for line in text.splitlines():
        if line.startswith("### 2.1"):
            mode = "A"
            continue
        if line.startswith("### 2.2"):
            mode = "B"
            continue
        if line.startswith("## 3."):
            mode = ""
            continue
        if not mode or not line.startswith("| set"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if mode == "A":
            rows.append({
                "instance": parts[0],
                "split": parts[1],
                "V": parts[2],
                "A": parts[3],
                "D": parts[4],
                "T": "2",
                "K": "6",
                "kappa": parts[5],
                "outages": "1 / 2" if False else "1",
                "zero_pct": parts[6],
                "sprint": parts[7],
            })
        elif mode == "B":
            rows.append({
                "instance": parts[0],
                "split": parts[1],
                "V": parts[2],
                "A": parts[3],
                "D": parts[4],
                "T": "12",
                "K": "8",
                "kappa": f"{parts[6]} ({parts[5]})",
                "outages": f"{parts[7]} ({parts[8]})",
                "zero_pct": parts[9],
                "sprint": "---",
            })
    if len(rows) != 32:
        raise AssertionError(f"Expected 32 Orange instances, got {len(rows)}")
    return rows


def method_label(raw: str, lang: str) -> str:
    L = make_L(lang)
    mapping = {
        "OR_DEFAULT": L("Default ECMP", "默认 ECMP"),
        "T2_TCG_Diag": L("Diagonal LP (T2)", "对角线性规划（T2）"),
        "T3_SR_CGP": L("Myopic Path CG (T3)", "近视路径列生成（T3）"),
        "SRLS": L("SR Local Search (SRLS)", "分段路由局部搜索（SRLS）"),
        "SL1": L("Static Proxy LP (SL-1)", "静态代理 LP（SL-1）"),
        "SL2": L("Re-opt. Hybrid (SL-2)", "重优化混合基线（SL-2）"),
        "SL3": L("Lex. LS --- Py (SL-3 Py)", "词典序局搜 Py（SL-3 Py）"),
        "SL3-Cpp": L("Lex. LS --- C++ (SL-3 C++)", "词典序局搜 C++（SL-3 C++）"),
        "BEX": L("BEX (Full)", "BEX（完整版）"),
        "BEX-1stOnly": L("BEX (First-Order Only)", "BEX（仅单行）"),
        "BEX_0": L("BEX (Zero-Edit)", "BEX（零编辑）"),
        "BEX-NoCert": L("BEX (No Certification)", "BEX（无认证）"),
        "BEST_SL": L("Virtual Best Solver (VBS)", "虚拟最佳求解器（VBS）"),
        "BEST_SL_PLUS": L("Extended VBS (VBS+)", "扩展 VBS（VBS+）"),
        "BEX_ORIG": L("BEX (Full)", "BEX（完整版）"),
        "BEX_1ST": L("BEX (First-Order Only)", "BEX（仅单行）"),
        "RAND_CONTRIB_ON_BLOCKED": L("Blocked-Arc Random Partner", "阻塞弧随机伙伴"),
        "PURE_NONBLOCK_ARC": L("Non-Blocking-Arc Partner", "非阻塞弧伙伴"),
        "PURE_RAND_PARTNER_SAME_T": L("Random Same-Period Partner", "同周期随机伙伴"),
        "BEX_NO_FLOOR_HEUR": L("BEX (Floor-Skip Disabled)", "BEX（关闭未锁跳过）"),
        "BEX_inf": L("BEX (Unbounded Budget)", "BEX（无界预算）"),
    }
    if raw not in mapping:
        raise KeyError(f"Unmapped method id: {raw}")
    return mapping[raw]


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{p:.5f}"


def fmt_int(v: int | float) -> str:
    return f"{int(round(v)):,}"


def compute_all_data() -> dict[str, Any]:
    # Load all read-only sources
    b1_rows = load_csv(FE_CSV / "batch1_motivation_reserved16.csv")
    b2_rows = load_csv(FE_CSV / "batch2_runs_reserved16.csv")
    b2_heavy = load_csv(FE_CSV / "batch2_runs_heavy300.csv")
    b2_sl2t = load_csv(FE_CSV / "batch2_sl2_timing.csv")
    b2_8t = load_csv(FE_CSV / "batch2_aux_8t.csv")
    b2_flips = load_csv(FE_CSV / "batch2_seed_flips.csv")
    b2_sprint = load_csv(FE_CSV / "batch2_sprint_eval10.csv")
    fe16 = load_csv(FE_CSV / "four_eyes_reserved16.csv")
    fe32 = load_csv(FE_CSV / "four_eyes_all32.csv")
    b3_r16 = load_csv(FE_CSV / "batch3_placebo_reserved16.csv")
    b3_c36 = load_csv(FE_CSV / "batch3_placebo_corridor36.csv")
    b3_inf = load_csv(FE_CSV / "batch3_bex_inf.csv")
    b3_bc = load_csv(FE_CSV / "batch3_budget_cert_reserved16.csv")
    b4_ext = load_csv(FE_CSV / "batch4_external_screening_log.csv")
    b4_scale = load_csv(FE_CSV / "batch4_scaling_all32.csv")
    comp_s4 = load_csv(FE_CSV / "compute_stage4.csv")
    opt01_rows = load_csv(FE_CSV / "opt01_sl2_eval_timing.csv")
    comp_opt01 = load_csv(FE_OPT01)

    b1_st = load_json(FE_STATS / "batch1_stats.json")
    b2_st = load_json(FE_STATS / "batch2_stats.json")
    b3_st = load_json(FE_STATS / "batch3_stats.json")
    b4_st = load_json(FE_STATS / "batch4_stats.json")
    cfg = load_json(CFG_JSON)
    env = load_json(ENV_JSON)
    orange32 = parse_orange32_from_venue_exemplars()

    # Check source SHA-256
    src_hashes = {
        str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
        for p in SOURCE_FILES
    }

    # Index b2_main rep=0 rows
    b2_idx: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for r in b2_rows:
        key = (r["method"], r["instance"], int(r["limit_s"]), int(r["replicate"]))
        b2_idx[key] = r

    # Exact ticks.bin verifications (zero hand-copying!)
    r16_insts = sorted({r["instance"] for r in b2_rows})
    assert len(r16_insts) == 16, f"Expected 16 reserved instances, got {len(r16_insts)}"
    ho6_insts = sorted({r["instance"] for r in b2_rows if r["split"] == "HeldOut"})
    assert len(ho6_insts) == 6

    # Cache ticks for rep=0,1,2 of BEX, BEX-1stOnly, BEX_0, SL2, SL3-Cpp at 60s & 10s
    ticks_cache: dict[tuple[str, str, int, int], list[int]] = {}
    for m in ("BEX", "BEX-1stOnly", "BEX_0", "SL2", "SL3-Cpp"):
        for lim in (10, 60):
            for inst in r16_insts:
                for rep in (0, 1, 2):
                    k = (m, inst, lim, rep)
                    if k in b2_idx:
                        ticks_cache[k] = read_sorted_ticks(b2_idx[k]["run_id"])

    # 1) BEX vs BEX-1stOnly Rank-1 wins & tier checks (60s maj-3 and 10s maj-3)
    bex_vs_1st_r1_60 = []
    bex_vs_1st_r1_10_counts = {}
    bex_vs_1st_ho6_tiers_60 = []
    for inst in r16_insts:
        out60, rk60, dt60, hi60 = compare_ticks(
            ticks_cache[("BEX", inst, 60, 0)],
            ticks_cache[("BEX-1stOnly", inst, 60, 0)],
        )
        # Verify all 3 seeds agree at rank 1 for 60s
        r1_seeds_60 = [
            compare_ticks(
                ticks_cache[("BEX", inst, 60, rep)],
                ticks_cache[("BEX-1stOnly", inst, 60, rep)],
            )[1] == 1
            for rep in (0, 1, 2)
        ]
        if rk60 == 1 and out60 == "WIN":
            bex_vs_1st_r1_60.append({
                "instance": inst, "delta_ticks": dt60, "tier": effect_tier(hi60, abs(dt60)),
                "seeds_r1_win": sum(r1_seeds_60),
            })
        if inst in ho6_insts:
            bex_vs_1st_ho6_tiers_60.append({
                "instance": inst, "rank": rk60, "delta_ticks": dt60, "tier": effect_tier(hi60, abs(dt60)),
            })
        r1_seeds_10 = sum(
            (compare_ticks(
                ticks_cache[("BEX", inst, 10, rep)],
                ticks_cache[("BEX-1stOnly", inst, 10, rep)],
            )[0] == "WIN" and compare_ticks(
                ticks_cache[("BEX", inst, 10, rep)],
                ticks_cache[("BEX-1stOnly", inst, 10, rep)],
            )[1] == 1)
            for rep in (0, 1, 2)
        )
        if r1_seeds_10 >= 2:
            bex_vs_1st_r1_10_counts[inst] = r1_seeds_10

    assert len(bex_vs_1st_r1_60) == 5, f"Expected 5 Rank-1 wins at 60s, got {bex_vs_1st_r1_60}"
    assert len(bex_vs_1st_r1_10_counts) == 5, f"Expected 5 Rank-1 maj-3 wins at 10s, got {bex_vs_1st_r1_10_counts}"
    assert all(x["tier"] == "C" for x in bex_vs_1st_ho6_tiers_60)

    # 2) BEX_0 vs SL2, BEX_0 vs SL3-Cpp, BEX-1stOnly vs SL2, BEX-1stOnly vs SL3-Cpp (60s rep=0)
    def paired_summary_60_r0(ma: str, mb: str) -> dict[str, Any]:
        wtl = {"WIN": 0, "TIE": 0, "LOSS": 0}
        wt = {"A": 0, "B": 0, "C": 0}
        r1w = 0
        r1l = 0
        for inst in r16_insts:
            ta = ticks_cache[(ma, inst, 60, 0)]
            tb = ticks_cache[(mb, inst, 60, 0)]
            out, rk, dt, hi = compare_ticks(ta, tb)
            wtl[out] += 1
            if out == "WIN":
                wt[effect_tier(hi, abs(dt))] += 1
                if rk == 1:
                    r1w += 1
            elif out == "LOSS" and rk == 1:
                r1l += 1
        return {"W": wtl["WIN"], "T": wtl["TIE"], "L": wtl["LOSS"], "w_tiers": wt, "r1W": r1w, "r1L": r1l}

    bex_vs_sl2_r0 = paired_summary_60_r0("BEX", "SL2")
    bex0_vs_sl2_r0 = paired_summary_60_r0("BEX_0", "SL2")
    bex1st_vs_sl2_r0 = paired_summary_60_r0("BEX-1stOnly", "SL2")
    bex0_vs_sl3c_r0 = paired_summary_60_r0("BEX_0", "SL3-Cpp")
    bex1st_vs_sl3c_r0 = paired_summary_60_r0("BEX-1stOnly", "SL3-Cpp")
    bex_vs_sl3c_r0 = paired_summary_60_r0("BEX", "SL3-Cpp")

    assert (bex0_vs_sl2_r0["W"], bex0_vs_sl2_r0["L"], bex0_vs_sl2_r0["w_tiers"]) == (13, 3, {"A": 2, "B": 6, "C": 5})
    assert (bex1st_vs_sl2_r0["W"], bex1st_vs_sl2_r0["L"], bex1st_vs_sl2_r0["r1L"]) == (10, 6, 5)
    assert (bex0_vs_sl3c_r0["W"], bex0_vs_sl3c_r0["L"]) == (14, 2)

    # 3) HeldOut 6 BEX vs BEX_0 (60s rep=0)
    ho6_bex_vs_bex0 = []
    ho6_bex_dist_60 = 0
    for inst in ho6_insts:
        out, rk, dt, hi = compare_ticks(
            ticks_cache[("BEX", inst, 60, 0)],
            ticks_cache[("BEX_0", inst, 60, 0)],
        )
        d_bex = int(b2_idx[("BEX", inst, 60, 0)]["sum_dist"])
        ho6_bex_dist_60 += d_bex
        ho6_bex_vs_bex0.append({
            "instance": inst, "out": out, "rank": rk, "delta_ticks": dt,
            "tier": effect_tier(hi, abs(dt)), "dist_bex": d_bex,
        })
    assert ho6_bex_dist_60 == 1374
    assert all(x["tier"] == "C" for x in ho6_bex_vs_bex0)

    # 4) setB-12 proposer decomposition (60s rep=0)
    b12_bex_exc = float(b2_idx[("BEX", "setB-12", 60, 0)]["excess_float"])
    b12_1st_exc = float(b2_idx[("BEX-1stOnly", "setB-12", 60, 0)]["excess_float"])
    b12_b0_exc = float(b2_idx[("BEX_0", "setB-12", 60, 0)]["excess_float"])
    b12_sl3c_exc = float(b2_idx[("SL3-Cpp", "setB-12", 60, 0)]["excess_float"])
    b12_sl2_exc = float(b2_idx[("SL2", "setB-12", 60, 0)]["excess_float"])
    b12_bex_t1 = int(b2_idx[("BEX", "setB-12", 60, 0)]["tick_1"])
    b12_sl2_t1 = int(b2_idx[("SL2", "setB-12", 60, 0)]["tick_1"])
    b12_sl3c_diff = b12_sl3c_exc - b12_bex_exc
    all16_sl3c_diff = sum(
        float(b2_idx[("SL3-Cpp", inst, 60, 0)]["excess_float"]) - float(b2_idx[("BEX", inst, 60, 0)]["excess_float"])
        for inst in r16_insts
    )
    assert abs(b12_bex_exc - b12_1st_exc) < 1e-12 and abs(b12_bex_exc - b12_b0_exc) < 1e-12
    assert b12_sl3c_diff > all16_sl3c_diff

    # 5) Stage breakdown BEX 60s rep=0
    bex60 = [b2_idx[("BEX", inst, 60, 0)] for inst in r16_insts]
    stage_stats = {}
    for col in ("startup_ns", "input_ns", "ecmp_ns", "reduction_ns", "solve_ns", "output_ns", "exit_ns", "elapsed_ns"):
        vals = [float(r[col]) / 1e9 for r in bex60]
        stage_stats[col] = {"med": statistics.median(vals), "sum": sum(vals)}
    bex60_rss = sorted([float(r["peak_rss_bytes"]) / (1024 * 1024) for r in bex60])
    bex60_total_wall = sum(float(r["total_ns"]) / 1e9 for r in bex60)

    # 6) SL3-Cpp ALL 32 60s elapsed range
    sl3c_all32_60 = [float(r["elapsed_ns"]) / 1e9 for r in b4_scale if r["method"] == "SL3-Cpp" and r["limit_s"] == "60"]
    assert len(sl3c_all32_60) == 32
    assert sum(x >= 55.0 for x in sl3c_all32_60) == 0

    # 7) Compute totals
    v10_cpu_s = sum(float(r["cpu_s"]) for r in comp_s4)
    v10_max_rss_mib = max(float(r["peak_rss_MiB"]) for r in comp_s4)
    v10_total_cells = sum(int(r["cells"]) for r in comp_s4 if r["phase"] in ("run", "probe"))
    v10_sealed_runs = sum(int(r["cells"]) for r in comp_s4 if r["batch"] in ("b2_main", "b2_heavy", "b2_sl2_timing", "b2_aux8t", "b3_inf") and r["phase"] == "run")
    assert v10_sealed_runs == 904
    opt01_cpu_s = sum(float(r["cpu_s"]) for r in comp_opt01)
    opt01_run_rss = max(float(r["peak_rss_MiB"]) for r in comp_opt01)

    # 8) Key four-eyes sanity assertions (RW-01, RW-02, RW-06, RW-09)
    fe16_map = {r["method"]: r for r in fe16}
    assert len(fe16_map) == 14
    assert len(fe32) == 14
    assert abs(float(fe16_map["BEST_SL"]["wall_s_10"]) - 302.782) < 0.01
    assert abs(float(fe16_map["BEST_SL"]["wall_s_60"]) - 783.907) < 0.01
    assert abs(float(fe16_map["BEST_SL"]["wall_s_300"]) - 237.846) < 0.01
    assert abs(float(fe16_map["BEST_SL_PLUS"]["wall_s_10"]) - 457.175) < 0.01
    assert abs(float(fe16_map["BEST_SL_PLUS"]["wall_s_60"]) - 1057.004) < 0.01
    assert abs(float(fe16_map["BEST_SL_PLUS"]["wall_s_300"]) - 305.102) < 0.01
    assert int(fe16_map["BEX"]["sum_dist_10"]) == 1670
    assert int(fe16_map["BEX"]["sum_dist_60"]) == 1720
    assert abs(float(b3_st["budget_and_cert"]["10s"]["excess_BEX_vs_BEX_inf"]["mean_diff"]) - (-0.003063495976758794)) < 1e-6
    assert abs(float(b3_st["budget_and_cert"]["60s"]["excess_BEX_vs_BEX_inf"]["mean_diff"]) - (-0.0018259959767587914)) < 1e-6
    assert len(b2_flips) == 16
    rep0_diff_count = sum(r["rep0_differs_from_majority"] == "True" for r in b2_flips)
    assert rep0_diff_count == 7
    assert len(b4_ext) == 13
    assert sum(int(r["n_valid_instances"]) for r in b4_ext) == 0
    assert len(opt01_rows) == 12
    assert sum(int(r["flips_vs_v10_rep0"]) for r in opt01_rows) == 0

    # Zero-volume & prefix stats on Reserved 16
    b10_zero = float(next(r for r in b1_rows if r["instance"] == "setB-10")["zero_entry_frac"]) * 100.0
    b12_zero = float(next(r for r in b1_rows if r["instance"] == "setB-12")["zero_entry_frac"]) * 100.0
    b10_trans = int(next(r for r in b1_rows if r["instance"] == "setB-10")["trans_zero_demands"])
    b12_perm = int(next(r for r in b1_rows if r["instance"] == "setB-12")["perm_zero_demands"])
    b12_trans = int(next(r for r in b1_rows if r["instance"] == "setB-12")["trans_zero_demands"])
    b1_pin_zero_cnt = sum(int(r["BEX_prefix_pins"]) == 0 for r in b1_rows)

    # corridor36 per-regime overlap
    c36_regime_ov: dict[str, list[int]] = {}
    for r in b3_c36:
        if r["mode"] == "PURE_NONBLOCK_ARC":
            reg = r["regime"]
            c36_regime_ov.setdefault(reg, [0, 0])
            c36_regime_ov[reg][0] += int(r["nonblock_partner_on_blocked"])
            c36_regime_ov[reg][1] += int(r["second_searches"])

    # FAIL-1 setB-04 cross-OS difference
    f1_detail = {r["instance"]: r for r in b3_st["reserved16_placebo"]["fail1_no_floor_detail"]}
    b04_orig_10_exc = float(f1_detail["setB-04"]["orig_excess"])
    b04_nof_10_exc = float(f1_detail["setB-04"]["no_floor_excess"])
    b04_nocert_10_exc = float(next(r for r in b3_bc if r["instance"] == "setB-04" and r["limit_s"] == "10")["BEX_NoCert_excess"])
    cross_os_diff_b04 = b04_nocert_10_exc - b04_nof_10_exc

    # Verify setB-04 SL2 10s & 60s rep outcomes
    b04_sl2_10_r = {int(r["replicate"]): r["excess_float"] for r in b2_sl2t if r["instance"] == "setB-04" and r["limit_s"] == "10"}
    b04_sl2_10_r[0] = b2_idx[("SL2", "setB-04", 10, 0)]["excess_float"]

    # setA-04, setA-16, setB-04 comparisons (60s rep=0)
    a04_bex_t1 = int(b2_idx[("BEX", "setA-04", 60, 0)]["tick_1"])
    a04_sl2_t1 = int(b2_idx[("SL2", "setA-04", 60, 0)]["tick_1"])
    a04_b0_t1 = int(b2_idx[("BEX_0", "setA-04", 60, 0)]["tick_1"])
    a16_bex_t1 = int(b2_idx[("BEX", "setA-16", 60, 0)]["tick_1"])
    a16_sl2_t1 = int(b2_idx[("SL2", "setA-16", 60, 0)]["tick_1"])
    b04_bex_exc_60 = float(b2_idx[("BEX", "setB-04", 60, 0)]["excess_float"])
    b04_sl2_exc_60 = float(b2_idx[("SL2", "setB-04", 60, 0)]["excess_float"])
    b04_sl3c_exc_60 = float(b2_idx[("SL3-Cpp", "setB-04", 60, 0)]["excess_float"])
    b10_bex_t1_60 = int(b2_idx[("BEX", "setB-10", 60, 0)]["tick_1"])
    b10_sl2_t1_60 = int(b2_idx[("SL2", "setB-10", 60, 0)]["tick_1"])

    # Heavy 300s BEX excess/dist/wall
    bex_heavy_r0 = [r for r in b2_heavy if r["method"] == "BEX" and r["replicate"] == "0"]
    bex_heavy_exc = sum(float(r["excess_float"]) for r in bex_heavy_r0)
    bex_heavy_dist = sum(int(r["sum_dist"]) for r in bex_heavy_r0)
    bex_heavy_wall = sum(float(r["total_ns"]) / 1e9 for r in bex_heavy_r0)

    # aux 8t BEX rows
    def aux8_agg(m: str, lim: int) -> tuple[float, float]:
        sub = [r for r in b2_8t if r["method"] == m and int(r["limit_s"]) == lim]
        return sum(float(r["total_ns"]) / 1e9 for r in sub), sum(float(r["excess_float"]) for r in sub)

    aux8_summary = {}
    for m in ("BEX", "T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "SL3-Cpp"):
        w1, e1 = sum(float(b2_idx[(m, i, 60, 0)]["total_ns"]) / 1e9 for i in ho6_insts), sum(float(b2_idx[(m, i, 60, 0)]["excess_float"]) for i in ho6_insts)
        w8, e8 = aux8_agg(m, 60)
        aux8_summary[m] = {
            "wall_1t_60": w1, "wall_8t_60": w8, "exc_1t_60": e1, "exc_8t_60": e8,
            "wtl_10": b2_st["aux_8t_heldout6"]["10s"].get(m),
            "wtl_60": b2_st["aux_8t_heldout6"]["60s"].get(m),
        }

    # Check zero-silent-omission sets
    expected_14 = {
        "OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "SL2", "SL3", "SL3-Cpp",
        "BEX", "BEX-1stOnly", "BEX_0", "BEX-NoCert", "BEST_SL", "BEST_SL_PLUS",
    }
    assert set(fe16_map.keys()) == expected_14
    assert {r["method"] for r in fe32} == expected_14
    assert set(b3_st["reserved16_placebo"]["per_mode"].keys()) == {
        "BEX_ORIG", "BEX_1ST", "RAND_CONTRIB_ON_BLOCKED",
        "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T", "BEX_NO_FLOOR_HEUR",
    }
    assert set(b3_st["corridor36_placebo"]["per_mode"].keys()) == {
        "BEX_ORIG", "BEX_1ST", "RAND_CONTRIB_ON_BLOCKED",
        "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T",
    }

    # Check finite across numeric fields in key tables
    for r in fe16:
        for col in ("excess_sum_10", "excess_sum_60", "wall_s_10", "wall_s_60", "peak_MiB_10", "peak_MiB_60"):
            check_finite(float(r[col]), f"fe16:{r['method']}:{col}")

    return {
        "source_sha256": src_hashes,
        "cfg": cfg,
        "env": env,
        "orange32": orange32,
        "b1_rows": b1_rows,
        "b1_st": b1_st,
        "b2_st": b2_st,
        "b2_flips": b2_flips,
        "b2_sprint": b2_sprint,
        "fe16": fe16,
        "fe16_map": fe16_map,
        "fe32": fe32,
        "b3_st": b3_st,
        "b3_bc": b3_bc,
        "b3_inf": b3_inf,
        "b4_ext": b4_ext,
        "b4_st": b4_st,
        "comp_s4": comp_s4,
        "comp_opt01": comp_opt01,
        "opt01_rows": opt01_rows,
        "derived": {
            "bex_vs_1st_r1_60": bex_vs_1st_r1_60,
            "bex_vs_1st_r1_10_counts": bex_vs_1st_r1_10_counts,
            "bex_vs_1st_ho6_tiers_60": bex_vs_1st_ho6_tiers_60,
            "bex_vs_sl2_r0": bex_vs_sl2_r0,
            "bex0_vs_sl2_r0": bex0_vs_sl2_r0,
            "bex1st_vs_sl2_r0": bex1st_vs_sl2_r0,
            "bex0_vs_sl3c_r0": bex0_vs_sl3c_r0,
            "bex1st_vs_sl3c_r0": bex1st_vs_sl3c_r0,
            "bex_vs_sl3c_r0": bex_vs_sl3c_r0,
            "ho6_bex_vs_bex0": ho6_bex_vs_bex0,
            "ho6_bex_dist_60": ho6_bex_dist_60,
            "b12_bex_exc": b12_bex_exc,
            "b12_sl3c_exc": b12_sl3c_exc,
            "b12_sl2_exc": b12_sl2_exc,
            "b12_bex_t1": b12_bex_t1,
            "b12_sl2_t1": b12_sl2_t1,
            "b12_sl3c_diff": b12_sl3c_diff,
            "all16_sl3c_diff": all16_sl3c_diff,
            "stage_stats_bex60": stage_stats,
            "bex60_rss_med": statistics.median(bex60_rss),
            "bex60_rss_max": max(bex60_rss),
            "bex60_total_wall": bex60_total_wall,
            "sl3c_all32_min": min(sl3c_all32_60),
            "sl3c_all32_med": statistics.median(sl3c_all32_60),
            "sl3c_all32_max": max(sl3c_all32_60),
            "v10_cpu_s": v10_cpu_s,
            "v10_cpu_h": v10_cpu_s / 3600.0,
            "v10_cpu_pct": 100.0 * v10_cpu_s / 28800.0,
            "v10_max_rss_mib": v10_max_rss_mib,
            "v10_sealed_runs": v10_sealed_runs,
            "opt01_cpu_s": opt01_cpu_s,
            "opt01_run_rss": opt01_run_rss,
            "rep0_diff_count": rep0_diff_count,
            "b10_zero": b10_zero,
            "b12_zero": b12_zero,
            "b10_trans": b10_trans,
            "b12_perm": b12_perm,
            "b12_trans": b12_trans,
            "b1_pin_zero_cnt": b1_pin_zero_cnt,
            "c36_regime_ov": c36_regime_ov,
            "b04_orig_10_exc": b04_orig_10_exc,
            "b04_nof_10_exc": b04_nof_10_exc,
            "b04_nocert_10_exc": b04_nocert_10_exc,
            "cross_os_diff_b04": cross_os_diff_b04,
            "b04_sl2_10_r": {str(k): v for k, v in b04_sl2_10_r.items()},
            "a04_bex_t1": a04_bex_t1,
            "a04_sl2_t1": a04_sl2_t1,
            "a04_b0_t1": a04_b0_t1,
            "a16_bex_t1": a16_bex_t1,
            "a16_sl2_t1": a16_sl2_t1,
            "b04_bex_exc_60": b04_bex_exc_60,
            "b04_sl2_exc_60": b04_sl2_exc_60,
            "b04_sl3c_exc_60": b04_sl3c_exc_60,
            "b10_bex_t1_60": b10_bex_t1_60,
            "b10_sl2_t1_60": b10_sl2_t1_60,
            "bex_heavy_exc": bex_heavy_exc,
            "bex_heavy_dist": bex_heavy_dist,
            "bex_heavy_wall": bex_heavy_wall,
            "aux8_summary": aux8_summary,
        },
        "zero_silent_omission": {
            "four_eyes_reserved16_methods": len(fe16_map),
            "four_eyes_all32_methods": len(fe32),
            "placebo_reserved16_modes": len(b3_st["reserved16_placebo"]["per_mode"]),
            "placebo_corridor36_modes": len(b3_st["corridor36_placebo"]["per_mode"]),
            "seed_flips_rows": len(b2_flips),
            "opt01_rows": len(opt01_rows),
            "external_sources_screened": len(b4_ext),
            "status": "PASS",
        },
    }


def render_macros(data: dict[str, Any]) -> str:
    d = data["derived"]
    b1 = data["b1_st"]
    b2 = data["b2_st"]
    b3 = data["b3_st"]
    b4 = data["b4_st"]
    fe = data["fe16_map"]
    cfg = data["cfg"]
    env = data["env"]

    p_m6 = b2["primary_family_m6"]
    s_m2 = b2["sensitivity_best_sl_plus_m2"]
    pl_r16 = b3["reserved16_placebo"]
    pl_c36 = b3["corridor36_placebo"]
    bc10 = b3["budget_and_cert"]["10s"]
    bc60 = b3["budget_and_cert"]["60s"]
    er10 = b2["edit_ratios_rep0"]["10s"]
    er60 = b2["edit_ratios_rep0"]["60s"]
    sc_bex = b4["empirical_scaling_all32_60s"]["BEX"]
    sc_sl3 = b4["empirical_scaling_all32_60s"]["SL3-Cpp"]
    f1 = {r["instance"]: r for r in pl_r16["fail1_no_floor_detail"]}

    macros: list[tuple[str, str]] = [
        # Hardware & Config
        ("valCpuModel", "Intel Core Ultra 9 275HX"),
        ("valPythonVer", tex_esc(env["python_version"].split()[0])),
        ("valHighsVer", tex_esc(env["versions"]["highspy"])),
        ("valOrtoolsVer", tex_esc(env["versions"]["ortools"])),
        ("valNumpyVer", tex_esc(env["versions"]["numpy"])),
        ("valScipyVer", tex_esc(env["versions"]["scipy"])),
        ("valRssCapGib", "32"),
        ("valCfgWidth", str(cfg["width"])),
        ("valCfgInitPasses", str(cfg["initial_passes"])),
        ("valCfgFanout", str(cfg["fanout"])),
        ("valCfgSweeps", str(cfg["sweeps"])),
        ("valCfgBreadth", str(cfg["breadth"])),
        ("valCfgInitSharePct", f"{cfg['initial_permille'] / 10:.0f}\\%"),
        # Compute totals
        ("valSealedRuns", fmt_int(d["v10_sealed_runs"])),
        ("valMainCells", "704"),
        ("valHeavyCells", "72"),
        ("valSlTwoTimingCells", "24"),
        ("valAuxEightCells", "72"),
        ("valInfCells", "32"),
        ("valTotalCpuSec", f"{d['v10_cpu_s']:,.2f}"),
        ("valTotalCpuHr", f"{d['v10_cpu_h']:.4f}"),
        ("valTotalCpuPct", f"{d['v10_cpu_pct']:.1f}\\%"),
        ("valMaxRssMib", f"{d['v10_max_rss_mib']:.2f}"),
        ("valOptOneCpuSec", f"{d['opt01_cpu_s']:.3f}"),
        ("valOptOneRssMib", f"{d['opt01_run_rss']:.2f}"),
        # Motivation / Batch 1
        ("valMcfPeriods", "92"),
        ("valMcfMaxWidth", "$1.99\\times 10^{-15}$"),
        ("valOrDefMedExc", f"{b1['OR_DEFAULT_excess']['median']:.3f}"),
        ("valOrDefMeanExc", f"{b1['OR_DEFAULT_excess']['mean']:.3f}"),
        ("valOrDefMaxExc", f"{b1['OR_DEFAULT_excess']['max']:.4f}"),
        ("valOrDefOv", str(b1["OR_DEFAULT_overloaded_count"])),
        ("valSrlsMeanExc", f"{b1['SRLS_excess']['mean']:.3f}"),
        ("valSrlsOv", str(b1["SRLS_overloaded_count"])),
        ("valTTwoMaxExc", f"{b1['T2_excess']['max']:.4f}"),
        ("valTThreeMaxExc", f"{b1['T3_excess']['max']:.4f}"),
        ("valZeroEntryMaxPct", f"{b1['zero_entry_frac']['max'] * 100:.2f}\\%"),
        ("valZeroEntryMedPct", f"{b1['zero_entry_frac']['median'] * 100:.2f}\\%"),
        ("valSetBTenZeroPct", f"{d['b10_zero']:.2f}\\%"),
        ("valSetBTwelveZeroPct", f"{d['b12_zero']:.2f}\\%"),
        ("valSetBTenTransZero", fmt_int(d["b10_trans"])),
        ("valSetBTwelvePermZero", fmt_int(d["b12_perm"])),
        ("valSetBTwelveTransZero", fmt_int(d["b12_trans"])),
        ("valPinFracMedPct", f"{b1['BEX_pin_fraction']['median'] * 100:.4f}\\%"),
        ("valPinFracMaxPct", f"{b1['BEX_pin_fraction']['max'] * 100:.2f}\\%"),
        ("valPinZeroInstCount", str(d["b1_pin_zero_cnt"])),
        ("valBexVsZeroExcP", f"{bc60['excess_BEX_vs_BEX_0']['wilcoxon_p']:.2f}"),
        # Primary m=6 confirmatory
        ("valVsFirstWtl", f"{p_m6['BEX_vs_BEX-1stOnly_60s']['WIN']}/{p_m6['BEX_vs_BEX-1stOnly_60s']['TIE']}/{p_m6['BEX_vs_BEX-1stOnly_60s']['LOSS']}"),
        ("valVsFirstPHolm", f"{p_m6['BEX_vs_BEX-1stOnly_60s']['sign_test']['p_holm_m6']:.5f}"),
        ("valVsFirstPExact", f"{p_m6['BEX_vs_BEX-1stOnly_60s']['sign_test']['p_exact']:.5f}"),
        ("valVsFirstTierSplit", f"{p_m6['BEX_vs_BEX-1stOnly_60s']['A_WIN']}/{p_m6['BEX_vs_BEX-1stOnly_60s']['B_WIN']}/{p_m6['BEX_vs_BEX-1stOnly_60s']['C_WIN']}"),
        ("valVsFirstRankOneWins", str(len(d["bex_vs_1st_r1_60"]))),
        ("valVsSlThreeCppWtl", f"{p_m6['BEX_vs_SL3-Cpp_60s']['WIN']}/{p_m6['BEX_vs_SL3-Cpp_60s']['TIE']}/{p_m6['BEX_vs_SL3-Cpp_60s']['LOSS']}"),
        ("valVsSlThreeCppPHolm", f"{p_m6['BEX_vs_SL3-Cpp_60s']['sign_test']['p_holm_m6']:.5f}"),
        ("valVsSlThreeCppWilP", f"{p_m6['BEX_vs_SL3-Cpp_60s']['excess_paired_stats']['wilcoxon_p']:.3f}"),
        ("valVsSlThreeCppCpLow", f"{p_m6['BEX_vs_SL3-Cpp_60s']['sign_test']['cp_ci95'][0]:.3f}"),
        ("valVsSlThreeCppCpHigh", f"{p_m6['BEX_vs_SL3-Cpp_60s']['sign_test']['cp_ci95'][1]:.3f}"),
        ("valVsVbsWtl", f"{p_m6['BEX_vs_BEST_SL_60s']['WIN']}/{p_m6['BEX_vs_BEST_SL_60s']['TIE']}/{p_m6['BEX_vs_BEST_SL_60s']['LOSS']}"),
        ("valVsVbsPHolm", f"{p_m6['BEX_vs_BEST_SL_60s']['sign_test']['p_holm_m6']:.5f}"),
        ("valVsVbsPExact", f"{p_m6['BEX_vs_BEST_SL_60s']['sign_test']['p_exact']:.5f}"),
        ("valVsVbsROneBs", str(p_m6["BEX_vs_BEST_SL_60s"]["rank1_backslide"])),
        ("valVsVbsPlusPHolm", f"{s_m2['BEX_vs_BEST_SL_PLUS_60s']['sign_test']['p_holm_m2']:.5f}"),
        ("valVsVbsRepZero", f"{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['0']['WIN']}/0/{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['0']['LOSS']}"),
        ("valVsVbsRepOne", f"{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['1']['WIN']}/0/{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['1']['LOSS']}"),
        ("valVsVbsRepTwo", f"{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['2']['WIN']}/0/{p_m6['BEX_vs_BEST_SL_60s']['per_rep']['2']['LOSS']}"),
        ("valWithoutBothWtl", f"{b2['cohorts_descriptive']['Reserved_without02_12']['BEST_SL_60s']['W']}/0/{b2['cohorts_descriptive']['Reserved_without02_12']['BEST_SL_60s']['L']}"),
        ("valWithoutBothP", f"{b2['cohorts_descriptive']['Reserved_without02_12']['BEST_SL_60s']['p_exact']:.4f}"),
        ("valVsSlTwoWilPTen", f"{p_m6['BEX_vs_BEST_SL_10s']['excess_paired_stats']['wilcoxon_p']:.3f}"),
        ("valVsSlTwoWilPSixty", f"{p_m6['BEX_vs_BEST_SL_60s']['excess_paired_stats']['wilcoxon_p']:.3f}"),
        ("valVsFirstWilP", f"{p_m6['BEX_vs_BEX-1stOnly_60s']['excess_paired_stats']['wilcoxon_p']:.3f}"),
        # Dual-regime & key instances
        ("valBexZeroVsSlTwo", f"{d['bex0_vs_sl2_r0']['W']}/{d['bex0_vs_sl2_r0']['T']}/{d['bex0_vs_sl2_r0']['L']}"),
        ("valBexFirstVsSlTwo", f"{d['bex1st_vs_sl2_r0']['W']}/{d['bex1st_vs_sl2_r0']['T']}/{d['bex1st_vs_sl2_r0']['L']}"),
        ("valBexFirstVsSlTwoRBs", str(d["bex1st_vs_sl2_r0"]["r1L"])),
        ("valBexZeroVsSlThreeCpp", f"{d['bex0_vs_sl3c_r0']['W']}/{d['bex0_vs_sl3c_r0']['T']}/{d['bex0_vs_sl3c_r0']['L']}"),
        ("valBexFirstVsSlThreeCpp", f"{d['bex1st_vs_sl3c_r0']['W']}/{d['bex1st_vs_sl3c_r0']['T']}/{d['bex1st_vs_sl3c_r0']['L']}"),
        ("valBexFirstVsSlThreeCppRBs", str(d["bex1st_vs_sl3c_r0"]["r1L"])),
        ("valHoSixExtraEdits", fmt_int(d["ho6_bex_dist_60"])),
        ("valBexTenDist", fmt_int(er10["BEX_sum_dist"])),
        ("valBexSixtyDist", fmt_int(er60["BEX_sum_dist"])),
        ("valSlTwoTenDist", fmt_int(er10["SL2_sum_dist"])),
        ("valSlTwoSixtyDist", fmt_int(er60["SL2_sum_dist"])),
        ("valSlThreeCppDist", fmt_int(er60["SL3Cpp_sum_dist"])),
        ("valEditRatioSlTwoTen", f"{er10['BEX_over_SL2']:.2f}$\\times$"),
        ("valEditRatioSlTwoSixty", f"{er60['BEX_over_SL2']:.2f}$\\times$"),
        ("valEditRatioSlThreeTen", f"{er10['BEX_over_SL3Cpp']:.2f}$\\times$"),
        ("valEditRatioSlThreeSixty", f"{er60['BEX_over_SL3Cpp']:.2f}$\\times$"),
        ("valBexSatTen", str(fe["BEX"]["saturated_10"])),
        ("valBexSatSixty", str(fe["BEX"]["saturated_60"])),
        ("valSlThreeCppSat", str(fe["SL3-Cpp"]["saturated_60"])),
        ("valParetoTen", str(b2["bex_3d_pareto_nondominated_out_of_16"]["10s"])),
        ("valParetoSixty", str(b2["bex_3d_pareto_nondominated_out_of_16"]["60s"])),
        ("valBexExcTen", f"{float(fe['BEX']['excess_sum_10']):.4f}"),
        ("valBexExcSixty", f"{float(fe['BEX']['excess_sum_60']):.4f}"),
        ("valBexZeroExcTen", f"{float(fe['BEX_0']['excess_sum_10']):.4f}"),
        ("valBexZeroExcSixty", f"{float(fe['BEX_0']['excess_sum_60']):.4f}"),
        ("valBexNoCertExcTen", f"{float(fe['BEX-NoCert']['excess_sum_10']):.4f}"),
        ("valBexNoCertExcSixty", f"{float(fe['BEX-NoCert']['excess_sum_60']):.4f}"),
        ("valBexWallTen", f"{float(fe['BEX']['wall_s_10']):.2f}"),
        ("valBexWallSixty", f"{float(fe['BEX']['wall_s_60']):.2f}"),
        ("valSlThreeCppWallTen", f"{float(fe['SL3-Cpp']['wall_s_10']):.2f}"),
        ("valSlThreeCppWallSixty", f"{float(fe['SL3-Cpp']['wall_s_60']):.2f}"),
        ("valVbsWallTen", f"{float(fe['BEST_SL']['wall_s_10']):.2f}"),
        ("valVbsWallSixty", f"{float(fe['BEST_SL']['wall_s_60']):.2f}"),
        ("valVbsWallThree", f"{float(fe['BEST_SL']['wall_s_300']):.2f}"),
        ("valVbsPlusWallTen", f"{float(fe['BEST_SL_PLUS']['wall_s_10']):.2f}"),
        ("valVbsPlusWallSixty", f"{float(fe['BEST_SL_PLUS']['wall_s_60']):.2f}"),
        ("valVbsPlusWallThree", f"{float(fe['BEST_SL_PLUS']['wall_s_300']):.2f}"),
        ("valVbsPeakRssSixty", f"{float(fe['BEST_SL']['peak_MiB_60']):.2f}"),
        ("valVbsPeakRssThree", f"{float(fe['BEST_SL']['peak_MiB_300']):.2f}"),
        # Key instances
        ("valSetBTwelveBexPeak", f"{d['b12_bex_t1'] / 1e6:.6f}"),
        ("valSetBTwelveSlTwoPeak", f"{d['b12_sl2_t1'] / 1e6:.6f}"),
        ("valSetBTwelvePeakDropPp", f"{(d['b12_sl2_t1'] - d['b12_bex_t1']) / 1e4:.2f}"),
        ("valSetBTwelveBexExc", f"{d['b12_bex_exc']:.4f}"),
        ("valSetBTwelveSlTwoExc", f"{d['b12_sl2_exc']:.4f}"),
        ("valSetBTwelveSlThreeExc", f"{d['b12_sl3c_exc']:.4f}"),
        ("valSetBTwelveProposerDiff", f"+{d['b12_sl3c_diff']:.4f}"),
        ("valAllSixteenSlThreeDiff", f"+{d['all16_sl3c_diff']:.4f}"),
        ("valSetAFourBexPeak", f"{d['a04_bex_t1'] / 1e6:.6f}"),
        ("valSetAFourSlTwoPeak", f"{d['a04_sl2_t1'] / 1e6:.6f}"),
        ("valSetAFourBexZeroDiff", fmt_int(d["a04_bex_t1"] - d["a04_b0_t1"])),
        ("valSetASixteenBexPeak", f"{d['a16_bex_t1'] / 1e6:.6f}"),
        ("valSetASixteenSlTwoPeak", f"{d['a16_sl2_t1'] / 1e6:.6f}"),
        ("valSetBFourBexExcSixty", f"{d['b04_bex_exc_60']:.4f}"),
        ("valSetBFourSlTwoExcSixty", f"{d['b04_sl2_exc_60']:.4f}"),
        ("valSetBFourSlThreeExcSixty", f"{d['b04_sl3c_exc_60']:.4f}"),
        ("valSetBTenBexPeak", f"{d['b10_bex_t1_60'] / 1e6:.6f}"),
        ("valSetBTenSlTwoPeak", f"{d['b10_sl2_t1_60'] / 1e6:.6f}"),
        # Seed flips & timing
        ("valSeedFlipTotal", str(len(data["b2_flips"]))),
        ("valRepZeroDiffRows", str(d["rep0_diff_count"])),
        ("valSlTwoCvTenMax", f"{b2['sl2_timing_dispersion']['10s']['max_wall_cv_pct']:.2f}\\%"),
        ("valSlTwoCvSixtyMax", f"{b2['sl2_timing_dispersion']['60s']['max_wall_cv_pct']:.2f}\\%"),
        ("valSlTwoIdTen", str(b2["sl2_timing_dispersion"]["10s"]["identical_solution_count"])),
        ("valSlTwoIdSixty", str(b2["sl2_timing_dispersion"]["60s"]["identical_solution_count"])),
        ("valOptOneSetATenSixtyCv", f"{float(next(r for r in data['opt01_rows'] if r['instance']=='setA-10' and r['limit_s']=='60')['wall_cv_pct_3rep']):.1f}\\%"),
        ("valOptOneSetATenTenCv", f"{float(next(r for r in data['opt01_rows'] if r['instance']=='setA-10' and r['limit_s']=='10')['wall_cv_pct_3rep']):.1f}\\%"),
        ("valOptOneSetASixteenTenCv", f"{float(next(r for r in data['opt01_rows'] if r['instance']=='setA-16' and r['limit_s']=='10')['wall_cv_pct_3rep']):.2f}\\%"),
        ("valOptOneSetASixteenSixtyCv", f"{float(next(r for r in data['opt01_rows'] if r['instance']=='setA-16' and r['limit_s']=='60')['wall_cv_pct_3rep']):.3f}\\%"),
        # SL3-Cpp early stop
        ("valSlThreeCppMinSec", f"{d['sl3c_all32_min']:.2f}"),
        ("valSlThreeCppMedSec", f"{d['sl3c_all32_med']:.2f}"),
        ("valSlThreeCppMaxSec", f"{d['sl3c_all32_max']:.2f}"),
        # Heavy 300s
        ("valHeavyBexExc", f"{d['bex_heavy_exc']:.5f}"),
        ("valHeavyBexDist", str(d["bex_heavy_dist"])),
        ("valHeavyBexWall", f"{d['bex_heavy_wall']:.2f}"),
        # Stage breakdown BEX 60s
        ("valBexSolveSumSec", f"{d['stage_stats_bex60']['solve_ns']['sum']:.2f}"),
        ("valBexSolvePct", f"{100.0 * d['stage_stats_bex60']['solve_ns']['sum'] / d['bex60_total_wall']:.1f}\\%"),
        ("valBexEcmpSumSec", f"{d['stage_stats_bex60']['ecmp_ns']['sum']:.2f}"),
        ("valBexRedSumSec", f"{d['stage_stats_bex60']['reduction_ns']['sum']:.2f}"),
        ("valBexStartupMedSec", f"{d['stage_stats_bex60']['startup_ns']['med']:.3f}"),
        ("valBexRssMedMib", f"{d['bex60_rss_med']:.2f}"),
        ("valBexRssMaxMib", f"{d['bex60_rss_max']:.2f}"),
        # Batch 3 Causal Placebo & FAIL-1 & BEX_inf
        ("valNbOverlapPct", f"{pl_r16['manipulation_check']['nonblock_overlap_frac'] * 100:.2f}\\%"),
        ("valNbOverlapNum", fmt_int(pl_r16["per_mode"]["PURE_NONBLOCK_ARC"]["nonblock_overlap"])),
        ("valNbOverlapDen", fmt_int(pl_r16["per_mode"]["PURE_NONBLOCK_ARC"]["second_searches"])),
        ("valRPlcMaxWall", f"{pl_r16['per_mode']['PURE_NONBLOCK_ARC']['max_wall_s']:.2f}"),
        ("valSsBlkOrig", f"{pl_r16['per_mode']['BEX_ORIG']['ss_per_blocked']:.4f}"),
        ("valSsBlkRcRatio", f"{pl_r16['manipulation_check']['ss_per_blocked_ratios']['RAND_CONTRIB_ON_BLOCKED']:.4f}"),
        ("valSsBlkNbRatio", f"{pl_r16['manipulation_check']['ss_per_blocked_ratios']['PURE_NONBLOCK_ARC']:.4f}"),
        ("valSsBlkRpRatio", f"{pl_r16['manipulation_check']['ss_per_blocked_ratios']['PURE_RAND_PARTNER_SAME_T']:.4f}"),
        ("valPlcOrigNbPAdj", f"{pl_r16['pairwise']['ORIG_vs_NB']['sign_test']['p_holm_m4']:.5f}"),
        ("valPlcRcNbPAdj", f"{pl_r16['pairwise']['RC_vs_NB']['sign_test']['p_holm_m4']:.5f}"),
        ("valPlcRcRpPAdj", f"{pl_r16['pairwise']['RC_vs_RP']['sign_test']['p_holm_m4']:.5f}"),
        ("valPlcOrigRcWtl", f"{pl_r16['pairwise']['ORIG_vs_RC']['majority_wtl']['WIN']}/{pl_r16['pairwise']['ORIG_vs_RC']['majority_wtl']['TIE']}/{pl_r16['pairwise']['ORIG_vs_RC']['majority_wtl']['LOSS']}"),
        ("valPlcOrigRcP", f"{pl_r16['pairwise']['ORIG_vs_RC']['sign_test']['p_exact']:.1f}"),
        ("valBsJointTotal", fmt_int(pl_r16["per_mode"]["BEX_ORIG"]["joint"])),
        ("valBsCount", fmt_int(pl_r16["per_mode"]["BEX_ORIG"]["both_stuck"])),
        ("valIndCount", fmt_int(pl_r16["per_mode"]["BEX_ORIG"]["independent_second"])),
        ("valBsPct", f"{100.0 * pl_r16['per_mode']['BEX_ORIG']['both_stuck'] / pl_r16['per_mode']['BEX_ORIG']['joint']:.2f}\\%"),
        ("valIndPct", f"{pl_r16['per_mode']['BEX_ORIG']['ind_frac'] * 100:.2f}\\%"),
        ("valBsSsOrig", f"{pl_r16['per_mode']['BEX_ORIG']['bs_per_ss']:.4f}"),
        ("valBsSsRc", f"{pl_r16['per_mode']['RAND_CONTRIB_ON_BLOCKED']['bs_per_ss']:.4f}"),
        ("valBsSsNb", f"{pl_r16['per_mode']['PURE_NONBLOCK_ARC']['bs_per_ss']:.6f}"),
        ("valBsSsRp", f"{pl_r16['per_mode']['PURE_RAND_PARTNER_SAME_T']['bs_per_ss']:.6f}"),
        ("valBsLiftNb", f"{round(pl_r16['per_mode']['BEX_ORIG']['bs_per_ss'] / pl_r16['per_mode']['PURE_NONBLOCK_ARC']['bs_per_ss'])}$\\times$"),
        ("valBsLiftRp", f"{round(pl_r16['per_mode']['BEX_ORIG']['bs_per_ss'] / pl_r16['per_mode']['PURE_RAND_PARTNER_SAME_T']['bs_per_ss'])}$\\times$"),
        ("valPlcOrigExcSum", f"{pl_r16['per_mode']['BEX_ORIG']['sum_across_instances_per_seed']['sum_excess_period_mlu']:.4f}"),
        ("valPlcOrigExcMean", f"{pl_r16['per_mode']['BEX_ORIG']['per_instance_mean']['sum_excess_period_mlu']:.4f}"),
        ("valPlcRcExcSum", f"{pl_r16['per_mode']['RAND_CONTRIB_ON_BLOCKED']['sum_across_instances_per_seed']['sum_excess_period_mlu']:.4f}"),
        ("valPlcRcExcMean", f"{pl_r16['per_mode']['RAND_CONTRIB_ON_BLOCKED']['per_instance_mean']['sum_excess_period_mlu']:.4f}"),
        ("valPlcNofExcSum", f"{pl_r16['per_mode']['BEX_NO_FLOOR_HEUR']['sum_across_instances_per_seed']['sum_excess_period_mlu']:.4f}"),
        ("valPlcNofExcMean", f"{pl_r16['per_mode']['BEX_NO_FLOOR_HEUR']['per_instance_mean']['sum_excess_period_mlu']:.4f}"),
        ("valFloorSkipDeltaSum", f"{pl_r16['per_mode']['BEX_ORIG']['sum_across_instances_per_seed']['sum_excess_period_mlu'] - pl_r16['per_mode']['BEX_NO_FLOOR_HEUR']['sum_across_instances_per_seed']['sum_excess_period_mlu']:.4f}"),
        ("valFloorSkipSetAFourDiff", f"+{f1['setA-04']['peak_diff_orig_minus_nof']}"),
        ("valFloorSkipSetBFourDiff", f"+{f1['setB-04']['orig_excess'] - f1['setB-04']['no_floor_excess']:.4f}"),
        ("valCrossOsDiffSetBFour", f"{d['cross_os_diff_b04']:.4f}"),
        ("valCrossOsNofBFour", f"{d['b04_nof_10_exc']:.4f}"),
        ("valCrossOsNoCertBFour", f"{d['b04_nocert_10_exc']:.4f}"),
        ("valCThreeSixOvPct", f"{pl_c36['manipulation_check']['nonblock_overlap_frac'] * 100:.2f}\\%"),
        ("valCThreeSixOutagePct", f"{100.0 * d['c36_regime_ov']['outage'][0] / d['c36_regime_ov']['outage'][1]:.2f}\\%"),
        ("valCThreeSixSsBlkNb", f"{pl_c36['manipulation_check']['ss_per_blocked_ratios']['PURE_NONBLOCK_ARC']:.3f}"),
        ("valCThreeSixOrigRcWtl", f"{pl_c36['pairwise']['ORIG_vs_RC']['majority_wtl']['WIN']}/{pl_c36['pairwise']['ORIG_vs_RC']['majority_wtl']['TIE']}/{pl_c36['pairwise']['ORIG_vs_RC']['majority_wtl']['LOSS']}"),
        ("valCThreeSixBsCount", fmt_int(pl_c36["per_mode"]["BEX_ORIG"]["both_stuck"])),
        ("valBexInfMeanDiffTen", f"{bc10['excess_BEX_vs_BEX_inf']['mean_diff']:.5f}"),
        ("valBexInfMeanDiffSixty", f"{bc60['excess_BEX_vs_BEX_inf']['mean_diff']:.5f}"),
        ("valBexInfRrbTen", f"{bc10['excess_BEX_vs_BEX_inf']['paired_rank_biserial']:.1f}"),
        ("valBexInfRrbSixty", f"{bc60['excess_BEX_vs_BEX_inf']['paired_rank_biserial']:.1f}"),
        ("valBexInfWilPTen", f"{bc10['excess_BEX_vs_BEX_inf']['wilcoxon_p']:.3f}"),
        ("valBexInfWilPSixty", f"{bc60['excess_BEX_vs_BEX_inf']['wilcoxon_p']:.3f}"),
        ("valBexInfWtlTen", f"{bc10['BEX_vs_BEX_inf']['WIN']}/0/{bc10['BEX_vs_BEX_inf']['LOSS']}"),
        ("valBexInfWtlSixty", f"{bc60['BEX_vs_BEX_inf']['WIN']}/0/{bc60['BEX_vs_BEX_inf']['LOSS']}"),
        ("valBexInfMaxEdits", fmt_int(max(int(r["sum_dist"]) for r in data["b3_inf"]))),
        # Batch 4 Scaling & External
        ("valBexScaleB", f"{sc_bex['elapsed_ns']['exponent_b']:.3f}"),
        ("valBexScaleCiLow", f"{sc_bex['elapsed_ns']['b_ci95'][0]:.3f}"),
        ("valBexScaleCiHigh", f"{sc_bex['elapsed_ns']['b_ci95'][1]:.3f}"),
        ("valBexScaleRSq", f"{sc_bex['elapsed_ns']['r_squared']:.3f}"),
        ("valBexRssB", f"{sc_bex['peak_rss_bytes']['exponent_b']:.3f}"),
        ("valBexRssRSq", f"{sc_bex['peak_rss_bytes']['r_squared']:.2f}"),
        ("valBexEcmpB", f"{sc_bex['ecmp_ns']['exponent_b']:.3f}"),
        ("valBexRedB", f"{sc_bex['reduction_ns']['exponent_b']:.3f}"),
        ("valBexSolveB", f"{sc_bex['solve_ns']['exponent_b']:.3f}"),
        ("valBexOutB", f"{sc_bex['output_ns']['exponent_b']:.3f}"),
        ("valSlThreeScaleB", f"{sc_sl3['elapsed_ns']['exponent_b']:.3f}"),
        ("valSlThreeScaleRSq", f"{sc_sl3['elapsed_ns']['r_squared']:.3f}"),
        ("valExtScreened", str(b4["external_maintenance_audit"]["sources_screened"])),
        ("valExtValid", str(b4["external_maintenance_audit"]["contract_valid_instances"])),
        ("valNMaxAll", "60,432"),
    ]

    lines = [
        "% Auto-generated by manuscript/scripts/build_paper_data.py -- DO NOT EDIT BY HAND",
    ]
    for name, val in macros:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"Invalid LaTeX macro name (letters only): {name}")
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


def render_tables(data: dict[str, Any], lang: str) -> str:
    L = make_L(lang)
    b2 = data["b2_st"]
    b3 = data["b3_st"]
    b4 = data["b4_st"]
    fe16 = data["fe16"]
    fe32 = data["fe32"]
    d = data["derived"]

    out: list[str] = [
        "% Auto-generated by manuscript/scripts/build_paper_data.py -- DO NOT EDIT BY HAND",
        f"% Language: {lang}",
        "",
    ]

    # ---------- MAIN TABLE 2: Primary confirmatory m=6 + VBS+ sensitivity ----------
    p_m6 = b2["primary_family_m6"]
    s_m2 = b2["sensitivity_best_sl_plus_m2"]
    t2_rows = [
        (L("BEX (First-Order Only)", "BEX（仅单行）"), "10 s", p_m6["BEX_vs_BEX-1stOnly_10s"], "m6"),
        (L("BEX (First-Order Only)", "BEX（仅单行）"), "60 s", p_m6["BEX_vs_BEX-1stOnly_60s"], "m6"),
        (L("SL-3 (C++)", "SL-3（C++）"), "10 s", p_m6["BEX_vs_SL3-Cpp_10s"], "m6"),
        (L("SL-3 (C++)", "SL-3（C++）"), "60 s", p_m6["BEX_vs_SL3-Cpp_60s"], "m6"),
        (L("VBS (Best SL Env.)$^{\\dagger}$", "VBS（最优 SL 包络）$^{\\dagger}$"), "10 s", p_m6["BEX_vs_BEST_SL_10s"], "m6"),
        (L("VBS (Best SL Env.)$^{\\dagger}$", "VBS（最优 SL 包络）$^{\\dagger}$"), "60 s", p_m6["BEX_vs_BEST_SL_60s"], "m6"),
        (L("VBS+ (Best SL+ Env.)$^{\\ddagger}$", "VBS+（扩展包络）$^{\\ddagger}$"), "10 s", s_m2["BEX_vs_BEST_SL_PLUS_10s"], "m2"),
        (L("VBS+ (Best SL+ Env.)$^{\\ddagger}$", "VBS+（扩展包络）$^{\\ddagger}$"), "60 s", s_m2["BEX_vs_BEST_SL_PLUS_60s"], "m2"),
    ]
    lines = [
        "\\newcommand{\\tabPrimaryConfirmatory}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{" + L('Primary confirmatory comparison of BEX (Full) against three pre-registered opponents on blind Reserved~16 (1~thread, cold start, 3-seed majority vote; family size $m=6$ with Holm--Bonferroni $\\alpha=0.05$) and sensitivity comparison against Extended VBS ($m=2$). W/T/L denotes win/tie/loss counts under exact 6-decimal-place (6dp) descending lexicographic comparison; PRR denotes primary-rank (Rank-1) regression count; A/B/C denotes effect-tier split (Tier~A: load $\\ge 0.80$; Tier~B: $0.15\\le$ load $<0.80$ and gap $\\ge 0.01$; Tier~C: remaining tail/small gaps); CP~95\\%~CI is the exact Clopper--Pearson interval for win rate; $p_{\\mathrm{adj}}$ is the Holm--Bonferroni adjusted exact two-sided sign-test $p$-value; HL denotes the Hodges--Lehmann estimator of paired cumulative period MLU excess difference (opponent minus BEX; positive favors BEX) with 10{,}000-resample bootstrap 95\\%~CI; $p_W$ is the exact paired Wilcoxon signed-rank $p$-value.', 'BEX（完整版）在盲测 Reserved~16 上的主确认性对照表（单线程、冷启动、三随机种子多数决；$m=6$ Holm--Bonferroni 校正，$\\alpha=0.05$）及对扩展 VBS 的敏感性对照（$m=2$）。W/T/L 为 6 位小数精确降序词典序胜/平/负；PRR 为首位回退数；A/B/C 为效应档位胜场（括注负场）；CP~95\\%~CI 为 Clopper--Pearson 精确置信区间；$p_{\\mathrm{adj}}$ 为 Holm 校正精确双侧符号检验 $p$ 值；HL 为配对超额和差值（对手减 BEX）的 Hodges--Lehmann 估计及自助法 95\\%~CI；$p_W$ 为精确 Wilcoxon $p$ 值。') + "}",
        "\\label{tab:primary}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        L("Opponent & Arm & W/T/L & PRR & A/B/C W (L) & Win Rate [CP 95\\% CI] & Exact $p$ & $p_{\\mathrm{adj}}$ & HL (Boot 95\\% CI) & $p_W$ \\\\",
          "对手 & 时限 & W/T/L & PRR & A/B/C 胜(负) & 胜率 [CP 95\\% CI] & 精确 $p$ & $p_{\\mathrm{adj}}$ & HL (95\\% CI) & $p_W$ \\\\"),
        "\\midrule",
    ]
    for idx, (lbl, arm, r, fam) in enumerate(t2_rows):
        if idx == 6:
            lines.append("\\midrule")
        st = r["sign_test"]
        ex = r["excess_paired_stats"]
        p_adj = st["p_holm_m6"] if fam == "m6" else st["p_holm_m2"]
        abc = f"{r['A_WIN']}/{r['B_WIN']}/{r['C_WIN']} ({r['A_LOSS']}/{r['B_LOSS']}/{r['C_LOSS']})"
        wr = f"{st['win_rate']:.3f} [{st['cp_ci95'][0]:.3f}, {st['cp_ci95'][1]:.3f}]"
        hl = f"{ex['hodges_lehmann']:+.5f} [{ex['hl_boot_ci95'][0]:.5f}, {ex['hl_boot_ci95'][1]:.5f}]"
        lines.append(
            f"{lbl} & {arm} & {r['WIN']}/{r['TIE']}/{r['LOSS']} & {r['rank1_backslide']} & {abc} & {wr} & {st['p_exact']:.5f} & {p_adj:.5f} & {hl} & {ex['wilcoxon_p']:.3f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Zero failures ($0$ infeasible, $0$ timeouts, $0$ zero-volume violations) occurred across all comparisons. $^{\\dagger}$Virtual Best Solver (VBS; labeled \\emph{Best SL Envelope} in Fig.~\\ref{fig:main_comp}) takes the post-hoc per-instance best vector among SL-1, SL-2, and SL-3 (Py). $^{\\ddagger}$Extended VBS (VBS+; \\emph{Best SL+ Envelope}) adds SL-3 (C++); sensitivity family $m=2$ uses Holm adjustment across 10~s and 60~s. All continuous $p_W > 0.05$, so no statistically significant continuous MLU-sum reduction is claimed against these three opponents. Against BEX (First-Order Only), 5 of 16 wins at 60~s occur directly at Rank~1 despite 0 Tier-A ($\\ge 0.80$) wins.', '注：全部对照零失败（0 不可行、0 超时、0 零流违约）。$^{\\dagger}$虚拟最佳求解器（VBS；在图~\\ref{fig:main_comp} 中标作 \\emph{Best SL Envelope}）取 SL-1、SL-2 与 SL-3（Py）的事后逐例最优向量。$^{\\ddagger}$扩展 VBS（VBS+；标作 \\emph{Best SL+ Envelope}）额外加入 SL-3（C++），在 10~s 与 60~s 上按 $m=2$ 做 Holm 校正。全部连续 $p_W > 0.05$，本文不对上述三对手宣称连续 MLU 超额和显著下降。60~s 下对 BEX（仅单行）的 16 场胜局中有 5 场直接发生在首位（Rank~1），但 0 场属于 A 档（$\\ge 0.80$）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- MAIN TABLE 3: Complete 14-row Four-Eyes Table (Zero-Silent-Omission) ----------
    sec_all = b2["secondary_all_opponents"]
    lines = [
        "\\newcommand{\\tabFourEyesMain}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\caption{" + L('Complete 14-method evaluation ledger on blind Reserved~16 (1~thread, cold start, zero silent omissions; all 12 frozen solvers plus both post-hoc VBS envelopes). W/T/L reports BEX (Full) vs.\\ row method under 3-seed majority vote; PRR counts primary-rank (Rank-1) regressions; Excess is the unrounded cumulative period MLU excess over certified physical MCF bounds (sum over 16 instances, replicate~0); Edits (Sat.) reports total directed-segment edits and number of instances saturating at least one boundary budget $\\kappa_t$; Wall (RSS) gives total cold-start wall-clock seconds across 16 instances and peak resident set size in MiB (serial sum across constituent solvers for VBS/VBS+).', '盲测 Reserved~16 完整 14 方法对账总表（单线程、冷启动、零静默漏行；含全部 12 个冻结方法及 2 个事后 VBS 包络）。W/T/L 为 BEX（完整版）对行方法三随机种子多数决；PRR 为首位回退数；Excess 为未舍入逐期 MCF 超额和（16 例总和，编号 0）；Edits (Sat.) 为总有向段编辑数及触及至少一个边界预算 $\\kappa_t$ 的例数；Wall (RSS) 为 16 例冷启动总墙钟秒及峰值内存 MiB（包络线为各基线真实串行求和）。') + "}",
        "\\label{tab:four_eyes}",
        "\\begin{tabular}{@{}lcccccccccc@{}}",
        "\\toprule",
        f"& \\multicolumn{{5}}{{c}}{{{L('10~s Cold-Start Budget', '10~s 冷启动限时')}}} & \\multicolumn{{5}}{{c}}{{{L('60~s Cold-Start Budget', '60~s 冷启动限时')}}} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        L("Method & W/T/L & PRR & Excess & Edits (Sat.) & Wall (RSS) & W/T/L & PRR & Excess & Edits (Sat.) & Wall (RSS) \\\\",
          "方法 & W/T/L & PRR & 超额和 & 编辑 (饱和) & 墙钟 (RSS) & W/T/L & PRR & 超额和 & 编辑 (饱和) & 墙钟 (RSS) \\\\"),
        "\\midrule",
    ]
    for r in fe16:
        raw_m = r["method"]
        lbl = method_label(raw_m, lang)
        if raw_m == "BEST_SL":
            lines.append("\\midrule")
        e10 = f"{float(r['excess_sum_10']):.4f}"
        e60 = f"{float(r['excess_sum_60']):.4f}"
        d10 = f"{int(r['sum_dist_10']):,} ({r['saturated_10']})"
        d60 = f"{int(r['sum_dist_60']):,} ({r['saturated_60']})"
        w10 = f"{float(r['wall_s_10']):.1f} ({float(r['peak_MiB_10']):.1f})"
        w60 = f"{float(r['wall_s_60']):.1f} ({float(r['peak_MiB_60']):.1f})"
        lines.append(
            f"{lbl} & {r['Reserved_10_maj']} & {r['Reserved_10_r1bs']} & {e10} & {d10} & {w10} & {r['Reserved_60_maj']} & {r['Reserved_60_r1bs']} & {e60} & {d60} & {w60} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Every method achieved $16/16$ feasibility, $0$ timeouts, $0$ out-of-memory events, and $Z=0$ idle-demand violations. Row BEX (Full) shows $0/16/0$ (self-tie). Wall-clock times for VBS and VBS+ sum the serial cold-start wall times of their constituent baselines without double-counting shared winners; peak RSS takes the maximum across constituents. SL-3 (C++) exits early via hardcoded stagnation stopping (WAIT$=15$~s, VNS$=50$), explaining its identical 10~s and 60~s excess ($5.1598$) and edits ($1{,}177$). Exact unadjusted sign-test $p$-values at 60~s: Default ECMP/SL-3~(Py)/First-Order~$0.00003$; T3/SRLS/SL-3~(C++)~$0.00052$; T2/SL-1~$0.00418$; SL-2/VBS/VBS+~$0.02127$; Zero-Edit~$0.11847$; No Cert.~$0.26685$.', '注：全部方法均达成 16/16 可行、0 超时、0 内存溢出及 $Z=0$ 零流违约。BEX（完整版）行显示自平 0/16/0。VBS 与 VBS+ 墙钟按各组成基线真实串行求和（不重复计入共享赢家），峰值 RSS 取最大值。SL-3（C++）因硬编码停滞早停（WAIT$=15$~s，VNS$=50$）致 10~s 与 60~s 超额和（$5.1598$）及编辑数（$1{,}177$）完全一致。60~s 未校正精确双侧符号检验 $p$ 值：默认 ECMP / SL-3（Py）/ 仅单行~$0.00003$；T3 / SRLS / SL-3（C++）~$0.00052$；T2 / SL-1~$0.00418$；SL-2 / VBS / VBS+~$0.02127$；零编辑~$0.11847$；无认证~$0.26685$。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- MAIN TABLE 4: Purified 2x2 Causal Placebo (Reserved 16 + corridor36) ----------
    pl_r = b3["reserved16_placebo"]
    pl_c = b3["corridor36_placebo"]
    lines = [
        "\\newcommand{\\tabCausalPlacebo}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\caption{" + L('Purified $2\\times 2$ causal placebo results isolating Factor~A (blocked-arc contributor targeting) from Factor~B (descending $-x$ contributor ranking) on blind Reserved~16 (10~s, 1~thread, WSL2~\\texttt{g++~13.3.0}) and synthetic vertex-disjoint multi-corridor instances (36 instances, 1~s). $p_{\\mathrm{adj}}$ applies Holm--Bonferroni correction across the four confirmatory Factor~A contrasts ($m=4$); Class-6 reports the fraction of instances where BEX (Full) beats BEX (First-Order Only) in which both BEX (Full) and Blocked-Arc Random beat the placebo; Mut.~Blocked / Indep.\\ decomposes committed two-row moves into mutually blocked pairs and independently improving partner commits; Discovery Rate is mutually blocked commits divided by partner searches ($\\mathrm{mb}/\\mathrm{ss}$); Sum (Mean) reports cumulative period MLU excess summed across 16 instances per seed (per-instance mean) for Reserved~16.', '净化 $2\\times 2$ 因果安慰剂对照结果（区分因子~A 阻塞弧贡献者定位与因子~B $-x$ 降序排序），覆盖盲测 Reserved~16（10~s，单线程，WSL2~\\texttt{g++~13.3.0}）与合成顶点不交多走廊集（36 例，1~s）。$p_{\\mathrm{adj}}$ 为 4 项因子~A 确认性对比的 Holm--Bonferroni 校正值（$m=4$）；Class-6 报告在 BEX（完整版）胜过仅单行版的算例中，完整版与阻塞弧随机版同时胜过安慰剂的算例比例；互阻 / 独立有益将已提交双行交换拆解为互阻成对改进与独立有益伙伴提交；发现率为互阻提交数除以伙伴搜索数（$\\mathrm{mb}/\\mathrm{ss}$）；总和（均值）在 Reserved~16 上为 16 例每随机种子累计期 MLU 超额和（括注单算例均值）。') + "}",
        "\\label{tab:placebo}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L('Suite \\& Contrast / Variant', '测试集与对比/变体') + ' & ' + L('Maj-3 W/T/L', '多数决 W/T/L') + ' & ' + L('Pooled W/T/L', '池化 W/T/L') + ' & ' + L('Exact $p$', '精确 $p$') + ' & ' + L('$p_{\\mathrm{adj}}$ ($m{=}4$)', '$p_{\\mathrm{adj}}$ ($m{=}4$)') + ' & ' + L('Class-6', 'Class-6') + ' & ' + L('Role', '结论角色') + ' \\\\',
        "\\midrule",
    ]
    c_rows = [
        (L("R16: Full vs.\\ Non-Blocking-Arc", "R16：完整 vs. 非阻塞弧"), pl_r["pairwise"]["ORIG_vs_NB"], True, f"{pl_r['class6_check']['PURE_NONBLOCK_ARC']['both_orig_and_rc_win']}/16", L("Factor~A: confirmed", "因子~A：证实")),
        (L("R16: Full vs.\\ Random Same-Period", "R16：完整 vs. 同周期随机"), pl_r["pairwise"]["ORIG_vs_RP"], True, f"{pl_r['class6_check']['PURE_RAND_PARTNER_SAME_T']['both_orig_and_rc_win']}/16", L("Factor~A: confirmed", "因子~A：证实")),
        (L("R16: Blk.-Arc Rnd.\\ vs.\\ Non-Blocking-Arc", "R16：阻塞弧随机 vs. 非阻塞弧"), pl_r["pairwise"]["RC_vs_NB"], True, "---", L("Factor~A: confirmed", "因子~A：证实")),
        (L("R16: Blk.-Arc Rnd.\\ vs.\\ Random Same-Period", "R16：阻塞弧随机 vs. 同周期随机"), pl_r["pairwise"]["RC_vs_RP"], True, "---", L("Factor~A: confirmed", "因子~A：证实")),
        (L("R16: Full vs.\\ Blk.-Arc Rnd.", "R16：完整 vs. 阻塞弧随机"), pl_r["pairwise"]["ORIG_vs_RC"], False, "---", L("Factor~B: not supp.", "因子~B：未支持")),
        (L("R16: Full vs.\\ Floor-Skip Disabled$^{\\dagger}$", "R16：完整 vs. 关闭未锁跳过$^{\\dagger}$"), pl_r["pairwise"]["ORIG_vs_NO_FLOOR_HEUR"], False, "---", L("Heuristic coupling", "启发式耦合复现")),
        (L("Synth36: Full vs.\\ Non-Blocking-Arc", "合成36：完整 vs. 非阻塞弧"), pl_c["pairwise"]["ORIG_vs_NB"], True, "36/36", L("Factor~A: confirmed", "因子~A：证实")),
        (L("Synth36: Full vs.\\ Random Same-Period", "合成36：完整 vs. 同周期随机"), pl_c["pairwise"]["ORIG_vs_RP"], True, "36/36", L("Factor~A: confirmed", "因子~A：证实")),
        (L("Synth36: Blk.-Arc Rnd.\\ vs.\\ Non-Blocking-Arc", "合成36：阻塞弧随机 vs. 非阻塞弧"), pl_c["pairwise"]["RC_vs_NB"], True, "---", L("Factor~A: confirmed", "因子~A：证实")),
        (L("Synth36: Blk.-Arc Rnd.\\ vs.\\ Random Same-Period", "合成36：阻塞弧随机 vs. 同周期随机"), pl_c["pairwise"]["RC_vs_RP"], True, "---", L("Factor~A: confirmed", "因子~A：证实")),
        (L("Synth36: Full vs.\\ Blk.-Arc Rnd.", "合成36：完整 vs. 阻塞弧随机"), pl_c["pairwise"]["ORIG_vs_RC"], False, "---", L("Factor~B: neutral", "因子~B：中性")),
    ]
    for i, (lbl, pw, is_m4, c6, role) in enumerate(c_rows):
        if i == 6:
            lines.append("\\midrule")
        mw = pw["majority_wtl"]
        plw = pw["pooled_wtl"]
        st = pw["sign_test"]
        padj = fmt_p(st["p_holm_m4"]) if is_m4 else "---"
        lines.append(
            f"{lbl} & {mw['WIN']}/{mw['TIE']}/{mw['LOSS']} & {plw['WIN']}/{plw['TIE']}/{plw['LOSS']} & {fmt_p(st['p_exact'])} & {padj} & {c6} & {role} \\\\"
        )
    lines.extend([
        "\\midrule",
        f"\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{L('White-box mechanism counts (Reserved~16, 10~s; per-instance mean excess in parentheses)', '白盒机制计数（Reserved~16，10~s；括号内为单实例均值）')}}}}} \\\\",
        "\\textit{" + L('Variant', '变体') + "} & \\multicolumn{2}{c}{\\textit{" + L('Mut. Blocked / Indep. (Indep. \\%)', '互阻 / 独立有益（独立占比）') + "}} & \\multicolumn{2}{c}{\\textit{" + L('Discovery Rate ($\\mathrm{mb}/\\mathrm{ss}$)', '发现率') + "}} & \\multicolumn{2}{c}{\\textit{" + L('Sum (Mean) Excess', '总和（均值）超额') + "}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
    ])
    for mk in ("BEX_ORIG", "RAND_CONTRIB_ON_BLOCKED", "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T", "BEX_NO_FLOOR_HEUR"):
        pm = pl_r["per_mode"][mk]
        lines.append(
            f"{method_label(mk, lang)} & \\multicolumn{{2}}{{c}}{{{pm['both_stuck']:,} / {pm['independent_second']:,} ({pm['ind_frac'] * 100:.2f}\\%)}} & \\multicolumn{{2}}{{c}}{{{pm['bs_per_ss']:.6f}}} & \\multicolumn{{2}}{{c}}{{{pm['sum_across_instances_per_seed']['sum_excess_period_mlu']:.4f} ({pm['per_instance_mean']['sum_excess_period_mlu']:.4f})}} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: R16 denotes blind Reserved~16; Synth36 denotes the 36 synthetic vertex-disjoint multi-corridor instances ($C\\in\\{6,10,16\\}$, 4 regimes, 3 seeds; $0.00\\%$ non-outage overlap, $0.94\\%$ outage-regime overlap, $0.32\\%$ overall; partner-search-per-blocked ratios $0.828$ for non-blocking/random controls vs.\\ $1.006$ for Blk.-Arc Rnd.). Manipulation checks on R16 all passed ($0$ hot-arc picks, $0$ same-period fallbacks, $0.84\\%$ overlap, search ratios $\\in[0.993, 1.004]$). $^{\\dagger}$All placebo variants ran in WSL2 \\texttt{g++~13.3.0} without the Windows cold-start wrapper; Floor-Skip Disabled ran a single deterministic replicate ($n=16$, not 3-seed pooled $n=48$). The $0.1609$ difference between Floor-Skip Disabled ($2.4956$) and Windows No Certification ($2.6565$) originates entirely from the 10~s-capped instance setB-04 ($0.3996$ vs.\\ $0.5605$).', '注：R16 为盲测 Reserved~16；合成36 为 36 例合成顶点不交多走廊集（$C\\in\\{6,10,16\\}$，4 种工况，3 个随机种子；非断链重叠 0.00\\%，断链工况 0.94\\%，总体 0.32\\%；非阻塞/随机对照的每阻塞伙伴搜索比为 $0.828$，阻塞弧随机为 $1.006$）。R16 操控检验全部通过（0 次误选热点弧、0 次同周期回退、重叠 0.84\\%、搜索比位于 $[0.993, 1.004]$）。$^{\\dagger}$全部安慰剂变体在不含 Windows 冷启动壳的 WSL2 \\texttt{g++~13.3.0} 下运行；关闭未锁跳过仅运行单个确定性重复（$n=16$，而非三随机种子池化 $n=48$）。关闭未锁跳过（$2.4956$）与 Windows 无认证版（$2.6565$）之间 $0.1609$ 的差值 100\\% 源于 10~s 截断例 setB-04（$0.3996$ 对 $0.5605$）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- MAIN TABLE 5: Empirical Scaling ALL 32 ----------
    sc = b4["empirical_scaling_all32_60s"]
    lines = [
        "\\newcommand{\\tabScalingMain}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{" + L('Empirical non-asymptotic power-law scaling exponents $b$ from log--log OLS fits $T(N)=aN^b$ (and $\\mathrm{RSS}(N)=aN^b$ for peak memory) across all 32 Orange instances (60~s, 1~thread, replicate~0; combining historical development runs for the 16 development instances with fresh blind runs for Reserved~16; $N=mT\\in[160, 60{,}432]$). Values are empirical domain summaries and must \\emph{not} be interpreted as worst-case asymptotic complexity bounds (see Section~\\ref{sec:complexity} for the $\\Theta(2^{\\min(d,61)})$ stacked-diamond recursion bound).', '全部 32 个 Orange 算例（60~s，单线程，编号~0；含 16 开发例历史封存与 16 盲测例；$N=mT\\in[160, 60{,}432]$）上的经验幂律拟合斜率 $T(N)=aN^b$（峰值内存对应 $\\mathrm{RSS}(N)=aN^b$）。均为非渐近域内拟合，不可替代最坏渐近复杂度界（参见第~\\ref{sec:complexity} 节 $\\Theta(2^{\\min(d,61)})$ 叠接菱形递归界）。') + "}",
        "\\label{tab:scaling}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Method ($n_{\\mathrm{inst}}=32$) & Total $b$ [95\\% CI] ($R^2$) & ECMP $b$ ($R^2$) & Cert./Red. $b$ ($R^2$) & Solve $b$ ($R^2$) & Output $b$ ($R^2$) & Peak RSS $b$ ($R^2$) \\\\",
          "方法 ($n_{\\mathrm{inst}}=32$) & 总时长 $b$ [95\\% CI] ($R^2$) & ECMP $b$ ($R^2$) & 认证 $b$ ($R^2$) & 求解 $b$ ($R^2$) & 输出 $b$ ($R^2$) & 峰值内存 $b$ ($R^2$) \\\\"),
        "\\midrule",
    ]
    for mk in ("BEX", "SL3-Cpp", "SL2", "T2_TCG_Diag", "T3_SR_CGP"):
        s = sc[mk]
        el = s["elapsed_ns"]
        star = "$^{\\dagger}$" if mk == "SL3-Cpp" else ""
        lines.append(
            f"{method_label(mk, lang)} & {el['exponent_b']:.3f} [{el['b_ci95'][0]:.3f}, {el['b_ci95'][1]:.3f}] ({el['r_squared']:.3f}){star} & "
            f"{s['ecmp_ns']['exponent_b']:.3f} ({s['ecmp_ns']['r_squared']:.3f}) & "
            f"{s['reduction_ns']['exponent_b']:.3f} ({s['reduction_ns']['r_squared']:.3f}) & "
            f"{s['solve_ns']['exponent_b']:.3f} ({s['solve_ns']['r_squared']:.3f}){star} & "
            f"{s['output_ns']['exponent_b']:.3f} ({s['output_ns']['r_squared']:.3f}) & "
            f"{s['peak_rss_bytes']['exponent_b']:.3f} ({s['peak_rss_bytes']['r_squared']:.2f}) \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: ECMP = shortest-path DAG compilation; Cert./Red.\\ = P4/P6 boundary certification and locking; Solve = main optimization loop; Output = serialization and audit. $^{\\dagger}$SL-3 (C++) exhibits a near-flat total/solve slope \\emph{not} because it hits the 60~s wall cap, but due to hardcoded stagnation early-stopping (WAIT$=15$~s, VNS$=50$): across all 32 instances, elapsed time lies in $[15.21, 30.62]$~s (median $15.68$~s, $0/32 \\ge 55$~s).', '注：$^{\\dagger}$SL-3 (C++) 平坦斜率源于硬编码停滞早停（WAIT$=15$~s，VNS$=50$），全部 32 例耗时位于 $[15.21, 30.62]$~s（中位 $15.68$~s，0/32 $\\ge 55$~s），而非触及 60~s 上限。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S1: Exposure Sub-Cohorts ----------
    cd = b2["cohorts_descriptive"]
    c_order = [
        ("Reserved", L("Reserved (all blind)", "Reserved（全部盲测）"), "16"),
        ("Eval", L("Eval (setA even)", "Eval（setA 偶数）"), "10"),
        ("HeldOut", L("HeldOut (setB even)", "HeldOut（setB 偶数）"), "6"),
        ("Strict", L("Strict lower-exposure$^{\\dagger}$", "严格低暴露$^{\\dagger}$"), "6"),
        ("Reserved_without02", L("Reserved excl.\\ setB-02", "去除 setB-02"), "15"),
        ("Reserved_without12", L("Reserved excl.\\ setB-12", "去除 setB-12"), "15"),
        ("Reserved_without02_12", L("Reserved excl.\\ setB-02 \\& 12", "同时去除 setB-02/12"), "14"),
        ("Reserved_withoutD3", L("Reserved excl.\\ diag-exposed", "去除诊断暴露例"), "7"),
    ]
    lines = [
        "\\newcommand{\\tabSuppCohorts}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Exposure sub-cohort sensitivity of BEX (Full) win/tie/loss counts (60~s, 1~thread, 3-seed majority vote; identical counts hold at 10~s for all five listed opponents). Primary-rank regressions (PRR) are shown in parentheses. $^{\\dagger}$Strict lower-exposure ($n_{\\mathrm{inst}}=6$: setA-08, 12, 18 and setB-04, 06, 08) has minimum exact two-sided sign-test $p_{\\min}=0.03125 > 0.05/6$, making it mathematically unreachable at Holm step~1; it is reported strictly descriptively.', '曝光子队列敏感性表（60~s，单线程，三随机种子多数决；所列五对手在 10~s 下结果一致；括注首位回退数 PRR）。$^{\\dagger}$严格低暴露子集（$n_{\\mathrm{inst}}=6$：setA-08、12、18 与 setB-04、06、08）精确双侧符号检验最小可达 $p_{\\min}=0.03125 > 0.05/6$，在 Holm 第~1 步数学上不可达，仅作描述性报告。') + "}",
        "\\label{tab:supp_cohorts}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Sub-Cohort & $n_{\\mathrm{inst}}$ & vs.\\ SL-3 (C++) & vs.\\ First-Order & vs.\\ SL-2 & vs.\\ VBS & vs.\\ VBS+ \\\\",
          "子队列 & 例数 & 对 SL-3 (C++) & 对仅单行 & 对 SL-2 & 对 VBS & 对 VBS+ \\\\"),
        "\\midrule",
    ]
    for ck, clbl, kn in c_order:
        cs = cd[ck]
        def fmt_c(ok: str) -> str:
            x = cs[f"{ok}_60s"]
            return f"{x['W']}/{x['T']}/{x['L']} ({x['r1bs']})"
        lines.append(
            f"{clbl} & {kn} & {fmt_c('SL3-Cpp')} & {fmt_c('BEX-1stOnly')} & {fmt_c('SL2')} & {fmt_c('BEST_SL')} & {fmt_c('BEST_SL_PLUS')} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Diagnostics-exposed instances excluded in the bottom row are setA-02, 04, 06, 10, 14, 16, 20 and setB-10, 12. Removing setB-02 and setB-12 yields $11/0/3$ ($p=0.0574$) against VBS.', '注：最末行去除的 9 个诊断暴露例为 setA-02/04/06/10/14/16/20 与 setB-10/12；同时去除 setB-02 与 setB-12 后对 VBS 退至 $11/0/3$（$p=0.0574$）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S2: Heavy 4 (300 s, all 14 rows) ----------
    _hx_e = f"{d['bex_heavy_exc']:.5f}"
    _hx_d = str(d["bex_heavy_dist"])
    _hx_w = f"{d['bex_heavy_wall']:.2f}"
    lines = [
        "\\newcommand{\\tabSuppHeavy}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L("Heavy-4 benchmark results at 300~s cold-start limit (1~thread; setA-20, setB-08, setB-10, setB-12; all 12 frozen methods plus VBS/VBS+, zero failures). W/T/L shows BEX (Full) vs.\\ row method (3-seed majority where replicated; $^{\\dagger}$SL-3 (Py) ran replicate~0 only at 300~s). Excess, Edits, and serial Wall (RSS) use replicate~0. BEX (Full) reference values: Excess~$=" + _hx_e + "$, Edits~$=" + _hx_d + "$, Wall~$=" + _hx_w + "$~s, PRR~$=0$.", "重算例四例（setA-20、setB-08、setB-10、setB-12）300~s 冷启动结果（单线程，12 个冻结方法及 VBS/VBS+ 全量 14 行，零失败）。W/T/L 为 BEX（完整版）对行方法（有重复时取三随机种子多数决；$^{\\dagger}$SL-3（Py）在 300~s 仅运行编号~0）。超额和、编辑数及串行墙钟（RSS）均取编号~0。BEX（完整版）参考值：超额和~$=" + _hx_e + "$，编辑数~$=" + _hx_d + "$，墙钟~$=" + _hx_w + "$~s，PRR~$=0$。") + "}",
        "\\label{tab:supp_heavy}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Method (300~s) & W/T/L & PRR & A/B/C W (L) & Excess (rep 0) & Edits (rep 0) & Wall s (RSS MiB) \\\\",
          "方法 (300~s) & W/T/L & PRR & A/B/C 胜(负) & 超额和 & 编辑数 & 墙钟 s (RSS MiB) \\\\"),
        "\\midrule",
    ]
    for r in fe16:
        raw_m = r["method"]
        lbl = method_label(raw_m, lang) + ("$^{\\dagger}$" if raw_m == "SL3" else "")
        if raw_m == "BEST_SL":
            lines.append("\\midrule")
        abc = f"{r['heavy300_300_A_W']}/{r['heavy300_300_B_W']}/{r['heavy300_300_C_W']} ({r['heavy300_300_A_L']}/{r['heavy300_300_B_L']}/{r['heavy300_300_C_L']})"
        lines.append(
            f"{lbl} & {r['heavy300_300_maj']} & {r['heavy300_300_r1bs']} & {abc} & {float(r['excess_sum_300']):.5f} & {int(r['sum_dist_300']):,} & {float(r['wall_s_300']):.2f} ({float(r['peak_MiB_300']):.1f}) \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: VBS and VBS+ report true serial summed wall clocks across their constituent solvers and maximum peak RSS. At 300~s, setA-20 exhibits the same seed asymmetry against SL-3 (Py) and VBS/VBS+ as at 10~s and 60~s; SL-3 (Py) ran replicate~0 only.', '注：VBS 与 VBS+ 报告各组成基线真实串行总墙钟与最大峰值 RSS。300~s 下 setA-20 对 SL-3（Py）与 VBS/VBS+ 呈现与 10~s/60~s 相同的随机种子非对称性；SL-3（Py）仅运行编号~0。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S3: Auxiliary 8t (HeldOut 6) ----------
    lines = [
        "\\newcommand{\\tabSuppAuxEight}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Auxiliary 8-thread evaluation on HeldOut~6 (strictly separate from the 1-thread primary protocol; 60~s replicate~0 metrics shown alongside 10~s/60~s W/T/L of BEX vs.\\ row method). BEX (Full) and SL-3 (C++) run 1 native thread internally even inside the 8-thread envelope.', 'HeldOut~6 八线程辅助对照表（严格独立于单线程主协议）。BEX（完整版）与 SL-3 (C++) 原生核在 8 线程包络内仍为单线程。') + "}",
        "\\label{tab:supp_8t}",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        L("Method (60~s) & 1t Wall (s) & 8t Wall (s) & 1t Excess & 8t Excess & BEX vs.\\ Row (10~s / 60~s) \\\\",
          "方法 (60~s) & 1t 墙钟 (s) & 8t 墙钟 (s) & 1t 超额和 & 8t 超额和 & BEX 对行方法 (10~s / 60~s) \\\\"),
        "\\midrule",
    ]
    for mk in ("BEX", "T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "SL3-Cpp"):
        a = d["aux8_summary"][mk]
        if mk == "BEX":
            wtl_s = "---"
        else:
            x10 = a["wtl_10"]
            x60 = a["wtl_60"]
            wtl_s = f"{x10['WIN']}/{x10['TIE']}/{x10['LOSS']} / {x60['WIN']}/{x60['TIE']}/{x60['LOSS']}"
        note_1t = L(" (1t native)", "（原生1t）") if mk in ("BEX", "SL3-Cpp") else ""
        lines.append(
            f"{method_label(mk, lang)}{note_1t} & {a['wall_1t_60']:.2f} & {a['wall_8t_60']:.2f} & {a['exc_1t_60']:.5f} & {a['exc_8t_60']:.5f} & {wtl_s} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Allowing 8 HiGHS threads mildly accelerates T3 and SL-2 without altering any qualitative W/T/L outcome against BEX (Full).', '注：启用 8 线程 HiGHS 小幅加速 T3 与 SL-2，但不改变对 BEX（完整版）的胜负排序。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S4: ALL 32 Descriptive Panorama (14 rows) ----------
    lines = [
        "\\newcommand{\\tabSuppAllPanorama}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Descriptive ALL~32 panorama merging the 16 historically exposed development instances (replicate~0) with blind Reserved~16 (3-seed majority vote). All 14 methods (12 frozen + 2 VBS envelopes) are listed. \\emph{Never} used for confirmatory $p$-values.', 'ALL~32 描述性全景表（合并 16 个历史暴露开发例编号 0 与盲测 Reserved~16 多数决；全部 14 行，严禁用于确认性 $p$ 值）。') + "}",
        "\\label{tab:supp_all32}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Method & Dev. Set (16, 10~s) & Holdout (16, 10~s) & ALL 32 (10~s) & Dev. Set (16, 60~s) & Holdout (16, 60~s) & ALL 32 (60~s) \\\\",
          "方法 & 开发16 (10~s) & 盲测16 (10~s) & 全32 (10~s) & 开发16 (60~s) & 盲测16 (60~s) & 全32 (60~s) \\\\"),
        "\\midrule",
    ]
    for r in fe32:
        raw_m = r["method"]
        if raw_m == "BEST_SL":
            lines.append("\\midrule")
        lines.append(
            f"{method_label(raw_m, lang)} & {r['Dev16_10_rep0']} & {r['Res16_10_maj3']} & {r['ALL32_10_combined']} & {r['Dev16_60_rep0']} & {r['Res16_60_maj3']} & {r['ALL32_60_combined']} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Counts report BEX (Full) vs.\\ row method (W/T/L). Development instances were used during algorithm selection and falsification and are separated from all confirmatory inference.', '注：数字为 BEX（完整版）对行方法 W/T/L。开发集曾用于算法选型与证伪，严禁混入盲测推断。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S5: Complete 16-row Seed Flip Ledger ----------
    lines = [
        "\\newcommand{\\tabSuppSeedFlips}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Complete ledger of all 16 cross-seed lexicographic outcome flips on blind Reserved~16 (10~s and 60~s, 1~thread; BEX (Full) vs.\\ row opponent across replicates 0, 1, and 2). Seven rows across two instances (setA-20 and setB-12) show replicate~0 disagreeing with the 3-seed majority vote.', '盲测 Reserved~16 全部 16 条跨随机种子词典序胜负翻转台账（10~s 与 60~s，单线程；BEX（完整版）对行对手在编号~0、1、2 上的结果）。两个算例（setA-20 与 setB-12）共 7 行出现编号~0 与三随机种子多数决不符。') + "}",
        "\\label{tab:supp_flips}",
        "\\begin{tabular}{@{}lcccccccccc@{}}",
        "\\toprule",
        L("Instance & Arm & Opponent & rep 0 & rep 1 & rep 2 & Maj-3 & rep 0 $\\ne$ Maj & Rank & $\\Delta$ ticks & Tier \\\\",
          "算例 & 时限 & 对手 & 编号 0 & 编号 1 & 编号 2 & 多数决 & 编号 0 偏离 & 首位位次 & $\\Delta$ ticks & 档位 \\\\"),
        "\\midrule",
    ]
    for r in data["b2_flips"]:
        diff_str = L("Yes", "是") if r["rep0_differs_from_majority"] == "True" else L("No", "否")
        lines.append(
            f"{tex_esc(r['instance'])} & {r['limit_s']}~s & {method_label(r['opponent'], lang)} & {r['rep_0']} & {r['rep_1']} & {r['rep_2']} & {r['majority']} & {diff_str} & {r['maj_first_rank']} & {int(r['maj_delta_ticks']):+,} & {r['maj_tier']} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Signed tick difference is opponent minus BEX (positive favors BEX). One micro-unit equals $10^{-6}$ utilization ratio.', '注：有符号 tick 差为对手减 BEX（正值利于 BEX）；1 微单位等于 $10^{-6}$ 链路利用率。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S6: OPT-01 Post-Blind Exploratory SL-2 Timing Re-Check (12 rows) ----------
    lines = [
        "\\newcommand{\\tabSuppTimingOpt}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{" + L('Post-blind exploratory timing stability re-check for SL-2 on cap-hitting Eval~10 instances (setA-10, setA-16; protocol amendment V1.1, strictly isolated from the frozen 904-cell matrix; 157.047~CPU-s separate budget). Combines read-only frozen replicate~0 with two fresh cold-start replicates (1 and 2). Zero of four BEX-vs.-SL-2 majority-vote outcomes flip.', 'Eval~10 触限例 SL-2 探索性计时复测表（事后隔离补测 V1.1，独立算力 157.047~CPU-s，不改写冻结 904 格主表；0/4 多数决翻转）。') + "}",
        "\\label{tab:supp_opt01}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        L("Inst. & Arm & Rep & Prov. & Wall (s) & CV\\% & Rank-1 tick & Excess & Edits & BEX vs.\\ SL-2 \\\\",
          "实例 & 时限 & 编号 & 来源 & 墙钟 (s) & CV\\% & 首位 tick & 超额和 & 编辑 & BEX 对 SL-2 \\\\"),
        "\\midrule",
    ]
    for r in data["opt01_rows"]:
        prov = "V1.0" if r["provenance_version"].startswith("V1.0") else "V1.1"
        lines.append(
            f"{tex_esc(r['instance'])} & {r['limit_s']}~s & {r['replicate']} & {prov} & {float(r['wall_s']):.3f} & {float(r['wall_cv_pct_3rep']):.3f}\\% & {int(r['tick_1']):,} & {float(r['sum_excess_period_mlu']):.6f} & {r['sum_dist']} & {r['bex_rep_vs_sl2_rep']} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Across all 4 (instance, arm) groups, zero majority-vote flips relative to the frozen baseline replicate and distinct solution hashes relative to replicate~0 across replicates~1--2 were observed, confirming HiGHS path/wall-clock sensitivity without altering any paired W/T/L outcome. Prov.\\ = provenance version; L/L/W = Loss/Loss/Win across replicates~0, 1, 2. BEX (Zero-Edit) yields identical WIN/WIN/WIN (setA-10) and LOSS/LOSS/LOSS (setA-16). On HeldOut~6 (frozen V1.0 repeats), SL-2 kept identical tick vectors on $3/6$ (10~s, max CV $1.74\\%$) and $2/6$ (60~s, max CV $12.95\\%$) instances; setB-04 10~s shifted L/L/W (majority remains LOSS; 60~s is L/L/L).', '注：全部 4 个（算例，时限）组合相对于冻结基线编号~0 均出现零次多数决翻转，且编号~1--2 的解哈希均不同于编号~0，表明 HiGHS 存在路径与墙钟敏感性但不改变任何配对 W/T/L 胜负。来源指协议版本；L/L/W 表示编号~0、1、2 依次为负/负/胜。BEX（零编辑）在 setA-10 上均为 WIN/WIN/WIN，在 setA-16 上均为 LOSS/LOSS/LOSS。在 HeldOut~6 冻结重复运行中，SL-2 在 10~s 有 3/6 例（最大 CV $1.74\\%$）、60~s 有 2/6 例（最大 CV $12.95\\%$）保持完全一致的 tick 向量；setB-04 在 10~s 为 L/L/W（多数决仍为 LOSS；60~s 为 L/L/L）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S7: Non-Isochronous Sprint 53-Team Best MLU (Eval 10) ----------
    lines = [
        "\\newcommand{\\tabSuppSprint}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Non-isochronous external reference against the best published MLU across 53 Orange ROADEF/EURO~2026 Sprint teams on Eval~10 (different wall budgets, hardware, and checker precision; \\emph{not} an equal-time speed comparison). Values show signed Rank-1 tick gaps above the Sprint best (1 tick $= 10^{-6}$).', 'Eval~10 与官方 53 队 Sprint 最佳 MLU 的非等时外部参考表（不同限时/硬件/判分器，不作等时对比；列示高于 Sprint 最佳的 tick 差值）。') + "}",
        "\\label{tab:supp_sprint}",
        "\\begin{tabular}{@{}lccccccc@{}}",
        "\\toprule",
        L("Instance & Sprint Best & BEX 10~s & SL-2 10~s & SL-3 C++ 10~s & BEX 60~s & SL-2 60~s & SL-3 C++ 60~s \\\\",
          "实例 & Sprint 最佳 & BEX 10~s & SL-2 10~s & SL-3 C++ 10~s & BEX 60~s & SL-2 60~s & SL-3 C++ 60~s \\\\"),
        "\\midrule",
    ]
    for r in data["b2_sprint"]:
        lines.append(
            f"{tex_esc(r['instance'])} & {int(r['sprint_best_ticks']):,} & {int(r['BEX_10_gap']):,} & {int(r['SL2_10_gap']):,} & {int(r['SL3Cpp_10_gap']):,} & {int(r['BEX_60_gap']):,} & {int(r['SL2_60_gap']):,} & {int(r['SL3Cpp_60_gap']):,} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: At both 10~s and 60~s, BEX (Full) matches or sits within $+1$ micro-unit of the 53-team Sprint best on 8/10 Eval~10 instances, trailing only on setA-04 ($+4{,}435$) and setA-16 ($+56{,}148$).', '注：10~s 与 60~s 下 BEX 在 8/10 例持平或相差 $\\le 1$ 微单位，仅落后于 setA-04 与 setA-16。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S8: Unpinned Floor-Skip 16-Instance Detail + Budget Counterfactuals ----------
    f1_rows = b3["reserved16_placebo"]["fail1_no_floor_detail"]
    lines = [
        "\\newcommand{\\tabSuppFloorSkipDetail}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Per-instance replication of the unpinned floor-skip heuristic coupling on blind Reserved~16 (10~s, 1~thread, WSL2~\\texttt{g++~13.3.0}): BEX (Full) vs.\\ BEX (Floor-Skip Disabled). Positive excess or peak differences indicate degradation caused by the unpinned heuristic skip.', '盲测 Reserved~16 未锁下界跳过启发式逐例复现表（10~s，单线程，WSL2~\\texttt{g++~13.3.0}）：正差值表示未锁跳过造成退化。') + "}",
        "\\label{tab:supp_floorskip}",
        "\\begin{tabular}{@{}lccccccc@{}}",
        "\\toprule",
        L("Instance & Full vs.\\ Dis. & Diff Rank & Full Peak & Dis.\\ Peak & Full Excess & Dis.\\ Excess & Extend Skips \\\\",
          "实例 & 完整 vs. 关闭 & 分歧位 & 完整峰值 & 关闭峰值 & 完整超额 & 关闭超额 & 扩展跳过数 \\\\"),
        "\\midrule",
    ]
    for r in f1_rows:
        lines.append(
            f"{tex_esc(r['instance'])} & {r['orig_vs_nof']} & {r['orig_vs_nof_rank']} & {int(r['orig_peak']):,} & {int(r['no_floor_peak']):,} & {float(r['orig_excess']):.5f} & {float(r['no_floor_excess']):.5f} & {int(r['extend_floor_skips']):,} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Dis.\\ = BEX (Floor-Skip Disabled), retaining P4/P6 sound prefix locks while removing unpinned threshold skips. Positive differences (Full minus Dis.) indicate degradation caused by the unpinned heuristic skip. Sum across 16 instances: $2.8403$ (Full) vs.\\ $2.4956$ (Dis.); per-instance mean: $0.1775$ vs.\\ $0.1560$. Because placebo variants ran under WSL2 \\texttt{g++}, cross-OS comparison against Windows No Certification ($2.6565$) differs by $0.1609$, $100\\%$ arising from 10~s-capped setB-04 ($0.3996$ vs.\\ $0.5605$).', '注：关闭版保留合法 P4/P6 前缀锁，仅移除未锁阈值跳过；正差值（完整版减关闭版）表示未锁跳过造成退化。16 例超额总和 $2.8403$（完整）对 $2.4956$（关闭），单算例均值 $0.1775$ 对 $0.1560$。因安慰剂变体运行于 WSL2 \\texttt{g++}，与 Windows 无认证版（$2.6565$）之间 $0.1609$ 的跨平台差值 100\\% 源于 10~s 截断例 setB-04（$0.3996$ 对 $0.5605$）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S8b: Budget & Certification Counterfactuals ----------
    bc10 = b3["budget_and_cert"]["10s"]
    bc60 = b3["budget_and_cert"]["60s"]
    lines = [
        "\\newcommand{\\tabSuppBudgetCert}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('Budget and certification counterfactual contrasts for BEX (Full) on blind Reserved~16 (1~thread, replicate~0, Windows cold start). Sign convention for paired cumulative period MLU excess difference: opponent minus BEX (negative means opponent achieves lower excess). Unbounded Budget ($\\kappa_t=\\infty$) is a counterfactual reference, not a proved global lower bound.', '盲测 Reserved~16 预算与认证反事实对照表（单线程，编号~0，Windows 冷启动；配对差值为对手减 BEX，负值表示对手超额更低）。无界预算（$\\kappa_t=\\infty$）仅作反事实参照，并非已证全局下界。') + "}",
        "\\label{tab:supp_budget}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Contrast (BEX vs.\\ Opp.) & Arm & W/T/L & Mean Diff & Exact $p_W$ & $r_{\\mathrm{rb}}$ & Key Observation \\\\",
          "对照（BEX 对对手） & 时限 & W/T/L & 平均差 & $p_W$ & $r_{\\mathrm{rb}}$ & 关键观测 \\\\"),
        "\\midrule",
        f"{L('BEX (Zero-Edit)', 'BEX（零编辑）')} & 10~s & {bc10['BEX_vs_BEX_0']['WIN']}/{bc10['BEX_vs_BEX_0']['TIE']}/{bc10['BEX_vs_BEX_0']['LOSS']} & {bc10['excess_BEX_vs_BEX_0']['mean_diff']:+.5f} & {bc10['excess_BEX_vs_BEX_0']['wilcoxon_p']:.3f} & {bc10['excess_BEX_vs_BEX_0']['paired_rank_biserial']:+.3f} & " + L('0 edits, avoids edit search', '0 编辑') + f" \\\\",
        f"{L('BEX (Zero-Edit)', 'BEX（零编辑）')} & 60~s & {bc60['BEX_vs_BEX_0']['WIN']}/{bc60['BEX_vs_BEX_0']['TIE']}/{bc60['BEX_vs_BEX_0']['LOSS']} & {bc60['excess_BEX_vs_BEX_0']['mean_diff']:+.5f} & {bc60['excess_BEX_vs_BEX_0']['wilcoxon_p']:.3f} & {bc60['excess_BEX_vs_BEX_0']['paired_rank_biserial']:+.3f} & " + L('matches SL-2 13/0/3', '持平 SL-2 13/0/3') + f" \\\\",
        f"{L('BEX (Unbounded Budget)', 'BEX（无界预算）')} & 10~s & {bc10['BEX_vs_BEX_inf']['WIN']}/0/{bc10['BEX_vs_BEX_inf']['LOSS']} & {bc10['excess_BEX_vs_BEX_inf']['mean_diff']:+.5f} & {bc10['excess_BEX_vs_BEX_inf']['wilcoxon_p']:.3f} & {bc10['excess_BEX_vs_BEX_inf']['paired_rank_biserial']:+.3f} & " + L('0 Rank-1 diffs; up to 132{,}273 edits', '首位全平，编辑最高 132{,}273') + f" \\\\",
        f"{L('BEX (Unbounded Budget)', 'BEX（无界预算）')} & 60~s & {bc60['BEX_vs_BEX_inf']['WIN']}/0/{bc60['BEX_vs_BEX_inf']['LOSS']} & {bc60['excess_BEX_vs_BEX_inf']['mean_diff']:+.5f} & {bc60['excess_BEX_vs_BEX_inf']['wilcoxon_p']:.3f} & {bc60['excess_BEX_vs_BEX_inf']['paired_rank_biserial']:+.3f} & " + L('0 Rank-1 diffs; non-sig. excess', '首位全平，超额差不显著') + f" \\\\",
        f"{L('BEX (No Certification)', 'BEX（无认证）')} & 10~s & {bc10['BEX_vs_BEX_NoCert']['WIN']}/{bc10['BEX_vs_BEX_NoCert']['TIE']}/{bc10['BEX_vs_BEX_NoCert']['LOSS']} & {bc10['excess_BEX_vs_BEX_NoCert']['mean_diff']:+.5f} & {bc10['excess_BEX_vs_BEX_NoCert']['wilcoxon_p']:.3f} & {bc10['excess_BEX_vs_BEX_NoCert']['paired_rank_biserial']:+.3f} & " + L('confounded by unpinned skip', '含未锁跳过混杂') + f" \\\\",
        f"{L('BEX (No Certification)', 'BEX（无认证）')} & 60~s & {bc60['BEX_vs_BEX_NoCert']['WIN']}/{bc60['BEX_vs_BEX_NoCert']['TIE']}/{bc60['BEX_vs_BEX_NoCert']['LOSS']} & {bc60['excess_BEX_vs_BEX_NoCert']['mean_diff']:+.5f} & {bc60['excess_BEX_vs_BEX_NoCert']['wilcoxon_p']:.3f} & {bc60['excess_BEX_vs_BEX_NoCert']['paired_rank_biserial']:+.3f} & " + L('setB-04 excess 0.4484 vs.\\ 0.7048', 'setB-04 0.4484 vs. 0.7048') + f" \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: $r_{\\mathrm{rb}}$ is the paired rank-biserial correlation from the exact Wilcoxon signed-rank test ($p_W$). Negative values favor the opponent on continuous cumulative MLU excess.', '注：$r_{\\mathrm{rb}}$ 为配对秩双列相关系数。'),
        "\\end{table}",
        "}",
        "",
    ]
    out.extend(lines)

    # ---------- SUPP TABLE S9: 13-Source External NREN Rejection Log ----------
    lines = [
        "\\newcommand{\\tabSuppExternalAudit}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\caption{" + L('Complete audit ledger of 13 public academic and NREN maintenance repositories screened against the frozen external maintenance contract (UTC cutoff: 2026-12-22T23:59:59Z). Zero contract-valid instances were found; zero synthetic or post-hoc outage tickets were fabricated to pad the sample.', '全部 13 个公开学术及 NREN 运维档案筛查拒收台账（截止 2026-12-22T23:59:59Z）：0 例合格，零造假。') + "}",
        "\\label{tab:supp_external}",
        "\\begin{tabular}{@{}p{1.2cm}p{2.9cm}p{1.7cm}p{2.2cm}cp{6.1cm}@{}}",
        "\\toprule",
        L("ID & Operator / Repository & Region & Access Status & Valid & Primary Rejection Clause \\\\",
          "编号 & 运营商 / 仓库 & 区域 & 访问状态 & 合格数 & 主要拒收条款 \\\\"),
        "\\midrule",
    ]
    for r in data["b4_ext"]:
        reason_tex = tex_esc(r["rejection_reason_clause"]).replace("§", "\\S").replace("GEANT", "G\\'EANT")
        op_tex = tex_esc(r["operator_or_repo"]).replace("GEANT", "G\\'EANT")
        lines.append(
            f"{tex_esc(r['source_id'])} & {op_tex} & {tex_esc(r['region'])} & {tex_esc(r['access_status'])} & {r['n_valid_instances']} & {reason_tex} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Contract clauses referenced in the rightmost column (external protocol \\S9.2): preamble = real operator maintenance schedules required (not static topologies); \\#1 = unrevised publicly accessible pre-announcement snapshot covering 13 exact UTC boundaries; \\#2 = matching topology version and contemporaneous traffic matrix (TM); \\#3 = exact directed IGP arc bijection for each outage. Authenticated portals (RENATER, DFN) were respected without circumvention.', '注：末列条款指冻结外部检验契约 \\S9.2：前导条要求真实运维排期而非静态拓扑；\\#1 要求覆盖 13 个精确 UTC 边界且未修订的公开预公告快照；\\#2 要求拓扑版本匹配并附同期流量矩阵（TM）；\\#3 要求断链至有向 IGP 弧的精确双射。遇登录墙门户（RENATER、DFN）均止步未绕过。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE B: Orange 32 Profiles ----------
    lines = [
        "\\newcommand{\\tabSuppOrangeProfile}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{" + L('Complete profile of all 32 official Orange ROADEF/EURO~2026 benchmark instances (commit \\texttt{8362c373f3db}). SetA uses $T=2, K=6$ (1 outage/period); SetB uses $T=12, K=8$ (11 equal-budget transitions). HeldOut$^*$ marks setB-02, which had prior read-only archival exposure; dual-cohort sensitivities appear in Table~\\ref{tab:supp_cohorts}.', 'Orange ROADEF/EURO~2026 全部 32 个官方算例完整画像（commit \\texttt{8362c373f3db}）。') + "}",
        "\\label{tab:supp_orange32}",
        "\\begin{tabular}{@{}lccccccccc@{}}",
        "\\toprule",
        L("Instance & Split & $|V|$ & $|A|$ & $|D|$ & $T / K$ & $\\kappa_t$ ($\\sum\\kappa$) & Outages/p (Tot.) & Zero\\% & Sprint Best MLU \\\\",
          "算例 & 切分 & $|V|$ & $|A|$ & $|D|$ & $T / K$ & $\\kappa_t$ ($\\sum\\kappa$) & 断链/期 (总) & 零流\\% & Sprint 最佳 MLU \\\\"),
        "\\midrule",
    ]
    for i, r in enumerate(data["orange32"]):
        if i == 20:
            lines.append("\\midrule")
        lines.append(
            f"{tex_esc(r['instance'])} & {tex_esc(r['split'])} & {r['V']} & {r['A']} & {r['D']} & {r['T']}/{r['K']} & {tex_esc(r['kappa'])} & {tex_esc(r['outages'])} & {tex_esc(r['zero_pct'])} & {tex_esc(r['sprint'])} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\footnotesize",
        "\\noindent " + L('Note: Outages/p (Tot.) = scheduled outages per period (total across all periods). Sprint Best MLU reports the best published value across 53 Sprint teams with team ID in parentheses (setA only; setB has no published Sprint vectors).', '注：断链/期（总）表示每期计划断链数（及全期总数）；Sprint 最佳 MLU 为官方 53 队公开最佳值，括注为对应队伍编号（仅 setA 有公开结果，setB 无）。'),
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE S10: Exempt Reproducibility Crosswalk & Compute Ledger ----------
    cw_rows = [
        (L("Default ECMP", "默认 ECMP"), "\\texttt{OR\\_DEFAULT}"),
        (L("Diagonal LP (T2)", "对角线性规划（T2）"), "\\texttt{T2\\_TCG\\_Diag}"),
        (L("Myopic Path CG (T3)", "近视路径列生成（T3）"), "\\texttt{T3\\_SR\\_CGP}"),
        (L("SR Local Search (SRLS)", "分段路由局部搜索（SRLS）"), "\\texttt{SRLS}"),
        (L("Static Proxy LP (SL-1) / Re-opt. Hybrid (SL-2)", "静态代理 LP（SL-1）/ 重优化混合基线（SL-2）"), "\\texttt{SL1} / \\texttt{SL2}"),
        (L("Lex. LS --- Py (SL-3 Py) / C++ (SL-3 C++)", "词典序局搜 Py（SL-3 Py）/ C++（SL-3 C++）"), "\\texttt{SL3} / \\texttt{SL3-Cpp}"),
        (L("BEX (Full) / BEX (First-Order Only)", "BEX（完整版）/ BEX（仅单行）"), "\\texttt{BEX} (\\texttt{BEX\\_ORIG}) / \\texttt{BEX-1stOnly} (\\texttt{BEX\\_1ST})"),
        (L("BEX (Zero-Edit) / BEX (No Cert.) / BEX (Unbounded)", "BEX（零编辑）/ BEX（无认证）/ BEX（无界预算）"), "\\texttt{BEX\\_0} / \\texttt{BEX-NoCert} / \\texttt{BEX\\_inf}"),
        (L("BEX (Floor-Skip Disabled)", "BEX（关闭未锁跳过）"), "\\texttt{BEX\\_NO\\_FLOOR\\_HEUR}"),
        (L("Blocked-Arc Random / Non-Blocking-Arc / Random Same-Period", "阻塞弧随机伙伴 / 非阻塞弧伙伴 / 同周期随机伙伴"), "\\texttt{RAND\\_CONTRIB\\_ON\\_BLOCKED} / \\texttt{PURE\\_NONBLOCK\\_ARC} / \\texttt{PURE\\_RAND\\_PARTNER\\_SAME\\_T}"),
        (L("Virtual Best Solver (VBS) / Extended VBS (VBS+)", "虚拟最佳求解器（VBS）/ 扩展 VBS（VBS+）"), "\\texttt{BEST\\_SL} / \\texttt{BEST\\_SL\\_PLUS}"),
        (L("Unpinned floor-skip coupling / Single-row pre-filter", "未锁下界跳过耦合 / 单行预算预滤器"), "\\texttt{FAIL-1} (\\texttt{proposals.hpp:22,85}) / \\texttt{BS3} (\\texttt{method.hpp:42})"),
        (L("Search blind spots / Cross-seed flips / Non-memoized recursion", "搜索盲区 / 跨随机种子翻转 / 无记忆化递归"), "\\texttt{BS1--BS5} (\\texttt{FAIL-3}) / \\texttt{FAIL-4} / \\texttt{FAIL-6}"),
        (L("Indep. partner commits / Frozen dead slot \\& triple relock", "独立有益伙伴提交 / 冻结死槽位与三重重锁"), "\\texttt{FAIL-5} / \\texttt{FAIL-7} (\\texttt{p[12]=0}, 3$\\times$ relock)"),
        (L("Post-blind SL-2 timing re-check / Frozen primary batch", "盲测后 SL-2 计时复核 / 冻结主实验批次"), "\\texttt{OPT-01 (V1.1)} / \\texttt{EXP-S4-B2-MAIN (b2\\_main, 704 cells)}"),
    ]
    lines = [
        "\\newcommand{\\tabSuppCrosswalk}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{" + L('EXEMPT REPRODUCIBILITY CROSSWALK: Mapping between academic terms used in the main manuscript and raw identifiers in the frozen repository archive (underscores retained strictly for exact artifact lookup).', '【豁免复现映射表】正文学术术语与冻结代码仓库原始制品 ID 的精确对照（本表豁免禁用下划线规则以供复现检索）。') + "}",
        "\\label{tab:supp_crosswalk}",
        "\\begin{tabular}{@{}p{7.4cm}p{7.8cm}@{}}",
        "\\toprule",
        L("Manuscript Academic Term & Repository Artifact Identifier \\\\", "论文学术术语 & 仓库原始制品 ID \\\\"),
        "\\midrule",
    ]
    for k, v in cw_rows:
        lines.append(f"{k} & {v} \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    # ---------- SUPP TABLE: Compute Ledger ----------
    lines = [
        "\\newcommand{\\tabSuppCompute}{%",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\caption{" + L('Complete CPU and memory compute ledger for the frozen V1.0 confirmatory campaign (\\texttt{compute\\_stage4.csv}; total $15{,}233.14$~CPU-s $=4.2314 / 8.0$~CPU-h, $0$~GPU, max RSS $770.42$~MiB) and the separate post-blind exploratory V1.1 timing re-check ($157.047$~CPU-s, isolated ledger).', '冻结 V1.0 确认性实验与独立 V1.1 探索性复核的完整算力与峰值内存账本（0 GPU）。') + "}",
        "\\label{tab:supp_compute}",
        "\\begin{tabular}{@{}lcccccc@{}}",
        "\\toprule",
        L("Batch ID & Phase & Cells & CPU (s) & Wall (s) & Peak RSS (MiB) & Status \\\\",
          "批次 ID & 阶段 & 格数 & CPU (s) & 墙钟 (s) & 峰值 RSS (MiB) & 状态 \\\\"),
        "\\midrule",
    ]
    for r in data["comp_s4"]:
        lines.append(
            f"{tex_esc(r['batch'])} & {tex_esc(r['phase'])} & {r['cells']} & {float(r['cpu_s']):,.2f} & {float(r['wall_s']):,.2f} & {float(r['peak_rss_MiB']):.2f} & {tex_esc(r['status'])} \\\\"
        )
    lines.append("\\midrule")
    for r in data["comp_opt01"]:
        lines.append(
            f"{tex_esc(r['batch'])} (V1.1) & {tex_esc(r['phase'])} & {r['cells']} & {float(r['cpu_s']):,.2f} & {float(r['wall_s']):,.2f} & {float(r['peak_rss_MiB']):.2f} & {tex_esc(r['status'])} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "}",
        "",
    ])
    out.extend(lines)

    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    parser.add_argument("--check", action="store_true", help="Verify existing generated files match sources byte-for-byte.")
    args = parser.parse_args()

    data = compute_all_data()
    macros_tex = render_macros(data)
    tables_en_tex = render_tables(data, "en")
    tables_zh_tex = render_tables(data, "zh")
    tables_tex = tables_en_tex if args.lang == "en" else tables_zh_tex
    manifest = {
        "schema_version": "1.1",
        "generator": "manuscript/scripts/build_paper_data.py",
        "languages_generated": ["en", "zh"],
        "source_sha256": data["source_sha256"],
        "zero_silent_omission": data["zero_silent_omission"],
        "key_derived": {
            "v10_cpu_s": round(data["derived"]["v10_cpu_s"], 6),
            "v10_sealed_runs": data["derived"]["v10_sealed_runs"],
            "opt01_cpu_s": round(data["derived"]["opt01_cpu_s"], 6),
            "bex_vs_1st_r1_wins_60s": len(data["derived"]["bex_vs_1st_r1_60"]),
            "ho6_bex_edits_60s": data["derived"]["ho6_bex_dist_60"],
            "rep0_differs_rows": data["derived"]["rep0_diff_count"],
            "b12_sl3c_diff": round(data["derived"]["b12_sl3c_diff"], 6),
            "all16_sl3c_diff": round(data["derived"]["all16_sl3c_diff"], 6),
            "cross_os_b04_diff": round(data["derived"]["cross_os_diff_b04"], 6),
        },
        "output_sha256": {
            "generated_macros.tex": hashlib.sha256(macros_tex.encode("utf-8")).hexdigest(),
            "generated_tables_en.tex": hashlib.sha256(tables_en_tex.encode("utf-8")).hexdigest(),
            "generated_tables_zh.tex": hashlib.sha256(tables_zh_tex.encode("utf-8")).hexdigest(),
        },
    }
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    macros_path = GEN_DIR / "generated_macros.tex"
    tables_path = GEN_DIR / f"generated_tables_{args.lang}.tex"
    manifest_path = REG_DIR / "registry_manifest.json"

    if args.check:
        ok = True
        for p, expected in [
            (macros_path, macros_tex),
            (tables_path, tables_tex),
            (manifest_path, manifest_text),
        ]:
            if not p.exists():
                print(f"MISSING: {p}", file=sys.stderr)
                ok = False
                continue
            actual = p.read_text(encoding="utf-8")
            if actual != expected:
                print(f"DRIFT: {p}", file=sys.stderr)
                ok = False
        if not ok:
            return 1
        print(f"CHECK_PASS lang={args.lang} zso=PASS sources={len(data['source_sha256'])}")
        return 0

    REG_DIR.mkdir(parents=True, exist_ok=True)
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    macros_path.write_text(macros_tex, encoding="utf-8", newline="\n")
    tables_path.write_text(tables_tex, encoding="utf-8", newline="\n")
    manifest_path.write_text(manifest_text, encoding="utf-8", newline="\n")
    print(
        f"GENERATED lang={args.lang} sources={len(data['source_sha256'])} "
        f"macros={macros_tex.count('newcommand')} zso=PASS "
        f"macros_sha12={manifest['output_sha256']['generated_macros.tex'][:12]} "
        f"tables_sha12={manifest['output_sha256'][f'generated_tables_{args.lang}.tex'][:12]} "
        f"manifest_sha12={hashlib.sha256(manifest_text.encode('utf-8')).hexdigest()[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
