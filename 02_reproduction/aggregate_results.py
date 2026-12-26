"""Aggregate all sealed Stage 00B run artifacts into strict 0-NaN/0-Inf summary CSVs."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

from core_ecmp import ECMPModel
from evaluator import default_paths, evaluate_solution, lex_compare_6dp
from instances import ALL_INSTANCE_NAMES, SPRINT_BEST_MLU, get_split_role, load_instance
from ledger import MANIFEST_FIELDS, RUNS, load_solution_gz, read_csv_rows, require, write_csv_checked

HERE = Path(__file__).resolve().parent

BASELINES_1T = [
    ("OR_DEFAULT", RUNS / "main_01_or_32_1t", "DEFAULT_ECMP"),
    ("T2_TCG_Diag", RUNS / "main_03_t2_tcg_32_1t", "T2_TCG_Diag"),
    ("T3_SR_CGP", RUNS / "main_02_t3_32_1t", "T3_SR_CGP"),
    ("SRLS", RUNS / "main_05_srls_32_1t", "SRLS"),
]


def _f(val: str) -> float | None:
    if val in {"UNKNOWN", "UNRUN", "TIMEOUT", "OOM", "N/A", ""}:
        return None
    return float(val)


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def aggregate_master_manifest() -> list[dict]:
    rows = []
    for rdir in sorted(RUNS.iterdir()):
        mp = rdir / "run_manifest.csv"
        if rdir.is_dir() and mp.is_file():
            mrows = read_csv_rows(mp)
            rows.extend(mrows)
    write_csv_checked(HERE / "run_manifest.csv", rows, fieldnames=MANIFEST_FIELDS, overwrite=True)
    return rows


def aggregate_main_32_1t() -> tuple[list[dict], dict[tuple[str, str], object]]:
    or_map = {r["instance"]: r for r in read_csv_rows(RUNS / "main_01_or_32_1t" / "or_summary.csv")}
    t2_map = {r["instance"]: r for r in read_csv_rows(RUNS / "main_03_t2_tcg_32_1t" / "t2_tcg_summary.csv")}
    t3_map = {r["instance"]: r for r in read_csv_rows(RUNS / "main_02_t3_32_1t" / "t3_summary.csv")}
    srls_map = {r["instance"]: r for r in read_csv_rows(RUNS / "main_05_srls_32_1t" / "srls_summary.csv")}

    summary_rows: list[dict] = []
    lex_vecs: dict[tuple[str, str], object] = {}

    for name in ALL_INSTANCE_NAMES:
        inst = load_instance(name)
        ecmp = ECMPModel(inst)
        or_r = or_map[name]
        mcf_lb = float(or_r["mcf_lb_peak"])
        sprint = SPRINT_BEST_MLU.get(name)
        sprint_str = f"{sprint:.6f}" if sprint is not None else "N/A"

        # Compute exact 6dp descending lex vector for all 4 baselines from sealed .json.gz solutions
        ev_by_bl: dict[str, dict] = {}
        for bl_name, rdir, sol_tag in BASELINES_1T:
            sol_fp = rdir / "solutions" / f"{name}_{sol_tag}.json.gz"
            require(sol_fp.is_file(), f"missing sealed solution: {sol_fp}")
            paths = load_solution_gz(sol_fp, inst.demands, inst.horizon)
            ev = evaluate_solution(inst, ecmp, paths, return_full_vector=True)
            require(ev["feasible"], f"infeasible sealed solution {bl_name} on {name}: {ev['infeasibility_reason']}")
            ev_by_bl[bl_name] = ev
            lex_vecs[(name, bl_name)] = ev["lex_vector_6dp"]

        def_vec = ev_by_bl["OR_DEFAULT"]["lex_vector_6dp"]

        for bl_name, _, _ in BASELINES_1T:
            ev = ev_by_bl[bl_name]
            cmp_def, diff_rank = lex_compare_6dp(ev["lex_vector_6dp"], def_vec)
            lex_def_str = "WIN" if cmp_def < 0 else ("LOSS" if cmp_def > 0 else "TIE")
            mlu_300 = float(ev["peak_mlu_6dp"])
            mcf_gap_300 = max(0.0, 100.0 * (float(ev["peak_mlu"]) - mcf_lb) / mcf_lb) if mcf_lb > 0 else 0.0
            sprint_gap = (
                f"{100.0 * (mlu_300 - sprint) / sprint:.4f}"
                if (sprint is not None and sprint > 0)
                else "N/A"
            )

            if bl_name == "OR_DEFAULT":
                row = {
                    "instance": name,
                    "group": inst.group,
                    "split_role": inst.split_role,
                    "exposed_in_archive": "true" if inst.exposed_in_archive else "false",
                    "n_nodes": inst.n,
                    "n_arcs": inst.m,
                    "n_demands": inst.d_count,
                    "horizon": inst.horizon,
                    "max_seg": inst.K,
                    "total_budget": inst.total_budget,
                    "zero_dt_frac": round(inst.zero_dt_frac, 6),
                    "baseline": bl_name,
                    "status": "DEFAULT_FEASIBLE",
                    "feasible": "true",
                    "ecmp_preprocess_s": or_r["ecmp_preprocess_s"],
                    "solve_wall_s": or_r["default_eval_s"],
                    "end_to_end_s": round(float(or_r["ecmp_preprocess_s"]) + float(or_r["default_eval_s"]), 5),
                    "first_feasible_s": or_r["default_eval_s"],
                    "mcf_lb_peak": round(mcf_lb, 8),
                    "sprint_best_mlu": sprint_str,
                    "peak_mlu": round(float(ev["peak_mlu"]), 8),
                    "peak_mlu_6dp": round(mlu_300, 6),
                    "mcf_gap_pct": round(mcf_gap_300, 4),
                    "sprint_gap_pct": sprint_gap,
                    "lp_ip_gap_pct": "N/A",
                    "max_budget_sat": 0.0,
                    "n_tight_90": 0,
                    "n_tight_100": 0,
                    "n_nondefault_dt": 0,
                    "zero_vol_budget_sum": 0,
                    "nonzero_vol_budget_sum": 0,
                    "peak_rss_mb": or_r["peak_rss_mb"],
                    "mlu_1s": f"{mlu_300:.6f}",
                    "feas_1s": "true",
                    "mlu_10s": f"{mlu_300:.6f}",
                    "feas_10s": "true",
                    "mlu_60s": f"{mlu_300:.6f}",
                    "feas_60s": "true",
                    "mlu_300s": f"{mlu_300:.6f}",
                    "feas_300s": "true",
                    "lex_vs_default": lex_def_str,
                    "lex_vs_default_rank": diff_rank,
                }
            else:
                src = {"T2_TCG_Diag": t2_map[name], "T3_SR_CGP": t3_map[name], "SRLS": srls_map[name]}[bl_name]
                # Cross-check independent re-eval matches recorded peak_mlu_6dp
                rec_mlu6 = float(src["peak_mlu_6dp"])
                require(abs(rec_mlu6 - mlu_300) <= 1e-6, f"re-eval mismatch {bl_name} {name}: {rec_mlu6} vs {mlu_300}")
                lp_ip = src.get("lp_ip_gap_pct", src.get("max_lp_ip_gap_pct", "N/A"))
                row = {
                    "instance": name,
                    "group": inst.group,
                    "split_role": inst.split_role,
                    "exposed_in_archive": "true" if inst.exposed_in_archive else "false",
                    "n_nodes": inst.n,
                    "n_arcs": inst.m,
                    "n_demands": inst.d_count,
                    "horizon": inst.horizon,
                    "max_seg": inst.K,
                    "total_budget": inst.total_budget,
                    "zero_dt_frac": round(inst.zero_dt_frac, 6),
                    "baseline": bl_name,
                    "status": src["status"],
                    "feasible": src["feasible"],
                    "ecmp_preprocess_s": src["ecmp_preprocess_s"],
                    "solve_wall_s": src["solve_wall_s"],
                    "end_to_end_s": src["end_to_end_s"],
                    "first_feasible_s": src["first_feasible_s"],
                    "mcf_lb_peak": round(mcf_lb, 8),
                    "sprint_best_mlu": sprint_str,
                    "peak_mlu": round(float(ev["peak_mlu"]), 8),
                    "peak_mlu_6dp": round(mlu_300, 6),
                    "mcf_gap_pct": round(mcf_gap_300, 4),
                    "sprint_gap_pct": sprint_gap,
                    "lp_ip_gap_pct": lp_ip,
                    "max_budget_sat": src["max_budget_sat"],
                    "n_tight_90": src["n_tight_90"],
                    "n_tight_100": src["n_tight_100"],
                    "n_nondefault_dt": src["n_nondefault_dt"],
                    "zero_vol_budget_sum": src["zero_vol_budget_sum"],
                    "nonzero_vol_budget_sum": src["nonzero_vol_budget_sum"],
                    "peak_rss_mb": src["peak_rss_mb"],
                    "mlu_1s": src["mlu_1s"],
                    "feas_1s": src["feas_1s"],
                    "mlu_10s": src["mlu_10s"],
                    "feas_10s": src["feas_10s"],
                    "mlu_60s": src["mlu_60s"],
                    "feas_60s": src["feas_60s"],
                    "mlu_300s": src["mlu_300s"],
                    "feas_300s": src["feas_300s"],
                    "lex_vs_default": lex_def_str,
                    "lex_vs_default_rank": diff_rank,
                }
            summary_rows.append(row)
        ecmp.clear_caches()
        del ecmp

    write_csv_checked(HERE / "summary_32_main_1t.csv", summary_rows, overwrite=True)
    return summary_rows, lex_vecs


def aggregate_splits(main_rows: list[dict], lex_vecs: dict) -> list[dict]:
    groups = [
        ("ALL_32", ALL_INSTANCE_NAMES),
        ("ALL_31_EXCL_SETB02", [x for x in ALL_INSTANCE_NAMES if x != "setB-02"]),
        ("setA_ALL_20", [x for x in ALL_INSTANCE_NAMES if x.startswith("setA-")]),
        ("setA_Dev_10", [x for x in ALL_INSTANCE_NAMES if x.startswith("setA-") and get_split_role(x) == "Dev"]),
        ("setA_Eval_10", [x for x in ALL_INSTANCE_NAMES if x.startswith("setA-") and get_split_role(x) == "Eval"]),
        ("setB_ALL_12", [x for x in ALL_INSTANCE_NAMES if x.startswith("setB-")]),
        ("setB_11_EXCL_SETB02", [x for x in ALL_INSTANCE_NAMES if x.startswith("setB-") and x != "setB-02"]),
        ("setB_Dev_6", [x for x in ALL_INSTANCE_NAMES if x.startswith("setB-") and get_split_role(x) == "Dev"]),
        ("setB_HeldOut_6", [x for x in ALL_INSTANCE_NAMES if x.startswith("setB-") and get_split_role(x) == "HeldOut"]),
        ("setB_HeldOut_5_EXCL_SETB02", [x for x in ALL_INSTANCE_NAMES if x.startswith("setB-") and get_split_role(x) == "HeldOut" and x != "setB-02"]),
    ]
    by_key = {(r["instance"], r["baseline"]): r for r in main_rows}
    out = []
    for gname, members in groups:
        n_tot = len(members)
        for bl_name, _, _ in BASELINES_1T:
            rs = [by_key[(m, bl_name)] for m in members]
            feas_cnt = sum(1 for r in rs if r["feasible"] == "true")
            timeout_cnt = sum(1 for r in rs if "TIMEOUT" in r["status"])
            gaps_by_cp = {}
            for tag in ["1s", "10s", "60s", "300s"]:
                gs = []
                for r in rs:
                    mv = _f(r[f"mlu_{tag}"])
                    lb = float(r["mcf_lb_peak"])
                    if mv is not None and lb > 0:
                        gs.append(max(0.0, 100.0 * (mv - lb) / lb))
                gaps_by_cp[tag] = (
                    statistics.mean(gs) if gs else None,
                    statistics.median(gs) if gs else None,
                    max(gs) if gs else None,
                )
            sprint_gaps = [_f(r["sprint_gap_pct"]) for r in rs if _f(r["sprint_gap_pct"]) is not None]
            sats = [float(r["max_budget_sat"]) for r in rs]
            pre_s = [float(r["ecmp_preprocess_s"]) for r in rs]
            sol_s = [float(r["solve_wall_s"]) for r in rs]
            e2e_s = [float(r["end_to_end_s"]) for r in rs]
            rss = [float(r["peak_rss_mb"]) for r in rs]
            wins_def = sum(1 for r in rs if r["lex_vs_default"] == "WIN")
            ties_def = sum(1 for r in rs if r["lex_vs_default"] == "TIE")
            loss_def = sum(1 for r in rs if r["lex_vs_default"] == "LOSS")
            n_lt1_60 = sum(
                1 for r in rs
                if _f(r["mlu_60s"]) is not None and float(r["mcf_lb_peak"]) > 0
                and (float(r["mlu_60s"]) - float(r["mcf_lb_peak"])) / float(r["mcf_lb_peak"]) < 0.01
            )
            n_lt1_300 = sum(
                1 for r in rs
                if float(r["mcf_gap_pct"]) < 1.0
            )
            out.append({
                "split_group": gname,
                "n_instances": n_tot,
                "baseline": bl_name,
                "feasible_count": feas_cnt,
                "feasible_rate": round(feas_cnt / n_tot, 6),
                "timeout_count": timeout_cnt,
                "lt1pct_lb_60s": n_lt1_60,
                "lt1pct_lb_300s": n_lt1_300,
                "mean_gap_1s_pct": _fmt(gaps_by_cp["1s"][0], 2),
                "median_gap_1s_pct": _fmt(gaps_by_cp["1s"][1], 2),
                "mean_gap_10s_pct": _fmt(gaps_by_cp["10s"][0], 2),
                "median_gap_10s_pct": _fmt(gaps_by_cp["10s"][1], 2),
                "mean_gap_60s_pct": _fmt(gaps_by_cp["60s"][0], 2),
                "median_gap_60s_pct": _fmt(gaps_by_cp["60s"][1], 2),
                "max_gap_60s_pct": _fmt(gaps_by_cp["60s"][2], 2),
                "mean_gap_300s_pct": _fmt(gaps_by_cp["300s"][0], 2),
                "median_gap_300s_pct": _fmt(gaps_by_cp["300s"][1], 2),
                "max_gap_300s_pct": _fmt(gaps_by_cp["300s"][2], 2),
                "mean_sprint_gap_pct": _fmt(statistics.mean(sprint_gaps), 2) if sprint_gaps else "N/A",
                "median_sprint_gap_pct": _fmt(statistics.median(sprint_gaps), 2) if sprint_gaps else "N/A",
                "mean_max_budget_sat": round(statistics.mean(sats), 4),
                "n_with_tight90": sum(1 for r in rs if int(r["n_tight_90"]) > 0),
                "n_with_tight100": sum(1 for r in rs if int(r["n_tight_100"]) > 0),
                "zero_vol_budget_total": sum(int(r["zero_vol_budget_sum"]) for r in rs),
                "nonzero_vol_budget_total": sum(int(r["nonzero_vol_budget_sum"]) for r in rs),
                "mean_ecmp_pre_s": round(statistics.mean(pre_s), 4),
                "max_ecmp_pre_s": round(max(pre_s), 4),
                "mean_solve_s": round(statistics.mean(sol_s), 3),
                "max_solve_s": round(max(sol_s), 3),
                "mean_e2e_s": round(statistics.mean(e2e_s), 3),
                "max_e2e_s": round(max(e2e_s), 3),
                "max_rss_mb": round(max(rss), 2),
                "lex_vs_def_win": wins_def,
                "lex_vs_def_tie": ties_def,
                "lex_vs_def_loss": loss_def,
            })
    write_csv_checked(HERE / "summary_splits_1t.csv", out, overwrite=True)

    # Also compute pairwise cross-baseline 6dp lex comparison
    pairs = [("T2_TCG_Diag", "T3_SR_CGP"), ("T2_TCG_Diag", "SRLS"), ("T3_SR_CGP", "SRLS")]
    print("=== CROSS-BASELINE 6DP LEX ===")
    for gname in ["ALL_32", "setA_ALL_20", "setB_ALL_12", "setB_11_EXCL_SETB02"]:
        members = dict(groups)[gname]
        for a, b in pairs:
            w = t = l = 0
            for m in members:
                c, _ = lex_compare_6dp(lex_vecs[(m, a)], lex_vecs[(m, b)])
                if c < 0:
                    w += 1
                elif c > 0:
                    l += 1
                else:
                    t += 1
            print(f"{gname:22s} {a} vs {b}: W={w} T={t} L={l}")
    return out


def aggregate_other_tables() -> None:
    # 1) Compact probe
    cp_rows = read_csv_rows(RUNS / "main_04_t2_compact_6_1t" / "t2_compact_summary.csv")
    write_csv_checked(HERE / "summary_compact_probe.csv", cp_rows, overwrite=True)

    # 2) 8-thread setB-Dev paired comparison
    dev6 = ["setB-01", "setB-03", "setB-05", "setB-07", "setB-09", "setB-11"]
    m1 = {
        "T2_TCG_Diag": {r["instance"]: r for r in read_csv_rows(RUNS / "main_03_t2_tcg_32_1t" / "t2_tcg_summary.csv")},
        "T3_SR_CGP": {r["instance"]: r for r in read_csv_rows(RUNS / "main_02_t3_32_1t" / "t3_summary.csv")},
        "SRLS": {r["instance"]: r for r in read_csv_rows(RUNS / "main_05_srls_32_1t" / "srls_summary.csv")},
    }
    m8 = {
        "T2_TCG_Diag": {r["instance"]: r for r in read_csv_rows(RUNS / "ref_07_t2_8t" / "t2_tcg_summary.csv")},
        "T3_SR_CGP": {r["instance"]: r for r in read_csv_rows(RUNS / "ref_07_t3_8t" / "t3_summary.csv")},
        "SRLS": {r["instance"]: r for r in read_csv_rows(RUNS / "ref_07_srls_8t" / "srls_summary.csv")},
    }
    ref_rows = []
    for bl in ["T2_TCG_Diag", "T3_SR_CGP", "SRLS"]:
        for name in dev6:
            r1 = m1[bl][name]
            r8 = m8[bl][name]
            s1 = float(r1["solve_wall_s"])
            s8 = float(r8["solve_wall_s"])
            ref_rows.append({
                "baseline": bl,
                "instance": name,
                "mlu_1t": r1["peak_mlu_6dp"],
                "mlu_8t": r8["peak_mlu_6dp"],
                "mcf_lb_peak": r1["mcf_lb_peak"],
                "gap_1t_pct": r1["mcf_gap_pct"],
                "gap_8t_pct": r8["mcf_gap_pct"],
                "solve_1t_s": r1["solve_wall_s"],
                "solve_8t_s": r8["solve_wall_s"],
                "speedup_1t_over_8t": round(s1 / s8, 4) if s8 > 0 else 0.0,
                "status_1t": r1["status"],
                "status_8t": r8["status"],
                "budget_sat_1t": r1["max_budget_sat"],
                "budget_sat_8t": r8["max_budget_sat"],
                "rss_8t_mb": r8["peak_rss_mb"],
            })
    write_csv_checked(HERE / "summary_ref_8t_setb_dev.csv", ref_rows, overwrite=True)

    # 3) CommonGuard ablation on setB-01 + high-zero-traffic incidence across setB
    cg_rows = []
    pairs_cg = [
        ("T3_SR_CGP", "probe_02_t3_rest", "probe_02_cg_off_t3", "t3_summary.csv"),
        ("SRLS", "probe_02_srls_rest", "probe_02_cg_off_srls", "srls_summary.csv"),
    ]
    for bl, on_id, off_id, fn in pairs_cg:
        on_r = next(r for r in read_csv_rows(RUNS / on_id / fn) if r["instance"] == "setB-01")
        off_r = next(r for r in read_csv_rows(RUNS / off_id / fn) if r["instance"] == "setB-01")
        for label, rr, tl in [("ON", on_r, "65s"), ("OFF", off_r, "60s")]:
            cg_rows.append({
                "experiment": "setB-01_paired_ablation",
                "baseline": bl,
                "instance": "setB-01",
                "commonguard": label,
                "time_limit_tag": tl,
                "peak_mlu_6dp": rr["peak_mlu_6dp"],
                "mcf_gap_pct": rr["mcf_gap_pct"],
                "solve_wall_s": rr["solve_wall_s"],
                "zero_vol_budget_sum": rr["zero_vol_budget_sum"],
                "nonzero_vol_budget_sum": rr["nonzero_vol_budget_sum"],
                "max_budget_sat": rr["max_budget_sat"],
                "status": rr["status"],
            })
    # Also log the 4 high-zero-traffic setB instances (main 1t)
    for name in ["setB-01", "setB-05", "setB-10", "setB-12"]:
        for bl in ["T2_TCG_Diag", "T3_SR_CGP", "SRLS"]:
            rr = m1[bl][name]
            cg_rows.append({
                "experiment": "high_zero_traffic_main_1t",
                "baseline": bl,
                "instance": name,
                "commonguard": "ON",
                "time_limit_tag": "300s",
                "peak_mlu_6dp": rr["peak_mlu_6dp"],
                "mcf_gap_pct": rr["mcf_gap_pct"],
                "solve_wall_s": rr["solve_wall_s"],
                "zero_vol_budget_sum": rr["zero_vol_budget_sum"],
                "nonzero_vol_budget_sum": rr["nonzero_vol_budget_sum"],
                "max_budget_sat": rr["max_budget_sat"],
                "status": rr["status"],
            })
    write_csv_checked(HERE / "summary_commonguard.csv", cg_rows, overwrite=True)

    # 4) D(w) probe summary
    dw_rows = read_csv_rows(RUNS / "main_06_dw_probe_32" / "dw_probe_summary.csv")
    write_csv_checked(HERE / "summary_dw_probe.csv", dw_rows, overwrite=True)


def main() -> int:
    m_rows = aggregate_master_manifest()
    tot_cpu = sum(float(r["cpu_s"]) for r in m_rows)
    print(f"MANIFEST runs={len(m_rows)} total_cpu_s={tot_cpu:.2f} total_cpu_h={tot_cpu/3600.0:.4f}")
    main_rows, lex_vecs = aggregate_main_32_1t()
    print(f"MAIN_32_1T rows={len(main_rows)} (32x4 verified against sealed solutions)")
    split_rows = aggregate_splits(main_rows, lex_vecs)
    print(f"SPLITS rows={len(split_rows)}")
    aggregate_other_tables()
    dw_rows = read_csv_rows(HERE / "summary_dw_probe.csv")
    print("=== DW TOTALS BY BASELINE ===")
    for bl in ["T2_TCG_Diag", "T3_SR_CGP", "SRLS"]:
        rs = [r for r in dw_rows if r["baseline"] == bl]
        print(
            bl,
            "n=", len(rs),
            "ndef=", sum(int(r["nondefault_demands"]) for r in rs),
            "rew=", sum(int(r["rewritten_demands"]) for r in rs),
            "del_wp=", sum(int(r["deleted_waypoints_total"]) for r in rs),
            "cyc=", sum(int(r["cyclic_flow_demands"]) for r in rs),
            "zg=", sum(int(r["zero_gap_demands"]) for r in rs),
            "dk=", sum(int(r["delta_kappa_total"]) for r in rs),
            "wall_s=", round(sum(float(r["probe_wall_s"]) for r in rs), 2),
        )
    print("=== KEY SPLIT SUMMARY ===")
    for r in split_rows:
        if r["split_group"] in {"ALL_32", "setA_ALL_20", "setB_ALL_12", "setB_11_EXCL_SETB02", "setB_Dev_6", "setB_HeldOut_6", "setB_HeldOut_5_EXCL_SETB02"}:
            print(
                f"{r['split_group']:26s} {r['baseline']:11s} feas={r['feasible_count']}/{r['n_instances']} "
                f"to={r['timeout_count']} lt1_60={r['lt1pct_lb_60s']} "
                f"gap60(m/med/max)={r['mean_gap_60s_pct']}/{r['median_gap_60s_pct']}/{r['max_gap_60s_pct']} "
                f"gap300(m/med/max)={r['mean_gap_300s_pct']}/{r['median_gap_300s_pct']}/{r['max_gap_300s_pct']} "
                f"sat={r['mean_max_budget_sat']:.3f} e2e={r['mean_e2e_s']:.2f}s lexDef(W/T/L)={r['lex_vs_def_win']}/{r['lex_vs_def_tie']}/{r['lex_vs_def_loss']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
