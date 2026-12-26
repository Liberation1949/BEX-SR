"""Baseline 2B · T2 Compact STELA & CARLA probe (setA small/medium instances only)."""
from __future__ import annotations

import argparse
from itertools import pairwise
import time

import highspy as hp
import numpy as np

from core_ecmp import ECMPModel, warmup_numba
from evaluator import default_paths, evaluate_solution, lex_compare_6dp
from instances import load_instance, verify_shared_dataset
from ledger import CONFIG, Run, peak_rss_mb, require, rss_mb, save_solution_gz, write_csv_checked


def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in T2 Compact")


def _extract_paths(inst, active_demands, x_vals, var_map) -> list[list[tuple[int, ...]]]:
    paths = default_paths(inst)
    n = inst.n
    T = inst.horizon
    for d in active_demands:
        s, dst = inst.demands[d]
        for t in range(T):
            out_next: dict[int, list[int]] = {}
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    idx = var_map.get((d, t, i, j))
                    if idx is not None and x_vals[idx] > 0.5:
                        out_next.setdefault(i, []).append(j)
            cur = s
            p = [s]
            visited_segs = set()
            ok = True
            for _ in range(inst.K + 1):
                if cur == dst:
                    break
                nxt = out_next.get(cur)
                if not nxt:
                    ok = False
                    break
                v = nxt[0]
                if (cur, v) in visited_segs:
                    ok = False
                    break
                visited_segs.add((cur, v))
                p.append(v)
                cur = v
            if ok and cur == dst and len(p) - 1 <= inst.K:
                paths[d][t] = tuple(p)
    return paths


def solve_compact_variant(
    inst,
    ecmp: ECMPModel,
    variant: str,
    time_limit_s: float,
    rss_guard_gb: float,
    max_ranks: int = 5,
    commonguard: bool = True,
    n_threads: int = 1,
    mcf_lb_peak: float = 0.0,
) -> tuple[dict, list[list[tuple[int, ...]]] | None]:
    """Solve exact compact STELA or CARLA formulation over active demands (OR.pdf eqs. 1-4 + T2.pdf §6.4-6.5)."""
    require(variant in {"STELA", "CARLA"}, f"bad variant {variant}")
    t_solve0 = time.perf_counter()
    deadline = t_solve0 + time_limit_s

    n = inst.n
    T = inst.horizon
    active_demands = [
        d for d in range(inst.d_count)
        if not (commonguard and bool(np.all(inst.vol[:, d] == 0.0)))
    ]
    n_act = len(active_demands)
    n_pairs = n * (n - 1)
    n_x = n_act * T * n_pairs
    n_h = n_act * (T - 1) * n_pairs
    n_live_total = sum(len(inst.live_arcs[t]) for t in range(T))

    # Memory safety guard before allocating huge sparse arrays (matches HUST setA-04 ~1.47M vars ceiling)
    est_total_vars = n_x + n_h + n_live_total + 1
    if est_total_vars > 3_500_000:
        return {
            "instance": inst.name,
            "variant": variant,
            "status": "OOM_GUARD_PREBUILD",
            "feasible": "false",
            "n_vars_est": est_total_vars,
            "n_rows": 0,
            "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
            "build_s": 0.0,
            "solve_s": 0.0,
            "rank1_lp": 0.0,
            "rank1_ip": 0.0,
            "rank1_gap_pct": 0.0,
            "ranks_certified": 0,
            "best_peak_mlu_6dp": 0.0,
            "mcf_lb_peak": round(mcf_lb_peak, 8),
            "peak_rss_mb": round(peak_rss_mb(), 2),
        }, None

    t_b0 = time.perf_counter()
    # Precompute reachable ordered pairs (i, j) per period
    valid_pairs_t: list[list[tuple[int, int]]] = []
    pair_idx_t: list[dict[tuple[int, int], int]] = []
    for t in range(T):
        pg = ecmp.periods[t]
        vp = [(i, j) for i in range(n) for j in range(n) if i != j and pg.reach[i, j]]
        valid_pairs_t.append(vp)
        pair_idx_t.append({p: k for k, p in enumerate(vp)})

    # Build variable index map: x(d, t, i, j) then h(d, t, i, j) then lambda(t, a) then z
    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(n_threads)))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))

    # Collect rows incrementally:
    # 1) Flow conservation: n_act * T * n rows
    # 2) Max segments: n_act * T rows
    # 3) Load assembly: sum_t |A_t| rows  (sum r*v*x - cap*lambda == 0)
    # 4) Reconf abs: 2 * n_h rows  (h >= x_t - x_{t-1}, h >= x_{t-1} - x_t)
    # 5) Budget: T - 1 rows
    x_map: dict[tuple[int, int, int, int], int] = {}
    cur_var = 0
    for d in active_demands:
        for t in range(T):
            for (i, j) in valid_pairs_t[t]:
                x_map[(d, t, i, j)] = cur_var
                cur_var += 1
    n_x_actual = cur_var

    # Build h variables for segments existing in either t-1 or t
    h_entries: list[tuple[int, int, int, int, int | None, int | None]] = []
    for d in active_demands:
        for t in range(1, T):
            union_p = set(valid_pairs_t[t - 1]) | set(valid_pairs_t[t])
            for (i, j) in sorted(union_p):
                ix_prev = x_map.get((d, t - 1, i, j))
                ix_cur = x_map.get((d, t, i, j))
                h_entries.append((d, t, i, j, ix_prev, ix_cur))
    h_start = cur_var
    cur_var += len(h_entries)

    lam_map: dict[tuple[int, int], int] = {}
    lam_start = cur_var
    for t in range(T):
        for a in inst.live_arcs[t]:
            lam_map[(t, a)] = cur_var
            cur_var += 1
    z_var = cur_var
    cur_var += 1

    if rss_mb() > rss_guard_gb * 1024.0:
        return {
            "instance": inst.name,
            "variant": variant,
            "status": "OOM_GUARD_BUILD",
            "feasible": "false",
            "n_vars_est": cur_var,
            "n_rows": 0,
            "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
            "build_s": round(time.perf_counter() - t_b0, 5),
            "solve_s": 0.0,
            "rank1_lp": 0.0,
            "rank1_ip": 0.0,
            "rank1_gap_pct": 0.0,
            "ranks_certified": 0,
            "best_peak_mlu_6dp": 0.0,
            "mcf_lb_peak": round(mcf_lb_peak, 8),
            "peak_rss_mb": round(peak_rss_mb(), 2),
        }, None

    # Add all variables with empty matrix first, then add rows in chunks
    col_cost = np.zeros(cur_var, dtype=np.float64)
    col_cost[z_var] = 1.0
    col_lb = np.zeros(cur_var, dtype=np.float64)
    col_ub = np.ones(cur_var, dtype=np.float64)
    col_ub[lam_start:] = hp.kHighsInf
    _ok(h.addVars(cur_var, col_lb, col_ub))
    _ok(h.changeColsCost(cur_var, np.arange(cur_var, dtype=np.int32), col_cost))
    x_idx_arr = np.arange(0, n_x_actual, dtype=np.int32)
    _ok(h.changeColsIntegrality(n_x_actual, x_idx_arr, np.full(n_x_actual, hp.HighsVarType.kInteger, dtype=np.uint8)))

    r_lo: list[float] = []
    r_hi: list[float] = []
    r_starts: list[int] = []
    r_idx: list[int] = []
    r_val: list[float] = []

    def push_row(lo: float, hi: float, idxs: list[int], vals: list[float]) -> None:
        r_starts.append(len(r_idx))
        r_lo.append(lo)
        r_hi.append(hi)
        r_idx.extend(idxs)
        r_val.extend(vals)

    # 1) Flow conservation + 2) Max segments
    for d in active_demands:
        s, dst = inst.demands[d]
        for t in range(T):
            out_map: dict[int, list[int]] = {}
            in_map: dict[int, list[int]] = {}
            seg_vars: list[int] = []
            for (i, j) in valid_pairs_t[t]:
                xv = x_map[(d, t, i, j)]
                out_map.setdefault(i, []).append(xv)
                in_map.setdefault(j, []).append(xv)
                seg_vars.append(xv)
            for node in range(n):
                idxs = []
                vals = []
                for xv in out_map.get(node, ()):
                    idxs.append(xv)
                    vals.append(1.0)
                for xv in in_map.get(node, ()):
                    idxs.append(xv)
                    vals.append(-1.0)
                rhs = 1.0 if node == s else (-1.0 if node == dst else 0.0)
                if idxs or rhs != 0.0:
                    push_row(rhs, rhs, idxs, vals)
            push_row(-hp.kHighsInf, float(inst.K), seg_vars, [1.0] * len(seg_vars))
            if time.perf_counter() >= deadline or rss_mb() > rss_guard_gb * 1024.0:
                stat_s = "OOM_GUARD_BUILD" if rss_mb() > rss_guard_gb * 1024.0 else "TIMEOUT_BUILD"
                return {
                    "instance": inst.name,
                    "variant": variant,
                    "status": stat_s,
                    "feasible": "false",
                    "n_vars_est": cur_var,
                    "n_rows": len(r_lo),
                    "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
                    "build_s": round(time.perf_counter() - t_b0, 5),
                    "solve_s": 0.0,
                    "rank1_lp": 0.0,
                    "rank1_ip": 0.0,
                    "rank1_gap_pct": 0.0,
                    "ranks_certified": 0,
                    "best_peak_mlu_6dp": 0.0,
                    "mcf_lb_peak": round(mcf_lb_peak, 8),
                    "peak_rss_mb": round(peak_rss_mb(), 2),
                }, None

    # 3) Load assembly + MLU bounding (rank 1)
    for t in range(T):
        pos_d_t = [d for d in active_demands if inst.vol[t, d] > 0.0]
        for a in inst.live_arcs[t]:
            R = ecmp.get_arc_sensitivity_matrix(t, a)
            nz_i, nz_j = np.nonzero(R > 1e-15)
            cap_a = float(inst.cap[a])
            idxs = [lam_map[(t, a)]]
            vals = [-cap_a]
            if len(nz_i) > 0:
                for ii, jj in zip(nz_i.tolist(), nz_j.tolist()):
                    if ii == jj:
                        continue
                    r_val_ij = float(R[ii, jj])
                    for d in pos_d_t:
                        xv = x_map.get((d, t, ii, jj))
                        if xv is not None:
                            idxs.append(xv)
                            vals.append(r_val_ij * float(inst.vol[t, d]))
            push_row(-hp.kHighsInf, 0.0, idxs, vals)
            push_row(-hp.kHighsInf, 0.0, [lam_map[(t, a)], z_var], [1.0, -1.0])
            if time.perf_counter() >= deadline or rss_mb() > rss_guard_gb * 1024.0:
                stat_s = "OOM_GUARD_BUILD" if rss_mb() > rss_guard_gb * 1024.0 else "TIMEOUT_BUILD"
                return {
                    "instance": inst.name,
                    "variant": variant,
                    "status": stat_s,
                    "feasible": "false",
                    "n_vars_est": cur_var,
                    "n_rows": len(r_lo),
                    "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
                    "build_s": round(time.perf_counter() - t_b0, 5),
                    "solve_s": 0.0,
                    "rank1_lp": 0.0,
                    "rank1_ip": 0.0,
                    "rank1_gap_pct": 0.0,
                    "ranks_certified": 0,
                    "best_peak_mlu_6dp": 0.0,
                    "mcf_lb_peak": round(mcf_lb_peak, 8),
                    "peak_rss_mb": round(peak_rss_mb(), 2),
                }, None

    # 4) Reconf linearization + 5) Budgets
    bud_vars: list[list[int]] = [[] for _ in range(T)]
    for k, (d, t, i, j, ix_p, ix_c) in enumerate(h_entries):
        hv = h_start + k
        bud_vars[t].append(hv)
        if ix_p is not None and ix_c is not None:
            push_row(-hp.kHighsInf, 0.0, [ix_c, ix_p, hv], [1.0, -1.0, -1.0])
            push_row(-hp.kHighsInf, 0.0, [ix_p, ix_c, hv], [1.0, -1.0, -1.0])
        elif ix_c is not None:
            push_row(-hp.kHighsInf, 0.0, [ix_c, hv], [1.0, -1.0])
        elif ix_p is not None:
            push_row(-hp.kHighsInf, 0.0, [ix_p, hv], [1.0, -1.0])
    for t in range(1, T):
        push_row(-hp.kHighsInf, float(inst.budgets[t]), bud_vars[t], [1.0] * len(bud_vars[t]))

    _ok(h.addRows(len(r_lo), r_lo, r_hi, len(r_idx), r_starts, r_idx, r_val))
    n_rows_total = len(r_lo)
    build_s = time.perf_counter() - t_b0

    # Solve rank-1 LP relaxation briefly for LP-IP gap metric
    rank1_lp = 0.0
    rem = deadline - time.perf_counter()
    if rem > 0.5:
        _ok(h.changeColsIntegrality(n_x_actual, x_idx_arr, np.full(n_x_actual, hp.HighsVarType.kContinuous, dtype=np.uint8)))
        _ok(h.setOptionValue("time_limit", min(30.0, rem * 0.25) + h.getRunTime()))
        _ok(h.run())
        if h.getModelStatus() == hp.HighsModelStatus.kOptimal:
            rank1_lp = float(h.getObjectiveValue())
        _ok(h.changeColsIntegrality(n_x_actual, x_idx_arr, np.full(n_x_actual, hp.HighsVarType.kInteger, dtype=np.uint8)))

    # Solve rank-1 MILP
    rem = max(0.1, deadline - time.perf_counter())
    _ok(h.setOptionValue("mip_rel_gap", 1e-6))
    _ok(h.setOptionValue("time_limit", rem + h.getRunTime()))
    _ok(h.run())
    st1 = h.getModelStatus()
    info1 = h.getInfo()
    has_inc = info1.primal_solution_status == hp.SolutionStatus.kSolutionStatusFeasible

    best_paths: list[list[tuple[int, ...]]] | None = None
    best_ev = None
    rank1_ip = 0.0
    ranks_cert = 0
    lam_bars: list[float] = []
    lam_vars = [lam_map[(t, a)] for t in range(T) for a in inst.live_arcs[t]]
    n_lam = len(lam_vars)

    if has_inc:
        cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
        rank1_ip = float(cv[z_var])
        cand = _extract_paths(inst, active_demands, cv, x_map)
        ev = evaluate_solution(inst, ecmp, cand, return_full_vector=True)
        if ev["feasible"]:
            best_paths = cand
            best_ev = ev
            if st1 == hp.HighsModelStatus.kOptimal:
                ranks_cert = 1
                lam_bars.append(float(ev["peak_mlu"]))

    # Sequential lexicographic ranks k = 2..max_ranks if rank 1 certified optimal
    if ranks_cert == 1 and best_ev is not None and time.perf_counter() < deadline - 0.5:
        lam_bar_1 = lam_bars[0]
        # Freeze rank-1 global upper bound lambda(a,t) <= lam_bar_1
        for lv in lam_vars:
            _ok(h.changeColBounds(lv, 0.0, lam_bar_1))
        for k in range(2, min(max_ranks, n_lam) + 1):
            rem_k = deadline - time.perf_counter()
            if rem_k < 0.5:
                break
            if variant == "STELA":
                # T2.pdf §6.4: binary y^(k)_{a,t}, lambda - z - lam_bar_1 * y <= 0, sum y <= k - 1
                y_start = cur_var
                _ok(h.addVars(n_lam, np.zeros(n_lam), np.ones(n_lam)))
                y_idx = np.arange(y_start, y_start + n_lam, dtype=np.int32)
                _ok(h.changeColsIntegrality(n_lam, y_idx, np.full(n_lam, hp.HighsVarType.kInteger, dtype=np.uint8)))
                cur_var += n_lam
                rs, rl, rh, ri, rv = [], [], [], [], []
                for pos_l, lv in enumerate(lam_vars):
                    rs.append(len(ri))
                    rl.append(-hp.kHighsInf)
                    rh.append(0.0)
                    ri.extend([lv, z_var, y_start + pos_l])
                    rv.extend([1.0, -1.0, -lam_bar_1])
                rs.append(len(ri))
                rl.append(-hp.kHighsInf)
                rh.append(float(k - 1))
                ri.extend(list(range(y_start, y_start + n_lam)))
                rv.extend([1.0] * n_lam)
                _ok(h.addRows(len(rl), rl, rh, len(ri), rs, ri, rv))
                _ok(h.changeColBounds(z_var, 0.0, lam_bars[-1]))
                _ok(h.changeColCost(z_var, 1.0))
            else:
                # CARLA (T2.pdf §6.5): continuous u^(k)_{a,t} >= 0, min k*z + sum u^(k)
                u_start = cur_var
                _ok(h.addVars(n_lam, np.zeros(n_lam), np.full(n_lam, hp.kHighsInf)))
                cur_var += n_lam
                if k == 2:
                    _ok(h.changeColCost(z_var, float(k)))
                else:
                    _ok(h.changeColCost(z_var, float(k)))
                u_idx = np.arange(u_start, u_start + n_lam, dtype=np.int32)
                _ok(h.changeColsCost(n_lam, u_idx, np.ones(n_lam)))
                rs, rl, rh, ri, rv = [], [], [], [], []
                for pos_l, lv in enumerate(lam_vars):
                    rs.append(len(ri))
                    rl.append(-hp.kHighsInf)
                    rh.append(0.0)
                    ri.extend([lv, z_var, u_start + pos_l])
                    rv.extend([1.0, -1.0, -1.0])
                _ok(h.addRows(len(rl), rl, rh, len(ri), rs, ri, rv))
                _ok(h.changeColBounds(z_var, 0.0, lam_bars[-1]))

            _ok(h.setOptionValue("time_limit", rem_k + h.getRunTime()))
            _ok(h.run())
            stk = h.getModelStatus()
            if h.getInfo().primal_solution_status == hp.SolutionStatus.kSolutionStatusFeasible:
                cvk = np.asarray(h.getSolution().col_value, dtype=np.float64)
                cand_k = _extract_paths(inst, active_demands, cvk, x_map)
                evk = evaluate_solution(inst, ecmp, cand_k, return_full_vector=True)
                if evk["feasible"]:
                    cmp_lex, _ = lex_compare_6dp(evk["lex_vector_6dp"], best_ev["lex_vector_6dp"])
                    if cmp_lex < 0:
                        best_paths = cand_k
                        best_ev = evk
                if stk == hp.HighsModelStatus.kOptimal:
                    ranks_cert = k
                    sorted_loads = np.sort([float(cvk[lv]) for lv in lam_vars])[::-1]
                    lam_bar_k = float(sorted_loads[k - 1])
                    lam_bars.append(lam_bar_k)
                    if variant == "STELA":
                        # Freeze level k by fixing RHS constant and resetting objective role next iter
                        break_clean = False
                        # Replace z coefficient implicitly by freezing a new constraint block using fresh binaries?
                        # Actually easier: cap all previous level rows by adding new binary freeze row only if continuing
                        if k < min(max_ranks, n_lam):
                            fy_start = cur_var
                            _ok(h.addVars(n_lam, np.zeros(n_lam), np.ones(n_lam)))
                            fy_idx = np.arange(fy_start, fy_start + n_lam, dtype=np.int32)
                            _ok(h.changeColsIntegrality(n_lam, fy_idx, np.full(n_lam, hp.HighsVarType.kInteger, dtype=np.uint8)))
                            cur_var += n_lam
                            rs2, rl2, rh2, ri2, rv2 = [], [], [], [], []
                            for pos_l, lv in enumerate(lam_vars):
                                rs2.append(len(ri2))
                                rl2.append(-hp.kHighsInf)
                                rh2.append(lam_bar_k)
                                ri2.extend([lv, fy_start + pos_l])
                                rv2.extend([1.0, -(lam_bar_1 - lam_bar_k)])
                            rs2.append(len(ri2))
                            rl2.append(-hp.kHighsInf)
                            rh2.append(float(k - 1))
                            ri2.extend(list(range(fy_start, fy_start + n_lam)))
                            rv2.extend([1.0] * n_lam)
                            _ok(h.addRows(len(rl2), rl2, rh2, len(ri2), rs2, ri2, rv2))
                    else:
                        # CARLA freeze Theta_k <= sum(sorted_loads[:k]) + 1e-8 and zero out u^(k) cost
                        theta_k = float(np.sum(sorted_loads[:k]))
                        _ok(h.changeColsCost(n_lam, u_idx, np.zeros(n_lam)))
                        _ok(h.addRows(1, [-hp.kHighsInf], [theta_k + 1e-7], n_lam + 1, [0], [z_var] + list(range(u_start, u_start + n_lam)), [float(k)] + [1.0] * n_lam))
                else:
                    break
            else:
                break

    solve_s = time.perf_counter() - t_solve0
    status = "OPTIMAL_R1" if ranks_cert >= 1 else ("FEASIBLE_TIMEOUT" if best_ev is not None else "TIMEOUT_NO_FEAS")
    if ranks_cert >= max_ranks:
        status = f"OPTIMAL_R{ranks_cert}"
    r1_gap = (100.0 * (rank1_ip - rank1_lp) / rank1_lp) if (rank1_lp > 1e-12 and rank1_ip > 0) else 0.0

    return {
        "instance": inst.name,
        "variant": variant,
        "status": status,
        "feasible": "true" if best_ev is not None else "false",
        "n_vars_est": cur_var,
        "n_rows": n_rows_total,
        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
        "build_s": round(build_s, 5),
        "solve_s": round(solve_s, 5),
        "rank1_lp": round(rank1_lp, 8),
        "rank1_ip": round(rank1_ip, 8),
        "rank1_gap_pct": round(max(0.0, r1_gap), 4),
        "ranks_certified": ranks_cert,
        "best_peak_mlu_6dp": round(best_ev["peak_mlu_6dp"], 6) if best_ev is not None else 0.0,
        "mcf_lb_peak": round(mcf_lb_peak, 8),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }, best_paths


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--instances", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", default=["STELA", "CARLA"])
    parser.add_argument("--time-limit", type=float, default=float(CONFIG["main_time_limit_s"]))
    parser.add_argument("--max-ranks", type=int, default=5)
    parser.add_argument("--or-run-dir", default=None)
    args = parser.parse_args()

    jit_s = warmup_numba()
    digest, _ = verify_shared_dataset()
    names = args.instances if args.instances else list(CONFIG["compact_probe_instances"])

    mcf_map = {}
    if args.or_run_dir:
        from pathlib import Path
        from ledger import read_csv_rows
        p = Path(args.or_run_dir) / "or_summary.csv"
        if p.is_file():
            mcf_map = {r["instance"]: float(r["mcf_lb_peak"]) for r in read_csv_rows(p)}

    run = Run(
        run_id=args.run_id,
        paper_id="T2",
        implementation_source="REIMPLEMENTED",
        parity_tier="P2",
        validity_scope=f"REGIME_SUBSET:compact_probe_{','.join(names)}",
        statistical_unit="instance_x_variant",
        n_threads=1,
        commonguard=True,
        instrumentation_mode="Clean+LightweightTiming",
        reused_from_library=True,
        shared_asset_digest=digest,
        sources=["instances.py", "core_ecmp.py", "evaluator.py", "baseline_t2_compact.py"],
        extra_config={"instances": names, "variants": args.variants, "time_limit_s": args.time_limit, "max_ranks": args.max_ranks},
    )

    def action(r: Run) -> None:
        rows = []
        sol_dir = r.out / "solutions"
        sol_dir.mkdir(exist_ok=True)
        for name in names:
            inst = load_instance(name)
            ecmp = ECMPModel(inst)
            for var in args.variants:
                if r.cpu_total_remaining() < 300.0:
                    r.log(f"CPU_HARD_CAP reached before {name} {var}")
                    r.partial = True
                    break
                srow, paths = solve_compact_variant(
                    inst,
                    ecmp,
                    var,
                    time_limit_s=args.time_limit,
                    rss_guard_gb=float(CONFIG["compact_rss_guard_gb"]),
                    max_ranks=args.max_ranks,
                    commonguard=True,
                    n_threads=1,
                    mcf_lb_peak=mcf_map.get(name, 0.0),
                )
                rows.append(srow)
                if paths is not None:
                    save_solution_gz(sol_dir / f"{name}_T2_{var}.json.gz", name, paths)
                r.log(
                    f"T2_COMPACT {name} {var} status={srow['status']} vars={srow['n_vars_est']} "
                    f"build={srow['build_s']:.2f}s solve={srow['solve_s']:.2f}s "
                    f"r1_mlu={srow['best_peak_mlu_6dp']} ranks={srow['ranks_certified']} rss={srow['peak_rss_mb']:.1f}MB"
                )
            ecmp.clear_caches()
            del ecmp
        write_csv_checked(r.out / "t2_compact_summary.csv", rows)

    return run.execute(action, jit_warmup_s=jit_s)


if __name__ == "__main__":
    raise SystemExit(main())
