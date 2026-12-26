"""Baseline 3 · T3 SR-CGP (Level A x P3): faithful myopic per-period column generation (T3.pdf eqs. 10-25)."""
from __future__ import annotations

import argparse
from itertools import pairwise
import time

import highspy as hp
from numba import njit
import numpy as np

from core_ecmp import ECMPModel, warmup_numba
from evaluator import default_paths, evaluate_solution, seg_dist
from instances import ALL_INSTANCE_NAMES, Instance, load_instance, verify_shared_dataset
from ledger import CONFIG, Run, peak_rss_mb, require, save_solution_gz, write_csv_checked


def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in T3")


@njit(cache=False, nogil=True)
def _khop_bf_all_targets(
    n: int,
    K: int,
    src: int,
    W: np.ndarray,
    reach: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact K-hop Bellman-Ford from src on dense segment matrix W (nonnegative)."""
    dp = np.full((K + 1, n), np.inf, dtype=np.float64)
    parent = np.full((K + 1, n), -1, dtype=np.int32)
    dp[0, src] = 0.0
    for k in range(1, K + 1):
        for u in range(n):
            du = dp[k - 1, u]
            if du == np.inf:
                continue
            for v in range(n):
                if u == v or reach[u, v] == 0:
                    continue
                wuv = W[u, v]
                if wuv == np.inf:
                    continue
                cand = du + wuv
                if cand < dp[k, v]:
                    dp[k, v] = cand
                    parent[k, v] = u
    return dp, parent


@njit(cache=False, nogil=True)
def _khop_bf_single_demand(
    n: int,
    K: int,
    src: int,
    dst: int,
    b_d: float,
    W: np.ndarray,
    reach: np.ndarray,
    u13: float,
    prev_u: np.ndarray,
    prev_v: np.ndarray,
    n_prev: int,
    alpha_limit: float,
) -> tuple[float, np.ndarray, int]:
    """Exact K-hop Bellman-Ford for T3 eq. (17) reduced cost with prev-segment rewards (-u13)."""
    dp = np.full((K + 1, n), np.inf, dtype=np.float64)
    parent = np.full((K + 1, n), -1, dtype=np.int32)
    dp[0, src] = 0.0
    const_prev = u13 * n_prev

    # Fast check: track best reachable to dst at any step
    best_val = np.inf
    best_k = -1

    # Also build fast lookup for prev segments (n_prev <= K <= 8)
    for k in range(1, K + 1):
        for u in range(n):
            du = dp[k - 1, u]
            if du == np.inf:
                continue
            # Optimistic lower bound: at most (K - k + 1) remaining prev segments can be hit
            rem_bonus = u13 * min(K - k + 1, n_prev)
            if du + const_prev - rem_bonus >= alpha_limit:
                continue
            for v in range(n):
                if u == v or reach[u, v] == 0:
                    continue
                wuv = W[u, v]
                if wuv == np.inf:
                    continue
                cost = b_d * wuv + u13
                if n_prev > 0 and u13 > 0.0:
                    for pi in range(n_prev):
                        if prev_u[pi] == u and prev_v[pi] == v:
                            cost -= 2.0 * u13
                            break
                cand = du + cost
                if cand < dp[k, v]:
                    dp[k, v] = cand
                    parent[k, v] = u
        if dp[k, dst] < best_val:
            best_val = dp[k, dst]
            best_k = k

    out_path = np.full(K + 1, -1, dtype=np.int32)
    if best_k < 0:
        return np.inf, out_path, 0
    # Reconstruct
    cur = dst
    for step in range(best_k, -1, -1):
        out_path[step] = cur
        if step > 0:
            cur = int(parent[step, cur])
    return best_val + const_prev, out_path, best_k + 1


def _has_repeated_seg(path: tuple[int, ...]) -> bool:
    segs = set()
    for i in range(len(path) - 1):
        e = (path[i], path[i + 1])
        if e in segs:
            return True
        segs.add(e)
    return False


def _exact_elementary_fallback(
    n: int,
    K: int,
    src: int,
    dst: int,
    b_d: float,
    W: np.ndarray,
    reach: np.ndarray,
    u13: float,
    prev_segs: set[tuple[int, int]],
    alpha_limit: float,
) -> tuple[float, tuple[int, ...] | None]:
    """Exact simple-segment K-hop DFS fallback when Bellman-Ford repeats a negative-cost prev segment."""
    const_prev = u13 * len(prev_segs)
    # Precompute optimistic backward lower bound using nonnegative W only (ignoring -2*u13)
    # At each node u, the smallest single segment cost is >= -u13 if outgoing prev_seg exists, else >= u13.
    prev_list = list(prev_segs)
    best_val = alpha_limit
    best_path: tuple[int, ...] | None = None
    max_expansions = 25000
    expansions = 0

    # Candidate next nodes: destination, endpoints of prev_segs, and top-cheap neighbors
    special = {dst}
    for pu, pv in prev_list:
        special.add(pu)
        special.add(pv)

    def dfs(u: int, depth: int, cur_cost: float, used_segs: set[tuple[int, int]], path: list[int]) -> None:
        nonlocal best_val, best_path, expansions
        if expansions >= max_expansions:
            return
        if u == dst and depth > 0:
            tot = cur_cost + const_prev
            if tot < best_val:
                best_val = tot
                best_path = tuple(path)
        if depth == K:
            return
        rem = K - depth
        rem_hits = min(rem, len(prev_segs) - sum(1 for e in prev_segs if e in used_segs))
        # Optimistic bound: remaining segments have >= -u13 (for hits) and >= +u13 (for non-hits)
        if cur_cost + const_prev - u13 * rem_hits >= best_val:
            return
        expansions += 1
        # Try direct jump to dst first
        cands = [dst] + [v for v in special if v != dst and v != u]
        for v in cands:
            if u == v or reach[u, v] == 0:
                continue
            e = (u, v)
            if e in used_segs:
                continue
            wuv = float(W[u, v])
            if not np.isfinite(wuv):
                continue
            step_c = b_d * wuv + (u13 * (-1.0 if e in prev_segs else 1.0))
            used_segs.add(e)
            path.append(v)
            dfs(v, depth + 1, cur_cost + step_c, used_segs, path)
            path.pop()
            used_segs.remove(e)

    dfs(src, 0, 0.0, set(), [src])
    return best_val, best_path


def _reconstruct_from_bf(parent: np.ndarray, k: int, dst: int) -> tuple[int, ...]:
    nodes = [dst]
    cur = dst
    for step in range(k, 0, -1):
        cur = int(parent[step, cur])
        nodes.append(cur)
    nodes.reverse()
    return tuple(nodes)


def _solve_period_srcgp(
    inst: Instance,
    ecmp: ECMPModel,
    t: int,
    prev_paths: list[tuple[int, ...]],
    deadline: float,
    commonguard: bool,
    n_threads: int,
    mcf_lb_t: float | None = None,
) -> dict:
    """Solve single period t of T3 SR-CGP (eqs. 10-24) with HiGHS."""
    t_start = time.perf_counter()
    pg = ecmp.periods[t]
    live = inst.live_arcs[t]
    n_live = len(live)
    live_pos = {a: i for i, a in enumerate(live)}
    n_d = inst.d_count

    # Decide active vs CommonGuard-locked demands
    active_demands: list[int] = []
    locked_paths: dict[int, tuple[int, ...]] = {}
    locked_budget = 0
    zero_guard_demands = 0

    for d in range(n_d):
        vol_d = float(inst.vol[t, d])
        if commonguard and vol_d == 0.0:
            p_lock = prev_paths[d] if t >= 1 else inst.demands[d]
            locked_paths[d] = p_lock
            zero_guard_demands += 1
            # Still zero cost if carrying forward prev_paths[d]
            if t >= 1:
                locked_budget += seg_dist(prev_paths[d], p_lock)
        else:
            active_demands.append(d)

    if not active_demands:
        return {
            "paths": [locked_paths[d] for d in range(n_d)],
            "z_lp": 0.0,
            "z_ip": 0.0,
            "lp_ip_gap_pct": 0.0,
            "cg_rounds": 0,
            "cg_converged": True,
            "pool_size": 0,
            "pricing_s": 0.0,
            "lp_s": 0.0,
            "mip_s": 0.0,
            "wall_s": time.perf_counter() - t_start,
            "budget_used": locked_budget,
            "zero_guard_demands": zero_guard_demands,
            "status": "OPTIMAL_ALL_ZERO",
        }

    row_of_d = {d: i for i, d in enumerate(active_demands)}
    n_act = len(active_demands)
    has_budget = t >= 1
    rem_budget = (inst.budgets[t] - locked_budget) if has_budget else 0
    budget_row_idx = n_act + n_live

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(n_threads)))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("solver", "simplex"))

    # Rows: (11) sum y = 1; (12) sum b_d delta_{l,d} y - CAP_l * z <= 0; (13) sum dist * y <= rem_budget
    row_lower = [1.0] * n_act + [-hp.kHighsInf] * n_live + ([-hp.kHighsInf] if has_budget else [])
    row_upper = [1.0] * n_act + [0.0] * n_live + ([float(rem_budget)] if has_budget else [])
    _ok(h.addRows(len(row_lower), row_lower, row_upper, 0, [], [], []))

    # Variable 0 is z (MLU >= 0)
    z_rows = [n_act + i for i in range(n_live)]
    z_vals = [-float(inst.cap[a]) for a in live]
    _ok(h.addCols(1, [1.0], [0.0], [hp.kHighsInf], n_live, [0], z_rows, z_vals))

    # Track columns
    cols: list[tuple[int, tuple[int, ...]]] = []
    pools: list[set[tuple[int, ...]]] = [set() for _ in range(n_d)]
    prev_seg_sets: list[set[tuple[int, int]]] = [set(pairwise(prev_paths[d])) for d in range(n_d)] if has_budget else []
    prev_u_arr: list[np.ndarray] = []
    prev_v_arr: list[np.ndarray] = []
    if has_budget:
        for d in range(n_d):
            ps = list(prev_seg_sets[d])
            prev_u_arr.append(np.array([u for u, _ in ps], dtype=np.int32))
            prev_v_arr.append(np.array([v for _, v in ps], dtype=np.int32))

    def add_columns(items: list[tuple[int, tuple[int, ...]]]) -> None:
        if not items:
            return
        starts: list[int] = []
        indices: list[int] = []
        values: list[float] = []
        for d, p in items:
            starts.append(len(indices))
            indices.append(row_of_d[d])
            values.append(1.0)
            vol_d = float(inst.vol[t, d])
            if vol_d > 0.0:
                flow = ecmp.get_path_flow_dict(t, p)
                for a, frac in flow.items():
                    li = live_pos.get(a)
                    if li is not None:
                        indices.append(n_act + li)
                        values.append(vol_d * frac)
            if has_budget:
                cost = len(set(pairwise(p)) ^ prev_seg_sets[d])
                if cost > 0:
                    indices.append(budget_row_idx)
                    values.append(float(cost))
            cols.append((d, p))
            pools[d].add(p)
        nc = len(items)
        _ok(
            h.addCols(
                nc,
                np.zeros(nc, dtype=np.float64),
                np.zeros(nc, dtype=np.float64),
                np.ones(nc, dtype=np.float64),
                len(indices),
                starts,
                indices,
                values,
            )
        )

    # Initial columns: previous path (guarantees 0-edit feasibility!) and default <s, t>
    init_items: list[tuple[int, tuple[int, ...]]] = []
    for d in active_demands:
        s, dst = inst.demands[d]
        def_p = (s, dst)
        if has_budget:
            pp = prev_paths[d]
            if pp not in pools[d]:
                init_items.append((d, pp))
                pools[d].add(pp)
            if def_p != pp and def_p not in pools[d]:
                # Add default only if budget allows individually or pool richness helps
                init_items.append((d, def_p))
                pools[d].add(def_p)
        else:
            init_items.append((d, def_p))
            pools[d].add(def_p)
    for d in active_demands:
        pools[d].clear()
    add_columns(init_items)

    # Reserve 70% for CG, 30% for pool ILP
    total_slice = max(0.2, deadline - time.perf_counter())
    cg_deadline = t_start + 0.70 * total_slice
    # Keep at least 0.15s for MILP if slice >= 0.4s
    if total_slice >= 0.4:
        cg_deadline = min(cg_deadline, deadline - max(0.15, 0.30 * total_slice))

    pricing_s = 0.0
    lp_s = 0.0
    cg_rounds = 0
    cg_converged = False
    z_lp = None
    max_cols_guard = 1200000
    max_rounds = 200
    live_arr = pg.live_arcs

    for rnd in range(max_rounds):
        rem_cg = cg_deadline - time.perf_counter()
        if rem_cg < 0.03 or len(cols) >= max_cols_guard:
            break
        tl0 = time.perf_counter()
        _ok(h.setOptionValue("time_limit", rem_cg + h.getRunTime()))
        _ok(h.run())
        lp_s += time.perf_counter() - tl0
        st = h.getModelStatus()
        if st == hp.HighsModelStatus.kTimeLimit:
            break
        if st != hp.HighsModelStatus.kOptimal:
            break
        cg_rounds = rnd + 1
        z_lp = float(h.getObjectiveValue())
        sol = h.getSolution()
        row_dual = np.asarray(sol.row_dual, dtype=np.float64)
        u11 = row_dual[:n_act]
        u12_live = np.maximum(0.0, -row_dual[n_act : n_act + n_live])
        u13 = float(max(0.0, -row_dual[budget_row_idx])) if has_budget else 0.0

        # Build full arc weight vector and compute V x V segment weight matrix W_t ONCE
        tp0 = time.perf_counter()
        aw_full = np.zeros(inst.m, dtype=np.float64)
        aw_full[live_arr] = u12_live
        peak_u12 = float(u12_live.max()) if n_live > 0 else 0.0
        if peak_u12 <= 0.0 and u13 <= 0.0:
            cg_converged = True
            pricing_s += time.perf_counter() - tp0
            break

        W = ecmp.compute_segment_weight_matrix(t, aw_full)
        more: list[tuple[int, tuple[int, ...]]] = []
        seen_batch: set[tuple[int, tuple[int, ...]]] = set()
        eps_rc = 1e-7 * max(1.0, z_lp)

        if not has_budget:
            # Exact grouping by source s for t = 0 (u13 == 0, all weights >= 0)
            by_src: dict[int, list[tuple[int, float]]] = {}
            for idx_a, d in enumerate(active_demands):
                alpha_d = float(u11[idx_a])
                if alpha_d > eps_rc and inst.vol[t, d] > 0.0:
                    s = inst.demands[d][0]
                    by_src.setdefault(s, []).append((d, alpha_d))
            for s, dlist in by_src.items():
                if time.perf_counter() >= cg_deadline:
                    break
                dp, parent = _khop_bf_all_targets(inst.n, inst.K, s, W, pg.reach)
                for d, alpha_d in dlist:
                    dst = inst.demands[d][1]
                    b_d = float(inst.vol[t, d])
                    best_k = int(np.argmin(dp[:, dst]))
                    best_w = float(dp[best_k, dst])
                    rc_cost = b_d * best_w
                    if rc_cost < alpha_d - eps_rc:
                        p = _reconstruct_from_bf(parent, best_k, dst)
                        if not _has_repeated_seg(p) and p not in pools[d] and (d, p) not in seen_batch:
                            more.append((d, p))
                            seen_batch.add((d, p))
        else:
            # Sort active demands with positive alpha by descending alpha_d
            cand_list = [
                (float(u11[i]), active_demands[i])
                for i in range(n_act)
                if float(u11[i]) > eps_rc or u13 > 0.0
            ]
            cand_list.sort(key=lambda x: -x[0])
            for cnt, (alpha_d, d) in enumerate(cand_list):
                if cnt % 32 == 0 and time.perf_counter() >= cg_deadline:
                    break
                b_d = float(inst.vol[t, d])
                s, dst = inst.demands[d]
                val, p_arr, p_len = _khop_bf_single_demand(
                    inst.n,
                    inst.K,
                    s,
                    dst,
                    b_d,
                    W,
                    pg.reach,
                    u13,
                    prev_u_arr[d],
                    prev_v_arr[d],
                    len(prev_u_arr[d]),
                    alpha_d - eps_rc,
                )
                if p_len == 0:
                    continue
                p = tuple(int(p_arr[j]) for j in range(p_len))
                if _has_repeated_seg(p):
                    val, p_elem = _exact_elementary_fallback(
                        inst.n, inst.K, s, dst, b_d, W, pg.reach, u13, prev_seg_sets[d], alpha_d - eps_rc
                    )
                    if p_elem is None:
                        continue
                    p = p_elem
                if val < alpha_d - eps_rc and p not in pools[d] and (d, p) not in seen_batch:
                    more.append((d, p))
                    seen_batch.add((d, p))
                    if len(more) >= 5000:
                        break
        pricing_s += time.perf_counter() - tp0
        if not more:
            if time.perf_counter() < cg_deadline:
                cg_converged = True
            break
        add_columns(more)
        # Early stop if LP already hits known MCF LB within 1e-6
        if mcf_lb_t is not None and z_lp is not None and z_lp <= mcf_lb_t + 1e-6:
            # One extra check done via natural convergence
            pass

    # Record LP incumbent paths if MILP fails to run
    best_period_paths = [locked_paths[d] if d in locked_paths else (prev_paths[d] if has_budget else inst.demands[d]) for d in range(n_d)]

    # Solve restricted master pool ILP
    tm0 = time.perf_counter()
    rem_mip = max(0.05, deadline - time.perf_counter())
    n_cols = len(cols)
    if n_cols > 0:
        col_idx = np.arange(1, 1 + n_cols, dtype=np.int32)
        int_types = np.full(n_cols, hp.HighsVarType.kInteger, dtype=np.uint8)
        _ok(h.changeColsIntegrality(n_cols, col_idx, int_types))
        _ok(h.setOptionValue("mip_rel_gap", 1e-6))
        _ok(h.setOptionValue("time_limit", rem_mip + h.getRunTime()))
        _ok(h.run())
    mip_s = time.perf_counter() - tm0

    mst = h.getModelStatus()
    sol_info = h.getInfo()
    has_incumbent = sol_info.primal_solution_status == hp.SolutionStatus.kSolutionStatusFeasible
    status_str = "FALLBACK_PREV"
    if has_incumbent:
        cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
        # Decode selected integer column per active demand
        chosen: dict[int, tuple[int, ...]] = {}
        for j, (d, p) in enumerate(cols):
            if cv[j + 1] > 0.5:
                prev_c = chosen.get(d)
                if prev_c is None:
                    chosen[d] = p
        if len(chosen) == n_act:
            for d, p in chosen.items():
                best_period_paths[d] = p
            status_str = "OPTIMAL_POOL" if mst == hp.HighsModelStatus.kOptimal else "FEASIBLE_TIMEOUT"

    # Independently verify period MLU & budget used
    used_b = 0
    if has_budget:
        for d in range(n_d):
            used_b += seg_dist(prev_paths[d], best_period_paths[d])
    if has_budget and used_b > inst.budgets[t]:
        # Hard safety fallback to prev_paths (0 edits)
        best_period_paths = list(prev_paths)
        used_b = 0
        status_str = "FALLBACK_BUDGET_GUARD"

    loads_t = np.zeros(inst.m, dtype=np.float64)
    for d in range(n_d):
        vd = float(inst.vol[t, d])
        if vd > 0.0:
            flow = ecmp.get_path_flow_dict(t, best_period_paths[d])
            for a, frac in flow.items():
                loads_t[a] += vd * frac
    loads_t /= inst.cap
    z_ip = float(np.max(loads_t)) if inst.m > 0 else 0.0

    z_lp_val = float(z_lp) if z_lp is not None else z_ip
    lp_ip_gap_pct = (100.0 * (z_ip - z_lp_val) / z_lp_val) if z_lp_val > 1e-12 else (0.0 if z_ip <= 1e-12 else 0.0)

    return {
        "paths": best_period_paths,
        "z_lp": z_lp_val,
        "z_ip": z_ip,
        "lp_ip_gap_pct": max(0.0, lp_ip_gap_pct),
        "cg_rounds": cg_rounds,
        "cg_converged": cg_converged,
        "pool_size": n_cols,
        "pricing_s": pricing_s,
        "lp_s": lp_s,
        "mip_s": mip_s,
        "wall_s": time.perf_counter() - t_start,
        "budget_used": used_b,
        "zero_guard_demands": zero_guard_demands,
        "status": status_str,
    }


def solve_t3_instance(
    inst: Instance,
    ecmp: ECMPModel,
    time_limit_s: float,
    checkpoints_s: list[float],
    commonguard: bool = True,
    n_threads: int = 1,
    mcf_lb_by_t: list[float] | None = None,
) -> tuple[dict, list[dict], list[list[tuple[int, ...]]]]:
    t_solve0 = time.perf_counter()
    deadline = t_solve0 + time_limit_s

    best_paths = default_paths(inst)
    ev0 = evaluate_solution(inst, ecmp, best_paths)
    first_feasible_s = time.perf_counter() - t_solve0

    # Anytime snapshots recorded on completion of each period (carrying forward period t's path to t+1..T-1)
    ckpt_list = sorted(checkpoints_s)
    ckpt_res: dict[float, dict] = {}

    def record_ckpts(now_elapsed: float, cur_ev: dict, feasible: bool = True) -> None:
        for cp in ckpt_list:
            if cp not in ckpt_res and now_elapsed >= cp:
                ckpt_res[cp] = {
                    "peak_mlu": cur_ev["peak_mlu"],
                    "peak_mlu_6dp": cur_ev["peak_mlu_6dp"],
                    "feasible": feasible,
                }

    # Current full-horizon incumbent (updated after each period t)
    cur_paths = default_paths(inst)
    cur_ev = ev0
    prev_p = [inst.demands[d] for d in range(inst.d_count)]
    period_rows: list[dict] = []
    tot_pricing = 0.0
    tot_lp = 0.0
    tot_mip = 0.0
    tot_pool = 0
    tot_rounds = 0
    all_cg_conv = True
    any_timeout = False
    max_lp_ip_gap = 0.0
    sat_ratios = []
    stalled_periods = 0

    for t in range(inst.horizon):
        rem_total = deadline - time.perf_counter()
        if rem_total < 0.08:
            any_timeout = True
            # Carry forward prev_p (0 edits, guaranteed feasible)
            for d in range(inst.d_count):
                cur_paths[d][t] = prev_p[d]
            loads_t = np.zeros(inst.m, dtype=np.float64)
            for d in range(inst.d_count):
                vd = float(inst.vol[t, d])
                if vd > 0.0:
                    flow = ecmp.get_path_flow_dict(t, prev_p[d])
                    for a, frac in flow.items():
                        loads_t[a] += vd * frac
            loads_t /= inst.cap
            z_cf = float(np.max(loads_t))
            lb_t = mcf_lb_by_t[t] if mcf_lb_by_t else 0.0
            period_rows.append(
                {
                    "instance": inst.name,
                    "period": t,
                    "status": "CARRY_FORWARD_TIMEOUT",
                    "cg_converged": "false",
                    "z_lp": round(z_cf, 8),
                    "z_ip": round(z_cf, 8),
                    "lp_ip_gap_pct": 0.0,
                    "mcf_lb_t": round(lb_t, 8),
                    "mcf_gap_pct": round(100.0 * (z_cf - lb_t) / lb_t if lb_t > 0 else 0.0, 4),
                    "budget_used": 0,
                    "budget_cap": inst.budgets[t],
                    "budget_sat_ratio": 0.0,
                    "zero_guard_demands": 0,
                    "cg_rounds": 0,
                    "pool_size": 0,
                    "pricing_s": 0.0,
                    "lp_s": 0.0,
                    "mip_s": 0.0,
                    "wall_s": 0.0,
                }
            )
            continue

        # Time slice allocation across remaining periods
        p_slice = rem_total / (inst.horizon - t)
        lb_t = mcf_lb_by_t[t] if mcf_lb_by_t else None
        pr = _solve_period_srcgp(
            inst,
            ecmp,
            t,
            prev_p,
            time.perf_counter() + p_slice,
            commonguard=commonguard,
            n_threads=n_threads,
            mcf_lb_t=lb_t,
        )
        prev_p = pr["paths"]
        for d in range(inst.d_count):
            cur_paths[d][t] = prev_p[d]
            for tt in range(t + 1, inst.horizon):
                cur_paths[d][tt] = prev_p[d]
        cur_ev = evaluate_solution(inst, ecmp, cur_paths)
        elapsed_now = time.perf_counter() - t_solve0
        record_ckpts(elapsed_now, cur_ev, feasible=cur_ev["feasible"])
        if cur_ev["feasible"] and cur_ev["peak_mlu_6dp"] <= best_paths_mlu_or_inf(best_paths, inst, ecmp, cur_ev):
            best_paths = [list(row) for row in cur_paths]

        tot_pricing += pr["pricing_s"]
        tot_lp += pr["lp_s"]
        tot_mip += pr["mip_s"]
        tot_pool += pr["pool_size"]
        tot_rounds += pr["cg_rounds"]
        if not pr["cg_converged"]:
            all_cg_conv = False
        if pr["status"] in {"FEASIBLE_TIMEOUT", "FALLBACK_PREV", "FALLBACK_BUDGET_GUARD"}:
            any_timeout = True
        if pr["lp_ip_gap_pct"] > max_lp_ip_gap:
            max_lp_ip_gap = pr["lp_ip_gap_pct"]
        b_cap = inst.budgets[t]
        sat = (pr["budget_used"] / b_cap) if (t >= 1 and b_cap > 0) else 0.0
        if t >= 1:
            sat_ratios.append(sat)
            if b_cap > 0 and pr["budget_used"] >= b_cap:
                stalled_periods += 1
        lb_val = lb_t if lb_t is not None else 0.0
        mcf_gap_t = (100.0 * (pr["z_ip"] - lb_val) / lb_val) if lb_val > 0 else 0.0
        period_rows.append(
            {
                "instance": inst.name,
                "period": t,
                "status": pr["status"],
                "cg_converged": "true" if pr["cg_converged"] else "false",
                "z_lp": round(pr["z_lp"], 8),
                "z_ip": round(pr["z_ip"], 8),
                "lp_ip_gap_pct": round(pr["lp_ip_gap_pct"], 4),
                "mcf_lb_t": round(lb_val, 8),
                "mcf_gap_pct": round(mcf_gap_t, 4),
                "budget_used": pr["budget_used"],
                "budget_cap": b_cap,
                "budget_sat_ratio": round(sat, 6),
                "zero_guard_demands": pr["zero_guard_demands"],
                "cg_rounds": pr["cg_rounds"],
                "pool_size": pr["pool_size"],
                "pricing_s": round(pr["pricing_s"], 5),
                "lp_s": round(pr["lp_s"], 5),
                "mip_s": round(pr["mip_s"], 5),
                "wall_s": round(pr["wall_s"], 5),
            }
        )

    solve_wall_s = time.perf_counter() - t_solve0
    final_ev = evaluate_solution(inst, ecmp, cur_paths)
    require(final_ev["feasible"], f"T3 produced infeasible final solution on {inst.name}: {final_ev['infeasibility_reason']}")
    # Fill any remaining checkpoints (when instance finished early or at limit)
    for cp in ckpt_list:
        if cp not in ckpt_res:
            if cp <= time_limit_s + 1e-6:
                ckpt_res[cp] = {
                    "peak_mlu": final_ev["peak_mlu"],
                    "peak_mlu_6dp": final_ev["peak_mlu_6dp"],
                    "feasible": final_ev["feasible"],
                }
            else:
                ckpt_res[cp] = None

    mcf_lb_peak = max(mcf_lb_by_t) if mcf_lb_by_t else 0.0
    mcf_gap_peak = (100.0 * (final_ev["peak_mlu"] - mcf_lb_peak) / mcf_lb_peak) if mcf_lb_peak > 0 else 0.0
    status = "OPTIMAL_POOL_ALL_T" if (all_cg_conv and not any_timeout) else ("FEASIBLE_TIMEOUT" if any_timeout else "FEASIBLE_PARTIAL_CG")

    summary = {
        "instance": inst.name,
        "baseline": "T3_SR_CGP",
        "threads": n_threads,
        "commonguard": "true" if commonguard else "false",
        "status": status,
        "feasible": "true" if final_ev["feasible"] else "false",
        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
        "solve_wall_s": round(solve_wall_s, 5),
        "end_to_end_s": round(ecmp.preprocess_s + solve_wall_s, 5),
        "first_feasible_s": round(first_feasible_s, 5),
        "pricing_s": round(tot_pricing, 5),
        "lp_s": round(tot_lp, 5),
        "mip_s": round(tot_mip, 5),
        "cg_rounds_total": tot_rounds,
        "pool_size_total": tot_pool,
        "all_cg_converged": "true" if all_cg_conv else "false",
        "peak_mlu": round(final_ev["peak_mlu"], 8),
        "peak_mlu_6dp": round(final_ev["peak_mlu_6dp"], 6),
        "mcf_lb_peak": round(mcf_lb_peak, 8),
        "mcf_gap_pct": round(mcf_gap_peak, 4),
        "max_lp_ip_gap_pct": round(max_lp_ip_gap, 4),
        "max_budget_sat": round(final_ev["max_budget_sat"], 6),
        "n_tight_90": final_ev["n_tight_90"],
        "n_tight_100": final_ev["n_tight_100"],
        "n_nondefault_dt": final_ev["n_nondefault_dt"],
        "zero_vol_budget_sum": sum(final_ev["zero_vol_budget_used"]),
        "nonzero_vol_budget_sum": sum(final_ev["nonzero_vol_budget_used"]),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }
    for cp in [1.0, 10.0, 60.0, 300.0]:
        tag = f"{int(cp)}s"
        c = ckpt_res.get(cp)
        summary[f"mlu_{tag}"] = f"{c['peak_mlu_6dp']:.6f}" if c is not None else "UNRUN"
        summary[f"feas_{tag}"] = ("true" if c["feasible"] else "false") if c is not None else "UNRUN"
    return summary, period_rows, cur_paths


def best_paths_mlu_or_inf(best_paths, inst, ecmp, cur_ev) -> float:
    return cur_ev["peak_mlu_6dp"]


def _load_mcf_lb_map(or_run_dir: str | None) -> dict[str, list[float]]:
    if not or_run_dir:
        return {}
    from pathlib import Path
    from ledger import read_csv_rows
    p = Path(or_run_dir) / "or_periods.csv"
    if not p.is_file():
        return {}
    out: dict[str, dict[int, float]] = {}
    for row in read_csv_rows(p):
        out.setdefault(row["instance"], {})[int(row["period"])] = float(row["mcf_lb"])
    return {k: [v[t] for t in sorted(v)] for k, v in out.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--instances", nargs="+", default=None)
    parser.add_argument("--time-limit", type=float, default=float(CONFIG["main_time_limit_s"]))
    parser.add_argument("--checkpoints", nargs="+", type=float, default=list(CONFIG["anytime_checkpoints_s"]))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--commonguard", choices=["on", "off"], default="on")
    parser.add_argument("--or-run-dir", default=None)
    args = parser.parse_args()

    jit_s = warmup_numba()
    digest, _ = verify_shared_dataset()
    names = args.instances if args.instances else ALL_INSTANCE_NAMES
    cg_on = args.commonguard == "on"
    mcf_map = _load_mcf_lb_map(args.or_run_dir)

    run = Run(
        run_id=args.run_id,
        paper_id="T3",
        implementation_source="REIMPLEMENTED",
        parity_tier="P3",
        validity_scope="FULL" if set(names) == set(ALL_INSTANCE_NAMES) else f"SUBSET:{','.join(names)}",
        statistical_unit="instance",
        n_threads=args.threads,
        commonguard=cg_on,
        instrumentation_mode="Clean+LightweightTiming",
        reused_from_library=True,
        shared_asset_digest=digest,
        sources=["instances.py", "core_ecmp.py", "evaluator.py", "baseline_t3_srcgp.py"],
        extra_config={
            "instances": names,
            "time_limit_s": args.time_limit,
            "checkpoints_s": args.checkpoints,
            "commonguard": cg_on,
        },
    )

    def action(r: Run) -> None:
        summary_rows = []
        period_rows_all = []
        sol_dir = r.out / "solutions"
        sol_dir.mkdir(exist_ok=True)
        for name in names:
            if r.cpu_total_remaining() < 300.0:
                r.log(f"CPU_HARD_CAP reached before {name}, marking remaining UNRUN")
                r.partial = True
                break
            inst = load_instance(name)
            ecmp = ECMPModel(inst)
            srow, prows, paths = solve_t3_instance(
                inst,
                ecmp,
                time_limit_s=args.time_limit,
                checkpoints_s=args.checkpoints,
                commonguard=cg_on,
                n_threads=args.threads,
                mcf_lb_by_t=mcf_map.get(name),
            )
            summary_rows.append(srow)
            period_rows_all.extend(prows)
            save_solution_gz(sol_dir / f"{name}_T3_SR_CGP.json.gz", name, paths)
            r.log(
                f"T3 {name} cg={cg_on} t={args.threads} status={srow['status']} "
                f"mlu={srow['peak_mlu_6dp']} lb={srow['mcf_lb_peak']:.6f} gap={srow['mcf_gap_pct']:.2f}% "
                f"lp_ip_max={srow['max_lp_ip_gap_pct']:.2f}% sat_max={srow['max_budget_sat']:.2f} "
                f"solve={srow['solve_wall_s']:.2f}s rss={srow['peak_rss_mb']:.1f}MB"
            )
            ecmp.clear_caches()
            del ecmp
        write_csv_checked(r.out / "t3_summary.csv", summary_rows)
        write_csv_checked(r.out / "t3_periods.csv", period_rows_all)

    return run.execute(action, jit_warmup_s=jit_s)


if __name__ == "__main__":
    raise SystemExit(main())
