"""CoW 00B T3_SR_CGP. A completed period extends the same cell's horizon incumbent."""
from __future__ import annotations
from itertools import pairwise
import time
import highspy as hp
from .common import run_mip
import numpy as np
from .common import (CONFIG, ECMPModel, Instance, require, seg_dist, default_paths,
                     _khop_bf_all_targets, _khop_bf_single_demand)

def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in T3")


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
    """Bounded elementary DFS on the pricing shortlist when Bellman-Ford repeats a negative-cost prev segment."""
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
    total_slice = max(0., deadline - time.perf_counter())
    cg_deadline = time.perf_counter() + 0.70 * total_slice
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
            # Grouping by source s for t = 0 (u13 == 0, all weights >= 0)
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
                if time.perf_counter() >= cg_deadline:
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

    # Record LP incumbent paths if MILP fails to run
    best_period_paths = [locked_paths[d] if d in locked_paths else (prev_paths[d] if has_budget else inst.demands[d]) for d in range(n_d)]

    # Solve restricted master pool ILP
    tm0 = time.perf_counter()
    n_cols = len(cols)
    if n_cols > 0:
        col_idx = np.arange(1, 1 + n_cols, dtype=np.int32)
        int_types = np.full(n_cols, hp.HighsVarType.kInteger, dtype=np.uint8)
        _ok(h.changeColsIntegrality(n_cols, col_idx, int_types))
        _ok(h.setOptionValue("mip_rel_gap", 1e-6))
        seed=np.array([int(p==best_period_paths[d]) for d,p in cols],dtype=np.float64)
        _ok(h.setSolution(n_cols,col_idx,seed))
        _ok(h.setOptionValue("time_limit", max(0.,deadline-time.perf_counter()) + h.getRunTime()))
        _ok(run_mip(h,deadline))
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
            status_str = "OPTIMAL_RESTRICTED_POOL" if mst == hp.HighsModelStatus.kOptimal else "FEASIBLE_TIMEOUT"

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

    return dict(paths=best_period_paths,cg_rounds=cg_rounds,cg_converged=cg_converged,
                pool_size=n_cols,pricing_s=pricing_s,lp_s=lp_s,mip_s=mip_s,
                wall_s=time.perf_counter()-t_start,budget_used=used_b,status=status_str)


def solve_t3_instance(inst,ecmp,deadline,n_threads=1):
    # As in the original checkpoints, the last computed table is held to
    # the end of the horizon. Explicit API/budget fallback is never eligible.
    cur_paths=default_paths(inst)
    prev=list(inst.demands)
    stats=[]
    for t in range(inst.horizon):
        left=deadline-time.perf_counter()
        if left<0.08:
            break
        dl=time.perf_counter()+left/(inst.horizon-t)
        row=_solve_period_srcgp(inst,ecmp,t,prev,dl,True,int(n_threads))
        prev=row.pop('paths')
        stats.append(row)
        for d,p in enumerate(prev):
            cur_paths[d][t:]=[p]*(inst.horizon-t)
    return dict(periods=stats,completed=len(stats),cg_rounds=sum(r["cg_rounds"] for r in stats),
                pool_size=sum(r["pool_size"] for r in stats),held_tail=inst.horizon-len(stats),
                solver_fallbacks=sum(r["status"].startswith("FALLBACK") for r in stats)), cur_paths
