"""Active SL1 / SL2 masters, CoW from CAND-01 r1. Numeric pricing only."""
from __future__ import annotations
from itertools import pairwise
import time
import highspy as hp
from .common import run_mip
import numpy as np
from .common import (CONFIG, ECMPModel, Instance, require, seg_dist, default_paths,
                     evaluate_solution, lex_compare_6dp, _diag_exact_khop,
                     _khop_bf_all_targets, _khop_bf_single_2b)

def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in cg_engine")


def _has_repeated_seg(p: tuple[int, ...]) -> bool:
    s = set()
    for i in range(len(p) - 1):
        e = (p[i], p[i + 1])
        if e in s:
            return True
        s.add(e)
    return False


def compute_active_demands(inst: Instance, commonguard: bool = True) -> tuple[list[int], int]:
    """CG-1: lock ONLY demands with ALL-PERIOD zero traffic (forall t, vol[t, d] == 0)."""
    active: list[int] = []
    n_locked = 0
    for d in range(inst.d_count):
        if commonguard and bool(np.all(inst.vol[:, d] == 0.0)):
            n_locked += 1
        else:
            active.append(d)
    return active, n_locked


def _reconstruct_from_bf(parent: np.ndarray, k: int, dst: int) -> tuple[int, ...]:
    nodes = [dst]
    cur = dst
    for step in range(k, 0, -1):
        cur = int(parent[step, cur])
        nodes.append(cur)
    nodes.reverse()
    return tuple(nodes)


def _bounded_elem_2b_search(
    K: int,
    src: int,
    dst: int,
    b_d: float,
    W: np.ndarray,
    reach: np.ndarray,
    g_prev: float,
    prev_segs: set[tuple[int, int]],
    g_next: float,
    next_segs: set[tuple[int, int]],
    alpha_limit: float,
) -> tuple[float, tuple[int, ...] | None]:
    const_term = g_prev * len(prev_segs) + g_next * len(next_segs)
    g_sum = g_prev + g_next
    special = {dst}
    for pu, pv in prev_segs:
        special.add(pu)
        special.add(pv)
    for nu, nv in next_segs:
        special.add(nu)
        special.add(nv)
    best_val = alpha_limit
    best_path: tuple[int, ...] | None = None
    expansions = 0
    max_exp = 10000

    def dfs(u: int, depth: int, cur_cost: float, used: set[tuple[int, int]], path: list[int]) -> None:
        nonlocal best_val, best_path, expansions
        if expansions >= max_exp:
            return
        if u == dst and depth > 0:
            tot = cur_cost + const_term
            if tot < best_val:
                best_val = tot
                best_path = tuple(path)
        if depth == K:
            return
        rem = K - depth
        hit_p = sum(1 for e in prev_segs if e in used)
        hit_n = sum(1 for e in next_segs if e in used)
        lb_rem = -g_prev * min(rem, len(prev_segs) - hit_p) - g_next * min(rem, len(next_segs) - hit_n)
        if cur_cost + const_term + lb_rem >= best_val:
            return
        expansions += 1
        cands = [dst] + [v for v in special if v != dst and v != u]
        for v in cands:
            if u == v or reach[u, v] == 0:
                continue
            e = (u, v)
            if e in used:
                continue
            wuv = float(W[u, v])
            if not np.isfinite(wuv):
                continue
            sc = b_d * wuv + g_sum
            if e in prev_segs:
                sc -= 2.0 * g_prev
            if e in next_segs:
                sc -= 2.0 * g_next
            used.add(e)
            path.append(v)
            dfs(v, depth + 1, cur_cost + sc, used, path)
            path.pop()
            used.remove(e)

    dfs(src, 0, 0.0, set(), [src])
    return best_val, best_path


def _diag_flow_entries(inst: Instance, ecmp: ECMPModel, d: int, p: tuple[int, ...]) -> list[tuple[int, int, float]]:
    entries: list[tuple[int, int, float]] = []
    for t in range(inst.horizon):
        vt = float(inst.vol[t, d])
        if vt <= 0.0:
            continue
        fl = ecmp.get_path_flow_dict(t, p)
        for a, fr in fl.items():
            entries.append((t, a, (vt * fr) / float(inst.cap[a])))
    return entries


def _period_flow_entries(inst: Instance, ecmp: ECMPModel, t: int, d: int, p: tuple[int, ...]) -> list[tuple[int, float]]:
    vt = float(inst.vol[t, d])
    if vt <= 0.0:
        return []
    fl = ecmp.get_path_flow_dict(t, p)
    return [(a, (vt * fr) / float(inst.cap[a])) for a, fr in fl.items()]


def solve_reduced_pool_milp_diag(
    inst: Instance,
    ecmp: ECMPModel,
    active_demands: list[int],
    pools_by_d: dict[int, list[tuple[int, ...]]],
    active_mask: np.ndarray,
    cap_lock: np.ndarray,
    deadline: float,
    mip_slice_s: float,
    obj_mode: str = "minimax",
    obj_weights: np.ndarray | None = None,
    inc_paths: list[list[tuple[int, ...]]] | None = None,
    inc_ev: dict | None = None,
) -> tuple[bool, list[list[tuple[int, ...]]] | None, dict | None, np.ndarray | None, float]:
    """Fresh compressed diagonal (0-edit) Reduced-Pool MIP (folds singleton pools into background)."""
    t0 = time.perf_counter()
    rem = min(mip_slice_s, deadline - time.perf_counter() - 0.05)
    if rem < 0.05:
        return False, None, None, None, 0.0

    T, A = inst.horizon, inst.m
    bg = np.zeros((T, A), dtype=np.float64)
    multi_d: list[int] = []
    for d in active_demands:
        plist = pools_by_d[d]
        if len(plist) == 1:
            p0 = plist[0]
            for t, a, val in _diag_flow_entries(inst, ecmp, d, p0):
                bg[t, a] += val
        elif len(plist) >= 2:
            multi_d.append(d)

    if not multi_d:
        return False, None, None, None, time.perf_counter() - t0

    # Precompute variable entries and worst-case load on each (t, a)
    max_add = np.zeros((T, A), dtype=np.float64)
    col_data: list[tuple[int, tuple[int, ...], list[tuple[int, int, float]]]] = []
    for d in multi_d:
        d_max: dict[tuple[int, int], float] = {}
        for p in pools_by_d[d]:
            ents = _diag_flow_entries(inst, ecmp, d, p)
            col_data.append((d, p, ents))
            for t, a, val in ents:
                key = (t, a)
                if val > d_max.get(key, 0.0):
                    d_max[key] = val
        for (t, a), mv in d_max.items():
            max_add[t, a] += mv

    # Determine required constraint rows
    act_rows: list[tuple[int, int]] = []
    lock_rows: list[tuple[int, int]] = []
    row_id_act: dict[tuple[int, int], int] = {}
    row_id_lock: dict[tuple[int, int], int] = {}
    min_z = 0.0

    for t in range(T):
        live_t = ecmp.periods[t].live_mask
        for a in range(A):
            if not live_t[a]:
                continue
            ub = float(cap_lock[t, a])
            if np.isfinite(ub):
                # Only add cap_lock row if it can actually be approached/violated
                if max_add[t, a] > 0.0:
                    row_id_lock[(t, a)] = len(lock_rows)
                    lock_rows.append((t, a))
            elif active_mask[t, a]:
                if obj_mode == "minimax":
                    if bg[t, a] > min_z:
                        min_z = float(bg[t, a])
                    if max_add[t, a] > 0.0:
                        row_id_act[(t, a)] = len(act_rows)
                        act_rows.append((t, a))

    n_d_rows = len(multi_d)
    d_row = {d: i for i, d in enumerate(multi_d)}
    off_act = n_d_rows
    off_lock = n_d_rows + len(act_rows)
    n_rows = off_lock + len(lock_rows)

    row_lo = [1.0] * n_d_rows + [-hp.kHighsInf] * (len(act_rows) + len(lock_rows))
    row_hi = (
        [1.0] * n_d_rows
        + [-float(bg[t, a]) for t, a in act_rows]
        + [float(cap_lock[t, a] - bg[t, a]) for t, a in lock_rows]
    )

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(CONFIG.get("n_threads", 1))))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("mip_rel_gap", 1e-6))
    _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("time_limit", float(rem)))

    _ok(h.addRows(n_rows, row_lo, row_hi, 0, [], [], []))

    has_z = (obj_mode == "minimax")
    if has_z:
        z_rows = [off_act + i for i in range(len(act_rows))]
        _ok(h.addCols(1, [1.0], [float(min_z)], [hp.kHighsInf], len(z_rows), [0], z_rows, [-1.0] * len(z_rows)))

    starts: list[int] = []
    indices: list[int] = []
    values: list[float] = []
    costs: list[float] = []
    for d, p, ents in col_data:
        starts.append(len(indices))
        indices.append(d_row[d])
        values.append(1.0)
        c_val = 0.0
        for t, a, val in ents:
            if obj_mode == "weighted_sum" and obj_weights is not None:
                c_val += float(obj_weights[t, a]) * val
            ia = row_id_act.get((t, a))
            if ia is not None:
                indices.append(off_act + ia)
                values.append(val)
            il = row_id_lock.get((t, a))
            if il is not None:
                indices.append(off_lock + il)
                values.append(val)
        costs.append(c_val)

    nc = len(col_data)
    _ok(h.addCols(nc, costs, [0.0] * nc, [1.0] * nc, len(indices), starts, indices, values))
    col_offset = 1 if has_z else 0
    _ok(h.changeColsIntegrality(nc, np.arange(col_offset, col_offset + nc, dtype=np.int32), np.full(nc, hp.HighsVarType.kInteger, dtype=np.uint8)))

    if inc_paths is not None:
        start_cols=np.arange(col_offset,col_offset+nc,dtype=np.int32)
        seed=np.array([int(p==inc_paths[d][0]) for d,p,_ in col_data],dtype=np.float64)
        _ok(h.setSolution(nc,start_cols,seed))
    _ok(h.setOptionValue("time_limit", max(0., min(mip_slice_s,deadline-time.perf_counter()))))
    inst.integer_masters+=1
    print("diagonal entering",obj_mode,nc,"remaining",deadline-time.perf_counter(),flush=True)
    _ok(run_mip(h,deadline))
    print("diagonal left",h.getModelStatus(),"remaining",deadline-time.perf_counter(),flush=True)

    info = h.getInfo()
    if info.primal_solution_status != hp.SolutionStatus.kSolutionStatusFeasible:
        return False, None, None, None, time.perf_counter() - t0

    cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
    cand_paths = default_paths(inst)
    for d in active_demands:
        if len(pools_by_d[d]) == 1:
            cand_paths[d] = [pools_by_d[d][0]] * T
    chosen = set()
    for j, (d, p, _) in enumerate(col_data):
        if cv[col_offset + j] > 0.5 and d not in chosen:
            chosen.add(d)
            cand_paths[d] = [p] * T
    if len(chosen) != len(multi_d):
        return False, None, None, None, time.perf_counter() - t0

    ev_c = evaluate_solution(inst, ecmp, cand_paths, return_full_vector=True)
    if not ev_c["feasible"]:
        return False, None, None, None, time.perf_counter() - t0
    inst.integer_decoded+=1
    loads_c=ev_c["loads"]

    if inc_ev is not None:
        cmp_l, _ = lex_compare_6dp(ev_c["lex_vector_6dp"], inc_ev["lex_vector_6dp"])
        if cmp_l >= 0:
            return False, cand_paths, ev_c, loads_c, time.perf_counter() - t0
    return True, cand_paths, ev_c, loads_c, time.perf_counter() - t0


def solve_reduced_pool_milp_period(
    inst: Instance,
    ecmp: ECMPModel,
    t: int,
    active_demands: list[int],
    locked_paths_t: dict[int, tuple[int, ...]],
    pools_by_d: dict[int, list[tuple[int, ...]]],
    active_mask_t: np.ndarray,
    cap_lock_t: np.ndarray,
    deadline: float,
    mip_slice_s: float,
    prev_paths: list[tuple[int, ...]] | None = None,
    kappa_prev: int | None = None,
    next_paths: list[tuple[int, ...]] | None = None,
    kappa_next: int | None = None,
    edit_eps: float = 0.0,
    z_ub: float | None = None,
) -> tuple[bool, list[tuple[int, ...]] | None, np.ndarray | None, float]:
    """Fresh compressed single-period Reduced-Pool MIP with optional bidirectional kappa_t rows."""
    t0 = time.perf_counter()
    rem = min(mip_slice_s, deadline - time.perf_counter() - 0.05)
    if rem < 0.05:
        return False, None, None, 0.0

    A = inst.m
    bg = np.zeros(A, dtype=np.float64)
    used_prev_bg = 0
    used_next_bg = 0

    for d, p_lk in locked_paths_t.items():
        if prev_paths is not None:
            used_prev_bg += seg_dist(prev_paths[d], p_lk)
        if next_paths is not None:
            used_next_bg += seg_dist(next_paths[d], p_lk)

    multi_d: list[int] = []
    for d in active_demands:
        plist = pools_by_d[d]
        if len(plist) == 1:
            p0 = plist[0]
            for a, val in _period_flow_entries(inst, ecmp, t, d, p0):
                bg[a] += val
            if prev_paths is not None:
                used_prev_bg += seg_dist(prev_paths[d], p0)
            if next_paths is not None:
                used_next_bg += seg_dist(next_paths[d], p0)
        elif len(plist) >= 2:
            multi_d.append(d)

    if not multi_d:
        return False, None, None, time.perf_counter() - t0

    max_add = np.zeros(A, dtype=np.float64)
    col_data = []
    for d in multi_d:
        d_max: dict[int, float] = {}
        ps_prev = set(pairwise(prev_paths[d])) if prev_paths is not None else None
        ps_next = set(pairwise(next_paths[d])) if next_paths is not None else None
        for p in pools_by_d[d]:
            ents = _period_flow_entries(inst, ecmp, t, d, p)
            sp = set(pairwise(p))
            c_prev = len(sp ^ ps_prev) if ps_prev is not None else 0
            c_next = len(sp ^ ps_next) if ps_next is not None else 0
            col_data.append((d, p, ents, c_prev, c_next))
            for a, val in ents:
                if val > d_max.get(a, 0.0):
                    d_max[a] = val
        for a, mv in d_max.items():
            max_add[a] += mv

    live_t = ecmp.periods[t].live_mask
    act_arcs: list[int] = []
    lock_arcs: list[int] = []
    rid_act: dict[int, int] = {}
    rid_lock: dict[int, int] = {}
    min_z = 0.0
    for a in range(A):
        if not live_t[a]:
            continue
        ub = float(cap_lock_t[a])
        if np.isfinite(ub):
            if max_add[a] > 0.0:
                rid_lock[a] = len(lock_arcs)
                lock_arcs.append(a)
        elif active_mask_t[a]:
            if bg[a] > min_z:
                min_z = float(bg[a])
            if max_add[a] > 0.0:
                rid_act[a] = len(act_arcs)
                act_arcs.append(a)

    n_d_rows = len(multi_d)
    d_row = {d: i for i, d in enumerate(multi_d)}
    off_act = n_d_rows
    off_lock = off_act + len(act_arcs)
    off_bud = off_lock + len(lock_arcs)
    has_prev_b = (prev_paths is not None and kappa_prev is not None)
    has_next_b = (next_paths is not None and kappa_next is not None)
    b_rows = int(has_prev_b) + int(has_next_b)
    prev_b_row = off_bud if has_prev_b else -1
    next_b_row = (off_bud + (1 if has_prev_b else 0)) if has_next_b else -1
    n_rows = off_bud + b_rows

    if has_prev_b and used_prev_bg > kappa_prev:
        return False, None, None, time.perf_counter() - t0
    if has_next_b and used_next_bg > kappa_next:
        return False, None, None, time.perf_counter() - t0

    row_lo = [1.0] * n_d_rows + [-hp.kHighsInf] * (len(act_arcs) + len(lock_arcs) + b_rows)
    row_hi = (
        [1.0] * n_d_rows
        + [-float(bg[a]) for a in act_arcs]
        + [float(cap_lock_t[a] - bg[a]) for a in lock_arcs]
        + ([float(kappa_prev - used_prev_bg)] if has_prev_b else [])
        + ([float(kappa_next - used_next_bg)] if has_next_b else [])
    )

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(CONFIG.get("n_threads", 1))))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("mip_rel_gap", 1e-6))
    _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("time_limit", float(rem)))

    _ok(h.addRows(n_rows, row_lo, row_hi, 0, [], [], []))
    z_rows = [off_act + i for i in range(len(act_arcs))]
    z_hi = max(float(min_z), float(z_ub)) if (z_ub is not None and z_ub > 0.0) else hp.kHighsInf
    _ok(h.addCols(1, [1.0], [float(min_z)], [z_hi], len(z_rows), [0], z_rows, [-1.0] * len(z_rows)))

    starts: list[int] = []
    indices: list[int] = []
    values: list[float] = []
    costs: list[float] = []
    for d, p, ents, c_prev, c_next in col_data:
        starts.append(len(indices))
        indices.append(d_row[d])
        values.append(1.0)
        for a, val in ents:
            ia = rid_act.get(a)
            if ia is not None:
                indices.append(off_act + ia)
                values.append(val)
            il = rid_lock.get(a)
            if il is not None:
                indices.append(off_lock + il)
                values.append(val)
        if has_prev_b and c_prev > 0:
            indices.append(prev_b_row)
            values.append(float(c_prev))
        if has_next_b and c_next > 0:
            indices.append(next_b_row)
            values.append(float(c_next))
        costs.append(edit_eps * float(c_prev + c_next))

    nc = len(col_data)
    _ok(h.addCols(nc, costs, [0.0] * nc, [1.0] * nc, len(indices), starts, indices, values))
    _ok(h.changeColsIntegrality(nc, np.arange(1, 1 + nc, dtype=np.int32), np.full(nc, hp.HighsVarType.kInteger, dtype=np.uint8)))
    _ok(h.setOptionValue("time_limit", max(0., min(mip_slice_s,deadline-time.perf_counter()))))
    inst.integer_masters+=1
    _ok(run_mip(h,deadline))

    if h.getInfo().primal_solution_status != hp.SolutionStatus.kSolutionStatusFeasible:
        return False, None, None, time.perf_counter() - t0

    cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
    out_p = [locked_paths_t[d] if d in locked_paths_t else inst.demands[d] for d in range(inst.d_count)]
    for d in active_demands:
        if len(pools_by_d[d]) == 1:
            out_p[d] = pools_by_d[d][0]
    chosen = set()
    for j, (d, p, _, _, _) in enumerate(col_data):
        if cv[1 + j] > 0.5 and d not in chosen:
            chosen.add(d)
            out_p[d] = p
    if len(chosen) != len(multi_d):
        return False, None, None, time.perf_counter() - t0

    # Strict budget & cap_lock verification
    if has_prev_b and sum(seg_dist(prev_paths[d], out_p[d]) for d in range(inst.d_count)) > kappa_prev:
        return False, None, None, time.perf_counter() - t0
    if has_next_b and sum(seg_dist(out_p[d], next_paths[d]) for d in range(inst.d_count)) > kappa_next:
        return False, None, None, time.perf_counter() - t0

    lt = np.zeros(A, dtype=np.float64)
    for d in range(inst.d_count):
        vd = float(inst.vol[t, d])
        if vd > 0.0:
            fl = ecmp.get_path_flow_dict(t, out_p[d])
            for a, fr in fl.items():
                lt[a] += vd * fr
    lt /= inst.cap
    fin=inst.pins[t]
    q=inst.period(t,out_p)
    if np.any(q[fin]!=inst.bounds[t,fin]):
        return False,None,None,time.perf_counter()-t0
    inst.integer_decoded+=1
    return True, out_p, lt, time.perf_counter()-t0


def run_diag_cg(
    inst: Instance,
    ecmp: ECMPModel,
    active_demands: list[int],
    pools_by_d: dict[int, list[tuple[int, ...]]],
    active_mask: np.ndarray,
    cap_lock: np.ndarray,
    deadline: float,
    obj_mode: str = "minimax",
    obj_weights: np.ndarray | None = None,
    max_rounds: int = 60,
    max_new_per_round: int = 1500,
    mip_reserve_frac: float = 0.25,
    mip_cap_s: float = 12.0,
    inc_paths: list[list[tuple[int, ...]]] | None = None,
    inc_ev: dict | None = None,
    inc_loads: np.ndarray | None = None,
) -> dict:
    """One diagonal CG plus reduced-pool MILP."""
    t0 = time.perf_counter()
    T, A = inst.horizon, inst.m
    n_act = len(active_demands)
    row_of_d = {d: i for i, d in enumerate(active_demands)}

    reach_all = np.ones((inst.n, inst.n), dtype=np.int8)
    for t in range(T):
        reach_all &= ecmp.periods[t].reach

    # Build LP rows for live arcs that are either active or cap_locked
    act_rows: list[tuple[int, int]] = []
    lock_rows: list[tuple[int, int]] = []
    rid_act: dict[tuple[int, int], int] = {}
    rid_lock: dict[tuple[int, int], int] = {}
    for t in range(T):
        live_t = ecmp.periods[t].live_mask
        for a in range(A):
            if not live_t[a]:
                continue
            if np.isfinite(cap_lock[t, a]):
                rid_lock[(t, a)] = len(lock_rows)
                lock_rows.append((t, a))
            elif active_mask[t, a] and obj_mode == "minimax":
                rid_act[(t, a)] = len(act_rows)
                act_rows.append((t, a))

    has_z = (obj_mode == "minimax")
    if has_z and not act_rows:
        return {
            "improved": False,
            "paths": inc_paths,
            "ev": inc_ev,
            "loads": inc_loads,
            "z_lp": 0.0,
            "cg_converged": True,
            "cg_rounds": 0,
            "lp_s": 0.0,
            "pricing_s": 0.0,
            "mip_s": 0.0,
            "dual_active_arcs": [],
        }

    off_act = n_act
    off_lock = n_act + len(act_rows)
    n_rows = off_lock + len(lock_rows)
    row_lo = [1.0] * n_act + [-hp.kHighsInf] * (len(act_rows) + len(lock_rows))
    row_hi = [1.0] * n_act + [0.0] * len(act_rows) + [float(cap_lock[t, a]) for t, a in lock_rows]

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(CONFIG.get("n_threads", 1))))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("solver", "simplex"))
    _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))
    _ok(h.addRows(n_rows, row_lo, row_hi, 0, [], [], []))

    if has_z:
        z_rows = [off_act + i for i in range(len(act_rows))]
        _ok(h.addCols(1, [1.0], [0.0], [hp.kHighsInf], len(z_rows), [0], z_rows, [-1.0] * len(z_rows)))

    pool_sets = {d: set() for d in active_demands}
    n_cols = 0

    def add_lp_cols(items: list[tuple[int, tuple[int, ...]]]) -> None:
        nonlocal n_cols
        if not items:
            return
        starts: list[int] = []
        indices: list[int] = []
        values: list[float] = []
        costs: list[float] = []
        for d, p in items:
            starts.append(len(indices))
            indices.append(row_of_d[d])
            values.append(1.0)
            c_val = 0.0
            for t, a, val in _diag_flow_entries(inst, ecmp, d, p):
                if obj_mode == "weighted_sum" and obj_weights is not None:
                    c_val += float(obj_weights[t, a]) * val
                ia = rid_act.get((t, a))
                if ia is not None:
                    indices.append(off_act + ia)
                    values.append(val)
                il = rid_lock.get((t, a))
                if il is not None:
                    indices.append(off_lock + il)
                    values.append(val)
            costs.append(c_val)
            pool_sets[d].add(p)
        nc = len(items)
        _ok(h.addCols(nc, costs, [0.0] * nc, [1.0] * nc, len(indices), starts, indices, values))
        n_cols += nc

    init_items = [(d, p) for d in active_demands for p in pools_by_d[d]]
    add_lp_cols(init_items)

    total_rem = max(0.15, deadline - time.perf_counter())
    mip_reserve = min(mip_cap_s, max(0.3, mip_reserve_frac * total_rem))
    cg_deadline = deadline - mip_reserve

    lp_s = 0.0
    pricing_s = 0.0
    cg_rounds = 0
    cg_conv = False
    z_lp = np.inf
    max_cols_guard = 180000

    for rnd in range(max_rounds):
        rem_cg = cg_deadline - time.perf_counter()
        if rem_cg < 0.04 or n_cols >= max_cols_guard:
            break
        tl0 = time.perf_counter()
        _ok(h.setOptionValue("time_limit", rem_cg + h.getRunTime()))
        _ok(h.run())
        lp_s += time.perf_counter() - tl0
        st = h.getModelStatus()
        if st == hp.HighsModelStatus.kTimeLimit or st != hp.HighsModelStatus.kOptimal:
            break
        cg_rounds = rnd + 1
        z_lp = float(h.getObjectiveValue())
        raw_dual = np.asarray(h.getSolution().row_dual, dtype=np.float64)
        tp0=time.perf_counter()
        more_accepted=[]
        for _ in range(1):
            dvec=raw_dual
            alpha = dvec[:n_act]
            W_by_t: list[np.ndarray | None] = [None] * T
            act_periods: list[int] = []
            for t in range(T):
                aw = np.zeros(A, dtype=np.float64)
                has_w = False
                if obj_mode == "weighted_sum" and obj_weights is not None:
                    wt_t = obj_weights[t]
                    if float(np.max(wt_t)) > 1e-12:
                        aw += wt_t / inst.cap
                        has_w = True
                W_by_t[t] = aw
                if has_w:
                    act_periods.append(t)

            # Add dual weights from active minimax rows & cap_lock rows
            if has_z:
                for i, (t, a) in enumerate(act_rows):
                    ev_d = float(-dvec[off_act + i])
                    if ev_d > 1e-12:
                        W_by_t[t][a] += ev_d / float(inst.cap[a])
            for i, (t, a) in enumerate(lock_rows):
                ev_l = float(-dvec[off_lock + i])
                if ev_l > 1e-12:
                    W_by_t[t][a] += ev_l / float(inst.cap[a])

            p_maxes = [float(np.max(W_by_t[t])) for t in range(T)]
            mass_tol=1e-12
            act_periods = [t for t in range(T) if p_maxes[t] > mass_tol]
            if not act_periods:
                cg_conv=True
                break

            W_mats: dict[int, np.ndarray] = {t: ecmp.compute_segment_weight_matrix(t, W_by_t[t]) for t in act_periods}
            eps_rc = 1e-7 * max(1.0, abs(z_lp))


            more: list[tuple[int, tuple[int, ...]]] = []
            seen_b: set[tuple[int, tuple[int, ...]]] = set()

            if len(act_periods) == 1:
                # Fast source-grouped Bellman-Ford pricing!
                t_only = act_periods[0]
                Wt = W_mats[t_only]
                rt = reach_all
                by_src: dict[int, list[tuple[int, float, float]]] = {}
                for i, d in enumerate(active_demands):
                    vt = float(inst.vol[t_only, d])
                    ad = float(alpha[i])
                    if vt > 0.0 and ad > eps_rc:
                        by_src.setdefault(inst.demands[d][0], []).append((d, vt, ad))
                for s, dlist in by_src.items():
                    if time.perf_counter() >= cg_deadline:
                        break
                    dp, parent = _khop_bf_all_targets(inst.n, inst.K, s, Wt, rt)
                    for d, vt, ad in dlist:
                        dst = inst.demands[d][1]
                        bk = int(np.argmin(dp[:, dst]))
                        bw = float(dp[bk, dst])
                        if vt * bw < ad - eps_rc:
                            p = _reconstruct_from_bf(parent, bk, dst)
                            if not _has_repeated_seg(p) and p not in pool_sets[d] and (d, p) not in seen_b:
                                more.append((d, p))
                                seen_b.add((d, p))
                                if len(more) >= max_new_per_round:
                                    break
                    if len(more) >= max_new_per_round:
                        break
            else:
                cands = sorted(
                    [(float(alpha[i]), active_demands[i]) for i in range(n_act) if float(alpha[i]) > eps_rc],
                    key=lambda x: -x[0],
                )
                for cnt, (ad, d) in enumerate(cands):
                    if time.perf_counter() >= cg_deadline:
                        break
                    Ws = np.zeros((inst.n, inst.n), dtype=np.float64)
                    has_v = False
                    for t in act_periods:
                        vt = float(inst.vol[t, d])
                        if vt > 0.0:
                            Ws += vt * W_mats[t]
                            has_v = True
                    if not has_v:
                        continue
                    s, dst = inst.demands[d]
                    _, pa, pl = _diag_exact_khop(inst.n, inst.K, s, dst, Ws, reach_all, ad - eps_rc)
                    if pl > 0:
                        p = tuple(int(pa[j]) for j in range(pl))
                        if not _has_repeated_seg(p) and p not in pool_sets[d] and (d, p) not in seen_b:
                            more.append((d, p))
                            seen_b.add((d, p))
                            if len(more) >= max_new_per_round:
                                break

            if more:
                more_accepted = more
                break
            if time.perf_counter()<cg_deadline:
                cg_conv=True

        pricing_s += time.perf_counter() - tp0
        if not more_accepted:
            break
        add_lp_cols(more_accepted)
        for d, p in more_accepted:
            pools_by_d[d].append(p)

    # Free LP memory before fresh MIP
    h=None
    print("pricing left",obj_mode,"rounds",cg_rounds,"remaining",deadline-time.perf_counter(),flush=True)

    # Solve compressed Reduced-Pool MIP
    rem_mip = max(0.05, deadline - time.perf_counter())
    improved, cand_paths, cand_ev, cand_loads, mip_s = solve_reduced_pool_milp_diag(
        inst,
        ecmp,
        active_demands,
        pools_by_d,
        active_mask,
        cap_lock,
        deadline,
        min(mip_cap_s, rem_mip),
        obj_mode=obj_mode,
        obj_weights=obj_weights,
        inc_paths=inc_paths,
        inc_ev=inc_ev,
    )
    if improved:
        inc_paths, inc_ev, inc_loads = cand_paths, cand_ev, cand_loads


    return {
        "improved": improved,
        "paths": inc_paths,
        "ev": inc_ev,
        "loads": inc_loads,
        "z_lp": float(z_lp) if np.isfinite(z_lp) else 0.0,
        "cg_converged": cg_conv,
        "cg_rounds": cg_rounds,
        "lp_s": lp_s,
        "pricing_s": pricing_s,
        "mip_s": mip_s,
        "wall_s": time.perf_counter() - t0,
    }


def run_period_cg_waterfill(
    inst: Instance,
    ecmp: ECMPModel,
    t: int,
    active_demands: list[int],
    locked_paths_t: dict[int, tuple[int, ...]],
    cur_paths_t: list[tuple[int, ...]],
    cur_loads_t: np.ndarray,
    cap_lock_t_init: np.ndarray,
    deadline: float,
    budget_mode: str = "kt",
    prev_paths: list[tuple[int, ...]] | None = None,
    kappa_prev: int | None = None,
    next_paths: list[tuple[int, ...]] | None = None,
    kappa_next: int | None = None,
    max_tiers: int = 1,
    max_rounds_per_tier: int = 35,
    edit_eps: float = 1e-7,
    seed_extra_paths: list[tuple[int, ...]] | None = None,
    z_ub: float | None = None,
) -> dict:
    """One period with simultaneous lookahead and preceding budgets."""
    assert max_tiers==1
    t0 = time.perf_counter()
    pg = ecmp.periods[t]
    A = inst.m
    live_mask = pg.live_mask
    n_act = len(active_demands)
    row_of_d = {d: i for i, d in enumerate(active_demands)}

    has_prev = (budget_mode == "kt" and prev_paths is not None and kappa_prev is not None)
    has_next = (budget_mode == "kt" and next_paths is not None and kappa_next is not None)

    prev_segs = [set(pairwise(prev_paths[d])) for d in range(inst.d_count)] if has_prev else []
    next_segs = [set(pairwise(next_paths[d])) for d in range(inst.d_count)] if has_next else []
    prev_u = [np.array([u for u, _ in ps], dtype=np.int32) for ps in prev_segs] if has_prev else []
    prev_v = [np.array([v for _, v in ps], dtype=np.int32) for ps in prev_segs] if has_prev else []
    next_u = [np.array([u for u, _ in ps], dtype=np.int32) for ps in next_segs] if has_next else []
    next_v = [np.array([v for _, v in ps], dtype=np.int32) for ps in next_segs] if has_next else []

    used_prev_lk = sum(seg_dist(prev_paths[d], p) for d, p in locked_paths_t.items()) if has_prev else 0
    used_next_lk = sum(seg_dist(next_paths[d], p) for d, p in locked_paths_t.items()) if has_next else 0

    # Initialize per-demand column pools with cur_paths_t (+ prev/next/extra anchors)
    pools_by_d: dict[int, list[tuple[int, ...]]] = {}
    pool_sets: dict[int, set[tuple[int, ...]]] = {}
    for d in active_demands:
        cands = [cur_paths_t[d]]
        if seed_extra_paths is not None and seed_extra_paths[d] != cur_paths_t[d]:
            cands.append(seed_extra_paths[d])
        if prev_paths is not None and prev_paths[d] not in cands:
            cands.append(prev_paths[d])
        if next_paths is not None and next_paths[d] not in cands:
            cands.append(next_paths[d])
        def_p = inst.demands[d]
        if def_p not in cands:
            cands.append(def_p)
        pools_by_d[d] = cands
        pool_sets[d] = set(cands)

    cap_lock_t = cap_lock_t_init.copy()
    active_mask_t = live_mask & (~np.isfinite(cap_lock_t))
    best_p_t = list(cur_paths_t)
    best_loads_t = cur_loads_t.copy()
    best_vec=np.sort(inst.period(t,best_p_t))[::-1]
    any_improved = False
    tot_lp = 0.0
    tot_pr = 0.0
    tot_mip = 0.0
    tot_rounds = 0
    tiers_done = 0

    for tier in range(max_tiers):
        rem_tot = deadline - time.perf_counter()
        if rem_tot < 0.20:
            break
        if not np.any(active_mask_t):
            break
        cur_act_max = float(np.max(np.where(active_mask_t, best_loads_t, 0.0)))
        if cur_act_max < 1e-4:
            break

        # Divide remaining budget smoothly across remaining tiers
        rem_tiers = max_tiers - tier
        tier_deadline = time.perf_counter() + rem_tot / max(1, rem_tiers)
        if tier == 0 and max_tiers > 1:
            tier_deadline = time.perf_counter() + min(rem_tot * 0.45, max(0.35, rem_tot / max(1, rem_tiers) * 1.6))

        act_arcs = np.flatnonzero(active_mask_t).tolist()
        lock_arcs = np.flatnonzero(live_mask & np.isfinite(cap_lock_t)).tolist()
        rid_act = {a: i for i, a in enumerate(act_arcs)}
        rid_lock = {a: i for i, a in enumerate(lock_arcs)}

        off_act = n_act
        off_lock = off_act + len(act_arcs)
        off_bud = off_lock + len(lock_arcs)
        b_rows = int(has_prev) + int(has_next)
        prev_br = off_bud if has_prev else -1
        next_br = (off_bud + (1 if has_prev else 0)) if has_next else -1
        n_rows = off_bud + b_rows

        row_lo = [1.0] * n_act + [-hp.kHighsInf] * (len(act_arcs) + len(lock_arcs) + b_rows)
        row_hi = (
            [1.0] * n_act
            + [0.0] * len(act_arcs)
            + [float(cap_lock_t[a]) for a in lock_arcs]
            + ([float(kappa_prev - used_prev_lk)] if has_prev else [])
            + ([float(kappa_next - used_next_lk)] if has_next else [])
        )

        h = hp.Highs()
        _ok(h.setOptionValue("output_flag", False))
        _ok(h.setOptionValue("threads", int(CONFIG.get("n_threads", 1))))
        _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
        _ok(h.setOptionValue("solver", "simplex"))
        _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
        _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))
        _ok(h.addRows(n_rows, row_lo, row_hi, 0, [], [], []))
        z_hi = max(float(cur_act_max), float(z_ub)) if (z_ub is not None and z_ub > 0.0) else hp.kHighsInf
        _ok(h.addCols(1, [1.0], [0.0], [z_hi], len(act_arcs), [0], [off_act + i for i in range(len(act_arcs))], [-1.0] * len(act_arcs)))

        n_cols = 0

        def add_t_cols(items: list[tuple[int, tuple[int, ...]]]) -> None:
            nonlocal n_cols
            if not items:
                return
            starts: list[int] = []
            indices: list[int] = []
            values: list[float] = []
            costs: list[float] = []
            for d, p in items:
                starts.append(len(indices))
                indices.append(row_of_d[d])
                values.append(1.0)
                for a, val in _period_flow_entries(inst, ecmp, t, d, p):
                    ia = rid_act.get(a)
                    if ia is not None:
                        indices.append(off_act + ia)
                        values.append(val)
                    il = rid_lock.get(a)
                    if il is not None:
                        indices.append(off_lock + il)
                        values.append(val)
                cp = len(set(pairwise(p)) ^ prev_segs[d]) if has_prev else 0
                cn = len(set(pairwise(p)) ^ next_segs[d]) if has_next else 0
                if has_prev and cp > 0:
                    indices.append(prev_br)
                    values.append(float(cp))
                if has_next and cn > 0:
                    indices.append(next_br)
                    values.append(float(cn))
                costs.append(edit_eps * float(cp + cn))
            nc = len(items)
            _ok(h.addCols(nc, costs, [0.0] * nc, [1.0] * nc, len(indices), starts, indices, values))
            n_cols += nc

        add_t_cols([(d, p) for d in active_demands for p in pools_by_d[d]])

        tier_rem = max(0.15, tier_deadline - time.perf_counter())
        cg_dl = tier_deadline - min(4.0, max(0.15, 0.30 * tier_rem))
        z_lp = np.inf

        for rnd in range(max_rounds_per_tier):
            rem_cg = cg_dl - time.perf_counter()
            if rem_cg < 0.03 or n_cols >= 160000:
                break
            tl0 = time.perf_counter()
            _ok(h.setOptionValue("time_limit", rem_cg + h.getRunTime()))
            _ok(h.run())
            tot_lp += time.perf_counter() - tl0
            st = h.getModelStatus()
            if st == hp.HighsModelStatus.kTimeLimit or st != hp.HighsModelStatus.kOptimal:
                break
            tot_rounds += 1
            z_lp = float(h.getObjectiveValue())
            raw_d = np.asarray(h.getSolution().row_dual, dtype=np.float64)
            tp0=time.perf_counter()
            more_acc=[]
            for _ in range(1):
                dv=raw_d
                alpha = dv[:n_act]
                aw = np.zeros(A, dtype=np.float64)
                for i, a in enumerate(act_arcs):
                    ev_d = float(-dv[off_act + i])
                    if ev_d > 1e-12:
                        aw[a] += ev_d / float(inst.cap[a])
                for i, a in enumerate(lock_arcs):
                    ev_l = float(-dv[off_lock + i])
                    if ev_l > 1e-12:
                        aw[a] += ev_l / float(inst.cap[a])
                gp = float(max(0.0, -dv[prev_br])) if has_prev else 0.0
                gn = float(max(0.0, -dv[next_br])) if has_next else 0.0
                if float(aw.max()) <= 1e-12 and gp <= 1e-12 and gn <= 1e-12:
                    break

                W = ecmp.compute_segment_weight_matrix(t, aw)
                eps_rc = 1e-7 * max(1.0, abs(z_lp))
                more: list[tuple[int, tuple[int, ...]]] = []
                seen_b: set[tuple[int, tuple[int, ...]]] = set()

                if not has_prev and not has_next:
                    by_src: dict[int, list[tuple[int, float, float]]] = {}
                    for i, d in enumerate(active_demands):
                        vd = float(inst.vol[t, d])
                        ad = float(alpha[i])
                        if vd > 0.0 and ad > eps_rc:
                            by_src.setdefault(inst.demands[d][0], []).append((d, vd, ad))
                    for s, dl in by_src.items():
                        if time.perf_counter() >= cg_dl:
                            break
                        dp, parent = _khop_bf_all_targets(inst.n, inst.K, s, W, pg.reach)
                        for d, vd, ad in dl:
                            dst = inst.demands[d][1]
                            bk = int(np.argmin(dp[:, dst]))
                            bw = float(dp[bk, dst])
                            if vd * bw < ad - eps_rc:
                                p = _reconstruct_from_bf(parent, bk, dst)
                                if not _has_repeated_seg(p) and p not in pool_sets[d] and (d, p) not in seen_b:
                                    more.append((d, p))
                                    seen_b.add((d, p))
                                    if len(more) >= 2500:
                                        break
                        if len(more) >= 2500:
                            break
                else:
                    cands = sorted(
                        [(float(alpha[i]), active_demands[i]) for i in range(n_act) if float(alpha[i]) > eps_rc or gp > 0.0 or gn > 0.0],
                        key=lambda x: -x[0],
                    )
                    for cnt, (ad, d) in enumerate(cands):
                        if time.perf_counter() >= cg_dl:
                            break
                        vd = float(inst.vol[t, d])
                        s, dst = inst.demands[d]
                        pu_a = prev_u[d] if has_prev else np.empty(0, dtype=np.int32)
                        pv_a = prev_v[d] if has_prev else np.empty(0, dtype=np.int32)
                        nu_a = next_u[d] if has_next else np.empty(0, dtype=np.int32)
                        nv_a = next_v[d] if has_next else np.empty(0, dtype=np.int32)
                        val, pa, pl = _khop_bf_single_2b(
                            inst.n, inst.K, s, dst, vd, W, pg.reach,
                            gp, pu_a, pv_a, len(pu_a),
                            gn, nu_a, nv_a, len(nu_a),
                            ad - eps_rc,
                        )
                        if pl == 0:
                            continue
                        p = tuple(int(pa[j]) for j in range(pl))
                        if _has_repeated_seg(p):
                            val, p_el = _bounded_elem_2b_search(
                                inst.K, s, dst, vd, W, pg.reach,
                                gp, prev_segs[d] if has_prev else set(),
                                gn, next_segs[d] if has_next else set(),
                                ad - eps_rc,
                            )
                            if p_el is None:
                                continue
                            p = p_el
                        if val < ad - eps_rc and p not in pool_sets[d] and (d, p) not in seen_b:
                            more.append((d, p))
                            seen_b.add((d, p))
                            if len(more) >= 2500:
                                break
                if more:
                    more_acc = more
                    break

            tot_pr += time.perf_counter() - tp0
            if not more_acc:
                break
            add_t_cols(more_acc)
            for d, p in more_acc:
                pools_by_d[d].append(p)
                pool_sets[d].add(p)

        h=None
        rem_mip = max(0.05, tier_deadline - time.perf_counter())
        ok, cand_p, cand_lt, ms = solve_reduced_pool_milp_period(
            inst, ecmp, t, active_demands, locked_paths_t, pools_by_d,
            active_mask_t, cap_lock_t, tier_deadline, min(4.0, rem_mip),
            prev_paths=prev_paths if has_prev else None,
            kappa_prev=kappa_prev if has_prev else None,
            next_paths=next_paths if has_next else None,
            kappa_next=kappa_next if has_next else None,
            edit_eps=edit_eps,
            z_ub=z_hi,
        )
        tot_mip += ms
        if ok and cand_p is not None and cand_lt is not None:
            cand_vec=np.sort(inst.period(t,cand_p))[::-1]
            c_lex, _ = lex_compare_6dp(cand_vec, best_vec)
            if c_lex < 0:
                best_p_t = cand_p
                best_loads_t = cand_lt
                best_vec = cand_vec
                any_improved = True

        tiers_done+=1
    return {
        "improved": any_improved,
        "paths_t": best_p_t,
        "loads_t": best_loads_t,
        "tiers_done": tiers_done,
        "cg_rounds": tot_rounds,
        "lp_s": tot_lp,
        "pricing_s": tot_pr,
        "mip_s": tot_mip,
        "wall_s": time.perf_counter() - t0,
    }
