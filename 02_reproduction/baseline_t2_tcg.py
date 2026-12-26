"""Baseline 2A · T2 TCG-Diag (Level A x P2): root-node trajectory CG (T2.pdf Alg. 3 & 4) + pool ILP."""
from __future__ import annotations

import argparse
from itertools import pairwise
import heapq
import time

import highspy as hp
from numba import njit
import numpy as np

from core_ecmp import ECMPModel, warmup_numba
from evaluator import default_paths, evaluate_solution, lex_compare_6dp, seg_dist
from instances import ALL_INSTANCE_NAMES, Instance, load_instance, verify_shared_dataset
from ledger import CONFIG, Run, peak_rss_mb, require, save_solution_gz, write_csv_checked


def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in T2 TCG")


@njit(cache=False, nogil=True)
def _diag_exact_khop(
    n: int,
    K: int,
    src: int,
    dst: int,
    W_sum: np.ndarray,
    reach_all: np.ndarray,
    alpha_limit: float,
) -> tuple[float, np.ndarray, int]:
    """Exact diagonal bounded-hop shortest path on H_cap (T2.pdf Prop. 15)."""
    # Fast direct check
    if reach_all[src, dst] == 1 and W_sum[src, dst] <= 1e-12:
        p = np.full(K + 1, -1, dtype=np.int32)
        p[0] = src
        p[1] = dst
        return float(W_sum[src, dst]), p, 2

    dp = np.full((K + 1, n), np.inf, dtype=np.float64)
    parent = np.full((K + 1, n), -1, dtype=np.int32)
    dp[0, src] = 0.0
    best_v = alpha_limit
    best_k = -1
    if reach_all[src, dst] == 1 and W_sum[src, dst] < best_v:
        best_v = W_sum[src, dst]
        best_k = 1
        parent[1, dst] = src

    for k in range(1, K + 1):
        for u in range(n):
            du = dp[k - 1, u]
            if du >= best_v:
                continue
            for v in range(n):
                if u == v or reach_all[u, v] == 0:
                    continue
                wuv = W_sum[u, v]
                cand = du + wuv
                if cand < dp[k, v] and cand < best_v:
                    dp[k, v] = cand
                    parent[k, v] = u
                    if v == dst:
                        best_v = cand
                        best_k = k

    out_p = np.full(K + 1, -1, dtype=np.int32)
    if best_k < 0:
        return np.inf, out_p, 0
    cur = dst
    for step in range(best_k, -1, -1):
        out_p[step] = cur
        if step > 0:
            cur = int(parent[step, cur])
    return best_v, out_p, best_k + 1


def _topk_bounded_hop_paths(
    n: int,
    K: int,
    src: int,
    dst: int,
    W: np.ndarray,
    reach: np.ndarray,
    kcand: int,
    cost_limit: float,
) -> list[tuple[float, tuple[int, ...]]]:
    """Top-Kcand simple bounded-hop shortest paths on nonnegative dense segment matrix W."""
    if cost_limit <= 0.0 or reach[src, dst] == 0:
        return []
    # Quick exact Bellman-Ford for single shortest path first; fast exit if even shortest >= cost_limit
    # For small kcand=5, use best-first bounded-hop search with visit count cap per (node, hops)
    results: list[tuple[float, tuple[int, ...]]] = []
    seen_paths: set[tuple[int, ...]] = set()
    # Direct path is always considered
    w_dir = float(W[src, dst])
    if w_dir < cost_limit:
        pq: list[tuple[float, int, int, tuple[int, ...]]] = [(0.0, 0, src, (src,))]
    else:
        pq = [(0.0, 0, src, (src,))]

    visits = np.zeros((K + 1, n), dtype=np.int32)
    # Pre-filter candidate intermediate nodes that actually reduce cost relative to direct W[src, dst]
    # Note: if W[src, dst] == 0, still allow up to direct path (0 is minimum since W >= 0)
    if w_dir == 0.0:
        return [(0.0, (src, dst))]

    # Fast shortlist per node: pick top-16 cheapest outgoing neighbors + dst
    cap_pops = 400
    pops = 0
    while pq and len(results) < kcand and pops < cap_pops:
        cost, hops, u, path = heapq.heappop(pq)
        if cost >= cost_limit:
            break
        pops += 1
        if u == dst and hops > 0:
            if path not in seen_paths:
                seen_paths.add(path)
                results.append((cost, path))
            continue
        if hops == K:
            continue
        if visits[hops, u] >= kcand:
            continue
        visits[hops, u] += 1
        # Direct jump to dst
        if reach[u, dst]:
            wd = float(W[u, dst])
            nc = cost + wd
            if nc < cost_limit and (u, dst) not in set(pairwise(path)):
                heapq.heappush(pq, (nc, hops + 1, dst, path + (dst,)))
        if hops + 1 < K:
            row = W[u]
            r_row = reach[u]
            # Vectorized filter for promising next hops
            cand_mask = (r_row == 1) & (row < (cost_limit - cost))
            cand_mask[u] = False
            cand_mask[dst] = False
            cands = np.flatnonzero(cand_mask)
            if len(cands) > 12:
                vals = row[cands]
                top_idx = np.argpartition(vals, 12)[:12]
                cands = cands[top_idx]
            p_nodes = set(path)
            for v in cands:
                vi = int(v)
                if vi in p_nodes:
                    continue
                nc = cost + float(row[vi])
                if nc < cost_limit:
                    heapq.heappush(pq, (nc, hops + 1, vi, path + (vi,)))
    # Ensure direct path included if valid and below limit
    if w_dir < cost_limit and (src, dst) not in seen_paths:
        results.append((w_dir, (src, dst)))
    results.sort(key=lambda x: x[0])
    return results[:kcand]


def _chain_dp_topk(
    horizon: int,
    cand_lists: list[list[tuple[float, tuple[int, ...]]]],
    gamma: list[float],
) -> tuple[float, tuple[tuple[int, ...], ...] | None]:
    """Exact forward DP over candidate lists per period (T2.pdf Algorithm 3)."""
    if any(len(cl) == 0 for cl in cand_lists):
        return np.inf, None
    seg_sets = [[set(pairwise(p)) for _, p in cl] for cl in cand_lists]
    dp: list[list[float]] = [[c for c, _ in cand_lists[0]]]
    back: list[list[int]] = [[-1] * len(cand_lists[0])]

    for t in range(1, horizon):
        gt = gamma[t]
        prev_dp = dp[t - 1]
        prev_ss = seg_sets[t - 1]
        cur_cl = cand_lists[t]
        cur_ss = seg_sets[t]
        cur_dp = []
        cur_bk = []
        for j, (cost_j, _) in enumerate(cur_cl):
            sj = cur_ss[j]
            best_v = np.inf
            best_i = 0
            for i, pv in enumerate(prev_dp):
                d_cost = len(prev_ss[i] ^ sj) if gt > 0.0 else 0
                cand = pv + cost_j + gt * d_cost
                if cand < best_v:
                    best_v = cand
                    best_i = i
            cur_dp.append(best_v)
            cur_bk.append(best_i)
        dp.append(cur_dp)
        back.append(cur_bk)

    last_dp = dp[-1]
    best_idx = int(np.argmin(last_dp))
    best_val = float(last_dp[best_idx])
    traj: list[tuple[int, ...]] = [cand_lists[-1][best_idx][1]]
    cur_i = best_idx
    for t in range(horizon - 1, 0, -1):
        cur_i = back[t][cur_i]
        traj.append(cand_lists[t - 1][cur_i][1])
    traj.reverse()
    return best_val, tuple(traj)


def _has_repeated_seg(p: tuple[int, ...]) -> bool:
    s = set()
    for i in range(len(p) - 1):
        e = (p[i], p[i + 1])
        if e in s:
            return True
        s.add(e)
    return False


def solve_t2_tcg_instance(
    inst: Instance,
    ecmp: ECMPModel,
    time_limit_s: float,
    checkpoints_s: list[float],
    commonguard: bool = True,
    n_threads: int = 1,
    kcand: int = 5,
    mcf_lb_peak: float = 0.0,
) -> tuple[dict, list[list[tuple[int, ...]]]]:
    t_solve0 = time.perf_counter()
    deadline = t_solve0 + time_limit_s

    T = inst.horizon
    D = inst.d_count
    live_by_t = inst.live_arcs
    live_offsets: list[int] = []
    live_maps: list[dict[int, int]] = []
    acc_off = 0
    for t in range(T):
        live_offsets.append(acc_off)
        live_maps.append({a: i for i, a in enumerate(live_by_t[t])})
        acc_off += len(live_by_t[t])
    n_load_rows = acc_off

    # CommonGuard: exclude all-zero demands (permanently fixed to default <s,t>)
    active_demands = []
    all_zero_guard = 0
    for d in range(D):
        if commonguard and bool(np.all(inst.vol[:, d] == 0.0)):
            all_zero_guard += 1
        else:
            active_demands.append(d)
    n_act = len(active_demands)
    row_of_d = {d: i for i, d in enumerate(active_demands)}

    # Build RMP_1 (T2.pdf §7.2-7.4)
    t_build0 = time.perf_counter()
    n_bud_rows = T - 1
    budget_row_start = n_act + n_load_rows
    total_rows = n_act + n_load_rows + n_bud_rows

    # Always keep DEFAULT_ECMP as guaranteed feasible incumbent
    best_paths = default_paths(inst)
    best_ev = evaluate_solution(inst, ecmp, best_paths, return_full_vector=True)
    first_feasible_s = time.perf_counter() - t_solve0

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(n_threads)))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("solver", "simplex"))
    _ok(h.setOptionValue("primal_feasibility_tolerance", 1e-8))
    _ok(h.setOptionValue("dual_feasibility_tolerance", 1e-8))

    row_lower = [1.0] * n_act + [-hp.kHighsInf] * n_load_rows + [-hp.kHighsInf] * n_bud_rows
    row_upper = [1.0] * n_act + [0.0] * n_load_rows + [float(inst.budgets[t]) for t in range(1, T)]
    _ok(h.addRows(total_rows, row_lower, row_upper, 0, [], [], []))

    # Variable 0 is z (MLU >= 0) with -1.0 in every load row
    z_rows = list(range(n_act, n_act + n_load_rows))
    z_vals = [-1.0] * n_load_rows
    _ok(h.addCols(1, [1.0], [0.0], [hp.kHighsInf], n_load_rows, [0], z_rows, z_vals))

    # Precompute all-period reachability mask for diagonal H_cap
    reach_all = np.ones((inst.n, inst.n), dtype=np.int8)
    for t in range(T):
        reach_all &= ecmp.periods[t].reach

    cols: list[tuple[int, tuple[tuple[int, ...], ...]]] = []
    pools: list[set[tuple[tuple[int, ...], ...]]] = [set() for _ in range(D)]

    def add_traj_cols(items: list[tuple[int, tuple[tuple[int, ...], ...]]]) -> None:
        if not items:
            return
        starts: list[int] = []
        indices: list[int] = []
        values: list[float] = []
        for d, traj in items:
            starts.append(len(indices))
            indices.append(row_of_d[d])
            values.append(1.0)
            for t in range(T):
                vol_dt = float(inst.vol[t, d])
                if vol_dt > 0.0:
                    flow = ecmp.get_path_flow_dict(t, traj[t])
                    off = n_act + live_offsets[t]
                    lm = live_maps[t]
                    for a, frac in flow.items():
                        li = lm.get(a)
                        if li is not None:
                            indices.append(off + li)
                            values.append((vol_dt * frac) / float(inst.cap[a]))
                if t >= 1:
                    cost = seg_dist(traj[t - 1], traj[t])
                    if cost > 0:
                        indices.append(budget_row_start + (t - 1))
                        values.append(float(cost))
            cols.append((d, traj))
            pools[d].add(traj)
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

    # Initial pool: all-default trajectory per active demand
    init_trajs = [(d, tuple(inst.demands[d] for _ in range(T))) for d in active_demands]
    add_traj_cols(init_trajs)
    build_s = time.perf_counter() - t_build0

    # Anytime checkpoints
    ckpt_list = sorted(checkpoints_s)
    ckpt_res: dict[float, dict] = {}
    pool_dirty_since_mip = False

    def snapshot_due(now_s: float) -> None:
        for cp in ckpt_list:
            if cp not in ckpt_res and now_s >= cp:
                ckpt_res[cp] = {
                    "peak_mlu": best_ev["peak_mlu"],
                    "peak_mlu_6dp": best_ev["peak_mlu_6dp"],
                    "feasible": best_ev["feasible"],
                }

    def solve_pool_milp_inplace(mip_slice_s: float) -> float:
        nonlocal best_paths, best_ev, pool_dirty_since_mip
        t_m0 = time.perf_counter()
        n_c = len(cols)
        if n_c == 0 or mip_slice_s < 0.05:
            return 0.0
        col_idx = np.arange(1, 1 + n_c, dtype=np.int32)
        _ok(h.changeColsIntegrality(n_c, col_idx, np.full(n_c, hp.HighsVarType.kInteger, dtype=np.uint8)))
        _ok(h.setOptionValue("mip_rel_gap", 1e-6))
        _ok(h.setOptionValue("time_limit", mip_slice_s + h.getRunTime()))
        _ok(h.run())
        info = h.getInfo()
        if info.primal_solution_status == hp.SolutionStatus.kSolutionStatusFeasible:
            cv = np.asarray(h.getSolution().col_value, dtype=np.float64)
            cand_paths = default_paths(inst)
            chosen = set()
            for j, (d, traj) in enumerate(cols):
                if cv[j + 1] > 0.5 and d not in chosen:
                    chosen.add(d)
                    cand_paths[d] = list(traj)
            if len(chosen) == n_act:
                ev_c = evaluate_solution(inst, ecmp, cand_paths, return_full_vector=True)
                if ev_c["feasible"]:
                    cmp_lex, _ = lex_compare_6dp(ev_c["lex_vector_6dp"], best_ev["lex_vector_6dp"])
                    if cmp_lex < 0:
                        best_paths = cand_paths
                        best_ev = ev_c
        # Restore continuous LP variables for continued CG
        _ok(h.changeColsIntegrality(n_c, col_idx, np.full(n_c, hp.HighsVarType.kContinuous, dtype=np.uint8)))
        pool_dirty_since_mip = False
        return time.perf_counter() - t_m0

    # Reserve final 20% (capped at 60s) for final pool MILP
    final_mip_reserve = min(60.0, max(0.5, 0.20 * time_limit_s))
    cg_deadline = t_solve0 + max(0.2, time_limit_s - final_mip_reserve)
    # Scheduled intermediate MILP snapshot triggers before 10s and 60s
    inter_triggers = []
    if time_limit_s >= 10.0:
        inter_triggers.append((8.0, 1.8, 10.0))
    if time_limit_s >= 60.0:
        inter_triggers.append((50.0, 9.0, 60.0))
    triggered = set()

    pricing_s = 0.0
    lp_s = 0.0
    mip_s = 0.0
    cg_rounds = 0
    cg_converged = False
    z_lp = None
    max_cols_guard = 250000
    max_rounds = 80
    status_note = "IN_PROGRESS"

    for rnd in range(max_rounds):
        elapsed = time.perf_counter() - t_solve0
        snapshot_due(elapsed)
        # Check intermediate anytime MILP trigger
        for trig_t, slice_s, cp_target in inter_triggers:
            if cp_target not in triggered and elapsed >= trig_t and pool_dirty_since_mip:
                triggered.add(cp_target)
                mip_s += solve_pool_milp_inplace(min(slice_s, max(0.1, deadline - time.perf_counter() - 0.5)))
                snapshot_due(time.perf_counter() - t_solve0)

        rem_cg = cg_deadline - time.perf_counter()
        if rem_cg < 0.05 or len(cols) >= max_cols_guard:
            break

        tl0 = time.perf_counter()
        _ok(h.setOptionValue("time_limit", rem_cg + h.getRunTime()))
        _ok(h.run())
        lp_s += time.perf_counter() - tl0
        st = h.getModelStatus()
        if st == hp.HighsModelStatus.kTimeLimit:
            status_note = "LP_TIMEOUT"
            break
        if st != hp.HighsModelStatus.kOptimal:
            status_note = f"HIGHS_{h.modelStatusToString(st)}"
            break
        cg_rounds = rnd + 1
        z_lp = float(h.getObjectiveValue())
        sol = h.getSolution()
        row_dual = np.asarray(sol.row_dual, dtype=np.float64)
        alpha = row_dual[:n_act]
        gamma = [0.0] + [float(max(0.0, -row_dual[budget_row_start + (t - 1)])) for t in range(1, T)]

        # Extract per-period eta/cap and build W_t ONCE for periods with positive dual mass
        tp0 = time.perf_counter()
        W_by_t: list[np.ndarray | None] = [None] * T
        active_periods: list[int] = []
        for t in range(T):
            off = n_act + live_offsets[t]
            lt = live_by_t[t]
            eta_t = np.maximum(0.0, -row_dual[off : off + len(lt)])
            if len(eta_t) > 0 and float(eta_t.max()) > 1e-12:
                aw = np.zeros(inst.m, dtype=np.float64)
                aw[ecmp.periods[t].live_arcs] = eta_t / inst.cap[ecmp.periods[t].live_arcs]
                W_by_t[t] = ecmp.compute_segment_weight_matrix(t, aw)
                active_periods.append(t)

        if not active_periods:
            cg_converged = True
            pricing_s += time.perf_counter() - tp0
            break

        eps_rc = 1e-7 * max(1.0, z_lp)
        # Filter to demands with alpha_d > eps_rc (exact mathematical optimality filter)
        cand_demands = [
            (float(alpha[i]), active_demands[i])
            for i in range(n_act)
            if float(alpha[i]) > eps_rc
        ]
        cand_demands.sort(key=lambda x: -x[0])

        more: list[tuple[int, tuple[tuple[int, ...], ...]]] = []
        seen_batch: set[tuple[int, tuple[tuple[int, ...], ...]]] = set()
        topk_cache: dict[tuple[int, int, int], list[tuple[float, tuple[int, ...]]]] = {}
        # Limit pricing work per round on huge instances so CG cycles cleanly
        max_new_per_round = 1500

        for idx_c, (alpha_d, d) in enumerate(cand_demands):
            if idx_c % 16 == 0 and time.perf_counter() >= cg_deadline:
                break
            s, dst = inst.demands[d]
            # 1) Exact diagonal search (Proposition 15)
            W_sum = np.zeros((inst.n, inst.n), dtype=np.float64)
            has_pos_vol = False
            for t in active_periods:
                vt = float(inst.vol[t, d])
                if vt > 0.0:
                    W_sum += vt * W_by_t[t]
                    has_pos_vol = True
            if not has_pos_vol:
                continue
            v_diag, p_diag_arr, p_diag_len = _diag_exact_khop(
                inst.n, inst.K, s, dst, W_sum, reach_all, alpha_d - eps_rc
            )
            best_v = v_diag
            best_traj: tuple[tuple[int, ...], ...] | None = None
            if p_diag_len > 0:
                p_diag = tuple(int(p_diag_arr[j]) for j in range(p_diag_len))
                if not _has_repeated_seg(p_diag):
                    best_traj = tuple(p_diag for _ in range(T))

            # 2) Off-diagonal top-Kcand chain DP (Algorithm 3) with CommonGuard on zero-volume periods
            cand_lists: list[list[tuple[float, tuple[int, ...]]]] = []
            possible_off = True
            for t in range(T):
                vt = float(inst.vol[t, d])
                Wt = W_by_t[t]
                if (commonguard and vt == 0.0) or Wt is None or vt == 0.0:
                    # Carry forward previous period candidates at 0 load cost
                    if t > 0 and cand_lists[-1]:
                        cand_lists.append([(0.0, p) for _, p in cand_lists[-1]])
                    else:
                        cand_lists.append([(0.0, (s, dst))])
                    continue
                lim_t = alpha_d / vt
                # Always include direct path & top-Kcand
                ck = (t, s, dst)
                cached = topk_cache.get(ck)
                if cached is None:
                    raw_paths = _topk_bounded_hop_paths(
                        inst.n, inst.K, s, dst, Wt, ecmp.periods[t].reach, kcand, lim_t + 1e-12
                    )
                    topk_cache[ck] = raw_paths
                else:
                    raw_paths = cached
                scaled_list = [(vt * c, p) for c, p in raw_paths if vt * c < alpha_d]
                if not scaled_list:
                    possible_off = False
                    break
                cand_lists.append(scaled_list)

            if possible_off:
                v_off, traj_off = _chain_dp_topk(T, cand_lists, gamma)
                if traj_off is not None and v_off < best_v - 1e-12:
                    best_v = v_off
                    best_traj = traj_off

            if best_traj is not None and best_v < alpha_d - eps_rc:
                if best_traj not in pools[d] and (d, best_traj) not in seen_batch:
                    more.append((d, best_traj))
                    seen_batch.add((d, best_traj))
                    if len(more) >= max_new_per_round:
                        break

        pricing_s += time.perf_counter() - tp0
        if not more:
            if time.perf_counter() < cg_deadline:
                cg_converged = True
            break
        add_traj_cols(more)
        pool_dirty_since_mip = True

    # Final pool MILP within remaining time budget
    rem_final = max(0.1, deadline - time.perf_counter())
    if pool_dirty_since_mip or len(cols) > n_act:
        mip_s += solve_pool_milp_inplace(rem_final)

    solve_wall_s = time.perf_counter() - t_solve0
    # Record all checkpoints within time_limit_s
    for cp in ckpt_list:
        if cp not in ckpt_res:
            if cp <= time_limit_s + 1e-6:
                ckpt_res[cp] = {
                    "peak_mlu": best_ev["peak_mlu"],
                    "peak_mlu_6dp": best_ev["peak_mlu_6dp"],
                    "feasible": best_ev["feasible"],
                }
            else:
                ckpt_res[cp] = None

    z_lp_val = float(z_lp) if z_lp is not None else float(best_ev["peak_mlu"])
    z_ip_val = float(best_ev["peak_mlu"])
    lp_ip_gap_pct = max(0.0, 100.0 * (z_ip_val - z_lp_val) / z_lp_val) if z_lp_val > 1e-12 else 0.0
    mcf_gap_pct = (100.0 * (z_ip_val - mcf_lb_peak) / mcf_lb_peak) if mcf_lb_peak > 0 else 0.0

    if cg_converged and status_note == "IN_PROGRESS":
        status = "OPTIMAL_POOL"
    elif status_note == "LP_TIMEOUT":
        status = "FEASIBLE_TIMEOUT"
    elif len(cols) == n_act:
        status = "DEFAULT_ONLY_NO_GAIN"
    else:
        status = "FEASIBLE_TIMEOUT"

    summary = {
        "instance": inst.name,
        "baseline": "T2_TCG_Diag",
        "threads": n_threads,
        "commonguard": "true" if commonguard else "false",
        "status": status,
        "feasible": "true" if best_ev["feasible"] else "false",
        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
        "build_s": round(build_s, 5),
        "solve_wall_s": round(solve_wall_s, 5),
        "end_to_end_s": round(ecmp.preprocess_s + solve_wall_s, 5),
        "first_feasible_s": round(first_feasible_s, 5),
        "pricing_s": round(pricing_s, 5),
        "lp_s": round(lp_s, 5),
        "mip_s": round(mip_s, 5),
        "cg_rounds": cg_rounds,
        "pool_size": len(cols),
        "cg_converged": "true" if cg_converged else "false",
        "all_zero_guard_demands": all_zero_guard,
        "lp_obj": round(z_lp_val, 8),
        "peak_mlu": round(z_ip_val, 8),
        "peak_mlu_6dp": round(best_ev["peak_mlu_6dp"], 6),
        "mcf_lb_peak": round(mcf_lb_peak, 8),
        "mcf_gap_pct": round(mcf_gap_pct, 4),
        "lp_ip_gap_pct": round(lp_ip_gap_pct, 4),
        "max_budget_sat": round(best_ev["max_budget_sat"], 6),
        "n_tight_90": best_ev["n_tight_90"],
        "n_tight_100": best_ev["n_tight_100"],
        "n_nondefault_dt": best_ev["n_nondefault_dt"],
        "zero_vol_budget_sum": sum(best_ev["zero_vol_budget_used"]),
        "nonzero_vol_budget_sum": sum(best_ev["nonzero_vol_budget_used"]),
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }
    for cp in [1.0, 10.0, 60.0, 300.0]:
        tag = f"{int(cp)}s"
        c = ckpt_res.get(cp)
        summary[f"mlu_{tag}"] = f"{c['peak_mlu_6dp']:.6f}" if c is not None else "UNRUN"
        summary[f"feas_{tag}"] = ("true" if c["feasible"] else "false") if c is not None else "UNRUN"
    return summary, best_paths


def _load_mcf_peak_map(or_run_dir: str | None) -> dict[str, float]:
    if not or_run_dir:
        return {}
    from pathlib import Path
    from ledger import read_csv_rows
    p = Path(or_run_dir) / "or_summary.csv"
    if not p.is_file():
        return {}
    return {row["instance"]: float(row["mcf_lb_peak"]) for row in read_csv_rows(p)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--instances", nargs="+", default=None)
    parser.add_argument("--time-limit", type=float, default=float(CONFIG["main_time_limit_s"]))
    parser.add_argument("--checkpoints", nargs="+", type=float, default=list(CONFIG["anytime_checkpoints_s"]))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--commonguard", choices=["on", "off"], default="on")
    parser.add_argument("--kcand", type=int, default=int(CONFIG["t2_kcand"]))
    parser.add_argument("--or-run-dir", default=None)
    args = parser.parse_args()

    jit_s = warmup_numba()
    digest, _ = verify_shared_dataset()
    names = args.instances if args.instances else ALL_INSTANCE_NAMES
    cg_on = args.commonguard == "on"
    mcf_map = _load_mcf_peak_map(args.or_run_dir)

    run = Run(
        run_id=args.run_id,
        paper_id="T2",
        implementation_source="REIMPLEMENTED",
        parity_tier="P2",
        validity_scope="FULL" if set(names) == set(ALL_INSTANCE_NAMES) else f"SUBSET:{','.join(names)}",
        statistical_unit="instance",
        n_threads=args.threads,
        commonguard=cg_on,
        instrumentation_mode="Clean+LightweightTiming",
        reused_from_library=True,
        shared_asset_digest=digest,
        sources=["instances.py", "core_ecmp.py", "evaluator.py", "baseline_t2_tcg.py"],
        extra_config={
            "instances": names,
            "time_limit_s": args.time_limit,
            "checkpoints_s": args.checkpoints,
            "kcand": args.kcand,
            "commonguard": cg_on,
        },
    )

    def action(r: Run) -> None:
        summary_rows = []
        sol_dir = r.out / "solutions"
        sol_dir.mkdir(exist_ok=True)
        for name in names:
            if r.cpu_total_remaining() < 300.0:
                r.log(f"CPU_HARD_CAP reached before {name}, stopping")
                r.partial = True
                break
            inst = load_instance(name)
            ecmp = ECMPModel(inst)
            srow, paths = solve_t2_tcg_instance(
                inst,
                ecmp,
                time_limit_s=args.time_limit,
                checkpoints_s=args.checkpoints,
                commonguard=cg_on,
                n_threads=args.threads,
                kcand=args.kcand,
                mcf_lb_peak=mcf_map.get(name, 0.0),
            )
            summary_rows.append(srow)
            save_solution_gz(sol_dir / f"{name}_T2_TCG_Diag.json.gz", name, paths)
            r.log(
                f"T2_TCG {name} cg={cg_on} t={args.threads} status={srow['status']} "
                f"mlu={srow['peak_mlu_6dp']} lb={srow['mcf_lb_peak']:.6f} gap={srow['mcf_gap_pct']:.2f}% "
                f"rounds={srow['cg_rounds']} pool={srow['pool_size']} solve={srow['solve_wall_s']:.2f}s rss={srow['peak_rss_mb']:.1f}MB"
            )
            ecmp.clear_caches()
            del ecmp
        write_csv_checked(r.out / "t2_tcg_summary.csv", summary_rows)

    return run.execute(action, jit_warmup_s=jit_s)


if __name__ == "__main__":
    raise SystemExit(main())
