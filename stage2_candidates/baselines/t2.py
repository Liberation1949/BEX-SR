"""CoW 00B T2_TCG_Diag, pricing plus trajectory chain, with exact guard and cold stop."""
from __future__ import annotations
from itertools import pairwise
import time
import highspy as hp
from .common import run_mip
import numpy as np
from .common import (CONFIG, ECMPModel, Instance, require, seg_dist, default_paths,
                     evaluate_solution, lex_compare_6dp, _diag_exact_khop)

import heapq

def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in T2 TCG")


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
    """Bounded best-first shortlist of simple paths on nonnegative dense segment matrix W."""
    if cost_limit <= 0.0 or reach[src, dst] == 0:
        return []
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

    # Fast shortlist per node: pick top-12 cheapest outgoing neighbors + dst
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
    zero: list[bool],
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
                if zero[t] and sj!=prev_ss[i]:
                    continue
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
    if not np.isfinite(best_val):
        return np.inf, None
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
    pool_attempts=decoded=0

    def snapshot_due(now_s: float) -> None:
        for cp in ckpt_list:
            if cp not in ckpt_res and now_s >= cp:
                ckpt_res[cp] = {
                    "peak_mlu": best_ev["peak_mlu"],
                    "peak_mlu_6dp": best_ev["peak_mlu_6dp"],
                    "feasible": best_ev["feasible"],
                }

    def solve_pool_milp_inplace(mip_slice_s: float) -> float:
        nonlocal best_paths, best_ev, pool_dirty_since_mip, pool_attempts, decoded
        t_m0 = time.perf_counter()
        n_c = len(cols)
        if n_c == 0 or mip_slice_s < 0.05:
            return 0.0
        col_idx = np.arange(1, 1 + n_c, dtype=np.int32)
        _ok(h.changeColsIntegrality(n_c, col_idx, np.full(n_c, hp.HighsVarType.kInteger, dtype=np.uint8)))
        _ok(h.setOptionValue("mip_rel_gap", 1e-6))
        pool_attempts+=1
        # Known integer start, from this cell only. HiGHS tracks cumulative run time.
        seed=np.zeros(n_c,dtype=np.float64)
        for j,(d,tr) in enumerate(cols):
            if tr==tuple(best_paths[d]):
                seed[j]=1
        _ok(h.setSolution(n_c,col_idx,seed))
        _ok(h.setOptionValue("time_limit", max(0.,min(mip_slice_s, deadline-time.perf_counter())) + h.getRunTime()))
        _ok(run_mip(h,deadline))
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
                    decoded+=1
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
        # Reduced-cost shortlist for proposal generation only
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
            if time.perf_counter() >= cg_deadline:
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
                        inst.n, inst.K, s, dst, Wt, ecmp.periods[t].reach, kcand, lim_t
                    )
                    topk_cache[ck] = raw_paths
                else:
                    raw_paths = cached
                scaled_list = [(vt * c, p) for c, p in raw_paths if vt * c < alpha_d]
                if not scaled_list:
                    possible_off = False
                    break
                cand_lists.append(scaled_list)

            if best_traj is not None and not all(ecmp.is_reachable(tt,u,v) for tt,row in enumerate(best_traj) for u,v in pairwise(row)):
                best_traj=None
            if possible_off:
                v_off, traj_off = _chain_dp_topk(T, cand_lists, gamma, [not x for x in inst.vol[:,d]])
                if traj_off is not None and v_off < best_v and all(ecmp.is_reachable(tt,u,v) for tt,row in enumerate(traj_off) for u,v in pairwise(row)):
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
    rem_final = max(0., deadline - time.perf_counter())
    if pool_dirty_since_mip or len(cols) > n_act:
        mip_s += solve_pool_milp_inplace(rem_final)

    solve_wall_s = time.perf_counter() - t_solve0

    return dict(cg_rounds=cg_rounds,pool_size=len(cols),build_s=build_s,
                cg_stopped=cg_converged,status_note=status_note,pricing_s=pricing_s,
                mip_s=mip_s,lp_s=lp_s,integer_pools=pool_attempts,
                decoded_pools=decoded,elapsed_s=solve_wall_s), best_paths
