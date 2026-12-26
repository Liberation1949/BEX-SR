"""Baseline 4 · SRLS (Level B x P3): faithful SRLS.pdf §III-IV local search + strict multi-period kappa_t shell."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
import math
import time

import numpy as np

from core_ecmp import ECMPModel, warmup_numba
from evaluator import default_paths, evaluate_solution, lex_compare_6dp, seg_dist
from instances import ALL_INSTANCE_NAMES, Instance, load_instance, verify_shared_dataset
from ledger import CONFIG, Run, peak_rss_mb, process_cpu_s, require, save_solution_gz, write_csv_checked


def _recompute_loads(inst: Instance, ecmp: ECMPModel, paths: list[list[tuple[int, ...]]]) -> tuple[np.ndarray, list[list[dict[int, float]]], list[int]]:
    T = inst.horizon
    A = inst.m
    loads = np.zeros((T, A), dtype=np.float64)
    arc_d_load: list[list[dict[int, float]]] = [[{} for _ in range(A)] for _ in range(T)]
    budget_used = [0] * T
    for d in range(inst.d_count):
        prev_p = None
        for t in range(T):
            p = paths[d][t]
            if t >= 1:
                budget_used[t] += seg_dist(prev_p, p)
            prev_p = p
            vd = float(inst.vol[t, d])
            if vd > 0.0:
                flow = ecmp.get_path_flow_dict(t, p)
                lt = loads[t]
                at_list = arc_d_load[t]
                for a, frac in flow.items():
                    amt = vd * frac
                    lt[a] += amt
                    at_list[a][d] = amt
    return loads, arc_d_load, budget_used


def _seg_delta_arcs(ecmp: ECMPModel, t: int, rem_segs: list[tuple[int, int]], add_segs: list[tuple[int, int]], vol_d: float) -> dict[int, float]:
    """Compute exact net arc flow change dict[arc] = delta_flow for swapping rem_segs -> add_segs."""
    delta: dict[int, float] = {}
    if vol_d == 0.0:
        return delta
    for u, v in rem_segs:
        aids, fracs = ecmp.get_segment_flow(t, u, v)
        for k in range(len(aids)):
            a = int(aids[k])
            delta[a] = delta.get(a, 0.0) - vol_d * float(fracs[k])
    for u, v in add_segs:
        aids, fracs = ecmp.get_segment_flow(t, u, v)
        for k in range(len(aids)):
            a = int(aids[k])
            delta[a] = delta.get(a, 0.0) + vol_d * float(fracs[k])
    return delta


def _has_repeated_seg(p: tuple[int, ...]) -> bool:
    s = set()
    for i in range(len(p) - 1):
        e = (p[i], p[i + 1])
        if e in s:
            return True
        s.add(e)
    return False


def _budget_ok_and_deltas(
    paths_d: list[tuple[int, ...]],
    t: int,
    new_p: tuple[int, ...],
    budget_used: list[int],
    budgets: list[int],
    T: int,
) -> tuple[bool, int, int]:
    old_p = paths_d[t]
    if new_p == old_p:
        return False, 0, 0
    d_prev = 0
    d_next = 0
    if t >= 1:
        old_c = seg_dist(paths_d[t - 1], old_p)
        new_c = seg_dist(paths_d[t - 1], new_p)
        d_prev = new_c - old_c
        if budget_used[t] + d_prev > budgets[t]:
            return False, 0, 0
    if t < T - 1:
        old_c2 = seg_dist(old_p, paths_d[t + 1])
        new_c2 = seg_dist(new_p, paths_d[t + 1])
        d_next = new_c2 - old_c2
        if budget_used[t + 1] + d_next > budgets[t + 1]:
            return False, 0, 0
    return True, d_prev, d_next


def _eval_candidate_move(
    inst: Instance,
    ecmp: ECMPModel,
    t: int,
    d: int,
    old_p: tuple[int, ...],
    new_p: tuple[int, ...],
    rem_segs: list[tuple[int, int]],
    add_segs: list[tuple[int, int]],
    loads_t: np.ndarray,
    cur_t_mlu: float,
    global_peak_mlu: float,
) -> tuple[float, float, dict[int, float]]:
    """Return (new_t_mlu, sq_delta_tiebreak, delta_dict) without mutating state."""
    vd = float(inst.vol[t, d])
    delta = _seg_delta_arcs(ecmp, t, rem_segs, add_segs, vd)
    if not delta:
        return cur_t_mlu, 0.0, delta
    # Exact local check on impacted arcs
    cap = inst.cap
    worst_impacted = 0.0
    sq_delta = 0.0
    for a, dv in delta.items():
        if dv == 0.0:
            continue
        old_l = float(loads_t[a])
        new_l = old_l + dv
        if new_l < 0.0:
            new_l = 0.0
        ca = float(cap[a])
        ou = old_l / ca
        nu = new_l / ca
        if nu > worst_impacted:
            worst_impacted = nu
        sq_delta += (nu * nu - ou * ou)
    if worst_impacted > global_peak_mlu + 1e-12:
        return worst_impacted, sq_delta, delta
    # Exact period MLU: if impacted worst < cur_t_mlu and old max wasn't reduced, cur_t_mlu stays
    new_t_mlu = max(worst_impacted, float(np.max(loads_t / cap)))
    # If move actually reduced the previous max arc, recompute exact max with delta applied
    if cur_t_mlu >= worst_impacted - 1e-12:
        saved = []
        for a, dv in delta.items():
            saved.append((a, loads_t[a]))
            nl = loads_t[a] + dv
            loads_t[a] = nl if nl > 0.0 else 0.0
        new_t_mlu = float(np.max(loads_t / cap))
        for a, ov in saved:
            loads_t[a] = ov
    return new_t_mlu, sq_delta, delta


def _apply_move(
    inst: Instance,
    ecmp: ECMPModel,
    paths: list[list[tuple[int, ...]]],
    loads: np.ndarray,
    arc_d_load: list[list[dict[int, float]]],
    budget_used: list[int],
    t: int,
    d: int,
    new_p: tuple[int, ...],
    d_prev: int,
    d_next: int,
    delta: dict[int, float],
) -> None:
    old_p = paths[d][t]
    paths[d][t] = new_p
    if t >= 1:
        budget_used[t] += d_prev
    if t < inst.horizon - 1:
        budget_used[t + 1] += d_next
    vd = float(inst.vol[t, d])
    if vd > 0.0:
        lt = loads[t]
        for a, dv in delta.items():
            nl = lt[a] + dv
            lt[a] = nl if nl > 0.0 else 0.0
        # Update arc_d_load for impacted arcs strictly from new_p vs old_p
        old_flow = ecmp.get_path_flow_dict(t, old_p)
        new_flow = ecmp.get_path_flow_dict(t, new_p)
        at_list = arc_d_load[t]
        for a in old_flow:
            if a not in new_flow:
                at_list[a].pop(d, None)
        for a, frac in new_flow.items():
            amt = vd * frac
            if amt > 0.0:
                at_list[a][d] = amt


def _try_best_move_for_demand(
    inst: Instance,
    ecmp: ECMPModel,
    rng: np.random.Generator,
    paths: list[list[tuple[int, ...]]],
    loads: np.ndarray,
    arc_d_load: list[list[dict[int, float]]],
    budget_used: list[int],
    t: int,
    a_star: int,
    d: int,
    cur_t_mlu: float,
    ref_peak_mlu: float,
    max_cand_per_op: int = 32,
) -> bool:
    """Evaluate SRLS insert/remove/replace/reset moves on (d, t) with O(1) R-guard & strict kappa_t pruning."""
    T = inst.horizon
    n = inst.n
    K = inst.K
    old_p = paths[d][t]
    r = len(old_p) - 1
    R = ecmp.get_arc_sensitivity_matrix(t, a_star)
    reach = ecmp.periods[t].reach
    p_nodes = set(old_p)

    # Current sensitivity sum on a_star for old_p
    cur_r = 0.0
    seg_r = [0.0] * r
    for i in range(r):
        sr = float(R[old_p[i], old_p[i + 1]])
        seg_r[i] = sr
        cur_r += sr

    best_key = (ref_peak_mlu, 0.0)
    best_move = None
    loads_t = loads[t]

    def consider(new_p: tuple[int, ...], rem_segs: list[tuple[int, int]], add_segs: list[tuple[int, int]]) -> None:
        nonlocal best_key, best_move
        ok_b, dp, dn = _budget_ok_and_deltas(paths[d], t, new_p, budget_used, inst.budgets, T)
        if not ok_b:
            return
        if _has_repeated_seg(new_p):
            return
        new_t_mlu, sq_d, delta = _eval_candidate_move(
            inst, ecmp, t, d, old_p, new_p, rem_segs, add_segs, loads_t, cur_t_mlu, ref_peak_mlu
        )
        # Accept strict improvement on peak MLU, or equal peak MLU with strictly lower sq utilization
        if new_t_mlu < best_key[0] - 1e-12 or (abs(new_t_mlu - best_key[0]) <= 1e-12 and sq_d < best_key[1] - 1e-10):
            best_key = (new_t_mlu, sq_d)
            best_move = (new_p, dp, dn, delta)

    # 1) Reset move (if r > 1)
    if r > 1 and reach[old_p[0], old_p[-1]]:
        dr = float(R[old_p[0], old_p[-1]]) - cur_r
        if dr < -1e-12:
            consider((old_p[0], old_p[-1]), list(pairwise(old_p)), [(old_p[0], old_p[-1])])

    # 2) Remove moves (if r >= 2)
    if r >= 2:
        for pos in range(1, r):
            u, w, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
            if not reach[u, v]:
                continue
            dr = float(R[u, v]) - (seg_r[pos - 1] + seg_r[pos])
            if dr < -1e-12:
                new_p = old_p[:pos] + old_p[pos + 1 :]
                consider(new_p, [(u, w), (w, v)], [(u, v)])

    # 3) Insert moves (if r < K) — vectorized O(V) R-guard per position
    if r < K:
        for pos in range(r):
            u, v = old_p[pos], old_p[pos + 1]
            dr_vec = R[u, :] + R[:, v] - seg_r[pos]
            mask = (dr_vec < -1e-9) & (reach[u, :] == 1) & (reach[:, v] == 1)
            for x in p_nodes:
                mask[x] = False
            cands = np.flatnonzero(mask)
            if len(cands) == 0:
                continue
            if len(cands) > max_cand_per_op:
                vals = dr_vec[cands]
                top = np.argpartition(vals, max_cand_per_op)[:max_cand_per_op]
                cands = cands[top]
                cands = cands[np.argsort(dr_vec[cands])]
            else:
                cands = cands[np.argsort(dr_vec[cands])]
            for m_node in cands.tolist():
                new_p = old_p[: pos + 1] + (m_node,) + old_p[pos + 1 :]
                consider(new_p, [(u, v)], [(u, m_node), (m_node, v)])

    # 4) Replace moves (if r >= 2) — vectorized O(V) R-guard per waypoint
    if r >= 2:
        for pos in range(1, r):
            u, w, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
            dr_vec = R[u, :] + R[:, v] - (seg_r[pos - 1] + seg_r[pos])
            mask = (dr_vec < -1e-9) & (reach[u, :] == 1) & (reach[:, v] == 1)
            for x in p_nodes:
                mask[x] = False
            cands = np.flatnonzero(mask)
            if len(cands) == 0:
                continue
            if len(cands) > max_cand_per_op:
                vals = dr_vec[cands]
                top = np.argpartition(vals, max_cand_per_op)[:max_cand_per_op]
                cands = cands[top]
                cands = cands[np.argsort(dr_vec[cands])]
            else:
                cands = cands[np.argsort(dr_vec[cands])]
            for m_node in cands.tolist():
                new_p = old_p[:pos] + (m_node,) + old_p[pos + 1 :]
                consider(new_p, [(u, w), (w, v)], [(u, m_node), (m_node, v)])

    if best_move is not None:
        new_p, dp, dn, delta = best_move
        _apply_move(inst, ecmp, paths, loads, arc_d_load, budget_used, t, d, new_p, dp, dn, delta)
        return True
    return False


def _vns_perturb(
    inst: Instance,
    ecmp: ECMPModel,
    rng: np.random.Generator,
    paths: list[list[tuple[int, ...]]],
    loads: np.ndarray,
    arc_d_load: list[list[dict[int, float]]],
    budget_used: list[int],
    t_range: list[int],
    commonguard: bool,
) -> bool:
    """SRLS.pdf §III.C perturbation: forced random legal remove or reset move (with optional non-CommonGuard noise)."""
    T = inst.horizon
    # With CommonGuard OFF, occasionally touch a random zero-volume demand (simulates unguarded perturbation)
    if not commonguard and rng.random() < 0.10:
        zero_cands = [(t, d) for t in t_range for d in range(inst.d_count) if inst.vol[t, d] == 0.0]
        if zero_cands:
            t, d = zero_cands[int(rng.integers(0, len(zero_cands)))]
            old_p = paths[d][t]
            if len(old_p) == 2 and inst.K >= 2:
                # Insert random reachable waypoint
                m = int(rng.integers(0, inst.n))
                if m != old_p[0] and m != old_p[1] and ecmp.is_reachable(t, old_p[0], m) and ecmp.is_reachable(t, m, old_p[1]):
                    new_p = (old_p[0], m, old_p[1])
                    ok_b, dp, dn = _budget_ok_and_deltas(paths[d], t, new_p, budget_used, inst.budgets, T)
                    if ok_b:
                        _apply_move(inst, ecmp, paths, loads, arc_d_load, budget_used, t, d, new_p, dp, dn, {})
                        return True
            elif len(old_p) > 2:
                new_p = (old_p[0], old_p[-1])
                ok_b, dp, dn = _budget_ok_and_deltas(paths[d], t, new_p, budget_used, inst.budgets, T)
                if ok_b:
                    _apply_move(inst, ecmp, paths, loads, arc_d_load, budget_used, t, d, new_p, dp, dn, {})
                    return True

    # Collect non-default demand-periods in t_range
    cands = [(t, d) for t in t_range for d in range(inst.d_count) if len(paths[d][t]) > 2 and (not commonguard or inst.vol[t, d] > 0.0)]
    if not cands:
        return False
    t, d = cands[int(rng.integers(0, len(cands)))]
    old_p = paths[d][t]
    r = len(old_p) - 1
    if rng.random() < 0.5 or r == 2:
        new_p = (old_p[0], old_p[-1])
        rem_s = list(pairwise(old_p))
        add_s = [(old_p[0], old_p[-1])]
    else:
        pos = int(rng.integers(1, r))
        new_p = old_p[:pos] + old_p[pos + 1 :]
        rem_s = [(old_p[pos - 1], old_p[pos]), (old_p[pos], old_p[pos + 1])]
        add_s = [(old_p[pos - 1], old_p[pos + 1])]
    if not all(ecmp.is_reachable(t, u, v) for u, v in add_s):
        return False
    ok_b, dp, dn = _budget_ok_and_deltas(paths[d], t, new_p, budget_used, inst.budgets, T)
    if not ok_b:
        return False
    delta = _seg_delta_arcs(ecmp, t, rem_s, add_s, float(inst.vol[t, d]))
    _apply_move(inst, ecmp, paths, loads, arc_d_load, budget_used, t, d, new_p, dp, dn, delta)
    return True


def _pick_demand_on_arc(rng: np.random.Generator, arc_demands: dict[int, float], inst: Instance, t: int, commonguard: bool) -> int | None:
    """SRLS.pdf eq. (2) with beta = 1: select demand proportional to load(d, a*, t)."""
    if not arc_demands:
        return None
    ds = list(arc_demands.keys())
    ws = np.array([arc_demands[d] for d in ds], dtype=np.float64)
    total = float(ws.sum())
    if total <= 0.0:
        return None
    r = rng.random() * total
    acc = 0.0
    for d, w in zip(ds, ws):
        acc += float(w)
        if r <= acc:
            if commonguard and inst.vol[t, d] == 0.0:
                continue
            return d
    return ds[-1]


def solve_srls_instance(
    inst: Instance,
    ecmp: ECMPModel,
    time_limit_s: float,
    checkpoints_s: list[float],
    commonguard: bool = True,
    seed: int = 0,
    mcf_lb_peak: float = 0.0,
) -> tuple[dict, list[list[tuple[int, ...]]]]:
    t_solve0 = time.perf_counter()
    cpu0 = process_cpu_s()
    deadline = t_solve0 + time_limit_s
    rng = np.random.default_rng(seed)

    T = inst.horizon
    cap = inst.cap
    paths = default_paths(inst)
    loads, arc_d_load, budget_used = _recompute_loads(inst, ecmp, paths)
    first_feasible_s = time.perf_counter() - t_solve0

    best_paths = [list(row) for row in paths]
    best_ev = evaluate_solution(inst, ecmp, best_paths, return_full_vector=True)
    best_mlu = float(best_ev["peak_mlu"])

    ckpt_list = sorted(checkpoints_s)
    ckpt_res: dict[float, dict] = {}

    def check_ckpts(now_s: float) -> None:
        for cp in ckpt_list:
            if cp not in ckpt_res and now_s >= cp:
                # Re-evaluate best_paths strictly from scratch at checkpoint
                ev_cp = evaluate_solution(inst, ecmp, best_paths, return_full_vector=False)
                ckpt_res[cp] = {
                    "peak_mlu": ev_cp["peak_mlu"],
                    "peak_mlu_6dp": ev_cp["peak_mlu_6dp"],
                    "feasible": ev_cp["feasible"],
                }

    # Phase 1: fast sequential warm-start t = 0..T-1 (<= min(0.75s, 0.4 * time_limit_s))
    p1_total = min(0.75, 0.40 * time_limit_s)
    p1_slice = p1_total / max(1, T)
    iters = 0
    accepted = 0
    vns_steps = 0
    max_cand = 64 if inst.n <= 200 else 32

    for t in range(T):
        if t >= 1:
            # Warm-start t from t-1 (0 edits, guaranteed feasible)
            for d in range(inst.d_count):
                paths[d][t] = paths[d][t - 1]
            loads, arc_d_load, budget_used = _recompute_loads(inst, ecmp, paths)
        p1_end = min(deadline, time.perf_counter() + p1_slice)
        while time.perf_counter() < p1_end:
            iters += 1
            utils_t = loads[t] / cap
            a_star = int(np.argmax(utils_t))
            cur_t_mlu = float(utils_t[a_star])
            if cur_t_mlu <= 0.0:
                break
            d = _pick_demand_on_arc(rng, arc_d_load[t][a_star], inst, t, commonguard)
            if d is None:
                break
            if _try_best_move_for_demand(
                inst, ecmp, rng, paths, loads, arc_d_load, budget_used,
                t, a_star, d, cur_t_mlu, cur_t_mlu, max_cand_per_op=max_cand,
            ):
                accepted += 1
        cur_peak = float(np.max(loads / cap[None, :]))
        if cur_peak < best_mlu - 1e-12:
            ev_now = evaluate_solution(inst, ecmp, paths, return_full_vector=True)
            if ev_now["feasible"]:
                best_paths = [list(row) for row in paths]
                best_ev = ev_now
                best_mlu = float(ev_now["peak_mlu"])

    # Phase 2: anytime global multi-period SRLS refinement with VNS perturbation
    stagnant = 0
    since_best = 0
    since_recomp = 0
    all_t = list(range(T))
    early_conv = False
    vns_since_best = 0

    while time.perf_counter() < deadline:
        iters += 1
        if iters % 50 == 0:
            elapsed = time.perf_counter() - t_solve0
            check_ckpts(elapsed)
            if early_conv:
                break
        if since_recomp >= 5000:
            loads, arc_d_load, budget_used = _recompute_loads(inst, ecmp, paths)
            since_recomp = 0

        utils = loads / cap[None, :]
        flat_idx = int(np.argmax(utils))
        t_star, a_star = divmod(flat_idx, inst.m)
        cur_peak = float(utils[t_star, a_star])

        # Stop early ONLY if hitting MCF LB within 1e-7 AND 50,000 VNS iterations without improvement
        if mcf_lb_peak > 0.0 and best_mlu <= mcf_lb_peak + 1e-7 and vns_since_best >= 50000:
            early_conv = True
            break

        d = _pick_demand_on_arc(rng, arc_d_load[t_star][a_star], inst, t_star, commonguard)
        improved = False
        if d is not None:
            improved = _try_best_move_for_demand(
                inst, ecmp, rng, paths, loads, arc_d_load, budget_used,
                t_star, a_star, d, cur_peak, cur_peak, max_cand_per_op=max_cand,
            )

        if improved:
            accepted += 1
            since_recomp += 1
            stagnant = 0
            new_peak = float(np.max(loads / cap[None, :]))
            if new_peak < best_mlu - 1e-12:
                best_paths = [list(row) for row in paths]
                best_mlu = new_peak
                since_best = 0
                vns_since_best = 0
            else:
                since_best += 1
        else:
            stagnant += 1
            since_best += 1
            if stagnant >= 150:
                stagnant = 0
                vns_steps += 1
                vns_since_best += 1
                if _vns_perturb(inst, ecmp, rng, paths, loads, arc_d_load, budget_used, all_t, commonguard):
                    since_recomp += 1
                if since_best >= 300:
                    paths = [list(row) for row in best_paths]
                    loads, arc_d_load, budget_used = _recompute_loads(inst, ecmp, paths)
                    since_best = 0
                    since_recomp = 0

    solve_wall_s = time.perf_counter() - t_solve0
    worker_cpu_s = process_cpu_s() - cpu0

    # Strict final evaluation from scratch
    final_ev = evaluate_solution(inst, ecmp, best_paths, return_full_vector=True)
    require(final_ev["feasible"], f"SRLS produced infeasible solution on {inst.name}: {final_ev['infeasibility_reason']}")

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

    mcf_gap = (100.0 * (final_ev["peak_mlu"] - mcf_lb_peak) / mcf_lb_peak) if mcf_lb_peak > 0 else 0.0
    status = "EARLY_LB_OPT" if early_conv else "TIME_LIMIT_FEASIBLE"
    summary = {
        "instance": inst.name,
        "baseline": "SRLS",
        "threads": 1,
        "commonguard": "true" if commonguard else "false",
        "status": status,
        "feasible": "true" if final_ev["feasible"] else "false",
        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
        "solve_wall_s": round(solve_wall_s, 5),
        "end_to_end_s": round(ecmp.preprocess_s + solve_wall_s, 5),
        "first_feasible_s": round(first_feasible_s, 5),
        "worker_cpu_s": round(worker_cpu_s, 5),
        "iterations": iters,
        "accepted_moves": accepted,
        "vns_perturbations": vns_steps,
        "peak_mlu": round(final_ev["peak_mlu"], 8),
        "peak_mlu_6dp": round(final_ev["peak_mlu_6dp"], 6),
        "mcf_lb_peak": round(mcf_lb_peak, 8),
        "mcf_gap_pct": round(mcf_gap, 4),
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
    return summary, best_paths


def _portfolio_worker(args_tup):
    name, time_limit_s, checkpoints_s, commonguard, seed, mcf_lb_peak = args_tup
    warmup_numba()
    inst = load_instance(name)
    ecmp = ECMPModel(inst)
    srow, paths = solve_srls_instance(inst, ecmp, time_limit_s, checkpoints_s, commonguard, seed, mcf_lb_peak)
    ev = evaluate_solution(inst, ecmp, paths, return_full_vector=True)
    return srow, paths, ev["lex_vector_6dp"]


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

    mcf_map = {}
    if args.or_run_dir:
        from pathlib import Path
        from ledger import read_csv_rows
        p = Path(args.or_run_dir) / "or_summary.csv"
        if p.is_file():
            mcf_map = {r["instance"]: float(r["mcf_lb_peak"]) for r in read_csv_rows(p)}

    run = Run(
        run_id=args.run_id,
        paper_id="SRLS",
        implementation_source="REIMPLEMENTED",
        parity_tier="P3",
        validity_scope="FULL" if set(names) == set(ALL_INSTANCE_NAMES) else f"SUBSET:{','.join(names)}",
        statistical_unit="instance",
        n_threads=args.threads,
        commonguard=cg_on,
        instrumentation_mode="Clean+LightweightTiming",
        reused_from_library=True,
        shared_asset_digest=digest,
        sources=["instances.py", "core_ecmp.py", "evaluator.py", "baseline_srls.py"],
        extra_config={
            "instances": names,
            "time_limit_s": args.time_limit,
            "checkpoints_s": args.checkpoints,
            "alpha": CONFIG["srls_alpha"],
            "beta": CONFIG["srls_beta"],
            "commonguard": cg_on,
        },
    )

    def action(r: Run) -> None:
        summary_rows = []
        sol_dir = r.out / "solutions"
        sol_dir.mkdir(exist_ok=True)
        for name in names:
            if r.cpu_total_remaining() < max(300.0, args.threads * args.time_limit + 60.0):
                r.log(f"CPU_HARD_CAP guard triggered before {name}, stopping")
                r.partial = True
                break
            if args.threads == 1:
                inst = load_instance(name)
                ecmp = ECMPModel(inst)
                srow, paths = solve_srls_instance(
                    inst,
                    ecmp,
                    time_limit_s=args.time_limit,
                    checkpoints_s=args.checkpoints,
                    commonguard=cg_on,
                    seed=int(CONFIG["seed"]),
                    mcf_lb_peak=mcf_map.get(name, 0.0),
                )
                ecmp.clear_caches()
                del ecmp
            else:
                # 8-thread parallel portfolio (seeds 0..threads-1), pick best 6dp lex vector
                tw0 = time.perf_counter()
                tasks = [
                    (name, args.time_limit, args.checkpoints, cg_on, s, mcf_map.get(name, 0.0))
                    for s in range(args.threads)
                ]
                with ProcessPoolExecutor(max_workers=args.threads) as ex:
                    results = list(ex.map(_portfolio_worker, tasks))
                best_idx = 0
                for idx_w in range(1, len(results)):
                    c, _ = lex_compare_6dp(results[idx_w][2], results[best_idx][2])
                    if c < 0:
                        best_idx = idx_w
                srow = dict(results[best_idx][0])
                paths = results[best_idx][1]
                srow["threads"] = args.threads
                srow["worker_cpu_s"] = round(sum(float(res[0]["worker_cpu_s"]) for res in results), 5)
                r.extra_child_cpu_s += float(srow["worker_cpu_s"])
                srow["solve_wall_s"] = round(time.perf_counter() - tw0, 5)
                srow["end_to_end_s"] = round(float(srow["ecmp_preprocess_s"]) + float(srow["solve_wall_s"]), 5)
                # Best-across-workers at each checkpoint
                for cp in [1.0, 10.0, 60.0, 300.0]:
                    tag = f"{int(cp)}s"
                    vals = [float(res[0][f"mlu_{tag}"]) for res in results if res[0][f"mlu_{tag}"] != "UNRUN"]
                    if vals:
                        srow[f"mlu_{tag}"] = f"{min(vals):.6f}"
                        srow[f"feas_{tag}"] = "true"
            summary_rows.append(srow)
            save_solution_gz(sol_dir / f"{name}_SRLS.json.gz", name, paths)
            r.log(
                f"SRLS {name} cg={cg_on} t={args.threads} status={srow['status']} "
                f"mlu={srow['peak_mlu_6dp']} lb={srow['mcf_lb_peak']:.6f} gap={srow['mcf_gap_pct']:.2f}% "
                f"iters={srow['iterations']} acc={srow['accepted_moves']} solve={srow['solve_wall_s']:.2f}s rss={srow['peak_rss_mb']:.1f}MB"
            )
        write_csv_checked(r.out / "srls_summary.csv", summary_rows)

    return run.execute(action, jit_warmup_s=jit_s)


if __name__ == "__main__":
    raise SystemExit(main())
