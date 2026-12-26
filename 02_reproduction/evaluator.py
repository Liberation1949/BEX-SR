"""Strict Orange ROADEF/EURO 2026 evaluator (6-decimal descending lex, exact K & kappa_t)."""
from __future__ import annotations

from collections import defaultdict
from itertools import pairwise
import math

import numpy as np

from core_ecmp import ECMPModel
from instances import Instance, build_instance_from_dicts
from ledger import require


def seg_dist(p1: tuple[int, ...], p2: tuple[int, ...]) -> int:
    """Exact directed segment set symmetric difference dist(P, P') per OR.pdf p.7."""
    s1 = set(pairwise(p1))
    s2 = set(pairwise(p2))
    return len(s1 ^ s2)


def scheme_dist(scheme_a: list[tuple[int, ...]], scheme_b: list[tuple[int, ...]]) -> int:
    require(len(scheme_a) == len(scheme_b), "scheme length mismatch")
    return sum(seg_dist(pa, pb) for pa, pb in zip(scheme_a, scheme_b))


def is_valid_path_in_period(p: tuple[int, ...], s: int, t: int, K: int, n: int, ecmp: ECMPModel, period: int) -> tuple[bool, str]:
    if len(p) < 2:
        return False, "path_len_lt_2"
    if p[0] != s or p[-1] != t:
        return False, "bad_endpoints"
    segs = len(p) - 1
    if segs > K:
        return False, f"exceeds_K:{segs}>{K}"
    seen_segs = set()
    for i in range(segs):
        u, v = p[i], p[i + 1]
        if not (0 <= u < n and 0 <= v < n):
            return False, "node_out_of_range"
        if u == v:
            return False, "self_loop_segment"
        if (u, v) in seen_segs:
            return False, "repeated_segment"
        seen_segs.add((u, v))
        if not ecmp.is_reachable(period, u, v):
            return False, f"unreachable_seg:{u}->{v}@t={period}"
    return True, "ok"


def evaluate_solution(
    inst: Instance,
    ecmp: ECMPModel,
    paths: list[list[tuple[int, ...]]],
    return_full_vector: bool = False,
) -> dict:
    """Validate K, segment uniqueness, reachability, and ALL kappa_t (incl. zero-volume demands)."""
    D = inst.d_count
    T = inst.horizon
    A = inst.m
    n = inst.n

    require(len(paths) == D, f"paths demand count mismatch: {len(paths)} != {D}")

    budget_used = [0] * T
    budget_cap = list(inst.budgets)
    n_nondefault_dt = 0
    zero_vol_budget_used = [0] * T
    nonzero_vol_budget_used = [0] * T
    feasible = True
    reason = "OK"

    # Aggregate segment traffic volume across all demands per period for fast exact load computation.
    seg_vol: list[dict[tuple[int, int], float]] = [defaultdict(float) for _ in range(T)]

    for d in range(D):
        per_t = paths[d]
        if len(per_t) != T:
            return {"feasible": False, "infeasibility_reason": f"bad_horizon_d={d}"}
        s, dst = inst.demands[d]
        prev_p = None
        for t in range(T):
            p = per_t[t]
            if not isinstance(p, tuple):
                p = tuple(p)
            ok, msg = is_valid_path_in_period(p, s, dst, inst.K, n, ecmp, t)
            if not ok:
                feasible = False
                reason = f"d={d},t={t}:{msg}"
                break
            if len(p) > 2:
                n_nondefault_dt += 1
            vol_dt = float(inst.vol[t, d])
            if t >= 1:
                cost = seg_dist(prev_p, p)
                budget_used[t] += cost
                if vol_dt == 0.0:
                    zero_vol_budget_used[t] += cost
                else:
                    nonzero_vol_budget_used[t] += cost
            prev_p = p
            if vol_dt > 0.0:
                sv = seg_vol[t]
                for i in range(len(p) - 1):
                    sv[(p[i], p[i + 1])] += vol_dt
        if not feasible:
            break

    if not feasible:
        return {
            "feasible": False,
            "infeasibility_reason": reason,
            "peak_mlu": None,
            "peak_mlu_6dp": None,
            "period_mlu": [],
            "budget_used": budget_used,
            "budget_cap": budget_cap,
            "zero_vol_budget_used": zero_vol_budget_used,
            "nonzero_vol_budget_used": nonzero_vol_budget_used,
            "n_nondefault_dt": n_nondefault_dt,
        }

    for t in range(1, T):
        if budget_used[t] > budget_cap[t]:
            feasible = False
            reason = f"budget_violation_t={t}:{budget_used[t]}>{budget_cap[t]}"
            break

    # Compute exact arc loads lambda(a, t) for all (a, t)
    loads = np.zeros((T, A), dtype=np.float64)
    for t in range(T):
        sv = seg_vol[t]
        out_t = inst.outages[t]
        lt = loads[t]
        for (u, v), vol_uv in sv.items():
            aids, fracs = ecmp.get_segment_flow(t, u, v)
            for k in range(len(aids)):
                a = int(aids[k])
                require(a not in out_t, f"flow hit outage arc a={a} at t={t}")
                lt[a] += vol_uv * float(fracs[k])
        lt /= inst.cap

    require(bool(np.all(np.isfinite(loads))), "non-finite load detected in evaluator")
    period_mlu = [float(np.max(loads[t])) if A > 0 else 0.0 for t in range(T)]
    peak_mlu = max(period_mlu) if period_mlu else 0.0

    # Official Orange ROADEF 6-decimal descending lexicographic vector
    flat_6dp = np.round(loads.ravel(), 6)
    lex_6dp = np.sort(flat_6dp)[::-1]
    peak_mlu_6dp = float(lex_6dp[0]) if len(lex_6dp) > 0 else 0.0

    sat_ratios = [
        (budget_used[t] / budget_cap[t]) if budget_cap[t] > 0 else (0.0 if budget_used[t] == 0 else math.inf)
        for t in range(1, T)
    ]
    max_budget_sat = max(sat_ratios) if sat_ratios else 0.0
    n_tight_90 = sum(1 for r in sat_ratios if r >= 0.9 - 1e-12)
    n_tight_100 = sum(1 for t in range(1, T) if budget_used[t] == budget_cap[t])

    out = {
        "feasible": feasible,
        "infeasibility_reason": reason,
        "peak_mlu": peak_mlu,
        "peak_mlu_6dp": peak_mlu_6dp,
        "period_mlu": period_mlu,
        "budget_used": budget_used,
        "budget_cap": budget_cap,
        "budget_sat_ratio": sat_ratios,
        "max_budget_sat": float(max_budget_sat),
        "n_tight_90": n_tight_90,
        "n_tight_100": n_tight_100,
        "zero_vol_budget_used": zero_vol_budget_used,
        "nonzero_vol_budget_used": nonzero_vol_budget_used,
        "n_nondefault_dt": n_nondefault_dt,
        "top10_lex_6dp": [float(x) for x in lex_6dp[:10]],
    }
    if return_full_vector:
        out["lex_vector_6dp"] = lex_6dp
    return out


def lex_compare_6dp(vec_a: np.ndarray, vec_b: np.ndarray) -> tuple[int, int]:
    """Compare two descending 6-decimal load vectors. Return (-1 if a<b, 0 tie, +1 if a>b, first_diff_rank_1based)."""
    n = min(len(vec_a), len(vec_b))
    diff = np.flatnonzero(vec_a[:n] != vec_b[:n])
    if len(diff) == 0:
        if len(vec_a) == len(vec_b):
            return 0, 0
        return (-1 if len(vec_a) < len(vec_b) else 1), n + 1
    idx = int(diff[0])
    return (-1 if vec_a[idx] < vec_b[idx] else 1), idx + 1


def default_paths(inst: Instance) -> list[list[tuple[int, ...]]]:
    return [[(s, t) for _ in range(inst.horizon)] for s, t in inst.demands]


def build_or_toy_instance() -> Instance:
    """Exact 7-node, 22-arc, 2-demand Toy instance from OR.pdf pp.9-14."""
    links = [
        {"id": 0, "from": 0, "to": 1, "metric": 100, "capacity": 400},
        {"id": 1, "from": 0, "to": 2, "metric": 200, "capacity": 300},
        {"id": 2, "from": 1, "to": 3, "metric": 200, "capacity": 200},
        {"id": 3, "from": 1, "to": 4, "metric": 100, "capacity": 200},
        {"id": 4, "from": 2, "to": 4, "metric": 100, "capacity": 400},
        {"id": 5, "from": 2, "to": 6, "metric": 300, "capacity": 200},
        {"id": 6, "from": 3, "to": 5, "metric": 100, "capacity": 200},
        {"id": 7, "from": 3, "to": 4, "metric": 100, "capacity": 200},
        {"id": 8, "from": 4, "to": 5, "metric": 300, "capacity": 200},
        {"id": 9, "from": 4, "to": 6, "metric": 100, "capacity": 200},
        {"id": 10, "from": 5, "to": 6, "metric": 100, "capacity": 200},
        {"id": 11, "from": 1, "to": 0, "metric": 100, "capacity": 400},
        {"id": 12, "from": 2, "to": 0, "metric": 200, "capacity": 300},
        {"id": 13, "from": 3, "to": 1, "metric": 200, "capacity": 200},
        {"id": 14, "from": 4, "to": 1, "metric": 100, "capacity": 200},
        {"id": 15, "from": 4, "to": 2, "metric": 100, "capacity": 400},
        {"id": 16, "from": 6, "to": 2, "metric": 300, "capacity": 200},
        {"id": 17, "from": 5, "to": 3, "metric": 100, "capacity": 200},
        {"id": 18, "from": 4, "to": 3, "metric": 100, "capacity": 200},
        {"id": 19, "from": 5, "to": 4, "metric": 300, "capacity": 200},
        {"id": 20, "from": 6, "to": 4, "metric": 100, "capacity": 200},
        {"id": 21, "from": 6, "to": 5, "metric": 100, "capacity": 200},
    ]
    net = {"directed": True, "multigraph": False, "nodes": [{"id": i, "name": f"v{i}"} for i in range(7)], "links": links}
    tm = {"num_time_slots": 2, "demands": [{"s": 0, "t": 5, "v": [50, 100]}, {"s": 2, "t": 5, "v": [100, 50]}]}
    sc = {"max_segments": 4, "budget": [{"t": 1, "value": 20}], "interventions": [{"t": 1, "links": [2, 3]}]}
    return build_instance_from_dicts("OR-Toy", net, tm, sc, group="Toy", split_role="UnitTest")


def run_official_unit_tests() -> dict:
    """Assert OR.pdf Table 1 distances [3, 3, 6, 4, 10] and Toy example loads."""
    t1 = [
        (scheme_dist([(0, 10, 1)], [(0, 1)]), 3),
        (scheme_dist([(0, 10, 11, 1)], [(0, 10, 1)]), 3),
        (scheme_dist([(0, 10, 11, 1)], [(0, 11, 10, 1)]), 6),
        (scheme_dist([(0, 10, 1)], [(0, 11, 1)]), 4),
        (scheme_dist([(0, 10, 1), (2, 11, 12, 3)], [(0, 13, 1), (2, 12, 11, 3)]), 10),
    ]
    for idx, (got, exp) in enumerate(t1, 1):
        require(got == exp, f"OR Table 1 row {idx} failed: got {got} != {exp}")

    toy = build_or_toy_instance()
    ecmp = ECMPModel(toy)

    # OR.pdf Table 2: r(v0, v5, a4,6, 0) = 0.25, r(v2, v5, a4,6, 0) = 0.5 -> lambda(a4,6, 0) = 0.3125
    f0 = dict(zip(*ecmp.get_segment_flow(0, 0, 5)))
    f1 = dict(zip(*ecmp.get_segment_flow(0, 2, 5)))
    r0_46 = float(f0.get(9, 0.0))
    r1_46 = float(f1.get(9, 0.0))
    lam_46 = (r0_46 * 50.0 + r1_46 * 100.0) / 200.0
    require(abs(r0_46 - 0.25) < 1e-12 and abs(r1_46 - 0.5) < 1e-12, f"Toy split coeff mismatch: {r0_46}, {r1_46}")
    require(abs(lam_46 - 0.3125) < 1e-12, f"Toy lambda(a4,6,0) mismatch: {lam_46}")

    # Default scheme peak MLU = 0.4375; with waypoint <0,4,5> at t=0 peak MLU = 0.3750
    p_def = default_paths(toy)
    res_def = evaluate_solution(toy, ecmp, p_def, return_full_vector=True)
    require(res_def["feasible"] and abs(res_def["peak_mlu"] - 0.4375) < 1e-12, f"Toy default MLU: {res_def}")

    p_wp = [[(0, 4, 5), (0, 5)], [(2, 5), (2, 5)]]
    res_wp = evaluate_solution(toy, ecmp, p_wp, return_full_vector=True)
    require(
        res_wp["feasible"]
        and abs(res_wp["peak_mlu"] - 0.3750) < 1e-12
        and res_wp["budget_used"][1] == 3,
        f"Toy waypoint MLU/cost mismatch: {res_wp}",
    )
    cmp, rank = lex_compare_6dp(res_wp["lex_vector_6dp"], res_def["lex_vector_6dp"])
    require(cmp == -1 and rank == 1, f"Toy lex compare mismatch: cmp={cmp}, rank={rank}")

    return {
        "or_table1_distances": [g for g, _ in t1],
        "toy_lambda_a46_t0": lam_46,
        "toy_default_mlu": res_def["peak_mlu"],
        "toy_waypoint_mlu": res_wp["peak_mlu"],
        "toy_waypoint_cost": res_wp["budget_used"][1],
        "status": "PASS",
    }
