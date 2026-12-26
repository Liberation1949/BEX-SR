"""Baseline 1 · OR (Level A x P2): DEFAULT_ECMP anchor + exact dual-certified splittable MCF lower bound."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as Q
from functools import reduce
from math import gcd
import time

import highspy as hp
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from core_ecmp import ECMPModel, warmup_numba
from evaluator import default_paths, evaluate_solution, run_official_unit_tests
from instances import ALL_INSTANCE_NAMES, Instance, load_instance, verify_shared_dataset
from ledger import CONFIG, Run, peak_rss_mb, require, save_solution_gz, write_csv_checked


def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in MCF")


def _dual_lower_bound(inst: Instance, period: int, lengths: dict[int, int]) -> Q:
    """Exact unrestricted concurrent-flow dual lower bound with SCC zero-arc contraction."""
    if not lengths:
        return Q(0)
    live = inst.live_arcs[period]
    zero_edges = [inst.ends[a] for a in live if a not in lengths]
    if zero_edges:
        zi, zj = zip(*zero_edges)
        g = csr_matrix((np.ones(len(zero_edges), dtype=np.float64), (zi, zj)), shape=(inst.n, inst.n))
        n_comp, labels_np = connected_components(g, directed=True, connection="strong")
        labels = labels_np.tolist()
    else:
        n_comp = inst.n
        labels = list(range(inst.n))
    if n_comp == 1:
        return Q(0)
    edges: dict[tuple[int, int], int] = {}
    for a in live:
        s, t = inst.ends[a]
        u, v = labels[s], labels[t]
        if u != v:
            w = lengths.get(a, 0)
            prev = edges.get((u, v))
            if prev is None or w < prev:
                edges[(u, v)] = w
    max_w = max(lengths.values())
    require(n_comp * max_w < (1 << 52), "dual integer shortest path exceeds float64 exact integer range")
    ui, vj = zip(*edges.keys())
    mat = csr_matrix((np.array(list(edges.values()), dtype=np.float64), (ui, vj)), shape=(n_comp, n_comp))
    dist = dijkstra(mat, directed=True)
    total = 0
    for q_int, (s, t) in zip(inst.vol_int[period], inst.demands):
        if q_int > 0 and labels[s] != labels[t]:
            dval = dist[labels[s], labels[t]]
            require(np.isfinite(dval), f"disconnected demand ({s},{t}) in MCF LB")
            total += q_int * int(dval)
    norm = sum(w * inst.cap_int[a] for a, w in lengths.items())
    if norm <= 0:
        return Q(0)
    return Q(total * inst.cap_scale, inst.vol_scale * norm)


def _sp_route_arcs(ecmp: ECMPModel, period: int, s: int, t: int) -> tuple[int, ...]:
    """Deterministic single shortest path (smallest next-node ID) as arc tuple."""
    pg = ecmp.periods[period]
    path = []
    u = s
    steps = 0
    while u != t:
        steps += 1
        require(steps <= pg.n, f"cycle in SP route ({s},{t}) t={period}")
        if not pg.exact_tight:
            duv = int(pg.dist[u, t])
            found = None
            for k in range(int(pg.indptr[u]), int(pg.indptr[u + 1])):
                x = int(pg.to_node[k])
                if pg.reach[x, t] and int(pg.w_int[k]) + int(pg.dist[x, t]) == duv:
                    found = (x, int(pg.arc_id[k]))
                    break
        else:
            pos = t * pg.n + u
            s_idx = int(pg.tight_indptr[pos])
            e_idx = int(pg.tight_indptr[pos + 1])
            require(e_idx > s_idx, f"no tight arc ({u},{t}) t={period}")
            found = (int(pg.tight_to[s_idx]), int(pg.tight_arc[s_idx]))
        require(found is not None, f"unreachable SP ({s},{t}) t={period}")
        u, aid = found
        path.append(aid)
    return tuple(path)


def solve_mcf_period(
    inst: Instance,
    ecmp: ECMPModel,
    period: int,
    deadline: float,
    warm_paths: dict[int, list[tuple[int, ...]]] | None = None,
    n_threads: int = 1,
) -> dict:
    """Solve single-period splittable MCF LP by path-flow CG with certified dual lower bound."""
    t0 = time.perf_counter()
    pos_demands = [d for d, q in enumerate(inst.vol_int[period]) if q > 0]
    if not pos_demands:
        return {
            "lb": 0.0,
            "ub": 0.0,
            "gap": 0.0,
            "certified": True,
            "status": "OPTIMAL_ZERO",
            "rounds": 0,
            "cols": 0,
            "wall_s": time.perf_counter() - t0,
            "opt_paths": {},
        }

    row_of_d = {d: i for i, d in enumerate(pos_demands)}
    live = inst.live_arcs[period]
    live_set = set(live)
    link_row = {a: i + len(pos_demands) for i, a in enumerate(live)}
    edge_id = {inst.ends[a]: a for a in live}
    ui_all = [inst.ends[a][0] for a in live]
    vj_all = [inst.ends[a][1] for a in live]
    max_metric = max(inst.w_int[a] for a in live)
    # Tiny perturbation breaks equal-price ties toward short physical paths
    metric_tie = np.array([inst.w_int[a] / (inst.n * 4.0 * max_metric) for a in live], dtype=np.float64)

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", int(n_threads)))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("solver", "simplex"))
    _ok(h.setOptionValue("primal_feasibility_tolerance", float(CONFIG["mcf_solver_tol"])))
    _ok(h.setOptionValue("dual_feasibility_tolerance", float(CONFIG["mcf_solver_tol"])))

    q_vals = [inst.vol_int[period][d] / inst.vol_scale for d in pos_demands]
    n_d = len(pos_demands)
    n_m = len(live)
    _ok(
        h.addRows(
            n_d + n_m,
            q_vals + [-hp.kHighsInf] * n_m,
            q_vals + [0.0] * n_m,
            0,
            [],
            [],
            [],
        )
    )
    _ok(
        h.addCols(
            1,
            [1.0],
            [0.0],
            [hp.kHighsInf],
            n_m,
            [0],
            [link_row[a] for a in live],
            [-float(inst.cap[a]) for a in live],
        )
    )

    cols: list[tuple[int, tuple[int, ...]]] = []
    pool: set[tuple[int, tuple[int, ...]]] = set()

    def add_cols(items: list[tuple[int, tuple[int, ...]]]) -> None:
        if not items:
            return
        idx: list[int] = []
        starts: list[int] = []
        for d, p in items:
            starts.append(len(idx))
            idx.append(row_of_d[d])
            for a in p:
                idx.append(link_row[a])
            cols.append((d, p))
            pool.add((d, p))
        nc = len(items)
        _ok(
            h.addCols(
                nc,
                np.zeros(nc, dtype=np.float64),
                np.zeros(nc, dtype=np.float64),
                np.full(nc, hp.kHighsInf, dtype=np.float64),
                len(idx),
                starts,
                idx,
                np.ones(len(idx), dtype=np.float64),
            )
        )

    init_cols: list[tuple[int, tuple[int, ...]]] = []
    for d in pos_demands:
        s, t = inst.demands[d]
        added_warm = False
        if warm_paths and d in warm_paths:
            for wp in warm_paths[d]:
                if all(a in live_set for a in wp):
                    if (d, wp) not in pool:
                        init_cols.append((d, wp))
                        pool.add((d, wp))
                        added_warm = True
        if not added_warm:
            sp = _sp_route_arcs(ecmp, period, s, t)
            if (d, sp) not in pool:
                init_cols.append((d, sp))
                pool.add((d, sp))
    # Clear pool temporarily so add_cols tracks properly
    pool.clear()
    add_cols(init_cols)

    best_lb = Q(0)
    last_ub = None
    last_status = "UNKNOWN"
    rounds = 0
    dual_scale = int(CONFIG["mcf_dual_scale"])
    max_rounds = int(CONFIG["mcf_max_rounds"])
    gap_tol = float(CONFIG["mcf_gap_abs"])
    opt_paths: dict[int, list[tuple[int, ...]]] = {}
    price_map = {}

    for step in range(max_rounds):
        rem = deadline - time.perf_counter()
        if rem < 0.05:
            last_status = "TIMEOUT"
            break
        _ok(h.setOptionValue("time_limit", rem + h.getRunTime()))
        _ok(h.run())
        st = h.getModelStatus()
        if st == hp.HighsModelStatus.kTimeLimit:
            last_status = "TIMEOUT"
            break
        if st != hp.HighsModelStatus.kOptimal:
            last_status = f"HIGHS_{h.modelStatusToString(st)}"
            break
        rounds = step + 1
        sol = h.getSolution()
        row_dual = np.asarray(sol.row_dual, dtype=np.float64)
        z = row_dual[:n_d]
        y = np.maximum(0.0, -row_dual[n_d:])
        last_ub = float(h.getObjectiveValue())
        peak_y = float(y.max()) if len(y) > 0 else 0.0
        if peak_y <= 0.0:
            last_status = "ZERO_DUAL"
            break

        # Compute dual-scaled integer lengths for exact LB certification
        scaled = np.rint((y / peak_y) * dual_scale).astype(np.int64)
        nz = scaled[scaled > 0]
        if len(nz) > 0:
            g = reduce(gcd, nz.tolist())
            if g > 1:
                scaled //= g
        want_idx = np.flatnonzero(z > 0.0)
        wants = [(pos_demands[j], float(z[j])) for j in want_idx]
        origins = sorted({inst.demands[d][0] for d, _ in wants})
        origin_pos = {s: j for j, s in enumerate(origins)}
        adj_mat = csr_matrix((scaled.astype(np.float64) + metric_tie, (ui_all, vj_all)), shape=(inst.n, inst.n))
        _, pred = dijkstra(adj_mat, directed=True, indices=origins, return_predecessors=True)

        price_map = {a: float(y[k]) for k, a in enumerate(live)}
        more: list[tuple[int, tuple[int, ...]]] = []
        seen_new: set[tuple[int, tuple[int, ...]]] = set()
        for d, sigma in wants:
            s, t = inst.demands[d]
            row_idx = origin_pos[s]
            u = t
            rev = []
            valid = True
            while u != s:
                v = int(pred[row_idx, u])
                if v < 0 or len(rev) >= inst.n:
                    valid = False
                    break
                rev.append(edge_id[(v, u)])
                u = v
            if not valid:
                continue
            rc_path = sum(price_map[a] for a in rev)
            if rc_path < sigma - 1e-10 * peak_y:
                p_tup = tuple(reversed(rev))
                key = (d, p_tup)
                if key not in pool and key not in seen_new:
                    more.append(key)
                    seen_new.add(key)

        # Periodically certify exact dual LB (always on round 1, every 5 rounds, or when converged)
        if (not more) or step == 0 or (step + 1) % 5 == 0:
            ell = {a: int(scaled[k]) for k, a in enumerate(live) if scaled[k] > 0}
            lb_cur = _dual_lower_bound(inst, period, ell)
            if lb_cur > best_lb:
                best_lb = lb_cur

        # Save active primal paths for warm-starting next period
        col_val = np.asarray(sol.col_value, dtype=np.float64)
        cur_active: dict[int, list[tuple[int, ...]]] = defaultdict(list)
        for j, (d, p) in enumerate(cols):
            if col_val[j + 1] > 1e-9:
                cur_active[d].append(p)
        opt_paths = dict(cur_active)

        if not more:
            lb_f = float(best_lb)
            if last_ub is not None and (last_ub - lb_f) <= gap_tol * max(1.0, last_ub):
                last_status = "OPTIMAL"
            else:
                last_status = "CONVERGED_GAP"
            break
        add_cols(more)
    else:
        last_status = "ROUND_CAP"

    lb_f = float(best_lb)
    ub_f = float(last_ub) if last_ub is not None else lb_f
    gap_f = max(0.0, ub_f - lb_f)
    certified = (last_status == "OPTIMAL") or (
        last_ub is not None and gap_f <= gap_tol * max(1.0, ub_f)
    )
    return {
        "lb": lb_f,
        "ub": ub_f,
        "gap": gap_f,
        "certified": certified,
        "status": last_status,
        "rounds": rounds,
        "cols": len(cols),
        "wall_s": time.perf_counter() - t0,
        "opt_paths": opt_paths,
    }


def run_or_instance(inst: Instance, ecmp: ECMPModel, mcf_inst_limit_s: float, mcf_period_limit_s: float, n_threads: int = 1) -> tuple[dict, list[dict], list[list[tuple[int, ...]]]]:
    p_def = default_paths(inst)
    ev0 = time.perf_counter()
    res_def = evaluate_solution(inst, ecmp, p_def, return_full_vector=False)
    eval_def_s = time.perf_counter() - ev0
    require(res_def["feasible"], f"DEFAULT_ECMP infeasible on {inst.name}: {res_def['infeasibility_reason']}")

    t_mcf0 = time.perf_counter()
    inst_deadline = t_mcf0 + mcf_inst_limit_s
    warm: dict[int, list[tuple[int, ...]]] = {}
    period_rows: list[dict] = []
    lb_list: list[float] = []
    ub_list: list[float] = []
    all_cert = True
    any_timeout = False

    for t in range(inst.horizon):
        rem_inst = inst_deadline - time.perf_counter()
        p_lim = max(0.1, min(mcf_period_limit_s, rem_inst))
        if rem_inst < 0.05:
            any_timeout = True
            all_cert = False
            period_rows.append(
                {
                    "instance": inst.name,
                    "period": t,
                    "status": "TIMEOUT",
                    "certified": "false",
                    "mcf_lb": 0.0,
                    "mcf_ub": 0.0,
                    "mcf_gap": 0.0,
                    "default_mlu_t": round(res_def["period_mlu"][t], 8),
                    "rounds": 0,
                    "cols": 0,
                    "wall_s": 0.0,
                }
            )
            lb_list.append(0.0)
            ub_list.append(0.0)
            continue
        r = solve_mcf_period(inst, ecmp, t, time.perf_counter() + p_lim, warm_paths=warm, n_threads=n_threads)
        if r["opt_paths"]:
            warm = r["opt_paths"]
        if not r["certified"]:
            all_cert = False
        if r["status"] == "TIMEOUT":
            any_timeout = True
        lb_list.append(r["lb"])
        ub_list.append(r["ub"])
        period_rows.append(
            {
                "instance": inst.name,
                "period": t,
                "status": r["status"],
                "certified": "true" if r["certified"] else "false",
                "mcf_lb": round(r["lb"], 10),
                "mcf_ub": round(r["ub"], 10),
                "mcf_gap": round(r["gap"], 10),
                "default_mlu_t": round(res_def["period_mlu"][t], 8),
                "rounds": r["rounds"],
                "cols": r["cols"],
                "wall_s": round(r["wall_s"], 5),
            }
        )

    mcf_wall_s = time.perf_counter() - t_mcf0
    mcf_lb_peak = max(lb_list) if lb_list else 0.0
    mcf_ub_peak = max(ub_list) if ub_list else 0.0
    sprint_mlu = inst.sprint_best_mlu
    sprint_check = "N/A"
    if sprint_mlu is not None:
        sprint_check = "PASS" if mcf_lb_peak <= sprint_mlu + 1e-5 else "FAIL"
    def_check = "PASS" if mcf_lb_peak <= res_def["peak_mlu"] + 1e-5 else "FAIL"

    status = "CERTIFIED" if all_cert else ("PARTIAL_TIMEOUT" if any_timeout else "PARTIAL_LB_ONLY")
    summary = {
        "instance": inst.name,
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
        "all_zero_demands": inst.all_zero_demands,
        "used_exact_bigint": "true" if ecmp.used_exact_bigint else "false",
        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
        "dense_ecmp_ram_gb": round(ecmp.dense_ecmp_ram_gb, 3),
        "default_eval_s": round(eval_def_s, 5),
        "default_peak_mlu": round(res_def["peak_mlu"], 8),
        "default_peak_mlu_6dp": round(res_def["peak_mlu_6dp"], 6),
        "mcf_lb_peak": round(mcf_lb_peak, 10),
        "mcf_ub_peak": round(mcf_ub_peak, 10),
        "mcf_certified": "true" if all_cert else "false",
        "mcf_status": status,
        "mcf_wall_s": round(mcf_wall_s, 5),
        "default_vs_lb_gap_pct": round(
            100.0 * (res_def["peak_mlu"] - mcf_lb_peak) / mcf_lb_peak if mcf_lb_peak > 0 else 0.0, 4
        ),
        "sprint_best_mlu": f"{sprint_mlu:.6f}" if sprint_mlu is not None else "UNKNOWN",
        "sprint_vs_lb_check": sprint_check,
        "default_vs_lb_check": def_check,
        "peak_rss_mb": round(peak_rss_mb(), 2),
    }
    return summary, period_rows, p_def


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--instances", nargs="+", default=None)
    parser.add_argument("--ecmp-only", nargs="*", default=[])
    parser.add_argument("--run-unit-tests", action="store_true")
    parser.add_argument("--mcf-inst-limit", type=float, default=float(CONFIG["mcf_instance_limit_s"]))
    parser.add_argument("--mcf-period-limit", type=float, default=float(CONFIG["mcf_period_limit_s"]))
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    jit_s = warmup_numba()
    digest, n_files = verify_shared_dataset()
    names = args.instances if args.instances else ALL_INSTANCE_NAMES

    run = Run(
        run_id=args.run_id,
        paper_id="OR",
        implementation_source="REIMPLEMENTED",
        parity_tier="P2",
        validity_scope="FULL" if set(names) == set(ALL_INSTANCE_NAMES) else f"SUBSET:{','.join(names)}",
        statistical_unit="instance",
        n_threads=args.threads,
        commonguard=True,
        instrumentation_mode="Clean+LightweightTiming",
        reused_from_library=True,
        shared_asset_digest=digest,
        sources=["instances.py", "core_ecmp.py", "evaluator.py", "baseline_or.py"],
        extra_config={
            "instances": names,
            "ecmp_only": args.ecmp_only,
            "mcf_inst_limit_s": args.mcf_inst_limit,
            "mcf_period_limit_s": args.mcf_period_limit,
            "shared_files_verified": n_files,
        },
    )

    def action(r: Run) -> None:
        if args.run_unit_tests:
            ut = run_official_unit_tests()
            r.log("UNIT_TESTS PASS:", ut)
        if args.ecmp_only:
            stress_rows = []
            for name in args.ecmp_only:
                inst = load_instance(name)
                ecmp = ECMPModel(inst)
                p_def = default_paths(inst)
                t_ev = time.perf_counter()
                ev = evaluate_solution(inst, ecmp, p_def)
                ev_s = time.perf_counter() - t_ev
                mb = peak_rss_mb()
                ok_pre = (ecmp.preprocess_s < 300.0) and (mb < float(CONFIG["ram_limit_gb"]) * 1024.0)
                stress_rows.append(
                    {
                        "instance": name,
                        "n_nodes": inst.n,
                        "n_arcs": inst.m,
                        "n_demands": inst.d_count,
                        "horizon": inst.horizon,
                        "ecmp_preprocess_s": round(ecmp.preprocess_s, 5),
                        "default_eval_s": round(ev_s, 5),
                        "default_peak_mlu": round(ev["peak_mlu"], 8),
                        "dense_ecmp_ram_gb": round(ecmp.dense_ecmp_ram_gb, 3),
                        "peak_rss_mb": round(mb, 2),
                        "under_300s_and_32gb": "PASS" if ok_pre else "FAIL",
                    }
                )
                r.log(
                    f"ECMP_STRESS {name} V={inst.n} T={inst.horizon} pre={ecmp.preprocess_s:.3f}s "
                    f"eval={ev_s:.3f}s rss={mb:.1f}MB dense_est={ecmp.dense_ecmp_ram_gb:.1f}GB ok={ok_pre}"
                )
                ecmp.clear_caches()
                del ecmp
                if not ok_pre:
                    r.partial = True
            write_csv_checked(r.out / "ecmp_stress.csv", stress_rows)

        summary_rows = []
        period_rows_all = []
        sol_dir = r.out / "solutions"
        sol_dir.mkdir(exist_ok=True)
        for name in names:
            inst = load_instance(name)
            ecmp = ECMPModel(inst)
            srow, prows, p_def = run_or_instance(
                inst, ecmp, args.mcf_inst_limit, args.mcf_period_limit, n_threads=args.threads
            )
            summary_rows.append(srow)
            period_rows_all.extend(prows)
            if srow["mcf_certified"] != "true":
                r.partial = True
            require(srow["default_vs_lb_check"] == "PASS", f"MCF LB > DEFAULT_ECMP on {name}")
            if srow["sprint_vs_lb_check"] == "FAIL":
                raise ValueError(
                    f"MCF LB ({srow['mcf_lb_peak']}) > Sprint best ({srow['sprint_best_mlu']}) on {name}"
                )
            save_solution_gz(sol_dir / f"{name}_DEFAULT_ECMP.json.gz", name, p_def)
            r.log(
                f"OR {name} pre={srow['ecmp_preprocess_s']:.3f}s def={srow['default_peak_mlu']:.6f} "
                f"lb={srow['mcf_lb_peak']:.6f} sprint={srow['sprint_best_mlu']} "
                f"status={srow['mcf_status']} mcf_s={srow['mcf_wall_s']:.2f}s rss={srow['peak_rss_mb']:.1f}MB"
            )
            ecmp.clear_caches()
            del ecmp
        write_csv_checked(r.out / "or_summary.csv", summary_rows)
        write_csv_checked(r.out / "or_periods.csv", period_rows_all)

    return run.execute(action, jit_warmup_s=jit_s)


if __name__ == "__main__":
    raise SystemExit(main())
