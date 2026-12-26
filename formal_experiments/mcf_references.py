"""Standalone judge-only exact physical MCF reference certificate solver (Stage 4).

Adapted strictly for formal_experiments/ from stage2_candidates/references.py.
Neither dual prices nor primal routes ever enter any solver!
Requires exact rational primal-dual width <= Q(1, 10^7) per period.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as Q
from functools import reduce
from math import gcd
import gzip
import json
from pathlib import Path
import sys
import time

import highspy as hp
import numpy as np
import psutil
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S2_IMPL = ROOT / "stage2_method" / "implementation"
S2_EXP = ROOT / "stage2_method" / "experiments"
for p in (str(HERE), str(S2_IMPL), str(S2_EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import loader  # noqa: E402
from core_impl import Engine  # noqa: E402
from baselines.common import ECMPModel, Instance, require  # noqa: E402

CONFIG = dict(seed=0, mcf_solver_tol=1e-9, mcf_dual_scale=100_000_000, mcf_max_rounds=500, mcf_gap_abs=1e-6)
CERT_TOL = Q(1, 10**7)
MASS = 10**12


def _ok(status) -> None:
    require(status != hp.HighsStatus.kError, "HiGHS API error in MCF")


def _dual_lower_bound(inst: Instance, period: int, lengths: dict[int, int]) -> Q:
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


def _sp_route_arcs(ecmp: ECMPModel, t: int, s: int, b: int) -> tuple[int, ...]:
    path = []
    while s != b:
        e = int(ecmp.periods[t].first[s, b])
        assert e >= 0 and len(path) < ecmp.inst.n
        path.append(e)
        s = ecmp.inst.ends[e][1]
    return tuple(path)


def solve_mcf_period(
    inst: Instance,
    ecmp: ECMPModel,
    period: int,
    deadline: float,
    warm_paths: dict[int, list[tuple[int, ...]]] | None = None,
    dual_scale: int = CONFIG["mcf_dual_scale"],
) -> dict:
    t0 = time.perf_counter()
    pos_demands = [d for d, q in enumerate(inst.vol_int[period]) if q > 0]
    if not pos_demands:
        return {
            "lower": "0", "lengths": {}, "active": {}, "lb": 0.0, "ub": 0.0,
            "gap": 0.0, "certified": True, "status": "OPTIMAL_ZERO",
            "rounds": 0, "cols": 0, "wall_s": time.perf_counter() - t0, "opt_paths": {},
        }

    row_of_d = {d: i for i, d in enumerate(pos_demands)}
    live = inst.live_arcs[period]
    live_set = set(live)
    link_row = {a: i + len(pos_demands) for i, a in enumerate(live)}
    edge_id = {inst.ends[a]: a for a in live}
    ui_all = [inst.ends[a][0] for a in live]
    vj_all = [inst.ends[a][1] for a in live]
    max_metric = max(inst.w_int[a] for a in live)
    metric_tie = np.array([inst.w_int[a] / (inst.n * 4.0 * max_metric) for a in live], dtype=np.float64)

    h = hp.Highs()
    _ok(h.setOptionValue("output_flag", False))
    _ok(h.setOptionValue("threads", 1))
    _ok(h.setOptionValue("random_seed", int(CONFIG["seed"])))
    _ok(h.setOptionValue("solver", "simplex"))
    _ok(h.setOptionValue("primal_feasibility_tolerance", float(CONFIG["mcf_solver_tol"])))
    _ok(h.setOptionValue("dual_feasibility_tolerance", float(CONFIG["mcf_solver_tol"])))

    q_vals = [inst.vol_int[period][d] / inst.vol_scale for d in pos_demands]
    n_d = len(pos_demands)
    n_m = len(live)
    _ok(h.addRows(n_d + n_m, q_vals + [-hp.kHighsInf] * n_m, q_vals + [0.0] * n_m, 0, [], [], []))
    _ok(h.addCols(1, [1.0], [0.0], [hp.kHighsInf], n_m, [0], [link_row[a] for a in live], [-float(inst.cap[a]) for a in live]))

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
        _ok(h.addCols(nc, np.zeros(nc), np.zeros(nc), np.full(nc, hp.kHighsInf), len(idx), starts, idx, np.ones(len(idx))))

    init_cols: list[tuple[int, tuple[int, ...]]] = []
    for d in pos_demands:
        s, t = inst.demands[d]
        added_warm = False
        if warm_paths and d in warm_paths:
            for wp in warm_paths[d]:
                if all(a in live_set for a in wp) and (d, wp) not in pool:
                    init_cols.append((d, wp))
                    pool.add((d, wp))
                    added_warm = True
        if not added_warm:
            sp = _sp_route_arcs(ecmp, period, s, t)
            if (d, sp) not in pool:
                init_cols.append((d, sp))
                pool.add((d, sp))
    pool.clear()
    add_cols(init_cols)

    best_lb = Q(0)
    dual_lengths: dict[int, int] = {}
    active: dict[int, list[tuple[float, tuple[int, ...]]]] = {}
    last_ub = None
    last_status = "UNKNOWN"
    rounds = 0
    max_rounds = int(CONFIG["mcf_max_rounds"])
    gap_tol = float(CONFIG["mcf_gap_abs"])
    opt_paths: dict[int, list[tuple[int, ...]]] = {}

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

        if (not more) or step == 0 or (step + 1) % 5 == 0:
            ell = {a: int(scaled[k]) for k, a in enumerate(live) if scaled[k] > 0}
            lb_cur = _dual_lower_bound(inst, period, ell)
            if lb_cur > best_lb:
                best_lb = lb_cur
                dual_lengths = ell

        col_val = np.asarray(sol.col_value, dtype=np.float64)
        active = defaultdict(list)
        cur_active: dict[int, list[tuple[int, ...]]] = defaultdict(list)
        for j, (d, p) in enumerate(cols):
            if col_val[j + 1] > 0:
                active[d].append((float(col_val[j + 1]), p))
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
    certified = (last_status == "OPTIMAL") or (last_ub is not None and gap_f <= gap_tol * max(1.0, ub_f))
    return {
        "lower": str(best_lb), "lengths": dual_lengths, "active": active,
        "lb": lb_f, "ub": ub_f, "gap": gap_f, "certified": certified,
        "status": last_status, "rounds": rounds, "cols": len(cols),
        "wall_s": time.perf_counter() - t0, "opt_paths": opt_paths,
    }


def pack_primal(inst: Instance, t: int, active) -> list:
    rows = []
    for d, vol in enumerate(inst.vol_int[t]):
        if not vol:
            continue
        routes = sorted(active[d], reverse=True)
        assert routes
        unused = vol * MASS
        for h_val, p in routes[1:]:
            amt = min(unused, round(h_val * inst.vol_scale * MASS))
            if amt:
                rows.append([d, amt, *p])
                unused -= amt
        if unused:
            rows.append([d, unused, *routes[0][1]])
    return rows


def validate_physical(inst: Instance, t: int, ell: dict[int, int], primal: list) -> tuple[Q, Q]:
    live = set(inst.live_arcs[t])
    assert set(ell) <= live and all(type(v) is int and v > 0 for v in ell.values())
    lb = _dual_lower_bound(inst, t, ell)
    weights = [0] * inst.m
    used = [0] * inst.d_count
    for d, amt, *path in primal:
        assert type(amt) is int and amt > 0 and type(d) is int and 0 <= d < inst.d_count
        u, v = inst.demands[d]
        used[d] += amt
        for a in path:
            assert a in live and inst.ends[a][0] == u
            u = inst.ends[a][1]
            weights[a] += amt
        assert u == v
    assert used == [MASS * x for x in inst.vol_int[t]]
    ub = max(Q(x * inst.cap_scale, inst.cap_int[a] * inst.vol_scale * MASS) for a, x in enumerate(weights))
    assert lb <= ub
    return lb, ub


def solve_instance_ref(name: str, out_root: Path, *, allow_reserved: bool, period_cap_s: float = 300.0) -> tuple[float, float, int]:
    folder = out_root / name
    if (folder / "seal.json").is_file():
        loader.check_seal(folder)
        print(f"[MCF] cached sealed {name}", flush=True)
        return 0.0, 0.0, 0
    folder.mkdir(parents=True, exist_ok=True)
    cpu0 = time.process_time_ns()
    wall0 = time.perf_counter_ns()
    z, digest, per_file_sha = loader.load_instance(name, allow_reserved=allow_reserved)
    inst = Instance(Engine(z), physical=True)
    ecmp = ECMPModel(inst, physical=True)
    env = dict(
        instance=name,
        digest=digest,
        per_file_sha=per_file_sha,
        solver="HiGHS " + hp.Highs().version(),
        threads=1,
        config=CONFIG,
        utc=loader.utc(),
        code=loader.sha(Path(__file__)),
    )
    loader.dump(folder / "environment.json", env)
    warm = None
    periods = []
    for t in range(inst.horizon):
        t0 = time.process_time_ns()
        row = solve_mcf_period(inst, ecmp, t, time.perf_counter() + period_cap_s, warm)
        if not row["active"]:
            raise RuntimeError(f"MCF failed on {name} period {t}: status={row['status']}")
        primal = pack_primal(inst, t, row["active"])
        lb, ub = validate_physical(inst, t, row["lengths"], primal)
        # Fallback retry with larger dual_scale if width > CERT_TOL
        if ub - lb > CERT_TOL:
            print(f"[MCF] retry {name} t={t} width={float(ub-lb):.2e} with higher dual_scale", flush=True)
            row = solve_mcf_period(inst, ecmp, t, time.perf_counter() + period_cap_s, row["opt_paths"], dual_scale=1_000_000_000)
            primal = pack_primal(inst, t, row["active"])
            lb, ub = validate_physical(inst, t, row["lengths"], primal)
        warm = row.pop("opt_paths")
        row.pop("active")
        assert lb == Q(row["lower"])
        assert ub - lb <= CERT_TOL, f"MCF width exceeded 1e-7 on {name} t={t}: {float(ub-lb):.3e} (status={row['status']})"
        filename = f"routes_{t:02d}.json.gz"
        out_b = json.dumps(primal, allow_nan=False, separators=(",", ":")).encode("ascii")
        (folder / filename).write_bytes(gzip.compress(out_b, compresslevel=2, mtime=0))
        row.update(period=t, upper=str(ub), width=str(ub - lb), primal=filename, cpu_ns=time.process_time_ns() - t0)
        periods.append(row)
        print(f"  {name} t={t:02d} lb={float(lb):.8f} width={float(ub-lb):.2e} r={row['rounds']} cpu={row['cpu_ns']/1e9:.2f}s", flush=True)

    cpu_ns = time.process_time_ns() - cpu0
    wall_ns = time.perf_counter_ns() - wall0
    peak_rss = psutil.Process().memory_info().peak_wset
    loader.dump(folder / "certificate.json", periods)
    loader.dump(folder / "status.json", dict(instance=name, cpu_ns=cpu_ns, wall_ns=wall_ns, peak_rss_bytes=peak_rss))
    loader.seal(folder)
    return cpu_ns / 1e9, wall_ns / 1e9, peak_rss


def load_ref_lower(name: str, ref_root: Path = loader.REFS) -> tuple[Q, ...]:
    folder = ref_root / name
    loader.check_seal(folder)
    cert = loader.read(folder / "certificate.json")
    assert all(Q(0) <= Q(r["width"]) <= CERT_TOL for r in cert)
    return tuple(Q(r["lower"]) for r in cert)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["preflight", "reserved"])
    ap.add_argument("--period-cap", type=float, default=300.0)
    args = ap.parse_args()

    psutil.Process().cpu_affinity([6])
    if args.target == "preflight":
        out_root = HERE / "preflight" / "references"
        names = ["setA-01", "setA-03"]
        allow_reserved = False
    else:
        out_root = loader.REFS
        names = list(loader.RESERVED_IDS)
        allow_reserved = True

    out_root.mkdir(parents=True, exist_ok=True)
    tot_cpu = tot_wall = 0.0
    max_rss = 0
    for name in names:
        c, w, r = solve_instance_ref(name, out_root, allow_reserved=allow_reserved, period_cap_s=args.period_cap)
        tot_cpu += c
        tot_wall += w
        max_rss = max(max_rss, r)
    if args.target == "reserved" and tot_cpu > 0:
        loader.record_compute(
            "EXP-S4-MCF",
            "mcf_certificates",
            "formal_experiments/mcf_references.py",
            len(names),
            tot_cpu,
            tot_wall,
            max_rss,
            0,
            "OK",
            f"period_cap_s={args.period_cap}",
        )
    print(f"[MCF {args.target}] done cpu_s={tot_cpu:.2f} wall_s={tot_wall:.2f} peak_MiB={max_rss/(1024*1024):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
