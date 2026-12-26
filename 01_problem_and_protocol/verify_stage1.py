"""Read-only Stage 1 regression checks. No subprocess, tuning, or blind import."""
from __future__ import annotations

import hashlib
import itertools as it
import json
import math
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import eval_protocol as ep
import model_spec as m


def check(ok, details):
    if not ok:
        raise AssertionError(details)


def reject(f, *args, error=ValueError, **kwargs):
    try:
        f(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"negative control accepted: {f.__name__}")


def _side(adj, start, blocked, stop=None):
    seen = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v, e in adj[u]:
            if e == blocked or v in seen:
                continue
            if v == stop:
                return None
            seen.add(v)
            stack.append(v)
    return seen


def cut_ledger(g):
    """Check actual directed cut witnesses on every live effective arc.

    Includes zero-load coordinates, has no incumbent filter, and credits the
    union of the two crossing sets only once. No claim of complete K-minima.
    """
    z, t = g.inst, g.t
    usable = g.effective()
    out, rev = [[] for _ in range(z.n)], [[] for _ in range(z.n)]
    for e in usable:
        a = z.arcs[e]
        out[a.tail].append((a.head, e))
        rev[a.head].append((a.tail, e))
    vol = [(i, d.src, d.dst, d.volume[t]) for i, d in enumerate(z.demands) if d.volume[t]]
    floor = [Q(0)] * len(z.arcs)
    info = {}
    for e in usable:
        a = z.arcs[e]
        R = _side(out, a.tail, e, a.head)
        if R is None:
            continue
        S = _side(rev, a.head, e)
        # Validate the certificates directly against ALL effective crossings.
        check({j for u in R for v, j in out[u] if v not in R} == {e}, "source cut")
        check({j for v in S for u, j in rev[v] if u not in S} == {e}, "sink cut")
        forced = {i for i, s, b, _ in vol if (s in R and b not in R) or (s not in S and b in S)}
        floor[e] = sum((z.demands[i].volume[t] for i in forced), Q(0)) / a.capacity
        info[e] = (S, R, forced)
    return tuple(floor), info


def archived_witness(name, z):
    """Only a submitted feasible certificate, never an import from its producer."""
    ep.dev_only(name)
    base = ep.ROOT / "04_spike/CAND-01_r2/runs/r2_proto_pivot_16_60s"
    lock = (base / "seal.json").read_bytes()
    check(hashlib.sha256(lock).hexdigest() ==
          "c6eb83dbd7285d1a836893b5f719b1b4445c669551c6b24ee5aded8be126ee91", "seal drift")
    path = f"solutions/{name}_Proto_Pivot.json.gz"
    data = (base / path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == json.loads(lock)[path], "certificate drift")
    obj = ep.unpack(data)
    check(obj["instance"] == name, "wrong certificate")
    return ep.from_srpaths(z, obj["srpaths"])


def dev_evidence():
    # All coordinates, including zero and failed links. Never replace by a threshold.
    expected = {"setB-05": (18144, 268, 12, 65979, 383189),
                "setB-09": (30264, 33, 136, 31678, 31827),
                "setB-03": (15120, 66, 44, 442098, 443172)}
    light = ep.load_dev("setA-05")
    check((light.n * max(light.weights)).bit_length() == 67, "integer scaling")
    for name in ("setB-05", "setB-09", "setB-03"):
        start = time.process_time()
        z = ep.load_dev(name)
        rows = archived_witness(name, z)
        actual = m.evaluate(z, rows)
        check(sum(actual.zero_now) == 0, "zero traffic edit")
        scores = actual.vector
        lower = []
        raw = list(it.chain.from_iterable(actual.loads))
        feature = {}
        width = len(z.arcs)
        for t in range(z.T):
            g = m.Period(z, t)
            floor, cert = cut_ledger(g)
            lower.extend(floor)
            if name == "setB-05" and t == 4:
                S, R, ids = cert[840]
                check(S == {326, 497, 498, 499} and len(ids) == 71 and {2656, 3955} <= ids, "05 basin")
                check(floor[840] == actual.loads[t][840] == max(raw), "05 floor not attained")
                check(len(R) == 543 and floor[840] == Q(5193897, 10625000)
                      and round(floor[840] * 10**8) == 48883736, "05 load")
                a = z.arcs[840]
                check((a.tail, a.head, a.capacity) == (213, 326, 850), "05 bottleneck")
                # Physical-flow upper witness. Move demand 3955 to its direct live physical arc.
                d, link = z.demands[3955], z.arcs[839]
                check(839 not in z.off[t] and (d.src, d.dst) == (link.tail, link.head), "bypass")
                check((d.src, d.dst, link.capacity, d.volume[t], actual.loads[t][839])
                      == (310, 499, 9903, Q("147.061075"), 0), "05 physical data")
                check({839, 361}.isdisjoint(g.effective()), "both physical bypasses should be non-tight")
                alt = list(raw)
                for e, f in g.incidence(rows[3955][t]).items():
                    alt[t * width + e] -= f * d.volume[t] / z.arcs[e].capacity
                alt[t * width + 839] += d.volume[t] / link.capacity
                check(min(alt) >= 0 and m.tick(max(alt)) == 475623 < scores[0] == 488837,
                      "MCF upper witness")
                feature["840"] = (str(floor[840]), len(ids), len(R), m.tick(max(alt)))
            if name == "setB-05" and t == 11:
                base = [(d.src, d.dst) for d in z.demands]
                before = g.loads(base)
                base[1266] = (76, 38, 270)
                after = g.loads(base)
                check(m.edits((76, 270), base[1266]) == 3 <= z.limits[t - 1], "boundary")
                check(rows[1266][t] == base[1266] and z.limits[t-1] == 31, "05 archived trace")
                check(before[1465] == floor[1465] == Q(527700611, 11084000000)
                      and round(after[1465] * 10**8) == 11093873, "05 low lock")
                a, b = (sorted(map(m.tick, x), reverse=True) for x in (before, after))
                check(a[0] == b[0] == 877849 and (b[1], a[1]) == (627551, 668272)
                      and (m.tick(before[282]), m.tick(after[282])) == (668272, 609086), "05 benefit")
                feature["1465"] = (str(floor[1465]), str(after[1465]), a[1], b[1])
            if name == "setB-09" and t == 10:
                feature["1645"] = (str(floor[1645]), len(cert[1645][2]))
                check(floor[1645] == Q(634669, 4000000) and len(cert[1645][2]) == 4
                      and m.tick(floor[1645]) == 158667, "09 floor")
            if name == "setB-03" and t == 10:
                feature["1187,1186"] = (m.tick(floor[1187]), m.tick(floor[1186]))
                check(feature["1187,1186"] == (655910, 632158), "03 non-prefix")
        pinned = m.prefix_certificate(lower, raw)
        ranking = sorted(map(m.tick, lower), reverse=True)
        size = len(pinned)
        check(size < len(raw) and (len(raw), sum(actual.costs), size, ranking[size], scores[size])
              == expected[name], f"Dev certificate regression {name}")
        if name == "setB-09":
            check(scores[36:40] == (158667, 156348, 151361, 150026), "09 ranks")
            check(sum(x > 158667 for x in ranking) == 36, "09 count above")
        if name == "setB-03":
            check((scores[13], scores[14], scores[19]) == (658349, 655910, 604674), "03 rank vs label")
        print("Dev", name, "N", len(raw), "sum_dist", sum(actual.costs), "prefix", len(pinned),
              "first_unmatched_lb/ub", ranking[len(pinned):len(pinned)+1], scores[len(pinned):len(pinned)+1],
              feature, "CPU", round(time.process_time() - start, 3), flush=True)


def toy(n, arcs, demands, K=2, budgets=(), failures=None):
    off = failures if failures is not None else ((),) * (1 + len(budgets))
    return m.Instance(n, tuple(m.Arc(*e) for e in arcs), tuple(m.Demand(*d) for d in demands),
                      K, off, budgets)


def triangle(budgets=(1,), extra=False, zero=False):
    arcs = [(0, 2, 1, 10), (0, 1, 1, 100), (1, 2, 1, 20)]
    ds = [(0, 2, (2, 0, 9)), (1, 2, (6, 0, 1))] if zero else [(0, 2, (2, 9)), (1, 2, (6, 1))]
    if extra:
        arcs.append((3, 4, 1, 10))
        ds.append((3, 4, (10, 1)))
    return toy(5 if extra else 3, arcs, ds, budgets=budgets)


def binary_plan(z, word):
    return (tuple((0, 2) if c == "P" else (0, 1, 2) for c in word),) + m.default_plan(z)[1:]


def ladder(weight, K):
    return toy(4, [(0, 3, 1, 1), (0, 1, 2, 1), (1, 2, 2, 1),
                   (2, 3, 2, 1), (3, 2, 1, 1), (1, 0, weight, 1)], [(0, 3, (1,))], K=K)


def quantized_toy(delta, floor):
    return toy(3, [(0, 2, 1, 100000), (0, 1, 1, 10**8), (1, 2, 1, 10**8)],
               [(0, 2, (delta,)), (1, 2, (floor,))])


def native_controls():
    audit = [
        ((0, 1, 3), (0, 3)), ((0, 1, 2, 3), (0, 1, 3)),
        ((0, 1, 2, 3), (0, 2, 1, 3)), ((0, 1, 3), (0, 2, 3)),
    ]
    check([m.edits(*r) for r in audit] == [3, 3, 6, 4] and
          sum(m.edits(*r) for r in audit[-2:]) == 10, "Orange Table 1")
    # Three equal-length complete routes. The first branch carries 1/2, not 1/3.
    diamond = toy(6, [(0, 1, 1, 1), (0, 2, 1, 1), (1, 5, 2, 1),
                      (2, 3, 1, 1), (2, 4, 1, 1), (3, 5, 1, 1), (4, 5, 1, 1)],
                  [(0, 5, (1,))])
    check(m.Period(diamond, 0).split(0, 5) ==
          {0: Q(1, 2), 1: Q(1, 2), 2: Q(1, 2), **{j: Q(1, 4) for j in range(3, 7)}}, "ECMP")
    repeat = toy(4, [(0, 1, 1, 1), (1, 0, 1, 1), (0, 2, 1, 1), (2, 0, 1, 1),
                     (1, 3, 1, 1)], [(0, 3, (1, 1))], 5, (0,))
    p, q = (0, 1, 0, 2, 0, 3), (0, 2, 0, 1, 0, 3)
    ev = m.evaluate(repeat, ((p, q),))
    check(ev.costs == (0,) and ev.peaks == (2, 2) and p != q, "trail order and physical repeats")
    # Two different point-mass distributions, common segment marginals.
    check(m.segments(p) == m.segments(q) and ev.loads == m.evaluate(repeat, ((p, p),)).loads,
          "marginal projection")
    check(m.edits((0, 3), (0, 1, 0, 3)) == 2, "two edits")
    for bad in ((0, 0, 3), (0, 1, 0, 1, 3), (0, 4, 3), (3, 0), (0, 1, 0, 2, 0, 1, 3)):
        reject(m.evaluate, repeat, ((bad, bad),))
    reject(m.evaluate, triangle(), binary_plan(triangle(), "PV"))
    reject(m.evaluate, triangle(), (((0, 1, 2, 2), (0, 1, 2, 2)), ((1, 2), (1, 2))))
    outage = toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (1, 1))],
                 budgets=(0,), failures=((), (0,)))
    check(m.evaluate(outage, m.default_plan(outage)).loads == ((1, 0, 0), (0, 1, 1)), "live graph")
    # The only local minimizer at t=0 uses a waypoint unreachable at t=1.
    blocked = toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (1, 1))],
                  budgets=(0,), failures=((), (1,)))
    check(m.Period(blocked, 0).loads([(0, 1, 2)])[0] == 0 and
          min(x.loads[0][0] for x, _ in brute(blocked)) == 1, "non-extendible local minimum")
    unreachable = toy(2, [(0, 1, 1, 1)], [(0, 1, (1, 0))], budgets=(0,), failures=((), (0,)))
    reject(m.evaluate, unreachable, m.default_plan(unreachable))
    reject(toy, 2, [(0, 1, 1, 1), (0, 1, 1, 1)], [])
    reject(toy, 2, [(0, 1, 0, 1)], [])
    reject(toy, 2, [(0, 1, 1, 0)], [])
    reject(toy, 2, [], [(0, 1, (-1,))])
    reject(toy, 2, [], [], 9)
    reject(m.tick, float("nan"))
    reject(m.tick, 0.1)
    reject(ep.from_srpaths, triangle(), [{"d": 0, "t": 0, "w": []}] * 2)
    reject(ep.from_srpaths, triangle(), [{"d": -1, "t": 0, "w": []}])
    check(ep.from_srpaths(triangle(), []) == m.default_plan(triangle()), "omission")
    for w, K, expected in [(1, 2, Q(1)), (3, 2, Q(1, 2)), (1, 3, Q(0))]:
        z = ladder(w, K)
        g = m.Period(z, 0)
        tables = list(all_trails(z, g, z.demands[0]))
        check(cut_ledger(g)[0][0] == 0 and
              min(g.incidence(p).get(0, 0) for p in tables) == expected, "non-cut K-floor")
    isolated = toy(4, [(0, 1, 1, 1), (1, 2, 1, 1), (2, 3, 1, 1)], [(0, 3, (1,))])
    g = m.Period(isolated, 0)
    check(cut_ledger(g)[0][1] == 0 and all(g.incidence(p)[1] == 1 for p in
                                          all_trails(isolated, g, isolated.demands[0])), "cut incomplete")
    print("E0/E1 native: Table 1, ECMP, trails, outages, budget and K-dependent lower bounds OK")
    return diamond, repeat, outage, unreachable


def all_trails(z, g, d):
    """Tiny directed segment-trail enumeration, with optional returns to the sink."""
    def visit(p, used):
        if p[-1] == d.dst:
            yield p
        if len(used) == z.K:
            return
        for v in range(z.n):
            pair = p[-1], v
            if pair[0] != v and pair not in used and g.distances(v)[pair[0]] is not None:
                yield from visit(p + (v,), used | {pair})
    return visit((d.src,), set())


def brute(z):
    graphs = [m.Period(z, t) for t in range(z.T)]
    choices = [list(all_trails(z, g, d)) for d in z.demands for g in graphs]
    feasible = []
    for flat in it.product(*choices):
        rows = tuple(flat[k:k+z.T] for k in range(0, len(flat), z.T))
        if any(k is not None and sum(m.edits(row[t-1], row[t]) for row in rows) > k
               for t, k in enumerate(z.limits, 1)):
            continue
        feasible.append((m.evaluate(z, rows), rows))
    return feasible


def theorem_controls():
    z = triangle()
    pp, vv = (m.evaluate(z, binary_plan(z, p)) for p in ("PP", "VV"))
    check(pp.vector == (900000, 300000, 200000, 50000, 0, 0) and
          vv.vector == (500000, 400000, 90000, 20000, 0, 0), "triangle values")
    check(pp.peaks[0] < vv.peaks[0] and vv.vector < pp.vector and
          pp.loads[0][2] == Q(3, 10) < vv.loads[0][2], "static lock / myopia")
    z2 = triangle(extra=True)
    check(ep.compare(*(m.evaluate(z2, binary_plan(z2, p)).vector for p in ("VV", "PP")))["first_rank"]
          == 2, "MLU tie")
    transient = triangle((3, 0), zero=True)
    opt = min(brute(transient), key=lambda x: x[0].vector)[0]
    guard = min((ev for ev, _ in brute(transient) if not any(ev.zero_now)), key=lambda x: x.vector)
    check(opt.zero_now == (3, 0) and opt.vector < guard.vector, "guard shrinks feasible domain")
    reject(m.evaluate, transient, binary_plan(transient, "PPV"))
    tied = toy(3, [(0, 2, 1, 10**7), (0, 1, 1, 10**7), (1, 2, 1, 10**7)],
               [(0, 2, (1,)), (1, 2, (10**7,))])
    a, b = (m.evaluate(tied, binary_plan(tied, c)) for c in "PV")
    check(a.vector == b.vector and b.peaks[0] > a.peaks[0] + Q(1, 10**9), "raw cap loses tie")
    flip = quantized_toy(2, 100000049)
    a, b = (m.evaluate(flip, binary_plan(flip, c)) for c in "PV")
    check(b.peaks[0] - a.peaks[0] <= Q(1, 10**7) and a.vector < b.vector and
          a.vector[1:] > b.vector[1:], "epsilon reverses lex order")
    check(not m.prefix_certificate([0, 0, a.peaks[0]], b.loads[0]), "do not lock across bins")
    reject(m.prefix_certificate, [1], [0])
    print("E1 negative witnesses: low lock, myopia, Rank-1, instantaneous zero, raw cap and epsilon")
    return transient, tied, flip


def algebra_and_grid():
    import numpy as np
    import scipy
    import sympy as s
    from scipy.sparse.csgraph import dijkstra

    x, y, a, b = s.symbols("x y a b", real=True)
    pair = x * (1 - y) + (1 - x) * y
    for i, j in it.product((0, 1), repeat=2):
        check(pair.subs({x: i, y: j}).equals(abs(i-j)) is True, "binary edit")
    check(s.simplify((a - b) + b - a).equals(0) is True, "cut flow")
    first, direct, via = (3 + x) / 10, 9 * (1 - x) / 10, (1 + 9 * x) / 20
    # Convex combinations eliminate the variable and give exact LP lower bounds.
    check(((9 * first + direct) / 10).equals(s.Rational(9, 25)) is True, "diagonal")
    check(((direct + 2 * via) / 3).equals(s.Rational(1, 3)) is True, "independent")
    grid = np.arange(27001) / 27000
    v0, p1, v1 = (3 + grid) / 10, 0.9 * (1 - grid), (1 + 9 * grid) / 20
    both = np.maximum(p1, v1)
    diag = np.maximum(v0, both)
    check(abs(diag.min() - .36) < 1e-13 and abs(both.min() - 1/3) < 1e-13
          and grid[diag.argmin()] == .6 and abs(grid[both.argmin()] - 17/27) < 1e-13, "grid")
    check(np.all(np.diff(v0) >= 0) and np.all(np.diff(p1) <= 0), "monotonicity")
    for i in range(2001):
        for eps in (-1, 0, 1):
            q = Q(1000 * i + 500 + eps, 10**9)
            check(m.tick(q) == i + (eps > 0 or eps == 0 and i % 2 == 1), "rounding")
    for w in (1, 3):
        z = ladder(w, 2)
        graph = np.zeros((z.n, z.n))
        for e in z.arcs:
            graph[e.tail, e.head] = int(e.weight)
        distances = dijkstra(graph, directed=True)
        g = m.Period(z, 0)
        check(all([math.inf if x is None else x for x in g.distances(j)] == list(distances[:, j])
                  for j in range(z.n)), "distances")
    print("L1/L2", s.__version__, np.__version__, scipy.__version__, "27001 fractions, 6003 tick probes")


def relaxation_controls():
    import highspy

    for shared, expected in ((True, .36), (False, 1/3)):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("primal_feasibility_tolerance", 1e-9)
        h.setOptionValue("dual_feasibility_tolerance", 1e-9)
        r = h.addVariable(lb=0, ub=1)
        s = r if shared else h.addVariable(lb=0, ub=1)
        peak = h.addVariable(lb=0)
        for expr in ((2 - 2*r)*.1, 2*r*.01, (6 + 2*r)*.05,
                     (9 - 9*s)*.1, 9*s*.01, (1 + 9*s)*.05):
            h.addConstr(expr <= peak)
        h.minimize(peak)
        status = h.getModelStatus()
        info = h.getInfo()
        check(status == highspy.HighsModelStatus.kOptimal and
              abs(h.val(peak) - expected) <= 1e-9 and
              info.max_primal_infeasibility <= 1e-9 and info.max_dual_infeasibility <= 1e-9, "LP")
        print("L2 HiGHS", h.version(), "diagonal" if shared else "independent", status,
              h.val(peak), info.max_primal_infeasibility, info.max_dual_infeasibility)


def oracle_controls(native, cases):
    import exact_oracle as oracle
    from unittest.mock import Mock, patch

    examples = [triangle(), triangle((0,)), triangle((3,)), triangle((None,)), triangle(extra=True),
                *native, *cases, ladder(1, 2), ladder(3, 2), ladder(1, 3), toy(1, [], []),
                toy(2, [(0, 1, 1, 2)], [(0, 1, (3,))]),
                toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (0, 0))], budgets=(3,))]
    ranks, total, counts = 0, 0, defaultdict(int)
    for j, z in enumerate(examples):
        candidates = brute(z)
        total += len(candidates)
        result = oracle.solve(z)
        audit = result.audit
        check(len(audit) == 6, "solver audit")
        run = audit["run"]
        check(run["within_budget"] and run["wall_s"] <= run["budget_s"] == 8.0, "oracle time")
        code, reason = audit["status_termination"]
        counts[code] += 1
        summary = audit["incumbent_and_bounds"]
        expected = min((e.vector for e, _ in candidates), default=None)
        if expected is None:
            check(code == "INFEASIBLE" and result.witness is None, "infeasible instance")
        else:
            check(code == "OPTIMAL" and summary["proved"] == expected == summary["ticks"] and
                  result.witness in {p for e, p in candidates if e.vector == expected}, "exact reference")
            check(audit["residual_and_tolerance"]["score_checked_through_rank"] == len(expected),
                  "residual scope")
            check(all(row[1] == "OPTIMAL" and row[2] == row[3] and row[4] == 0
                      for row in summary["rows_rank_status_primal_bound_gap_wall_s"]), "rank gaps")
            ranks += len(expected)
            # Check preservation of the entire optimal set on each small instance.
            loads = {p: tuple(it.chain.from_iterable(e.loads)) for e, p in candidates}
            lb = list(map(min, zip(*loads.values())))
            optima = {p for e, p in candidates if e.vector == expected}
            for witness in candidates:
                locks = dict(m.prefix_certificate(lb, loads[witness[1]]))
                residual = {p: tuple(sorted((m.tick(x) for i, x in enumerate(v) if i not in locks),
                                            reverse=True)) for p, v in loads.items()
                            if all(m.tick(v[i]) == b for i, b in locks.items())}
                best = min(residual.values())
                check({p for p, v in residual.items() if v == best} == optima, "argmin set")
        if j in (0, 8):
            print("L3 audit", j, audit)
    check((len(examples), dict(counts), ranks, total) ==
          (18, {"OPTIMAL": 17, "INFEASIBLE": 1}, 95, 74), "enumeration coverage")
    print("L3", len(examples), dict(counts), "ranks", ranks, "brute feasible plans", total)
    for big in (10**400, 2**1100):
        huge = toy(2, [(0, 1, big, 1)], [(0, 1, (1,))])
        audit = oracle.solve(huge).audit
        check(audit["incumbent_and_bounds"]["proved"] == (10**6,)
              and audit["run"]["within_budget"], "arbitrary-size IGP weight")
    # A simulated overrun of the last rank or its replay may not pass the time gate.
    clock = Mock(wraps=time)
    clock.perf_counter.side_effect = [0.0, 0.01, 8.001]
    with patch.object(oracle, "time", clock):
        late = oracle.solve(huge).audit
    check(late["status_termination"][0] == "OPTIMAL" and not late["run"]["within_budget"],
          "late final rank")
    clock.perf_counter.side_effect = [0.0, 0.01, 8.001, 8.002]
    with patch.object(oracle, "time", clock):
        partial = oracle.solve(triangle()).audit
    check(partial["status_termination"][0] == "INCOMPLETE" and not partial["run"]["within_budget"]
          and partial["residual_and_tolerance"]["score_checked_through_rank"] == 1
          and partial["incumbent_and_bounds"]["proved"] == (500000,), "partial prefix")
    reject(oracle.solve, toy(2, [(0, 1, 1, 1)], [(0, 1, (10**16,))]))
    print("L3 controls: huge weights, out-of-domain, simulated late last rank and partial prefix OK")


def adversarial():
    coords = [(l, a, b) for l, a, b in it.product(range(3), repeat=3) if min(a, b) >= l]
    count = 0
    for point in it.product(coords, repeat=4):
        lower, inc, other = zip(*point)
        order = lambda z: sorted(z, reverse=True)
        locks = dict(m.prefix_certificate(lower, inc))
        if order(other) <= order(inc):
            check(all(other[i] * m.SCALE == b for i, b in locks.items()), "prefix violation")
        if all(inc[i] == other[i] for i in locks):
            a, b = (order([v[i] for i in range(4) if i not in locks]) for v in (inc, other))
            check((a < b, a == b) == (order(inc) < order(other), order(inc) == order(other)),
                  "cancellation")
        count += 1

    pairs = list(it.permutations(range(3), 2))
    tested, forced = 0, 0
    for weights in it.product(range(3), repeat=6):
        edges = [(u, v, w, 1) for (u, v), w in zip(pairs, weights) if w]
        bare = toy(3, edges, [], K=3)
        graph = m.Period(bare, 0)
        ods = [(s, b, (1,)) for s, b in pairs if graph.distances(b)[s] is not None]
        inst = toy(3, edges, ods, K=3)
        g = m.Period(inst, 0)
        floor, cert = cut_ledger(g)
        support = {e for s, b, _ in ods for e in g.split(s, b)}
        check(g.effective() == support, "effective support")
        for i, d in enumerate(inst.demands):
            for p in all_trails(inst, g, d):
                incidence = g.incidence(p)
                tested += 1
                for e, (_, _, ids) in cert.items():
                    if i in ids:
                        check(incidence.get(e, 0) >= 1, "cut lower bound fails")
                        forced += 1
    check((count, tested, forced) == (38416, 11892, 9444), "adversarial coverage")
    print("L4 vectors", count, "graphs", 3**6, "trails", tested, "forced incidences", forced)


def smt_controls():
    import z3 as s

    def descending(xs):
        result = []
        for carry in xs:
            for i, old in enumerate(result):
                result[i], carry = s.If(old >= carry, old, carry), s.If(old >= carry, carry, old)
            result.append(carry)
        return result

    def le(a, b):
        value = s.BoolVal(True)
        for x, y in reversed(list(zip(a, b))):
            value = s.Or(x < y, s.And(x == y, value))
        return value

    low, u, v = ([s.Int(f"{group}{i}") for i in range(4)] for group in "luv")
    common = [low[3] >= 0] + [a >= b for a, b in it.pairwise(low)]
    common += [s.And(x >= f, y >= f) for f, x, y in zip(low, u, v)]
    su, sv = descending(u), descending(v)
    for r in range(1, 5):
        engine = s.Solver()
        engine.add(*common, le(sv, su), *(su[i] == low[i] for i in range(r)))
        engine.add(s.Or(*(v[i] != low[i] for i in range(r))))
        check(engine.check() == s.unsat, "SMT prefix lock")
        engine = s.Solver()
        engine.add(*common, *(u[i] == v[i] for i in range(r)))
        engine.add(le(sv, su) != le(descending(v[r:]), descending(u[r:])))
        check(engine.check() == s.unsat, "SMT cancellation")
    # Mutant: simply lock a low coordinate attained at the witness.
    engine = s.Solver()
    engine.add(*common, u[3] == low[3], v[3] > low[3], s.Not(le(su, sv)))
    check(engine.check() == s.sat, "SMT mutant")
    print("L5 Z3", s.get_version_string(), "dimension 4: 8 UNSAT, mutant SAT")


def protocol_controls():
    from dataclasses import replace
    check(len(ep.DEV) == 16 and ep.DEV == frozenset(ep._DEV_HASH) and
          (len(ep.EVAL), len(ep.HELD), len(ep.DIAG3)) == (10, 6, 9), "split")
    check(ep.STRICT == {"setA-08", "setA-12", "setA-18", "setB-04", "setB-06", "setB-08"},
          "exposure denominator")
    for group, strict, sizes in [("ALL", "ALL_except_exposures", (32, 31, 31, 30, 23, 22)),
                                 ("B", "B_except_exposures", (12, 11, 11, 10, 10, 9)),
                                 ("Reserved", "Strict", (16, 15, 15, 14, 7, 6)),
                                 ("HeldOut", "StrictB", (6, 5, 5, 4, 4, 3))]:
        keys = [group + f for f in ("", "_without02", "_without12", "_without02_12", "_withoutD3")]
        check(tuple(len(ep.COHORTS[k]) for k in keys + [strict]) == sizes, "dual denominators")
    # Guard only. Never call a loader with a withheld name, even in a failing test.
    for bad in (*ep.RESERVED, "setA-00", "setB-13", "../setB-01", "setA-01 ", "setb-05", None):
        reject(ep.dev_only, bad, error=PermissionError)
    ep.validate_panel(sorted(ep.DEV), "Dev")
    reject(ep.validate_panel, sorted(ep.DEV)[1:], "Dev")
    reject(ep.validate_panel, sorted(ep.DEV) + ["setA-01"], "Dev")
    a = ep.Receipt(10, 1, 1, 200, 3, 4, 5, 10**10, 100, 1000)
    reject(replace, a, elapsed_ns=212)
    reject(replace, a, threads=2)
    reject(replace, a, limit_s=61)
    z = triangle((3,))
    p = binary_plan(z, "PV")
    ref = (Q(3, 10), Q(1, 3))
    row = ep.metrics(z, p, a, ref)
    check(row["sum_excess_period_mlu"] == Q(1, 6) and row["max_budget_sat"] == 1 and
          row["sum_dist"] == 3 and row["eligible"] and row["peak_rss_bytes"] == 1000, "metrics")
    late = ep.metrics(z, p, replace(a, elapsed_ns=10**10 + 1), ref)
    fallback = ep.metrics(z, m.default_plan(z), replace(a, fallback=True), ref)
    check(ep.paired(row, row)["result"] == "TIE" and ep.paired(late, row)["result"] == "SELF_FAIL"
          and ep.paired(fallback, None)["result"] == "BOTH_FAIL", "censoring")
    check(ep.best_sl({"SL1": row, "SL2": late, "SL3": None}) == (row, ("SL2", "SL3")),
          "envelope failures")
    reject(ep.best_sl, {"SL1": row})
    check(not ep.metrics(z, p, replace(a, peak_rss_bytes=ep.MAX_RSS_BYTES + 1), ref)["eligible"],
          "memory cap")
    check(ep.metrics(z, p, a, None)["sum_excess_period_mlu"] is None, "missing reference")
    reject(ep.paired, row, ep.metrics(z, p, replace(a, threads=8), ref))
    reject(ep.paired, row, ep.metrics(z, p, a, (0, 0)))
    reject(ep.metrics, z, p, a, (1, 1))
    reject(ep.compare, (2, 1), (1,))
    reject(ep.compare, (1, 2), (1, 0))
    check(ep.compare((799999,), (800000,))["tier"] == "A" and
          ep.compare((800000, 140000), (800000, 150000))["tier"] == "B" and
          ep.compare((150000,), (149999,))["tier"] == "C", "tiers")
    # In one instance, a direct route and a waypoint detour can straddle 1.
    # Use real loads, including the tiny secondary link that rounds to zero.
    for direct, via, avoided, decision in [(10000004, 10000011, False, "WIN"),
                                           (10000000, 10000004, True, "TIE")]:
        graph = toy(3, [(0, 2, 1, Q(10**7, direct)), (0, 1, 1, 10**8),
                        (1, 2, 1, Q(10**7, via))], [(0, 2, (1,))])
        x, y = (ep.metrics(graph, binary_plan(graph, c), a, None) for c in "PV")
        xy, yx = ep.paired(x, y), ep.paired(y, x)
        check(xy["avoided_overload"] == yx["created_overload"] == avoided
              and not xy["created_overload"] and xy["result"] == decision, "unrounded overload")
    record = ep.RunRecord("setA-01", "SL1", 10, 1, 0, "TIMEOUT", 10**10 + 100, 200, 2000, a)
    kept = record.scored(z, p, ref)
    check(kept["eligible"] and kept["total_ns"] > kept["elapsed_ns"] and kept["cpu_ns"] == 200,
          "witness before timeout")
    check(not replace(record, termination="CRASH").scored(z, p, ref)["eligible"], "failed run")
    check(not replace(record, peak_rss_bytes=ep.MAX_RSS_BYTES+1).scored(z, p, ref)["eligible"],
          "late RSS overrun")
    check(replace(record, saved=None).scored(z, None, ref) is None, "timeout without witness")
    reject(replace, record, total_ns=10**10-1)
    reject(replace, record, saved=None, termination="RETURNED")
    reject(replace, record, replicate=1)
    reject(ep.paired, kept, replace(record, instance="setA-03").scored(z, p, ref))
    # Synthetic all-failure metadata. No method or case is actually executed.
    roster = ep.BASELINES
    runs = [ep.RunRecord(i, b, d, w, r, "NO_WITNESS", 1, 0, 0)
            for i, b, d, w, r in it.product(ep.DEV, roster, ep.BUDGETS_S, ep.THREADS, range(3))]
    ep.validate_ledger(runs, "Dev", roster)
    reject(ep.validate_ledger, runs[:-1], "Dev", roster)
    reject(ep.validate_ledger, runs + runs[:1], "Dev", roster)
    reject(ep.validate_ledger, runs, "Dev", roster[:-1])
    z0 = triangle((3, 0), zero=True)
    transient = ep.metrics(z0, binary_plan(z0, "PVV"), a, (0, 0, 0))
    check(not transient["eligible"] and transient["feasible"] and transient["transient_zero_sum"] == 3
          and transient["permanent_zero_sum"] == 0, "zero semantics")
    z1 = toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (0, 0))], budgets=(3,))
    check(ep.metrics(z1, binary_plan(z1, "PV"), a, (0, 0))["permanent_zero_sum"] == 3, "permanent")
    # Synthetic tickets only. A non-routable reserved domain precludes a real fetch.
    tickets = tuple(ep.Ticket(f"https://example.invalid/{j}", f"{j:064x}", 9, 11+2*j, 12+2*j, (0,))
                    for j in range(6))
    edges = tuple(range(10, 23))
    off, limits = ep.maintenance_contract(3, tickets, edges, 0)
    check(len(limits) == 11 and all(k == 10 for k in limits)
          and [int(bool(x)) for x in off] == [0, 1] * 6, "external timing")
    fake = toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (1,) * 12)],
               K=8, budgets=limits, failures=off)
    check(m.evaluate(fake, m.default_plan(fake)).peaks == (1,) * 12, "toy external map")
    reject(ep.maintenance_contract, 3, tickets[1:], edges, 0)
    reject(ep.maintenance_contract, 3, tickets + tickets[:1], edges, 0)
    reject(ep.maintenance_contract, 3, (replace(tickets[0], announced=11), *tickets[1:]), edges, 0)
    reject(ep.maintenance_contract, 3, (replace(tickets[0], arcs=(3,)), *tickets[1:]), edges, 0)
    reject(ep.maintenance_contract, 3, (replace(tickets[0], announced=10), *tickets[1:]), edges, 0)
    reject(ep.maintenance_contract, 3, tuple(replace(r, announced=8) for r in tickets),
           (9, *edges[1:]), 0)
    reject(ep.maintenance_contract, 3, tickets, (*edges[:-1], 23), 0)
    wide = tuple(replace(r, start=11+6*j, end=14+6*j) for j, r in enumerate(tickets))
    wide_edges = (10, *range(11, 45, 3))
    shadow = ep.Ticket("https://example.invalid/overlap", "e" * 64, 9, 12, 13, (0,))
    check(ep.maintenance_contract(3, (*wide, shadow), wide_edges, 0) == (off, limits), "overlap")
    reject(ep.maintenance_contract, 3, (*wide, replace(shadow, arcs=(1,))), wide_edges, 0)
    print("Protocol: Dev 16, reserved 16, strict 6, deadlines, eligibility, metrics, external toy OK")


def history():
    """Reconcile Dev-only archival ledgers without calling legacy algorithms."""
    import csv
    base = ep.ROOT / "04_spike"
    for folder, table, wins in (("CAND-01", "summary_spike_main.csv", 10),
                                ("CAND-01_r2", "summary_r2_main.csv", 11)):
        with (base / folder / table).open(encoding="utf-8-sig", newline="") as src:
            rows = list(csv.DictReader(src))
        for row in rows:
            ep.dev_only(row["instance"])
        target = "Proto_kt" if wins == 10 else "Proto_Pivot"
        main = [r for r in rows if r["method"] == target]
        ep.validate_panel([r["instance"] for r in main], "Dev")
        check(sum(r["lex_vs_best_sl"] == "WIN" for r in main) == wins and
              not any(r["lex_vs_best_sl"] == "TIE" for r in main), "archived WTL")
    sl = [r for r in rows if r["method"] == "SL2"]
    ep.validate_panel([r["instance"] for r in sl], "Dev")
    for group, secs, exc in [(main, "884.53", "5.3103"), (sl, "168.64", "5.6993")]:
        check(round(sum(Q(r["e2e_s"]) for r in group), 2) == Q(secs) and
              round(sum(Q(r["sum_excess_period_mlu"]) for r in group), 4) == Q(exc), "Dev tradeoff")
    check({r["instance"] for r in main if Q(r["e2e_s"]) > 60} == {"setB-03", "setB-11"},
          "historical tolerance")
    print("History: Dev-only archived r1 10/0/6, r2 11/0/5, timings and excess reconciled")


def integrity():
    import re
    base = Path(__file__).resolve().parent
    old = (ep.ROOT / "memory/00_literature_and_reproduction.md").read_text(encoding="utf-8-sig")
    hashes = re.findall(r"\b[0-9a-fA-F]{64}\b", old)
    check(len(hashes) == 3 and old.startswith("revision: r5_promote\nbased_on: {}\nstatus: CURRENT"),
          "upstream revision or lock count")
    for f in ("download_oa_assets.py", "paper_benchmark_targets.csv", "verify_stage0a.py"):
        check(hashlib.sha256((ep.ROOT / "01_literature" / f).read_bytes()).hexdigest() in hashes,
              f"upstream drift {f}")
    state = (ep.ROOT / "PROJECT_STATE.md").read_text(encoding="utf-8-sig")
    memo = (ep.ROOT / "memory/01_problem_and_protocol.md").read_text(encoding="utf-8-sig")
    check(memo.startswith("revision: r1\nbased_on: {P0: r5_promote}\nstatus: CURRENT\n"), "P1 metadata")
    doc = (base / "math_model.md").read_text(encoding="utf-8-sig")
    check(re.findall(r"^## (\d+)\.", doc, re.M) == list(map(str, range(1, 16))), "model map")
    for text in (state, memo, doc):
        check(m.VERSION in text and ep.VERSION in text and "PENDING_STAGE2A" in text, "version links")
    check("主阶段=01-Full" in state and "memory/00_literature_and_reproduction.md#locks" in state,
          "stage and upstream reference")
    raw = (base / "stage1_review_record_omitted").read_text(encoding="utf-8-sig")
    check(all(h in raw for h in ("L6 Gate 1 独立数学冷审原文", "Gate 1 评测协议与证据一致性",
                                "可执行裁判与核验可靠性")), "missing L6 source")
    for file in ("model_spec.py", "eval_protocol.py", "exact_oracle.py", "verify_stage1.py"):
        h = hashlib.sha256((base / file).read_bytes()).hexdigest()[:12]
        for source in (state, memo):
            match = [line for line in source.splitlines() if file in line and h in line]
            check(len(match) == 1 and f"01_problem_and_protocol/{file}" in match[0], f"lock drift {file}")
        print("Tier-1", file, h)
    check(not any(ep.ROOT.rglob("__pycache__")), "bytecode directory in repository")


def main():
    start = time.perf_counter()
    check(sys.dont_write_bytecode and sys.flags.utf8_mode, "use -B -X utf8")
    print("01-Full", sys.executable, sys.version.split()[0], m.VERSION, ep.VERSION)
    integrity()
    native = native_controls()
    cases = theorem_controls()
    protocol_controls()
    history()
    algebra_and_grid()
    relaxation_controls()
    oracle_controls(native, cases)
    adversarial()
    smt_controls()
    dev_evidence()
    print("Stage 1 checks passed, wall_s", round(time.perf_counter()-start, 3),
          "process_cpu_s", round(time.process_time(), 3), "GPU 0")


if __name__ == "__main__":
    main()
