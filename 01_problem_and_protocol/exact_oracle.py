"""Tiny, independent CP-SAT reference for Model v1.0, with no relaxation.

The compiler does not import the scorer's routing, edit, rounding or bound
routines. Only the final primal residual check uses model_spec.evaluate.
"""
from __future__ import annotations

import itertools as it
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache

import ortools
from ortools.sat.python import cp_model as cp

import model_spec as spec


@dataclass(frozen=True)
class Result:
    witness: spec.Plan | None
    audit: dict


def _coefficients(z, t):
    """Independent rational Floyd-Warshall and path-product ECMP."""
    n = z.n
    distance = [[None] * n for _ in range(n)]
    adj = [[] for _ in range(n)]
    for v in range(n):
        distance[v][v] = Q(0)
    for e, a in enumerate(z.arcs):
        if e not in z.off[t]:
            distance[a.tail][a.head] = a.weight
            adj[a.tail].append((a.head, a.weight, e))
    for w, u, v in it.product(range(n), repeat=3):
        if distance[u][w] is None or distance[w][v] is None:
            continue
        via = distance[u][w] + distance[w][v]
        if distance[u][v] is None or via < distance[u][v]:
            distance[u][v] = via

    @lru_cache(None)
    def unit(u, v):
        out = [Q(0)] * len(z.arcs)

        def visit(x, probability):
            if x == v:
                return
            children = [(y, e) for y, w, e in adj[x] if distance[y][v] is not None
                        and w + distance[y][v] == distance[x][v]]
            for y, e in children:
                flow = probability / len(children)
                out[e] += flow
                visit(y, flow)

        visit(u, Q(1))
        return tuple(out)

    def all_tables(demand):
        for k in range(z.K):
            for interior in it.product(range(n), repeat=k):
                p = (demand.src,) + interior + (demand.dst,)
                pairs = tuple(zip(p, p[1:]))
                if len(set(pairs)) != k + 1:
                    continue
                if any(u == v or distance[u][v] is None for u, v in pairs):
                    continue
                amounts = [sum(x) * demand.volume[t] / a.capacity
                           for x, a in zip(zip(*(unit(u, v) for u, v in pairs)), z.arcs)]
                yield p, pairs, amounts
    return all_tables


def _quantized(model, terms):
    # Per-coordinate support includes all sums, even those excluded by other
    # periods. The equalities below still use the original integral choices.
    values = {Q(0)}
    for group in terms:
        options = {x for x, _ in group}
        if len(values) * len(options) > 100_000:
            raise ValueError("outside tiny oracle support")
        values = {a + b for a in values for b in options}
    scale = math.lcm(*(x.denominator for g in terms for x, _ in g))
    linear = [(int(x * scale), flag) for g in terms for x, flag in g if x]
    table = sorted((int(x * scale), round(x * 1_000_000)) for x in values)
    if sum(w for w, _ in linear) >= 2**55 or table[-1][1] >= 2**50:
        raise ValueError("outside exact integer envelope")
    raw = model.new_int_var(0, table[-1][0], "")
    quantized = model.new_int_var(0, table[-1][1], "")
    model.add(raw == sum(w * flag for w, flag in linear))
    model.add_allowed_assignments([raw, quantized], table)
    return quantized, table[-1][1]


def _compile(z):
    if (z.n > 6 or len(z.demands) > 6 or z.T > 4 or len(z.arcs) * z.T > 72 or
            sum(z.n**h for h in range(z.K)) * len(z.demands) * z.T > 60_000):
        raise ValueError("outside tiny reference domain")
    model = cp.CpModel()
    choices, ordered = {}, []
    incidence = defaultdict(list)
    bound = 0
    for t in range(z.T):
        tables = _coefficients(z, t)
        terms = [[] for _ in z.arcs]
        for i, d in enumerate(z.demands):
            opts = list(tables(d))
            flags = [model.new_bool_var("") for _ in opts]
            model.add_exactly_one(flags)
            choices[i, t] = [(p, x) for (p, _, _), x in zip(opts, flags)]
            for (_, pairs, _), x in zip(opts, flags):
                for u, v in pairs:
                    incidence[i, t, u, v].append(x)
            if opts:
                for e in range(len(z.arcs)):
                    terms[e].append([(o[2][e], x) for o, x in zip(opts, flags)])
        for column in terms:
            carry, top = _quantized(model, column)
            bound = max(bound, top)
            for j, prior in enumerate(ordered):
                large, small = (model.new_int_var(0, bound, "") for _ in range(2))
                model.add_max_equality(large, [prior, carry])
                model.add_min_equality(small, [prior, carry])
                ordered[j], carry = large, small
            ordered.append(carry)
    for t, limit in enumerate(z.limits, 1):
        if limit is None or limit >= 2 * z.K * len(z.demands):
            continue
        changes = []
        for i in range(len(z.demands)):
            for u, v in it.permutations(range(z.n), 2):
                curr = sum(incidence[i, t, u, v])
                prev = sum(incidence[i, t - 1, u, v])
                diff = model.new_bool_var("")
                model.add_abs_equality(diff, curr - prev)
                changes.append(diff)
        model.add(sum(changes) <= limit)
    return model, choices, ordered


def solve(z: spec.Instance, seconds: float = 8.0) -> Result:
    """One audit row per solved rank. Bounds apply only under the proved prefix."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("finite positive audit timeout required")
    start, cpu = time.perf_counter(), time.process_time()
    model, choices, ordered = _compile(z)
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.absolute_gap_limit = 0
    solver.parameters.relative_gap_limit = 0
    log = []
    witness = score = checked_through = None
    prefix = []
    stop = "all ranks certified"
    for r, x in enumerate(ordered or [0], 1):
        remaining = seconds - (time.perf_counter() - start)
        if remaining <= 0:
            stop = "wall budget before next solve"
            break
        model.minimize(x)
        solver.parameters.max_time_in_seconds = remaining
        status = solver.solve(model)
        label = solver.status_name(status)
        if status == cp.MODEL_INVALID:
            raise ValueError(f"CP-SAT MODEL_INVALID: {model.validate()}")
        feasible = status in (cp.OPTIMAL, cp.FEASIBLE)
        primal = int(round(solver.objective_value)) if feasible else None
        dual = solver.best_objective_bound if feasible else None
        gap = primal - dual if feasible else None
        log.append((r if ordered else 0, label, primal, dual, gap, solver.wall_time))
        if feasible:
            witness = tuple(tuple(next(p for p, f in choices[d, t] if solver.value(f))
                                  for t in range(z.T)) for d in range(len(z.demands)))
            score = spec.evaluate(z, witness).vector
            if score[:len(prefix)] != tuple(prefix) or (ordered and score[r - 1] != primal):
                raise ArithmeticError("score residual")
            checked_through = r if ordered else 0
        if status != cp.OPTIMAL:
            stop = {cp.INFEASIBLE: "infeasible", cp.UNKNOWN: "inconclusive",
                    cp.FEASIBLE: "uncertified incumbent"}[status]
            break
        if gap != 0 or primal != solver.objective_value:
            raise ArithmeticError("nonzero exact gap")
        if ordered:
            prefix.append(primal)
            model.add(x == primal)
    if witness is not None and tuple(prefix) != score[:len(prefix)]:
        raise ArithmeticError("prefix mismatch")
    # Report proof status independently of the total wall-clock qualification.
    # The last solve, witness extraction and exact replay also count.
    wall = time.perf_counter() - start
    return Result(witness, {
        "status_termination": (log[-1][1] if log and stop != "wall budget before next solve"
                               else "INCOMPLETE", stop),
        "direction": "min descending lex, successive exact ranks, micro-units",
        "incumbent_and_bounds": {"ticks": score, "proved": tuple(prefix),
                                 "rows_rank_status_primal_bound_gap_wall_s": tuple(log)},
        "gap": "absolute tick difference per conditional rank, null without primal/valid bound",
        "residual_and_tolerance": {"hard_and_score": 0 if witness is not None else None,
                                   "score_checked_through_rank": checked_through,
                                   "abs_gap": 0, "rel_gap": 0, "arithmetic": "integer + rational"},
        "run": {"model": spec.VERSION, "ortools": ortools.__version__, "workers": 1,
                "wall_s": wall, "cpu_s": time.process_time() - cpu,
                "budget_s": seconds, "within_budget": wall <= seconds},
    })
