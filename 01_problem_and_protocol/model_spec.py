"""Model v1.0. Pure T-ASR definitions and exact evaluation of a supplied plan.

All weights, volumes, capacities, ECMP fractions and loads are exact. An entry
of the score is an integer in units of 10^-6, including zeros and repeats.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction as Q
from heapq import heappop, heappush
from itertools import pairwise
from math import gcd, lcm
from typing import Iterable

VERSION = "Model v1.0"
SCALE = 10**6
Path = tuple[int, ...]
Plan = tuple[tuple[Path, ...], ...]  # [demand][time], both endpoints included


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def integer(x, lower: int = 0) -> int:
    require(type(x) is int and x >= lower, f"expected int >= {lower}, got {x!r}")
    return x


def number(x, positive=False) -> Q:
    require(type(x) in (int, Q, Decimal), "use int/Fraction/Decimal, never binary floating point")
    if isinstance(x, Decimal):
        require(x.is_finite(), "non-finite input")
    v = Q(x)
    require(v > 0 if positive else v >= 0, "invalid sign")
    return v


def tick(load: Q) -> int:
    """Nearest micro-unit with ties to even, integer arithmetic only."""
    x = number(load)
    a, b = divmod(x.numerator * SCALE, x.denominator)
    return a + int(2 * b > x.denominator or (2 * b == x.denominator and a % 2 == 1))


def vertex(x: int, n: int) -> int:
    require(integer(x) < n, "node outside instance")
    return x


@dataclass(frozen=True)
class Arc:
    tail: int
    head: int
    weight: Q
    capacity: Q

    def __post_init__(self):
        object.__setattr__(self, "weight", number(self.weight, True))
        object.__setattr__(self, "capacity", number(self.capacity, True))


@dataclass(frozen=True)
class Demand:
    src: int
    dst: int
    volume: tuple[Q, ...]

    def __post_init__(self):
        object.__setattr__(self, "volume", tuple(number(v) for v in self.volume))


@dataclass(frozen=True)
class Instance:
    n: int
    arcs: tuple[Arc, ...]
    demands: tuple[Demand, ...]
    K: int
    off: tuple[frozenset[int], ...]  # includes the nominal period
    limits: tuple[int | None, ...]  # index t-1 for boundary t, None means infinity

    def __post_init__(self):
        integer(self.n, 1)
        require(2 <= integer(self.K) <= 8, "K must be 2..8 segments")
        object.__setattr__(self, "arcs", tuple(self.arcs))
        object.__setattr__(self, "demands", tuple(self.demands))
        object.__setattr__(self, "limits", tuple(self.limits))
        object.__setattr__(self, "off", tuple(frozenset(row) for row in self.off))
        require(self.T >= 1 and not self.off[0], "missing nominal period or outage at t=0")
        require(len(self.limits) == self.T - 1, "need one budget per boundary")
        for k in self.limits:
            if k is not None:
                integer(k)
        seen = set()
        for a in self.arcs:
            u, v = vertex(a.tail, self.n), vertex(a.head, self.n)
            require(u != v and (u, v) not in seen, "loop or parallel physical arc")
            seen.add((u, v))
        for row in self.off:
            for e in row:
                require(integer(e) < len(self.arcs), "unknown failed arc")
        for d in self.demands:
            require(vertex(d.src, self.n) != vertex(d.dst, self.n), "same demand endpoints")
            require(len(d.volume) == self.T, "traffic horizon mismatch")

    @property
    def T(self):
        return len(self.off)

    @property
    def weights(self):
        scale = lcm(*(e.weight.denominator for e in self.arcs))
        vals = [int(e.weight * scale) for e in self.arcs]
        unit = gcd(*vals) or 1
        return tuple(v // unit for v in vals)


def segments(p: Path) -> frozenset[tuple[int, int]]:
    return frozenset(pairwise(p))


def edits(p: Path, other: Path) -> int:
    return len(segments(p) ^ segments(other))


def default_plan(inst: Instance) -> Plan:
    """The direct table is feasible iff every demand is reachable in every period."""
    return tuple(((d.src, d.dst),) * inst.T for d in inst.demands)


def trail(p: Path, d: Demand, inst: Instance) -> None:
    require(isinstance(p, tuple) and 2 <= len(p) <= inst.K + 1, "segment count")
    require(p[0] == d.src and p[-1] == d.dst, "wrong demand terminals")
    for x in p:
        vertex(x, inst.n)
    require(all(x != y for x, y in pairwise(p)), "self segment")
    require(len(segments(p)) == len(p) - 1, "duplicate directed segment")


class Period:
    """Fixed IGP map on the live graph. Scope the distance cache to a single period."""

    def __init__(self, inst: Instance, t: int):
        require(integer(t) < inst.T, "period outside horizon")
        self.inst, self.t = inst, t
        self.weights = inst.weights
        self.out = [[] for _ in range(inst.n)]
        self.rev = [[] for _ in range(inst.n)]
        for e, a in enumerate(inst.arcs):
            if e not in inst.off[t]:
                self.out[a.tail].append((a.head, self.weights[e], e))
                self.rev[a.head].append((a.tail, self.weights[e]))
        self._dist = {}

    def distances(self, target: int) -> tuple[int | None, ...]:
        """Reverse Dijkstra with arbitrary-size integer path lengths."""
        vertex(target, self.inst.n)
        if target not in self._dist:
            dist = [None] * self.inst.n
            dist[target] = 0
            heap = [(0, target)]
            while heap:
                length, v = heappop(heap)
                if length != dist[v]:
                    continue
                for u, w in self.rev[v]:
                    new = length + w
                    if dist[u] is None or new < dist[u]:
                        dist[u] = new
                        heappush(heap, (new, u))
            self._dist[target] = tuple(dist)
        return self._dist[target]

    def effective(self) -> frozenset[int]:
        return frozenset(e for u, row in enumerate(self.out) for v, w, e in row
                         if self.distances(v)[u] == w)

    def split(self, source: int, target: int) -> dict[int, Q]:
        """Unit ECMP shares by outgoing arc (not by complete shortest path)."""
        require(vertex(source, self.inst.n) != target, "self segment")
        dist = self.distances(target)
        require(dist[source] is not None, "unreachable segment")
        mass = {source: Q(1)}
        heap = [(-dist[source], source)]
        flows = {}
        while heap:
            neg, u = heappop(heap)
            if u == target:
                continue
            nxt = [(v, e) for v, w, e in self.out[u] if dist[v] is not None and w + dist[v] == -neg]
            require(bool(nxt), "broken shortest path")
            share = mass[u] / len(nxt)
            for v, e in nxt:
                if v not in mass:
                    mass[v] = Q(0)
                    heappush(heap, (-dist[v], v))
                mass[v] += share
                flows[e] = share
        require(mass[target] == 1, "lost ECMP mass")
        return flows

    def incidence(self, p: Path) -> dict[int, Q]:
        """f_e(p) for a structurally valid trail. Physical traversals accumulate."""
        total = defaultdict(Q)
        for u, v in pairwise(p):
            for e, frac in self.split(u, v).items():
                total[e] += frac
        return dict(total)

    def loads(self, paths: Iterable[Path]) -> tuple[Q, ...]:
        traffic = defaultdict(Q)
        for d, p in zip(self.inst.demands, paths, strict=True):
            trail(p, d, self.inst)
            for u, v in pairwise(p):
                require(self.distances(v)[u] is not None, f"unreachable {u}->{v} at {self.t}")
                if d.volume[self.t]:
                    traffic[u, v] += d.volume[self.t]
        flow = [Q(0)] * len(self.inst.arcs)
        for (u, v), volume in traffic.items():
            for e, frac in self.split(u, v).items():
                flow[e] += volume * frac
        require(all(flow[e] == 0 for e in self.inst.off[self.t]), "flow on failed arc")
        return tuple(f / a.capacity for f, a in zip(flow, self.inst.arcs, strict=True))


@dataclass(frozen=True)
class Evaluation:
    loads: tuple[tuple[Q, ...], ...]  # [time][arc]
    costs: tuple[int, ...]  # boundaries 1..T-1
    zero_now: tuple[int, ...]
    zero_always: tuple[int, ...]

    @property
    def vector(self) -> tuple[int, ...]:
        return tuple(sorted((tick(x) for row in self.loads for x in row), reverse=True))

    @property
    def peaks(self) -> tuple[Q, ...]:
        return tuple(max(row, default=Q(0)) for row in self.loads)


def evaluate(inst: Instance, plan: Plan) -> Evaluation:
    require(len(plan) == len(inst.demands), "missing or extra demand")
    costs = [0] * (inst.T - 1)
    now, always = costs.copy(), costs.copy()
    for d, row in zip(inst.demands, plan, strict=True):
        require(len(row) == inst.T, "invalid plan horizon")
        permanent = not any(d.volume)
        for j, (before, after) in enumerate(pairwise(row)):
            delta = edits(before, after)
            costs[j] += delta
            if not d.volume[j + 1]:
                now[j] += delta
            if permanent:
                always[j] += delta
    for j, (c, k) in enumerate(zip(costs, inst.limits, strict=True)):
        require(k is None or c <= k, f"budget exceeded at t={j + 1}")
    loads = tuple(Period(inst, t).loads(row[t] for row in plan) for t in range(inst.T))
    return Evaluation(loads, tuple(costs), tuple(now), tuple(always))


def prefix_certificate(lower: Iterable[Q], feasible: Iterable[Q]) -> tuple[tuple[int, int], ...]:
    """Conditional Rule A certificate (flat coordinate, exact tick).

    Caller must prove that lower bounds EACH labelled residual coordinate for
    ALL feasible plans, and supply a legal witness under any previous locks.
    This arithmetic check alone cannot prove either premise.
    """
    lb, ub = tuple(lower), tuple(feasible)
    require(len(lb) == len(ub) and all(a <= b for a, b in zip(lb, ub)), "invalid bounds")
    floors = tuple(map(tick, lb))
    order = sorted(range(len(lb)), key=lambda i: -floors[i])
    score = sorted(map(tick, ub), reverse=True)
    equal = []
    for i, b in zip(order, score):
        if floors[i] != b:
            break
        equal.append((i, b))
    return tuple(equal)
