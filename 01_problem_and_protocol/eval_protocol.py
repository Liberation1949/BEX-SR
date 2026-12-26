"""Protocol v1.0. Read-only inputs, exposure ledger and paired scoring.

No evaluation-set switch, baseline import, previous solution or reference
bound reaches the decision input. External generation is a record contract.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import MappingProxyType

from model_spec import (Arc, Demand, Instance, Plan, default_plan, evaluate,
                        integer, number, require, vertex)

VERSION = "Protocol v1.0"
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (ROOT.parent.parent / "科研资源库/repro_benchmarks/standalone_repro"
           / "<ORANGE_ROADEF_2026_PUBLIC_DIR>/instances")
BUDGETS_S = (10, 60, 300)
THREADS = (1, 8)
MAX_RSS_BYTES = 32 * 2**30
BASELINES = ("OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "SL2", "SL3")
GROUP_A = frozenset(f"setA-{i:02d}" for i in range(1, 21))
GROUP_B = frozenset(f"setB-{i:02d}" for i in range(1, 13))
ALL = GROUP_A | GROUP_B
DEV = frozenset(x for x in ALL if int(x[-2:]) % 2)
EVAL, HELD = GROUP_A - DEV, GROUP_B - DEV
PRIOR = frozenset({"setB-02"})
DIAG3 = frozenset({*(f"setA-{i:02d}" for i in (2, 4, 6, 10, 14, 16, 20)), "setB-10", "setB-12"})
RESERVED = EVAL | HELD
STRICT = RESERVED - PRIOR - DIAG3
EXTERNAL_SIZE = 12
EXTERNAL_IDS = tuple(f"external-{i:02d}" for i in range(1, EXTERNAL_SIZE + 1))
COHORTS = MappingProxyType({
    "ALL": ALL, "A": GROUP_A, "B": GROUP_B, "Dev": DEV,
    "DevA": DEV & GROUP_A, "DevB": DEV & GROUP_B,
    "Eval": EVAL, "HeldOut": HELD, "Reserved": RESERVED,
    "Strict": STRICT, "StrictA": STRICT & GROUP_A, "StrictB": STRICT & GROUP_B,
    "ALL_except_exposures": ALL - PRIOR - DIAG3,
    "B_except_exposures": GROUP_B - PRIOR - DIAG3,
    **{group + suffix: ids - excluded
       for group, ids in (("ALL", ALL), ("Reserved", RESERVED), ("B", GROUP_B), ("HeldOut", HELD))
       for suffix, excluded in (("_without02", PRIOR), ("_without12", {"setB-12"}),
                                ("_without02_12", PRIOR | {"setB-12"}), ("_withoutD3", DIAG3))},
})

# SHA256 of the concatenated three binary gzip SHA256 digests (net, tm, scenario).
# Source 8362c373f3db. Only Dev instances have importable digests.
_DEV_HASH = MappingProxyType({
    "setA-01": "8afaae891299656f6e8affa4703ecddc9101fb9e3f1bc87689928f48e938d177",
    "setA-03": "a9f72e2a2f41cfc9822a8a7303cea40c0b62b9dd5274c84dea118afaba290011",
    "setA-05": "adc7f09f44a766a27d90c4998a070c3a6f5792721f81ba9038204dad00e3051b",
    "setA-07": "f9d27fe41133b7a94ea1d5528d2c17732ee2efaec7d079f583cadebedb2bf368",
    "setA-09": "5264f1f733139481becd0338fdf1a3bd0de2b3c02e478a422706b2fcb7cbc39a",
    "setA-11": "328fa7554a68b212e4db4ead72d144a0c3ff5872c1490f5de17b00fe8cb33275",
    "setA-13": "232ec93e0928b3391d0b461f478a54f5da6bcd61b6b8ce00c1608db8742ea63f",
    "setA-15": "12fc2ab54ef2f52ab15978f67a25ce6436ccb0be9125f801bf5e0fe9756abafc",
    "setA-17": "959b8ecf9907bc28060a4ae1a87b1a69c30cd6ac138e31834483353dcff77345",
    "setA-19": "14cee5403759fb98d06c57d77bcf8aad4f7220a8499b423b5ae5023805fb47cf",
    "setB-01": "57a16f75a4380e800457ee2a10701edd28bcd68a2d77a2df7fa26a99e77713f4",
    "setB-03": "7b133c4295ab55f37ae28bf3daea3ab0ac35e7fbda95b2541684a0ce35f86314",
    "setB-05": "bce74f1f1fd30c557a0b432539ee6eb29e4573409cd3b8f0c2d24f4159cff9e2",
    "setB-07": "f4a7681aadbe7336dc969ff99eac92ff0890ea87b2653a2f037303108e11732a",
    "setB-09": "b102ea721eae200ec72f21aeb438ccdbbd4cc7df409dd6389941f36652f2bbf8",
    "setB-11": "c3b84ed810dc1f1788b4fd249ca2ca2d6c05c13de1686a56539e8ffcebb01008",
})


def dev_only(name: str) -> None:
    if type(name) is not str or name not in DEV or name not in _DEV_HASH:
        raise PermissionError("01-Full admits only explicitly listed Dev instances")


def _unique_pairs(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON field")
    return obj


def _reject(token):
    raise ValueError(f"invalid JSON constant {token}")


def unpack(blob: bytes) -> dict:
    return json.loads(gzip.decompress(blob), parse_float=Decimal, parse_constant=_reject,
                      object_pairs_hook=_unique_pairs)


def load_dev(name: str) -> Instance:
    dev_only(name)
    files = tuple(ARCHIVE / name[:4] / f"{name}-{part}.json.gz"
                  for part in ("net", "tm", "scenario"))
    require(all(p.resolve(strict=True) == p.absolute() for p in files), "redirected input")
    blobs = tuple(p.read_bytes() for p in files)
    require(sha256(b"".join(sha256(x).digest() for x in blobs)).hexdigest() == _DEV_HASH[name],
            "Dev input drift")
    net, tm, sc = map(unpack, blobs)
    # Some serializations permit multigraphs. Instance checks actual ordered endpoints.
    require(net["directed"] is True, "graph type")
    n = len(net["nodes"])
    require(sorted(integer(v["id"]) for v in net["nodes"]) == list(range(n)), "node ids")
    links = sorted(net["links"], key=lambda e: integer(e["id"]))
    require([e["id"] for e in links] == list(range(len(links))), "arc ids")
    arcs = tuple(Arc(a["from"], a["to"], a["metric"], a["capacity"]) for a in links)
    T = integer(tm["num_time_slots"], 1)
    demands = tuple(Demand(d["s"], d["t"], d["v"]) for d in tm["demands"])
    limits = [None] * (T - 1)
    for row in sc["budget"]:
        t = integer(row["t"], 1)
        require(t < T and limits[t - 1] is None, "bad boundary")
        limits[t - 1] = integer(row["value"])
    require(None not in limits, "missing Orange budget")
    off = [set() for _ in range(T)]
    for row in sc["interventions"]:
        t = integer(row["t"], 1)
        require(t < T, "bad outage period")
        off[t].update(integer(e) for e in row["links"])
    return Instance(n, arcs, demands, sc["max_segments"], tuple(off), tuple(limits))


def from_srpaths(inst: Instance, records: list[dict]) -> Plan:
    """Official sparse serialization. The omitted entries alone mean direct routing."""
    require(type(records) is list, "expected srpaths list")
    plan = [list(row) for row in default_plan(inst)]
    seen = set()
    for r in records:
        require(set(r) == {"d", "t", "w"} and type(r["w"]) is list, "invalid srpaths row")
        d, t = integer(r["d"]), integer(r["t"])
        require(d < len(plan) and t < inst.T and (d, t) not in seen, "duplicate or invalid d,t")
        seen.add((d, t))
        demand = inst.demands[d]
        plan[d][t] = (demand.src, *(vertex(w, inst.n) for w in r["w"]), demand.dst)
    return tuple(map(tuple, plan))


@dataclass(frozen=True)
class Receipt:
    """Disjoint monotone-clock durations, in ns, up to the complete saved witness."""

    limit_s: int
    threads: int
    input_ns: int
    ecmp_ns: int
    reduction_ns: int
    solve_ns: int
    output_ns: int
    elapsed_ns: int
    cpu_ns: int
    peak_rss_bytes: int
    fallback: bool = False
    replicate: int = 0

    def __post_init__(self):
        require(integer(self.limit_s) in BUDGETS_S and integer(self.threads) in THREADS, "protocol arm")
        parts = (self.input_ns, self.ecmp_ns, self.reduction_ns, self.solve_ns, self.output_ns)
        require(sum(integer(p) for p in parts) <= integer(self.elapsed_ns, 1), "clock accounting")
        integer(self.peak_rss_bytes, 1)
        integer(self.cpu_ns, 1)
        require(type(self.fallback) is bool, "bad fallback flag")
        require(integer(self.replicate) in (0, 1, 2), "invalid replicate")

    @property
    def timely(self):
        return self.elapsed_ns <= self.limit_s * 10**9


def metrics(inst: Instance, plan: Plan, receipt: Receipt, reference) -> dict:
    """Post-run only. reference is the fixed per-period MCF value, never a decision input."""
    ev = evaluate(inst, plan)
    base = None if reference is None else tuple(number(x) for x in reference)
    excess = residual = None
    if base is not None:
        require(len(base) == inst.T, "need all period references")
        residual = max(Q(0), max(b - p for b, p in zip(base, ev.peaks)))
        require(residual <= Q(1, 10**7), "invalid MCF reference")
        excess = sum((max(Q(0), p - b) for p, b in zip(ev.peaks, base)), Q(0))
    sat = tuple(Q(c, k) if k else Q(0) for c, k in zip(ev.costs, inst.limits))
    vec = ev.vector
    identity = (inst.n, inst.arcs, inst.demands, inst.K, tuple(tuple(sorted(row)) for row in inst.off),
                inst.limits, base)
    return {
        "panel_key": sha256(repr(identity).encode("utf-8")).hexdigest(), "replicate": receipt.replicate,
        "feasible": True, "timely": receipt.timely, "fallback": receipt.fallback,
        "eligible": (receipt.timely and not receipt.fallback and not any(ev.zero_now)
                     and receipt.peak_rss_bytes <= MAX_RSS_BYTES),
        "mcf_rounding_residual": residual,
        "lex_ticks": vec, "rank_ticks": {r: vec[r - 1] if r <= len(vec) else None
                                        for r in (1, 2, 5, 10, 14, 20, 37, 100)},
        "period_mlu": ev.peaks, "sum_excess_period_mlu": excess,
        "budget_used": ev.costs, "sum_dist": sum(ev.costs), "max_budget_sat": max(sat, default=Q(0)),
        "zero_vol_budget_sum": sum(ev.zero_now), "permanent_zero_sum": sum(ev.zero_always),
        "transient_zero_sum": sum(ev.zero_now) - sum(ev.zero_always),
        "peak_rss_bytes": receipt.peak_rss_bytes, "elapsed_ns": receipt.elapsed_ns,
        "cpu_ns": receipt.cpu_ns, "limit_s": receipt.limit_s, "threads": receipt.threads,
    }


def compare(left: tuple[int, ...], right: tuple[int, ...]) -> dict:
    """Strict 6dp comparison and practical tier at the first difference only."""
    require(len(left) == len(right), "unequal dimensions")
    for v in (left, right):
        require(all(type(x) is int and x >= 0 for x in v) and
                all(a >= b for a, b in zip(v, v[1:])), "expected descending nonnegative ticks")
    for r, (a, b) in enumerate(zip(left, right), 1):
        if a != b:
            high = max(a, b)
            tier = "A" if high >= 800000 else "B" if high >= 150000 and abs(b - a) >= 10000 else "C"
            return dict(result="WIN" if a < b else "LOSS", first_rank=r, left_tick=a, right_tick=b,
                        delta_ticks=b - a, tier=tier, rank1_backslide=left[0] > right[0])
    return dict(result="TIE", first_rank=0, delta_ticks=0, tier=None,
                left_tick=None, right_tick=None, rank1_backslide=False)


def paired(left: dict | None, right: dict | None) -> dict:
    """Failures stay in the denominator. A procedural win has no lex rank."""
    if left is not None and right is not None:
        require(left.get("instance") == right.get("instance"), "unequal instance ids")
        require((left["panel_key"], left["replicate"]) == (right["panel_key"], right["replicate"]),
                "unequal instances, references or replicates")
        require((left["limit_s"], left["threads"]) == (right["limit_s"], right["threads"]),
                "unequal budget arms")
    valid = tuple(x is not None and x["eligible"] for x in (left, right))
    if all(valid):
        result = compare(left["lex_ticks"], right["lex_ticks"])
        a, b = max(left["period_mlu"]), max(right["period_mlu"])
        result.update(avoided_overload=b > 1 >= a, created_overload=a > 1 >= b)
        return result
    return dict(result={(False, False): "BOTH_FAIL", (True, False): "OTHER_FAIL",
                        (False, True): "SELF_FAIL"}[valid], first_rank=None, tier=None)


def best_sl(results: dict) -> tuple[dict | None, tuple[str, ...]]:
    """Offline comparator only. Return the envelope and all failed labels."""
    labels = BASELINES[-3:]
    require(set(results) == set(labels), "include all three SL outcomes")
    valid = []
    failed = []
    anchor = None
    for name in labels:
        row = results[name]
        if row is not None:
            if anchor is not None:
                paired(row, anchor)  # checks instance, replicate, reference and budget
            anchor = row
        if row is not None and row["eligible"]:
            valid.append(row)
        else:
            failed.append(name)
    return min(valid, key=lambda r: r["lex_ticks"], default=None), tuple(failed)


def validate_panel(names, cohort: str) -> None:
    """Metadata-only completeness assertion for a single method/arm/replicate."""
    ids = tuple(names)
    require(cohort in COHORTS and len(set(ids)) == len(ids) and set(ids) == COHORTS[cohort],
            "unknown, missing or duplicate instance")


@dataclass(frozen=True)
class RunRecord:
    """One supervisor record per scheduled cell, including failures without a file."""

    instance: str
    method: str
    limit_s: int
    threads: int
    replicate: int
    termination: str
    total_ns: int
    cpu_ns: int
    peak_rss_bytes: int
    saved: Receipt | None = None

    def __post_init__(self):
        require(self.instance in ALL or self.instance in EXTERNAL_IDS, "unknown instance")
        require(type(self.method) is str and self.method.strip() == self.method and self.method
                and self.method != "BEST_SL", "method label")
        require(integer(self.limit_s) in BUDGETS_S and integer(self.threads) in THREADS
                and integer(self.replicate) in (0, 1, 2), "invalid arm")
        require(self.termination in {"RETURNED", "TIMEOUT", "NO_WITNESS", "CRASH", "OOM", "INVALID"},
                "exit class")
        integer(self.total_ns, 1)
        integer(self.cpu_ns)
        integer(self.peak_rss_bytes)
        if self.termination == "TIMEOUT":
            require(self.total_ns >= self.limit_s * 10**9, "early timeout")
        if self.saved is None:
            require(self.termination != "RETURNED", "missing witness receipt")
        else:
            r = self.saved
            require(self.termination != "NO_WITNESS", "inconsistent failure")
            require((self.limit_s, self.threads, self.replicate) == (r.limit_s, r.threads, r.replicate),
                    "witness arm mismatch")
            require(r.elapsed_ns <= self.total_ns and r.cpu_ns <= self.cpu_ns
                    and r.peak_rss_bytes <= self.peak_rss_bytes, "inconsistent total resources")

    def scored(self, inst: Instance, plan: Plan | None, reference) -> dict | None:
        """Independent scorer. The supervisor binds instance name to the mounted input."""
        if self.saved is None:
            require(plan is None, "unreceipted witness")
            return None
        require(plan is not None, "missing plan")
        result = metrics(inst, plan, self.saved, reference)
        result.update(instance=self.instance, method=self.method, termination=self.termination,
                      total_ns=self.total_ns, cpu_ns=self.cpu_ns, peak_rss_bytes=self.peak_rss_bytes)
        result["eligible"] &= (self.termination in {"RETURNED", "TIMEOUT"}
                               and self.peak_rss_bytes <= MAX_RSS_BYTES)
        return result


def validate_ledger(records, cohort: str, methods, *, external_count=None) -> None:
    """Check all arms, seeds, methods and ids by key. No solver calls or instance reads."""
    roster = tuple(methods)
    require(len(set(roster)) == len(roster) and set(BASELINES) <= set(roster)
            and "BEST_SL" not in roster, "incomplete method roster")
    if cohort == "External":
        require(10 <= integer(external_count) <= EXTERNAL_SIZE, "insufficient or extra external cases")
        ids = EXTERNAL_IDS[:external_count]
    else:
        require(cohort in COHORTS and external_count is None, "unknown group")
        ids = COHORTS[cohort]
    missing = set(product(ids, roster, BUDGETS_S, THREADS, range(3)))
    for record in records:
        require(isinstance(record, RunRecord), "untyped record")
        key = record.instance, record.method, record.limit_s, record.threads, record.replicate
        require(key in missing, "duplicate or unexpected record")
        missing.remove(key)
    require(not missing, "missing record, including possible failure")


EXTERNAL_LIMITS = (10, 10, 26, 26, 31, 41) * 2


@dataclass(frozen=True)
class Ticket:
    """Pre-announced maintenance of exactly identified directed links, UTC seconds."""
    source: str
    digest: str
    announced: int
    start: int
    end: int
    arcs: tuple[int, ...]


def maintenance_contract(n_arcs: int, tickets: tuple[Ticket, ...], edges: tuple[int, ...],
                         ordinal: int) -> tuple[tuple[frozenset[int], ...], tuple[int, ...]]:
    """Pure contract. Trusted 04A curator verifies provenance and mapping before use.

    edges holds the 13 ordered UTC boundaries of the twelve intervals. Split
    only at real changes, including the closing transition. Include tickets
    starting at that closing instant. No file access or sampling here.
    """
    require(integer(ordinal) < EXTERNAL_SIZE and len(edges) == 13, "external dimensions")
    integer(n_arcs, 1)
    require(all(integer(x) < integer(y) for x, y in zip(edges, edges[1:])), "UTC order")
    require(edges[1] == edges[0] + 1, "nominal period must be one second")
    require(bool(tickets) and len({r.source for r in tickets}) == len(tickets), "ticket ids")
    for r in tickets:
        require(r.source.startswith("https://") and re.fullmatch("[0-9a-f]{64}", r.digest),
                "missing provenance")
        require(integer(r.announced) < edges[0] < integer(r.start) < integer(r.end)
                and r.start <= edges[-1], "unavailable or out-of-window plan")
        require(r.arcs and len(set(r.arcs)) == len(r.arcs)
                and all(integer(a) < n_arcs for a in r.arcs), "bad link mapping")
    def active(x):
        return frozenset(a for r in tickets if r.start <= x < r.end for a in r.arcs)

    events = {s for r in tickets for s in (r.start, r.end) if edges[0] < s <= edges[-1]}
    changes = {s for s in events if active(s - 1) != active(s)}
    require(changes == set(edges[1:]), "incomplete or artificial change points")
    outages = tuple(active(x) for x in edges[:-1])
    require(not outages[0], "nominal outage")
    return outages, (EXTERNAL_LIMITS[ordinal],) * 11
