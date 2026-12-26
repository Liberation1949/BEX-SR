"""Read-only Orange ROADEF/EURO 2026 instance loader (Tier R2 shared-library mount)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal
from functools import reduce
import gzip
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np

from ledger import CONFIG, require, sha256_file

PUBLIC_DIR = Path(CONFIG["shared_public_dir"])
INSTANCES_DIR = PUBLIC_DIR / "instances"
INVENTORY_CSV = Path(CONFIG["shared_inventory_csv"])

SET_A_NAMES = [f"setA-{i:02d}" for i in range(1, 21)]
SET_B_NAMES = [f"setB-{i:02d}" for i in range(1, 13)]
ALL_INSTANCE_NAMES = SET_A_NAMES + SET_B_NAMES

SET_B_DEV = {"setB-01", "setB-03", "setB-05", "setB-07", "setB-09", "setB-11"}
SET_B_HELDOUT = {"setB-02", "setB-04", "setB-06", "setB-08", "setB-10", "setB-12"}

# Official Sprint best MLU (53 teams, commit 8362c373f3db), copied from 01_literature/venue_exemplars.md.
SPRINT_BEST_MLU: dict[str, float] = {
    "setA-01": 0.929383,
    "setA-02": 0.903074,
    "setA-03": 0.943543,
    "setA-04": 0.581237,
    "setA-05": 0.204985,
    "setA-06": 0.098591,
    "setA-07": 0.907989,
    "setA-08": 0.318903,
    "setA-09": 0.849650,
    "setA-10": 0.071739,
    "setA-11": 0.785788,
    "setA-12": 0.879872,
    "setA-13": 0.041025,
    "setA-14": 0.517621,
    "setA-15": 0.898695,
    "setA-16": 0.044262,
    "setA-17": 0.424192,
    "setA-18": 0.999998,
    "setA-19": 0.046838,
    "setA-20": 0.991312,
}


def get_split_role(name: str) -> str:
    if name.startswith("setA-"):
        idx = int(name.split("-")[1])
        return "Dev" if idx % 2 == 1 else "Eval"
    if name in SET_B_DEV:
        return "Dev"
    if name in SET_B_HELDOUT:
        return "HeldOut"
    raise ValueError(f"Unknown instance name: {name}")


def verify_shared_dataset() -> tuple[str, int]:
    """Verify all 99 .gz files in shared or_source_01/public match inventory.csv gz_sha256."""
    require(INVENTORY_CSV.is_file(), f"missing inventory.csv: {INVENTORY_CSV}")
    rows = []
    with INVENTORY_CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 99, f"expected 99 inventory rows, got {len(rows)}")
    hasher = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["path"]):
        rel = row["path"] + ".gz"
        fp = PUBLIC_DIR / rel
        require(fp.is_file(), f"missing shared gz file: {fp}")
        actual = sha256_file(fp)
        expected = row["gz_sha256"].lower()
        require(actual == expected, f"gz_sha256 mismatch for {rel}: {actual} != {expected}")
        hasher.update(f"{rel}:{actual}\n".encode("utf-8"))
    return hasher.hexdigest(), len(rows)


def _decimal_integers(values: list[Decimal | int]) -> tuple[list[int], int]:
    decs = [Decimal(str(x)) for x in values]
    max_exp = max((max(0, -d.as_tuple().exponent) for d in decs), default=0)
    scale = 10 ** max_exp
    ints = [int((d * scale).to_integral_exact()) for d in decs]
    return ints, scale


@dataclass(slots=True)
class Instance:
    name: str
    group: str
    split_role: str
    exposed_in_archive: bool
    n: int
    m: int
    d_count: int
    horizon: int
    K: int
    ends: list[tuple[int, int]]
    ends_np: np.ndarray          # (A, 2) int32
    w_int: list[int]             # positive scaled integer metrics (gcd=1)
    cap_int: list[int]
    cap_scale: int
    cap: np.ndarray              # (A,) float64
    demands: list[tuple[int, int]]
    demands_np: np.ndarray       # (D, 2) int32
    vol_int: list[list[int]]     # [t][d]
    vol_scale: int
    vol: np.ndarray              # (T, D) float64
    outages: list[set[int]]      # length T
    live_arcs: list[list[int]]   # length T
    budgets: list[int]           # length T; budgets[0] = -1 (unlimited)
    zero_dt_count: int
    zero_dt_frac: float
    all_zero_demands: int
    sprint_best_mlu: float | None

    @property
    def total_budget(self) -> int:
        return sum(b for b in self.budgets[1:] if b >= 0)


def _read_gz_json_decimal(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()), parse_float=Decimal)


def build_instance_from_dicts(name: str, net: dict, tm: dict, sc: dict, group: str = "Toy", split_role: str = "UnitTest") -> Instance:
    n = len(net["nodes"])
    h = int(tm["num_time_slots"])
    links = sorted(net["links"], key=lambda a: int(a["id"]))
    m = len(links)
    ends = [(int(a["from"]), int(a["to"])) for a in links]
    require(bool(net["directed"]) and len(set(ends)) == m, f"{name}: parallel or undirected arcs")
    require({int(x["id"]) for x in net["nodes"]} == set(range(n)), f"{name}: node IDs")
    require([int(a["id"]) for a in links] == list(range(m)), f"{name}: link IDs")

    w_raw, _ = _decimal_integers([a["metric"] for a in links])
    g = reduce(gcd, w_raw) if w_raw else 1
    w_int = [v // g for v in w_raw]
    require(all(v > 0 for v in w_int), f"{name}: non-positive metric")

    cap_int, cap_scale = _decimal_integers([a["capacity"] for a in links])
    require(all(v > 0 for v in cap_int), f"{name}: non-positive capacity")
    cap = np.array([c / cap_scale for c in cap_int], dtype=np.float64)

    demands = [(int(d["s"]), int(d["t"])) for d in tm["demands"]]
    d_count = len(demands)
    require(all(0 <= s < n and 0 <= t < n and s != t for s, t in demands + ends), f"{name}: bad endpoints")
    require(all(len(d["v"]) == h for d in tm["demands"]), f"{name}: demand horizon mismatch")

    flat_v = [v for d in tm["demands"] for v in d["v"]]
    flat_int, vol_scale = _decimal_integers(flat_v)
    require(min(flat_int, default=0) >= 0, f"{name}: negative demand")
    vol_int = [flat_int[t::h] for t in range(h)]
    vol = np.array([[v / vol_scale for v in row] for row in vol_int], dtype=np.float64)

    outages: list[set[int]] = [set() for _ in range(h)]
    for it in sc.get("interventions", []):
        t = int(it["t"])
        require(1 <= t < h, f"{name}: invalid intervention t={t}")
        for a in it["links"]:
            ai = int(a)
            require(0 <= ai < m, f"{name}: invalid arc id {ai}")
            outages[t].add(ai)
    live_arcs = [[a for a in range(m) if a not in outages[t]] for t in range(h)]

    K = int(sc["max_segments"])
    budgets = [-1] * h
    for b in sc.get("budget", []):
        t = int(b["t"])
        require(1 <= t < h, f"{name}: invalid budget t={t}")
        budgets[t] = int(b["value"])
    require(all(budgets[t] >= 0 for t in range(1, h)), f"{name}: missing budget for some t>=1")

    zero_dt = int(np.sum(vol == 0.0))
    tot_dt = max(1, d_count * h)
    all_zero_d = int(np.sum(np.all(vol == 0.0, axis=0)))

    return Instance(
        name=name,
        group=group,
        split_role=split_role,
        exposed_in_archive=(name == "setB-02"),
        n=n,
        m=m,
        d_count=d_count,
        horizon=h,
        K=K,
        ends=ends,
        ends_np=np.array(ends, dtype=np.int32),
        w_int=w_int,
        cap_int=cap_int,
        cap_scale=cap_scale,
        cap=cap,
        demands=demands,
        demands_np=np.array(demands, dtype=np.int32),
        vol_int=vol_int,
        vol_scale=vol_scale,
        vol=vol,
        outages=outages,
        live_arcs=live_arcs,
        budgets=budgets,
        zero_dt_count=zero_dt,
        zero_dt_frac=zero_dt / tot_dt,
        all_zero_demands=all_zero_d,
        sprint_best_mlu=SPRINT_BEST_MLU.get(name),
    )


def load_instance(name: str) -> Instance:
    grp = name[:4]
    require(grp in {"setA", "setB"}, f"unexpected instance group: {name}")
    net = _read_gz_json_decimal(INSTANCES_DIR / grp / f"{name}-net.json.gz")
    tm = _read_gz_json_decimal(INSTANCES_DIR / grp / f"{name}-tm.json.gz")
    sc = _read_gz_json_decimal(INSTANCES_DIR / grp / f"{name}-scenario.json.gz")
    return build_instance_from_dicts(name, net, tm, sc, group=grp, split_role=get_split_role(name))
