"""Stage 4 Batch 3: Confirmatory 2x2 causal placebo suites.

1. EXP-S4-B3-PLACEBO-R16: Blind Reserved 16 (10s 1t, reserve=1) across 6 modes:
   BEX_ORIG(s0), BEX_1ST(s0), RAND_CONTRIB_ON_BLOCKED(s0..2),
   PURE_NONBLOCK_ARC(s0..2), PURE_RAND_PARTNER_SAME_T(s0..2), BEX_NO_FLOOR_HEUR(s0).
   Total = 16 * 12 = 192 cells.
2. EXP-S4-B3-CORRIDOR36: Non-dumbbell vertex-disjoint multi-corridor synthetic suite
   (C in {6,10,16} x 4 regimes x 3 seeds = 36 instances, T=4, K=4, 1s, reserve=1).
   Enforces zero structural overlap (ov == 0%) and zero fallback (fb == 0) in pre-check!
   Total = 36 * 11 = 396 cells.

Uses isolated compiled binary formal_experiments/variants/placebo_v4/placebo_bex (WSL2 g++).
Zero modifications to stage2_method/ or stage3_audit/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from fractions import Fraction as Q
from itertools import pairwise
import json
import os
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
FE = HERE.parent
ROOT = FE.parent
for p in (str(FE), str(ROOT / "stage2_method" / "implementation"), str(ROOT / "01_problem_and_protocol")):
    if p not in sys.path:
        sys.path.insert(0, p)

import model_spec as ms  # noqa: E402
import eval_protocol as ep  # noqa: E402
import core_impl as ci  # noqa: E402
import loader  # noqa: E402
from mcf_references import load_ref_lower  # noqa: E402

WSL_EXE = r"C:\Program Files\WSL\wsl.exe"
VAR_DIR = FE / "variants" / "placebo_v4"
PROBE_SRC = VAR_DIR / "placebo_bex.cpp"
PROBE_BIN = VAR_DIR / "placebo_bex"
TMP_DIR = VAR_DIR / "_tmp_packets"
OUT_R16 = loader.DATA_CSV / "batch3_placebo_reserved16.csv"
OUT_CORR = loader.DATA_CSV / "batch3_placebo_corridor36.csv"
OUT_PARITY = loader.DATA_CSV / "batch3_placebo_parity.json"

MODES_R16 = [
    ("BEX_ORIG", (0,)),
    ("BEX_1ST", (0,)),
    ("RAND_CONTRIB_ON_BLOCKED", (0, 1, 2)),
    ("PURE_NONBLOCK_ARC", (0, 1, 2)),
    ("PURE_RAND_PARTNER_SAME_T", (0, 1, 2)),
    ("BEX_NO_FLOOR_HEUR", (0,)),
]
MODES_CORR = [
    ("BEX_ORIG", (0,)),
    ("BEX_1ST", (0,)),
    ("RAND_CONTRIB_ON_BLOCKED", (0, 1, 2)),
    ("PURE_NONBLOCK_ARC", (0, 1, 2)),
    ("PURE_RAND_PARTNER_SAME_T", (0, 1, 2)),
]


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def compile_variant() -> dict:
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    src_orig = ROOT / "stage3_audit" / "probes" / "placebo_bex.cpp"
    if not PROBE_SRC.exists():
        shutil.copyfile(src_orig, PROBE_SRC)
    native_inc = win_to_wsl(ROOT / "stage2_method" / "implementation" / "native")
    cmd_str = (
        f"g++ -std=c++20 -O3 -DNDEBUG -fno-rtti "
        f"-I'{native_inc}' '{win_to_wsl(PROBE_SRC)}' -o '{win_to_wsl(PROBE_BIN)}'"
    )
    t0 = time.perf_counter()
    res = subprocess.run([WSL_EXE, "-d", "Ubuntu-24.04", "--", "bash", "-lc", cmd_str], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"g++ build failed: {res.stderr}")
    gxx_ver = subprocess.check_output(
        [WSL_EXE, "-d", "Ubuntu-24.04", "--", "g++", "--version"], text=True, stderr=subprocess.DEVNULL
    ).splitlines()[0]
    build_wall = time.perf_counter() - t0
    manifest = {
        "variant_id": "placebo_v4",
        "purpose": "Confirmatory 2x2 causal placebo + BEX_NO_FLOOR_HEUR on blind Reserved 16 and corridor36",
        "copied_from": "stage3_audit/probes/placebo_bex.cpp",
        "source_sha256": loader.sha(PROBE_SRC),
        "orig_source_sha256": loader.sha(src_orig),
        "binary_sha256": loader.sha(PROBE_BIN),
        "binary_bytes": PROBE_BIN.stat().st_size,
        "compiler": gxx_ver,
        "build_command": cmd_str,
        "build_wall_s": round(build_wall, 3),
        "include_headers": "read-only stage2_method/implementation/native/",
        "utc": loader.utc(),
    }
    loader.dump(VAR_DIR / "manifest.json", manifest, exclusive=False)
    print(f"[placebo_v4] compiled in {build_wall:.2f}s src={manifest['source_sha256'][:12]} bin={manifest['binary_sha256'][:12]}", flush=True)
    return manifest


def make_toy() -> ms.Instance:
    arcs = (
        ms.Arc(0, 4, Q(1), Q(5)), ms.Arc(0, 1, Q(2), Q(10)), ms.Arc(1, 4, Q(1), Q(10)),
        ms.Arc(0, 2, Q(2), Q(10)), ms.Arc(2, 4, Q(2), Q(10)), ms.Arc(1, 3, Q(2), Q(10)),
        ms.Arc(3, 4, Q(2), Q(10)),
    )
    demands = (
        ms.Demand(0, 4, (Q(4), Q(5))), ms.Demand(1, 4, (Q(7), Q(2))),
        ms.Demand(3, 4, (Q(0), Q(9))), ms.Demand(2, 4, (Q(8), Q(0))),
    )
    return ms.Instance(5, arcs, demands, 2, (frozenset(), frozenset()), (3,))


def make_corridor_instance(n_corridors: int, regime: str, seed: int) -> ms.Instance:
    """Vertex-disjoint multi-corridor graph: guarantees 0% overlap in PURE_NONBLOCK_ARC.

    Each corridor c has 6 private nodes (s1, t1, s2, t2, m1, m2) and zero edges to c' != c:
      - Direct bottlenecks: L_c = (s1, t1) [w=1, cap=100], R_c = (s2, t2) [w=1, cap=100].
      - Asymmetric cross-links (zero ECMP ties):
          s1->s2 (w=2, cap=800), t2->t1 (w=3, cap=800),
          s2->s1 (w=2, cap=800), t1->t2 (w=4, cap=800).
        Shortest s1->t2 is uniquely s1->s2->t2 (w=3 < 5); s2->t1 is s2->s1->t1 (w=3 < 4).
      - Emergency outage detours: (s1,m1),(m1,t1),(s2,m2),(m2,t2) [w=4, cap=4]
        so even a single 8-unit partner move onto a detour (>= 8/4 = 2.00 > 1.85) cannot escape.
      - Demands per corridor:
          Heavy side (L in shared / even t, R in odd t): 2 demands (90+off, 80), sum=170+off (load 1.70..1.85).
          Partner side (R in shared / even t, L in odd t): 8 demands (60, 8, 8, 8, 8, 8, 8, 8), sum=116 (load 1.16).
        Any single move from heavy->partner pushes partner >= 1.96 > 1.85 (strictly blocked),
        and detour >= 2.67 (strictly blocked), so BEX_1ST is stuck at initial load.
        Atomic paired swap (90+off -> partner, 60 -> heavy) yields heavy=1.40, partner=(146+off)/100
        (both_stuck=1, Rank-1 improvement). Because 8 > fanout=4 and picking 8 fails
        (partner=(198+off)/100 > 1.85), Factor B (-x vs RC) is strongly separated!
    """
    rng = Random(1000 * n_corridors + 17 * seed + sum(map(ord, regime)))
    periods = 4
    arcs: list[ms.Arc] = []
    demands: list[ms.Demand] = []
    outage_arcs: list[tuple[int, int]] = []  # (period, arc_id)

    cap_main = Q(100)
    cap_det = Q(4)
    cap_fat = Q(800)

    for c in range(n_corridors):
        base = 6 * c
        s1, t1, s2, t2, m1, m2 = base, base + 1, base + 2, base + 3, base + 4, base + 5
        l_id = len(arcs)
        arcs.append(ms.Arc(s1, t1, 1, cap_main))
        r_id = len(arcs)
        arcs.append(ms.Arc(s2, t2, 1, cap_main))
        arcs.append(ms.Arc(s1, s2, 2, cap_fat))
        arcs.append(ms.Arc(t2, t1, 3, cap_fat))
        arcs.append(ms.Arc(s2, s1, 2, cap_fat))
        arcs.append(ms.Arc(t1, t2, 4, cap_fat))
        arcs.append(ms.Arc(s1, m1, 4, cap_det))
        arcs.append(ms.Arc(m1, t1, 4, cap_det))
        arcs.append(ms.Arc(s2, m2, 4, cap_det))
        arcs.append(ms.Arc(m2, t2, 4, cap_det))

        # Slight seed-dependent offset keeping heavy load in [1.70, 1.85]
        off = (c + rng.randint(0, 1)) % 16
        # Heavy side demands (2 demands: big, small)
        h0_vol = 90 + off
        h1_vol = 80
        # Partner side demands (8 demands: 60 + seven 8s; sum = 116)
        p_vols = [60] + [8] * 7

        if regime == "shared":
            demands.append(ms.Demand(s1, t1, (Q(h0_vol),) * periods))
            demands.append(ms.Demand(s1, t1, (Q(h1_vol),) * periods))
            for pv in p_vols:
                demands.append(ms.Demand(s2, t2, (Q(pv),) * periods))
        else:
            # Heavy on L at t=0,2; heavy on R at t=1,3
            l_vols = [
                [h0_vol if t % 2 == 0 else p_vols[0] for t in range(periods)],
                [h1_vol if t % 2 == 0 else p_vols[1] for t in range(periods)],
            ]
            r_vols = [
                [p_vols[0] if t % 2 == 0 else h0_vol for t in range(periods)],
                [p_vols[1] if t % 2 == 0 else h1_vol for t in range(periods)],
            ]
            for j in range(2, len(p_vols)):
                # Occasional zero-traffic period on one tiny partner demand (sum stays 108; 108+80=188 > 185)
                l_row = [0 if (t % 2 == 0) else (0 if (c % 5 == 0 and c > 0 and j == 7 and t == 1) else p_vols[j]) for t in range(periods)]
                r_row = [0 if (t % 2 == 1) else (0 if (c % 5 == 0 and c > 0 and j == 7 and t == 2) else p_vols[j]) for t in range(periods)]
                l_vols.append(l_row)
                r_vols.append(r_row)
            for row in l_vols:
                demands.append(ms.Demand(s1, t1, tuple(Q(v) for v in row)))
            for row in r_vols:
                demands.append(ms.Demand(s2, t2, tuple(Q(v) for v in row)))
            if regime == "outage" and c % 3 == 0:
                outage_arcs.append((1, l_id))
                outage_arcs.append((2, r_id))

    off_sets = [set() for _ in range(periods)]
    for t, e in outage_arcs:
        off_sets[t].add(e)
    budgets = {
        "shared": (0, 0, 0),
        "tight": (0, 6, 0),
        "outage": (6 * n_corridors, 6 * n_corridors, 6 * n_corridors),
        "ample": (8 * len(demands),) * 3,
    }
    return ms.Instance(6 * n_corridors, tuple(arcs), tuple(demands), periods, tuple(frozenset(s) for s in off_sets), budgets[regime])


def decode_sparse(inst: ms.Instance, sparse: list[dict]) -> ms.Plan:
    table = [[(d.src, d.dst) for _ in range(inst.T)] for d in inst.demands]
    for item in sparse:
        d = inst.demands[item["d"]]
        table[item["d"]][item["t"]] = (d.src, *item["w"], d.dst)
    return tuple(tuple(row) for row in table)


class CachedEvaluator:
    def __init__(self, inst: ms.Instance):
        self.inst = inst
        self.periods = [ms.Period(inst, t) for t in range(inst.T)]
        self.split_cache: list[dict[tuple[int, int], dict[int, Q]]] = [{} for _ in range(inst.T)]

    def _split(self, t: int, u: int, v: int) -> dict[int, Q]:
        key = (u, v)
        cache = self.split_cache[t]
        if key not in cache:
            cache[key] = self.periods[t].split(u, v)
        return cache[key]

    def evaluate(self, plan: ms.Plan) -> ms.Evaluation:
        inst = self.inst
        costs = [0] * (inst.T - 1)
        now, always = costs.copy(), costs.copy()
        for d, row in zip(inst.demands, plan, strict=True):
            permanent = not any(d.volume)
            for j, (before, after) in enumerate(pairwise(row)):
                delta = ms.edits(before, after)
                costs[j] += delta
                if not d.volume[j + 1]:
                    now[j] += delta
                if permanent:
                    always[j] += delta
        for j, (c, k) in enumerate(zip(costs, inst.limits, strict=True)):
            ms.require(k is None or c <= k, f"budget exceeded at t={j + 1}")
        all_loads = []
        for t in range(inst.T):
            per = self.periods[t]
            traffic: dict[tuple[int, int], Q] = defaultdict(Q)
            for d, row in zip(inst.demands, plan, strict=True):
                p = row[t]
                ms.trail(p, d, inst)
                vol = d.volume[t]
                for u, v in pairwise(p):
                    ms.require(per.distances(v)[u] is not None, f"unreachable {u}->{v} at {t}")
                    if vol:
                        traffic[u, v] += vol
            flow = [Q(0)] * len(inst.arcs)
            for (u, v), volume in traffic.items():
                for e, frac in self._split(t, u, v).items():
                    flow[e] += volume * frac
            ms.require(all(flow[e] == 0 for e in inst.off[t]), "flow on failed arc")
            all_loads.append(tuple(f / a.capacity for f, a in zip(flow, inst.arcs, strict=True)))
        return ms.Evaluation(tuple(all_loads), tuple(costs), tuple(now), tuple(always))

    def score_sparse(self, sparse: list[dict], ref_lower: tuple[Q, ...] | None = None, verify_raw: bool = False) -> dict:
        plan = decode_sparse(self.inst, sparse)
        ev = self.evaluate(plan)
        if verify_raw:
            raw_ev = ms.evaluate(self.inst, plan)
            assert ev == raw_ev, "CachedEvaluator mismatch vs frozen model_spec.evaluate"
        excess = None
        if ref_lower is not None:
            excess = float(sum((max(Q(0), p - b) for p, b in zip(ev.peaks, ref_lower)), Q(0)))
        return {
            "vector": ev.vector,
            "peak_tick": ev.vector[0],
            "sum_period_mlu": float(sum(ev.peaks)),
            "sum_excess_period_mlu": excess,
            "edits": sum(ev.costs),
            "zero_now": sum(ev.zero_now),
            "zero_always": sum(ev.zero_always),
        }


def first_diff(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[str, int, int]:
    for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
        if x != y:
            return ("WIN" if x < y else "LOSS", i, y - x)
    return ("TIE", 0, 0)


def run_wsl_probe(pkt_path: Path, mode: str, budget_ns: int, seed: int, use_reserve: int, out_path: Path) -> dict:
    if out_path.exists():
        out_path.unlink()
    cmd = [
        WSL_EXE, "-d", "Ubuntu-24.04", "--",
        win_to_wsl(PROBE_BIN),
        "--packet", win_to_wsl(pkt_path),
        "--mode", mode,
        "--budget_ns", str(budget_ns),
        "--seed", str(seed),
        "--use_reserve", str(use_reserve),
        "--out", win_to_wsl(out_path),
    ]
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode
    if rc != 0 or not out_path.exists():
        raise RuntimeError(f"placebo_bex failed rc={rc} mode={mode} seed={seed} pkt={pkt_path.name}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def write_packet(inst: ms.Instance, path: Path) -> None:
    _, pkt = ci.pack(inst)
    path.write_bytes(pkt.tobytes())


def parity_gate(cfg: dict) -> tuple[dict, float, int]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("Toy-BC-XB", make_toy(), 5_000_000_000),
        ("setA-01", ep.load_dev("setA-01"), 10_000_000_000),
    ]
    results = []
    wsl_cpu = 0.0
    max_rss = 0
    for name, inst, bns in cases:
        ce = CachedEvaluator(inst)
        pkt = TMP_DIR / f"par_{name}.bin"
        write_packet(inst, pkt)
        eng = ci.Engine(inst)
        eng.certify()
        win_stats, _ = eng.solve("BEX", bns, cfg, seed=0, same=False, cert=True, coupled=True, audit=False, guard=True)
        win_sc = ce.score_sparse(eng.sparse(), verify_raw=True)
        ref0 = run_wsl_probe(pkt, "BEX_EXACT_REF", bns, 0, 0, TMP_DIR / f"par_{name}_r0.json")
        orig0 = run_wsl_probe(pkt, "BEX_ORIG", bns, 0, 0, TMP_DIR / f"par_{name}_o0.json")
        ref1 = run_wsl_probe(pkt, "BEX_EXACT_REF", bns, 0, 1, TMP_DIR / f"par_{name}_r1.json")
        orig1 = run_wsl_probe(pkt, "BEX_ORIG", bns, 0, 1, TMP_DIR / f"par_{name}_o1.json")
        r0_sc = ce.score_sparse(ref0["sparse"])
        o0_sc = ce.score_sparse(orig0["sparse"])
        r1_sc = ce.score_sparse(ref1["sparse"])
        o1_sc = ce.score_sparse(orig1["sparse"])
        for d in (ref0, orig0, ref1, orig1):
            wsl_cpu += float(d["cpu_s"])
            max_rss = max(max_rss, int(d["peak_rss_bytes"]))
        ok_w0 = (win_sc["vector"] == o0_sc["vector"])
        ok_r0 = (r0_sc["vector"] == o0_sc["vector"] and ref0["sparse"] == orig0["sparse"])
        ok_r1 = (r1_sc["vector"] == o1_sc["vector"] and ref1["sparse"] == orig1["sparse"])
        rec = dict(case=name, win_eq_orig0=ok_w0, ref0_eq_orig0=ok_r0, ref1_eq_orig1=ok_r1,
                   win_peak=win_sc["peak_tick"], orig0_peak=o0_sc["peak_tick"], orig1_peak=o1_sc["peak_tick"])
        results.append(rec)
        print(f"[PARITY-V4] {name}: {rec}", flush=True)
        assert ok_w0 and ok_r0 and ok_r1, f"Parity failed: {rec}"
    for fp in TMP_DIR.glob("par_*"):
        fp.unlink()
    out = {"passed": True, "cases": results, "wsl_cpu_s": round(wsl_cpu, 4)}
    loader.dump(OUT_PARITY, out, exclusive=False)
    return out, wsl_cpu, max_rss


def run_suite_instance(
    name: str,
    inst: ms.Instance,
    modes_spec: list[tuple[str, tuple[int, ...]]],
    budget_ns: int,
    extra_meta: dict,
    ref_lower: tuple[Q, ...] | None,
    wsl_cpu_ref: list[float],
    max_rss_ref: list[int],
    verify_raw_first: bool = False,
) -> list[dict]:
    ce = CachedEvaluator(inst)
    pkt = TMP_DIR / f"{name}.bin"
    write_packet(inst, pkt)
    res_map: dict[tuple[str, int], dict] = {}
    sc_map: dict[tuple[str, int], dict] = {}
    for mode, seeds in modes_spec:
        for sd in seeds:
            out_p = TMP_DIR / f"{name}_{mode}_s{sd}.json"
            data = run_wsl_probe(pkt, mode, budget_ns, sd, 1, out_p)
            sc = ce.score_sparse(
                data["sparse"],
                ref_lower=ref_lower,
                verify_raw=(verify_raw_first and mode == "BEX_ORIG" and sd == 0),
            )
            assert sc["zero_now"] == 0, f"Z=0 violated in {name} {mode} s{sd}"
            assert data["ext"]["nonblock_hot_picks"] == 0, f"nonblock_hot_picks != 0 in {name} {mode} s{sd}"
            res_map[(mode, sd)] = data
            sc_map[(mode, sd)] = sc
            wsl_cpu_ref[0] += float(data["cpu_s"])
            max_rss_ref[0] = max(max_rss_ref[0], int(data["peak_rss_bytes"]))

    orig_vec = sc_map[("BEX_ORIG", 0)]["vector"]
    b1_vec = sc_map[("BEX_1ST", 0)]["vector"]
    rows = []
    for mode, seeds in modes_spec:
        for sd in seeds:
            d = res_map[(mode, sd)]
            sc = sc_map[(mode, sd)]
            st = d["stats"]
            es = d["ext"]
            rc_vec = sc_map[("RAND_CONTRIB_ON_BLOCKED", sd)]["vector"]
            vo = first_diff(orig_vec, sc["vector"])
            v1 = first_diff(sc["vector"], b1_vec)
            vr = first_diff(rc_vec, sc["vector"])
            row = {
                "instance": name,
                **extra_meta,
                "mode": mode,
                "probe_seed": sd,
                "peak_tick": sc["peak_tick"],
                "sum_period_mlu": round(sc["sum_period_mlu"], 8),
                "sum_excess_period_mlu": "" if sc["sum_excess_period_mlu"] is None else round(sc["sum_excess_period_mlu"], 8),
                "edits": sc["edits"],
                "zero_now": sc["zero_now"],
                "orig_vs_mode": vo[0],
                "orig_vs_mode_rank": vo[1],
                "orig_vs_mode_dtick": vo[2],
                "mode_vs_1st": v1[0],
                "mode_vs_1st_rank": v1[1],
                "mode_vs_1st_dtick": v1[2],
                "rand_contrib_vs_mode": vr[0],
                "rand_contrib_vs_mode_rank": vr[1],
                "rand_contrib_vs_mode_dtick": vr[2],
                "accepted": st["accepted"],
                "joint": st["joint"],
                "both_stuck": st["both_stuck"],
                "independent_second": es["independent_second"],
                "blocked": st["blocked"],
                "second_searches": st["second_searches"],
                "paired": st["paired"],
                "filtered": st["filtered"],
                "pins": d["pins"],
                "bs_per_second_search": round(st["both_stuck"] / st["second_searches"], 6) if st["second_searches"] else 0.0,
                "ss_per_blocked": round(st["second_searches"] / st["blocked"], 6) if st["blocked"] else 0.0,
                "nonblock_hot_picks": es["nonblock_hot_picks"],
                "nonblock_partner_on_blocked": es["nonblock_partner_on_blocked"],
                "rand_same_t_fallback": es["rand_same_t_fallback"],
                "rand_same_t_zero_peak": es["rand_same_t_zero_peak"],
                "extend_floor_skips": es["extend_floor_skips"],
                "focus_floor_skips": es["focus_floor_skips"],
                "wall_s": round(d["wall_ns"] * 1e-9, 5),
                "cpu_s": d["cpu_s"],
                "peak_rss_bytes": d["peak_rss_bytes"],
            }
            rows.append(row)
    for fp in TMP_DIR.glob(f"{name}*"):
        fp.unlink()
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["compile_parity", "corridor_probe", "corridor36", "reserved16", "cleanup"])
    args = ap.parse_args()

    cfg = json.loads((ROOT / "stage2_method" / "implementation" / "config.json").read_text(encoding="utf-8"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t0_w = time.perf_counter()
    t0_c = time.process_time()
    wsl_cpu = [0.0]
    max_rss = [0]

    if args.suite == "compile_parity":
        compile_variant()
        _, wcpu, rss = parity_gate(cfg)
        loader.record_compute("EXP-S4-B3-PARITY", "parity", "formal_experiments/scripts/run_batch3_placebo.py",
                              12, wcpu + (time.process_time() - t0_c), time.perf_counter() - t0_w, rss, 0, "OK", "placebo_v4 parity")
        return 0

    if args.suite == "corridor_probe":
        inst = make_corridor_instance(6, "shared", 0)
        rows = run_suite_instance("corr_probe", inst, MODES_CORR, 1_000_000_000,
                                  {"n_corridors": 6, "regime": "shared", "seed_inst": 0}, None, wsl_cpu, max_rss, verify_raw_first=True)
        for r in rows:
            print(f"  {r['mode']:26s} s{r['probe_seed']} pk={r['peak_tick']} vs1={r['mode_vs_1st']:4s} ovO={r['orig_vs_mode']:4s} "
                  f"bs={r['both_stuck']} jnt={r['joint']} ss={r['second_searches']} nb_ov={r['nonblock_partner_on_blocked']} rp_fb={r['rand_same_t_fallback']}")
        return 0

    if args.suite == "corridor36":
        all_rows = []
        specs = [(c, reg, sd) for c in (6, 10, 16) for reg in ("shared", "tight", "outage", "ample") for sd in (0, 1, 2)]
        for i, (c, reg, sd) in enumerate(specs, 1):
            cname = f"corr_c{c}_{reg}_s{sd}"
            inst = make_corridor_instance(c, reg, sd)
            all_rows.extend(run_suite_instance(cname, inst, MODES_CORR, 1_000_000_000,
                                               {"n_corridors": c, "regime": reg, "seed_inst": sd}, None, wsl_cpu, max_rss, verify_raw_first=(i == 1)))
            if i % 12 == 0:
                print(f"[corridor36] {i}/36 wsl_cpu={wsl_cpu[0]:.1f}s py_cpu={time.process_time()-t0_c:.1f}s", flush=True)
        write_csv(OUT_CORR, all_rows)
        tot_nb_ov = sum(r["nonblock_partner_on_blocked"] for r in all_rows if r["mode"] == "PURE_NONBLOCK_ARC")
        tot_rp_fb = sum(r["rand_same_t_fallback"] for r in all_rows if r["mode"] == "PURE_RAND_PARTNER_SAME_T")
        tot_nb_ss = sum(r["second_searches"] for r in all_rows if r["mode"] == "PURE_NONBLOCK_ARC")
        loader.record_compute("EXP-S4-B3-CORRIDOR36", "probe", "formal_experiments/scripts/run_batch3_placebo.py",
                              len(all_rows), wsl_cpu[0] + (time.process_time() - t0_c), time.perf_counter() - t0_w,
                              max_rss[0], 0, "OK", f"nb_ov={tot_nb_ov}/{tot_nb_ss},rp_fb={tot_rp_fb}")
        print(f"[corridor36] DONE rows={len(all_rows)} nb_ov={tot_nb_ov}/{tot_nb_ss} rp_fb={tot_rp_fb} cpu={wsl_cpu[0]+time.process_time()-t0_c:.1f}s", flush=True)
        return 0

    if args.suite == "reserved16":
        all_rows = []
        for i, name in enumerate(loader.RESERVED_IDS, 1):
            inst, _, _ = loader.load_instance(name, allow_reserved=True)
            ref_lo = load_ref_lower(name)
            all_rows.extend(run_suite_instance(name, inst, MODES_R16, 10_000_000_000,
                                               {"split": "Eval" if name.startswith("setA") else "HeldOut"},
                                               ref_lo, wsl_cpu, max_rss, verify_raw_first=(i <= 2)))
            print(f"[placebo_r16] {i}/16 {name} wsl_cpu={wsl_cpu[0]:.1f}s py_cpu={time.process_time()-t0_c:.1f}s", flush=True)
        write_csv(OUT_R16, all_rows)
        loader.record_compute("EXP-S4-B3-PLACEBO-R16", "probe", "formal_experiments/scripts/run_batch3_placebo.py",
                              len(all_rows), wsl_cpu[0] + (time.process_time() - t0_c), time.perf_counter() - t0_w,
                              max_rss[0], 0, "OK", "16 reserved x 12 modes/seeds, 10s reserve=1")
        print(f"[placebo_r16] DONE rows={len(all_rows)} cpu={wsl_cpu[0]+time.process_time()-t0_c:.1f}s", flush=True)
        return 0

    if args.suite == "cleanup":
        if PROBE_BIN.exists():
            PROBE_BIN.unlink()
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR)
        print("[placebo_v4] cleaned compiled binary and temp dir")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
