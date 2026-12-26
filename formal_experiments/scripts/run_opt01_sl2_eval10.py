"""OPT-01 (V1.1 Amended, exploratory post-blind): Isolated SL2 timing re-check on Eval 10 cap-hitting instances.

Runs ONLY 8 cold-start cells: {setA-10, setA-16} x {10s, 60s} x {rep=1, rep=2}, SL2, 1t core [6], monitor [16].
Strictly isolated under formal_experiments/sl2_eval_timing/{runs,judgements}/ and compute_opt01.csv.
NEVER writes to V1.0 runs/, judgements/, compute_stage4.csv, batch2_sl2_timing.csv, or any upstream file.
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import time

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
FE = HERE.parent
if str(FE) not in sys.path:
    sys.path.insert(0, str(FE))

import loader  # noqa: E402
import eval_protocol as ep  # noqa: E402
from supervise_s4 import run_cell, slug, NS  # noqa: E402
from judge_s4 import score_cell, getscore  # noqa: E402
from mcf_references import load_ref_lower  # noqa: E402

OPT_ROOT = FE / "sl2_eval_timing"
OPT_RUNS = OPT_ROOT / "runs"
OPT_JUDGES = OPT_ROOT / "judgements"
OPT_COMPUTE = OPT_ROOT / "compute_opt01.csv"
OUT_CSV = loader.DATA_CSV / "opt01_sl2_eval_timing.csv"

INSTANCES = ("setA-10", "setA-16")
ARMS = (10, 60)
STAGE = "opt01_sl2_eval"


def append_opt_compute(phase: str, cells: int, cpu_s: float, wall_s: float, peak_rss_bytes: int, status: str, notes: str) -> None:
    OPT_ROOT.mkdir(parents=True, exist_ok=True)
    header = [
        "utc", "batch", "phase", "script", "cells", "cpu_s", "wall_s",
        "peak_rss_bytes", "peak_rss_MiB", "exit_code", "status", "notes",
    ]
    exists = OPT_COMPUTE.exists()
    with OPT_COMPUTE.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        w.writerow([
            loader.utc(), STAGE, phase, "formal_experiments/scripts/run_opt01_sl2_eval10.py",
            cells, f"{cpu_s:.6f}", f"{wall_s:.6f}", int(peak_rss_bytes),
            f"{peak_rss_bytes / (1024 * 1024):.3f}", 0, status, notes,
        ])


def majority_vote(outcomes: list[str]) -> str:
    w = sum(x == "WIN" for x in outcomes)
    l = sum(x == "LOSS" for x in outcomes)
    sf = sum(x == "SELF_FAIL" for x in outcomes)
    of = sum(x == "OTHER_FAIL" for x in outcomes)
    bf = sum(x == "BOTH_FAIL" for x in outcomes)
    if sf + of + bf > 0:
        if sf > len(outcomes) // 2:
            return "SELF_FAIL"
        if of > len(outcomes) // 2:
            return "OTHER_FAIL"
        if bf > len(outcomes) // 2:
            return "BOTH_FAIL"
        if sf > 0:
            return "SELF_FAIL"
        if w > l:
            return "WIN"
        if l > w:
            return "LOSS"
        if of > 0:
            return "OTHER_FAIL"
        return "BOTH_FAIL"
    if w > l:
        return "WIN"
    if l > w:
        return "LOSS"
    return "TIE"


def main() -> int:
    assert __debug__ and sys.flags.dont_write_bytecode and sys.flags.utf8_mode
    OPT_RUNS.mkdir(parents=True, exist_ok=True)
    OPT_JUDGES.mkdir(parents=True, exist_ok=True)

    keys = [
        (n, "SL2", arm, 1, rep)
        for rep in (1, 2)
        for arm in ARMS
        for n in INSTANCES
    ]
    env = loader.build_environment(1)

    # Phase 1: Execute 8 cold-start cells (worker core [6], monitor core [16])
    psutil.Process().cpu_affinity([16])
    t0_w = time.perf_counter()
    batch_cpu = 0.0
    batch_peak = 0
    executed = 0
    print(f"[opt01] planned={len(keys)} isolated_root={OPT_ROOT.as_posix()}", flush=True)
    for idx, key in enumerate(keys, 1):
        folder = OPT_RUNS / slug(STAGE, key)
        if folder.exists():
            loader.check_seal(folder)
            print(f"[opt01] {idx}/{len(keys)} cached sealed {folder.name}", flush=True)
            continue
        s = run_cell(
            folder, STAGE, key, env,
            allow_reserved=True,
            infinite_budget=False,
        )
        cost = (s["cpu_ns"] + s["supervisor_cpu_ns"]) / NS
        batch_cpu += cost
        batch_peak = max(batch_peak, s["peak_rss_bytes"])
        executed += 1
        print(
            f"[opt01] {idx}/{len(keys)} {folder.name} term={s['termination']} "
            f"wall={s['wall_ns']/NS:.3f}s cpu={cost:.3f}s peak_MiB={s['peak_rss_bytes']/(1024*1024):.1f}",
            flush=True,
        )
    run_wall = time.perf_counter() - t0_w
    if executed > 0:
        append_opt_compute("run", executed, batch_cpu, run_wall, batch_peak, "OK", "V1.1_amended_opt01,threads=1,cores=[6],monitor=[16]")

    # Phase 2: Independent exact judging (zero cross-version cache rebinding)
    psutil.Process().cpu_affinity([6])
    tj_w = time.perf_counter()
    tj_c = time.process_time()
    judged = 0
    judge_peak = 0
    for n in INSTANCES:
        z, digest, _ = loader.load_instance(n, allow_reserved=True, infinite_budget=False)
        base_ref = load_ref_lower(n, loader.REFS)
        cache: dict[tuple[str, bool], Path] = {}
        for arm in ARMS:
            for rep in (1, 2):
                p = OPT_RUNS / slug(STAGE, (n, "SL2", arm, 1, rep))
                sdir = OPT_JUDGES / p.name
                if sdir.exists():
                    loader.check_seal(sdir)
                    st = loader.read(sdir / "status.json")
                    if st["identical_to"] is None:
                        cache[(loader.sha(p / "solution.json"), False)] = p
                    continue
                meta = score_cell(p, z, base_ref, digest, cache, OPT_JUDGES, loader.REFS, False)
                judge_peak = max(judge_peak, meta["peak_rss_bytes"])
                judged += 1
                print(f"[opt01 judge] {p.name} cpu={meta['cpu_ns']/NS:.2f}s identical_to={meta['identical_to']}", flush=True)
    j_cpu = time.process_time() - tj_c
    j_wall = time.perf_counter() - tj_w
    if judged > 0:
        append_opt_compute("judge", judged, j_cpu, j_wall, judge_peak, "OK", "V1.1_amended_opt01,independent_score_root")

    # Phase 3: Join read-only V1.0 rep=0 SL2 + BEX rep=0,1,2 and export opt01_sl2_eval_timing.csv
    b2_rows = list(csv.DictReader((loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline="")))
    v10_map = {
        (r["instance"], r["method"], int(r["limit_s"]), int(r["replicate"])): r
        for r in b2_rows
        if r["instance"] in INSTANCES and r["method"] in ("SL2", "BEX")
    }

    out_rows = []
    print("\n=== OPT-01 (V1.1 Amended) SUMMARY ===", flush=True)
    for n in INSTANCES:
        for arm in ARMS:
            rep_data = []
            for rep in (0, 1, 2):
                if rep == 0:
                    r0 = v10_map[(n, "SL2", arm, 0)]
                    rid = r0["run_id"]
                    rdir = loader.RUNS / rid
                    sdir = loader.JUDGEMENTS / rid
                    prov = "V1.0_frozen_rep0"
                else:
                    rid = slug(STAGE, (n, "SL2", arm, 1, rep))
                    rdir = OPT_RUNS / rid
                    sdir = OPT_JUDGES / rid
                    prov = "V1.1_amended_opt01"
                loader.check_seal(rdir)
                loader.check_seal(sdir)
                sc = getscore(sdir)
                assert sc is not None, f"Missing score for {rid}"
                sol_sha = loader.sha(rdir / "solution.json")
                ticks_sha = loader.sha(rdir / "ticks.bin")
                bex_sc_r = getscore(loader.JUDGEMENTS / v10_map[(n, "BEX", arm, rep)]["run_id"])
                bex_sc_0 = getscore(loader.JUDGEMENTS / v10_map[(n, "BEX", arm, 0)]["run_id"])
                res_same_rep = ep.paired(bex_sc_r, sc)["result"]
                res_bex0 = ep.paired(bex_sc_0, dict(sc, replicate=0))["result"]
                rep_data.append({
                    "prov": prov, "rid": rid, "rep": rep, "sc": sc,
                    "sol_sha": sol_sha, "ticks_sha": ticks_sha,
                    "res_same_rep": res_same_rep, "res_bex0": res_bex0,
                })

            walls = [d["sc"]["total_ns"] / NS for d in rep_data]
            cv = float(np.std(walls, ddof=1) / np.mean(walls) * 100.0)
            maj_same = majority_vote([d["res_same_rep"] for d in rep_data])
            maj_bex0 = majority_vote([d["res_bex0"] for d in rep_data])
            rep0_outcome = rep_data[0]["res_same_rep"]
            sol0_sha = rep_data[0]["sol_sha"]
            ticks0_sha = rep_data[0]["ticks_sha"]
            flips = (maj_same != rep0_outcome) or (maj_bex0 != rep0_outcome)
            id_sol_all = all(d["sol_sha"] == sol0_sha for d in rep_data)
            id_ticks_all = all(d["ticks_sha"] == ticks0_sha for d in rep_data)
            print(
                f"  {n} {arm:2d}s: walls={[round(w, 3) for w in walls]} CV={cv:.3f}% "
                f"sol_id={id_sol_all} ticks_id={id_ticks_all} "
                f"bex_vs_sl2_rep={[d['res_same_rep'] for d in rep_data]} maj={maj_same} "
                f"bex0_vs_sl2={[d['res_bex0'] for d in rep_data]} flip={flips}",
                flush=True,
            )
            for d in rep_data:
                sc = d["sc"]
                out_rows.append({
                    "provenance_version": d["prov"],
                    "run_id": d["rid"],
                    "instance": n,
                    "method": "SL2",
                    "limit_s": arm,
                    "replicate": d["rep"],
                    "termination": sc["termination"],
                    "eligible": int(bool(sc["eligible"])),
                    "total_ns": int(sc["total_ns"]),
                    "wall_s": round(sc["total_ns"] / NS, 6),
                    "cpu_s": round(sc["cpu_ns"] / NS, 6),
                    "peak_rss_MiB": round(sc["peak_rss_bytes"] / (1024 * 1024), 3),
                    "tick_1": int(sc["rank_ticks"][1]),
                    "sum_excess_period_mlu": round(float(sc["sum_excess_period_mlu"]), 6),
                    "sum_dist": int(sc["sum_dist"]),
                    "solution_sha256": d["sol_sha"],
                    "ticks_sha256": d["ticks_sha"],
                    "same_solution_as_rep0": int(d["sol_sha"] == sol0_sha),
                    "same_ticks_as_rep0": int(d["ticks_sha"] == ticks0_sha),
                    "wall_cv_pct_3rep": round(cv, 3),
                    "bex_rep_vs_sl2_rep": d["res_same_rep"],
                    "bex_rep0_vs_sl2_rep": d["res_bex0"],
                    "bex_maj3_vs_sl2_3rep": maj_same,
                    "bex_rep0_maj3_vs_sl2_3rep": maj_bex0,
                    "flips_vs_v10_rep0": int(flips),
                })

    fields = list(out_rows[0].keys())
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    print(f"[opt01] wrote {OUT_CSV.relative_to(FE).as_posix()} ({len(out_rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
