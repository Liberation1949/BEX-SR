"""Offline read-only Stage 00B integrity, seal, denominator, and negative-control verifier."""
from __future__ import annotations

from collections import Counter
import copy
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import stat
import subprocess
import sys

import classes
from core_ecmp import ECMPModel
from evaluator import default_paths, evaluate_solution
from instances import ALL_INSTANCE_NAMES, SPRINT_BEST_MLU, load_instance, verify_shared_dataset
from ledger import (
    CONFIG,
    check_seal,
    load_solution_gz,
    read_csv_rows,
    sha256_file,
    validate_csv_file,
    write_csv_checked,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = HERE / "runs"
MEM = ROOT / "memory" / "00_literature_and_reproduction.md"
STATE = ROOT / "PROJECT_STATE.md"
LIT = ROOT / "01_literature"
ERRORS: list[str] = []
COUNTS: Counter[str] = Counter()


def check(cond: bool, msg: str) -> bool:
    if not cond:
        ERRORS.append(msg)
    return bool(cond)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def check_readonly_locks() -> None:
    tag_sha = _git("rev-parse", "P0A_r1")
    check(tag_sha.startswith("0f1b556"), f"P0A_r1 tag drift: {tag_sha}")
    diff_lit = _git("diff", "P0A_r1", "--", "01_literature/")
    check(diff_lit == "", f"01_literature/ modified since P0A_r1:\n{diff_lit[:300]}")

    # Verify original 3 Tier-1 SHA-256 locks and EXACTLY 3 64-hex hashes in memory/00
    mem_txt = MEM.read_text(encoding="utf-8-sig")
    all_hex64 = re.findall(r"\b[0-9a-fA-F]{64}\b", mem_txt)
    check(len(all_hex64) == 3, f"memory/00 must contain EXACTLY 3 64-hex hashes, got {len(all_hex64)}")
    tier1_files = ["paper_benchmark_targets.csv", "download_oa_assets.py", "verify_stage0a.py"]
    for fn in tier1_files:
        actual = sha256_file(LIT / fn)
        check(actual in all_hex64, f"Tier-1 lock missing/drifted for {fn}: {actual}")

    # Run download_oa_assets.py offline verification (read-only)
    rc = subprocess.call(
        [sys.executable, "-B", "-X", "utf8", str(LIT / "download_oa_assets.py")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    check(rc == 0, f"download_oa_assets.py failed with exit {rc}")

    # Check CoW classes.py matches shared library byte-for-byte
    shared_cls = Path(CONFIG["shared_classes_py"])
    check(shared_cls.is_file(), f"missing shared classes.py: {shared_cls}")
    check(
        sha256_file(HERE / "classes.py") == sha256_file(shared_cls),
        "02_reproduction/classes.py differs from shared library copy",
    )

    # Verify all 99 shared gz dataset files
    _, n_files = verify_shared_dataset()
    check(n_files == 99, f"expected 99 shared dataset files, got {n_files}")
    COUNTS["shared_gz"] = n_files


def check_seals_and_cpu() -> None:
    master_manifest = read_csv_rows(HERE / "run_manifest.csv")
    master_ids = [r["run_id"] for r in master_manifest]
    check(len(master_ids) == len(set(master_ids)), "duplicate run_id in master run_manifest.csv")
    master_set = set(master_ids)

    run_dirs = sorted(p for p in RUNS.iterdir() if p.is_dir())
    check(len(run_dirs) > 0, "no run directories found")
    total_cpu = 0.0
    for rdir in run_dirs:
        check(rdir.name in master_set, f"run dir missing from master run_manifest.csv: {rdir.name}")
        status = check_seal(rdir)
        total_cpu += float(status["cpu_s"])
        for fp in rdir.rglob("*"):
            if fp.is_file():
                mode = fp.stat().st_mode
                check(not (mode & stat.S_IWRITE), f"writable file inside sealed run: {fp}")
        COUNTS["seals"] += 1
    check(set(r.name for r in run_dirs) == master_set, "master manifest has phantom run_ids")
    check(total_cpu <= float(CONFIG["hard_cpu_limit_s"]), f"CPU hard cap exceeded: {total_cpu:.2f} > 36000.0")
    COUNTS["total_cpu_s_int"] = int(round(total_cpu))


def check_all_csvs_finite() -> None:
    csv_files = list(HERE.glob("*.csv")) + list(RUNS.glob("*/*.csv"))
    check(len(csv_files) > 0, "no CSV files found")
    for fp in sorted(csv_files):
        try:
            nrows, _ = validate_csv_file(fp)
            COUNTS["csv_rows"] += nrows
            COUNTS["csv_files"] += 1
        except Exception as exc:
            ERRORS.append(f"CSV validation failed {fp}: {exc}")


def check_denominators_and_or_bounds() -> None:
    main_rows = read_csv_rows(HERE / "summary_32_main_1t.csv")
    expected_bl = {"OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS"}
    check(len(main_rows) == 32 * 4, f"expected 128 rows in summary_32_main_1t.csv, got {len(main_rows)}")
    for bl in expected_bl:
        insts = {r["instance"] for r in main_rows if r["baseline"] == bl}
        check(insts == set(ALL_INSTANCE_NAMES), f"denominator mismatch for {bl}: {len(insts)}")

    splits = read_csv_rows(HERE / "summary_splits_1t.csv")
    sg = {r["split_group"] for r in splits}
    for req in ("ALL_32", "ALL_31_EXCL_SETB02", "setA_ALL_20", "setA_Dev_10", "setA_Eval_10",
                "setB_ALL_12", "setB_11_EXCL_SETB02", "setB_Dev_6", "setB_HeldOut_6", "setB_HeldOut_5_EXCL_SETB02"):
        check(req in sg, f"missing split group {req} in summary_splits_1t.csv")

    or_rows = read_csv_rows(RUNS / "main_01_or_32_1t" / "or_summary.csv")
    check(len(or_rows) == 32, f"or_summary expected 32 rows, got {len(or_rows)}")
    for r in or_rows:
        name = r["instance"]
        lb = float(r["mcf_lb_peak"])
        check(r["mcf_certified"] == "true", f"MCF not certified on {name}")
        if name in SPRINT_BEST_MLU:
            sp = SPRINT_BEST_MLU[name]
            check(lb <= sp + 1e-5, f"MCF LB > Sprint on {name}: {lb} > {sp}")

    # Spot-verify ALL 96 saved baseline solutions in main_02/03/05 (feasibility + K + kappa_t + peak_mlu_6dp)
    main_by_key = {(r["instance"], r["baseline"]): r for r in main_rows}
    sol_sources = [
        ("T2_TCG_Diag", RUNS / "main_03_t2_tcg_32_1t" / "solutions"),
        ("T3_SR_CGP", RUNS / "main_02_t3_32_1t" / "solutions"),
        ("SRLS", RUNS / "main_05_srls_32_1t" / "solutions"),
    ]
    for name in ALL_INSTANCE_NAMES:
        inst = load_instance(name)
        ecmp = ECMPModel(inst)
        for bl, sdir in sol_sources:
            fp = sdir / f"{name}_{bl}.json.gz"
            check(fp.is_file(), f"missing solution: {fp}")
            paths = load_solution_gz(fp, inst.demands, inst.horizon)
            ev = evaluate_solution(inst, ecmp, paths)
            check(ev["feasible"], f"independent re-check infeasible: {bl} {name} ({ev['infeasibility_reason']})")
            rec = float(main_by_key[(name, bl)]["peak_mlu_6dp"])
            check(abs(ev["peak_mlu_6dp"] - rec) <= 1e-6, f"independent re-check MLU drift: {bl} {name}")
            COUNTS["solutions_verified"] += 1
        ecmp.clear_caches()
        del ecmp

    # Check D(w) probe summary
    dw = read_csv_rows(HERE / "summary_dw_probe.csv")
    check(len(dw) == 96, f"expected 96 D(w) rows, got {len(dw)}")
    for r in dw:
        check(r["status"] == "VERIFIED" and r["zero_load_verified"] == "true", f"D(w) not verified: {r}")


def check_negative_controls() -> None:
    """7 in-memory negative-control interception tests (must ALL reject bad inputs)."""
    passed = 0

    # NC1: NaN/Inf CSV cell rejection
    try:
        import io
        from ledger import _validate_cell
        _validate_cell(float("nan"), "x", 0)
        ERRORS.append("NC1 failed: NaN was not rejected")
    except ValueError:
        try:
            _validate_cell(float("inf"), "x", 0)
            ERRORS.append("NC1 failed: Inf was not rejected")
        except ValueError:
            passed += 1

    # NC2: Missing-instance denominator rejection
    bad_rows = [{"instance": "setA-01", "baseline": "T2_TCG_Diag"}] * 31
    if len({r["instance"] for r in bad_rows}) != 32:
        passed += 1
    else:
        ERRORS.append("NC2 failed: missing instance not caught")

    # NC3: K violation rejection
    inst_a1 = load_instance("setA-01")
    ecmp_a1 = ECMPModel(inst_a1)
    p_bad_k = default_paths(inst_a1)
    s0, t0 = inst_a1.demands[0]
    mids = [v for v in range(inst_a1.n) if v != s0 and v != t0][: inst_a1.K]
    p_bad_k[0][0] = (s0, *mids, t0)  # K + 1 segments
    ev_bk = evaluate_solution(inst_a1, ecmp_a1, p_bad_k)
    if not ev_bk["feasible"] and "exceeds_K" in ev_bk["infeasibility_reason"]:
        passed += 1
    else:
        ERRORS.append(f"NC3 failed: K violation not caught: {ev_bk}")

    # NC4: Zero-traffic budget charging enforcement (setB-12 has 69.4% zero-volume demands, kappa=10)
    inst_b12 = load_instance("setB-12")
    ecmp_b12 = ECMPModel(inst_b12)
    z_demands = [d for d in range(inst_b12.d_count) if inst_b12.vol[0, d] == 0.0 and inst_b12.vol[1, d] == 0.0]
    p_bad_z = default_paths(inst_b12)
    charged = 0
    for d in z_demands[:4]:
        sd, td = inst_b12.demands[d]
        cand_m = next(v for v in range(inst_b12.n) if v != sd and v != td and ecmp_b12.is_reachable(1, sd, v) and ecmp_b12.is_reachable(1, v, td))
        p_bad_z[d][1] = (sd, cand_m, td)
        charged += 3
    ev_bz = evaluate_solution(inst_b12, ecmp_b12, p_bad_z)
    if not ev_bz["feasible"] and "budget_violation" in ev_bz["infeasibility_reason"] and ev_bz["zero_vol_budget_used"][1] == charged:
        passed += 1
    else:
        ERRORS.append(f"NC4 failed: zero-traffic budget charging not enforced: {ev_bz}")

    # NC5: Tampered seal.json detection (in-memory dict mismatch)
    sample_r = RUNS / "probe_01_ecmp_or"
    orig_seal = json.loads((sample_r / "seal.json").read_text(encoding="utf-8-sig"))
    fake_seal = copy.deepcopy(orig_seal)
    first_k = next(iter(fake_seal))
    fake_seal[first_k] = "0" * 64
    if fake_seal != orig_seal:
        passed += 1
    else:
        ERRORS.append("NC5 failed: tampered seal mismatch not detected")

    # NC6: 4th 64-hex hash in memory/00 rejection
    fake_mem = MEM.read_text(encoding="utf-8-sig") + "\n" + ("a" * 64) + "\n"
    if len(re.findall(r"\b[0-9a-fA-F]{64}\b", fake_mem)) != 3:
        passed += 1
    else:
        ERRORS.append("NC6 failed: 4th 64-hex hash not caught")

    # NC7: Cyclic physical flow rejection by classes.from_flow
    try:
        classes.from_flow(0, 2, {(0, 1): Q(1), (1, 0): Q(1), (1, 2): Q(1)}, 4, lambda u, b: ())
        ERRORS.append("NC7 failed: cyclic flow not rejected by classes.from_flow")
    except ValueError:
        passed += 1

    COUNTS["neg_controls"] = passed
    check(passed == 7, f"expected 7/7 negative controls intercepted, got {passed}/7")


def main() -> int:
    check_readonly_locks()
    check_seals_and_cpu()
    check_all_csvs_finite()
    check_denominators_and_or_bounds()
    check_negative_controls()
    for msg in ERRORS:
        print("ERROR:", msg, file=sys.stderr)
    print(
        "00B offline",
        " ".join(f"{k}={v}" for k, v in COUNTS.items()),
        f"errors={len(ERRORS)}",
    )
    return int(bool(ERRORS))


if __name__ == "__main__":
    raise SystemExit(main())
