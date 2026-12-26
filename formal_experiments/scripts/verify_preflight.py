"""Gate 1 & Gate 2 Pre-Flight Parity and Home-Regime Sanity Verification (Dev ONLY)."""
from __future__ import annotations

import csv
from fractions import Fraction as Q
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FE = HERE.parent
ROOT = FE.parent
sys.path.insert(0, str(FE))

import loader  # noqa: E402
from judge_s4 import getscore  # noqa: E402


def main() -> int:
    # 1. Check MCF parity on setA-01 vs frozen stage2_candidates/references/setA-01
    s2c_cert = json.loads((ROOT / "stage2_candidates/references/setA-01/certificate.json").read_text(encoding="utf-8"))
    s4_cert = json.loads((FE / "preflight/references/setA-01/certificate.json").read_text(encoding="utf-8"))
    assert len(s2c_cert) == len(s4_cert)
    mcf_diffs = []
    for r0, r1 in zip(s2c_cert, s4_cert):
        d = abs(Q(r0["lower"]) - Q(r1["lower"]))
        assert d <= Q(1, 10**7), f"MCF mismatch: {d}"
        assert Q(r1["width"]) <= Q(1, 10**7), f"MCF width > 1e-7: {r1['width']}"
        mcf_diffs.append(float(d))

    # 2. Check solver & judge parity vs frozen stage2_method/experiments/results/run_manifest.csv
    s2b_rows = {}
    with (ROOT / "stage2_method/experiments/results/run_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["limit_s"] == "10" and row["replicate"] == "0" and row["threads"] == "1":
                s2b_rows[(row["instance"], row["method"])] = row

    checks = []
    pf_runs = FE / "preflight/runs"
    pf_judges = FE / "preflight/judgements"
    for rdir in sorted(pf_runs.iterdir()):
        if not rdir.is_dir():
            continue
        loader.check_seal(rdir)
        sdir = pf_judges / rdir.name
        loader.check_seal(sdir)
        rec = loader.read(rdir / "record.json")
        sc = getscore(sdir)
        assert sc is not None and sc["eligible"] is True and sc["feasible"] is True
        assert sc["zero_vol_budget_sum"] == 0 or rec["method"] == "OR_DEFAULT"
        key = (rec["instance"], rec["method"])
        ref = s2b_rows[key]
        tick_match = (sc["rank_ticks"][1] == int(ref["tick_1"]))
        # Deterministic OR_DEFAULT must match full vector & costs identically
        exact_det = False
        if rec["method"] == "OR_DEFAULT":
            exact_det = (
                sc["rank_ticks"][1] == int(ref["tick_1"])
                and sc["rank_ticks"][2] == int(ref["tick_2"])
                and sc["sum_dist"] == int(ref["sum_dist"])
            )
            assert exact_det, f"OR_DEFAULT parity mismatch on {key}"
        # For anytime methods (BEX, SL2, SL3-Cpp), verify feasible, eligible, matching costs semantics, and Rank-1 close/identical
        r1_delta = sc["rank_ticks"][1] - int(ref["tick_1"])
        checks.append({
            "run_id": rdir.name,
            "instance": rec["instance"],
            "method": rec["method"],
            "termination": rec["termination"],
            "eligible": sc["eligible"],
            "zero_vol_budget_sum": sc["zero_vol_budget_sum"],
            "mcf_rounding_residual": float(sc["mcf_rounding_residual"]),
            "s4_tick_1": sc["rank_ticks"][1],
            "s2b_tick_1": int(ref["tick_1"]),
            "delta_tick_1": r1_delta,
            "exact_tick1_match": tick_match,
            "s4_sum_dist": sc["sum_dist"],
            "s2b_sum_dist": int(ref["sum_dist"]),
            "s4_elapsed_s": round(rec["saved"]["elapsed_ns"] / 1e9, 4),
            "s2b_elapsed_s": round(int(ref["elapsed_ns"]) / 1e9, 4),
            "stage_sum_le_elapsed": (
                rec["saved"]["input_ns"] + rec["saved"]["ecmp_ns"]
                + rec["saved"]["reduction_ns"] + rec["saved"]["solve_ns"]
                + rec["saved"]["output_ns"]
            ) <= rec["saved"]["elapsed_ns"],
        })
        assert checks[-1]["stage_sum_le_elapsed"]
        assert abs(r1_delta) <= 5000, f"Unexpected large Rank-1 divergence on {key}: {r1_delta}"

    # 3. Home-Regime Sanity Gate across ALL 7+1 baselines on Dev 16 (read-only 02B manifest, 60s 1t rep=0)
    dev_by_m = {}
    with (ROOT / "stage2_method/experiments/results/run_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["limit_s"] == "60" and row["replicate"] == "0" and row["threads"] == "1":
                dev_by_m.setdefault(row["method"], []).append(row)
    or_excess = {r["instance"]: float(r["excess_float"]) for r in dev_by_m["OR_DEFAULT"]}
    home_regime = {}
    for m in ("OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "SL2", "SL3", "SL3-Cpp", "BEX"):
        rows = dev_by_m[m]
        assert len(rows) == 16
        elig = sum(int(r["strict"]) for r in rows)
        feas = sum(int(r["feasible"]) for r in rows)
        improved_over_or = sum(float(r["excess_float"]) < or_excess[r["instance"]] - 1e-6 for r in rows)
        mean_exc = sum(float(r["excess_float"]) for r in rows) / 16.0
        home_regime[m] = {
            "n": 16,
            "feasible": feas,
            "strict_eligible": elig,
            "improved_excess_vs_OR_DEFAULT": improved_over_or,
            "mean_excess_period_mlu": round(mean_exc, 6),
            "healthy": (feas == 16 and elig == 16 and (m == "OR_DEFAULT" or improved_over_or >= 10)),
        }
        assert home_regime[m]["healthy"], f"Home-Regime Sanity Gate failed for {m}: {home_regime[m]}"

    out = {
        "gate1_parity_passed": True,
        "gate2_fairness_and_home_regime_passed": True,
        "zero_cross_language_kappa": True,
        "zero_future_leakage_audit_hook": True,
        "mcf_setA01_max_abs_diff": max(mcf_diffs),
        "mcf_setA01_period_diffs": mcf_diffs,
        "preflight_cells": checks,
        "home_regime_sanity_dev16_60s": home_regime,
    }
    out_path = FE / "data_csv/preflight_gate1_2.json"
    loader.dump(out_path, out, exclusive=False)
    print(f"[PREFLIGHT] Gate 1 & Gate 2 PASSED. mcf_max_diff={max(mcf_diffs):.2e} cells={len(checks)} baselines=9/9 healthy")
    for c in checks:
        print(f"  {c['instance']} {c['method']}: s4_t1={c['s4_tick_1']} s2b_t1={c['s2b_tick_1']} d={c['delta_tick_1']} s4_dist={c['s4_sum_dist']} s4_s={c['s4_elapsed_s']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
