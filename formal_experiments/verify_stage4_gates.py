"""Automated Gate 1-6 Anti-Fraud Verification Script for Paper 12 Stage 4.

Supports:
  --phase 04a : verifies data, locks, provenance, independent stats recomputation,
                zero-silent-omission, cache-key sanity, and circuit breaker status.
  --phase 04b : additionally verifies all exported PDF/PNG figures, DPI >= 300,
                PDF glyph floor >= 5 pt, collision audit (0 FAILs), and traceability.

NEVER hardcodes upstream Tier-2 .md hashes, NEVER calls ARCHIVED scripts,
and NEVER modifies any upstream file or Stage 4 data!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import stats as sp_stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import loader  # noqa: E402
import eval_protocol as ep  # noqa: E402
from judge_s4 import getscore  # noqa: E402

NF_SCRIPTS = Path(__file__).resolve().parent

EXPECTED_TAGS = (
    "P0A_r1", "P0B_r1", "P0C_r1", "P0S_r1", "P0S_r2",
    "P1_r1", "P2A_r1", "P2B_r1", "P3_r1", "P4_r1",
)
EXPECTED_TAG_COMMITS = {
    "P3_r1": "3d92216d",
    "P4_r1": "f0328eed",
}


def git_out(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def scan_finite(obj, path_str: str, errors: list[str]) -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            errors.append(f"Non-finite float at {path_str}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            scan_finite(v, f"{path_str}.{k}", errors)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            scan_finite(v, f"{path_str}[{i}]", errors)


def scan_csv_finite(csv_path: Path, errors: list[str]) -> None:
    bad_tokens = {"nan", "inf", "-inf", "+inf", "infinity", "-infinity"}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for idx, row in enumerate(r, 2):
            for k, v in row.items():
                if v is not None and v.strip().lower() in bad_tokens:
                    errors.append(f"{csv_path.name}:{idx}:{k}={v}")


def gate1_parity(errors: list[str]) -> str:
    pf = loader.DATA_CSV / "preflight_gate1_2.json"
    if not pf.is_file():
        errors.append("Gate 1: missing preflight_gate1_2.json")
        return "FAIL"
    data = loader.read(pf)
    if not data.get("gate1_parity_passed"):
        errors.append("Gate 1: gate1_parity_passed is False")
    if data.get("mcf_setA01_max_abs_diff", 1.0) > 1e-7:
        errors.append(f"Gate 1: MCF parity diff > 1e-7: {data.get('mcf_setA01_max_abs_diff')}")
    # Spot-check 2 sealed Reserved 16 BEX witnesses against detail.json & frozen ticks
    b2_csv = loader.DATA_CSV / "batch2_runs_reserved16.csv"
    if not b2_csv.is_file():
        errors.append("Gate 1: missing batch2_runs_reserved16.csv")
        return "FAIL"
    rows = list(csv.DictReader(b2_csv.open("r", encoding="utf-8", newline="")))
    if len(rows) != 704:
        errors.append(f"Gate 1: expected 704 rows in batch2_runs_reserved16.csv, got {len(rows)}")
    for nm in ("setA-02", "setB-04"):
        match = [r for r in rows if r["instance"] == nm and r["method"] == "BEX" and r["limit_s"] == "10" and r["replicate"] == "0"]
        if len(match) != 1:
            errors.append(f"Gate 1: missing BEX spot-check cell {nm}")
            continue
        r = match[0]
        rdir = loader.RUNS / r["run_id"]
        sdir = loader.JUDGEMENTS / r["run_id"]
        loader.check_seal(rdir)
        loader.check_seal(sdir)
        sc = getscore(sdir)
        if sc is None or not sc["feasible"] or sc["mcf_rounding_residual"] != 0:
            errors.append(f"Gate 1: invalid spot-check score on {r['run_id']}")
    return "PASS" if not any(e.startswith("Gate 1") for e in errors) else "FAIL"


def gate2_fairness(errors: list[str]) -> str:
    pf = loader.read(loader.DATA_CSV / "preflight_gate1_2.json")
    for key in ("gate2_fairness_and_home_regime_passed", "zero_cross_language_kappa", "zero_future_leakage_audit_hook"):
        if not pf.get(key):
            errors.append(f"Gate 2: {key} is False")
    hr = pf.get("home_regime_sanity_dev16_60s", {})
    if len(hr) < 9 or not all(v.get("healthy") for v in hr.values()):
        errors.append("Gate 2: Home-Regime Sanity Gate incomplete or failed")
    # Verify timing accounting across batch2_runs_reserved16.csv
    b2_rows = list(csv.DictReader((loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline="")))
    for r in b2_rows:
        if r["receipt"] == "1":
            stages = sum(int(r[c]) for c in ("input_ns", "ecmp_ns", "reduction_ns", "solve_ns", "output_ns"))
            if stages > int(r["elapsed_ns"]):
                errors.append(f"Gate 2: stage sum > elapsed_ns in {r['run_id']}")
    # Verify 8t kept strictly separate from 1t main CSV
    if any(int(r["threads"]) != 1 for r in b2_rows):
        errors.append("Gate 2: non-1t rows leaked into batch2_runs_reserved16.csv")
    return "PASS" if not any(e.startswith("Gate 2") for e in errors) else "FAIL"


def gate3_integrity(errors: list[str]) -> str:
    # Check immutable tags
    tags = set(git_out("tag", "-l").splitlines())
    for t in EXPECTED_TAGS:
        if t not in tags:
            errors.append(f"Gate 3: missing immutable tag {t}")
    for t, prefix in EXPECTED_TAG_COMMITS.items():
        actual = git_out("rev-parse", f"{t}^{{commit}}")
        if not actual.startswith(prefix):
            errors.append(f"Gate 3: tag {t} points to {actual}, expected {prefix}")
    # Check read-only upstream directories & memory 00..02 (memory diffed against sign-off commit 3b29a3b6)
    diff_checks = [
        ("3b29a3b6", "01_literature/"),
        ("3b29a3b6", "02_reproduction/"),
        ("3b29a3b6", "03_problem_mining/"),
        ("3b29a3b6", "04_spike/"),
        ("P1_r1", "01_problem_and_protocol/"),
        ("P2A_r1", "stage2_candidates/"),
        ("P2B_r1", "stage2_method/"),
        ("P3_r1", "stage3_audit/"),
        ("3b29a3b6", "memory/00_literature_and_reproduction.md"),
        ("3b29a3b6", "memory/01_problem_and_protocol.md"),
        ("3b29a3b6", "memory/02_method_and_falsification.md"),
    ]
    for tag, path_s in diff_checks:
        d = git_out("diff", tag, "--", path_s)
        if d:
            errors.append(f"Gate 3: upstream lock violated: git diff {tag} -- {path_s} is non-empty")
    # Check engine.dll and P1 Tier-1 locks
    try:
        loader.verify_upstream_locks()
    except Exception as exc:
        errors.append(f"Gate 3: verify_upstream_locks failed: {exc}")
    # Check Reserved input hashes file
    rh = loader.DATA_CSV / "reserved_input_hashes.json"
    if not rh.is_file() or len(loader.read(rh)) != 16:
        errors.append("Gate 3: reserved_input_hashes.json missing or != 16 entries")
    # Check variant manifests
    for vid in ("baselines_8t", "placebo_v4"):
        mp = HERE / "variants" / vid / "manifest.json"
        if not mp.is_file():
            errors.append(f"Gate 3: missing variant manifest {mp}")
    # Check 9-category provenance columns on batch2_runs_reserved16.csv
    req_cols = {
        "git", "seal_sha256", "env_sha256", "source_digest", "reference_seal",
        "os_platform", "hardware", "replicate", "command", "start_utc", "end_utc", "termination", "exit_code",
    }
    with (loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline="") as f:
        hdr = set(next(csv.reader(f)))
    missing = req_cols - hdr
    if missing:
        errors.append(f"Gate 3: missing provenance columns: {sorted(missing)}")
    # Verify no __pycache__ or .pyc anywhere in repo
    pycs = [p for p in ROOT.rglob("*.pyc") if ".git" not in p.parts]
    caches = [p for p in ROOT.rglob("__pycache__") if ".git" not in p.parts]
    if pycs or caches:
        errors.append(f"Gate 3: bytecode residue found: {len(pycs)} .pyc, {len(caches)} __pycache__")
    return "PASS" if not any(e.startswith("Gate 3") for e in errors) else "FAIL"


def gate4_stats(errors: list[str]) -> str:
    b2s_path = loader.STATS_DIR / "batch2_stats.json"
    if not b2s_path.is_file():
        errors.append("Gate 4: missing stats/batch2_stats.json")
        return "FAIL"
    b2s = loader.read(b2s_path)
    prim = b2s.get("primary_family_m6", {})
    if len(prim) != 6:
        errors.append(f"Gate 4: expected m=6 primary comparisons, got {len(prim)}")
        return "FAIL"

    # Independently recompute m=6 exact two-sided binomial sign tests & Holm-Bonferroni from sealed scores
    b2_rows = list(csv.DictReader((loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline="")))
    sc_map = {(r["instance"], r["method"], int(r["limit_s"]), int(r["replicate"])): getscore(loader.JUDGEMENTS / r["run_id"]) for r in b2_rows}
    # Add BEST_SL envelope independently
    for n in loader.RESERVED_IDS:
        for arm in (10, 60):
            for rep in (0, 1, 2):
                d = {}
                for m in ("SL1", "SL2", "SL3"):
                    v = sc_map.get((n, m, arm, 0)) if m in ("SL1", "SL2") else sc_map.get((n, m, arm, rep))
                    d[m] = dict(v, replicate=rep) if v is not None else None
                sc_map[(n, "BEST_SL", arm, rep)], _ = ep.best_sl(d)

    recomp_p = {}
    for arm in (10, 60):
        for opp in ("SL3-Cpp", "BEX-1stOnly", "BEST_SL"):
            w_tot = l_tot = 0
            for n in loader.RESERVED_IDS:
                res_reps = [ep.paired(sc_map[(n, "BEX", arm, r)], sc_map[(n, opp, arm, r)])["result"] for r in (0, 1, 2)]
                w = sum(x == "WIN" for x in res_reps)
                l = sum(x == "LOSS" for x in res_reps)
                if w > l:
                    w_tot += 1
                elif l > w:
                    l_tot += 1
            k = f"BEX_vs_{opp}_{arm}s"
            rep_entry = prim[k]
            if rep_entry["WIN"] != w_tot or rep_entry["LOSS"] != l_tot:
                errors.append(f"Gate 4: W/L mismatch on {k}: json={rep_entry['WIN']}/{rep_entry['LOSS']} recomputed={w_tot}/{l_tot}")
            p = float(sp_stats.binomtest(w_tot, w_tot + l_tot, 0.5, alternative="two-sided").pvalue) if (w_tot + l_tot) else 1.0
            recomp_p[k] = p
            if abs(rep_entry["sign_test"]["p_exact"] - p) > 1e-12:
                errors.append(f"Gate 4: exact p mismatch on {k}: {rep_entry['sign_test']['p_exact']} vs {p}")

    # Verify Holm-Bonferroni
    items = sorted(recomp_p.items(), key=lambda kv: kv[1])
    rmax = 0.0
    for idx, (k, p) in enumerate(items):
        rmax = max(rmax, min(1.0, (len(items) - idx) * p))
        if abs(prim[k]["sign_test"]["p_holm_m6"] - rmax) > 1e-12:
            errors.append(f"Gate 4: p_holm mismatch on {k}: {prim[k]['sign_test']['p_holm_m6']} vs {rmax}")

    # RW-10 Assertion 1: Envelope serial total wall time (<0.01s) and peak RSS across 10s/60s/300s
    fe_rows = list(csv.DictReader((loader.DATA_CSV / "four_eyes_reserved16.csv").open("r", encoding="utf-8", newline="")))
    fe_map = {r["method"]: r for r in fe_rows}
    for env_m, comps in (("BEST_SL", ("SL1", "SL2", "SL3")), ("BEST_SL_PLUS", ("SL1", "SL2", "SL3", "SL3-Cpp"))):
        for arm_s in ("10", "60", "300"):
            expected_w = sum(float(fe_map[c][f"wall_s_{arm_s}"]) for c in comps)
            actual_w = float(fe_map[env_m][f"wall_s_{arm_s}"])
            if abs(actual_w - expected_w) >= 0.01:
                errors.append(f"Gate 4: envelope wall_s_{arm_s} mismatch for {env_m}: {actual_w} vs sum={expected_w:.3f}")
            expected_r = max(float(fe_map[c][f"peak_MiB_{arm_s}"]) for c in comps)
            actual_r = float(fe_map[env_m][f"peak_MiB_{arm_s}"])
            if abs(actual_r - expected_r) >= 0.05:
                errors.append(f"Gate 4: envelope peak_MiB_{arm_s} mismatch for {env_m}: {actual_r} vs max={expected_r:.2f}")
    if float(fe_map["BEST_SL"]["peak_MiB_60"]) < 641.6:
        errors.append(f"Gate 4: BEST_SL peak_MiB_60={fe_map['BEST_SL']['peak_MiB_60']} < 641.6")

    # RW-10 Assertion 2: batch3_stats.json sign consistency & explicit sum/per-instance mean schema
    b3s_path = loader.STATS_DIR / "batch3_stats.json"
    if not b3s_path.is_file():
        errors.append("Gate 4: missing stats/batch3_stats.json")
    else:
        b3s = loader.read(b3s_path)
        for arm_k in ("10s", "60s"):
            bc = b3s.get("budget_and_cert", {}).get(arm_k, {})
            for k, d in bc.items():
                if not k.startswith("excess_") or not isinstance(d, dict):
                    continue
                diff_expected = d["mean_opp"] - d["mean_bex"]
                if abs(d["mean_diff"] - diff_expected) > 1e-9:
                    errors.append(f"Gate 4: {arm_k}.{k} mean_diff={d['mean_diff']} != mean_opp-mean_bex={diff_expected}")
                if abs(d["mean_diff"]) > 1e-12 and (d["mean_diff"] > 0) != (diff_expected > 0):
                    errors.append(f"Gate 4: {arm_k}.{k} sign mismatch: mean_diff={d['mean_diff']} vs {diff_expected}")
            inf_d = bc.get("excess_BEX_vs_BEX_inf", {}).get("mean_diff", 1.0)
            if inf_d >= 0.0:
                errors.append(f"Gate 4: {arm_k} excess_BEX_vs_BEX_inf.mean_diff={inf_d} expected < 0")
        for suite in ("reserved16_placebo", "corridor36_placebo"):
            for m_k, pm in b3s.get(suite, {}).get("per_mode", {}).items():
                if not isinstance(pm.get("sum_across_instances_per_seed"), dict) or not isinstance(pm.get("per_instance_mean"), dict):
                    errors.append(f"Gate 4: {suite}.{m_k} missing sum_across_instances_per_seed or per_instance_mean")
                for legacy in ("mean_sum_period_mlu_per_seed", "mean_sum_excess_per_seed"):
                    if legacy in pm:
                        errors.append(f"Gate 4: {suite}.{m_k} still contains ambiguous legacy key {legacy}")

    # RW-10 Assertion 3: batch2_seed_flips.csv rep0_differs_from_majority count == 7
    flips_rows = list(csv.DictReader((loader.DATA_CSV / "batch2_seed_flips.csv").open("r", encoding="utf-8", newline="")))
    rep0_diff_cnt = sum(1 for r in flips_rows if r["rep0_differs_from_majority"] == "True")
    if rep0_diff_cnt != 7:
        errors.append(f"Gate 4: batch2_seed_flips.csv rep0_differs count={rep0_diff_cnt}, expected 7")

    return "PASS" if not any(e.startswith("Gate 4") for e in errors) else "FAIL"


def gate5_hygiene(errors: list[str], warnings: list[str]) -> str:
    # Finite scan over all Stage 4 CSVs and stats JSONs
    for p in sorted(loader.DATA_CSV.glob("*.csv")):
        scan_csv_finite(p, errors)
    for p in sorted(loader.STATS_DIR.glob("*.json")):
        scan_finite(loader.read(p), p.name, errors)
    # Zero-Silent-Omission check: every method in batch2_runs_reserved16.csv must appear in four_eyes_reserved16.csv and main_evaluation_report.md
    b2_methods = {r["method"] for r in csv.DictReader((loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline=""))}
    fe_methods = {r["method"] for r in csv.DictReader((loader.DATA_CSV / "four_eyes_reserved16.csv").open("r", encoding="utf-8", newline=""))}
    missing_fe = b2_methods - fe_methods
    if missing_fe:
        errors.append(f"Gate 5: silent omission in four_eyes_reserved16.csv: {sorted(missing_fe)}")
    for env_m in ("BEST_SL", "BEST_SL_PLUS"):
        if env_m not in fe_methods:
            errors.append(f"Gate 5: missing envelope {env_m} in four_eyes_reserved16.csv")
    rep_path = HERE / "reports" / "main_evaluation_report.md"
    if not rep_path.is_file():
        errors.append("Gate 5: missing reports/main_evaluation_report.md")
    else:
        rep_txt = rep_path.read_text(encoding="utf-8")
        for m in b2_methods | {"BEST_SL", "BEST_SL_PLUS"}:
            if m not in rep_txt:
                errors.append(f"Gate 5: silent omission in main_evaluation_report.md: {m}")
    # Cache-key sanity: warn if any non-BEX variant matches BEX identically across all Reserved 16 cells (10s+60s rep=0)
    b2_rows = list(csv.DictReader((loader.DATA_CSV / "batch2_runs_reserved16.csv").open("r", encoding="utf-8", newline="")))
    tmap = {(r["instance"], r["method"], r["limit_s"]): r.get("ticks_sha256", "") for r in b2_rows if r["replicate"] == "0"}
    for m in sorted(b2_methods - {"BEX"}):
        diffs = sum(tmap.get((n, m, a)) != tmap.get((n, "BEX", a)) for n in loader.RESERVED_IDS for a in ("10", "60"))
        if diffs == 0:
            warnings.append(f"Gate 5 CACHE_KEY_WARN: method {m} identical to BEX across all 32 rep=0 cells")
    # Ensure TIMEOUT/OOM/NO_WITNESS/CRASH/INVALID are NOT dropped from 704 denominator
    if len(b2_rows) != 704:
        errors.append(f"Gate 5: batch2_runs_reserved16.csv denominator != 704 ({len(b2_rows)})")
    return "PASS" if not any(e.startswith("Gate 5") for e in errors) else "FAIL"


def gate6_traceability_and_cb(errors: list[str], warnings: list[str]) -> tuple[str, bool]:
    req_files = [
        HERE / "claim_experiment_evidence_matrix.md",
        HERE / "experiment_registry.md",
        loader.STATS_DIR / "analysis_plan.md",
        HERE / "reports" / "motivation_evidence.md",
        HERE / "reports" / "main_evaluation_report.md",
        HERE / "reports" / "mechanism_evaluation_report.md",
        HERE / "reports" / "generalization_boundary_report.md",
    ]
    for p in req_files:
        if not p.is_file() or p.stat().st_size < 100:
            errors.append(f"Gate 6: missing or empty deliverable {p.relative_to(ROOT).as_posix()}")
    # Budget cap check
    tot_cpu = loader.total_recorded_cpu_s()
    if tot_cpu > loader.CPU_CAP_S:
        errors.append(f"Gate 6: CPU budget exceeded: {tot_cpu:.2f}s > {loader.CPU_CAP_S:.2f}s")
    # Check 3-layer boundary keywords in generalization_boundary_report.md
    gbr = HERE / "reports" / "generalization_boundary_report.md"
    if gbr.is_file():
        txt = gbr.read_text(encoding="utf-8")
        for kw in ("Theoretical Scope", "Target Operating Domain", "Empirical Boundary"):
            if kw not in txt:
                errors.append(f"Gate 6: generalization_boundary_report.md missing {kw!r}")
    # Check EMPIRICAL_CIRCUIT_BREAKER
    b2s = loader.read(loader.STATS_DIR / "batch2_stats.json")
    cb = b2s.get("empirical_circuit_breaker", {})
    cb_triggered = bool(cb.get("triggered", False))
    if cb_triggered:
        warnings.append(f"EMPIRICAL_CIRCUIT_BREAKER TRIGGERED: {cb.get('reasons')}")
    return ("PASS" if not any(e.startswith("Gate 6") for e in errors) else "FAIL"), cb_triggered


def verify_04b_figures(errors: list[str], warnings: list[str]) -> str:
    core = sorted((HERE / "figures" / "core_pool").glob("*.pdf"))
    ext = sorted((HERE / "figures" / "extended_pool").glob("*.pdf"))
    all_pdfs = core + ext
    if len(core) < 5:
        errors.append(f"04B: expected >= 5 core_pool PDFs, got {len(core)}")
    trace_md = HERE / "figures" / "figure_traceability.md"
    audit_md = HERE / "figures" / "visual_audit_log.md"
    if not trace_md.is_file() or not audit_md.is_file():
        errors.append("04B: missing figure_traceability.md or visual_audit_log.md")
    trace_txt = trace_md.read_text(encoding="utf-8") if trace_md.is_file() else ""
    qa_dir = HERE / "figures" / "qa_logs"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for pdf in all_pdfs:
        png = pdf.with_suffix(".png")
        if not png.is_file() or png.stat().st_size < 10_000:
            errors.append(f"04B: missing/tiny PNG preview for {pdf.name}")
        if pdf.stem not in trace_txt:
            errors.append(f"04B: {pdf.stem} not indexed in figure_traceability.md")
        # Check DPI via PIL if available or raw PNG pHYs
        try:
            from PIL import Image
            with Image.open(png) as im:
                dpi = im.info.get("dpi", (0, 0))
                if min(dpi) < 299:
                    errors.append(f"04B: {png.name} DPI={dpi} < 300")
        except ImportError:
            pass
        # Check PDF glyph floor via nature-figure audit_pdf_text.py
        res_t = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(NF_SCRIPTS / "audit_pdf_text.py"), str(pdf)],
            capture_output=True, text=True,
        )
        if res_t.returncode != 0:
            errors.append(f"04B: audit_pdf_text failed on {pdf.name}: {res_t.stdout.strip()} {res_t.stderr.strip()}")
        # Check PDF collision audit via PyMuPDF
        json_out = qa_dir / f"{pdf.stem}.collision.json"
        res_c = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(NF_SCRIPTS / "audit_figure_collisions.py"), str(pdf), "--json-out", str(json_out)],
            capture_output=True, text=True,
        )
        if res_c.returncode == 1:
            errors.append(f"04B: collision audit FAIL on {pdf.name} (see {json_out.name})")
        elif res_c.returncode == 2:
            errors.append(f"04B: collision audit NOT AUDITABLE on {pdf.name}: {res_c.stderr.strip()}")
        elif json_out.is_file():
            cj = loader.read(json_out)
            n_warn = cj.get("summary", {}).get("WARN", 0)
            if n_warn:
                warnings.append(f"04B collision WARN on {pdf.name}: {n_warn} (reviewed in visual_audit_log.md)")
    return "PASS" if not any(e.startswith("04B") for e in errors) else "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["04a", "04b"], default="04a")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    g1 = gate1_parity(errors)
    g2 = gate2_fairness(errors)
    g3 = gate3_integrity(errors)
    g4 = gate4_stats(errors)
    g5 = gate5_hygiene(errors, warnings)
    g6, cb_trig = gate6_traceability_and_cb(errors, warnings)
    g_fig = verify_04b_figures(errors, warnings) if args.phase == "04b" else "SKIPPED_04A"

    tot_cpu = loader.total_recorded_cpu_s()
    print(f"Stage4 Gates ({args.phase}): G1={g1} G2={g2} G3={g3} G4={g4} G5={g5} G6={g6} FIG={g_fig} "
          f"CB_TRIGGERED={cb_trig} CPU_S={tot_cpu:.2f}/{loader.CPU_CAP_S:.0f} ERRORS={len(errors)} WARNINGS={len(warnings)}")
    for w in warnings:
        print(f"  [WARN] {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
