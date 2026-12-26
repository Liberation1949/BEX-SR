"""Export sealed Stage 4 runs & judgements into flat read-only CSV ledgers.

Produces:
  - formal_experiments/data_csv/batch2_runs_reserved16.csv (stage=b2_main)
  - formal_experiments/data_csv/batch2_runs_heavy300.csv   (stage=b2_heavy, if present)
  - formal_experiments/data_csv/batch2_sl2_timing.csv      (stage=b2_sl2_timing, if present)
  - formal_experiments/data_csv/batch2_aux_8t.csv          (stage=b2_aux8t, if present)
  - formal_experiments/data_csv/batch3_bex_inf.csv         (stage=b3_inf, if present)
  - formal_experiments/data_csv/batch4_anytime_reserved16.csv (from trace.csv.gz)
  - formal_experiments/data_csv/batch1_motivation_reserved16.csv
  - formal_experiments/data_csv/batch4_scaling_all32.csv
"""
from __future__ import annotations

import csv
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FE = HERE.parent
ROOT = FE.parent
if str(FE) not in sys.path:
    sys.path.insert(0, str(FE))

import loader  # noqa: E402
from judge_s4 import getscore, runrecord, RANKS  # noqa: E402

SPRINT_EVAL = {
    "setA-02": 903074, "setA-04": 581237, "setA-06": 98591, "setA-08": 318903, "setA-10": 71739,
    "setA-12": 879872, "setA-14": 517621, "setA-16": 44262, "setA-18": 999998, "setA-20": 991312,
}


def asjson(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str, allow_nan=False)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({
                k: asjson(v) if isinstance(v, (dict, list, tuple)) else int(v) if isinstance(v, bool) else v
                for k, v in r.items()
            })


def build_row(p: Path) -> dict:
    loader.check_seal(p)
    q = loader.JUDGEMENTS / p.name
    loader.check_seal(q)
    st = loader.read(p / "status.json")
    env = loader.read(p / "environment.json")
    j = loader.read(q / "status.json")
    r = runrecord(p)
    x = getscore(q)
    n = r.instance
    strict = (x is not None and x["eligible"])
    unrestricted = False
    if x is not None:
        unrestricted = (
            x["timely"] and x["feasible"] and not x["fallback"]
            and x["peak_rss_bytes"] <= loader.ep.MAX_RSS_BYTES
            and r.termination in {"RETURNED", "TIMEOUT"}
        )
    row = dict(
        run_id=p.name,
        stage=st["stage"],
        instance=n,
        split="Eval" if n.startswith("setA") else "HeldOut",
        in_strict6=n in loader.ep.STRICT,
        in_prior_b02=n in loader.ep.PRIOR,
        in_diag3=n in loader.ep.DIAG3,
        method=r.method,
        limit_s=r.limit_s,
        threads=r.threads,
        replicate=r.replicate,
        infinite_budget=bool(st.get("infinite_budget", False)),
        termination=r.termination,
        exit_code=st["exit_code"],
        receipt=bool(r.saved),
        returned_in_arm=(r.termination == "RETURNED" and r.total_ns <= r.limit_s * 10**9),
        strict=strict,
        unrestricted=unrestricted,
        total_ns=r.total_ns,
        cpu_ns=r.cpu_ns,
        peak_rss_bytes=r.peak_rss_bytes,
        supervisor_cpu_ns=st["supervisor_cpu_ns"],
        start_utc=st["started"],
        end_utc=st["finished"],
        git=st["code_commit"],
        command=st.get("command", ""),
        worker_cores=st["worker_cores"],
        hardware=env["hardware"],
        os_platform=env["platform"],
        raw=f"../runs/{p.name}/",
        seal_sha256=loader.sha(p / "seal.json"),
        score_seal_sha256=loader.sha(q / "seal.json"),
        env_sha256=st["env_sha256"],
        judge_cpu_ns=j["cpu_ns"],
        judge_rss_bytes=j["peak_rss_bytes"],
        identical_to=j["identical_to"] or "",
        source_digest=env["dataset_digest"],
        reference_seal=j["reference_sha"],
    )
    if x is None:
        return row
    d = loader.read(p / "detail.json")
    a = r.saved
    startup = a.elapsed_ns - a.input_ns - a.ecmp_ns - a.reduction_ns - a.solve_ns - a.output_ns
    vec = x["lex_ticks"]
    peak = max(x["period_mlu"])
    sprint = SPRINT_EVAL.get(n)
    row.update(
        elapsed_ns=a.elapsed_ns,
        startup_ns=startup,
        input_ns=a.input_ns,
        ecmp_ns=a.ecmp_ns,
        reduction_ns=a.reduction_ns,
        solve_ns=a.solve_ns,
        output_ns=a.output_ns,
        exit_ns=r.total_ns - a.elapsed_ns,
        receipt_cpu_ns=a.cpu_ns,
        receipt_peak_bytes=a.peak_rss_bytes,
        fallback=a.fallback,
        timely=a.timely,
        feasible=x["feasible"],
        panel_key=x["panel_key"],
        prefix=d["prefix"],
        coordinates=len(vec),
        certified=d["certified"],
        unproved=len(vec) - d["prefix"],
        nondefault=d["nondefault"],
        dag_built=d["dag_built"],
        dag_reused=d["dag_reused"],
        method_stats=d["stats"],
        config=d["config"],
        budget_used=x["budget_used"],
        sum_dist=x["sum_dist"],
        Z=x["zero_vol_budget_sum"],
        Z_perm=x["permanent_zero_sum"],
        Z_temp=x["transient_zero_sum"],
        max_budget_sat=str(x["max_budget_sat"]),
        max_budget_sat_float=float(x["max_budget_sat"]),
        saturated=(x["max_budget_sat"] == 1),
        period_mlu=[str(v) for v in x["period_mlu"]],
        peak_raw=str(peak),
        peak_decimal=float(peak),
        overloaded=(peak > 1),
        overloaded_periods=sum(w > 1 for w in x["period_mlu"]),
        mcf_rounding_residual=str(x["mcf_rounding_residual"]),
        sum_excess_period_mlu=str(x["sum_excess_period_mlu"]),
        excess_float=float(x["sum_excess_period_mlu"]),
        sprint_ticks=sprint if sprint is not None else "",
        gap_to_sprint_ticks=(vec[0] - sprint) if sprint is not None else "",
        **{f"tick_{i}": x["rank_ticks"][i] if x["rank_ticks"][i] is not None else "" for i in RANKS},
        **{f"{nm}_sha256": loader.sha(p / f"{nm}{suf}") for nm, suf in (("solution", ".json"), ("ticks", ".bin"), ("loads", ".bin"))},
    )
    return row


def extract_anytime(stage_dirs: list[Path]) -> list[dict]:
    """Extract monotonic Rank-1 tick checkpoints at 0.25/0.5/1/2/5/10/30/60/120/300s from trace.csv.gz."""
    checkpoints_s = (0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)
    out = []
    for p in stage_dirs:
        tfile = p / "trace.csv.gz"
        if not tfile.is_file():
            continue
        st = loader.read(p / "status.json")
        rec = loader.read(p / "record.json")
        if rec["saved"] is None:
            continue
        if rec["method"] not in ("BEX", "BEX-1stOnly", "SL3-Cpp", "SL3"):
            continue
        lines = gzip.decompress(tfile.read_bytes()).decode("ascii").strip().splitlines()
        if len(lines) < 2:
            continue
        hdr = lines[0].split(",")
        dt_idx = hdr.index("dt")
        pk_idx = hdr.index("peak")
        ev_rows = [(int(parts[dt_idx]), int(parts[pk_idx])) for line in lines[1:] for parts in [line.split(",")]]
        ev_rows.sort(key=lambda x: x[0])
        arm = rec["limit_s"]
        end_ns = rec["saved"]["elapsed_ns"]
        # Initial OR_DEFAULT peak is captured before first improving event if needed, else use first trace event
        # Note: trace records accepted moves; track running min peak up to each checkpoint within arm
        for cp in checkpoints_s:
            if cp > arm:
                continue
            cp_ns = int(cp * 10**9)
            seen = [pk for dt, pk in ev_rows if dt <= cp_ns]
            out.append({
                "run_id": p.name,
                "stage": st["stage"],
                "instance": rec["instance"],
                "split": "Eval" if rec["instance"].startswith("setA") else "HeldOut",
                "method": rec["method"],
                "limit_s": arm,
                "threads": rec["threads"],
                "replicate": rec["replicate"],
                "checkpoint_s": cp,
                "peak_tick": min(seen) if seen else "",
                "n_events_le_cp": len(seen),
                "finished_le_cp": end_ns <= cp_ns,
            })
    return out


def instance_static_features(name: str, allow_reserved: bool) -> dict:
    z, digest, _ = loader.load_instance(name, allow_reserved=allow_reserved)
    n_dem = len(z.demands)
    n_zero_entries = sum(1 for d in z.demands for v in d.volume if v == 0)
    n_perm_zero = sum(1 for d in z.demands if not any(d.volume))
    n_trans_zero = sum(1 for d in z.demands if any(d.volume) and any(v == 0 for v in d.volume))
    n_outages = sum(len(row) for row in z.off)
    return {
        "instance": name,
        "split": "Dev" if name in loader.ep.DEV else ("Eval" if name.startswith("setA") else "HeldOut"),
        "V": z.n,
        "A": len(z.arcs),
        "D": n_dem,
        "T": z.T,
        "K": z.K,
        "N": z.T * len(z.arcs),
        "total_kappa": sum(k for k in z.limits if k is not None),
        "zero_entry_frac": round(n_zero_entries / (n_dem * z.T), 6) if n_dem else 0.0,
        "perm_zero_demands": n_perm_zero,
        "trans_zero_demands": n_trans_zero,
        "total_outages": n_outages,
        "source_digest": digest,
    }


def main() -> int:
    by_stage: dict[str, list[dict]] = {}
    dirs_by_stage: dict[str, list[Path]] = {}
    for p in sorted(loader.RUNS.iterdir()):
        if not p.is_dir() or not (p / "seal.json").is_file():
            continue
        q = loader.JUDGEMENTS / p.name
        if not (q / "seal.json").is_file():
            continue
        st = loader.read(p / "status.json")["stage"]
        by_stage.setdefault(st, []).append(build_row(p))
        dirs_by_stage.setdefault(st, []).append(p)

    mapping = {
        "b2_main": loader.DATA_CSV / "batch2_runs_reserved16.csv",
        "b2_heavy": loader.DATA_CSV / "batch2_runs_heavy300.csv",
        "b2_sl2_timing": loader.DATA_CSV / "batch2_sl2_timing.csv",
        "b2_aux8t": loader.DATA_CSV / "batch2_aux_8t.csv",
        "b3_inf": loader.DATA_CSV / "batch3_bex_inf.csv",
    }
    for st, out_p in mapping.items():
        if st in by_stage:
            write_csv(out_p, by_stage[st])
            print(f"[export] {out_p.name}: {len(by_stage[st])} rows")

    # Anytime curves from b2_main & b2_heavy
    any_dirs = dirs_by_stage.get("b2_main", []) + dirs_by_stage.get("b2_heavy", [])
    any_rows = extract_anytime(any_dirs)
    if any_rows:
        write_csv(loader.DATA_CSV / "batch4_anytime_reserved16.csv", any_rows)
        print(f"[export] batch4_anytime_reserved16.csv: {len(any_rows)} rows")

    # Static metadata for ALL 32
    meta_all = {}
    for name in sorted(loader.ep.ALL):
        meta_all[name] = instance_static_features(name, allow_reserved=(name in loader.ep.RESERVED))

    # Batch 1 motivation CSV on Reserved 16 (derived from b2_main 60s rep=0 + MCF + OR_DEFAULT floor/cert)
    if "b2_main" in by_stage:
        r16_60 = {(r["instance"], r["method"]): r for r in by_stage["b2_main"] if r["limit_s"] == 60 and r["replicate"] == 0}
        b3_inf_60 = {r["instance"]: r for r in by_stage.get("b3_inf", []) if r["limit_s"] == 60}
        mot_rows = []
        for name in loader.RESERVED_IDS:
            cert = loader.read(loader.REFS / name / "certificate.json")
            mcf_max = max(float(Q(c["lower"])) for c in cert)
            mcf_sum = sum(float(Q(c["lower"])) for c in cert)
            bex_r = r16_60[(name, "BEX")]
            or_r = r16_60[(name, "OR_DEFAULT")]
            b0_r = r16_60[(name, "BEX_0")]
            t2_r = r16_60[(name, "T2_TCG_Diag")]
            t3_r = r16_60[(name, "T3_SR_CGP")]
            srls_r = r16_60[(name, "SRLS")]
            bi_r = b3_inf_60.get(name)
            # Forced-flow coverage rho = prefix/peak proxy? Note: use exact pinned lower bound peak from loads vs OR_DEFAULT peak
            rho_val = ""
            if "tick_1" in or_r and or_r["tick_1"] != "" and int(or_r["tick_1"]) > 0:
                rho_val = round(bex_r["prefix"] / bex_r["coordinates"], 6)
            mot_rows.append({
                **meta_all[name],
                "mcf_max_period_mlu": round(mcf_max, 8),
                "mcf_sum_period_mlu": round(mcf_sum, 8),
                "OR_DEFAULT_excess": or_r.get("excess_float", ""),
                "OR_DEFAULT_overloaded": int(or_r.get("overloaded", 0)),
                "OR_DEFAULT_peak": or_r.get("peak_decimal", ""),
                "T2_excess": t2_r.get("excess_float", ""),
                "T2_overloaded": int(t2_r.get("overloaded", 0)),
                "T3_excess": t3_r.get("excess_float", ""),
                "T3_overloaded": int(t3_r.get("overloaded", 0)),
                "SRLS_excess": srls_r.get("excess_float", ""),
                "SRLS_overloaded": int(srls_r.get("overloaded", 0)),
                "BEX_0_excess": b0_r.get("excess_float", ""),
                "BEX_excess": bex_r.get("excess_float", ""),
                "BEX_overloaded": int(bex_r.get("overloaded", 0)),
                "BEX_inf_excess": bi_r.get("excess_float", "") if bi_r else "",
                "BEX_prefix_pins": bex_r.get("prefix", 0),
                "BEX_pin_fraction": rho_val,
                "BEX_sum_dist": bex_r.get("sum_dist", 0),
                "BEX_max_budget_sat": bex_r.get("max_budget_sat_float", 0.0),
            })
        write_csv(loader.DATA_CSV / "batch1_motivation_reserved16.csv", mot_rows)
        print(f"[export] batch1_motivation_reserved16.csv: {len(mot_rows)} rows")

    # Batch 4 scaling ALL 32 (Dev 16 Tier-R1 read-only from 02B + Reserved 16 Fresh 04A)
    scale_rows = []
    scale_methods = ("OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "SL2", "SL3", "SL3-Cpp", "BEX", "BEX-1stOnly", "BEX_0", "BEX-NoCert")
    with (ROOT / "stage2_method/experiments/results/run_manifest.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in scale_methods and row["threads"] == "1" and row["replicate"] == "0":
                n = row["instance"]
                scale_rows.append({
                    **meta_all[n],
                    "provenance_tier": "Tier-R1_02B",
                    "method": row["method"],
                    "limit_s": int(row["limit_s"]),
                    "threads": 1,
                    "replicate": 0,
                    "termination": row["termination"],
                    "strict": int(row["strict"]),
                    "total_ns": int(row["total_ns"]),
                    "elapsed_ns": int(row.get("elapsed_ns") or 0),
                    "startup_ns": int(row.get("startup_ns") or 0),
                    "input_ns": int(row.get("input_ns") or 0),
                    "ecmp_ns": int(row.get("ecmp_ns") or 0),
                    "reduction_ns": int(row.get("reduction_ns") or 0),
                    "solve_ns": int(row.get("solve_ns") or 0),
                    "output_ns": int(row.get("output_ns") or 0),
                    "cpu_ns": int(row["cpu_ns"]),
                    "peak_rss_bytes": int(row["peak_rss_bytes"]),
                    "excess_float": row.get("excess_float", ""),
                    "sum_dist": row.get("sum_dist", ""),
                    "saturated": row.get("saturated", ""),
                    "peak_decimal": row.get("peak_decimal", ""),
                    "overloaded": row.get("overloaded", ""),
                    "prefix": row.get("prefix", ""),
                    "tick_1": row.get("tick_1", ""),
                })
    for st in ("b2_main", "b2_heavy"):
        for row in by_stage.get(st, []):
            if row["method"] in scale_methods and row["threads"] == 1 and row["replicate"] == 0:
                n = row["instance"]
                scale_rows.append({
                    **meta_all[n],
                    "provenance_tier": "Fresh_04A",
                    "method": row["method"],
                    "limit_s": int(row["limit_s"]),
                    "threads": 1,
                    "replicate": 0,
                    "termination": row["termination"],
                    "strict": int(row["strict"]),
                    "total_ns": int(row["total_ns"]),
                    "elapsed_ns": int(row.get("elapsed_ns") or 0),
                    "startup_ns": int(row.get("startup_ns") or 0),
                    "input_ns": int(row.get("input_ns") or 0),
                    "ecmp_ns": int(row.get("ecmp_ns") or 0),
                    "reduction_ns": int(row.get("reduction_ns") or 0),
                    "solve_ns": int(row.get("solve_ns") or 0),
                    "output_ns": int(row.get("output_ns") or 0),
                    "cpu_ns": int(row["cpu_ns"]),
                    "peak_rss_bytes": int(row["peak_rss_bytes"]),
                    "excess_float": row.get("excess_float", ""),
                    "sum_dist": row.get("sum_dist", ""),
                    "saturated": int(row.get("saturated", False)) if "saturated" in row else "",
                    "peak_decimal": row.get("peak_decimal", ""),
                    "overloaded": int(row.get("overloaded", False)) if "overloaded" in row else "",
                    "prefix": row.get("prefix", ""),
                    "tick_1": row.get("tick_1", ""),
                })
    if scale_rows:
        write_csv(loader.DATA_CSV / "batch4_scaling_all32.csv", scale_rows)
        print(f"[export] batch4_scaling_all32.csv: {len(scale_rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
