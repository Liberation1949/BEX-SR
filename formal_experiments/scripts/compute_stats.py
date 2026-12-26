"""Stage 4 statistical engine (reads ONLY sealed CSVs & score archives — zero solver calls).

Implements V1.0 (Frozen) stats/analysis_plan.md verbatim:
  - 3-seed majority vote per instance (rep in {0,1,2}) for multi-seed methods
  - Full seed distributions & flip ledger
  - Primary confirmatory family m=6 Holm-Bonferroni exact two-sided binomial sign test
  - Sensitivity m=2 (BEST_SL_PLUS), secondary individual baselines, exposure sub-cohorts
  - Clopper-Pearson 95% CI for conditional win rates
  - Paired Wilcoxon signed-rank + exact Hodges-Lehmann pseudomedian + paired rank-biserial
    + 10,000-resample paired bootstrap 95% CI (seed=20261224)
  - Batch 3 confirmatory m=4 Holm-Bonferroni sign tests directly from raw CSV
  - Batch 4 empirical scaling log-log OLS fits (non-asymptotic)
  - Automated EMPIRICAL_CIRCUIT_BREAKER check!
"""
from __future__ import annotations

from collections import Counter
import csv
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats as sp_stats

HERE = Path(__file__).resolve().parent
FE = HERE.parent
ROOT = FE.parent
if str(FE) not in sys.path:
    sys.path.insert(0, str(FE))

import loader  # noqa: E402
import eval_protocol as ep  # noqa: E402
from judge_s4 import getscore  # noqa: E402

BOOT_N = 10_000
BOOT_SEED = 20261224
SESOI_EXCESS = 0.01


def _boot_sub_seed(label: str) -> int:
    """Deterministic independent per-contrast bootstrap seed (RW-10)."""
    return int.from_bytes(hashlib.sha256(f"{BOOT_SEED}:{label}".encode("utf-8")).digest()[:8], "little")

ALL_METHODS = (
    "OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "SL2", "SL3", "SL3-Cpp",
    "BEX", "BEX-1stOnly", "BEX_0", "BEX-NoCert",
)
MULTI_SEED_METHODS = ("BEX", "BEX-1stOnly", "SL3-Cpp", "SL3", "SRLS")
DERIVED_METHODS = ("BEST_SL", "BEST_SL_PLUS")
CORE_OPPONENTS = ("SL3-Cpp", "BEX-1stOnly", "BEST_SL")


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def clopper_pearson(w: int, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    lo = 0.0 if w == 0 else float(sp_stats.beta.ppf(alpha / 2.0, w, n - w + 1))
    hi = 1.0 if w == n else float(sp_stats.beta.ppf(1.0 - alpha / 2.0, w + 1, n - w))
    return lo, hi


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def exact_sign_test(wins: int, losses: int) -> dict:
    n = wins + losses
    if n == 0:
        return {"wins": wins, "losses": losses, "n_nontie": 0, "p_exact": 1.0, "p_min_possible": None,
                "win_rate": None, "cp_ci95": [None, None]}
    res = sp_stats.binomtest(wins, n, p=0.5, alternative="two-sided")
    lo, hi = clopper_pearson(wins, n)
    return {
        "wins": int(wins),
        "losses": int(losses),
        "n_nontie": int(n),
        "p_exact": float(res.pvalue),
        "p_min_possible": float(2.0 ** (1 - n)),
        "win_rate": float(wins / n),
        "cp_ci95": [lo, hi],
    }


def hodges_lehmann(diffs: np.ndarray) -> float:
    x = np.asarray(diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan")
    walsh = np.array([(x[i] + x[j]) * 0.5 for i in range(n) for j in range(i, n)], dtype=np.float64)
    return float(np.median(walsh))


def paired_continuous_stats(opp_vals: list[float], bex_vals: list[float], label: str, rng: np.random.Generator) -> dict:
    """Sign convention: delta = opp - bex (>0 favors BEX having smaller excess/edits/time)."""
    assert len(opp_vals) == len(bex_vals)
    diffs = np.asarray(opp_vals, dtype=np.float64) - np.asarray(bex_vals, dtype=np.float64)
    n = len(diffs)
    if n == 0:
        return {"metric": label, "n": 0, "status": "NA_ZERO_ELIGIBLE"}
    hl = hodges_lehmann(diffs)
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    # Paired bootstrap 95% CI with deterministic independent per-contrast sub-seed
    sub_seed = _boot_sub_seed(label)
    sub_rng = np.random.default_rng(sub_seed)
    idx = sub_rng.integers(0, n, size=(BOOT_N, n))
    boot_samples = diffs[idx]
    boot_means = np.mean(boot_samples, axis=1)
    boot_meds = np.median(boot_samples, axis=1)
    # Fast HL bootstrap (vectorized upper-triangle Walsh averages)
    tri_i, tri_j = np.triu_indices(n)
    boot_hls = np.median(0.5 * (boot_samples[:, tri_i] + boot_samples[:, tri_j]), axis=1)
    # Exact Wilcoxon signed-rank + rank-biserial
    nz = diffs[diffs != 0.0]
    if len(nz) == 0:
        w_stat, p_w, method_w, r_rb = 0.0, 1.0, "all_zero", 0.0
    else:
        has_ties = len(np.unique(np.abs(nz))) < len(nz)
        method_w = "approx" if has_ties else "exact"
        try:
            wres = sp_stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method=method_w)
            w_stat, p_w = float(wres.statistic), float(wres.pvalue)
        except Exception:
            wres = sp_stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="approx")
            w_stat, p_w, method_w = float(wres.statistic), float(wres.pvalue), "approx"
        ranks = sp_stats.rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        r_rb = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0
    return {
        "metric": label,
        "n": int(n),
        "n_nonzero": int(len(nz)),
        "sign_convention": "opp - bex (>0 favors BEX)",
        "mean_opp": float(np.mean(opp_vals)),
        "mean_bex": float(np.mean(bex_vals)),
        "median_opp": float(np.median(opp_vals)),
        "median_bex": float(np.median(bex_vals)),
        "mean_diff": mean_d,
        "mean_diff_boot_ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "median_diff": med_d,
        "median_diff_boot_ci95": [float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))],
        "hodges_lehmann": hl,
        "hl_boot_ci95": [float(np.percentile(boot_hls, 2.5)), float(np.percentile(boot_hls, 97.5))],
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_w,
        "wilcoxon_method": method_w,
        "paired_rank_biserial": float(r_rb),
        "boot_n": BOOT_N,
        "boot_seed": BOOT_SEED,
        "boot_sub_seed": sub_seed,
    }


def majority_vote(outcomes: list[str]) -> str:
    w = sum(x == "WIN" for x in outcomes)
    l = sum(x == "LOSS" for x in outcomes)
    t = sum(x == "TIE" for x in outcomes)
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


def load_scored_map(csv_rows: list[dict], score_root: Path = loader.JUDGEMENTS) -> tuple[dict, dict]:
    """Returns (scores_by_key, rows_by_key) keyed by (instance, method, arm, rep)."""
    scores = {}
    rows = {}
    for r in csv_rows:
        k = (r["instance"], r["method"], int(r["limit_s"]), int(r["replicate"]))
        rows[k] = r
        sdir = score_root / r["run_id"]
        scores[k] = getscore(sdir)
    return scores, rows


def build_envelopes(scores: dict, insts: list[str], arms: list[int]) -> dict:
    """Compute post-hoc BEST_SL (SL1/SL2/SL3) and BEST_SL_PLUS (+SL3-Cpp) per (inst, arm, rep)."""
    out = dict(scores)
    for n in insts:
        for arm in arms:
            for rep in (0, 1, 2):
                if (n, "BEX", arm, rep) not in out:
                    continue
                # For deterministic SL1/SL2, fall back to rep=0 if rep>0 wasn't run
                sl_dict = {}
                for m in ("SL1", "SL2", "SL3"):
                    sl_dict[m] = out.get((n, m, arm, rep)) if (n, m, arm, rep) in out else out.get((n, m, arm, 0))
                    # Align replicate key strictly for ep.best_sl check
                    if sl_dict[m] is not None and sl_dict[m]["replicate"] != rep:
                        sl_dict[m] = dict(sl_dict[m], replicate=rep)
                best, _ = ep.best_sl(sl_dict)
                out[(n, "BEST_SL", arm, rep)] = best
                cpp = out.get((n, "SL3-Cpp", arm, rep))
                plus = best
                if cpp is not None and cpp["eligible"]:
                    if plus is None or cpp["lex_ticks"] < plus["lex_ticks"]:
                        plus = cpp
                out[(n, "BEST_SL_PLUS", arm, rep)] = plus
    return out


def pair_bex_vs(scores: dict, insts: list[str], arm: int, opp: str, reps: tuple[int, ...]) -> tuple[list[dict], dict]:
    """Compute per-instance majority outcomes and raw per-rep outcomes for BEX vs opp."""
    inst_records = []
    agg_counts = Counter()
    rep_counts = {r: Counter() for r in reps}
    flips = []
    for n in insts:
        rep_res = []
        rep_details = []
        for r in reps:
            b = scores.get((n, "BEX", arm, r))
            o = scores.get((n, opp, arm, r)) if (n, opp, arm, r) in scores else scores.get((n, opp, arm, 0))
            if o is not None and b is not None and o["replicate"] != b["replicate"]:
                o = dict(o, replicate=b["replicate"])
            cmp_r = ep.paired(b, o)
            rep_res.append(cmp_r["result"])
            rep_details.append(cmp_r)
            rep_counts[r][cmp_r["result"]] += 1
        maj = majority_vote(rep_res)
        agg_counts[maj] += 1
        # Representative detail for majority (first seed matching maj, else rep=0)
        rep_idx = next((idx for idx, lbl in enumerate(rep_res) if lbl == maj), 0)
        sel = rep_details[rep_idx]
        is_flip = len(set(rep_res)) > 1
        if is_flip:
            flips.append({
                "instance": n, "limit_s": arm, "opponent": opp,
                "rep_0": rep_res[0], "rep_1": rep_res[1] if len(rep_res) > 1 else "",
                "rep_2": rep_res[2] if len(rep_res) > 2 else "",
                "majority": maj, "rep0_differs_from_majority": rep_res[0] != maj,
                "maj_first_rank": sel.get("first_rank") or "",
                "maj_delta_ticks": sel.get("delta_ticks") if sel.get("delta_ticks") is not None else "",
                "maj_tier": sel.get("tier") or "",
            })
        # Continuous paired excess (median across available seeds for both)
        b_excs = [float(scores[(n, "BEX", arm, r)]["sum_excess_period_mlu"]) for r in reps
                  if scores.get((n, "BEX", arm, r)) and scores[(n, "BEX", arm, r)]["eligible"]]
        o_excs = [float((scores.get((n, opp, arm, r)) if (n, opp, arm, r) in scores else scores.get((n, opp, arm, 0)))["sum_excess_period_mlu"])
                  for r in reps
                  if (scores.get((n, opp, arm, r)) if (n, opp, arm, r) in scores else scores.get((n, opp, arm, 0)))
                  and (scores.get((n, opp, arm, r)) if (n, opp, arm, r) in scores else scores.get((n, opp, arm, 0)))["eligible"]]
        inst_records.append({
            "instance": n, "arm": arm, "opp": opp, "majority": maj,
            "rep_labels": rep_res, "is_flip": is_flip,
            "first_rank": sel.get("first_rank"), "delta_ticks": sel.get("delta_ticks"),
            "tier": sel.get("tier"), "rank1_backslide": bool(sel.get("rank1_backslide", False)),
            "avoided_overload": bool(sel.get("avoided_overload", False)),
            "created_overload": bool(sel.get("created_overload", False)),
            "bex_med_excess": float(np.median(b_excs)) if b_excs else None,
            "opp_med_excess": float(np.median(o_excs)) if o_excs else None,
        })
    summary = {
        "N": len(insts),
        **{k: agg_counts[k] for k in ("WIN", "TIE", "LOSS", "SELF_FAIL", "OTHER_FAIL", "BOTH_FAIL")},
        "per_rep": {str(r): dict(rep_counts[r]) for r in reps},
        "n_flips": len(flips),
        "n_rep0_differs_from_maj": sum(1 for x in flips if x["rep0_differs_from_majority"]),
        "rank1_backslide": sum(x["rank1_backslide"] for x in inst_records),
        "avoided_overload": sum(x["avoided_overload"] for x in inst_records),
        "created_overload": sum(x["created_overload"] for x in inst_records),
        **{f"{t}_{c}": sum(x["tier"] == t and x["majority"] == c for x in inst_records)
           for t in ("A", "B", "C") for c in ("WIN", "LOSS")},
        "sign_test": exact_sign_test(agg_counts["WIN"], agg_counts["LOSS"]),
        "flips": flips,
        "bex_med_excess_list": [x["bex_med_excess"] for x in inst_records if x["bex_med_excess"] is not None and x["opp_med_excess"] is not None],
        "opp_med_excess_list": [x["opp_med_excess"] for x in inst_records if x["bex_med_excess"] is not None and x["opp_med_excess"] is not None],
    }
    return inst_records, summary


def summarize_four_eyes_table(
    scores: dict, rows_map: dict, insts_all: list[str], cohorts: dict[str, list[str]],
    arms: list[int], methods: list[str], reps_for_arm: tuple[int, ...] = (0, 1, 2),
) -> tuple[list[dict], list[dict]]:
    table = []
    all_flips = []
    for m in methods:
        is_env = m in DERIVED_METHODS
        row_out = {
            "method": m,
            "kind": "envelope" if is_env else ("anchor" if m == "OR_DEFAULT" else "release"),
            "cost_mode": "sum_producers_serial" if is_env else "cold",
        }
        for arm in arms:
            reps = reps_for_arm if (m in ("BEX", *MULTI_SEED_METHODS) or is_env) else (0,)
            # Check raw cell availability
            bex_avail = [r for r in (0, 1, 2) if (insts_all[0], "BEX", arm, r) in scores]
            if not bex_avail:
                continue
            use_reps = tuple(r for r in bex_avail if r in (0, 1, 2))
            for cname, cinsts in cohorts.items():
                if not cinsts:
                    continue
                _, sm = pair_bex_vs(scores, cinsts, arm, m, use_reps)
                row_out[f"{cname}_{arm}_maj"] = f"{sm['WIN']}/{sm['TIE']}/{sm['LOSS']}"
                row_out[f"{cname}_{arm}_fail"] = sm["SELF_FAIL"] + sm["OTHER_FAIL"] + sm["BOTH_FAIL"]
                if cname == cohorts_primary_name(cohorts):
                    row_out[f"{cname}_{arm}_self_fail"] = sm["SELF_FAIL"]
                    row_out[f"{cname}_{arm}_other_fail"] = sm["OTHER_FAIL"]
                    row_out[f"{cname}_{arm}_both_fail"] = sm["BOTH_FAIL"]
                    row_out[f"{cname}_{arm}_r1bs"] = sm["rank1_backslide"]
                    row_out[f"{cname}_{arm}_ov_avoid"] = sm["avoided_overload"]
                    row_out[f"{cname}_{arm}_ov_create"] = sm["created_overload"]
                    row_out[f"{cname}_{arm}_A_W"] = sm["A_WIN"]
                    row_out[f"{cname}_{arm}_A_L"] = sm["A_LOSS"]
                    row_out[f"{cname}_{arm}_B_W"] = sm["B_WIN"]
                    row_out[f"{cname}_{arm}_B_L"] = sm["B_LOSS"]
                    row_out[f"{cname}_{arm}_C_W"] = sm["C_WIN"]
                    row_out[f"{cname}_{arm}_C_L"] = sm["C_LOSS"]
                    for r in use_reps:
                        rc = sm["per_rep"][str(r)]
                        row_out[f"{cname}_{arm}_rep{r}"] = f"{rc.get('WIN',0)}/{rc.get('TIE',0)}/{rc.get('LOSS',0)}"
                    all_flips.extend([dict(f, arm=arm) for f in sm["flips"]])
                    # Continuous metrics across primary cohort (rep=0 + median for multi-seed)
                    excs, dists, sats, walls, rsss, elig_cnt, ov_cnt = [], [], [], [], [], 0, 0
                    for n in cinsts:
                        sc0 = scores.get((n, m, arm, 0))
                        if sc0 is not None and sc0["eligible"]:
                            elig_cnt += 1
                            excs.append(float(sc0["sum_excess_period_mlu"]))
                            dists.append(int(sc0["sum_dist"]))
                            sats.append(int(sc0["max_budget_sat"] == 1))
                            ov_cnt += int(max(sc0["period_mlu"]) > 1)
                            if not is_env:
                                walls.append(sc0["total_ns"] / 1e9)
                                rsss.append(sc0["peak_rss_bytes"] / (1024 * 1024))
                        if is_env:
                            comp = ["SL1", "SL2", "SL3"] + (["SL3-Cpp"] if m == "BEST_SL_PLUS" else [])
                            sub = [scores.get((n, cm, arm, 0)) for cm in comp if scores.get((n, cm, arm, 0)) is not None]
                            if sub:
                                walls.append(sum(x["total_ns"] for x in sub) / 1e9)
                                rsss.append(max(x["peak_rss_bytes"] for x in sub) / (1024 * 1024))
                    row_out[f"elig_{arm}"] = elig_cnt
                    row_out[f"excess_sum_{arm}"] = round(sum(excs), 6) if excs else ""
                    row_out[f"sum_dist_{arm}"] = sum(dists) if dists else ""
                    row_out[f"saturated_{arm}"] = sum(sats) if sats else 0
                    row_out[f"overloaded_{arm}"] = ov_cnt
                    row_out[f"wall_s_{arm}"] = round(sum(walls), 3) if walls else ""
                    row_out[f"peak_MiB_{arm}"] = round(max(rsss), 2) if rsss else ""
        table.append(row_out)
    return table, all_flips


def cohorts_primary_name(cohorts: dict) -> str:
    return next(iter(cohorts.keys()))


def analyze_placebo_csv(path: Path, suite_name: str, budget_s: float) -> dict:
    rows = read_csv(path)
    if not rows:
        return {"status": "MISSING"}
    insts = sorted({r["instance"] for r in rows})
    by_k = {(r["instance"], r["mode"], int(r["probe_seed"])): r for r in rows}

    # Check manipulation gate directly from raw CSV
    orig_rows = [r for r in rows if r["mode"] == "BEX_ORIG"]
    orig_ss = sum(int(r["second_searches"]) for r in orig_rows)
    orig_blk = sum(int(r["blocked"]) for r in orig_rows)
    orig_ss_blk = orig_ss / orig_blk if orig_blk else 0.0

    per_mode = {}
    modes = sorted({r["mode"] for r in rows})
    for m in modes:
        sub = [r for r in rows if r["mode"] == m]
        n_seeds = len({int(r["probe_seed"]) for r in sub})
        ss = sum(int(r["second_searches"]) for r in sub)
        blk = sum(int(r["blocked"]) for r in sub)
        bs = sum(int(r["both_stuck"]) for r in sub)
        ind = sum(int(r["independent_second"]) for r in sub)
        jnt = sum(int(r["joint"]) for r in sub)
        nb_ov = sum(int(r["nonblock_partner_on_blocked"]) for r in sub)
        nb_hot = sum(int(r["nonblock_hot_picks"]) for r in sub)
        rp_fb = sum(int(r["rand_same_t_fallback"]) for r in sub)
        ext_skip = sum(int(r["extend_floor_skips"]) for r in sub)
        foc_skip = sum(int(r["focus_floor_skips"]) for r in sub)
        ss_blk = ss / blk if blk else 0.0
        exc_vals = [float(r["sum_excess_period_mlu"]) for r in sub if r.get("sum_excess_period_mlu") not in (None, "")]
        n_inst = len(insts)
        sum_mlu_per_seed = round(sum(float(r["sum_period_mlu"]) for r in sub) / n_seeds, 6) if n_seeds else 0.0
        per_inst_mlu = round(sum_mlu_per_seed / n_inst, 6) if n_inst else 0.0
        sum_exc_per_seed = round(sum(exc_vals) / n_seeds, 6) if exc_vals and n_seeds else None
        per_inst_exc = round(sum_exc_per_seed / n_inst, 6) if (sum_exc_per_seed is not None and n_inst) else None
        per_mode[m] = {
            "cells": len(sub), "seeds": n_seeds,
            "joint": jnt, "both_stuck": bs, "independent_second": ind,
            "ind_frac": round(ind / jnt, 4) if jnt else 0.0,
            "blocked": blk, "second_searches": ss,
            "bs_per_ss": round(bs / ss, 6) if ss else 0.0,
            "ss_per_blocked": round(ss_blk, 4),
            "ss_per_blocked_ratio_vs_orig": round(ss_blk / orig_ss_blk, 4) if orig_ss_blk else 0.0,
            "sum_across_instances_per_seed": {
                "sum_period_mlu": sum_mlu_per_seed,
                "sum_excess_period_mlu": sum_exc_per_seed,
            },
            "per_instance_mean": {
                "sum_period_mlu": per_inst_mlu,
                "sum_excess_period_mlu": per_inst_exc,
            },
            "nonblock_hot_picks": nb_hot,
            "nonblock_overlap": nb_ov,
            "nonblock_overlap_frac_of_ss": round(nb_ov / ss, 4) if ss else 0.0,
            "rand_same_t_fallback": rp_fb,
            "extend_floor_skips": ext_skip,
            "focus_floor_skips": foc_skip,
            "max_wall_s": round(max(float(r["wall_s"]) for r in sub), 5),
        }

    def pair_raw(left_m: str, right_m: str, field: str, seed_pairs: list[tuple[int, int]]) -> dict:
        maj_c, pool_c = Counter(), Counter()
        per_inst = {}
        for inst in insts:
            lbls = [by_k[(inst, right_m, rs)][field] for ls, rs in seed_pairs]
            for l in lbls:
                pool_c[l] += 1
            m_lbl = majority_vote(lbls)
            maj_c[m_lbl] += 1
            per_inst[inst] = {"majority": m_lbl, "seeds": lbls}
        st = exact_sign_test(maj_c["WIN"], maj_c["LOSS"])
        return {
            "left": left_m, "right": right_m, "field_used": field,
            "n_instances": len(insts),
            "majority_wtl": {k: maj_c[k] for k in ("WIN", "TIE", "LOSS")},
            "pooled_wtl": {k: pool_c[k] for k in ("WIN", "TIE", "LOSS")},
            "sign_test": st,
            "instances": per_inst,
        }

    pairs = {
        "ORIG_vs_1ST": pair_raw("BEX_ORIG", "BEX_ORIG", "mode_vs_1st", [(0, 0)]),
        "ORIG_vs_RC": pair_raw("BEX_ORIG", "RAND_CONTRIB_ON_BLOCKED", "orig_vs_mode", [(0, s) for s in (0, 1, 2)]),
        "ORIG_vs_NB": pair_raw("BEX_ORIG", "PURE_NONBLOCK_ARC", "orig_vs_mode", [(0, s) for s in (0, 1, 2)]),
        "ORIG_vs_RP": pair_raw("BEX_ORIG", "PURE_RAND_PARTNER_SAME_T", "orig_vs_mode", [(0, s) for s in (0, 1, 2)]),
        "RC_vs_NB": pair_raw("RAND_CONTRIB_ON_BLOCKED", "PURE_NONBLOCK_ARC", "rand_contrib_vs_mode", [(s, s) for s in (0, 1, 2)]),
        "RC_vs_RP": pair_raw("RAND_CONTRIB_ON_BLOCKED", "PURE_RAND_PARTNER_SAME_T", "rand_contrib_vs_mode", [(s, s) for s in (0, 1, 2)]),
        "RC_vs_1ST": pair_raw("RAND_CONTRIB_ON_BLOCKED", "RAND_CONTRIB_ON_BLOCKED", "mode_vs_1st", [(s, s) for s in (0, 1, 2)]),
        "NB_vs_1ST": pair_raw("PURE_NONBLOCK_ARC", "PURE_NONBLOCK_ARC", "mode_vs_1st", [(s, s) for s in (0, 1, 2)]),
        "RP_vs_1ST": pair_raw("PURE_RAND_PARTNER_SAME_T", "PURE_RAND_PARTNER_SAME_T", "mode_vs_1st", [(s, s) for s in (0, 1, 2)]),
    }
    if "BEX_NO_FLOOR_HEUR" in modes:
        pairs["ORIG_vs_NO_FLOOR_HEUR"] = pair_raw("BEX_ORIG", "BEX_NO_FLOOR_HEUR", "orig_vs_mode", [(0, 0)])
        pairs["NO_FLOOR_HEUR_vs_1ST"] = pair_raw("BEX_NO_FLOOR_HEUR", "BEX_NO_FLOOR_HEUR", "mode_vs_1st", [(0, 0)])

    # Holm-Bonferroni m=4 for Factor A (ORIG/RC vs NB/RP)
    fac_a_keys = ("ORIG_vs_NB", "ORIG_vs_RP", "RC_vs_NB", "RC_vs_RP")
    adj = holm_bonferroni({k: pairs[k]["sign_test"]["p_exact"] for k in fac_a_keys})
    for k in fac_a_keys:
        pairs[k]["sign_test"]["p_holm_m4"] = adj[k]

    # Class-6 check on instances where BEX_ORIG beats BEX_1ST
    o_beat_1 = [i for i in insts if by_k[(i, "BEX_ORIG", 0)]["mode_vs_1st"] == "WIN"]
    class6 = {}
    for key_nb, p_orig, p_rc in (("PURE_NONBLOCK_ARC", "ORIG_vs_NB", "RC_vs_NB"), ("PURE_RAND_PARTNER_SAME_T", "ORIG_vs_RP", "RC_vs_RP")):
        both_tb = [i for i in o_beat_1 if pairs[p_orig]["instances"][i]["majority"] == "WIN" and pairs[p_rc]["instances"][i]["majority"] == "WIN"]
        nb_tb_both = [i for i in o_beat_1 if pairs[p_orig]["instances"][i]["majority"] in ("TIE", "LOSS") and pairs[p_rc]["instances"][i]["majority"] in ("TIE", "LOSS")]
        class6[key_nb] = {
            "denom_orig_beats_1st": len(o_beat_1),
            "both_orig_and_rc_win": len(both_tb),
            "frac_both_win": round(len(both_tb) / len(o_beat_1), 4) if o_beat_1 else None,
            "placebo_ties_or_beats_both": len(nb_tb_both),
            "frac_placebo_ties_or_beats_both": round(len(nb_tb_both) / len(o_beat_1), 4) if o_beat_1 else None,
        }

    # Strip per-instance dict for clean JSON summary
    pairs_compact = {k: {kk: vv for kk, vv in v.items() if kk != "instances"} for k, v in pairs.items()}
    stoch = ("RAND_CONTRIB_ON_BLOCKED", "PURE_NONBLOCK_ARC", "PURE_RAND_PARTNER_SAME_T")
    manip = {
        "nonblock_hot_picks_zero": per_mode["PURE_NONBLOCK_ARC"]["nonblock_hot_picks"] == 0,
        "ss_per_blocked_ratios": {m: per_mode[m]["ss_per_blocked_ratio_vs_orig"] for m in stoch},
        "ss_per_blocked_all_in_085_115": all(0.85 <= per_mode[m]["ss_per_blocked_ratio_vs_orig"] <= 1.15 for m in stoch),
        "nonblock_overlap_frac": per_mode["PURE_NONBLOCK_ARC"]["nonblock_overlap_frac_of_ss"],
        "rand_same_t_fallback_total": per_mode["PURE_RAND_PARTNER_SAME_T"]["rand_same_t_fallback"],
        "wall_within_budget": max(float(r["wall_s"]) for r in rows) <= budget_s + 0.1,
    }
    out = {"suite": suite_name, "n_instances": len(insts), "manipulation_check": manip,
           "per_mode": per_mode, "pairwise": pairs_compact, "class6_check": class6}
    # FAIL-1 detail if BEX_NO_FLOOR_HEUR present
    if "BEX_NO_FLOOR_HEUR" in modes:
        f1 = []
        for i in insts:
            ro = by_k[(i, "BEX_ORIG", 0)]
            rn = by_k[(i, "BEX_NO_FLOOR_HEUR", 0)]
            f1.append({
                "instance": i,
                "orig_peak": int(ro["peak_tick"]),
                "no_floor_peak": int(rn["peak_tick"]),
                "peak_diff_orig_minus_nof": int(ro["peak_tick"]) - int(rn["peak_tick"]),
                "orig_vs_nof": rn["orig_vs_mode"],
                "orig_vs_nof_rank": int(rn["orig_vs_mode_rank"]),
                "orig_excess": float(ro["sum_excess_period_mlu"]) if ro.get("sum_excess_period_mlu") not in ("", None) else None,
                "no_floor_excess": float(rn["sum_excess_period_mlu"]) if rn.get("sum_excess_period_mlu") not in ("", None) else None,
                "extend_floor_skips": int(ro["extend_floor_skips"]),
                "focus_floor_skips": int(ro["focus_floor_skips"]),
            })
        out["fail1_no_floor_detail"] = f1
    return out


def main() -> int:
    rng = np.random.default_rng(BOOT_SEED)
    loader.STATS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- Batch 2: Reserved 16 ----------
    b2_rows = read_csv(loader.DATA_CSV / "batch2_runs_reserved16.csv")
    assert b2_rows, "batch2_runs_reserved16.csv missing!"
    scores_r16, rows_r16 = load_scored_map(b2_rows)
    scores_r16 = build_envelopes(scores_r16, list(loader.RESERVED_IDS), [10, 60])

    # Load heavy 300s if present
    b2h_rows = read_csv(loader.DATA_CSV / "batch2_runs_heavy300.csv")
    if b2h_rows:
        sh, rh = load_scored_map(b2h_rows)
        sh = build_envelopes(sh, list(loader.HEAVY_IDS), [300])
        scores_r16.update(sh)
        rows_r16.update(rh)

    cohorts_r16 = {
        "Reserved": list(loader.RESERVED_IDS),
        "Eval": list(loader.EVAL_IDS),
        "HeldOut": list(loader.HELD_IDS),
        "Strict": sorted(loader.ep.STRICT),
        "Reserved_without02": sorted(loader.ep.COHORTS["Reserved_without02"]),
        "Reserved_without12": sorted(loader.ep.COHORTS["Reserved_without12"]),
        "Reserved_without02_12": sorted(loader.ep.COHORTS["Reserved_without02_12"]),
        "Reserved_withoutD3": sorted(loader.ep.COHORTS["Reserved_withoutD3"]),
    }
    fe_methods = list(ALL_METHODS) + list(DERIVED_METHODS)
    fe_r16, flips_r16 = summarize_four_eyes_table(
        scores_r16, rows_r16, list(loader.RESERVED_IDS), cohorts_r16, [10, 60], fe_methods
    )
    if b2h_rows:
        fe_h, flips_h = summarize_four_eyes_table(
            scores_r16, rows_r16, list(loader.HEAVY_IDS), {"heavy300": list(loader.HEAVY_IDS)}, [300], fe_methods
        )
        by_m_h = {r["method"]: r for r in fe_h}
        for row in fe_r16:
            mh = by_m_h[row["method"]]
            for k, v in mh.items():
                if k not in ("method", "kind", "cost_mode"):
                    row[k] = v
        flips_r16.extend(flips_h)
    write_csv(loader.DATA_CSV / "four_eyes_reserved16.csv", fe_r16)
    write_csv(loader.DATA_CSV / "batch2_seed_flips.csv", flips_r16)

    # Primary confirmatory family m=6 (Holm-Bonferroni)
    primary_p = {}
    primary_res = {}
    for arm in (10, 60):
        for opp in CORE_OPPONENTS:
            k = f"BEX_vs_{opp}_{arm}s"
            _, sm = pair_bex_vs(scores_r16, list(loader.RESERVED_IDS), arm, opp, (0, 1, 2))
            sm["excess_paired_stats"] = paired_continuous_stats(
                sm.pop("opp_med_excess_list"), sm.pop("bex_med_excess_list"), f"sum_excess_period_mlu_{k}", rng
            )
            primary_res[k] = {kk: vv for kk, vv in sm.items() if kk != "flips"}
            primary_p[k] = sm["sign_test"]["p_exact"]
    p_holm_6 = holm_bonferroni(primary_p)
    for k, ph in p_holm_6.items():
        primary_res[k]["sign_test"]["p_holm_m6"] = ph
        primary_res[k]["reject_holm_005"] = bool(ph < 0.05 and primary_res[k]["WIN"] > primary_res[k]["LOSS"])

    # Sensitivity family m=2 (BEST_SL_PLUS)
    sens_p, sens_res = {}, {}
    for arm in (10, 60):
        k = f"BEX_vs_BEST_SL_PLUS_{arm}s"
        _, sm = pair_bex_vs(scores_r16, list(loader.RESERVED_IDS), arm, "BEST_SL_PLUS", (0, 1, 2))
        sm["excess_paired_stats"] = paired_continuous_stats(
            sm.pop("opp_med_excess_list"), sm.pop("bex_med_excess_list"), f"sum_excess_period_mlu_{k}", rng
        )
        sens_res[k] = {kk: vv for kk, vv in sm.items() if kk != "flips"}
        sens_p[k] = sm["sign_test"]["p_exact"]
    p_holm_2 = holm_bonferroni(sens_p)
    for k, ph in p_holm_2.items():
        sens_res[k]["sign_test"]["p_holm_m2"] = ph

    # Secondary all-opponent summaries (10s & 60s)
    sec_res = {}
    for arm in (10, 60):
        for opp in ALL_METHODS:
            if opp == "BEX":
                continue
            k = f"BEX_vs_{opp}_{arm}s"
            _, sm = pair_bex_vs(scores_r16, list(loader.RESERVED_IDS), arm, opp, (0, 1, 2))
            sm["excess_paired_stats"] = paired_continuous_stats(
                sm.pop("opp_med_excess_list"), sm.pop("bex_med_excess_list"), f"sum_excess_period_mlu_{k}", rng
            )
            sec_res[k] = {kk: vv for kk, vv in sm.items() if kk != "flips"}

    # Cohort breakdowns (descriptive) for core 3 + BEST_SL_PLUS
    cohort_res = {}
    for cname, cinsts in cohorts_r16.items():
        cohort_res[cname] = {}
        for arm in (10, 60):
            for opp in (*CORE_OPPONENTS, "BEST_SL_PLUS", "SL2"):
                _, sm = pair_bex_vs(scores_r16, cinsts, arm, opp, (0, 1, 2))
                cohort_res[cname][f"{opp}_{arm}s"] = {
                    "W": sm["WIN"], "T": sm["TIE"], "L": sm["LOSS"],
                    "SELF_FAIL": sm["SELF_FAIL"], "OTHER_FAIL": sm["OTHER_FAIL"], "BOTH_FAIL": sm["BOTH_FAIL"],
                    "r1bs": sm["rank1_backslide"], "p_exact": sm["sign_test"]["p_exact"],
                    "cp_ci95": sm["sign_test"]["cp_ci95"],
                }

    # Heavy 300s paired summary
    heavy_res = {}
    if b2h_rows:
        for opp in ("SL3-Cpp", "BEX-1stOnly", "BEST_SL", "BEST_SL_PLUS", "SL2", "SL3", "T2_TCG_Diag", "T3_SR_CGP", "SRLS", "SL1", "BEX_0", "BEX-NoCert", "OR_DEFAULT"):
            _, sm = pair_bex_vs(scores_r16, list(loader.HEAVY_IDS), 300, opp, (0, 1, 2))
            heavy_res[opp] = {kk: vv for kk, vv in sm.items() if kk not in ("flips", "bex_med_excess_list", "opp_med_excess_list")}

    # Sprint Eval 10 comparison (non-isochronous / different checker)
    sprint_eval = {"setA-02": 903074, "setA-04": 581237, "setA-06": 98591, "setA-08": 318903, "setA-10": 71739,
                   "setA-12": 879872, "setA-14": 517621, "setA-16": 44262, "setA-18": 999998, "setA-20": 991312}
    sprint_rows = []
    for n in loader.EVAL_IDS:
        sp = sprint_eval[n]
        r_out = {"instance": n, "sprint_best_ticks": sp, "note": "non-isochronous external 53-team reference"}
        for arm in (10, 60):
            b0 = scores_r16[(n, "BEX", arm, 0)]
            sl2 = scores_r16[(n, "SL2", arm, 0)]
            cpp0 = scores_r16[(n, "SL3-Cpp", arm, 0)]
            r_out[f"BEX_{arm}_t1"] = b0["rank_ticks"][1] if b0 else ""
            r_out[f"BEX_{arm}_gap"] = (b0["rank_ticks"][1] - sp) if b0 else ""
            r_out[f"SL2_{arm}_gap"] = (sl2["rank_ticks"][1] - sp) if sl2 else ""
            r_out[f"SL3Cpp_{arm}_gap"] = (cpp0["rank_ticks"][1] - sp) if cpp0 else ""
        sprint_rows.append(r_out)
    write_csv(loader.DATA_CSV / "batch2_sprint_eval10.csv", sprint_rows)

    # SL2 timing dispersion
    sl2t_rows = read_csv(loader.DATA_CSV / "batch2_sl2_timing.csv")
    sl2_timing_summary = {}
    if sl2t_rows:
        for arm in (10, 60):
            cvs = []
            id_matches = 0
            for n in loader.HELD_IDS:
                s0 = scores_r16[(n, "SL2", arm, 0)]
                r_all = [r for r in sl2t_rows if r["instance"] == n and int(r["limit_s"]) == arm]
                ws = [s0["total_ns"] / 1e9] + [int(r["total_ns"]) / 1e9 for r in r_all]
                cv = (np.std(ws, ddof=1) / np.mean(ws) * 100.0) if np.mean(ws) > 0 else 0.0
                cvs.append(float(cv))
                ok = all((getscore(loader.JUDGEMENTS / r["run_id"])["lex_ticks"] == s0["lex_ticks"]) for r in r_all)
                id_matches += int(ok)
            sl2_timing_summary[f"{arm}s"] = {"n": len(loader.HELD_IDS), "identical_solution_count": id_matches,
                                             "mean_wall_cv_pct": round(float(np.mean(cvs)), 3), "max_wall_cv_pct": round(float(np.max(cvs)), 3)}

    # Auxiliary 8t single-table (HeldOut 6, strictly separate from 1t main)
    aux8_rows = read_csv(loader.DATA_CSV / "batch2_aux_8t.csv")
    aux8_summary = {}
    if aux8_rows:
        s8, _ = load_scored_map(aux8_rows)
        for arm in (10, 60):
            aux8_summary[f"{arm}s"] = {}
            for opp in ("T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "SL3-Cpp"):
                c = Counter()
                for n in loader.HELD_IDS:
                    b = s8.get((n, "BEX", arm, 0))
                    o = s8.get((n, opp, arm, 0))
                    c[ep.paired(b, o)["result"]] += 1
                aux8_summary[f"{arm}s"][opp] = {k: c[k] for k in ("WIN", "TIE", "LOSS", "SELF_FAIL", "OTHER_FAIL", "BOTH_FAIL")}

    # EMPIRICAL_CIRCUIT_BREAKER check (strictly per V1.0 stats/analysis_plan.md §8)
    bex_self_fail_10 = sum(1 for n in loader.RESERVED_IDS for r in (0, 1, 2) if not (scores_r16[(n, "BEX", 10, r)] and scores_r16[(n, "BEX", 10, r)]["eligible"]))
    bex_self_fail_60 = sum(1 for n in loader.RESERVED_IDS for r in (0, 1, 2) if not (scores_r16[(n, "BEX", 60, r)] and scores_r16[(n, "BEX", 60, r)]["eligible"]))
    cb_reasons = []
    if bex_self_fail_10 > 0 or bex_self_fail_60 > 0:
        cb_reasons.append(f"BEX ineligible/SELF_FAIL cells: 10s={bex_self_fail_10}, 60s={bex_self_fail_60}")
    if not (primary_res["BEX_vs_BEX-1stOnly_10s"]["WIN"] > primary_res["BEX_vs_BEX-1stOnly_10s"]["LOSS"]):
        cb_reasons.append("BEX fails WIN>LOSS vs BEX-1stOnly at 10s")
    if not (primary_res["BEX_vs_BEX-1stOnly_60s"]["WIN"] > primary_res["BEX_vs_BEX-1stOnly_60s"]["LOSS"]):
        cb_reasons.append("BEX fails WIN>LOSS vs BEX-1stOnly at 60s")
    if not (primary_res["BEX_vs_SL3-Cpp_10s"]["WIN"] > primary_res["BEX_vs_SL3-Cpp_10s"]["LOSS"]) and \
       not (primary_res["BEX_vs_SL3-Cpp_60s"]["WIN"] > primary_res["BEX_vs_SL3-Cpp_60s"]["LOSS"]):
        cb_reasons.append("BEX fails WIN>LOSS vs SL3-Cpp in BOTH 10s and 60s")
    if not (primary_res["BEX_vs_BEST_SL_10s"]["WIN"] > primary_res["BEX_vs_BEST_SL_10s"]["LOSS"]) and \
       not (primary_res["BEX_vs_BEST_SL_60s"]["WIN"] > primary_res["BEX_vs_BEST_SL_60s"]["LOSS"]):
        cb_reasons.append("BEX fails WIN>LOSS vs BEST_SL in BOTH 10s and 60s")

    # Edit ratio vs SL2 & SL3-Cpp + Pareto non-dominated count (lex / sum_dist / wall_s)
    edit_ratios = {}
    pareto_cnt = {}
    for arm in (10, 60):
        b_d = sum(scores_r16[(n, "BEX", arm, 0)]["sum_dist"] for n in loader.RESERVED_IDS if scores_r16[(n, "BEX", arm, 0)])
        sl2_d = sum(scores_r16[(n, "SL2", arm, 0)]["sum_dist"] for n in loader.RESERVED_IDS if scores_r16[(n, "SL2", arm, 0)])
        cpp_d = sum(scores_r16[(n, "SL3-Cpp", arm, 0)]["sum_dist"] for n in loader.RESERVED_IDS if scores_r16[(n, "SL3-Cpp", arm, 0)])
        edit_ratios[f"{arm}s"] = {
            "BEX_sum_dist": b_d, "SL2_sum_dist": sl2_d, "SL3Cpp_sum_dist": cpp_d,
            "BEX_over_SL2": round(b_d / sl2_d, 3) if sl2_d else None,
            "BEX_over_SL3Cpp": round(b_d / cpp_d, 3) if cpp_d else None,
        }
        nd = 0
        for n in loader.RESERVED_IDS:
            b = scores_r16[(n, "BEX", arm, 0)]
            dominated = False
            for m in ALL_METHODS:
                if m == "BEX":
                    continue
                o = scores_r16[(n, m, arm, 0)]
                if o and o["eligible"] and b and b["eligible"]:
                    c = ep.compare(o["lex_ticks"], b["lex_ticks"])["result"]
                    o_le = (c in ("WIN", "TIE")) and (o["sum_dist"] <= b["sum_dist"]) and (o["total_ns"] <= b["total_ns"])
                    o_lt = (c == "WIN") or (o["sum_dist"] < b["sum_dist"]) or (o["total_ns"] < b["total_ns"])
                    if o_le and o_lt:
                        dominated = True
                        break
            if not dominated:
                nd += 1
        pareto_cnt[f"{arm}s"] = nd

    b2_stats = {
        "protocol_version": "V1.0 (Frozen)",
        "primary_family_m6": primary_res,
        "sensitivity_best_sl_plus_m2": sens_res,
        "secondary_all_opponents": sec_res,
        "cohorts_descriptive": cohort_res,
        "heavy_300s": heavy_res,
        "edit_ratios_rep0": edit_ratios,
        "bex_3d_pareto_nondominated_out_of_16": pareto_cnt,
        "sl2_timing_dispersion": sl2_timing_summary,
        "aux_8t_heldout6": aux8_summary,
        "empirical_circuit_breaker": {"triggered": bool(cb_reasons), "reasons": cb_reasons},
    }
    loader.dump(loader.STATS_DIR / "batch2_stats.json", b2_stats, exclusive=False)

    # ---------- ALL 32 descriptive panorama (strictly non-confirmatory) ----------
    all32_rows = []
    fe_dev = read_csv(ROOT / "stage2_method/experiments/results/four_eyes.csv")
    dev_map = {r["method"]: r for r in fe_dev}
    for row in fe_r16:
        m = row["method"]
        dm = dev_map.get(m, {})
        def add_wtl(a, b):
            if not a or not b:
                return ""
            xa, xb = list(map(int, a.split("/"))), list(map(int, b.split("/")))
            return f"{xa[0]+xb[0]}/{xa[1]+xb[1]}/{xa[2]+xb[2]}"
        all32_rows.append({
            "method": m,
            "kind": row["kind"],
            "note": "DESCRIPTIVE_ONLY_MIXES_DEV16_AND_RESERVED16",
            "Dev16_10_rep0": dm.get("Dev_10", ""),
            "Res16_10_maj3": row.get("Reserved_10_maj", ""),
            "ALL32_10_combined": add_wtl(dm.get("Dev_10", ""), row.get("Reserved_10_maj", "")),
            "Dev16_60_rep0": dm.get("Dev_60", ""),
            "Res16_60_maj3": row.get("Reserved_60_maj", ""),
            "ALL32_60_combined": add_wtl(dm.get("Dev_60", ""), row.get("Reserved_60_maj", "")),
        })
    write_csv(loader.DATA_CSV / "four_eyes_all32.csv", all32_rows)

    # ---------- Batch 1 stats (motivation validation on Reserved 16) ----------
    mot_rows = read_csv(loader.DATA_CSV / "batch1_motivation_reserved16.csv")
    b1_stats = {"n_instances": len(mot_rows), "split": "Reserved 16 (validation, separated from Dev 16 discovery)"}
    if mot_rows:
        for col in ("OR_DEFAULT_excess", "T2_excess", "T3_excess", "SRLS_excess", "BEX_0_excess", "BEX_excess", "BEX_inf_excess", "zero_entry_frac", "BEX_pin_fraction"):
            vals = [float(r[col]) for r in mot_rows if r.get(col) not in ("", None)]
            if vals:
                b1_stats[col] = {
                    "n": len(vals), "median": float(np.median(vals)), "mean": float(np.mean(vals)),
                    "min": float(np.min(vals)), "max": float(np.max(vals)),
                    "q25": float(np.percentile(vals, 25)), "q75": float(np.percentile(vals, 75)),
                }
        for col in ("OR_DEFAULT_overloaded", "T2_overloaded", "T3_overloaded", "SRLS_overloaded", "BEX_overloaded"):
            b1_stats[col + "_count"] = sum(int(r[col]) for r in mot_rows)
        b1_stats["zero_entry_gt_20pct_instances"] = [r["instance"] for r in mot_rows if float(r["zero_entry_frac"]) >= 0.20]
    loader.dump(loader.STATS_DIR / "batch1_stats.json", b1_stats, exclusive=False)

    # ---------- Batch 3 stats (placebo R16 + corridor36 + budget/cert) ----------
    b3_stats = {
        "reserved16_placebo": analyze_placebo_csv(loader.DATA_CSV / "batch3_placebo_reserved16.csv", "reserved16", 10.0),
        "corridor36_placebo": analyze_placebo_csv(loader.DATA_CSV / "batch3_placebo_corridor36.csv", "corridor36", 1.0),
    }
    b3_inf_rows = read_csv(loader.DATA_CSV / "batch3_bex_inf.csv")
    if b3_inf_rows:
        s_inf, _ = load_scored_map(b3_inf_rows)
        bc_rows = []
        bud_summary = {}
        for arm in (10, 60):
            c_0, c_inf, c_nc = Counter(), Counter(), Counter()
            exc_b, exc_0, exc_inf, exc_nc = [], [], [], []
            for n in loader.RESERVED_IDS:
                b = scores_r16[(n, "BEX", arm, 0)]
                b0 = scores_r16[(n, "BEX_0", arm, 0)]
                bnc = scores_r16[(n, "BEX-NoCert", arm, 0)]
                bi = s_inf.get((n, "BEX_inf", arm, 0))
                r_vs0 = ep.compare(b["lex_ticks"], b0["lex_ticks"]) if (b and b0) else {"result": "NA"}
                r_vsnc = ep.compare(b["lex_ticks"], bnc["lex_ticks"]) if (b and bnc) else {"result": "NA"}
                r_vsinf = ep.compare(b["lex_ticks"], bi["lex_ticks"]) if (b and bi) else {"result": "NA"}
                c_0[r_vs0["result"]] += 1
                c_nc[r_vsnc["result"]] += 1
                c_inf[r_vsinf["result"]] += 1
                exc_b.append(float(b["sum_excess_period_mlu"]))
                exc_0.append(float(b0["sum_excess_period_mlu"]))
                exc_nc.append(float(bnc["sum_excess_period_mlu"]))
                exc_inf.append(float(bi["sum_excess_period_mlu"]))
                bc_rows.append({
                    "instance": n, "limit_s": arm,
                    "BEX_0_excess": float(b0["sum_excess_period_mlu"]),
                    "BEX_excess": float(b["sum_excess_period_mlu"]),
                    "BEX_inf_excess": float(bi["sum_excess_period_mlu"]),
                    "BEX_NoCert_excess": float(bnc["sum_excess_period_mlu"]),
                    "BEX_sum_dist": b["sum_dist"], "BEX_inf_sum_dist": bi["sum_dist"],
                    "BEX_NoCert_sum_dist": bnc["sum_dist"],
                    "BEX_vs_BEX_0": r_vs0["result"],
                    "BEX_vs_BEX_inf": r_vsinf["result"],
                    "BEX_vs_BEX_NoCert": r_vsnc["result"],
                    "BEX_vs_BEX_inf_r1_diff": (bi["rank_ticks"][1] - b["rank_ticks"][1]) if (b and bi) else "",
                })
            bud_summary[f"{arm}s"] = {
                "BEX_vs_BEX_0": dict(c_0),
                "BEX_vs_BEX_inf_note": "direct ep.compare(); BEX_inf is budget-relaxed counterfactual, NOT unproven LB",
                "BEX_vs_BEX_inf": dict(c_inf),
                "BEX_vs_BEX_NoCert": dict(c_nc),
                "excess_BEX_vs_BEX_0": paired_continuous_stats(exc_0, exc_b, f"excess_BEX_0_minus_BEX_{arm}s", rng),
                "excess_BEX_vs_BEX_inf": paired_continuous_stats(exc_inf, exc_b, f"excess_BEX_inf_minus_BEX_{arm}s", rng),
                "excess_BEX_vs_BEX_NoCert": paired_continuous_stats(exc_nc, exc_b, f"excess_BEX_NoCert_minus_BEX_{arm}s", rng),
            }
        write_csv(loader.DATA_CSV / "batch3_budget_cert_reserved16.csv", bc_rows)
        b3_stats["budget_and_cert"] = bud_summary
    loader.dump(loader.STATS_DIR / "batch3_stats.json", b3_stats, exclusive=False)

    # ---------- Batch 4 stats (ALL 32 empirical scaling + external gap) ----------
    sc_rows = read_csv(loader.DATA_CSV / "batch4_scaling_all32.csv")
    scaling_fits = {}
    if sc_rows:
        for m in ("BEX", "SL3-Cpp", "SL2", "T2_TCG_Diag", "T3_SR_CGP"):
            sub = [r for r in sc_rows if r["method"] == m and int(r["limit_s"]) == 60 and int(r["strict"]) == 1]
            if len(sub) < 6:
                continue
            Ns = np.array([float(r["N"]) for r in sub], dtype=np.float64)
            fits_m = {"n_instances": len(sub), "note": "empirical log-log OLS T(N)=a*N^b across ALL 32 (non-asymptotic, NOT worst-case proof)"}
            for col in ("ecmp_ns", "reduction_ns", "solve_ns", "output_ns", "elapsed_ns", "peak_rss_bytes"):
                ys = np.array([max(1.0, float(r[col])) for r in sub], dtype=np.float64)
                lx, ly = np.log(Ns), np.log(ys)
                lr = sp_stats.linregress(lx, ly)
                t_crit = float(sp_stats.t.ppf(0.975, len(lx) - 2))
                fits_m[col] = {
                    "exponent_b": float(lr.slope),
                    "b_ci95": [float(lr.slope - t_crit * lr.stderr), float(lr.slope + t_crit * lr.stderr)],
                    "intercept_log_a": float(lr.intercept),
                    "r_squared": float(lr.rvalue ** 2),
                    "p_value": float(lr.pvalue),
                }
            scaling_fits[m] = fits_m
    ext_rows = read_csv(loader.DATA_CSV / "batch4_external_screening_log.csv")
    b4_stats = {
        "external_maintenance_audit": {
            "sources_screened": len(ext_rows),
            "contract_valid_instances": sum(int(r["n_valid_instances"]) for r in ext_rows),
            "status": "INCONCLUSIVE_EVIDENCE_GAP" if sum(int(r["n_valid_instances"]) for r in ext_rows) < 10 else "READY",
            "rule": "math_model.md §9.2 #4: <10 valid real tickets -> zero fabrication, pause external extrapolation",
        },
        "empirical_scaling_all32_60s": scaling_fits,
    }
    loader.dump(loader.STATS_DIR / "batch4_stats.json", b4_stats, exclusive=False)

    print("=== STAGE 4 STATS SUMMARY ===")
    print("CIRCUIT BREAKER:", b2_stats["empirical_circuit_breaker"])
    for k, v in primary_res.items():
        st = v["sign_test"]
        print(f"  {k:28s}: {v['WIN']}/{v['TIE']}/{v['LOSS']} (fail={v['SELF_FAIL']+v['OTHER_FAIL']+v['BOTH_FAIL']}) "
              f"r1bs={v['rank1_backslide']} p={st['p_exact']:.5f} p_holm={st['p_holm_m6']:.5f} rej={v['reject_holm_005']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
