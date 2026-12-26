# Stage 4 Statistical Analysis Plan (`V1.0 (Frozen)`)

> **Version**: `V1.0 (Frozen)` · **Freeze Date**: `2026-12-24` · **Branch**: `p12/tasr-04-formal`
> **Aligned Standards**: `Protocol v1.0` (`01_problem_and_protocol/eval_protocol.py`), `stage2_method/validation/power.md`, Playbook `E2`, and `nature-statistics`.
> **Blind-Lock Guarantee**: Frozen **before** reading any `Reserved 16` (`Eval 10 + HeldOut 6`) instance or external maintenance record. No post-hoc changes to test families, α, SESOI, denominators, tie rules, or `Worst-Group` definitions are permitted.

---

## 1. Primary & Secondary Endpoints and SESOI

1. **Primary Endpoint (Lexicographic Vector Comparison)**:
   - Exact descending 6-decimal-place half-even integer tick vector $L(P) = \operatorname{sort}_\downarrow(Q(u_a(P)))$ across all $N = mT$ arc–period coordinates (including offline/failed arcs as `0` and preserving all duplicates), evaluated by frozen `eval_protocol.compare()`.
   - Binary/trinary paired outcome per independent instance: `WIN` (first differing rank has $L_{\text{BEX}}(r) < L_{\text{opp}}(r)$), `TIE` (identical vectors), `LOSS` ($L_{\text{BEX}}(r) > L_{\text{opp}}(r)$), plus procedural failure categories `SELF_FAIL`, `OTHER_FAIL`, `BOTH_FAIL`.
   - **Within-instance 3-seed aggregation (`FAIL-4` hard rule)**: For multi-seed methods (`BEX, BEX-1stOnly, SL3-Cpp, SL3, SRLS`, and Batch 3 `RC, NB, RP`), each instance runs `rep ∈ {0, 1, 2}`. The primary instance-level outcome is the **3-seed majority vote** across paired `(rep, rep)` comparisons (`W > L → WIN`, `L > W → LOSS`, `W == L → TIE`; if failures occur, fail-majority or explicit split-state `MIXED_FAIL` is kept in denominator and itemized—never dropped!). All individual `rep=0/1/2` distributions and flips are published verbatim.
   - **Practical Tier at First Difference (SESOI-equivalent categorical guard)**:
     - `Tier A` (congestion-critical): $\max(u_{\text{left}}, u_{\text{right}}) \ge 0.80$ (`800,000` ticks);
     - `Tier B` (moderate-load material): $0.15 \le \max < 0.80$ and $|\Delta| \ge 0.01$ (`10,000` ticks);
     - `Tier C` (deep-tail or small magnitude): all other differences.
     *(C-tier wins MUST NOT be framed as congestion relief.)*
2. **Continuous Primary-Companion Endpoint (`sum_excess_period_mlu`)**:
   - $\mathrm{Excess}(P) = \sum_{t=0}^{T-1} \max(0, M_t(P) - B_t^{\mathrm{MCF}})$ using **unrounded** rational loads and independently certified per-period physical MCF dual lower bounds (width `<= 1e-7`).
   - **SESOI (Smallest Effect Size of Interest)**: **`0.01`** cumulative period-MLU excess units (paired difference `opp − BEX > 0` favors `BEX`).
3. **Secondary Endpoints & Guardrails**:
   - `rank1_backslide` (count of instances where `BEX` Rank-1 tick > opponent Rank-1 tick; zero-regression promise requires `0`);
   - `avoided_overload` / `created_overload` (unquantized $\max_t M_t > 1 \to \le 1$ and reverse);
   - `peak_decimal` ($\max_t M_t$), `Top-{1,2,5,10,14,20,37,100}` ticks;
   - `sum_dist` ($\sum_t C_t$), `max_budget_sat` ($\max_t C_t / \kappa_t$), `zero_vol_budget_sum` ($Z = Z_{\text{perm}} + Z_{\text{temp}}$, hard eligibility gate $Z=0$);
   - Cold-start `elapsed_ns` (and `wall_s`), disjoint stage timings (`startup, input, ecmp, reduction, solve, output, exit`), `cpu_ns`, `peak_rss_bytes` (10ms tree polling).

---

## 2. Hierarchical Data Structure & Experimental Units

| Level | Entity | Role | Rule |
| :---: | :--- | :--- | :--- |
| 1 | Complete Problem Instance (`Reserved 16`: `K=16`; `Eval`: `10`; `HeldOut`: `6`; `Strict`: `6`) | **Independent Experimental Unit (`n`)** | All hypothesis tests & CIs operate at Level 1. |
| 2 | Budget Arm (`10s, 60s, 300s`) × Thread Envelope (`1t, 8t`) | Repeated condition factor | Reported separately per arm/envelope; never pooled to multiply `n`. |
| 3 | Seed / Replicate (`rep ∈ {0, 1, 2}`) | Within-instance technical replicate | Collapsed per instance (majority vote for W/T/L; median of 3 paired differences for continuous metrics). **Never pooled as independent samples.** |

- **`ALL 32` Panorama**: Merges `Dev 16` (`Tier-R1` from `02B`) with `Reserved 16` (`04A`). **Strictly descriptive** due to prior `Dev 16` exposure; never mixed into blind confirmatory p-values.
- **Exposure Sub-Cohorts** (reported descriptively alongside `Reserved 16`): `Eval 10`, `HeldOut 6`, `Reserved_without02 (15)`, `Reserved_without12 (15)`, `Reserved_without02_12 (14)`, `Reserved_withoutD3 (7)`, `Strict 6` (`A08, A12, A18, B04, B06, B08`).

---

## 3. Statistical Hypothesis Tests & Matching Rules

1. **Primary Confirmatory Family (`m = 6`, `Reserved 16`, `1t`, 3-seed majority vote)**:
   - Hypotheses: `BEX` vs `{SL3-Cpp, BEX-1stOnly, BEST_SL}` × `{10s, 60s}` (6 comparisons).
   - Test: **Exact two-sided binomial sign test** (`scipy.stats.binomtest(wins, wins + losses, p=0.5, alternative='two-sided')`) on non-tie eligible paired instances ($n_{\text{nt}} = W + L$). Ties and procedural failures are **explicitly disclosed** outside $n_{\text{nt}}$ and inside full denominator $K=16$.
   - Directionality rule: reject $H_0$ in favor of `BEX` only when `p_holm < 0.05` AND `wins > losses` (and report failure counts separately).
   - **Never interpret $p > 0.05$ as equivalence or "no difference."** Equivalence/non-inferiority is NOT claimed in this study (if cited, requires pre-specified TOST bounds, which are not enabled here).
2. **Secondary Sensitivity Comparisons**:
   - `BEX` vs `BEST_SL_PLUS` (`SL1/SL2/SL3/SL3-Cpp`) at `10s` and `60s` (`m = 2`, Holm-Bonferroni reported separately).
   - All remaining individual baselines (`OR_DEFAULT, T2_TCG_Diag, T3_SR_CGP, SRLS, SL1, SL2, SL3, BEX_0, BEX-NoCert`): exact two-sided sign test reported unadjusted with explicit label "secondary/descriptive."
3. **Continuous Paired Metric Tests** (`sum_excess_period_mlu`, `sum_dist`, `elapsed_ns`, `peak_rss_bytes`):
   - Test: **Exact two-sided Wilcoxon signed-rank test** (`scipy.stats.wilcoxon(..., zero_method='wilcox', method='exact')` on non-zero paired differences; asymptotic fallback noted only if ties prevent exact computation).
   - **Paired Effect Size (NEVER unpaired Cohen's d on paired data)**:
     - **Exact Hodges–Lehmann pseudomedian** of paired differences $\Delta_i = y_{\text{opp}, i} - y_{\text{BEX}, i}$ (median of all Walsh averages $(\Delta_i + \Delta_j)/2$ for $i \le j$);
     - **Paired rank-biserial correlation** $r_{\mathrm{rb}} = (W^+ - W^-) / (W^+ + W^-)$;
     - **Median and mean paired difference** with sign convention explicitly stated (`> 0` means `BEX` has smaller/better excess, edit, or runtime).
4. **Batch 3 Confirmatory Mechanism Family (`m = 4`, `Reserved 16`, `10s 1t`, `EXP-S4-B3-PLACEBO-R16`)**:
   - Factor A causal targeting tests: `BEX_ORIG vs PURE_NONBLOCK_ARC (NB)`, `BEX_ORIG vs PURE_RAND_PARTNER_SAME_T (RP)`, `RAND_CONTRIB_ON_BLOCKED (RC) vs NB`, `RC vs RP` (each via 3-seed majority vote per instance, exact two-sided binomial sign test, Holm-Bonferroni `m = 4` at `α = 0.05`).
   - Factor B ranking heuristic check: `BEX_ORIG vs RC` (reported separately with exact sign test, `bs/ss`, and `sum_excess_period_mlu` paired difference — honestly framed as heuristic, not core Factor A claim).
   - `corridor36` zero-overlap check: same pairwise tests + Stage 3 `Class-6` criterion (`>= 50%` tie-or-beat by `ORIG` AND `RC` on instances where `ORIG` beats `1ST`) and `>= 75%` non-tie majority threshold, computed **strictly from raw CSV** (`orig_vs_mode`, `rand_contrib_vs_mode`, `mode_vs_1st`).
   - `FAIL-1` check: `BEX_ORIG vs BEX_NO_FLOOR_HEUR` on `Reserved 16` (`Rank-1` tick diff + `sum_excess_period_mlu` diff).

---

## 4. Confidence & Uncertainty Intervals

- **Conditional Win Rate** $W / (W + L)$: Exact **Clopper–Pearson 95% two-sided CI** (`scipy.stats.beta.ppf`).
- **Paired Continuous Differences (`Hodges–Lehmann`, median, mean)** and **Tail Quantiles (P95 / max)**: Non-parametric paired bootstrap with **`B = 10,000` resamples**, fixed RNG seed **`20261224`**, percentile 95% CI, explicitly reporting sample size `n` (note: on `K=16`, P95 is essentially the top 1–2 order statistics; we always report exact `n` and exact max alongside P95!).
- **No Unpaired Overlap Reasoning**: Never declare superiority/inferiority from overlapping marginal error bars; all inferences use within-instance paired differences.

---

## 5. Multiplicity Control

- **Primary Confirmatory Family**: Holm-Bonferroni step-down procedure across `m = 6` comparisons (`BEX` vs `{SL3-Cpp, BEX-1stOnly, BEST_SL}` × `{10s, 60s}` on `Reserved 16`), family-wise error rate $\alpha = 0.05$.
- **Batch 3 Mechanism Family**: Separate Holm-Bonferroni across `m = 4` Factor A causal placebo comparisons on `Reserved 16`, $\alpha = 0.05$.
- **Sensitivity Family**: Separate Holm-Bonferroni across `m = 2` (`BEST_SL_PLUS`, `10s/60s`).
- Exact raw `p` and Holm-adjusted `p_holm` are reported side-by-side (never stars-only).

---

## 6. Six-Category `Timeout / OOM / N/A` Anti-Survivorship Rule

Every scheduled cell MUST remain in the denominator (`K = 16` for `Reserved 16`, `704` total in `Batch 2 Core`), categorized explicitly as:
1. **Structural `N/A`**: Mathematically undefined only (e.g., quantile over `0` completed eligible runs, or non-tie win rate when `W + L = 0`, or `gap_to_sprint` on `setB` where no official Sprint vector exists). Always paired with the explicit `eligible_count = 0` fact.
2. **`TIMEOUT` (no timely witness)**: Retained as `SELF_FAIL / OTHER_FAIL / BOTH_FAIL`; deadline cap `limit_s` retained in completion/censoring tables. (Note: `TIMEOUT` *with* an earlier sealed timely witness enters scoring per `Protocol v1.0` with its exit timeout disclosed separately.)
3. **`OOM` (`peak_rss > 32 GiB`)**: Retained as failure in denominator with peak RSS logged.
4. **`NO_WITNESS` / `CRASH` / `INVALID` / `fallback=True` / `Z > 0`**: Retained as failure in strict denominator (`eligible=False`); an auxiliary `unrestricted` sensitivity ignoring `Z=0` is reported separately per `Protocol v1.0` without replacing strict results.
5. **Instrument / Environment Fault**: Documented with explicit amendment entry (`V1.1`) before any rerun; never silently overwritten.
6. **Valid Eligible Completion**: Conditional continuous metrics reported **alongside** completion/eligibility rate (`eligible / K`).

---

## 7. Sample Planning, Power Boundaries & Pre-Frozen `Worst-Group` Rules

- **Power & Attainability** (inherited verbatim from `stage2_method/validation/power.md`):
  - For $K = 16, m = 6, \alpha = 0.05$ with 0 ties: $p_{\min} = 2^{-15} \approx 3.05\times 10^{-5}$, Holm step-1 cutoff `0.05/6 = 0.00833`, requiring **`>= 14 / 16` wins** (at true non-tie win probability $q = 0.80$, correct-direction power = **`0.3518`**; $q = 0.90 \to 0.7893$; for 80% power requires $q \ge 0.9025$).
  - For `Strict 6` ($K = 6$): $p_{\min} = 1/32 = 0.03125 > 0.05/6 = 0.00833$, **mathematically unreachable** at Holm step 1 even with `6/0/0`. Pre-designated **descriptive only**.
  - For `External 12` (if found): requires `>= 11 / 12` wins with 0 ties (`q=0.80` power `0.2749`).
- **Pre-Frozen `Worst-Group` Slices** (selected before reading any blind data):
  1. `Strict 6` (`setA-08, setA-12, setA-18, setB-04, setB-06, setB-08`) — lowest historical exposure;
  2. `HeldOut 6` (`setB-02, setB-04, setB-06, setB-08, setB-10, setB-12`) — full 12-period large-scale networks;
  3. High-scale / high-zero stress subset (`setB-10`: 811 nodes, 15k demands, 20.7% zero; `setB-12`: 1,263 nodes, 15k demands, 69.4% zero).

---

## 8. Four-State Verdict Rules & `EMPIRICAL_CIRCUIT_BREAKER`

- **Batch 2 Four-State Verdict (per Performance Claim)**:
  - `A · SUPPORTED`: Pre-registered direction (`wins > losses`, `0` `SELF_FAIL`), Holm-adjusted `p < 0.05`, and SESOI / hard constraints satisfied with adequate precision.
  - `B · TRADE-OFF`: Reproducible multi-objective trade-off without violating hard constraints or core claims (e.g., lex superiority with higher edits / saturation or slight `excess` / `Rank-1` trade-off vs specific baselines).
  - `C · NOT SUPPORTED`: Clear evidence against the claimed effect or hard-constraint violation.
  - `D · INCONCLUSIVE`: Precision/power insufficient (e.g., `wins > losses` directionally favorable but `p_holm >= 0.05` due to $K=16$ discrete power ceiling, or wide CI spanning `0` and `SESOI`).
- **`EMPIRICAL_CIRCUIT_BREAKER` (Hard Stop Before `04B`)**:
  Triggers automatically inside `compute_stats.py` and `verify_stage4_gates.py` if ANY of the following holds on blind `Reserved 16` (`1t`, `10s` or `60s`, 3-seed majority vote):
  1. `BEX` records **`SELF_FAIL > 0`**, OR any `feasible == False`, OR any `Z > 0` violation (`10s` or `60s`);
  2. `BEX` fails **`wins > losses`** against **`BEX-1stOnly`** in either `10s` or `60s` (invalidates core paired-exchange claim `J2`);
  3. `BEX` fails **`wins > losses`** against **`SL3-Cpp`** OR **`BEST_SL`** in **both** `10s` and `60s` arms (invalidates core performance claims `E1`/`E2`).
  If triggered: **STOP immediately before `04B`**, seal all honest `04A` data & reports with `EMPIRICAL_CIRCUIT_BREAKER=TRIGGERED`, and present raw evidence to the human researcher!
