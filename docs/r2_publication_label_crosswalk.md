# Publication Label Crosswalk (`r2` / *Computers & Operations Research*)

To keep all frozen benchmark archives, CSV ledgers, statistical JSON bundles, and solver code reproducible byte-for-byte, the Tier-1 files under `formal_experiments/` and `manuscript/generated/` remain strictly untouched. The *Computers & Operations Research* publication layer decouples reader-facing labels via [`manuscript/publication_labels.json`](../manuscript/publication_labels.json) and deterministically rebuilds all 10 tables and vector PDF figures in `manuscript/publication/` via [`manuscript/scripts/build_r2_display.py`](../manuscript/scripts/build_r2_display.py).

## 1. Benchmark Cohorts

| Publication Label (COR Manuscript & Figures) | Archived Repository Identifier (`formal_experiments/`) | Scope |
| :--- | :--- | :--- |
| `Orange-32` | `ALL 32` / `Orange 32` | All 32 Orange ROADEF/EURO 2026 instances (`setA-01..20`, `setB-01..12`) |
| `Dev-16` | `Dev 16` | 16 odd-indexed development instances |
| `Test-16` | `Reserved 16` | 16 even-indexed primary test instances (`SetA-10` + `SetB-6`) |
| `SetA-10` | `Eval 10` | 10 even-indexed `setA` instances ($T=2$) |
| `SetB-6` | `HeldOut 6` | 6 even-indexed `setB` instances ($T=12$) |
| `4 Largest (300 s)` | `Heavy 4` | `setA-20`, `setB-08`, `setB-10`, `setB-12` at 300 s cold start |
| `Uninspected 6 (desc.)` | `Strict 6` | 6 descriptive instances (`setA-08, 12, 18` and `setB-04, 06, 08`) |
| `Corridor-36` | `corridor36` / `Synth36` | 36 synthetic multi-corridor instances |

## 2. Methods & Solver Envelopes

| Publication Label (COR Manuscript & Figures) | Archived Repository Identifier | Notes |
| :--- | :--- | :--- |
| `VBS` | `BEST_SL` / `Best SL Envelope` | Post-hoc per-instance best among `SL-1`, `SL-2`, and `SL-3 (Py)` |
| `VBS+` | `BEST_SL_PLUS` / `Best SL+ Envelope` | Extended post-hoc envelope adding `SL-3 (C++)` |
| `Floor-Skip Off` | `BEX_NO_FLOOR_HEUR` | WSL2 ablation disabling the unpinned floor-skip heuristic |
| `BEX₀` | `BEX_0` | Zero-edit BEX variant (no inter-period reconfiguration edits) |

## 3. Terminology & Figure Labels

| Publication Label (COR Manuscript & Figures) | Archived Repository Identifier | Meaning |
| :--- | :--- | :--- |
| `seed 0` | `rep 0` / `replicate 0` | Deterministic primary random seed index `0` |
| `Mutually blocked` | `Both-stuck` | Two-row commit where either single-row edit alone fails to improve |
| `Corridor-36 (Disjoint)` | `Zero-Overlap Corridors` | Synthetic disjoint multi-corridor suite (`0.00%` non-outage overlap; `0.94%` outage overlap) |

## 4. Read-Only Structural Feature Table

[`docs/orange32_structural_features.csv`](orange32_structural_features.csv) records topology, IGP weight/capacity multiplicity, nominal ECMP tie fraction, zero-volume share, edit-budget ratio (`kappa_per_active_demand`), demand-volume Gini/CV, outage counts, and certified MCF peak bounds across all 32 Orange instances. Every metric is computed strictly read-only from the public Orange ROADEF/EURO 2026 repository at commit `8362c373f3db` and the archived MCF reference bounds (`batch1_motivation_reserved16.csv`), with zero solver re-runs.

> **Path-sanitization note:** `formal_experiments/data_csv/batch2_runs_reserved16.csv` in this public repository sanitizes host-specific paths in its `command` column to `<REPO_ROOT>/...` while keeping all 704 rows and all numeric/metric columns byte-identical to the raw archive (`SHA-256: 2b76d8963d646bfa2823402b044b743212513f0bf223397c1ece77dc17e412b7`).

[`docs/figS1_seed_matrix_60s.csv`](figS1_seed_matrix_60s.csv) stores the pre-aggregated 16×5 signed three-seed win-sum matrix at 60 s extracted from `formal_experiments/judgements/`, allowing `manuscript/scripts/build_r2_display.py --check` to reproduce all 10 publication artifacts identically without bundling raw multi-hundred-megabyte judgement logs.
