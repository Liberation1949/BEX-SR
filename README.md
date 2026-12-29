# BEX-SR: Blocked-Arc-Guided Compound Interval Exchange for Large-Scale Multi-Period Lexicographic Segment Routing

Official reproducibility repository for the manuscript:

> **Blocked-Arc-Guided Compound Interval Exchange for Large-Scale Multi-Period Lexicographic Segment Routing**
> Sihan Xia, Jing Wu, Yijun Liu, Chenyan Yu, and Wei Hu*
> School of Computer Science and Technology & Hubei Province Key Laboratory of Intelligent Information Processing and Real-time Industrial System, Wuhan University of Science and Technology, Wuhan, Hubei, 430065, China
> Submitted to *Computers & Operations Research* (Elsevier)

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `01_problem_and_protocol/` | Formal model specification (D1–D5, zero-volume protection `Z = 0`), evaluation splits, exact rational micro-instance oracle, and protocol verifier. |
| `02_reproduction/` | Adapted baseline implementations (Default ECMP, Diagonal LP T2, Path CG T3, SRLS) and exact rational evaluator. |
| `stage2_method/implementation/` | Frozen BEX solver: Python entry point, admission guard, soundness test, and C++20 64/128-bit integer ECMP & atomic transaction kernel (`native/*.hpp`, `api.cpp`). |
| `stage2_method/reproducibility/` | Independent soundness, negative-control, certificate-audit, and rational-oracle verification scripts. |
| `stage2_candidates/baselines/` & `native/` | Same-stack C++20 local-search baseline (`SL-3 C++`), `SL-1`, `SL-2`, `SL-3 Py`, and shared `network.hpp`. |
| `formal_experiments/` | Benchmark harness, partner-selection & floor-skip probe source (`variants/placebo_v4/placebo_bex.cpp`), 8-thread baseline variants, statistical engine (`scripts/compute_stats.py`), figure scripts, frozen CSV ledgers (`data_csv/`), stats JSONs (`stats/`), and original vector PDFs (`figures/`). |
| `manuscript/` | Single-source macro/table generator (`scripts/build_paper_data.py`), publication display-layer generator (`scripts/build_r2_display.py`, importing locked helpers from `scripts/build_r1_display.py`), label dictionary (`publication_labels.json`), frozen manifest, generated LaTeX macros/tables, and all 10 publication artifacts (`publication/fig1`–`fig6`, `figS1`–`figS2`, `generated_tables_{en,zh}.tex`). |
| `docs/` | Publication-to-archive label crosswalk (`r2_publication_label_crosswalk.md`), read-only Orange-32 structural feature diagnostics (`orange32_structural_features.csv`), and pre-aggregated 16×5 Figure S1 seed matrix (`figS1_seed_matrix_60s.csv`). |
| `01_literature/venue_exemplars.md` | Orange ROADEF/EURO 2026 instance profile table read by `build_paper_data.py` (no third-party PDFs redistributed). |

Note: Prebuilt Windows `.dll` binaries, raw multi-hundred-megabyte run logs, third-party copyrighted papers, and host-specific local paths are intentionally excluded.

### Publication Label Crosswalk

Frozen CSV ledgers and scripts under `formal_experiments/` keep their original archived identifiers for byte-level traceability, while the *Computers & Operations Research* manuscript uses cleaned publication labels. See [docs/r2_publication_label_crosswalk.md](docs/r2_publication_label_crosswalk.md) for the complete 1:1 mapping (`Test-16` ↔ `Reserved 16`, `SetA-10` ↔ `Eval 10`, `SetB-6` ↔ `HeldOut 6`, `Orange-32` ↔ `ALL 32`, `Corridor-36` ↔ `corridor36`, `seed 0` ↔ `rep 0`, `VBS` ↔ `BEST_SL`, `VBS+` ↔ `BEST_SL_PLUS`).

---

## Quick Smoke Verification (Zero Solver Re-Runs)

Requires Python `3.11.9` with packages in `requirements.txt`:

```bash
python -B -X utf8 manuscript/scripts/build_paper_data.py --lang en --check
python -B -X utf8 manuscript/scripts/build_paper_data.py --lang zh --check
python -B -X utf8 manuscript/scripts/build_r2_display.py --check
```

Expected outputs:
- `CHECK_PASS lang=en zso=PASS sources=25`
- `CHECK_PASS lang=zh zso=PASS sources=25`
- `[build_r2_display] PASS (10 artifacts)`

To recompute all confirmatory statistics deterministically from frozen CSV ledgers (`BOOT_SEED=20261224`, 10,000 resamples):

```bash
python -B -X utf8 formal_experiments/scripts/compute_stats.py
```

---

## Native C++20 Build Instructions

- **Release shared library (Zig `0.13.0`):**
  ```bash
  zig c++ -std=c++20 -O3 -DNDEBUG -fno-rtti -s -shared -DSEARCH stage2_method/implementation/native/api.cpp -o stage2_method/implementation/native/engine.dll
  ```
  (On Linux/macOS, emit `.so`/`.dylib` and adjust the wrapper loader path accordingly.)
- **Isolated partner-selection / floor-skip probe (GCC `g++ 13.3.0`, WSL2/Linux):**
  ```bash
  g++ -std=c++20 -O3 -DNDEBUG -fno-rtti -Istage2_method/implementation/native formal_experiments/variants/placebo_v4/placebo_bex.cpp -o placebo_bex
  ```

### Mandatory Single-Process, Single-Call Library Contract
The frozen native library maintains a single global `Engine` context. Calling `improve()` after `optimize(same=True)` without resetting, or calling `solve(cert=False)` after `certify()` on the same `Engine` object, retains stale internal state. Downstream callers **must** invoke the native library under a **one-process, one-call** contract (as enforced by our cold-start harness).

### Known Worst-Case ECMP Recursion Caveat
On an admitted chain of `s` serial equal-weight diamonds, a nonzero end-to-end call of the frozen non-memoized `forward()` performs `2^(s+1) - 1` recursive calls including the root. With a unit demand, unit capacities, `K=2`, and `T=1`, depth `s=50` passes all arithmetic checks yet requires `2^51 - 1` calls during reconstruction; depth `s=128` is rejected by the split guard (`2^62`). Timed execution assumes shallow ECMP branching (as in Orange-32).

---

## Benchmark Data

All 32 real-network benchmark instances (`setA-01..20`, `setB-01..12`) originate from the public **Orange ROADEF/EURO 2026 *Keep The Flow!*** challenge repository at commit **`8362c373f3db`**. Subscription-access third-party papers and external copyrighted datasets are not redistributed here.

---

## Citation

```bibtex
@article{xia2026bex,
  author  = {Sihan Xia and Jing Wu and Yijun Liu and Chenyan Yu and Wei Hu},
  title   = {Blocked-Arc-Guided Compound Interval Exchange for Large-Scale Multi-Period Lexicographic Segment Routing},
  journal = {Computers \& Operations Research},
  year    = {2026},
  note    = {Submitted manuscript; code at https://github.com/Liberation1949/BEX-SR}
}
```

## License

Released under the [MIT License](LICENSE).
