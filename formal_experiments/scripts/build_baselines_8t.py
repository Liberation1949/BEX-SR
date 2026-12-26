"""Create Copy-on-Write baselines_8t variant modifying ONLY HiGHS thread count.

Leaves stage2_method/experiments/baselines/ 100% untouched (0 bytes modified).
Writes exact unified diff and SHA-256 manifest to formal_experiments/variants/baselines_8t/manifest.json.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "stage2_method" / "experiments" / "baselines"
DST = ROOT / "formal_experiments" / "baselines_8t"
VAR_DIR = ROOT / "formal_experiments" / "variants" / "baselines_8t"

PY_FILES = ["adapter.py", "cg.py", "common.py", "sl3.py", "srls.py", "steel.py", "t2.py", "t3.py"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    VAR_DIR.mkdir(parents=True, exist_ok=True)

    # Copy exact files without read-only attributes so we can patch the CoW copy
    import stat
    for name in PY_FILES:
        dst_file = DST / name
        if dst_file.exists():
            dst_file.chmod(stat.S_IWRITE)
        shutil.copyfile(SRC / name, dst_file)

    # Patch adapter.py: accept n_threads=1 parameter and pass through to T2/T3/SL1/SL2
    ad_path = DST / "adapter.py"
    ad_old = ad_path.read_text(encoding="utf-8")
    ad_new = (
        ad_old
        .replace(
            "def execute(label,u,seed,stop_ns):",
            "def execute(label,u,seed,stop_ns,n_threads=1):",
        )
        .replace(
            "commonguard=True,n_threads=1,kcand=5)",
            "commonguard=True,n_threads=int(n_threads),kcand=5)",
        )
        .replace(
            "stats,paths=solve_t3_instance(inst,model,deadline)",
            "stats,paths=solve_t3_instance(inst,model,deadline,n_threads=int(n_threads))",
        )
        .replace(
            "stats,paths=solve_steel(inst,model,deadline,label)",
            "stats,paths=solve_steel(inst,model,deadline,label,n_threads=int(n_threads))",
        )
    )
    assert ad_new != ad_old
    ad_path.write_text(ad_new, encoding="utf-8", newline="\n")

    # Patch cg.py: add module-level n_threads helper and replace the 4 hardcoded threads=1
    cg_path = DST / "cg.py"
    cg_old = cg_path.read_text(encoding="utf-8")
    cg_new = cg_old.replace(
        '    _ok(h.setOptionValue("threads", 1))',
        '    _ok(h.setOptionValue("threads", int(CONFIG.get("n_threads", 1))))',
    )
    assert cg_new.count('CONFIG.get("n_threads", 1)') == 4, cg_new.count('CONFIG.get("n_threads", 1)')
    cg_path.write_text(cg_new, encoding="utf-8", newline="\n")

    # Patch steel.py: accept n_threads=1 and set CONFIG["n_threads"]
    st_path = DST / "steel.py"
    st_old = st_path.read_text(encoding="utf-8")
    st_new = st_old.replace(
        "from .common import default_paths, evaluate_solution, lex_compare_6dp",
        "from .common import CONFIG, default_paths, evaluate_solution, lex_compare_6dp",
    ).replace(
        "def solve_steel(inst,ecmp,deadline,label):",
        "def solve_steel(inst,ecmp,deadline,label,n_threads=1):\n    CONFIG['n_threads'] = int(n_threads)",
    )
    assert st_new != st_old
    st_path.write_text(st_new, encoding="utf-8", newline="\n")

    # Patch t3.py: accept n_threads=1 and pass to _solve_period_srcgp
    t3_path = DST / "t3.py"
    t3_old = t3_path.read_text(encoding="utf-8")
    t3_new = t3_old.replace(
        "def solve_t3_instance(inst,ecmp,deadline):",
        "def solve_t3_instance(inst,ecmp,deadline,n_threads=1):",
    ).replace(
        "row=_solve_period_srcgp(inst,ecmp,t,prev,dl,True,1)",
        "row=_solve_period_srcgp(inst,ecmp,t,prev,dl,True,int(n_threads))",
    )
    assert t3_new != t3_old
    t3_path.write_text(t3_new, encoding="utf-8", newline="\n")

    # Write unified diffs and manifest
    diffs = {}
    files_meta = {}
    for name in PY_FILES:
        s_txt = (SRC / name).read_text(encoding="utf-8").splitlines(keepends=True)
        d_txt = (DST / name).read_text(encoding="utf-8").splitlines(keepends=True)
        diff_str = "".join(difflib.unified_diff(s_txt, d_txt, fromfile=f"stage2/{name}", tofile=f"baselines_8t/{name}"))
        if diff_str:
            diff_file = VAR_DIR / f"{name}.diff"
            diff_file.write_text(diff_str, encoding="utf-8", newline="\n")
            diffs[name] = diff_file.relative_to(ROOT).as_posix()
        files_meta[name] = {
            "source_sha256": sha(SRC / name),
            "variant_sha256": sha(DST / name),
            "modified": bool(diff_str),
        }

    manifest = {
        "variant_id": "baselines_8t",
        "purpose": "Auxiliary 8-thread HiGHS envelope on HeldOut 6 (EXP-S4-B2-AUX8T); 1t main track imports unmodified stage2_method/experiments/baselines/",
        "source_dir": "stage2_method/experiments/baselines",
        "variant_dir": "formal_experiments/baselines_8t",
        "files": files_meta,
        "diffs": diffs,
    }
    (VAR_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Created baselines_8t: modified={list(diffs.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
