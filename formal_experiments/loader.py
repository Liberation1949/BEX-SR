"""Stage 4 isolated read-only loader, provenance helpers, and sealing utilities.

NEVER modifies 01_problem_and_protocol/eval_protocol.py or any upstream file.
Supports Dev 16 (for Gate 1/2 preflight) and Reserved 16 (only when
allow_reserved=True and after V1.0 preregistration is committed).
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P1_DIR = ROOT / "01_problem_and_protocol"
S2_DIR = ROOT / "stage2_method"
S2_IMPL = S2_DIR / "implementation"
S2_BASE = S2_DIR / "experiments" / "baselines"
B8T_DIR = HERE / "baselines_8t"
RUNS = HERE / "runs"
JUDGEMENTS = HERE / "judgements"
REFS = HERE / "references"
DATA_CSV = HERE / "data_csv"
STATS_DIR = HERE / "stats"
COMPUTE_CSV = DATA_CSV / "compute_stage4.csv"

if str(P1_DIR) not in sys.path:
    sys.path.insert(0, str(P1_DIR))

import eval_protocol as ep  # noqa: E402
import model_spec as ms  # noqa: E402

EVAL_IDS = tuple(sorted(ep.EVAL))        # setA-02..setA-20 (10)
HELD_IDS = tuple(sorted(ep.HELD))        # setB-02..setB-12 (6)
RESERVED_IDS = EVAL_IDS + HELD_IDS       # 16
HEAVY_IDS = ("setA-20", "setB-08", "setB-10", "setB-12")
DEV_IDS = tuple(sorted(ep.DEV))          # 16

THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

P1_LOCK = {
    "model_spec.py": "8a9153539c6d",
    "eval_protocol.py": "cad97b895563",
    "exact_oracle.py": "61d40253ec68",
    "verify_stage1.py": "11ee1067d56b",
}

CPU_CAP_S = 28800.0        # 8.0 CPU-h hard cap
PRIORITY_GATE_S = 24480.0  # 85% gate
AUX8T_RESERVE_S = 26500.0  # leave >= 2,300 CPU-s for stats/figures/QA


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def dump(path: Path, obj, *, exclusive: bool = True) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def payload(directory: Path) -> dict[str, str]:
    return {
        f.relative_to(directory).as_posix(): sha(f)
        for f in sorted(directory.rglob("*"))
        if f.is_file() and f != directory / "seal.json"
    }


def seal(directory: Path) -> None:
    dump(directory / "seal.json", payload(directory))
    for f in directory.rglob("*"):
        if f.is_file():
            f.chmod(stat.S_IREAD)


def check_seal(directory: Path, readonly: bool = True) -> None:
    assert read(directory / "seal.json") == payload(directory), f"seal drift: {directory}"
    for f in directory.rglob("*"):
        assert not f.is_symlink(), f"symlink found: {f}"
        if readonly and f.is_file():
            assert not (f.stat().st_mode & stat.S_IWRITE), f"writable sealed file: {f}"


def instance_files(name: str) -> tuple[Path, Path, Path]:
    return tuple(ep.ARCHIVE / name[:4] / f"{name}-{part}.json.gz" for part in ("net", "tm", "scenario"))


def compute_digest(name: str, *, allow_reserved: bool = False) -> tuple[str, dict[str, str]]:
    if name in ep.DEV:
        pass
    elif allow_reserved and name in ep.RESERVED:
        pass
    else:
        raise PermissionError(f"Instance {name!r} not permitted (allow_reserved={allow_reserved})")
    files = instance_files(name)
    ms.require(all(p.resolve(strict=True) == p.absolute() for p in files), f"redirected input for {name}")
    blobs = tuple(p.read_bytes() for p in files)
    per_file = {p.name: sha_bytes(b) for p, b in zip(files, blobs)}
    combined = hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in blobs)).hexdigest()
    if name in ep.DEV:
        ms.require(combined == ep._DEV_HASH[name], f"Dev digest mismatch for {name}")
    return combined, per_file


def load_instance(
    name: str,
    *,
    allow_reserved: bool = False,
    infinite_budget: bool = False,
) -> tuple[ms.Instance, str, dict[str, str]]:
    """Read-only instance loader mirroring eval_protocol.load_dev exactly."""
    if name in ep.DEV:
        pass
    elif allow_reserved and name in ep.RESERVED:
        pass
    else:
        raise PermissionError(f"Instance {name!r} not permitted (allow_reserved={allow_reserved})")
    files = instance_files(name)
    ms.require(all(p.resolve(strict=True) == p.absolute() for p in files), f"redirected input for {name}")
    blobs = tuple(p.read_bytes() for p in files)
    per_file = {p.name: sha_bytes(b) for p, b in zip(files, blobs)}
    combined = hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in blobs)).hexdigest()
    if name in ep.DEV:
        ms.require(combined == ep._DEV_HASH[name], f"Dev digest mismatch for {name}")

    net, tm, sc = map(ep.unpack, blobs)
    ms.require(net["directed"] is True, "graph type")
    n = len(net["nodes"])
    ms.require(sorted(ms.integer(v["id"]) for v in net["nodes"]) == list(range(n)), "node ids")
    links = sorted(net["links"], key=lambda e: ms.integer(e["id"]))
    ms.require([e["id"] for e in links] == list(range(len(links))), "arc ids")
    arcs = tuple(ms.Arc(a["from"], a["to"], a["metric"], a["capacity"]) for a in links)
    T = ms.integer(tm["num_time_slots"], 1)
    demands = tuple(ms.Demand(d["s"], d["t"], d["v"]) for d in tm["demands"])
    if infinite_budget:
        limits: tuple[int | None, ...] = (None,) * (T - 1)
    else:
        raw_limits: list[int | None] = [None] * (T - 1)
        for row in sc["budget"]:
            t = ms.integer(row["t"], 1)
            ms.require(t < T and raw_limits[t - 1] is None, "bad boundary")
            raw_limits[t - 1] = ms.integer(row["value"])
        ms.require(None not in raw_limits, "missing Orange budget")
        limits = tuple(raw_limits)
    off = [set() for _ in range(T)]
    for row in sc["interventions"]:
        t = ms.integer(row["t"], 1)
        ms.require(t < T, "bad outage period")
        off[t].update(ms.integer(e) for e in row["links"])
    inst = ms.Instance(n, arcs, demands, sc["max_segments"], tuple(off), limits)
    return inst, combined, per_file


def code_hashes(threads: int = 1) -> dict[str, str]:
    files = [
        HERE / "loader.py",
        HERE / "worker_s4.py",
        HERE / "supervise_s4.py",
        HERE / "judge_s4.py",
        HERE / "mcf_references.py",
        S2_IMPL / "config.json",
        S2_IMPL / "core_impl.py",
        S2_IMPL / "native" / "engine.dll",
    ]
    base_dir = B8T_DIR if threads == 8 else S2_BASE
    for f in sorted(base_dir.glob("*.py")):
        if f.name not in ("port_test.py", "test_adapter.py"):
            files.append(f)
    return {f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(files)}


def verify_upstream_locks() -> None:
    for fname, prefix in P1_LOCK.items():
        actual = sha(P1_DIR / fname)
        assert actual.startswith(prefix), f"P1 lock drift: {fname} -> {actual}"
    dll_sha = sha(S2_IMPL / "native" / "engine.dll")
    assert dll_sha.startswith("c6f6d1a17879"), f"stage2_method engine.dll drift: {dll_sha}"


def build_environment(threads: int = 1) -> dict:
    assert threads in (1, 8)
    verify_upstream_locks()
    import winreg
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
    ) as key:
        hardware = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    tval = str(threads)
    return {
        "utc": utc(),
        "hardware": hardware,
        "platform": platform.platform(),
        "python": sys.executable,
        "python_version": sys.version,
        "compile_stage2_dll": "ziglang 0.13.0 c++ -std=c++20 -O3 -DNDEBUG -fno-rtti -s -shared -DSEARCH",
        "git": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "versions": {
            k: metadata.version(k)
            for k in ("psutil", "scipy", "numpy", "highspy", "numba", "ortools", "sympy", "matplotlib")
        },
        "env": {
            **{k: tval for k in THREAD_ENV_VARS},
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "-1",
            "PYTHONHASHSEED": "0",
            "OMP_DYNAMIC": "FALSE",
        },
        "worker_cores": [6] if threads == 1 else list(range(8)),
        "observer_core": 16,
        "threads": threads,
        "gpu": 0,
        "rss_cap": ep.MAX_RSS_BYTES,
        "code": code_hashes(threads),
        "frozen_p1": P1_LOCK,
        "engine_dll_sha256": sha(S2_IMPL / "native" / "engine.dll"),
        "dataset_source": "or_source_01 8362c373f3db (shared library read-only)",
        "policy": (
            "cold venv launcher plus its interpreter, 10 ms process-tree RSS polling, "
            "kernel GetProcessTimes CPU, QPC monotonic ns; zero cross-language kappa"
        ),
    }


def record_compute(
    batch: str,
    phase: str,
    script: str,
    cells: int,
    cpu_s: float,
    wall_s: float,
    peak_rss_bytes: int,
    exit_code: int,
    status: str,
    notes: str = "",
) -> None:
    DATA_CSV.mkdir(parents=True, exist_ok=True)
    header = [
        "utc", "batch", "phase", "script", "cells", "cpu_s", "wall_s",
        "peak_rss_bytes", "peak_rss_MiB", "exit_code", "status", "notes",
    ]
    exists = COMPUTE_CSV.exists()
    with COMPUTE_CSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(header)
        w.writerow([
            utc(), batch, phase, script, cells,
            f"{cpu_s:.6f}", f"{wall_s:.6f}",
            int(peak_rss_bytes), f"{peak_rss_bytes / (1024 * 1024):.3f}",
            int(exit_code), status, notes,
        ])


def total_recorded_cpu_s() -> float:
    if not COMPUTE_CSV.exists():
        return 0.0
    total = 0.0
    with COMPUTE_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total += float(row["cpu_s"])
    return total
