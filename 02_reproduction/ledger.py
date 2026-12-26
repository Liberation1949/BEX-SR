"""Immutable local run ledger, strict CSV checker, and resource accounting for Stage 00B."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import sys
import time
import traceback

import psutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUNS = HERE / "runs"
CFG_PATH = HERE / "config.json"
CONFIG = json.loads(CFG_PATH.read_text(encoding="utf-8-sig"))

THREAD_ENV_KEYS = (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

MANIFEST_FIELDS = [
    "run_id",
    "paper_id",
    "implementation_source",
    "parity_tier",
    "execution_outcome",
    "validity_scope",
    "code_commit",
    "config_hash",
    "dataset_version",
    "env_lock_or_docker_tag",
    "hardware_profile",
    "instrumentation_mode",
    "seed",
    "statistical_unit",
    "timestamp",
    "exit_code",
    "wall_s",
    "cpu_s",
    "reused_from_library",
    "shared_asset_digest",
    "threads",
    "commonguard",
]


def require(ok: bool, detail) -> None:
    if not ok:
        raise ValueError(detail)


def configure_threads(n_threads: int) -> None:
    val = str(int(n_threads))
    for key in THREAD_ENV_KEYS:
        os.environ[key] = val


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=BASE).decode("utf-8").strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def process_cpu_s() -> float:
    proc = psutil.Process()
    ct = proc.cpu_times()
    total = float(ct.user + ct.system)
    try:
        for ch in proc.children(recursive=True):
            try:
                cct = ch.cpu_times()
                total += float(cct.user + cct.system)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    peak = getattr(mi, "peak_wset", None)
    if peak is None or peak <= 0:
        peak = mi.rss
    return float(max(peak, mi.rss)) / (1024.0 * 1024.0)


def cumulative_cpu_s() -> float:
    if not RUNS.exists():
        return 0.0
    total = 0.0
    for f in RUNS.glob("*/status.json"):
        data = json.loads(f.read_text(encoding="utf-8-sig"))
        total += float(data["cpu_s"])
    return total


def dump_json_new(path: Path, obj) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


def _validate_cell(value, col: str, row_idx: int) -> str:
    if value is None:
        raise ValueError(f"CSV None cell at row={row_idx} col={col}")
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"CSV non-finite float {value!r} at row={row_idx} col={col}")
        return repr(value)
    if isinstance(value, int):
        return str(value)
    s = str(value).strip()
    if s == "":
        raise ValueError(f"CSV empty cell at row={row_idx} col={col}")
    if s.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"}:
        raise ValueError(f"CSV NaN/Inf token {s!r} at row={row_idx} col={col}")
    return s


def write_csv_checked(path: Path, rows: list[dict], fieldnames: list[str] | None = None, overwrite: bool = False) -> None:
    require(len(rows) > 0, f"refusing to write empty CSV: {path}")
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    clean_rows = []
    for i, r in enumerate(rows):
        require(set(r.keys()) == set(cols), f"CSV column mismatch at row {i}: {set(r.keys()) ^ set(cols)}")
        clean_rows.append({c: _validate_cell(r[c], c, i) for c in cols})
    mode = "w" if overwrite else "x"
    with Path(path).open(mode, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(clean_rows)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate_csv_file(path: Path) -> tuple[int, int]:
    """Return (row_count, col_count); raise ValueError on any NaN/Inf/empty cell."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames is not None and len(reader.fieldnames) > 0, f"bad header: {path}")
        cols = list(reader.fieldnames)
        count = 0
        for i, row in enumerate(reader, 2):
            require(None not in row, f"extra CSV fields in {path} line {i}")
            for c in cols:
                v = row.get(c)
                require(v is not None and v.strip() != "", f"empty cell in {path} line {i} col {c}")
                low = v.strip().lower()
                require(
                    low not in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"},
                    f"non-finite token {v!r} in {path} line {i} col {c}",
                )
            count += 1
        require(count > 0, f"zero data rows in {path}")
        return count, len(cols)


def hash_tree(folder: Path) -> dict[str, str]:
    folder = Path(folder)
    return {
        x.relative_to(folder).as_posix(): sha256_file(x)
        for x in sorted(folder.rglob("*"))
        if x.is_file() and x != folder / "seal.json"
    }


def check_seal(folder: Path) -> dict:
    folder = Path(folder)
    seal = json.loads((folder / "seal.json").read_text(encoding="utf-8-sig"))
    actual = hash_tree(folder)
    require(seal == actual, f"seal drift detected in {folder.name}")
    return json.loads((folder / "status.json").read_text(encoding="utf-8-sig"))


def save_solution_gz(path: Path, instance_name: str, paths: list[list[tuple[int, ...]]], meta: dict | None = None) -> None:
    """Save compact Orange-format solution JSON.gz (only non-default waypoint lists)."""
    srpaths = []
    for d, per_t in enumerate(paths):
        for t, p in enumerate(per_t):
            if len(p) > 2:
                srpaths.append({"d": d, "t": t, "w": list(p[1:-1])})
    payload = {"instance": instance_name, "srpaths": srpaths}
    if meta is not None:
        payload["meta"] = meta
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    with Path(path).open("xb") as f:
        f.write(gzip.compress(raw, compresslevel=4, mtime=0))


def load_solution_gz(path: Path, demands: list[tuple[int, int]], horizon: int) -> list[list[tuple[int, ...]]]:
    data = json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
    paths = [[(s, t) for _ in range(horizon)] for s, t in demands]
    for item in data["srpaths"]:
        d = int(item["d"])
        t = int(item["t"])
        s, dst = demands[d]
        w = [int(x) for x in item["w"]]
        paths[d][t] = (s, *w, dst)
    return paths


def get_env_snapshot(n_threads: int, jit_warmup_s: float = 0.0) -> dict:
    pkgs = {}
    for p in ["numpy", "scipy", "highspy", "ortools", "numba", "psutil", "pymupdf"]:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = "NOT_INSTALLED"
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024.0 ** 3), 2),
        "gpu": "unused (0 GPU)",
        "threads": n_threads,
        "thread_env": {k: os.environ.get(k, "UNSET") for k in THREAD_ENV_KEYS},
        "jit_warmup_s": round(jit_warmup_s, 4),
        "packages": pkgs,
    }


def make_run_dir(run_id: str) -> Path:
    require(bool(re.fullmatch(r"[a-zA-Z0-9_-]+", run_id)), f"invalid run_id: {run_id}")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    return out


class Run:
    """Append-only sealed run executor inside 02_reproduction/runs/<run_id>/."""

    def __init__(
        self,
        run_id: str,
        paper_id: str,
        implementation_source: str,
        parity_tier: str,
        validity_scope: str,
        statistical_unit: str,
        n_threads: int = 1,
        commonguard: bool = True,
        instrumentation_mode: str = "Clean+LightweightTiming",
        reused_from_library: bool = True,
        shared_asset_digest: str = "UNKNOWN",
        sources: list[str] | None = None,
        extra_config: dict | None = None,
    ):
        self.run_id = run_id
        self.paper_id = paper_id
        self.implementation_source = implementation_source
        self.parity_tier = parity_tier
        self.validity_scope = validity_scope
        self.statistical_unit = statistical_unit
        self.n_threads = int(n_threads)
        self.commonguard = bool(commonguard)
        self.instrumentation_mode = instrumentation_mode
        self.reused_from_library = bool(reused_from_library)
        self.shared_asset_digest = shared_asset_digest
        self.sources = sorted(set(["config.json", "ledger.py", *(sources or [])]))
        self.extra_config = extra_config or {}

        require(Path.cwd().resolve() == BASE.resolve(), f"must run from repo root {BASE}, got {Path.cwd()}")
        require(sys.dont_write_bytecode and sys.flags.utf8_mode, "must invoke python with -B -X utf8")
        configure_threads(self.n_threads)

        self.out = make_run_dir(run_id)
        self.t0 = time.perf_counter()
        self.cpu0 = process_cpu_s()
        self.extra_child_cpu_s = 0.0
        self.start = timestamp()
        self.code_commit = git("rev-parse", "HEAD")
        self.config_hash = sha256_file(CFG_PATH)
        self.partial = False
        self.cpu_before_s = cumulative_cpu_s()
        self.cpu_remaining_s = float(CONFIG["hard_cpu_limit_s"]) - self.cpu_before_s

    def log(self, *info) -> None:
        line = " ".join(str(x) for x in info)
        print(line, flush=True)
        with (self.out / "events.log").open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{timestamp()} cpu={self.cpu_spent_this_run():.3f}s rss={rss_mb():.1f}MB {line}\n")

    def cpu_spent_this_run(self) -> float:
        return max(0.0, process_cpu_s() - self.cpu0) + self.extra_child_cpu_s

    def cpu_total_remaining(self) -> float:
        return float(CONFIG["hard_cpu_limit_s"]) - (self.cpu_before_s + self.cpu_spent_this_run())

    def setup(self, jit_warmup_s: float = 0.0) -> None:
        src_hashes = {}
        for name in self.sources:
            p = HERE / name
            if p.is_file():
                src_hashes[name] = sha256_file(p)
        env = {
            "run_id": self.run_id,
            "start": self.start,
            "command": sys.orig_argv,
            "cwd": str(BASE),
            "code_commit": self.code_commit,
            "config_hash": self.config_hash,
            "sources": src_hashes,
            "shared_asset_digest": self.shared_asset_digest,
            "extra_config": self.extra_config,
            "cpu_before_s": round(self.cpu_before_s, 4),
            "cpu_remaining_s": round(self.cpu_remaining_s, 4),
            "environment": get_env_snapshot(self.n_threads, jit_warmup_s=jit_warmup_s),
        }
        dump_json_new(self.out / "environment.json", env)
        self.log(
            f"START run_id={self.run_id} commit={self.code_commit[:7]} "
            f"threads={self.n_threads} commonguard={self.commonguard} "
            f"cpu_before={self.cpu_before_s:.1f}s cpu_rem={self.cpu_remaining_s:.1f}s"
        )
        require(self.cpu_remaining_s > 0.0, "hard CPU budget exhausted")

    def execute(self, action, jit_warmup_s: float = 0.0) -> int:
        ec = 0
        try:
            self.setup(jit_warmup_s=jit_warmup_s)
            action(self)
        except BaseException:
            self.log("EXCEPTION:\n" + traceback.format_exc())
            ec = 1
        wall_s = round(time.perf_counter() - self.t0, 6)
        cpu_s = round(self.cpu_spent_this_run(), 6)
        peak_mb = round(peak_rss_mb(), 2)
        outcome = "BLOCKED" if ec else ("PARTIAL" if self.partial else "PASS")
        self.log(f"END exit_code={ec} outcome={outcome} wall_s={wall_s:.3f} cpu_s={cpu_s:.3f} peak_rss_mb={peak_mb:.1f}")
        manifest_row = {
            "run_id": self.run_id,
            "paper_id": self.paper_id,
            "implementation_source": self.implementation_source,
            "parity_tier": self.parity_tier,
            "execution_outcome": outcome,
            "validity_scope": self.validity_scope,
            "code_commit": self.code_commit,
            "config_hash": self.config_hash,
            "dataset_version": CONFIG["dataset_commit"][:12],
            "env_lock_or_docker_tag": "environment.json",
            "hardware_profile": "Ultra9-275HX-CPU-32GB-0GPU",
            "instrumentation_mode": self.instrumentation_mode,
            "seed": str(CONFIG["seed"]),
            "statistical_unit": self.statistical_unit,
            "timestamp": self.start,
            "exit_code": str(ec),
            "wall_s": f"{wall_s:.6f}",
            "cpu_s": f"{cpu_s:.6f}",
            "reused_from_library": "true" if self.reused_from_library else "false",
            "shared_asset_digest": self.shared_asset_digest,
            "threads": str(self.n_threads),
            "commonguard": "true" if self.commonguard else "false",
        }
        write_csv_checked(self.out / "run_manifest.csv", [manifest_row], fieldnames=MANIFEST_FIELDS)
        dump_json_new(
            self.out / "status.json",
            {
                "run_id": self.run_id,
                "exit_code": ec,
                "outcome": outcome,
                "end": timestamp(),
                "wall_s": wall_s,
                "cpu_s": cpu_s,
                "peak_rss_mb": peak_mb,
            },
        )
        dump_json_new(self.out / "seal.json", hash_tree(self.out))
        for x in self.out.rglob("*"):
            if x.is_file():
                os.chmod(x, stat.S_IREAD)
        return ec
