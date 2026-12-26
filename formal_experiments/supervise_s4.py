"""Serial cold supervisor for Stage 4 runs (mirrors stage2_method/experiments/supervise.py)."""
from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import loader  # noqa: E402
import eval_protocol as ep  # noqa: E402

now = time.perf_counter_ns
NS = 10**9


def process_time(handle) -> int:
    times = [ct.c_uint64() for _ in range(4)]
    if not ct.windll.kernel32.GetProcessTimes(ct.c_void_p(int(handle)), *[ct.byref(x) for x in times]):
        raise ct.WinError()
    return (times[2].value + times[3].value) * 100


def run_cell(
    folder: Path,
    stage: str,
    key: tuple[str, str, int, int, int],
    env: dict,
    *,
    allow_reserved: bool,
    infinite_budget: bool,
) -> dict:
    name, method, arm, threads, rep = key
    expected_cores = [6] if threads == 1 else list(range(8))
    folder.mkdir(exist_ok=False, parents=True)
    stamp = loader.utc()
    digest, per_file_sha = loader.compute_digest(name, allow_reserved=allow_reserved)
    loader.dump(
        folder / "environment.json",
        dict(
            env,
            instance=name,
            seed=rep,
            method=method,
            arm=arm,
            threads=threads,
            stage=stage,
            infinite_budget=infinite_budget,
            dataset_digest=digest,
            per_file_sha=per_file_sha,
            started=stamp,
        ),
    )
    self_proc = psutil.Process()
    cpu_initial = time.process_time_ns()
    reason = "RETURNED"
    peak = 0
    samples = 0
    nchild = 0
    mask: set[int] = set()
    child = None
    handle = None
    tree: list[tuple[int, int]] = []

    def terminate() -> None:
        if child is not None and child.is_running():
            child.kill()
        if p.poll() is None:
            p.kill()

    args = [
        sys.executable, "-B", "-X", "utf8",
        str(HERE / "worker_s4.py"),
        name, method, str(arm), str(threads), str(rep),
    ]
    cold_env = dict(os.environ, **env["env"])
    cold_env.pop("PYTHONPATH", None)

    with (folder / "log.txt").open("xb") as stream:
        self_proc.cpu_affinity(expected_cores)
        start = now()
        p = subprocess.Popen(
            [*args, str(start), "1" if allow_reserved else "0", "1" if infinite_budget else "0"],
            cwd=folder,
            env=cold_env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=stream,
        )
        self_proc.cpu_affinity([16])
        process = psutil.Process(p.pid)
        until = start + arm * NS
        try:
            while p.poll() is None:
                left = until - now()
                if left <= 0:
                    reason = "TIMEOUT"
                    terminate()
                    break
                try:
                    if child is None:
                        workers = process.children()
                        if workers:
                            child = workers[0]
                            handle = ct.windll.kernel32.OpenProcess(0x1000, False, child.pid)
                            if not handle:
                                raise ct.WinError()
                    rss = process.memory_info().rss
                    if child is not None:
                        rss += child.memory_info().rss
                        mask.update(child.cpu_affinity())
                    tree.append((now() - start, rss))
                    peak = max(peak, rss)
                    if samples == 0 or samples % 100 == 0:
                        mask.update(process.cpu_affinity())
                        nchild = max(nchild, len(process.children(recursive=True)))
                    samples += 1
                    if peak > ep.MAX_RSS_BYTES or nchild > 1:
                        reason = "OOM" if peak > ep.MAX_RSS_BYTES else "INVALID"
                        terminate()
                        break
                except psutil.NoSuchProcess:
                    break
                try:
                    p.wait(timeout=min(0.01, max(0.0, (until - now()) / NS)))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if p.poll() is None and reason == "RETURNED":
                try:
                    p.wait(timeout=max(0.0, (until - now()) / NS))
                except subprocess.TimeoutExpired:
                    terminate()
                    reason = "TIMEOUT"
            rc = p.wait()
            total = now() - start
            launch_cpu = process_time(p._handle)
            worker_cpu = process_time(handle) if handle else 0
            if handle:
                ct.windll.kernel32.CloseHandle(handle)
            cpu = launch_cpu + worker_cpu

    receipt = None
    if reason == "RETURNED":
        if rc:
            reason = "CRASH"
        elif total > arm * NS:
            reason = "TIMEOUT"
    if (folder / "receipt.json").exists():
        receipt = ep.Receipt(**loader.read(folder / "receipt.json"))
        assert (folder / "solution.json").is_file()
        if receipt.cpu_ns > cpu or not child or child.pid != loader.read(folder / "detail.json")["process_id"]:
            reason = "INVALID"
            cpu = max(cpu, receipt.cpu_ns)
        peak = max(peak, receipt.peak_rss_bytes)
        receipt = ep.Receipt(**dict(
            asdict(receipt),
            peak_rss_bytes=max([receipt.peak_rss_bytes] + [v for t, v in tree if t <= receipt.elapsed_ns]),
        ))
    elif reason == "RETURNED":
        reason = "NO_WITNESS"

    if sorted(mask) != expected_cores or nchild > 1 or not handle:
        reason = "INVALID"

    record = ep.RunRecord(name, method, arm, threads, rep, reason, total, cpu, peak, receipt)
    loader.dump(folder / "record.json", asdict(record))
    status = dict(
        run_id=folder.name,
        stage=stage,
        started=stamp,
        finished=loader.utc(),
        code_commit=env["git"],
        command=" ".join(args + ["<start>", "1" if allow_reserved else "0", "1" if infinite_budget else "0"]),
        start_ns=start,
        exit_code=rc,
        cpu_ns=cpu,
        wall_ns=total,
        peak_rss_bytes=peak,
        rss_samples=samples,
        supervisor_cpu_ns=time.process_time_ns() - cpu_initial,
        worker_cores=sorted(mask),
        n_descendants=max(nchild, int(child is not None)),
        launcher_cpu_ns=launch_cpu,
        worker_cpu_ns=worker_cpu,
        launcher=p.pid,
        worker=child.pid if child else None,
        termination=reason,
        env_sha256=loader.sha(folder / "environment.json"),
        infinite_budget=infinite_budget,
    )
    (folder / "rss.csv.gz").write_bytes(
        gzip.compress(("elapsed_ns,rss_bytes\n" + "".join(f"{t},{v}\n" for t, v in tree)).encode(), compresslevel=1, mtime=0)
    )
    loader.dump(folder / "status.json", status)
    loader.seal(folder)
    return status


def make_schedule(stage: str) -> tuple[list[tuple[str, str, int, int, int]], Path, int, bool, bool]:
    """Returns (keys, base_dir, threads, allow_reserved, infinite_budget)."""
    if stage == "preflight":
        keys = [
            ("setA-01", "OR_DEFAULT", 10, 1, 0),
            ("setA-01", "SL2", 10, 1, 0),
            ("setA-01", "SL3-Cpp", 10, 1, 0),
            ("setA-01", "BEX", 10, 1, 0),
            ("setA-03", "BEX", 10, 1, 0),
        ]
        return keys, HERE / "preflight" / "runs", 1, False, False

    multi_methods = ["BEX", "BEX-1stOnly", "SL3-Cpp", "SL3", "SRLS"]
    det_methods = ["OR_DEFAULT", "T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "BEX_0", "BEX-NoCert"]
    all_methods = det_methods + multi_methods

    if stage == "b2_main":
        keys = []
        for rep in (0, 1, 2):
            m_list = all_methods if rep == 0 else multi_methods
            for arm in (10, 60):
                for i, n in enumerate(loader.RESERVED_IDS):
                    j = (i + rep + int(arm == 60)) % len(m_list)
                    rot = m_list[j:] + m_list[:j]
                    keys.extend((n, m, arm, 1, rep) for m in rot)
        return keys, loader.RUNS, 1, True, False

    if stage == "b3_inf":
        keys = [
            (n, "BEX_inf", arm, 1, 0)
            for arm in (10, 60)
            for n in loader.RESERVED_IDS
        ]
        return keys, loader.RUNS, 1, True, True

    if stage == "b2_heavy":
        core3 = ["BEX", "SL3-Cpp", "BEX-1stOnly"]
        keys = []
        for rep in (0, 1, 2):
            m_list = all_methods if rep == 0 else core3
            for i, n in enumerate(loader.HEAVY_IDS):
                j = (i + rep + 2) % len(m_list)
                rot = m_list[j:] + m_list[:j]
                keys.extend((n, m, 300, 1, rep) for m in rot)
        return keys, loader.RUNS, 1, True, False

    if stage == "b2_sl2_timing":
        keys = [
            (n, "SL2", arm, 1, rep)
            for rep in (1, 2)
            for arm in (10, 60)
            for n in loader.HELD_IDS
        ]
        return keys, loader.RUNS, 1, True, False

    if stage == "b2_aux8t":
        m8 = ["BEX", "T2_TCG_Diag", "T3_SR_CGP", "SL1", "SL2", "SL3-Cpp"]
        keys = []
        for arm in (10, 60):
            for i, n in enumerate(loader.HELD_IDS):
                j = (i + int(arm == 60)) % len(m8)
                rot = m8[j:] + m8[:j]
                keys.extend((n, m, arm, 8, 0) for m in rot)
        return keys, loader.RUNS, 8, True, False

    raise ValueError(f"unknown stage: {stage}")


def slug(stage: str, key: tuple[str, str, int, int, int]) -> str:
    n, m, arm, thr, rep = key
    return f"{stage}_{m}_{n}_{arm}_t{thr}_{rep}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "b2_main", "b3_inf", "b2_heavy", "b2_sl2_timing", "b2_aux8t"])
    ap.add_argument("--cpu-limit", type=float, default=None, help="override soft cumulative CPU guard (seconds)")
    args = ap.parse_args()

    assert __debug__ and sys.flags.dont_write_bytecode and sys.flags.utf8_mode
    keys, base_dir, threads, allow_reserved, infinite_budget = make_schedule(args.stage)
    base_dir.mkdir(parents=True, exist_ok=True)
    env = loader.build_environment(threads)
    psutil.Process().cpu_affinity([16])

    prior = loader.total_recorded_cpu_s()
    soft_cap = args.cpu_limit if args.cpu_limit is not None else loader.CPU_CAP_S
    if args.stage in ("b2_heavy", "b2_sl2_timing") and args.cpu_limit is None:
        soft_cap = loader.PRIORITY_GATE_S
    if args.stage == "b2_aux8t" and args.cpu_limit is None:
        soft_cap = loader.AUX8T_RESERVE_S

    t0_w = time.perf_counter()
    batch_cpu = 0.0
    batch_peak = 0
    executed = 0
    stopped_early = False

    print(f"[{args.stage}] planned={len(keys)} threads={threads} prior_cpu_s={prior:.1f} soft_cap={soft_cap:.1f}", flush=True)
    for i, key in enumerate(keys, 1):
        folder = base_dir / slug(args.stage, key)
        if folder.exists():
            loader.check_seal(folder)
            continue
        arm = key[2]
        if prior + batch_cpu + (arm * 2 if threads == 8 else arm) + 10.0 > soft_cap:
            print(f"[{args.stage}] BUDGET GUARD reached at {i}/{len(keys)}: {prior + batch_cpu:.1f}s > {soft_cap:.1f}s", flush=True)
            stopped_early = True
            break
        s = run_cell(
            folder, args.stage, key, env,
            allow_reserved=allow_reserved,
            infinite_budget=infinite_budget,
        )
        cost = (s["cpu_ns"] + s["supervisor_cpu_ns"]) / NS
        batch_cpu += cost
        batch_peak = max(batch_peak, s["peak_rss_bytes"])
        executed += 1
        if s["termination"] not in ("RETURNED", "TIMEOUT"):
            print(f"[{args.stage}] WARN cell {folder.name} term={s['termination']} rc={s['exit_code']}", flush=True)
        if executed % 16 == 0 or i == len(keys) or args.stage in ("preflight", "b2_heavy"):
            print(
                f"[{args.stage}] {i}/{len(keys)} exec={executed} last={folder.name} "
                f"term={s['termination']} wall={s['wall_ns']/NS:.2f}s cum_cpu={prior+batch_cpu:.1f}s "
                f"peak_MiB={batch_peak/(1024*1024):.1f}",
                flush=True,
            )

    wall_s = time.perf_counter() - t0_w
    if executed > 0:
        loader.record_compute(
            args.stage,
            "run",
            "formal_experiments/supervise_s4.py",
            executed,
            batch_cpu,
            wall_s,
            batch_peak,
            0,
            "PARTIAL_BUDGET_GUARD" if stopped_early else "OK",
            f"threads={threads},allow_reserved={allow_reserved},inf={infinite_budget},planned={len(keys)}",
        )
    print(f"[{args.stage}] DONE exec={executed}/{len(keys)} batch_cpu_s={batch_cpu:.2f} wall_s={wall_s:.2f} stopped_early={stopped_early}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
