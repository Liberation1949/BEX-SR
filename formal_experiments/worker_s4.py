"""Cold one-cell worker for Stage 4 (isolated from upstream scores/references).

Strictly reads ONLY the approved 3 .json.gz files for the single target instance.
Uses unmodified stage2_method/implementation/engine.dll (c6f6d1a17879).
For threads==1, imports unmodified stage2_method/experiments/baselines.
For threads==8, imports formal_experiments/baselines_8t (HiGHS threads=8).
"""
from __future__ import annotations

from dataclasses import asdict
import gzip
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P1_DIR = ROOT / "01_problem_and_protocol"
S2_IMPL = ROOT / "stage2_method" / "implementation"
S2_EXP = ROOT / "stage2_method" / "experiments"

sys.path[:0] = [str(HERE), str(S2_IMPL), str(P1_DIR)]

import psutil  # noqa: E402
import eval_protocol as ep  # noqa: E402
import loader  # noqa: E402
from core_impl import Engine, EVENT  # noqa: E402


def write(path: Path, data: bytes) -> None:
    with path.open("xb") as f:
        f.write(data)


def dump(path: Path, obj) -> None:
    write(path, (json.dumps(obj, allow_nan=False, sort_keys=True) + "\n").encode("utf-8"))


def data_gate(name: str, allow_reserved: bool):
    if name in ep.DEV:
        pass
    elif allow_reserved and name in ep.RESERVED:
        pass
    else:
        raise PermissionError(f"Blocked instance {name!r}")
    allowed = {f"{name}-{p}.json.gz" for p in ("net", "tm", "scenario")}
    reads: list[str] = []
    root = str(ROOT).lower().replace("/", "\\")
    expected = {os.path.abspath(str(ep.ARCHIVE / name[:4] / x)).lower().replace("/", "\\") for x in allowed}
    forbidden_parts = (
        "\\01_literature\\", "\\02_reproduction\\", "\\03_problem_mining\\", "\\04_spike\\",
        "\\stage2_candidates\\", "\\stage3_audit\\", "\\memory\\",
        "\\references\\", "\\judgements\\", "\\validation\\", "\\theory\\", "\\development_logs\\",
        "\\formal_experiments\\data_csv\\", "\\formal_experiments\\stats\\",
        "\\formal_experiments\\reports\\", "\\formal_experiments\\preflight\\",
        "\\stage2_method\\experiments\\runs\\", "\\stage2_method\\experiments\\results\\",
    )
    cwd_norm = os.path.abspath(str(Path.cwd())).lower().replace("/", "\\")

    def hook(event, args):
        if event == "subprocess.Popen":
            raise PermissionError("no child processes allowed in worker")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = os.path.abspath(os.fsdecode(args[0])).lower().replace("/", "\\")
        if "科研资源库" in path:
            fname = os.path.basename(path)
            if path not in expected or fname in reads or len(reads) >= 3:
                raise PermissionError(f"Blocked shared library open: {path}")
            reads.append(fname)
        if path.startswith(root) and any(s in path for s in forbidden_parts):
            parent = os.path.dirname(path)
            mode = args[1] if len(args) > 1 else ""
            if parent != cwd_norm or mode not in ("x", "w", "xb", "wb"):
                raise PermissionError(f"Blocked side input: {path} (mode={mode})")

    sys.addaudithook(hook)
    return reads


def main() -> None:
    # Args: name label arm threads rep start_ns allow_reserved infinite_budget
    name, label, arm_s, threads_s, rep_s, start_s, allow_res_s, inf_bud_s = sys.argv[1:]
    arm = int(arm_s)
    threads = int(threads_s)
    rep = int(rep_s)
    start = int(start_s)
    allow_reserved = bool(int(allow_res_s))
    infinite_budget = bool(int(inf_bud_s))

    assert arm in ep.BUDGETS_S
    assert threads in ep.THREADS
    assert rep in (0, 1, 2)
    method = "BEX" if label.startswith("BEX") else label
    assert method in ("BEX", "SL3-Cpp", *ep.BASELINES), f"unknown label: {label}"
    if infinite_budget:
        assert label == "BEX_inf"

    process = psutil.Process()
    expected_cores = [6] if threads == 1 else list(range(8))
    if not sys.flags.dont_write_bytecode or sorted(process.cpu_affinity()) != expected_cores:
        raise RuntimeError(f"worker launch check failed: affinity={process.cpu_affinity()} expected={expected_cores}")

    reads = data_gate(name, allow_reserved)
    now = time.perf_counter_ns
    deadline = start + arm * 10**9

    t0 = now()
    z, input_digest, per_file_sha = loader.load_instance(
        name,
        allow_reserved=allow_reserved,
        infinite_budget=infinite_budget,
    )
    assert len(reads) == 3
    t1 = now()
    u = Engine(z)
    t2 = now()
    use_peel = method.startswith("SL") or (method == "BEX" and "NoCert" not in label)
    if use_peel:
        u.certify()
    t3 = now()

    stats: dict = {}
    events: list = []
    extra_cert = 0
    fallback = False
    reserve = 200_000_000 + min(1_000_000_000, z.T * len(z.demands) * 4600)
    stop = deadline - reserve
    conf: dict = {}

    if method in ("BEX", "SL3-Cpp"):
        conf = json.loads((S2_IMPL / "config.json").read_text(encoding="utf-8"))
        if stop <= now():
            raise TimeoutError("no search time remaining after cold start")
        trace_origin = now() - start
        stats, events = u.solve(
            method,
            stop - now(),
            conf,
            seed=rep,
            same=(label == "BEX_0"),
            cert=use_peel,
            coupled=(method == "BEX" and "1st" not in label),
        )
        extra_cert = stats["locks_ns"]
        for row in events:
            row[0] += trace_origin
        if use_peel:
            a = now()
            u.lock()
            extra_cert += now() - a
    elif method == "OR_DEFAULT":
        pass  # deliberate P1 anchor
    else:
        if threads == 8:
            sys.path.insert(0, str(HERE))
            from baselines_8t.adapter import execute
            stats, extra_cert, fallback = execute(method, u, rep, stop, n_threads=8)
        else:
            sys.path.insert(0, str(S2_EXP))
            from baselines.adapter import execute
            stats, extra_cert, fallback = execute(method, u, rep, stop)
        if method == "SL3":
            events = stats.pop("_events")
            for row in events:
                row[0] -= start

    t4 = now()
    records = u.sparse()
    raw, ticks, info = u.state()
    assert (not events or events[-1][0] <= t4 - start) and len(reads) == 3
    assert info[-2] == 0 or method in ep.BASELINES

    if events:
        buf = ",".join(EVENT) + "\n" + "".join(",".join(map(str, r)) + "\n" for r in events)
        write(Path("trace.csv.gz"), gzip.compress(buf.encode("ascii"), compresslevel=1, mtime=0))
    write(Path("ticks.bin"), ticks.tobytes())
    write(Path("loads.bin"), raw.tobytes())

    meta = dict(
        stats=stats,
        config=conf,
        inputs=reads,
        per_file_sha=per_file_sha,
        units=u.units,
        scale=u.scale,
        dag_reused=u.reused,
        dag_built=u.built,
        certified=use_peel,
        prefix=u.pinned,
        infinite_budget=infinite_budget,
        initial_reduction_ns=t3 - t2,
        online_reduction_ns=extra_cert,
        costs=info[1:u.T],
        zero=info[-2],
        permanent=info[-1],
        reserve_ns=reserve,
        peak=max(ticks, default=0),
        top=sorted(ticks, reverse=True)[:100],
        nondefault=len(records),
        process_id=os.getpid(),
        start_ns=start,
        logical_core=sorted(process.cpu_affinity()),
        input_digest=input_digest,
        method=label,
        instance=name,
        threads=threads,
        codepath="native" if method not in ep.BASELINES else ("CoW_8t" if threads == 8 else "CoW_1t"),
    )
    dump(Path("detail.json"), meta)
    dump(Path("solution.json"), dict(srpaths=records))
    end = now()
    launcher = process.parent()
    parent_ct = launcher.cpu_times()
    receipt = ep.Receipt(
        arm,
        threads,
        t1 - t0,
        t2 - t1,
        t3 - t2 + extra_cert,
        t4 - t3 - extra_cert,
        end - t4,
        end - start,
        time.process_time_ns() + round((parent_ct.user + parent_ct.system) * 1e9),
        process.memory_info().rss + launcher.memory_info().rss,
        bool(fallback),
        rep,
    )
    dump(Path("receipt.json"), asdict(receipt))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
