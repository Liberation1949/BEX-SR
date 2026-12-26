"""Independent post-run exact scorer for Stage 4 (uses frozen ep.RunRecord.scored()).

Rebinds identical solution.json bytes ONLY within the same (instance, infinite_budget)
to avoid redundant Fraction evaluation while rebinding all receipts, resources, and
eligibility flags per cell. Never shares scores across upstream stages.
"""
from __future__ import annotations

import argparse
from array import array
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import loader  # noqa: E402
import eval_protocol as ep  # noqa: E402
from mcf_references import load_ref_lower  # noqa: E402

RANKS = (1, 2, 5, 10, 14, 20, 37, 100)


def integer_file(f: Path) -> array:
    assert sys.byteorder == "little"
    v = array("q")
    v.frombytes(f.read_bytes())
    return v


def plan_for(z, path: Path):
    obj = json.loads(
        (path / "solution.json").read_bytes(),
        object_pairs_hook=ep._unique_pairs,
        parse_constant=ep._reject,
    )
    assert list(obj) == ["srpaths"]
    return ep.from_srpaths(z, obj["srpaths"])


def runrecord(path: Path) -> ep.RunRecord:
    rr = loader.read(path / "record.json")
    if rr["saved"] is not None:
        rr["saved"] = ep.Receipt(**rr["saved"])
    return ep.RunRecord(**rr)


def serialize(x):
    if isinstance(x, Q):
        return str(x)
    raise TypeError(type(x))


def getscore(score_dir: Path):
    data = json.loads(gzip.decompress((score_dir / "metrics.json.gz").read_bytes()))
    if data is None:
        return None
    for k in ("mcf_rounding_residual", "max_budget_sat", "sum_excess_period_mlu"):
        data[k] = Q(data[k])
    data["period_mlu"] = tuple(map(Q, data["period_mlu"]))
    for k in ("lex_ticks", "budget_used"):
        data[k] = tuple(data[k])
    data["rank_ticks"] = {int(k): v for k, v in data["rank_ticks"].items()}
    return data


def check_metrics(path: Path, r: ep.RunRecord, data) -> None:
    if data is None:
        assert r.saved is None and r.termination != "RETURNED"
        return
    a = r.saved
    assert a is not None and data["feasible"]
    assert data["elapsed_ns"] == a.elapsed_ns and data["timely"] == a.timely and data["fallback"] == a.fallback
    for k in ("instance", "method", "limit_s", "threads", "replicate", "termination", "total_ns", "cpu_ns", "peak_rss_bytes"):
        assert data[k] == getattr(r, k)
    d = loader.read(path / "detail.json")
    vec = tuple(sorted(integer_file(path / "ticks.bin"), reverse=True))
    assert vec == data["lex_ticks"] and tuple(d["top"]) == vec[:100]
    assert {i: vec[i - 1] if len(vec) >= i else None for i in RANKS} == data["rank_ticks"]
    assert tuple(d["costs"]) == data["budget_used"] and sum(d["costs"]) == data["sum_dist"]
    assert data["zero_vol_budget_sum"] == d["zero"]
    assert data["permanent_zero_sum"] == d["permanent"]
    assert data["transient_zero_sum"] == d["zero"] - d["permanent"]
    assert data["mcf_rounding_residual"] == 0, f"nonzero mcf residual: {data['mcf_rounding_residual']}"


def rebind(path: Path, r: ep.RunRecord, prior: Path, score_root: Path, ref_root: Path, digest: str):
    loader.check_seal(prior)
    loader.check_seal(score_root / prior.name)
    old = loader.read(score_root / prior.name / "status.json")
    assert old["source_sha"] == loader.sha(prior / "seal.json") and old["identical_to"] is None
    assert old["reference_sha"] == loader.sha(ref_root / r.instance / "seal.json")
    assert (prior / "solution.json").read_bytes() == (path / "solution.json").read_bytes()
    data = getscore(score_root / prior.name)
    assert r.instance == data["instance"] and old["base"] == digest
    a = r.saved
    valid = (
        a.timely
        and not a.fallback
        and data["zero_vol_budget_sum"] == 0
        and a.peak_rss_bytes <= ep.MAX_RSS_BYTES
        and r.peak_rss_bytes <= ep.MAX_RSS_BYTES
        and r.termination in {"RETURNED", "TIMEOUT"}
    )
    return dict(
        data,
        replicate=a.replicate,
        timely=a.timely,
        fallback=a.fallback,
        eligible=valid,
        elapsed_ns=a.elapsed_ns,
        limit_s=a.limit_s,
        threads=a.threads,
        instance=r.instance,
        method=r.method,
        termination=r.termination,
        total_ns=r.total_ns,
        cpu_ns=r.cpu_ns,
        peak_rss_bytes=r.peak_rss_bytes,
    )


def score_cell(
    path: Path,
    z,
    base_ref,
    digest: str,
    cache: dict[tuple[str, bool], Path],
    score_root: Path,
    ref_root: Path,
    infinite_budget: bool,
) -> dict:
    tick0 = time.perf_counter_ns()
    cpu0 = time.process_time_ns()
    r = runrecord(path)
    folder = score_root / path.name
    loader.check_seal(path)

    prior = None
    ckey = None
    if r.saved:
        ckey = (loader.sha(path / "solution.json"), infinite_budget)
        prior = cache.get(ckey)

    pre = time.process_time_ns()
    if prior is not None:
        result = rebind(path, r, prior, score_root, ref_root, digest)
    else:
        plan = plan_for(z, path) if r.saved else None
        result = r.scored(z, plan, base_ref)
        if r.saved and ckey is not None:
            cache[ckey] = path
    exact_ns = time.process_time_ns() - pre
    check_metrics(path, r, result)

    folder.mkdir(parents=True, exist_ok=False)
    buf = json.dumps(result, default=serialize, separators=(",", ":"), allow_nan=False)
    (folder / "metrics.json.gz").write_bytes(gzip.compress(buf.encode("utf-8"), compresslevel=2, mtime=0))
    assert getscore(folder) == result
    meta = dict(
        utc=loader.utc(),
        run_id=path.name,
        instance=r.instance,
        stage=loader.read(path / "status.json")["stage"],
        infinite_budget=infinite_budget,
        record_sha=loader.sha(path / "record.json"),
        source_sha=loader.sha(path / "seal.json"),
        reference_sha=loader.sha(ref_root / r.instance / "seal.json"),
        base=digest,
        p1="P1_r1",
        scorer="eval_protocol.RunRecord.scored",
        exact_cpu_ns=exact_ns,
        identical_to=prior.name if prior else None,
        judge_sha=loader.sha(Path(__file__)),
        cpu_ns=time.process_time_ns() - cpu0,
        wall_ns=time.perf_counter_ns() - tick0,
        peak_rss_bytes=psutil.Process().memory_info().peak_wset,
    )
    loader.dump(folder / "status.json", meta)
    loader.seal(folder)
    return meta


def judge_stage(stage: str) -> int:
    psutil.Process().cpu_affinity([6])
    if stage == "preflight":
        run_root = HERE / "preflight" / "runs"
        score_root = HERE / "preflight" / "judgements"
        ref_root = HERE / "preflight" / "references"
        allow_reserved = False
    else:
        run_root = loader.RUNS
        score_root = loader.JUDGEMENTS
        ref_root = loader.REFS
        allow_reserved = True

    score_root.mkdir(parents=True, exist_ok=True)
    by_inst: dict[tuple[str, bool], list[Path]] = {}
    for p in sorted(run_root.iterdir()):
        if not p.is_dir() or not (p / "seal.json").is_file():
            continue
        st = loader.read(p / "status.json")
        if st["stage"] != stage:
            continue
        inf_b = bool(st.get("infinite_budget", False))
        inst_name = loader.read(p / "record.json")["instance"]
        by_inst.setdefault((inst_name, inf_b), []).append(p)

    t0_w = time.perf_counter()
    t0_c = time.process_time()
    max_rss = 0
    count = 0
    rebinds = 0
    for (inst_name, inf_b), paths in sorted(by_inst.items()):
        z, digest, _ = loader.load_instance(inst_name, allow_reserved=allow_reserved, infinite_budget=inf_b)
        base_ref = load_ref_lower(inst_name, ref_root)
        cache: dict[tuple[str, bool], Path] = {}
        # Register any previously scored non-rebound cells in cache
        for p in paths:
            sdir = score_root / p.name
            if sdir.exists():
                loader.check_seal(sdir)
                st = loader.read(sdir / "status.json")
                if st["identical_to"] is None:
                    rr = runrecord(p)
                    if rr.saved:
                        cache[(loader.sha(p / "solution.json"), inf_b)] = p
        for p in paths:
            sdir = score_root / p.name
            if sdir.exists():
                continue
            meta = score_cell(p, z, base_ref, digest, cache, score_root, ref_root, inf_b)
            max_rss = max(max_rss, meta["peak_rss_bytes"])
            if meta["identical_to"] is not None:
                rebinds += 1
            count += 1
        print(f"[judge {stage}] {inst_name} (inf={inf_b}) total_paths={len(paths)} new={count} rebinds={rebinds} cpu={time.process_time()-t0_c:.1f}s", flush=True)

    cpu_s = time.process_time() - t0_c
    wall_s = time.perf_counter() - t0_w
    if count > 0 and stage != "preflight":
        loader.record_compute(
            stage, "judge", "formal_experiments/judge_s4.py",
            count, cpu_s, wall_s, max_rss, 0, "OK", f"rebinds={rebinds}",
        )
    print(f"[judge {stage}] DONE new={count} rebinds={rebinds} cpu_s={cpu_s:.2f} wall_s={wall_s:.2f}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preflight", "b2_main", "b3_inf", "b2_heavy", "b2_sl2_timing", "b2_aux8t"])
    args = ap.parse_args()
    return judge_stage(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
