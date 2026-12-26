"""Resource log. Uninstrumented work receives fixed allowances, never a fictitious measurement."""
import sys
from pathlib import Path
import psutil
HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/"experiments"))

from ledger import (RUNS, REG, read)
from panel import (RESULTS, deliver, registered, formal_stages)
from judge import SCORES
from design import (schedule, slug, spent, FINAL_LOCK)
from allocation import PLAN, decision, required_spend

NS=10**9
ALLOWANCE={
    "toolchain_setup_and_prechecks":300,
    "auxiliary_probes_power_diagnostics":300,
    "scorer_startup_input_and_seal_costs":200,
    "tabulation_integrity_reruns_and_00B_exit":700,
    "preparation_git_and_launch_overheads":300,
}


def actual():
    assert read(PLAN)==decision(required_spend()/NS)
    assert read(PLAN)["sel"]==registered()
    stats=[]
    for stage in ["pilot","tune",*formal_stages(registered())]:
        for pool in ("tune","sel"):
            keys=schedule(stage,"unchanged",pool)
            if not keys:
                continue
            cells=[RUNS/slug(stage,k) for k in keys]
            executions=[read(p/"status.json") for p in cells]
            judgements=[read(SCORES/p.name/"status.json") for p in cells]
            for phase,group in [("run",executions),("judge",judgements)]:
                child=sum(s["cpu_ns"] for s in group)
                observer=sum(s.get("supervisor_cpu_ns",0) for s in group)
                wall=sum(s["wall_ns"] for s in group)
                peak=max(s["peak_rss_bytes"] for s in group)
                stats.append(dict(stage=stage,pool="2B-Tune" if pool=="tune" else "2A-Sel",phase=phase,
                    kind="recorded",cells=len(group),process_cpu_ns=child,
                    monitor_cpu_ns=observer,cpu_s=(child+observer)/NS,wall_s=wall/NS,
                    peak_bytes=peak,peak_MiB=peak/2**20,
                    rebindings=sum(s.get("identical_to") is not None for s in group)))
    amount=spent()
    assert sum(a["process_cpu_ns"]+a["monitor_cpu_ns"] for a in stats)==amount["total"]
    assert len(list(RUNS.iterdir()))==len(list(SCORES.iterdir()))==sum(
        r["cells"] for r in stats if r["phase"]=="run")
    return stats


def files():
    stats=actual()
    reserve=read(FINAL_LOCK)["reserve_s"]
    assert sum(ALLOWANCE.values())==reserve
    measured=sum(x["cpu_s"] for x in stats)
    peak=max(x["peak_bytes"] for x in stats)
    cap=REG["cpu_cap_s"]
    assert round(measured,8)==round(spent()["total"]/NS,8)
    assert measured+reserve<=cap and peak<=REG["rss"]
    rows=stats+[dict(stage=k,phase="allowance",kind="allocation_not_measurement",cpu_s=v)
                for k,v in ALLOWANCE.items()]
    rows.extend([dict(stage="measured_cells",phase="subtotal",kind="sum",cpu_s=measured,peak_bytes=peak,
                      peak_MiB=peak/2**20),dict(stage="with_allowances",phase="total",kind="sum",
                      cpu_s=measured+reserve,cap_s=cap,headroom_s=cap-reserve-measured)])
    return {"compute.csv":rows}


if __name__=="__main__":
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    psutil.Process().cpu_affinity([16])
    assert sys.argv[1:] in ([],["--create"])
    data=files()
    deliver(RESULTS,data,bool(sys.argv[1:]))
    print(data["compute.csv"][-2:])
