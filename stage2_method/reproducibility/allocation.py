"""Only recorded resource costs affect optional whole-panel repeats. Never inspect a score here."""
from pathlib import Path
from statistics import median
import csv
import sys
import json
import psutil

HOME=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HOME/"experiments")]
from ledger import REG,TUNE,DEV,VAL,ROOT,RUNS,read,dump,sha
from design import FINAL_LOCK,USAGE,schedule,slug,spent
from judge import SCORES

SOURCES=ROOT/"stage2_candidates/results/run_manifest.csv"
PLAN=VAL/"repeat_allocation.json"
PRIMARY=["main","heavy","repeat","repeat300"]
OPTIONS=[[],["supp0"],["supp0","supp2"]]


def estimates():
    prior={}
    scoring={n:[] for n in DEV}
    with SOURCES.open(encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            if r["stage"] not in ("main","zero"):
                continue
            n,m,a=r["instance"],r["method"],int(r["limit_s"])
            prior[n,m,a]=int(r["total_ns"])/1e9
            scoring[n].append(int(r["judge_cpu_ns"])/1e9)
    # A separate 20% margin for an independent score on every row, no cache credit.
    unit={n:1.20*median(v)+.04 for n,v in scoring.items()}
    def costs(stages,pool):
        total,judge,nkeys=0.,0.,0
        for stage in stages:
            for n,m,a,r in schedule(stage,"unchanged",pool):
                if n in TUNE:
                    ref=read(RUNS/slug("main",(n,m,a,0))/"status.json")["wall_ns"]/1e9
                else:
                    # Native SL3: Python SL3 measured cost as anchor. Give it the full 10s
                    # and at least its 15s stale interval at 60s. No C++ speedup assumed.
                    shadow="SL3" if m=="SL3-Cpp" else "BEX_0" if m.startswith("BEX_0") else (
                            "BEX" if m.startswith("BEX") else m)
                    ref=prior[n,shadow,a]
                    if m=="SL3-Cpp":
                        ref=max(ref,min(a,15.))
                total+=min(a,ref*1.20+.15)*1.02+.02
                judge+=unit[n]
                nkeys+=1
        return dict(cells=nkeys,run_s=round(total,3),judge_s=round(judge,3))
    return dict(sel_required=costs(["main","repeat"],"sel"),choices=[
        dict(append=opt,tune=costs(opt,"tune"),sel=costs(opt,"sel")) for opt in OPTIONS])


def decision(used):
    e=estimates()
    cap=REG["cpu_cap_s"]
    reserve=read(FINAL_LOCK)["reserve_s"]
    remain=cap-reserve-used
    def cost(data):
        return data["run_s"]+data["judge_s"]
    minimum=cost(e["sel_required"])
    chosen=[]
    for x in e["choices"]:
        v=minimum+cost(x["sel"])+cost(x["tune"])
        x.update(forecast_remaining_s=round(v,3),forecast_headroom_s=round(remain-v,3))
        if v<=remain:
            chosen=x["append"]
    return dict(before_s=used,cap_s=cap,reserve_s=reserve,resource_model=sha(Path(__file__)),
        cost_reference=sha(SOURCES),known_stages=["pilot","tune",*PRIMARY],
        assumption="cold wall +20% and 0.15s, capped at arm, plus 2% and .02s monitor per key. "
               "Independent judgement at 120% prior median plus .04s, no reuse credit. "
               "Forecast only. Enforced per-cell guard takes precedence.",
        estimates=e,append=chosen,sel=["main","repeat",*chosen])


def required_spend():
    count=0
    for s in ["pilot","tune",*PRIMARY]:
        for k in schedule(s,"unchanged","tune"):
            p=RUNS/slug(s,k)
            q=SCORES/p.name
            assert (p/"seal.json").is_file() and (q/"seal.json").is_file()
            r=read(p/"status.json")
            count+=r["cpu_ns"]+r["supervisor_cpu_ns"]+read(q/"status.json")["cpu_ns"]
    return count


def check(create=False):
    used=required_spend()
    if create:
        assert used==spent()["total"] and not USAGE.exists()
        dump(PLAN,decision(used/1e9))
    assert read(PLAN)==decision(used/1e9)
    print(json.dumps(read(PLAN),indent=2))


if __name__=="__main__":
    psutil.Process().cpu_affinity([16])
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    assert sys.argv[1:] in ([],["--create"])
    check(bool(sys.argv[1:]))
