"""Release and research gates. No parameters are selected using a p-value."""
from pathlib import Path
import re
import sys
from fractions import Fraction
from collections import Counter

HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/"experiments"))
from ledger import (REG,ROOT,HERE,IMPL,VAL,sha,ep,locked,algorithms,read,git,dump,utc,TUNE,SEL,
                    check_seal,RUNS)
from design import TRIAL_LOCK,FINAL_LOCK,USAGE,TRIAL,schedule,slug,options,check_query


def source(trial):
    locked()
    spec=read(ROOT/"stage2_candidates/tier1.json")
    base=HERE/"development" if trial else IMPL/"native"
    cfg=read(IMPL/"config.json")
    assert sha(IMPL/"config.json")==spec["files"]["BEX/config.json"]
    assert sha(base/"network.hpp")==spec["files"]["native/network.hpp"]
    for rel,sig in spec["upstream"].items():
        if not rel.endswith(".md"):
            assert sha(ROOT/rel)==sig
    assert not git("diff","--name-only","P2A_r1","--","stage2_candidates")
    assert not git("diff","--name-only","P1_r1","--","01_problem_and_protocol")
    code=algorithms(trial)
    lock=TRIAL_LOCK if trial else FINAL_LOCK
    if lock.exists():
        assert read(lock)["code"]==code, "unreviewed branch or parameter"
    text={q.name:q.read_text(encoding="utf8") for q in base.iterdir() if q.suffix in (".cpp",".hpp")}
    native="\n".join(text.values())
    txn=text["transaction.hpp"]
    bex=text["method.hpp"]
    net=text["network.hpp"]
    worker=(HERE/"worker.py").read_text(encoding="utf8")
    bridge=((base if trial else IMPL)/"core_impl.py").read_text(encoding="utf8")
    # Presence tests are drift canaries. The exact source roster, decision logs,
    # executed micro checks and full-plan independent replay are also mandatory.
    semantic={
        "objective":all(f in txn for f in ("hist.pack()","delta.hist.improves()","delta.apply()")),
        "variables":all(f in txn for f in ("!z.legal(","z.limit[t]","!validRow(","!z.dem[d].h[t]")),
        "native_metrics":"p&1" in net and "1000000" in net and "ep.Receipt(" in worker,
        "preprocessing":"ep.load_dev(name)" in worker and "len(reads)==3" in worker and "z->init()" in native,
        "information":"sys.addaudithook(hook)" in worker and "stop=deadline-reserve" in worker,
        "domain":"z.K" in text["proposals.hpp"] and "r.transaction(" in bex and "intervals(" in bex
    }
    assert all(semantic.values()),semantic
    banned=r"(?i)(set[ab][-_]\d|tdp|bellman|eps_pin|_dev_hash|load_dev|sprint|ticket|read_csv|\.json\.gz|[a-z]:\\|fstream|fopen|popen|system\s*\()"
    assert not re.search(banned,native+"\n"+bridge), "named case or foreign dependency"
    assert not re.search(r"(?i)if\s*\([^)\n]*(instance|dataset|filename|seed)",native)
    assert "if(method==2)bex::solve" in native and "steel::solve" in native
    assert not re.search(r"(?i)\b(tdp|bellman)\b", (HERE/"baselines/sl3_cpp.hpp").read_text(encoding="utf8"))
    assert (cfg["sweeps"],cfg["fanout"],cfg["initial_passes"])==(4,4,2)
    assert len(TUNE)==len(SEL)==8 and set(SEL)&set(TUNE)==set()
    tests=["soundness","adapter","steel"]
    for key in tests:
        log=(VAL/"logs"/(("trial_" if trial else "release_")+key+".log")).read_text(encoding="utf-8-sig")
        assert {"soundness":"18 micro 17 feasible 95 ranks 74 plans OK",
                "adapter":"adapter tests OK","steel":"C++ SL3 exact R entries"}[key] in log
        assert "Traceback" not in log
    return semantic


def group(stage,method,names,limit):
    from judge import getscore,runrecord,check_metrics,SCORES
    out=[]
    for n in names:
        key=(n,method,limit,0)
        p=RUNS/slug(stage,key)
        if n in SEL and not (VAL/(stage+"_gate.json")).exists():
            check_query(stage,key)
        check_seal(p)
        check_seal(SCORES/p.name)
        r=runrecord(p)
        a=getscore(p)
        env=read(p/"environment.json")
        assert env["options"]==options(stage,method)
        assert env["code"]==read(TRIAL_LOCK if env["trial"] else FINAL_LOCK)["code"]
        assert env["dataset_digest"]==ep._DEV_HASH[n]
        assert (r.instance,r.method,r.limit_s,r.replicate)==key
        check_metrics(p,r,a)
        out.append(a)
    return out


def qualify(x):
    return bool(x and x["eligible"] and x["termination"]=="RETURNED" and x["total_ns"]<=x["limit_s"]*10**9
                and not x["fallback"] and x["zero_vol_budget_sum"]==0 and x["threads"]==1)


def changes(test,base):
    pairs=[ep.paired(x,y) for x,y in zip(test,base,strict=True)]
    sign=Counter(z["result"] for z in pairs)
    hard=all(map(qualify,test+base))
    row=dict(hard=hard,pairs=len(pairs),counts=dict(sign))
    if not hard:
        return dict(row,passed=False)
    def costs(data):
        return dict(edit=sum(x["sum_dist"] for x in data),
            saturated=sum(x["max_budget_sat"]==1 for x in data),
            excess=str(sum(x["sum_excess_period_mlu"] for x in data)),
            total=sum(x["total_ns"] for x in data),tail=max(x["total_ns"] for x in data),
            rss=max(x["peak_rss_bytes"] for x in data))
    x,y=costs(test),costs(base)
    w=REG["resources"]
    perf=all(x[k]*100<=y[k]*(100+w["wall_relative_percent"]) for k in ("total","tail"))
    mem=x["rss"]*100<=y["rss"]*(100+w["rss_relative_percent"])
    quality=sign["LOSS"]==0 and not any(t["created_overload"] for t in pairs)
    secondary=(Fraction(x["excess"])<=Fraction(y["excess"]) and x["edit"]<=y["edit"]
               and x["saturated"]<=y["saturated"])
    benefit=(y["edit"]-x["edit"]>=w["edit_sesoi"] or
             any(r["first_rank"]==1 and r["result"]=="WIN" for r in pairs))
    return dict(row,test=x,base=y,quality=quality,secondary=secondary,benefit=benefit,
                time_band=perf,rss_band=mem,passed=all((perf,mem,quality,secondary,benefit)))


def screen(stage):
    semantic=source(True)
    assert stage in ("tune","confirm")
    if stage=="confirm":
        provisional=read(VAL/"tune_gate.json")["provisional"]
        assert provisional in REG["prior_order"]
        methods=["BEX-"+provisional]
        names=SEL
    else:
        methods=TRIAL[1:]
        names=TUNE
    result={}
    for m in methods:
        result[m.split("-")[1]]={str(a):changes(group(stage,m,names,a),group(stage,TRIAL[0],names,a))
                                  for a in REG["arms"]}
    keep=next((k for k in REG["prior_order"] if k in result and
               all(z["passed"] for z in result[k].values())),"unchanged")
    stop=any(not z["hard"] for q in result.values() for z in q.values())
    return dict(stage=stage,semantic=semantic,rule="bd30241",details=result,
                provisional=keep if not stop else "unchanged",
                action=("Stop" if stop else "Keep" if keep!="unchanged" else "Rollback"))


def final_challenge(index,roster):
    """Full list of threats, same-arm pairing, no mean substitution or treating failures as wins."""
    def compare(name,arm):
        pairs=[]
        for n in TUNE+SEL:
            cur=index[(n,"BEX",arm,0)]
            opp=index[(n,name,arm,0)]
            pairs.append(ep.paired(cur,opp))
        tally=Counter(q["result"] for q in pairs)
        return dict(counts=dict(tally),has_advantage=(tally["WIN"]>tally["LOSS"] and
            tally["SELF_FAIL"]<=tally["OTHER_FAIL"]),majority=tally["WIN"]>len(pairs)//2,
            peak_losses=sum(bool(q.get("rank1_backslide")) for q in pairs))
    names=[m for m in roster if m!="BEX"]+REG["derived"]
    rows={name:{str(a):compare(name,a) for a in REG["arms"]} for name in names}
    net=all(r["has_advantage"] for n in REG["inference"]["confirmatory_proposal"] for r in rows[n].values())
    hard=all(qualify(v) for k,v in index.items() if k[1]=="BEX")
    # An ablation must also be challenged under the actual tied starts on micro Hx.
    hx="discriminator Hx" in (VAL/"logs/release_soundness.log").read_text(encoding="utf-8-sig")
    necessary=any(v["counts"].get("WIN",0)>0 for v in rows["BEX-1stOnly"].values()) and hx
    return dict(hard=hard,net_signal=net,pair_witness=necessary,comparisons=rows,
                action="Keep" if hard and net and necessary else "Stop")


def validated_policy():
    q=read(VAL/"tune_gate.json")
    assert q["action"]!="Stop"
    if q["provisional"]!="unchanged":
        q=read(VAL/"confirm_gate.json")
        assert q["action"]!="Stop"
    return q["provisional"]


if __name__=="__main__":
    assert __debug__ and sys.flags.dont_write_bytecode and sys.flags.utf8_mode
    task,=sys.argv[1:]
    if task in ("trial","final"):
        trial=task=="trial"
        semantic=source(trial)
        stages=["pilot","tune","confirm"] if trial else ["main","heavy","repeat","repeat300","supp0","supp2"]
        lock=TRIAL_LOCK if trial else FINAL_LOCK
        dump(lock,dict(code=algorithms(trial),utc=utc(),policy="unchanged" if trial else validated_policy(),
                   stages=stages,reserve_s=1800,guard=sha(Path(__file__)),semantic=semantic))
        print(lock.name,sha(lock))
    elif task in ("tune","confirm"):
        out=screen(task)
        dump(VAL/(task+"_gate.json"),out)
        print(out["action"] if task=="confirm" else out)
    else:
        raise SystemExit("unknown operation")
