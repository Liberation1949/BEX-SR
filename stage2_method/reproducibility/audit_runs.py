"""Read-only proof of panel, receipts, physical loads, prefixes and primitive bounds."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction as Q
from pathlib import Path
import gzip
import hashlib
import sys
import time

from ledger import (DEV,HERE,IMPL,REG,RUNS,TUNE,VAL,THREADS,P1,ep,git,read,sha)
from design import (FINAL_LOCK,TRIAL_LOCK,SCREEN,USAGE,slug,schedule,spent)
from judge import SCORES,REF,rebind,refs
from panel import registered,panel,staged,formal_stages,valid
from references import verify_reference,SPRINT
from certificate_audit import CertifiedNetwork

PYTHON=Path(r"python")


def samples(p,s,r):
    with gzip.open(p/"rss.csv.gz","rt",encoding="ascii") as f:
        assert next(f)=="elapsed_ns,rss_bytes\n"
        last=n=maxrss=max_pre=0
        for row in f:
            t,v=map(int,row.strip().split(","))
            assert last<=t<=r.total_ns and 0<=v<=r.peak_rss_bytes
            maxrss=max(maxrss,v)
            last=t
            if r.saved and t<=r.saved.elapsed_ns:
                max_pre=max(max_pre,v)
            n+=1
    assert n==s["rss_samples"]>0
    if r.saved:
        receipt=read(p/"receipt.json")
        maxrss=max(maxrss,receipt["peak_rss_bytes"])
        receipt["peak_rss_bytes"]=max(receipt["peak_rss_bytes"],max_pre)
        assert asdict(r.saved)==receipt and r.saved.cpu_ns<=r.cpu_ns
        assert r.saved.elapsed_ns<=r.total_ns
    assert maxrss==r.peak_rss_bytes


def audit_cell(p,r,x,ref,versions):
    g,s=read(p/"environment.json"),read(p/"status.json")
    n,m,a,k=(g[h] for h in ("instance","method","arm","seed"))
    assert n==r.instance and m==r.method and a==r.limit_s and k==r.replicate
    ep.dev_only(n)
    assert g["frozen"]==P1 and g["rss_cap"]==ep.MAX_RSS_BYTES==REG["rss"]
    assert Path(g["python"])==PYTHON and g["versions"]==versions
    assert all(g["env"][f]=="1" for f in THREADS)
    assert g["env"]["CUDA_VISIBLE_DEVICES"]=="-1" and g["env"]["PYTHONDONTWRITEBYTECODE"]=="1"
    assert g["git"]==s["code_commit"]
    assert s["finished"]>=s["started"]
    assert (r.termination!="RETURNED" or (s["exit_code"]==0 and r.saved and r.total_ns<=a*10**9))
    if r.saved:
        d=read(p/"detail.json")
        assert d["logical_core"]==[6] and d["input_digest"]==ep._DEV_HASH[n]
        assert (d["instance"],d["method"],d["options"])==(n,m,g["options"])
        assert sorted(d["inputs"])==sorted(f"{n.lower()}-{h}.json.gz" for h in ("net","tm","scenario"))
        assert d["start_ns"]==s["start_ns"] and d["process_id"]==s["worker"]
        assert r.saved.reduction_ns==d["initial_reduction_ns"]+d["online_reduction_ns"]
        assert d["phase"]==("trial" if g["trial"] else "final")
        assert d["certified"]==(m.startswith("SL") or (m.startswith("BEX") and "NoCert" not in m))
        if not g["trial"] and (m.startswith("BEX") or m=="SL3-Cpp"):
            assert d["config"]==read(IMPL/"config.json")
        if m.startswith("BEX") and "1st" in m:
            assert not any(d["stats"][k] for k in ("second_searches","blocked","joint","paired"))
        assert not g["trial"] or n in TUNE
    samples(p,s,r)
    j=read(SCORES/p.name/"status.json")
    # The only change between the development and final judge was two terminal LF bytes.
    expected=(HERE/"judge.py").read_bytes()+(b"\n\n" if g["trial"] else b"")
    assert j["judge_sha"]==hashlib.sha256(expected).hexdigest()
    assert j["scorer"]=="eval_protocol.RunRecord.scored" and j["p1"]=="P1_r1"
    assert 0<=j["exact_cpu_ns"]<=j["cpu_ns"] and j["peak_rss_bytes"]<=REG["rss"]
    assert j["instance"]==n and s["finished"]<=j["utc"]
    if j["identical_to"] is not None:
        anchor=RUNS/j["identical_to"]
        assert x==rebind(p,r,anchor)
        assert g["trial"]==read(anchor/"environment.json")["trial"]
    if x:
        assert x["sum_excess_period_mlu"]==sum((max(Q(0),v-b)
                     for v,b in zip(x["period_mlu"],ref,strict=True)),Q(0))
    return j


def inventory(z,n,engine):
    # No extra raw-input channel. The caller obtains z through load_dev.
    return dict(instance=n,subset="2B-Tune" if n in TUNE else "2A-Sel",
        vertices=z.n,arcs=len(z.arcs),periods=z.T,coordinates=z.T*len(z.arcs),
        demand_count=len(z.demands),K=z.K,limits=z.limits,positive_raw_floors=engine.nonzero,
        positive_ticks=sum(q>0 for q in engine.engine.floor_ticks),
        always_zero=sum(not any(d.volume) for d in z.demands),
        intermittent=sum(any(d.volume) and not all(d.volume) for d in z.demands),
        sprint_ticks=SPRINT.get(n),digest=ep._DEV_HASH[n],reference_seal=sha(REF/n/"seal.json"))


def query_ledger():
    from queries import schedule_for
    usage=read(USAGE)
    assert usage["limit"]==REG["validation"]["max_queries"]==2
    assert usage["ids"]==REG["2A-Sel"] and len(usage["queries"])==1
    r=usage["queries"][0]
    assert r["id"]==2 and r["state"]=="CLOSED" and r["lock"]==sha(FINAL_LOCK)
    assert r["keys"]==schedule_for(2,r["policy"],r["stages"])
    c=Counter(k[0] for s in r["stages"] for k in schedule(s,r["policy"],"sel"))
    assert usage["controlled_reads"]=={n:dict(workers=v,scoring_loads=1,digest=ep._DEV_HASH[n]) for n,v in c.items()}
    assert usage["lineage"]["audit_only"]["new_decisions"]==0
    assert not (VAL/"confirm_gate.json").exists() and "SKIPPED" in usage["checkpoint_1"]
    assert r["response"]==read(VAL/"decision.json")["action"]
    assert r["evidence"]==sha(VAL/"decision.json") and r["opened"]>=read(FINAL_LOCK)["utc"]
    assert [v["key"] for v in r["accesses"]]==r["keys"]
    for v in r["accesses"]:
        p=RUNS/v["key"]
        q=SCORES/p.name
        stamp=read(p/"status.json")
        assert v["run"]==sha(p/"seal.json") and v["scoring"]==sha(q/"seal.json")
        assert r["opened"]<=v["started"]<=v["finished"]<=v["judged"]<=r["closed"]
        assert (v["started"],v["finished"],v["judged"])==(stamp["started"],stamp["finished"],read(q/"status.json")["utc"])
    return r


def rebuild():
    """All cells, including failures. Reload 16 Dev instances once, no live solvers."""
    t=time.process_time()
    assert Path(sys.executable)==PYTHON
    from guard import source,screen,validated_policy,final_challenge
    for use_trial,f in [(True,TRIAL_LOCK),(False,FINAL_LOCK)]:
        assert read(f)["semantic"]==source(use_trial)
        assert read(f)["guard"]==sha(IMPL/"guard.py")
    decision=query_ledger()
    assert screen("tune")==read(VAL/"tune_gate.json")
    assert validated_policy()==read(FINAL_LOCK)["policy"]=="unchanged"
    stages=registered()
    final,rf,pf,methods=panel(stages,validate=True)
    assert final_challenge(final,methods)==read(VAL/"decision.json")
    trial,rt,pt=staged(["pilot","tune"],validate=True)
    assert len(pt)==50 and all(valid(x) for x in trial.values())
    material={p.name:(p,r[k],x[k]) for x,r,paths in [(final,rf,pf),(trial,rt,pt)] for k,p in paths.items()}
    assert len(material)==len(pt)+len(pf)
    assert set(material)=={p.name for p in RUNS.iterdir() if p.is_dir()}=={
             p.name for p in SCORES.iterdir() if p.is_dir()}
    assert {k for k,(p,r,x) in material.items() if r.instance not in TUNE}==set(decision["keys"])
    assert {slug(s,k) for s in formal_stages(stages) for k in schedule(s)}=={p.name for p in pf.values()}
    first=read(next(iter(pt.values()))/"environment.json")
    versions=first["versions"]
    stamps=[]
    digest=Counter()
    extra=[]
    grouped=[]
    ids={"trial":git("rev-parse","f4afd54"),"release":git("rev-parse","0f4428a")}
    for n in DEV:
        z=ep.load_dev(n)
        # make_net replaces the one live network in the DLL. Finish the MCF
        # adapter's Engine before computing the floors used for all witnesses.
        ref=verify_reference(n,z)
        assert ref==refs(n)
        cert=CertifiedNetwork(z)
        extra.append(inventory(z,n,cert))
        for p,r,x in material.values():
            if r.instance!=n:
                continue
            env=read(p/"environment.json")
            assert env["hardware"]==first["hardware"] and env["platform"]==first["platform"]
            assert env["git"]==(ids["trial"] if env["trial"] else ids["release"] if n in TUNE else
                                read(RUNS/decision["keys"][0]/"environment.json")["git"])
            if env["trial"]:
                assert env["started"]<read(FINAL_LOCK)["utc"] and env["stage"] in SCREEN
            else:
                assert env["started"]>=read(FINAL_LOCK)["utc"]
            j=audit_cell(p,r,x,ref,versions)
            stamp=read(p/"status.json")
            stamps.append((stamp["start_ns"],stamp["start_ns"]+r.total_ns))
            if x:
                cert.witness(p)
                digest["checked"]+=1
                digest["same_bytes" if j["identical_to"] else "direct"]+=1
            else:
                digest["no_receipt"]+=1
        grouped.append(n)
    assert grouped==DEV
    times=sorted(stamps)
    assert all(x[1]<=y[0] for x,y in zip(times,times[1:]))
    bill=spent()
    assert bill["tune"]<=REG["tune"]["cpu_s"]*10**9 and bill["tune_wall"]<=REG["tune"]["wall_s"]*10**9
    assert bill["total"]+read(FINAL_LOCK)["reserve_s"]*10**9<=REG["cpu_cap_s"]*10**9
    print("checked cold cells",len(stamps),"witnesses",dict(digest),"Dev inputs",len(extra),
          "CPU s",round(time.process_time()-t,3),flush=True)
    return extra
