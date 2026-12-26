"""Negative controls in memory. No input access, file edits, or simulated benchmark rows on disk."""
from copy import deepcopy
from dataclasses import replace
import sys
from pathlib import Path
HOME=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HOME/"experiments"),str(HOME/"implementation"),str(HOME/"validation")]

from ledger import TUNE, RUNS, ep
from design import slug
from judge import runrecord, getscore, check_metrics, unrestricted
from panel import BASE, DERIVED, CLOSE, components, envelopes, summary, valid
from queries import schedule_for
from guard import changes, qualify


def denial(f,*args):
    try:
        f(*args)
    except (ValueError,AssertionError,PermissionError):
        return 1
    raise AssertionError(f"negative control accepted by {f.__name__}")


def checks():
    p=RUNS/slug("tune",(TUNE[0],"BEX-base",10,0))
    record=runrecord(p)
    x=getscore(p)
    assert valid(x) and qualify(x)
    check_metrics(p,record,x)
    rejected=denial(ep.dev_only,"synthetic-denied")
    rejected+=denial(schedule_for,1,"unchanged",["confirm"])
    rejected+=denial(schedule_for,2,"unchanged",["repeat"])
    rejected+=denial(schedule_for,2,"unchanged",["main","repeat","supp2"])
    for mods in ({"replicate":1},{"panel_key":"wrong"},{"limit_s":60},{"instance":"wrong"},{"threads":2}):
        rejected+=denial(ep.paired,x,dict(x,**mods))
    for mods in ({"total_ns":0},{"sum_dist":x["sum_dist"]+1},{"lex_ticks":x["lex_ticks"][1:]},
                 {"budget_used":()},{"fallback":True},{"zero_vol_budget_sum":3}):
        rejected+=denial(check_metrics,p,record,dict(x,**mods))
    rejected+=denial(lambda:replace(record.saved,input_ns=record.saved.elapsed_ns+1))
    rejected+=denial(lambda:replace(record.saved,replicate=3))
    assert ep.paired(x,x)["result"]=="TIE"
    z=dict(x,eligible=False,zero_vol_budget_sum=3,permanent_zero_sum=0,transient_zero_sum=3)
    assert unrestricted(z)["eligible"] and not valid(z)
    for bad in (dict(x,termination="INVALID"),dict(x,total_ns=10**10+1),dict(x,threads=2),
                dict(x,fallback=True),dict(x,zero_vol_budget_sum=3),None):
        assert not qualify(bad)
    outcomes=[ep.paired(x,z),ep.paired(None,x),ep.paired(None,z)]
    counts=summary(outcomes)
    assert [counts[k] for k in ["OTHER_FAIL","SELF_FAIL","BOTH_FAIL","WIN","LOSS"]]==[1,1,1,0,0]
    assert not changes([x],[x])["passed"] and not changes([z],[x])["hard"]
    improve=dict(x,sum_dist=x["sum_dist"]-3)
    assert improve["sum_dist"]>=0 and changes([improve],[x])["passed"]
    for field,value in (("total_ns",int(1.07*x["total_ns"])),("peak_rss_bytes",int(1.05*x["peak_rss_bytes"])),
        ("sum_excess_period_mlu",x["sum_excess_period_mlu"]+1),("sum_dist",x["sum_dist"]-2)):
        assert not changes([dict(improve,**{field:value})],[x])["passed"]
    n=x["instance"]
    labels=components(DERIVED[1])
    idx={(n,m,10,0):dict(deepcopy(x),method=m) for m in [BASE]+labels}
    best=envelopes(idx)
    assert all(best[n,name,10,0]["method"]=="SL1" for name in DERIVED)
    for m in labels[:-1]:
        idx[n,m,10,0]=None
    best=envelopes(idx)
    assert best[n,DERIVED[0],10,0] is None and best[n,DERIVED[1],10,0]["method"]==CLOSE
    idx[n,CLOSE,10,0]=z
    assert all(envelopes(idx)[n,m,10,0] is None for m in DERIVED)
    for a,b,cls in [(800000,799999,"A"),(799999,789999,"B"),(150000,140001,"C")]:
        assert ep.compare((a,),(b,))["tier"]==cls
    assert ep.compare((10,8,2),(10,8,3))["first_rank"]==3
    both=summary(outcomes+[ep.compare((i,),(2,)) for i in (1,2,3)])
    assert all(both[t]==1 for t in ("WIN","LOSS","TIE","OTHER_FAIL","SELF_FAIL","BOTH_FAIL"))
    print("Rejected",rejected,"invalid inputs. Six outcomes, probes of gating, Z, arms, tiers and both envelopes OK.")


if __name__=="__main__":
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    checks()
