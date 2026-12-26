"""Artificial cross-checks for the independent CoW control interfaces."""
import itertools
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from soundness import Engine, fixtures, equal, ep, m, micro
from baselines import common as c
from baselines.adapter import execute
import numpy as np


def test():
    d=0
    for z in micro():
        if not z.arcs or not z.demands:
            continue
        try:
            u=Engine(z)
        except ValueError as err:
            assert "unreachable demand" in str(err)
            continue
        inst=c.Instance(u)
        model=c.ECMPModel(inst)
        u.certify()
        pin,cap=inst.peel()
        for t in range(z.T):
            assert np.array_equal(inst.ticks()[t],inst.period(t,inst.demands))
            per=m.Period(z,t)
            cost=np.arange(1,u.m+1,dtype=np.float64)
            priced=model.compute_segment_weight_matrix(t,cost)
            for s,b in itertools.permutations(range(z.n),2):
                if not model.is_reachable(t,s,b):
                    assert np.isinf(priced[s,b])
                    continue
                e=per.split(s,b)
                assert model.get_path_flow_dict(t,(s,b))=={a:float(q) for a,q in e.items()}
                assert abs(priced[s,b]-sum(cost[a]*float(q) for a,q in e.items()))<1e-10
                d+=1
    print("priced artificial segments",d)
    rng=np.random.default_rng(973)
    n,K=5,3
    reach=np.ones((n,n),np.int8)
    paths=[(0,*p,4) for k in range(K) for p in itertools.product(range(n),repeat=k)]
    paths=[p for p in paths if all(a!=b for a,b in itertools.pairwise(p))]
    for _ in range(48):
        w=rng.integers(0,20,(n,n)).astype(np.float64)
        dp,_=c._khop_bf_all_targets(n,K,0,w,reach)
        for x,y in ((0,0),(3,0),(3,2)):
            def cost(p):
                return sum(w[i,j]+x+y-2*x*((i,j)==(0,4))-2*y*((i,j)==(1,4))
                           for i,j in itertools.pairwise(p))+x+y
            best=min(cost(p) for p in paths)
            if x==0:
                out,p,j=c._diag_exact_khop(n,K,0,4,w,reach,1000.)
                assert out==dp[:,4].min()
            elif y==0:
                out,p,j=c._khop_bf_single_demand(n,K,0,4,1.,w,reach,x,[0],[4],1,1000.)
            else:
                out,p,j=c._khop_bf_single_2b(n,K,0,4,1.,w,reach,x,[0],[4],1,
                                              y,[1],[4],1,1000.)
            assert j>1 and best==out==cost(tuple(p[:j]))
    print("dense recurrence vs bounded walks",48*3)
    z=fixtures.triangle((3,))
    for label in ep.BASELINES:
        u=Engine(z)
        if label.startswith("SL"):
            u.certify()
        if label!="OR_DEFAULT":
            dt=250000000 if label in ("SL3","SRLS") else 2500000000
            out=execute(label,u,0,time.perf_counter_ns()+dt)
            assert not out[2],(label,out)
        e=equal(u,ep.from_srpaths(z,u.sparse()))
        assert not any(e.zero_now) and e.vector<=m.evaluate(z,m.default_plan(z)).vector
        print(label,"triangle",e.vector)
    print("adapter tests OK, cpu",time.process_time())


if __name__=="__main__":
    test()
