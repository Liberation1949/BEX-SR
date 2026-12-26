"""Independent cut and labelled-prefix reconstruction using the frozen Python model."""
from __future__ import annotations
from fractions import Fraction as Q
from itertools import chain

from core_impl import Engine
from judge import plan_for, integer_file, getscore
from ledger import read
from panel import max_budget
import model_spec as model


def reach(adj,vertex,skip,stop=None):
    found={vertex}
    work=[vertex]
    while work:
        v=work.pop()
        for w,index in adj[v]:
            if index==skip or w in found:
                continue
            if w==stop:
                return None
            found.add(w)
            work.append(w)
    return found


def floors(z):
    """Check all labelled cuts, including computed zeros. Integer capacities and LP duals play no role."""
    for t in range(z.T):
        good=model.Period(z,t).effective()
        f=[[] for _ in range(z.n)]
        b=[[] for _ in range(z.n)]
        for e in good:
            a=z.arcs[e]
            f[a.tail].append((a.head,e))
            b[a.head].append((a.tail,e))
        active=[(d.src,d.dst,d.volume[t]) for d in z.demands if d.volume[t]]
        for e,a in enumerate(z.arcs):
            if e not in good:
                yield Q(0)
                continue
            left=reach(f,a.tail,e,a.head)
            if left is None:
                yield Q(0)
                continue
            right=reach(b,a.head,e)
            assert right.isdisjoint(left)
            amount=sum((w for s,tgt,w in active if (s in left and tgt not in left) or
                        (s not in right and tgt in right)),Q(0))
            yield amount/a.capacity


class CertifiedNetwork:
    def __init__(self,z):
        self.z=z
        self.engine=u=Engine(z)
        u.certify()
        self.lower=tuple(floors(z))
        assert self.lower==tuple(chain.from_iterable(u.ratios(u.bound)))
        assert tuple(map(model.tick,self.lower))==tuple(u.floor_ticks)
        self.nonzero=sum(v>0 for v in self.lower)

    def witness(self,path):
        u=self.engine
        d=read(path/"detail.json")
        paths=plan_for(self.z,path)
        u.set(paths)
        raw,ticks,info=u.state()
        assert raw==integer_file(path/"loads.bin"),path
        assert ticks==integer_file(path/"ticks.bin"),path
        assert u.units==d["units"] and u.scale==d["scale"]
        assert info[1:u.T]==d["costs"]
        assert info[-2:]==[d["zero"],d["permanent"]]
        assert sorted(ticks,reverse=True)[:100]==d["top"] and max(ticks)==d["peak"]
        assert d["nondefault"]==len(u.sparse())
        ratios=u.ratios(raw)
        flat=tuple(chain.from_iterable(ratios))
        assert tuple(map(model.tick,flat))==tuple(ticks)
        if d["certified"]:
            fixed=model.prefix_certificate(self.lower,flat)
            assert u.lock()==d["prefix"]==len(fixed),path
            assert set(fixed)=={(i,ticks[i]) for i,flag in enumerate(u.pins) if flag}
        else:
            assert d["prefix"]==0
        data=getscore(path)
        assert data["period_mlu"]==tuple(map(max,ratios)),path
        assert max_budget(self.z.limits,data["budget_used"])==data["max_budget_sat"]
        if d["method"].startswith("BEX_0"):
            assert not any(info[1:u.T])
        assert data["sum_dist"]==sum(info[1:u.T])
        assert data["max_budget_sat"]<=1
        assert not any((v and v>lim) for v,lim in zip(d["costs"],self.z.limits,strict=True) if lim is not None)
        assert d["dag_built"]==u.built and d["dag_reused"]==u.reused
