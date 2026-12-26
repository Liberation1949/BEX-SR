"""CoW adapters. Only the anonymous Instance already loaded by the worker is visible."""
from __future__ import annotations
from array import array
from ctypes import c_void_p
from functools import lru_cache
from itertools import pairwise
from math import lcm
from types import SimpleNamespace
import time
import numpy as np
from core_impl import lib, ptr, ok

CONFIG={"seed":0}
def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def run_mip(h,deadline):
    """Cooperative single-thread interrupt in addition to the solver clock."""
    def stop(event):
        if time.perf_counter()>=deadline:
            event.interrupt()
    h.cbMipInterrupt.subscribe(stop)
    h.cbSimplexInterrupt.subscribe(stop)
    try:
        return h.run()
    finally:
        h.cbMipInterrupt.unsubscribe(stop)
        h.cbSimplexInterrupt.unsubscribe(stop)


def at(a):
    assert a.flags.c_contiguous
    return c_void_p(a.ctypes.data)


class Instance:
    def __init__(self,u,physical=False):
        self.u=u
        z=u.z
        self.K,self.n,self.m,self.d_count,self.horizon=z.K,z.n,u.m,u.D,u.T
        self.demands=[(x.src,x.dst) for x in z.demands]
        self.ends=[(x.tail,x.head) for x in z.arcs]
        self.cap=np.array([float(x.capacity) for x in z.arcs])
        self.live_arcs=[[i for i in range(u.m) if i not in row] for row in z.off]
        self.vol=np.array([[float(x) for x in d.volume] for d in z.demands]).T.copy()
        self.budgets=[0,*z.limits]
        self.name="anonymous"
        self.cert_ns=0
        self.integer_masters=0
        self.integer_decoded=0
        self.pins=np.zeros((u.T,u.m),dtype=bool)
        self.bounds=np.zeros((u.T,u.m),dtype=np.int64)
        if physical:
            self.w_int=z.weights
            self.cap_scale=lcm(*(x.capacity.denominator for x in z.arcs))
            self.cap_int=[int(x.capacity*self.cap_scale) for x in z.arcs]
            self.vol_scale=u.scale
            self.vol_int=[[int(d.volume[t]*u.scale) for d in z.demands] for t in range(z.T)]

    def peel(self,paths=None):
        begin=time.perf_counter_ns()
        if paths is not None:
            self.u.set(paths)
        self.u.lock()
        self.pins=np.array(self.u.pins,dtype=bool).reshape(self.horizon,self.m)
        self.bounds=np.array(self.u.floor_ticks).reshape(self.horizon,self.m)
        # A relaxed LP row may include the open endpoint. Actual equality is
        # always checked again with the integer tick and exact half-even rule.
        cap=np.where(self.pins,(self.bounds+0.5)/1e6,np.inf)
        self.cert_ns+=time.perf_counter_ns()-begin
        return self.pins,cap

    def period(self,t,paths):
        data=array('i')
        for p in paths:
            data.append(len(p)-1)
            data.extend(p)
        assert len(paths)==self.d_count
        out=np.empty(self.m,dtype=np.int64)
        ok(lib.single_period(t,ptr(data),at(out)))
        assert np.all(out[self.pins[t]]>=self.bounds[t,self.pins[t]])
        return out

    def contributors(self,t,e):
        weights=np.empty(self.d_count,dtype=np.int64)
        lib.contributors(int(t),int(e),at(weights))
        return weights

    def move(self,t,d,p,apply=False):
        nodes=array("i",p)
        result=array("q",[0,0])
        if ok(lib.local_peak(int(t),int(d),len(p)-1,ptr(nodes),ptr(result),int(apply))):
            return tuple(result)
        return None

    def ticks(self):
        a=np.empty((self.horizon,self.m),dtype=np.int64)
        lib.copy_state(None,at(a),None)
        return a


class ECMPModel:
    def __init__(self,inst,physical=False):
        self.inst=inst
        self.periods=[]
        self.ids=np.empty(inst.m,dtype=np.int32)
        self.frac=np.empty(inst.m,dtype=np.float64)
        for t in range(inst.horizon):
            reach=np.empty((inst.n,inst.n),dtype=np.int8)
            first=np.empty((inst.n,inst.n),dtype=np.int32) if physical else None
            lib.graph(t,at(reach),at(first) if physical else None)
            live=np.array(inst.live_arcs[t],dtype=np.int32)
            mask=np.zeros(inst.m,dtype=bool)
            mask[live]=True
            self.periods.append(SimpleNamespace(reach=reach,live_arcs=live,live_mask=mask,first=first))
        self.get_arc_sensitivity_matrix=lru_cache(16*inst.horizon)(self._sensitivity)
        self.get_segment_flow=lru_cache(250000)(self._flow)

    def is_reachable(self,t,u,v):
        return bool(self.periods[t].reach[u,v])

    def _flow(self,t,u,v):
        count=lib.segment(t,u,v,at(self.ids),at(self.frac))
        return tuple(zip(self.ids[:count].tolist(),self.frac[:count].tolist()))

    def get_path_flow_dict(self,t,p):
        result={}
        for u,v in pairwise(p):
            for i,x in self.get_segment_flow(t,u,v):
                result[i]=result.get(i,0.0)+x
        return result

    def compute_segment_weight_matrix(self,t,cost):
        n=self.inst.n
        cost=np.ascontiguousarray(cost,dtype=np.float64)
        assert cost.size==self.inst.m
        out=np.empty((n,n),dtype=np.float64)
        lib.price(t,at(cost),at(out))
        return out

    def _sensitivity(self,t,e):
        cost=np.zeros(self.inst.m,dtype=np.float64)
        cost[e]=1.0
        out=self.compute_segment_weight_matrix(t,cost)
        out[~np.isfinite(out)]=0.0
        return out


def seg_dist(p,q):
    return 0 if p==q else len(set(pairwise(p))^set(pairwise(q)))


def default_paths(inst):
    return [[p]*inst.horizon for p in inst.demands]


def lex_compare_6dp(a,b):
    # Both inputs are already integer ticks.
    diff=np.flatnonzero(a!=b)
    if not len(diff):
        return 0,0
    j=int(diff[0])
    return (-1 if a[j]<b[j] else 1),j+1


def evaluate_solution(inst,ecmp,paths,return_full_vector=True):
    u=inst.u
    try:
        u.set(paths)
    except ValueError as err:
        return {"feasible":False,"infeasibility_reason":str(err)}
    raw,ticks,info=u.state()
    ratio=np.array(raw).reshape(u.T,u.m)/np.array(u.units)[:,None]/u.scale/inst.cap
    q=np.array(ticks).reshape(u.T,u.m)
    vec=np.sort(q.ravel())[::-1]
    mask=inst.pins
    valid=info[-2]==0 and np.array_equal(q[mask],inst.bounds[mask])
    return dict(feasible=valid,lex_vector_6dp=vec,peak_mlu_6dp=int(vec[0])/1e6,
                peak_mlu=float(np.max(ratio)),loads=ratio,raw_ticks=q,budget_used=info[:u.T],
                infeasibility_reason="" if valid else "Z or P6 mismatch")


def _bf(mode,n,K,s,d,w,reach,limit,volume=1.,a=0.,iu=(),iv=(),x=0,b=0.,ju=(),jv=(),y=0):
    assert w.shape==reach.shape==(n,n) and w.dtype==np.float64 and reach.dtype==np.int8
    if mode==1 and reach[s,d] and w[s,d]==0:
        return 0.,np.array([s,d],dtype=np.int32),2
    args=array("d",[volume,a,b,limit])
    edges=array("i",[x,y])
    for us,vs,num in ((iu,iv,x),(ju,jv,y)):
        for idx in range(num):
            edges.extend((us[idx],vs[idx]))
    dp=np.full((K+1,n),np.inf)
    parent=np.full((K+1,n),-1,dtype=np.int32)
    p=np.full(K+1,-1,dtype=np.int32)
    ans=array("d",[np.inf])
    length=lib.khop(mode,n,K,s,d,at(w),at(reach),ptr(edges),ptr(args),at(dp),at(parent),at(p),ptr(ans))
    if not mode:
        return dp,parent
    return ans[0],p,length


def _diag_exact_khop(n,K,s,d,w,reach,limit):
    return _bf(1,n,K,s,d,w,reach,limit)


def _khop_bf_all_targets(n,K,s,w,reach):
    return _bf(0,n,K,s,0,w,reach,np.inf)


def _khop_bf_single_demand(n,K,s,d,h,w,reach,a,u,v,x,limit):
    return _bf(2,n,K,s,d,w,reach,limit,h,a,u,v,x)


def _khop_bf_single_2b(n,K,s,d,h,w,reach,a,u,v,x,b,uu,vv,y,limit):
    return _bf(2,n,K,s,d,w,reach,limit,h,a,u,v,x,b,uu,vv,y)
