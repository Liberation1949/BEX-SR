"""Judge-only physical MCF, CoW baseline_or.py. Neither prices nor paths enter a contestant."""
from __future__ import annotations
from fractions import Fraction as Q
import gzip
import json
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from ledger import ep, read, check_seal, IMPL
sys.path.insert(0,str(IMPL))
from baselines.common import Instance, require
from judge import REF, CERT_TOL
CONFIG=dict(seed=0,mcf_solver_tol=1e-9,mcf_dual_scale=100000000,mcf_max_rounds=500,mcf_gap_abs=1e-6)
SPRINT={f"setA-{k:02d}":v for k,v in zip(range(1,21,2),(
    929383,943543,204985,907989,849650,785788,41025,898695,424192,46838),strict=True)}
# Sprint constants: 02_reproduction/instances.py:31,33,...,49 (Dev only).
MASS=10**12

def _dual_lower_bound(inst: Instance, period: int, lengths: dict[int, int]) -> Q:
    """Exact unrestricted concurrent-flow dual lower bound with SCC zero-arc contraction."""
    if not lengths:
        return Q(0)
    live = inst.live_arcs[period]
    zero_edges = [inst.ends[a] for a in live if a not in lengths]
    if zero_edges:
        zi, zj = zip(*zero_edges)
        g = csr_matrix((np.ones(len(zero_edges), dtype=np.float64), (zi, zj)), shape=(inst.n, inst.n))
        n_comp, labels_np = connected_components(g, directed=True, connection="strong")
        labels = labels_np.tolist()
    else:
        n_comp = inst.n
        labels = list(range(inst.n))
    if n_comp == 1:
        return Q(0)
    edges: dict[tuple[int, int], int] = {}
    for a in live:
        s, t = inst.ends[a]
        u, v = labels[s], labels[t]
        if u != v:
            w = lengths.get(a, 0)
            prev = edges.get((u, v))
            if prev is None or w < prev:
                edges[(u, v)] = w
    max_w = max(lengths.values())
    require(n_comp * max_w < (1 << 52), "dual integer shortest path exceeds float64 exact integer range")
    ui, vj = zip(*edges.keys())
    mat = csr_matrix((np.array(list(edges.values()), dtype=np.float64), (ui, vj)), shape=(n_comp, n_comp))
    dist = dijkstra(mat, directed=True)
    total = 0
    for q_int, (s, t) in zip(inst.vol_int[period], inst.demands):
        if q_int > 0 and labels[s] != labels[t]:
            dval = dist[labels[s], labels[t]]
            require(np.isfinite(dval), f"disconnected demand ({s},{t}) in MCF LB")
            total += q_int * int(dval)
    norm = sum(w * inst.cap_int[a] for a, w in lengths.items())
    if norm <= 0:
        return Q(0)
    return Q(total * inst.cap_scale, inst.vol_scale * norm)



def validate_physical(inst,t,ell,primal):
    """Exact simultaneous conservation, capacity and shortest-path dual check."""
    live=set(inst.live_arcs[t])
    assert set(ell)<=live and all(type(v) is int and v>0 for v in ell.values())
    lb=_dual_lower_bound(inst,t,ell)
    weights=[0]*inst.m
    used=[0]*inst.d_count
    for d,amt,*path in primal:
        assert type(amt) is int and amt>0 and type(d) is int and 0<=d<inst.d_count
        u,v=inst.demands[d]
        used[d]+=amt
        for a in path:
            assert a in live and inst.ends[a][0]==u
            u=inst.ends[a][1]
            weights[a]+=amt
        assert u==v
    assert used==[MASS*x for x in inst.vol_int[t]]
    ub=max(Q(x*inst.cap_scale,inst.cap_int[a]*inst.vol_scale*MASS) for a,x in enumerate(weights))
    assert lb<=ub
    return lb,ub


def verify_reference(name,z=None):
    from core_impl import Engine
    ep.dev_only(name)
    folder=REF/name
    check_seal(folder)
    env=read(folder/"environment.json")
    assert env["instance"]==name and env["digest"]==ep._DEV_HASH[name]
    assert env["threads"]==1 and env["config"]==CONFIG
    inst=Instance(Engine(ep.load_dev(name) if z is None else z),physical=True)
    values=[]
    for t,row in enumerate(read(folder/"certificate.json")):
        ell={int(i):v for i,v in row["lengths"].items()}
        assert row["period"]==t and row["primal"]==f"routes_{t:02d}.json.gz"
        primal=json.loads(gzip.decompress((folder/row["primal"]).read_bytes()))
        lb,ub=validate_physical(inst,t,ell,primal)
        assert (lb,ub,ub-lb)==tuple(Q(row[k]) for k in ("lower","upper","width"))
        assert ub-lb<=CERT_TOL
        values.append(lb)
    assert len(values)==inst.horizon
    return tuple(values)
