"""SRLS CoW. Preserve peak / squared-load ranking and the four sensitivity neighborhoods."""
from __future__ import annotations
import time
from itertools import pairwise
import numpy as np
from .common import default_paths


def candidate(inst,ecmp,paths,t,a_star,d,ref_peak_mlu,max_cand_per_op,deadline):
    K = inst.K
    old_p = paths[d][t]
    r = len(old_p) - 1
    R = ecmp.get_arc_sensitivity_matrix(t, a_star)
    reach = ecmp.periods[t].reach
    p_nodes = set(old_p)

    # Current sensitivity sum on a_star for old_p
    cur_r = 0.0
    seg_r = [0.0] * r
    for i in range(r):
        sr = float(R[old_p[i], old_p[i + 1]])
        seg_r[i] = sr
        cur_r += sr

    best_key=(ref_peak_mlu,0)
    best_move=None

    def consider(new_p,rem_segs,add_segs):
        nonlocal best_key,best_move
        if time.perf_counter()>=deadline:
            return
        quality=inst.move(t,d,new_p)
        if quality is not None and quality<best_key:
            best_key,best_move=quality,new_p

    # 1) Reset move (if r > 1)
    if r > 1 and reach[old_p[0], old_p[-1]]:
        dr = float(R[old_p[0], old_p[-1]]) - cur_r
        if dr < 0.:
            consider((old_p[0], old_p[-1]), list(pairwise(old_p)), [(old_p[0], old_p[-1])])

    # 2) Remove moves (if r >= 2)
    if r >= 2:
        for pos in range(1, r):
            u, w, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
            if not reach[u, v]:
                continue
            dr = float(R[u, v]) - (seg_r[pos - 1] + seg_r[pos])
            if dr < 0.:
                new_p = old_p[:pos] + old_p[pos + 1 :]
                consider(new_p, [(u, w), (w, v)], [(u, v)])

    # 3) Insert moves (if r < K) — vectorized O(V) R-guard per position
    if r < K:
        for pos in range(r):
            u, v = old_p[pos], old_p[pos + 1]
            dr_vec = R[u, :] + R[:, v] - seg_r[pos]
            mask = (dr_vec < 0.) & (reach[u, :] == 1) & (reach[:, v] == 1)
            for x in p_nodes:
                mask[x] = False
            cands = np.flatnonzero(mask)
            if len(cands) == 0:
                continue
            if len(cands) > max_cand_per_op:
                vals = dr_vec[cands]
                top = np.argpartition(vals, max_cand_per_op)[:max_cand_per_op]
                cands = cands[top]
                cands = cands[np.argsort(dr_vec[cands])]
            else:
                cands = cands[np.argsort(dr_vec[cands])]
            for m_node in cands.tolist():
                new_p = old_p[: pos + 1] + (m_node,) + old_p[pos + 1 :]
                consider(new_p, [(u, v)], [(u, m_node), (m_node, v)])

    # 4) Replace moves (if r >= 2) — vectorized O(V) R-guard per waypoint
    if r >= 2:
        for pos in range(1, r):
            u, w, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
            dr_vec = R[u, :] + R[:, v] - (seg_r[pos - 1] + seg_r[pos])
            mask = (dr_vec < 0.) & (reach[u, :] == 1) & (reach[:, v] == 1)
            for x in p_nodes:
                mask[x] = False
            cands = np.flatnonzero(mask)
            if len(cands) == 0:
                continue
            if len(cands) > max_cand_per_op:
                vals = dr_vec[cands]
                top = np.argpartition(vals, max_cand_per_op)[:max_cand_per_op]
                cands = cands[top]
                cands = cands[np.argsort(dr_vec[cands])]
            else:
                cands = cands[np.argsort(dr_vec[cands])]
            for m_node in cands.tolist():
                new_p = old_p[:pos] + (m_node,) + old_p[pos + 1 :]
                consider(new_p, [(u, w), (w, v)], [(u, m_node), (m_node, v)])

    if best_move is not None:
        assert inst.move(t,d,best_move,True)==best_key
        paths[d][t]=best_move
        return True
    return False


def solve_srls(inst,ecmp,deadline,seed):
    # Period warm-start, then hottest global arc. Single moves throughout.
    rng=np.random.default_rng(seed)
    u=inst.u
    paths=default_paths(inst)
    best=[row[:] for row in paths]
    ticks=inst.ticks()
    peak=int(ticks.max())
    max_cand=64 if inst.n<=200 else 32
    since=stagnant=iters=accepted=perturbations=0

    def step(t,a,dl):
        nonlocal ticks,iters,accepted,best,peak,since
        iters+=1
        w=inst.contributors(t,a)
        ids=np.flatnonzero(w)
        if not ids.size:
            return False
        # beta=1, weighted by current contribution on the chosen link.
        sums=np.cumsum(w[ids])
        d=int(ids[np.searchsorted(sums,rng.random()*sums[-1])])
        if candidate(inst,ecmp,paths,t,a,d,int(ticks[t,a]),max_cand,dl):
            ticks=inst.ticks()
            accepted+=1
            if ticks.max()<peak:
                best=[row[:] for row in paths]
                peak=int(ticks.max())
                since=0
            return True
        return False

    # Exact early stop: every nontrivial first single-period change from
    # direct costs at least 3 at every exposed boundary. No reset exists.
    empty=all(any(inst.budgets[j]<3 for j in (t,t+1) if 0<j<u.T) for t in range(u.T))
    if empty:
        return dict(iterations=0,accepted=0,empty_neighborhood=True),best
    per=min(0.75,0.40*max(0.,deadline-time.perf_counter()))/u.T
    for t in range(u.T):
        if time.perf_counter()>=deadline:
            break
        if t:
            for d in range(u.D):
                prev=paths[d][t-1]
                if paths[d][t]!=prev and inst.move(t,d,prev,True) is not None:
                    paths[d][t]=prev
            ticks=inst.ticks()
        dl=min(deadline,time.perf_counter()+per)
        while time.perf_counter()<dl:
            a=int(np.argmax(ticks[t]))
            if ticks[t,a]==0:
                break
            step(t,a,dl)
        if ticks.max()<peak:
            best=[row[:] for row in paths]
            peak=int(ticks.max())
    since=0
    while time.perf_counter()<deadline:
        t,a=divmod(int(np.argmax(ticks)),inst.m)
        since+=1
        if step(t,a,deadline):
            stagnant=0
            continue
        stagnant+=1
        if stagnant<150:
            continue
        stagnant=0
        perturbations+=1
        # VNS random legal remove/reset, then return to best after 300 stale steps.
        cands=[(t,d) for t in range(u.T) for d in range(u.D)
               if len(paths[d][t])>2 and inst.vol[t,d]>0.]
        if cands:
            t,d=cands[int(rng.integers(len(cands)))]
            old=paths[d][t]
            if rng.random()<0.5 or len(old)==3:
                alt=inst.demands[d]
            else:
                j=int(rng.integers(1,len(old)-1))
                alt=old[:j]+old[j+1:]
            if inst.move(t,d,alt,True) is not None:
                paths[d][t]=alt
                ticks=inst.ticks()
        if since>=300:
            paths=[row[:] for row in best]
            u.set(paths)
            ticks=inst.ticks()
            since=0
    return dict(iterations=iters,accepted=accepted,vns=perturbations,empty_neighborhood=False),best
