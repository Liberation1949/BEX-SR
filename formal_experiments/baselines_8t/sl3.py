"""CoW SL3 search. Sorted selection by exact ticks, transactions through the common checker."""
import numpy as np
import time
from .common import default_paths


def solve_sl3(inst,ecmp,deadline,seed):
    engine=inst.u
    cur_paths=default_paths(inst)
    pinned_mask,_=inst.peel()
    cur_loads=inst.ticks()
    rng=np.random.default_rng(seed)
    top_arcs_cycle,max_cand_per_op,stagnant_limit_s=12,24,15.
    use_vns=True
    last_imp_t=time.perf_counter()
    arc_rank_ptr=stagnant_iters=accepted=vns_restarts=iters=single=0
    A=inst.m
    times=[time.perf_counter_ns()]
    while time.perf_counter()<deadline:
        if time.perf_counter()-last_imp_t>=stagnant_limit_s and vns_restarts>=50:
            break
        iters+=1
        free_loads=np.where(~pinned_mask,cur_loads,-1)
        k_pick=min(top_arcs_cycle,free_loads.size)
        top_flat=np.argpartition(free_loads.ravel(),-k_pick)[-k_pick:]
        top_flat=top_flat[np.argsort(free_loads.ravel()[top_flat])[::-1]]
        pick_idx=int(top_flat[arc_rank_ptr%k_pick])
        t_star,a_star=divmod(pick_idx,A)
        if free_loads[t_star,a_star]<=10:
            break
        w=inst.contributors(t_star,a_star)
        ids=np.flatnonzero(w)
        if not ids.size:
            arc_rank_ptr+=1
            stagnant_iters+=1
            continue
        top=ids[np.argsort(-w[ids],kind="stable")[:10]]
        d=int(rng.choice(top,p=w[top]/w[top].sum()))
        old_p = cur_paths[d][t_star]
        r = len(old_p) - 1
        R = ecmp.get_arc_sensitivity_matrix(t_star, a_star)
        rt = ecmp.periods[t_star].reach
        p_nodes = set(old_p)
        seg_r = [float(R[old_p[i], old_p[i + 1]]) for i in range(r)]
        cur_r = sum(seg_r)

        cand_paths_to_try: list[tuple[int, ...]] = []
        # Reset & remove
        if r > 1 and rt[old_p[0], old_p[-1]] and float(R[old_p[0], old_p[-1]]) < cur_r:
            cand_paths_to_try.append((old_p[0], old_p[-1]))
        if r >= 2:
            for pos in range(1, r):
                u, _, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
                if rt[u, v] and float(R[u, v]) < seg_r[pos - 1] + seg_r[pos]:
                    cand_paths_to_try.append(old_p[:pos] + old_p[pos + 1 :])
        # Insert
        if r < inst.K:
            for pos in range(r):
                u, v = old_p[pos], old_p[pos + 1]
                dr_vec = R[u, :] + R[:, v] - seg_r[pos]
                mask = (dr_vec < 0.) & (rt[u, :] == 1) & (rt[:, v] == 1)
                for x in p_nodes:
                    mask[x] = False
                cs = np.flatnonzero(mask)
                if len(cs) > max_cand_per_op:
                    cs = cs[np.argpartition(dr_vec[cs], max_cand_per_op)[:max_cand_per_op]]
                for m_node in cs.tolist():
                    cand_paths_to_try.append(old_p[: pos + 1] + (m_node,) + old_p[pos + 1 :])
        # Replace
        if r >= 2:
            for pos in range(1, r):
                u, _, v = old_p[pos - 1], old_p[pos], old_p[pos + 1]
                dr_vec = R[u, :] + R[:, v] - (seg_r[pos - 1] + seg_r[pos])
                mask = (dr_vec < 0.) & (rt[u, :] == 1) & (rt[:, v] == 1)
                for x in p_nodes:
                    mask[x] = False
                cs = np.flatnonzero(mask)
                if len(cs) > max_cand_per_op:
                    cs = cs[np.argpartition(dr_vec[cs], max_cand_per_op)[:max_cand_per_op]]
                for m_node in cs.tolist():
                    cand_paths_to_try.append(old_p[:pos] + (m_node,) + old_p[pos + 1 :])

        rng.shuffle(cand_paths_to_try)
        moved = False
        for new_p in cand_paths_to_try[:28]:
            if time.perf_counter() >= deadline:
                break
            if engine.improve(d,t_star,t_star,new_p):
                cur_paths[d][t_star]=new_p
                single+=1
                moved=True
                break
            if engine.improve(d,0,engine.T-1,new_p):
                cur_paths[d]=[new_p]*engine.T
                moved=True
                break

        if moved:
            cur_loads=inst.ticks()
            accepted+=1
            times.append(time.perf_counter_ns())
            last_imp_t=time.perf_counter()
            stagnant_iters=arc_rank_ptr=0
        else:
            stagnant_iters+=1
            if stagnant_iters>=20:
                arc_rank_ptr+=1
                stagnant_iters=0
                if use_vns and arc_rank_ptr%top_arcs_cycle==0:
                    # Original VNS resets to global best. Both moves already
                    # publish only strict lex improvements so current == best.
                    vns_restarts+=1
    events=engine.trace()
    if events:
        assert len(events)==len(times)
        for ev,dt in zip(events,times,strict=True):
            ev[0]=dt
    else:
        assert not accepted
        events=[[times[0],0,-1,-1,int(cur_loads.max()),0,0,int(pinned_mask.sum()),0,0,0]]
    return dict(_events=events,iterations=iters,accepted=accepted,single=single,diagonal=accepted-single,
                vns_resets=vns_restarts),cur_paths
