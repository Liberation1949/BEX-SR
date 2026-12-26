"""Single-pass SL1 and lookahead SL2. CoW from the two steelman drivers."""
from __future__ import annotations
import time
import numpy as np
from .common import CONFIG, default_paths, evaluate_solution, lex_compare_6dp
from .cg import compute_active_demands, run_diag_cg, run_period_cg_waterfill


def solve_steel(inst,ecmp,deadline,label,n_threads=1):
    CONFIG['n_threads'] = int(n_threads)
    T=inst.horizon
    active_d,_=compute_active_demands(inst,commonguard=True)
    inc_paths=default_paths(inst)
    inc_ev=evaluate_solution(inst,ecmp,inc_paths)
    inc_loads=inc_ev["loads"]
    pinned,cap_lock=inst.peel()
    live=np.stack([pg.live_mask for pg in ecmp.periods])
    active_mask=live & ~pinned
    pools={d:[inst.demands[d]] for d in active_d}
    reserve=0.5 if label=="SL1" else 1.
    anc_dl=min(deadline-reserve, time.perf_counter()+0.75*max(reserve,deadline-time.perf_counter()))
    r_anc=run_diag_cg(inst,ecmp,active_d,pools,active_mask,cap_lock,anc_dl,
        obj_mode="minimax",max_rounds=80,mip_reserve_frac=0.25,mip_cap_s=12.,
        inc_paths=inc_paths,inc_ev=inc_ev,inc_loads=inc_loads)
    anchor_paths,inc_ev,inc_loads=r_anc["paths"],r_anc["ev"],r_anc["loads"]
    inc_paths=[list(row) for row in anchor_paths]
    pinned,cap_lock=inst.peel(inc_paths)
    active_mask=live & ~pinned
    z_free=float(np.max(np.where(active_mask,inc_loads,0.)))
    q_free=int(np.max(np.where(active_mask,inc_ev["raw_ticks"],0)))
    upper=(q_free+0.5)/1e6
    stats={"cg_rounds":r_anc["cg_rounds"],"anchor_improved":r_anc["improved"],
           "pool_size":sum(len(a) for a in pools.values()),
           "anchor_s":{k:r_anc[k] for k in ("pricing_s","lp_s","mip_s")}}
    if label=="SL1":
        surr=cap_lock.copy()
        surr[active_mask]=upper
        obj=np.where(active_mask & (inc_loads>=0.5*z_free), inc_loads**2, 0.)
        stats.update(weighted_rounds=0,weighted_improved=False)
        if np.any(active_mask) and float(obj.max())>1e-8 and deadline-time.perf_counter()>0.6:
            r=run_diag_cg(inst,ecmp,active_d,pools,active_mask,surr,deadline,
                obj_mode="weighted_sum",obj_weights=obj,max_rounds=10,
                mip_reserve_frac=0.35,mip_cap_s=12.,inc_paths=inc_paths,
                inc_ev=inc_ev,inc_loads=inc_loads)
            stats.update(weighted_rounds=r["cg_rounds"],weighted_improved=r["improved"])
            stats["cg_rounds"]+=r["cg_rounds"]
            if r["improved"]:
                inc_paths=r["paths"]
        return stats,inc_paths

    assert label=="SL2"
    processed=0
    active_d_set=set(active_d)
    tot_rounds = r_anc["cg_rounds"]
    t3_improved_periods = 0

    for t in range(T):
        rem_t = deadline - time.perf_counter()
        if rem_t < 0.25:
            break
        slice_t = rem_t / (T - t)
        p_dl = time.perf_counter() + slice_t
        prev_p = [inc_paths[d][t - 1] for d in range(inst.d_count)] if t >= 1 else None
        next_p = [anchor_paths[d][t + 1] for d in range(inst.d_count)] if t < T - 1 else None
        kp = inst.budgets[t] if t >= 1 else None
        kn = inst.budgets[t + 1] if t < T - 1 else None
        # Skip zero-move impossible single-period when both neighboring kappa < 3
        if (kp is None or kp < 3) and (kn is None or kn < 3):
            continue

        # Lock all-zero demands to default; carry forward period-zero demands from prev_p (or anchor) at 0 cost!
        act_t: list[int] = []
        locked_t: dict[int, tuple[int, ...]] = {}
        for d in range(inst.d_count):
            if d not in active_d_set:
                locked_t[d] = inst.demands[d]
            elif float(inst.vol[t, d]) == 0.0:
                locked_t[d] = prev_p[d] if prev_p is not None else anchor_paths[d][t]
            elif next_p is not None and inst.vol[t+1,d]==0:
                # A change just before a zero period would also spend Z.
                locked_t[d]=next_p[d]
            else:
                act_t.append(d)
        if not act_t:
            continue

        cap_t = cap_lock[t].copy()
        z_ub_t=upper
        processed+=1
        res_t = run_period_cg_waterfill(
            inst, ecmp, t, act_t, locked_t,
            cur_paths_t=[inc_paths[d][t] for d in range(inst.d_count)],
            cur_loads_t=inc_loads[t],
            cap_lock_t_init=cap_t,
            deadline=p_dl,
            budget_mode="kt",
            prev_paths=prev_p,
            kappa_prev=kp,
            next_paths=next_p,
            kappa_next=kn,
            max_tiers=1,
            max_rounds_per_tier=35,
            edit_eps=1e-7,
            seed_extra_paths=[anchor_paths[d][t] for d in range(inst.d_count)],
            z_ub=z_ub_t,
        )
        tot_rounds += res_t["cg_rounds"]
        if res_t["improved"]:
            cand_paths = [list(row) for row in inc_paths]
            for d in range(inst.d_count):
                cand_paths[d][t] = res_t["paths_t"][d]
            ev_c = evaluate_solution(inst, ecmp, cand_paths, return_full_vector=True)
            if ev_c["feasible"] and lex_compare_6dp(ev_c["lex_vector_6dp"], inc_ev["lex_vector_6dp"])[0] < 0:
                inc_paths = cand_paths
                inc_ev = ev_c
                inc_loads=ev_c["loads"]
                t3_improved_periods += 1
    stats.update(cg_rounds=tot_rounds,changed_periods=t3_improved_periods,
                 processed=processed)
    return stats,inc_paths
