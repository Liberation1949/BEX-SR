"""Same cold clock, no historical caches, scores or reference files."""
import time
from .common import Instance, ECMPModel, CONFIG, evaluate_solution


def execute(label,u,seed,stop_ns,n_threads=1):
    CONFIG["seed"]=seed
    start=time.perf_counter_ns()
    inst=Instance(u)
    model=ECMPModel(inst)
    adapt=time.perf_counter_ns()-start
    # Internal method reserve for final full-plan check and cooperative LP stop.
    # File reserve is deducted separately by the common worker.
    reserve=0.025+u.T*u.D*0.000001
    deadline=stop_ns/1e9-reserve
    if label in ("SL1","SL2","T2_TCG_Diag","T3_SR_CGP"):
        deadline-=0.05+0.0000015*u.T*u.D
    # Large full-horizon MIPs may return after the cooperative request.
    # Deduct cleanup from the measured arm; never grant time after it.
    drain=min(0.75,0.00012*u.D) if label in ("SL1","SL2","T2_TCG_Diag") else 0.
    deadline-=drain
    if deadline<=time.perf_counter():
        raise TimeoutError("no baseline search time")
    fallback=False
    if label=="T2_TCG_Diag":
        from .t2 import solve_t2_tcg_instance
        stats,paths=solve_t2_tcg_instance(inst,model,deadline-time.perf_counter(),[],
                                             commonguard=True,n_threads=int(n_threads),kcand=5)
        fallback=not stats["decoded_pools"] and not stats["cg_stopped"]
    elif label=="T3_SR_CGP":
        from .t3 import solve_t3_instance
        stats,paths=solve_t3_instance(inst,model,deadline,n_threads=int(n_threads))
        fallback=bool(not stats["completed"] or stats["solver_fallbacks"])
    elif label=="SRLS":
        from .srls import solve_srls
        stats,paths=solve_srls(inst,model,deadline,seed)
    elif label=="SL3":
        from .sl3 import solve_sl3
        stats,paths=solve_sl3(inst,model,deadline,seed)
    else:
        from .steel import solve_steel
        assert label in ("SL1","SL2")
        stats,paths=solve_steel(inst,model,deadline,label,n_threads=int(n_threads))
        stats.update(integer_masters=inst.integer_masters,integer_decoded=inst.integer_decoded)
        fallback=not inst.integer_decoded and bool(inst.integer_masters or not stats["cg_rounds"])
    a=time.perf_counter_ns()
    ev=evaluate_solution(inst,model,paths)
    if not ev["feasible"]:
        raise ValueError(ev["infeasibility_reason"])
    stats.update(adapter_ns=adapt,final_check_ns=time.perf_counter_ns()-a,drain_s=drain,
                 direct_only=all(len(p)==2 for row in paths for p in row))
    if label.startswith("SL"):
        a=time.perf_counter_ns()
        u.lock()
        inst.cert_ns+=time.perf_counter_ns()-a
    return stats,inst.cert_ns,fallback
