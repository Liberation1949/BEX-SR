"""Finite probes and independent exact comparisons. No production data reads."""
from array import array
import itertools as it
import json
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "01_problem_and_protocol")]
import psutil
psutil.Process().cpu_affinity([6])
import verify_stage1 as fixtures
import model_spec as m
import eval_protocol as ep
import exact_oracle as oracle
if "--trial" in sys.argv:
    sys.path.insert(0,str(HERE.parent/"experiments/development"))
from core_impl import Engine, lib, ptr, ok


def micro():
    f = fixtures
    native = f.native_controls()
    cases = f.theorem_controls()
    return [f.triangle(), f.triangle((0,)), f.triangle((3,)), f.triangle((None,)),
            f.triangle(extra=True), *native, *cases, f.ladder(1, 2), f.ladder(3, 2),
            f.ladder(1, 3), f.toy(1, [], []), f.toy(2, [(0, 1, 1, 2)], [(0, 1, (3,))]),
            f.toy(3, [(0, 2, 1, 1), (0, 1, 1, 1), (1, 2, 1, 1)], [(0, 2, (0, 0))],
                  budgets=(3,))]


def equal(u, plan):
    z = u.z
    e = m.evaluate(z, plan)
    flow, ticks, info = u.state()
    assert u.ratios(flow) == e.loads and tuple(sorted(ticks,reverse=True)) == e.vector
    assert tuple(info[1:z.T]) == e.costs
    assert info[-2:] == [sum(e.zero_now), sum(e.zero_always)]
    if u.bound is not None:
        lb = u.ratios(u.bound)
        assert lb == tuple(tuple(fixtures.cut_ledger(m.Period(z, t))[0]) for t in range(z.T))
        cert = m.prefix_certificate(it.chain(*lb), it.chain(*e.loads))
        assert u.lock() == len(cert)
        assert {i for i, b in cert} == {i for i, flag in enumerate(u.pins) if flag}
    return e


def fmt(paths):
    buf = array('i')
    for p in paths:
        buf.append(len(p)-1)
        buf.extend(p)
    return buf


def test_boundaries(method):
    # Two mutually blocking demands. Any single flip worsens the peak.
    z = fixtures.toy(3,[(0,2,1,10),(0,1,1,100),(1,2,1,15)],
                     [(0,2,(8,)),(0,2,(5,))])
    a,b = ((0,2),), ((0,1,2),)
    u = Engine(z)
    u.set((a,b))
    start = u.state()
    scores = [m.evaluate(z, p).vector for p in ((a,b),(a,a),(b,b),(b,a))]
    assert scores[3] < scores[0] < min(scores[1:3])
    assert not u.improve(0,0,0,b[0]) and not u.improve(1,0,0,a[0])
    buf = fmt(b+a)
    for j in range(400):
        assert ok(lib.try_pair(0,1,ptr(buf),1,0)) and u.state() == start
    assert ok(lib.try_pair(0,1,ptr(buf),1,1))
    equal(u,(b,a))
    assert not ok(lib.try_pair(0,1,ptr(fmt(a+b)),1,1))
    equal(u,(b,a))
    # K=8, first/last insertion, deletion, duplicate segment and a full budget.
    z = fixtures.toy(9,[(i,j,1,1 if (i,j)==(0,8) else 50)
                         for i in range(9) for j in range(9) if i!=j],
                     [(0,8,(1,1)),(0,8,(0,0))],8,(9,))
    u=Engine(z)
    path = tuple(range(9))
    assert u.improve(0,1,1,path)
    full = (((0,8), path), ((0,8), (0,8)))
    assert equal(u,full).costs==(9,)
    assert not u.improve(1,1,1,(0,1,8))
    for bad in ((0,1,0,1,8), (0,0,8), (0,1,2,3,4,5,6,7,0,8)):
        try:
            u.set(((bad,bad),full[1]))
        except ValueError:
            pass
        else:
            raise AssertionError("accepted illegal path")
        equal(u,full)
    # Exact incremental decisions vs full sort. Include shared arcs, revisits,
    # transient zeros, repeated rewrites and rollback in both directions.
    rng=random.Random(73)
    z=fixtures.toy(6, [(i,j,1+rng.randrange(3),rng.randint(1,40))
                       for i in range(6) for j in range(6) if i!=j],
                   [(0,5,(8,0,6)),(0,5,(4,7,1)),(1,4,(4,5,6))],5,(14,14))
    u=Engine(z)
    h=m.default_plan(z)
    accepted=0
    for itn in range(360):
        if itn%60==0:
            h=m.default_plan(z)
            u.set(h)
        d=rng.randrange(3)
        x=z.demands[d]
        a,b=sorted((rng.randrange(3),rng.randrange(3)))
        p=(x.src,*rng.sample([j for j in range(z.n) if j not in (x.src,x.dst)],rng.randrange(5)),x.dst)
        if itn%9==0:
            p=(x.src,x.dst)
        trial=tuple(tuple(p if d==i and a<=t<=b else q for t,q in enumerate(row))
                    for i,row in enumerate(h))
        try:
            e=m.evaluate(z,trial)
            improves=not any(e.zero_now) and e.vector<m.evaluate(z,h).vector
        except ValueError:
            improves=False
        assert bool(u.improve(d,a,b,p))==improves
        if improves:
            h=trial
            accepted+=1
        equal(u,h)
    assert accepted>0
    # Truly joint proposals with shared labels, asymmetric room at the
    # two boundaries, and transient zeros. Check the whole state on refusal.
    joint=0
    for itn in range(180):
        if itn%15==0:
            h=m.default_plan(z)
            u.set(h)
        d,b=rng.sample(range(3),2)
        trial=list(h)
        for j in (d,b):
            x=z.demands[j]
            w=rng.choice([i for i in range(z.n) if i not in (x.src,x.dst)])
            alt=(x.src,w,x.dst)
            lo=rng.choice([0,0,1,2])
            trial[j]=tuple(alt if t>=lo else p for t,p in enumerate(h[j]))
        trial=tuple(trial)
        try:
            e=m.evaluate(z,trial)
            good=not any(e.zero_now) and e.vector<m.evaluate(z,h).vector
        except ValueError:
            good=False
        packed=fmt(trial[d]+trial[b])
        before=u.state()
        assert bool(ok(lib.try_pair(d,b,ptr(packed),1,0)))==good
        assert before==u.state()
        assert bool(ok(lib.try_pair(d,b,ptr(packed),1,1)))==good
        if good:
            h=trial
            joint+=1
        equal(u,h)
    assert joint>0
    print("joint vs full rebuild 180 trials, accepts",joint)
    # Accumulate many ordered changes without resetting the instance.
    z=fixtures.toy(3,[(0,2,1,1),(0,1,1,1000),(1,2,1,1000)],
                   [(0,2,(1,))]*256)
    u=Engine(z)
    for d in range(256):
        assert u.improve(d,0,0,(0,1,2))
    equal(u,tuple(((0,1,2),) for _ in z.demands))
    # 6dp exact midpoint ties, crossing one tick and raw overload without a tick change.
    for k in range(32):
        for offset in (-1,0,1):
            x=F(k*1000+500+offset,10**9)
            z=fixtures.toy(2,[(0,1,1,1)],[(0,1,(x,))])
            u=Engine(z)
            assert equal(u,m.default_plan(z)).vector==(m.tick(x),)
    assert ep.paired(*[dict(panel_key="test",eligible=True,replicate=0,limit_s=10,threads=1,
                            period_mlu=(x,),lex_ticks=(m.tick(x),))
                       for x in (F(1),F(10000004,10000000))])["avoided_overload"]
    print("boundaries empty/full K=8 edits=9 blocked_pair",scores,"rollback=400",
          "random=360 accepts=",accepted,"chain=256 midpoints=96")


def discrimination(method,conf):
    # The interior interval {1,2} cannot be reached by singletons with
    # boundary 2 locked. Carrying the detour everywhere makes the ends worse.
    z=fixtures.toy(3,[(0,2,1,10),(0,1,1,100),(1,2,1,20)],
                   [(0,2,(1,8,8,1)),(1,2,(16,1,1,16))],2,(3,0,3))
    initial=m.default_plan(z)
    target=(((0,2),(0,1,2),(0,1,2),(0,2)),initial[1])
    assert m.evaluate(z,target).costs==(3,0,3)
    alt=m.evaluate(z,target).vector
    orig=m.evaluate(z,initial).vector
    assert alt<orig
    assert alt==min(e.vector for e,p in fixtures.brute(z))
    assert orig==min(e.vector for e,p in fixtures.brute(z) if not any(e.costs))
    # The second case needs a union of edits. Exercise the real selector,
    # the shortlists, the branch for proposals and the actual publish call.
    pair=fixtures.toy(3,[(0,2,1,10),(0,1,1,100),(1,2,1,15)],
                      [(0,2,(8,)),(0,2,(5,))])
    a,b=((0,2),),((0,1,2),)
    for tag,inst,base,best in (("Ht",z,initial,target),("Hx",pair,(a,b),(b,a))):
        start,goal=[m.evaluate(inst,q).vector for q in (base,best)]
        logs=[]
        for coupled in (False,True):
            u=Engine(inst)
            u.set(base)
            u.certify()
            ctr,ev=u.solve(method,10**8,conf,coupled=coupled,audit=True)
            actual=equal(u,ep.from_srpaths(inst,u.sparse())).vector
            logs.append([actual,ctr["both_stuck"]])
            if coupled and tag=="Hx":
                assert actual==goal and ctr["accepted"]==1
                if tag=="Hx":
                    assert ctr["both_stuck"]==1 and ctr["joint"]==1
                diff=ep.compare(actual,start)
                assert (ev[-1][5],ev[-1][8],ev[-1][9])==(
                    diff["right_tick"],diff["first_rank"],diff["left_tick"])
            else:
                assert actual==start
        print("discriminator",tag,"disabled,enabled",logs)


def main(method):
    if not sys.flags.dont_write_bytecode or not __debug__:
        raise RuntimeError("use -B -X utf8, keep assertions enabled")
    import sympy as sy
    x,y,c,p,q,r=sy.symbols("x y c p q r",integer=True)
    assert sy.simplify(((x+r)-(y+r))-(x-y))==0
    assert sy.simplify(c-p+q-(c+(q-p)))==0
    assert all((x+y-2*x*y).subs({x:a,y:b})==abs(a-b) for a,b in it.product(range(2),repeat=2))
    print("SymPy",sy.__version__,"histogram translation, residual and XOR zero residual")
    table=micro()
    ranks=plans=feasible=0
    conf=json.loads((HERE/"config.json").read_text(encoding="utf8"))
    for j,z in enumerate(table):
        out=oracle.solve(z)
        audit=out.audit
        assert audit["run"]["within_budget"]
        exact=fixtures.brute(z)
        plans+=len(exact)
        status=audit["status_termination"][0]
        if not exact:
            assert status=="INFEASIBLE"
            try:
                Engine(z)
            except ValueError as error:
                assert 'infeasible' in str(error)
            else:
                raise AssertionError("unreachable demand")
            print("case",j,status,"correct rejection")
            continue
        assert status=="OPTIMAL"
        opt=min(e.vector for e,p in exact)
        assert opt==audit["incumbent_and_bounds"]["proved"]
        ranks+=len(opt)
        u=Engine(z);u.certify()
        for e,p in exact:
            u.set(p); equal(u,p)
        u.set(m.default_plan(z))
        counts,events=u.solve(method,10**8,conf,audit=True)
        plan=ep.from_srpaths(z,u.sparse())
        if "--trial" in sys.argv:
            for mode in (1,2):
                trial=Engine(z)
                trial.certify()
                trial.solve("BEX",10**8,dict(conf,policy=mode),audit=True)
                ev=equal(trial,ep.from_srpaths(z,trial.sparse()))
                assert not any(ev.zero_now) and opt<=ev.vector
                if mode==2:
                    assert ev.loads==m.evaluate(z,plan).loads
            u=Engine(z)
            u.certify()
            u.set(plan)
        result=equal(u,plan)
        assert not any(result.zero_now) and opt<=result.vector<=m.evaluate(z,m.default_plan(z)).vector
        guard=min(e.vector for e,p in exact if not any(e.zero_now))
        if j==9:
            assert guard[1]==400000 and opt[1]==300000
        delta=ep.compare(result.vector,opt)
        print(json.dumps(dict(case=j,oracle=status,plans=len(exact),rank=delta["first_rank"],
                  gap_ticks=-delta["delta_ticks"],Z0_opt=guard==result.vector,
                  accepted=counts["accepted"],pins=u.pinned),sort_keys=True))
        feasible+=1
    assert (len(table),feasible,ranks,plans)==(18,17,95,74)
    test_boundaries(method)
    discrimination(method,conf)
    print(method,"18 micro 17 feasible 95 ranks 74 plans",
          "OK process_cpu_s",round(time.process_time(),5))


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--trial"])
    main("BEX")
