"""Second calculation of the handoff table from cold files. No report helpers or ep.paired."""
from array import array
from collections import Counter
import csv
from fractions import Fraction as Q
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys

HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/"experiments"))
from ledger import REG, RUNS, HERE, read

RESULTS=HERE/"results"
DEV=REG["2B-Tune"]+REG["2A-Sel"]
ORIG=("SL1","SL2","SL3")
OLD="BEST_SL"
EXT="BEST_SL_PLUS"
TRIAL=("BEX-base","BEX-pace","BEX-compress")
NAMES=REG["controls"]+REG["family"]
GROUPS={"Dev":DEV,"2B-Tune":REG["2B-Tune"],"2A-Sel":REG["2A-Sel"],
        "DevA":[n for n in DEV if n.startswith("setA-")],"DevB":[n for n in DEV if n.startswith("setB-")]}


def csv_rows(name):
    with (RESULTS/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def cell(n,m,a,r):
    if m in (OLD,EXT):
        choices=[cell(n,method,a,r) for method in (ORIG+(("SL3-Cpp",) if m==EXT else ()))]
        witness=min((x for x,t,z in choices if x),key=lambda x:x[0],default=None)
        return witness,sum(t for x,t,z in choices),max(z for x,t,z in choices)
    stage="tune" if m in TRIAL else ("heavy" if a==300 else "main")
    if r:
        stage=("repeat300" if a==300 else "repeat") if m in REG["key_repeats"] else (
            "supp0" if m=="BEX_0" else "supp2")
    slug=f"{stage}_{m}_{n}_{a}_{r}"
    p=RUNS/slug
    record=read(p/"record.json")
    receipt=record["saved"]
    vector=None
    if receipt:
        d=read(p/"detail.json")
        ok=(receipt["elapsed_ns"]<=a*10**9 and not receipt["fallback"] and not d["zero"] and
            record["termination"] in ("RETURNED","TIMEOUT") and
            max(record["peak_rss_bytes"],receipt["peak_rss_bytes"])<=REG["rss"])
        if ok:
            ticks=array("q")
            ticks.frombytes((p/"ticks.bin").read_bytes())
            q=tuple(sorted(ticks,reverse=True))
            score=json.loads(gzip.decompress((HERE/"judgements"/slug/"metrics.json.gz").read_bytes()))
            lb=read(HOME.parent/"stage2_candidates/references"/n/"certificate.json")
            excess=sum((Q(v)-Q(b["lower"]) for v,b in zip(score["period_mlu"],lb,strict=True)),Q(0))
            assert min(d["costs"],default=0)>=0 and q==tuple(score["lex_ticks"]) and score["eligible"]
            vector=q,sum(d["costs"]),excess,int(Q(score["max_budget_sat"])==1),m
    return vector,record["total_ns"],record["peak_rss_bytes"]


def compare(x,y):
    if not (x and y):
        return "BOTH_FAIL" if not x and not y else "SELF_FAIL" if not x else "OTHER_FAIL"
    return "WIN" if x[0]<y[0] else "LOSS" if x[0]>y[0] else "TIE"


def counts(signs):
    c=Counter(signs)
    return f"{c['WIN']}/{c['TIE']}/{c['LOSS']}"


def check():
    rows=csv_rows("four_eyes.csv")
    assert len(rows)==len({r["method"] for r in rows})==21
    assert {r["method"] for r in rows}==set(NAMES+[OLD,EXT,*TRIAL])
    for row in rows:
        m=row["method"]
        search=m in TRIAL
        left=TRIAL[0] if search else "BEX"
        assert row["left"]==left
        cells=[]
        for a in ([10,60] if search else [10,60,300]):
            groups={"heavy":REG["heavy"]} if a==300 else ({"2B-Tune":REG["2B-Tune"]} if search else GROUPS)
            ids=next(iter(groups.values()))
            cells.extend(cell(n,m,a,0) for n in ids)
            for group,names in groups.items():
                signs=[compare(cell(n,left,a,0)[0],cell(n,m,a,0)[0]) for n in names]
                assert row[f"{group}_{a}"]==counts(signs)
                assert int(row[f"{group}_{a}_failures"])==sum(s.endswith("FAIL") for s in signs)
            for r in (1,2):
                if row.get(f"rep{r}_{a}"):
                    expected=[compare(cell(n,left,a,r)[0],cell(n,m,a,r)[0]) for n in ids]
                    assert counts(expected)==row[f"rep{r}_{a}"]
        ok=[x for x,t,z in cells if x]
        assert int(row["cells"])==len(cells) and int(row["strict"])==len(ok)
        assert float(row["wall_s"])==sum(t for x,t,z in cells)/1e9
        assert float(row["peak_MiB"])==max(z for x,t,z in cells)/2**20
        if ok:
            assert int(row["edit"])==sum(x[1] for x in ok)
            assert float(row["excess"])==float(sum(x[2] for x in ok))
            assert int(row["saturated"])==sum(x[3] for x in ok)
    checked=0
    for row in csv_rows("pairs.csv"):
        if row["eligibility"]!="strict":
            continue
        n,m,a=row["instance"],row["opponent"],int(row["limit_s"])
        x,y=cell(n,"BEX",a,0)[0],cell(n,m,a,0)[0]
        assert row["result"]==compare(x,y)
        if x and y:
            j=next((i for i,(u,v) in enumerate(zip(x[0],y[0],strict=True),1) if u!=v),0)
            assert int(row["first_rank"])==j
            assert int(row["delta_ticks"])==(y[0][j-1]-x[0][j-1] if j else 0)
            assert row["right_witness"]==y[-1]
        checked+=1
    assert checked==34*(len(NAMES)+2)
    print("Independent raw tick cross-check",len(rows),"variants",checked,"strict pairs OK")
    cell.cache_clear()


if __name__=="__main__":
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    check()
