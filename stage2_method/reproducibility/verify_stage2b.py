"""One command. Read-only audit on the 02B branch, no trial selection or benchmark reruns."""
from __future__ import annotations
from pathlib import Path
import csv
import json
import os
import re
import sys
import subprocess
import time
import xml.etree.ElementTree as ET
from importlib import metadata

if not (__debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode):
    raise SystemExit("run the locked interpreter with -B -X utf8 and assertions enabled")
os.environ.update({k:"1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
os.environ.update(CUDA_VISIBLE_DEVICES="-1",PYTHONDONTWRITEBYTECODE="1",OMP_DYNAMIC="FALSE",PYTHONHASHSEED="0")

import psutil
HERE=Path(__file__).resolve().parent
HOME=HERE.parent
sys.path[:0]=[str(HERE),str(HOME/"experiments"),str(HOME/"implementation"),str(HOME/"validation")]
from ledger import ROOT, REG, VAL, read, sha, git, DEV
from release import MANIFEST, anchors, check as snapshot
from audit_runs import PYTHON, rebuild
from panel import RESULTS
import archive_check
import accounting


def common():
    assert Path(sys.executable)==PYTHON and not sys.argv[1:]
    assert not list(ROOT.rglob("__pycache__")) and not list(HOME.rglob("*.pyc"))
    assert git("branch","--show-current")=="p12/tasr-02b"
    env=read(HERE/"environment.json")
    assert env["python_version"]==sys.version and env["stdlib_abi"]==sys.implementation.cache_tag
    assert env["versions"]=={k:metadata.version(k) for k in env["versions"]}
    assert env["release_dll"]==sha(HOME/"implementation/native/engine.dll")
    assert env["trial_dll"]==sha(HOME/"experiments/development/engine.dll")
    for k,sig in read(HOME/"experiments/baselines/provenance.json").items():
        assert sha(ROOT/k)==sig
    for p in HOME.rglob("*.py"):
        compile(p.read_bytes(),str(p),"exec")
    print("runtime, source and no-bytecode checks OK",flush=True)


def check_pointers(v):
    memory=(ROOT/"memory/02_method_and_falsification.md").read_text(encoding="utf8")
    state=(ROOT/"PROJECT_STATE.md").read_text(encoding="utf8")
    assert memory.startswith("revision: r2\nbased_on: {P1: r1}\nstatus: CURRENT\n")
    for text in (memory,state):
        for token in ["主阶段=02B","主阶段验收=PENDING_HUMAN (02B)","主范式=T","WINNER_METHOD=BEX",
                      "PRE_LOCKED","Elsevier Computer Networks","双语约定=L2","stage2_method",
                      sha(MANIFEST)[:12],"P2A_r1","P1_r1","ec84268","r1"]:
            assert token in text,token
    for tag,commit in v["tags"].items():
        assert tag in state and commit[:7] in state
    for key,sig in anchors(v).items():
        assert f"| {chr(96)}{key}{chr(96)} | {chr(96)}{sig}{chr(96)} |" in memory,key
    previous=git("show",REG["base"]+":memory/02_method_and_falsification.md")
    assert previous.split("status: CURRENT",1)[1].strip() in memory
    assert "d66fa7dd7c13" in state and "d66fa7dd7c13" in memory
    for path in ["implementation/core_impl.py","implementation/native/engine.dll","preregister.json",
                 "validation/indep_val_usage.json","experiments/results/four_eyes.csv",
                 "reproducibility/verify_stage2b.py"]:
        assert v["tier_1"]["short"][path] in state
    assert all(git("rev-parse",t)==value for t,value in v["tags"].items())
    assert git("merge-base",v["query_registration"],v["commits"]["before_release_cells"])==v["commits"]["before_release_cells"]
    print("history, seven frozen tags and both live pointers OK",flush=True)


def normalized(s):
    lines=s.replace("\r","").strip()
    return re.sub(r"(?m)(remaining |process_cpu_s |OK, cpu )[-+0-9.eE]+$",r"\1<TIME>",lines)


def subprocess_checks():
    # Every script is a local 02B test only. No original-stage runner is called.
    cases=[("release_soundness","implementation/soundness_test.py"),
           ("release_steel","experiments/baselines/port_test.py"),
           ("release_adapter","experiments/baselines/test_adapter.py"),
           ("symbolic","theory/symbolic.py"),("micro","theory/micro_cases.py"),
           ("controls","reproducibility/controls.py"),("stress","validation/stress.py"),
           ("power","validation/power.py")]
    for key,rel in cases:
        p=subprocess.run([sys.executable,"-B","-X","utf8",str(HOME/rel)],cwd=ROOT,check=True,
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        log=(VAL/"logs"/(key+".log")).read_text(encoding="utf-8-sig")
        got=p.stdout.decode("utf8")
        assert normalized(log)==normalized(got),(key,got[-1000:])
        print(key,got.strip().splitlines()[-1],flush=True)


def formats(v):
    def deny(value):
        raise ValueError(value)
    for f in HOME.rglob("*.csv"):
        with f.open("r",encoding="utf-8-sig",newline="") as h:
            r=csv.reader(h)
            headers=next(r)
            assert headers and len(headers)==len(set(headers)),f
            count=0
            for line in r:
                assert len(line)==len(headers) and not any(x.strip().lower() in
                    {"nan","inf","-inf","infinity","-infinity"} for x in line),f
                count+=1
            assert count or f.name=="losses_and_excess.csv",f
    for f in HOME.rglob("*.svg"):
        assert ET.parse(f).getroot().tag.endswith("svg")
    for f in HOME.rglob("*.json"):
        if f.is_relative_to(HOME/"experiments/runs") or f.is_relative_to(HOME/"experiments/judgements"):
            continue
        json.loads(f.read_bytes(),parse_constant=deny)
    assert read(VAL/"logs/upstream_exit.json")=={"exit_code":0}
    with (RESULTS/"four_eyes.csv").open(encoding="utf8",newline="") as f:
        methods=[r["method"] for r in csv.DictReader(f)]
    table=(RESULTS/"four_eyes.md").read_text(encoding="utf8")
    assert table.count("\n|")==len(methods)+1
    assert methods==v["variants"] and all("|"+name+"|" in table for name in methods)
    assert "CSV 总变体数 == 表中展示变体数 == "+str(len(methods)) in table
    assert len(methods)==len(set(methods)) and set(methods)==set(REG["controls"]+REG["family"]+
                  REG["derived"]+["BEX-base","BEX-pace","BEX-compress"])
    print("CSV, JSON, SVG, four-eyes table and one-time maintenance receipt OK",flush=True)


def main():
    psutil.Process().cpu_affinity([16])
    common()
    v=snapshot()
    check_pointers(v)
    archive_check.check()
    subprocess_checks()
    formats(v)
    actual=rebuild()
    assert {row["instance"] for row in actual}==set(DEV)
    import report
    data=report.check()
    from four_eyes_check import check as check_numeric_table
    check_numeric_table()
    assert len(data["run_manifest.csv"])==v["raw_panel"]["total"]
    assert len(data["period_metrics.csv"])==sum(
        len(q["period_mlu"]) for q in data["run_manifest.csv"] if q["receipt"])
    from panel import deliver
    account=accounting.files()
    deliver(RESULTS,account,False)
    assert account["compute.csv"][-1]["cpu_s"]==v["cpu_with_allowances_s"]<=REG["cpu_cap_s"]
    assert not list(ROOT.rglob("__pycache__"))
    print("02B verified. Human decision pending. CPU with allowances",v["cpu_with_allowances_s"],
          "verifier process CPU s",round(time.process_time(),3),flush=True)


if __name__=="__main__":
    main()
