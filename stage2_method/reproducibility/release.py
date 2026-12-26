"""02B evidence manifest. Tier-2 prose is versioned by Git and has no content digest."""
from __future__ import annotations
import csv
from pathlib import Path
import stat
import sys
import psutil

HOME=Path(__file__).resolve().parents[1]
THIS=HOME/"reproducibility"
sys.path[:0]=[str(HOME/"experiments"),str(THIS)]
from ledger import (REG,ROOT,VAL,RUNS,IMPL,read,sha,dump,git,locked)
from design import FINAL_LOCK,USAGE
from judge import SCORES
from panel import RESULTS,DERIVED
from archive_check import sealed_hash

MANIFEST=HOME/"release_manifest.json"
TWO=("method_spec.md","claim_evidence_matrix.md","stage3_falsification_handoff.md",
     "runner_up_archive.md","theory/proofs.md","theory/algorithm.md","validation/power.md",
     "validation/fairness.md","validation/assessment.md","validation/guard_review.md",
     "experiments/results/four_eyes.md","reproducibility/README.md","README.md","plan.md")
SECTIONS=(RUNS,SCORES)
STEPS={"preregister":"bd30241","before_trials":"f4afd54","before_release_cells":"0f4428a"}
PROTECTED=("01_literature","02_reproduction","03_problem_mining","04_spike","01_problem_and_protocol",
           "stage2_candidates","memory/00_literature_and_reproduction.md","memory/01_problem_and_protocol.md")


def rel(p):
    return p.relative_to(HOME).as_posix()


def leaf_files():
    for p in sorted(HOME.rglob("*")):
        assert not p.is_symlink() and "__pycache__" not in p.parts and p.suffix not in (".pyc",".pyo"),p
        if p.is_file():
            yield p


def gather():
    locked()
    g=read(VAL/"guard_report.json")
    assert read(VAL/"logs/upstream_exit.json")=={"exit_code":0}
    old=read(ROOT/"stage2_candidates/tier1.json")
    with (RESULTS/"four_eyes.csv").open("r",encoding="utf8",newline="") as f:
        variants=[r["method"] for r in csv.DictReader(f)]
    with (RESULTS/"compute.csv").open("r",encoding="utf8",newline="") as f:
        bill=list(csv.DictReader(f))[-1]
    assert len(set(variants))==len(variants)
    all_files=list(leaf_files())
    prose=sorted(rel(f) for f in all_files if f.suffix==".md")
    assert set(TWO)<=set(prose)
    leaves={rel(f):sha(f) for f in all_files if f!=MANIFEST and f.suffix!=".md"}
    directories={}
    for folder in SECTIONS:
        by={p.name:leaves[rel(p/"seal.json")] for p in sorted(folder.iterdir()) if p.is_dir()}
        directories[rel(folder)]=dict(count=len(by),digest=sealed_hash(by),seals=by)
    assert directories[rel(RUNS)]["count"]==directories[rel(SCORES)]["count"]
    direct={k:v for k,v in leaves.items() if not any(k.startswith(f+"/") for f in directories)}
    for f in ("core_impl.py","guard.py","config.json","native/engine.dll","soundness_test.py"):
        assert rel(IMPL/f) in direct
    tags={**old["tags"],"P2A_r1":REG["p2a"]}
    assert all(git("rev-parse",tag)==v for tag,v in tags.items())
    assert not git("diff","--name-only",REG["base"],"--",*PROTECTED)
    q=read(USAGE)["queries"][-1]
    snapshot=dict(paper=12,stage="02B",revision="r2",model="1.0",protocol="1.0",
        human="PENDING_HUMAN (02B)",stop=True,branch="p12/tasr-02b",paradigm="T",
        supplementary=["S","E"],winner="BEX",carrier="PRE_LOCKED · Elsevier Computer Networks · CCF-B / V3",
        language="L2",base=REG["base"],tags=tags,
        upstream_tier1={k:v for k,v in old["upstream"].items() if not k.endswith(".md")},
        frozen_tournament_index=REG["tier_2a"],commits={k:git("rev-parse",v) for k,v in STEPS.items()},
        prior_query_commit=q["prior_commit"],query_registration=read(RUNS/q["keys"][0]/"environment.json")["git"],
        tier_2=dict(version="02B r1",files=prose,policy="Git revision and sections, no document digests"),
        tier_1=dict(hash="SHA-256 over exact file bytes",count=len(leaves),digest=sealed_hash(leaves),
            # Only the manifest is excluded from its own dictionary. It is pinned in both live pointers.
            direct=direct,short={k:v[:12] for k,v in leaves.items()},sealed=directories),
        environment=read(THIS/"environment.json"),policy=read(FINAL_LOCK)["policy"],
        official_controls=REG["controls"],family=REG["family"],envelopes=DERIVED,variants=variants,
        release_action=g["challenge_action"],stop_evolution=g["evolution_stop"],
        ablate_and_prune=g["G5"]["ablation"],decision_sha=sha(VAL/"decision.json"),
        raw_panel=g["G1"]["panel"],reuse=g["G4"],cpu_with_allowances_s=float(bill["cpu_s"]),
        cap_s=REG["cpu_cap_s"],scope="Dev only. One authorized 00B maintenance exit, no research results.",
        entry="reproducibility/verify_stage2b.py")
    return snapshot


def anchors(v):
    t=v["tier_1"]
    return {"release_manifest.json":sha(MANIFEST)[:12],"all Tier-1":t["digest"][:12],
            **{p+"/":d["digest"][:12] for p,d in t["sealed"].items()},
            **{p:d[:12] for p,d in t["direct"].items()}}


def check(strict=True):
    expected=read(MANIFEST)
    data=gather()
    assert data==expected, "manifest mismatch"
    if strict:
        for f in leaf_files():
            assert not f.stat().st_mode & stat.S_IWRITE,f
    print("02B Tier-1",data["tier_1"]["count"],"bound files plus manifest",sha(MANIFEST)[:12],
          "total digest",data["tier_1"]["digest"][:12],flush=True)
    return data


def protect():
    # Only files in this release, never upstream. Validate all paths before setting attributes.
    check(False)
    files=list(leaf_files())
    assert HOME==ROOT/"stage2_method" and all(f.resolve().is_relative_to(HOME) for f in files)
    for f in files:
        if f.stat().st_mode&stat.S_IWRITE:
            f.chmod(stat.S_IREAD)


if __name__=="__main__":
    assert __debug__ and sys.flags.dont_write_bytecode and sys.flags.utf8_mode
    psutil.Process().cpu_affinity([16])
    if sys.argv[1:]==["--create"]:
        dump(MANIFEST,gather())
        print(sha(MANIFEST),len(anchors(read(MANIFEST))))
    elif sys.argv[1:]==["--protect"]:
        protect()
    elif sys.argv[1:]==["--hash-only"]:
        check(False)
    elif not sys.argv[1:]:
        check()
    else:
        raise SystemExit("expected --create, --hash-only, --protect, or no arguments")
