"""Read the actual frozen index and seals. Do not execute the 02A or pre-Dev verifiers."""
import csv
import sys
from pathlib import Path
from hashlib import sha256

HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/"experiments"))
from ledger import (ROOT,REG,read,sha,git,locked,check_seal)

FROZEN=ROOT/"stage2_candidates"


def sealed_hash(values):
    return sha256("".join(f"{v}  {k}\n" for k,v in sorted(values.items())).encode("utf8")).hexdigest()


def check():
    locked()
    spec=read(FROZEN/"tier1.json")
    assert sha(FROZEN/"tier1.json")==REG["tier_2a"]
    assert spec["file_count"]==len(spec["files"]) and not any(k.endswith(".md") for k in spec["files"])
    for rel,signature in spec["files"].items():
        assert sha(FROZEN/rel)==signature,rel
    for rel,signature in spec["upstream"].items():
        if not rel.endswith(".md"):
            assert sha(ROOT/rel)==signature,rel
    for tag,commit in {**spec["tags"],"P2A_r1":REG["p2a"]}.items():
        assert git("rev-parse",tag)==commit
    assert not git("diff","--name-only","P2A_r1","--","stage2_candidates")
    assert not git("diff","--name-only","P1_r1","--","01_problem_and_protocol")
    assert not git("status","--short","--untracked-files=all","--",
        "stage2_candidates","01_problem_and_protocol","01_literature","02_reproduction","03_problem_mining","04_spike",
        "memory/00_literature_and_reproduction.md","memory/01_problem_and_protocol.md")
    for name,g in spec["sealed"].items():
        seals=g["seals"]
        assert sealed_hash(seals)==g["digest"] and len(seals)==g["count"]
        assert set(seals)=={p.name for p in (FROZEN/name).iterdir() if p.is_dir()}
        for folder,sig in seals.items():
            p=FROZEN/name/folder
            assert sha(p/"seal.json")==sig
            check_seal(p)
    with (FROZEN/"results/run_manifest.csv").open(encoding="utf8",newline="") as f:
        tdp=[r for r in csv.DictReader(f) if r["method"] in ("TDP","TDP_0")]
    assert len([r for r in tdp if r["replicate"]=="0"])==64
    for r in tdp:
        assert spec["sealed"]["runs"]["seals"][r["run_id"]]==r["seal_sha256"]
        assert spec["sealed"]["judgements"]["seals"][r["run_id"]]==r["score_seal_sha256"]
    print("P2A_r1",len(spec["files"]),"fixed files",sum(g["count"] for g in spec["sealed"].values()),
          "sealed directories. Archived TDP and zero-control cells",len(tdp))


if __name__=="__main__":
    import psutil
    assert __debug__ and sys.flags.utf8_mode and sys.flags.dont_write_bytecode
    psutil.Process().cpu_affinity([16])
    check()
