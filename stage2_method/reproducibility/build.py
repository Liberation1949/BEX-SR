"""Build only the project library, using the isolated ziglang 0.13.0 wheel."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parent.parent
OPTIONS = ["c++", "-std=c++20", "-O3", "-DNDEBUG", "-fno-rtti", "-s", "-shared"]


def main():
    if not sys.flags.dont_write_bytecode:
        raise RuntimeError("use -B -X utf8")
    psutil.Process().cpu_affinity([6])
    folder = Path(os.environ["TASR_ZIG_HOME"]).resolve()
    tool = folder / "ziglang/zig.exe"
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(folder / "cache"),
               ZIG_LOCAL_CACHE_DIR=str(folder / "local"), TEMP=str(folder), TMP=str(folder))
    assert subprocess.check_output([tool, "version"], env=env).strip() == b"0.13.0"
    assert sys.argv[1:] in (["--trial"],["--release"])
    trial=sys.argv[1]=="--trial"
    src=ROOT/("experiments/development" if trial else "implementation/native")
    target = src/"engine.dll"
    args = ["-DSEARCH"]
    tmp=folder/"build02b"/("trial" if trial else "release")
    tmp.mkdir(exist_ok=True,parents=True)
    start = time.perf_counter()
    # Build from an ASCII-only compiler working directory. No global installation.
    result = subprocess.run([tool, *OPTIONS, *args, str(src / "api.cpp"),
                             "-o", "engine.dll"], cwd=tmp, env=env)
    print("single-core build wall", round(time.perf_counter() - start, 3), flush=True)
    result.check_returncode()
    blob = (tmp / "engine.dll").read_bytes()
    with target.open("xb") as f:
        f.write(blob)
    print(hashlib.sha256(blob).hexdigest(), len(blob), target)


if __name__ == "__main__":
    main()
