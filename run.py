"""Reproduce BiME scores and evaluate the frozen detection records on the CPU."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def check_files():
    lines = (ROOT / "data" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, rel = line.split("  ", 1)
        if hashlib.sha256((ROOT / "data" / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input checksum mismatch for {rel}")
    print(f"Verified {len(lines)} input files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Also recompute the 2,000 paired draws for the boundary analyses.")
    args = parser.parse_args()
    check_files()
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", PYTHONOPTIMIZE="0")
    steps = ["score", "verify_panel", "verify", "check_rankings", "summarize"]
    if args.full:
        steps.extend(["replay", "checks", "sensitivity", "validate"])
    for step in steps:
        flags = ["--bootstrap"] if step == "replay" else []
        subprocess.run([sys.executable, "-B", str(ROOT/"bime"/(step+".py")), *flags],
                       env=env, check=True)
    print("Completed. See", ROOT / "results")


if __name__ == "__main__":
    main()
