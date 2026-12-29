"""Score tomatoes in an image using a trained BiME model."""
import argparse
import hashlib
import json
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
    parser.add_argument("image", type=Path, nargs="?", help="Image to score")
    parser.add_argument("--model", type=Path, default=Path("models/fold0"), help="Trained fold directory")
    parser.add_argument("--part", type=int, choices=(0, 1, 2), default=0, help="Color model within this fold")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), help="Defaults to the first visible GPU if available")
    parser.add_argument("--full", action="store_true",
                        help="Also recompute the 2,000 paired draws for the boundary analyses.")
    args = parser.parse_args()
    if args.image is not None:
        if args.full:
            parser.error("--full is for the archived evaluation only")
        if not args.image.is_file():
            parser.error(f"Image not found: {args.image}")
        for name in ("color.json", "yolo11n/weights/last.pt", "faster.pth"):
            if not (args.model / name).is_file():
                parser.error(f"Missing {args.model / name}. Run train.py or specify --model.")
        import torch
        from bime.pipeline import predict
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        print(json.dumps(predict(args.image, args.model, args.part, device), indent=2))
        return

    # Preserve the original no-image evaluation for existing study workspaces.
    if not (ROOT / "data" / "SHA256SUMS.txt").is_file():
        if args.full:
            parser.error("--full requires the local evaluation archive")
        parser.print_help()
        return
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
