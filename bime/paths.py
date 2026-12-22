"""Use the repository root regardless of the caller's working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data" / "inputs"
RANKINGS = ROOT / "data" / "rankings"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
