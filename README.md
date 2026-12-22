# BiME

Source code for scoring tomato ripeness and evaluating detections. The entry point is `run.py`.

Use Python 3.12 on a CPU. Install dependencies with `python -m pip install -r requirements.txt`.

Supply the processed candidate features, fitted coefficients and reference tables in `data/inputs/`, detection traces and rankings in `data/rankings/`, and a checksum manifest in `data/SHA256SUMS.txt` (SHA-256, two spaces, path relative to `data/`).

Run `python run.py` or `python run.py --full` for the paired bootstrap analysis. Outputs go to `results/`.
