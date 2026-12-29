# BiME

Bilateral Maturity Evidence (BiME) for tomato ripeness assessment.

- [`bime/score.py`](bime/score.py) implements `score(matrix, coefficients)`, which computes unripe, semi-ripe and fully ripe scores from candidate features and fitted coefficients.
- [`run.py`](run.py) runs the study's evaluation workflow. It requires local experiment files that are not included in this repository.

Training code is not included.

## Environment

Python 3.12 (CPU)

```bash
python -m pip install -r requirements.txt
```
