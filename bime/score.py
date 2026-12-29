"""BiME grade scores for retained candidates and fitted color models."""
from pathlib import Path
import csv
import json
import numpy as np


def score(matrix, coefficients):
    # Column zero is the image index. l_num is z_S + z_F in the article (z_H + z_F in the archive).
    p, g, h, o, l_num, w = matrix[:, 1:7].T
    X = matrix[:, 7:23]
    assert X.shape[1] == 16
    np.testing.assert_allclose(w, X[:, 2] * X[:, 11], atol=1.e-7, rtol=0.)
    coefs = np.asarray(coefficients)
    logits = X @ coefs[:, :-1].T + coefs[:, -1]
    c, full = (1. / (1. + np.exp(-logits))).T
    v = 1. - full
    d = h / np.maximum(h + g, 1.e-9)
    # Preserve the stored precision of the region scores for division.
    local = d.copy()
    for size, dtype in ((4, np.float32), (8, np.float64)):
        use = (matrix[:, 23] == size) & (o > 1.e-6)
        local[use] = l_num[use].astype(dtype) / o[use].astype(dtype)
    q = np.sqrt(np.maximum(0., p*o))
    u = ((d+local)*.5 + c)*.5
    scores = np.column_stack([q*np.sqrt(g*(1-u)), q*(u*v), q*w])
    keep = (scores >= .001) | (scores.argmax(axis=1)[:, None] == np.arange(3))
    return scores, keep

BASE = Path(__file__).resolve().parents[1] / "data" / "inputs"


def read(name):
    with (BASE / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check():
    splits = read('laboro_folds.csv')
    assert len(splits) == len({r['image'] for r in splits}) == 643
    assert len({(r['block'], r['fold'], r['part']) for r in splits}) == 41
    heads = json.loads((BASE/'color_heads.json').read_text('utf8'))
    counts = {(r['dataset'],int(r['fold']),int(r['part']),int(r['grade'])):
              (int(r['reported']),int(r['below'])) for r in read('grade_counts.csv')}
    n = 0
    for f in range(5):
        with np.load(BASE/f'scores13_{f}.npz',allow_pickle=False) as fold:
            for ds in fold.files:
                data = fold[ds]
                for k, coef in enumerate(heads[f]):
                    S, keep = score(data, coef)
                    assert keep.any(axis=1).all()
                    for j in range(3):
                        rows = S[keep[:,j],j]
                        assert counts[ds,f,k,j] == (len(rows), int((rows < .001).sum()))
                        n += 1
    assert n == len(counts) == 135
    print('Confirmed 135 grade-specific output counts and below-threshold counts.')

if __name__ == '__main__':
    check()
