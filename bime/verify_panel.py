"""Recompute three-grade AP50 and check paired estimates from saved draws."""
import csv
import json
import numpy as np
from paths import INPUTS as SRC, RANKINGS as ROOT
from score import score

metrics = ['green50', 'half50', 'full50', 'mAP50']

def rows(name):
    with (SRC / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def ap50(record, n):
    tp = record[:, 1].cumsum()
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.]
    return 100 * envelope[np.searchsorted(tp / n, np.linspace(0, 1, 101))].mean()

def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)

draws = np.load(ROOT / 'panel_draws.npz', allow_pickle=False)
est = {}
for j in range(5):
    with np.load(ROOT / f'rank{j}.npz', allow_pickle=False) as fold:
        for row in rows('component_results'):
            if int(row['fold']) != j or row['arm'] != 'BiME':
                continue
            ds = row['dataset']
            key = ds + '_' + row['part'] + '_'
            counts = fold[key+'counts'].sum(axis=0)
            vals = [ap50(fold[key+str(k)], counts[k]) for k in range(3)]
            vals.append(np.mean(vals))
            check(vals, [float(row[k]) for k in metrics])
            est.setdefault(ds, []).append(vals)
assert len(est) == 3
for ds, vals in est.items():
    assert len(vals) == 15
    check(np.mean(vals, axis=0), draws[ds + '_BiME'][0])

def paired(ds, control, metric):
    a = draws[ds+'_BiME']
    b = draws[ds+'_'+control]
    assert len(a) == len(b) == 2001
    j = metrics.index(metric)
    k = j if b.shape[1] == 4 else ['half50','mAP50'].index(metric)
    delta = a[:, j] - b[:, k]
    return np.r_[delta[0], np.percentile(delta[1:], [2.5, 97.5])]

panel = rows('paired_differences')
assert len(panel) == 126
for r in panel:
    check(paired(r['dataset'], r['id'], r['metric']), [float(r[k]) for k in ['delta','lo','hi']])
n = 0
for r in rows('fusion_paired'):
    if r['method'] in ('FasterRCNN', 'YOLO11nSeg'):
        continue
    for k in metrics:
        check(paired(r['dataset'], r['method'], k), [float(r[k+x]) for x in ('', '_lo','_hi')])
        n += 1
assert n == 60
print('Checked 45 three-grade AP50 estimates, 126 panel contrasts and 60 matched-detector contrasts.')

# Compare calculated scores with the retained semi-ripe rankings.
heads = json.loads((SRC / 'color_heads.json').read_text('utf8'))
n = 0
for f in range(5):
    with np.load(SRC/f'scores13_{f}.npz',allow_pickle=False) as fold, np.load(
            ROOT/f'trace{f}.npz',allow_pickle=False) as trace:
        for ds in fold.files:
            data = fold[ds]
            for part, coefs in enumerate(heads[f]):
                S, keep = score(data, coefs)
                a = keep[:,1]
                im, sc = data[a,0].astype(int), S[a,1]
                actual = trace[f'{ds}_{part}_BiME']
                # Compare within image, independent of cross-image ties.
                key = np.lexsort((-sc, im))
                sorted_im = im[key]
                count = np.bincount(sorted_im)
                pos = np.arange(len(im)) - np.repeat(count.cumsum()-count, count)
                key = key[pos<100]
                rows = actual[np.argsort(actual[:,0],kind='stable')]
                np.testing.assert_array_equal(im[key], rows[:,0])
                np.testing.assert_allclose(sc[key], rows[:,2], atol=1e-11, rtol=0)
                n += len(key)
print(f'Confirmed {n} semi-ripe scores against the ranked detection records.')
