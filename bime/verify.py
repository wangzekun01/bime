"""Check every recorded semi-ripe list against a precision-prefix implementation."""
from paths import RANKINGS as folder, INPUTS, RESULTS
import csv
import numpy as np
from replay import DS, names
def trace_loss(trace,n):
    assert np.all(np.diff(trace[:,2])<=0)
    codes=trace[:,1].astype(int)
    hits=np.cumsum(codes==1)
    precision=hits/np.arange(1,len(trace)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    j=np.searchsorted(hits/n,np.linspace(0,1,101))
    j=j[j<len(trace)]
    eq=np.flatnonzero(precision==envelope)
    idx=eq[np.searchsorted(eq,j)]
    np.testing.assert_allclose(precision[idx],envelope[j])
    losses=[np.sum(np.cumsum(codes==c)[idx]/(idx+1)) for c in (0,2,3,4,5)]
    return 100*np.array([np.sum(precision[idx]),*losses,101-len(j)])/101
records = {}
reference = {}
with (INPUTS / 'component_results.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        reference[(int(r['fold']),r['dataset'],int(r['part']),r['arm'])] = r
assert len(reference) == 180
n=0
for i in range(5):
    with np.load(folder/f'trace{i}.npz',allow_pickle=False) as t:
        for ds in DS:
            for part in range(3):
                prefix=f'{ds}_{part}'
                den=int(t[prefix+'_counts'][:,1].sum())
                for arm in names:
                    key=prefix+'_'+arm
                    det=t[key]
                    out=trace_loss(det,den)
                    np.testing.assert_allclose(out.sum(),100,atol=1e-6,rtol=0)
                    r=reference[i,ds,part,arm]
                    assert len(det)==int(r['Hout']) and den==int(r['Hgt'])
                    np.testing.assert_allclose(out[0],float(r['half50']),atol=1e-6,rtol=0)
                    records.setdefault((ds,arm), []).append(out)
                    n+=1
assert n==180
with (INPUTS / 'component_attribution.csv').open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        arr = records[row['dataset'], row['arm']]
        assert len(arr) == 15
        ref = [float(row[key]) for key in ('half50','G','F','dup','loc','bg','unreached')]
        np.testing.assert_allclose(np.mean(arr,axis=0), ref, atol=1e-6, rtol=0)
print('Verified 180 semi-ripe detection curves and all AP50 shortfall terms.')
