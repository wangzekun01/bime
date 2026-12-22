"""Rebuild the paired image bootstrap for semi-ripe AP50 and its loss components."""
from paths import RANKINGS as BASE, RESULTS
import numpy as np
import argparse,csv,hashlib
DS=['OpenField-BD','tomatOD','TomatoMAP-Seg']
names=['BiME','no_u','no_v','red']
read=lambda f: list(csv.DictReader(f.open(encoding='utf-8-sig')))
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
def get_ap(det,W,den):
    # At a maximum of the precision envelope, a prefix ends with a true positive.
    idx=det[:,0].astype(int); typ=det[:,1].astype(int)
    hit=np.flatnonzero(typ==1)
    assert len(hit)>0
    levels=np.linspace(0,1,101)
    answer=[]
    for st in range(0,len(den),96):
        w=W[st:st+96]; sz=len(w)
        tp=w[:,idx[hit]].cumsum(1,dtype=np.int32)
        total=w[:,idx[:hit[-1]+1]].cumsum(1,dtype=np.int32)[:,hit]
        p=tp/np.maximum(total,1)
        env=np.maximum.accumulate(p[:,::-1],1)[:,::-1]
        index=np.stack([np.searchsorted(a,levels) for a in tp/den[st:st+sz,None]])
        def select(mat,pos):
            return np.take_along_axis(np.column_stack((mat,np.zeros(len(w)))),pos,axis=1)
        ap=100*select(env,index).mean(axis=1)
        # For ties choose the shortest prefix that achieves the envelope.
        L=len(hit)
        first=np.minimum.accumulate(np.where(p==env,np.arange(L),L)[:,::-1],axis=1)[:,::-1]
        pp=np.take_along_axis(np.column_stack((first,np.full(sz,L,dtype=int))),index,axis=1)
        assert np.all((pp==L)==(index==L))
        assert np.allclose(select(p,pp).mean(1)*100,ap)
        terms=[ap]
        for t in [0,2,3,4,5]:
            bad=np.flatnonzero(typ==t)
            mass=w[:,idx[bad]].cumsum(1,dtype=np.int32)
            n=np.searchsorted(bad,hit)
            fp=np.column_stack((np.zeros(sz,dtype=np.int32),mass))[:,n]
            terms.append(100*select(fp/np.maximum(total,1),pp).mean(1))
        terms.append(100*(pp==L).mean(1))
        matrix=np.column_stack(terms)
        assert np.allclose(matrix.sum(1),100,rtol=0,atol=1e-7)
        answer.append(matrix)
    return np.vstack(answer)
def diagnostics(z,subset):
    # Work with ties grouped before setting the fractional threshold.
    order=np.argsort(-z[:,4],kind='stable')
    images,y=z[order,0].astype(int),z[order,1].astype(int)
    first=np.flatnonzero(np.r_[True,np.diff(z[order,4])!=0])
    gap=[]
    for start in range(0,len(subset),96):
        w=subset[start:start+96,images]
        def grouped(k):return np.add.reduceat(w*(y==k),first,axis=1,dtype=np.int32)
        H=grouped(1)
        h=H.cumsum(1)
        assert np.all(h[:,-1]>0)
        ix=(h*5>=4*h[:,[-1]]).argmax(axis=1)
        row=np.arange(len(ix))
        frac=1-(h[row,ix]-.8*h[:,-1])/H[row,ix]
        def entered(k):
            Z=grouped(k)
            assert np.all(Z.sum(1)>0)
            return (Z.cumsum(1)[row,ix]-Z[row,ix]*(1-frac))/Z.sum(1)
        gap.extend(100*(entered(2)-entered(0)))
    return np.array(gap)
def check(fold):
    vals=np.load(BASE/f'trace{fold}.npz',allow_pickle=False)
    proof={}
    for ix,ds in enumerate(DS):
        n=[604,277,727][ix]
        # Distinct streams prevent spurious correlations between collections.
        rng=np.random.default_rng(np.random.SeedSequence(5439,spawn_key=(ix,)))
        W=np.vstack([np.ones(n,dtype=int),rng.multinomial(n,np.full(n,1/n),size=2000)]).astype(np.int32)
        for part in range(3):
            key=f'{ds}_{part}'
            ids=vals[key+'_ids']; cnt=vals[key+'_counts']
            assert len(ids)==len(set(ids))==n
            proof[key+'_idsha']=np.array(hashlib.sha256(('\n'.join(ids)).encode()).hexdigest())
            proof[key+'_annotations']=cnt[:,:3]
            den=W@cnt[:,1].astype(np.int32)
            assert min(den)>0
            for name in names:
                trace=vals[key+'_'+name]
                assert (np.diff(trace[:,2])<=0).all()
                z=get_ap(trace,W,den)
                proof[key+'_'+name]=z

        print('verified',ds,fold,flush=True)
    np.savez_compressed(RESULTS/f'boot{fold}.npz',**proof)
    vals.close()
    print('finished',fold,flush=True)

def ensure_bootstrap(force=False):
    for f in range(5):
        if force or not (RESULTS/f'boot{f}.npz').exists():
            check(f)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',action='store_true',help='Recompute all five folds even if a cache exists.')
    args=parser.parse_args()
    ensure_bootstrap(force=args.bootstrap)
