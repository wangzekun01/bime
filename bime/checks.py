"""Recompute the signed contrasts and the acquisition-group checks from frozen semi-ripe detections."""
import numpy as np
from paths import RESULTS
from replay import DS, BASE, get_ap, diagnostics, read, write, ensure_bootstrap
arms = ['BiME','no_u','no_v']
def point_ci(t):
    return (t[0],*np.percentile(t[1:],[2.5,97.5]))
def show(t):
    x,l,h=point_ci(t)
    return f'{x:.2f} [{l:.2f}, {h:.2f}]'
def compare(ds,mean):
    bi,nu,nv = [mean[a] for a in arms]
    # F minus G gauges which error is currently larger. A positive last contrast means removal of v costs more.
    loss=bi[:,2]-bi[:,1]
    gu=nu[:,1]-bi[:,1]
    fv=nv[:,2]-bi[:,2]
    u=bi[:,0]-nu[:,0]
    v=bi[:,0]-nv[:,0]
    delta=v-u
    np.testing.assert_allclose(delta,nu[:,0]-nv[:,0],atol=1e-9)
    if ds in DS:
        same = (np.sign(loss[1:]) == np.sign(loss[0])) & (np.sign(delta[1:]) == np.sign(delta[0]))
        print(f'{ds} | Both contrast signs preserved in {same.sum()}/{same.size} draws')
    return dict(collection=ds, F_minus_G=show(loss),green_change_no_u=show(gu),
                full_change_no_v=show(fv),drop_u=show(u),drop_v=show(v),drop_v_minus_drop_u=show(delta))

def run():
    ensure_bootstrap()
    groups=read(BASE/'groups.csv')
    summaries=[]; checks=[]; totals=[]; means={}
    for ds in DS:
        study=[r for r in groups if r['dataset']==ds]
        groupsets=[]; trials={a:[] for a in arms}
        rate=[]
        for fold in range(5):
            with np.load(BASE/f'trace{fold}.npz',allow_pickle=False) as tr, np.load(RESULTS/f'boot{fold}.npz',allow_pickle=False) as bt:
                for part in range(3):
                    key=f'{ds}_{part}'
                    cnt=tr[key+'_counts'][:,:3].astype(int)
                    z=tr[key+'_xy']
                    q,u,v,r=z[:,8:12].T
                    np.testing.assert_allclose(z[:,4:8],np.column_stack([q*u*v,q*v,q*u,q*u*(1-r)]),atol=1e-6)
                    np.testing.assert_array_equal(cnt,bt[key+'_annotations'])
                    n=len(cnt)
                    if study:
                        assert [r['image_key'] for r in study]==list(tr[key+'_ids'])
                        grp=np.array([r['group'] for r in study])
                        keep=[g for g in np.unique(grp) if cnt[grp==g,1].sum()>0]
                        assert len(keep)==2
                        for name in keep:
                            assert (cnt[grp==name].sum(0)>0).all()
                        W=np.stack([grp==name for name in keep]).astype(np.int32)
                        assert (W.sum(0)<=1).all()
                        rates=diagnostics(z,W)
                        bi=get_ap(tr[key+'_BiME'],W,W@cnt[:,1])
                        groupsets.append(np.column_stack([rates,bi[:,2]-bi[:,1],bi[:,0]]))
                    for a in arms:
                        item=bt[key+'_'+a]
                        assert item.shape==(2001,7)
                        det=tr[key+'_'+a]
                        np.testing.assert_allclose(get_ap(det,np.ones((1,n),dtype=np.int32),np.array([cnt[:,1].sum()]))[0],item[0],atol=1e-6)
                        trials[a].append(item)
                        if a=='BiME':
                            y=z[:,1]
                            h=np.sort(-z[y==1,4]);goal=np.arange(1,101)*len(h)
                            cuts=h[(goal-1)//100]
                            lo=np.searchsorted(h,cuts)
                            w=(goal/100-lo)/(np.searchsorted(h,cuts,'right')-lo)
                            def entry(k):
                                s=np.sort(-z[y==k,4]);L=np.searchsorted(s,cuts)
                                return (L+w*(np.searchsorted(s,cuts,'right')-L))/len(s)
                            rate.append(100*(entry(2)-entry(0)))

        means[ds]={a:np.mean(trials[a],axis=0) for a in arms}
        summaries.append(compare(ds,means[ds]))
        d=np.mean(rate,0)
        totals.append(dict(collection=ds,full_harder=int(sum(d>0)),green_harder=int(sum(d<0)),ties=int(sum(d==0)),entry_gap50=d[49],entry_gap80=d[79]))
        if study:
            pooled=np.mean(groupsets,axis=0)
            for i,name in enumerate(keep):
                j=1-i
                e,_,_=pooled[i]
                _,loss,ap=pooled[j]
                checks.append(dict(collection=ds,diagnosis=keep[i],evaluation=keep[j],n_diagnostic=int(W[i].sum()),
                                   n_evaluation=int(W[j].sum()),H_diagnostic=int(W[i]@cnt[:,1]),H_evaluation=int(W[j]@cnt[:,1]),
                                   entry_F_minus_G=e,loss_F_minus_G=loss,AP50_H=ap))
    macro={a:np.mean([means[ds][a] for ds in DS],axis=0) for a in arms}
    averages=compare('Mean',macro)
    averages['F_minus_G']=''
    summaries.append(averages)
    for k,data in [('paired_cues',summaries),('groups_checked',checks),('recall_grid',totals)]:
        write(RESULTS/(k+'.csv'),data)
        for x in data:print(*[round(v,3) if isinstance(v,float) else v for v in x.values()])
if __name__=='__main__':run()
