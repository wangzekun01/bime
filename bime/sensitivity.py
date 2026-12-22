"""Recompute acquisition-group transfer, entry rates and equal-output comparisons."""
import numpy as np
import pandas as pd
from paths import INPUTS, RANKINGS, RESULTS as out
from replay import diagnostics, DS
T=[np.load(RANKINGS/f'trace{f}.npz',allow_pickle=False) for f in range(5)]
gr=pd.read_csv(RANKINGS/'groups.csv')
xz=pd.read_csv(INPUTS/'groups_checked.csv')
ar=[]
for j,row in xz.iterrows():
 ds=row.collection
 mask=gr.dataset==ds
 k=ds+'_0'
 assert list(T[0][k+'_ids'])==list(gr[mask].image_key)
 b=T[0][k+'_counts'][gr[mask].group.values==row.diagnosis,:3]
 g,h,f=b.sum(0)
 assert h==row.H_diagnostic
 ar.append([ds,row.diagnosis,row.evaluation,len(b),g,h,f,'F' if f<g else 'G','F' if row.entry_F_minus_G>0 else 'G','F' if row.loss_F_minus_G>0 else 'G'])
z=pd.DataFrame(ar,columns=['dataset','diagnosis','evaluation','images','G','H','F','rarer','diagnosed','larger_loss'])
z.to_csv(out/'group_comparison.csv',index=False)
print(z.to_string(index=False))
# Recalculate the entry contrast at 80% matched recall using the same 2000 paired image resamples as for the loss contrasts.
df=pd.read_csv(INPUTS/'component_bilateral.csv'); rows=[]
for j,ds in enumerate(DS):
 n=len(T[0][ds+'_0_counts'])
 rng=np.random.default_rng(np.random.SeedSequence(5439,spawn_key=(j,)))
 W=np.vstack([np.ones(n,dtype=int),rng.multinomial(n,np.full(n,1/n),size=2000)]).astype(np.int32)
 for a,col in [('BiME',4),('no_u',5),('no_v',6)]:
  scores=[]
  for tr in T:
   for part in range(3):
    z=tr[f'{ds}_{part}_xy'].copy()
    z[:,4]=z[:,col]
    scores.append(diagnostics(z,W))
  r=np.mean(scores,0)
  target=df[(df.dataset==ds)&(df.arm==a)&(df.recall==80)].iloc[0]
  assert abs(r[0]-(target.exclude_G-target.exclude_F))<1e-7
  lo,hi=np.quantile(r[1:],[.025,.975])
  rows.append([ds,a,r[0],lo,hi])
  print(ds,a,round(r[0],4),round(lo,3),round(hi,3),flush=True)
pd.DataFrame(rows,columns=['dataset','arm','entry_F_minus_G','lo','hi']).to_csv(out/'entry80_check.csv',index=False)

# Transfer check under cue removal, no model changes or inference.
from replay import get_ap
outcomes=[]
for t in xz.itertuples():
 ds=t.collection
 G=gr[gr.dataset==ds].group.to_numpy()
 diag=(G==t.diagnosis).astype(np.int32)[None,:]
 test=(G==t.evaluation).astype(np.int32)[None,:]
 for tag,column in [('BiME',4),('no_u',5),('no_v',6)]:
  data=[]
  for tr in T:
   for part in range(3):
    key=f'{ds}_{part}'
    cnt=tr[key+'_counts'][:,:3].astype(int)
    z=tr[key+'_xy'].copy()
    z[:,4]=z[:,column]
    e=diagnostics(z,diag)[0]
    ap=get_ap(tr[key+'_'+tag],test,test@cnt[:,1])[0]
    data.append([e,ap[2]-ap[1],ap[0]])
  e,l,pr=np.mean(data,0)
  rare='G' if (diag@cnt)[0,0]<(diag@cnt)[0,2] else 'F'
  if tag=='BiME':np.testing.assert_allclose([e,l,pr],[t.entry_F_minus_G,t.loss_F_minus_G,t.AP50_H],atol=1e-6)
  outcomes.append([ds,t.diagnosis,t.evaluation,tag,e,l,pr,rare,int(e*l>0),int((l<0)==(rare=='G'))])
a=pd.DataFrame(outcomes,columns=['dataset','diagnostic','evaluation','arm','entry_F_minus_G','loss_F_minus_G','half50','rarer','correct','rarer_correct'])
a.to_csv(out/'transfer.csv',index=False)
print(a.round(3).to_string(index=False))

# Hold the number of reported semi-ripe detections per image equal in the three primary conditions.
# Restricting each ranked list to an image prefix preserves earlier within-image COCO decisions.
tags=['BiME','no_u','no_v']
prefix=[]
for ds in DS:
 for fold,tr in enumerate(T):
  for part in range(3):
   key=f'{ds}_{part}'
   cnt=tr[key+'_counts'][:,:3].astype(int); n=len(cnt)
   lists=[tr[key+'_'+tag] for tag in tags]
   sizes=np.array([np.bincount(p[:,0].astype(int),minlength=n) for p in lists])
   cap=sizes.min(0)
   for tag,p in zip(tags,lists):
    assert (np.diff(p[:,2])<=0).all()
    def AP(x):
     return get_ap(x,np.ones((1,n),dtype='i'),np.array([cnt[:,1].sum()]))[0]
    a=AP(p)
    im=p[:,0].astype(int);ix=np.argsort(im,kind='stable')
    ind=np.arange(len(p))-np.repeat(np.r_[0,np.bincount(im,minlength=n).cumsum()[:-1]],np.bincount(im,minlength=n))
    keep=np.zeros(len(p),bool);keep[ix]=ind<cap[im[ix]]
    assert np.array_equal(np.bincount(im[keep],minlength=n),cap)
    b=AP(p[keep])
    prefix.append([ds,fold,part,tag,len(p),keep.sum(),a[0],b[0],b[1],b[2]])
pc=pd.DataFrame(prefix,columns=['dataset','fold','part','arm','n_original','n_equal','AP_original','AP_equal','loss_G_equal','loss_F_equal'])
chk=pc.merge(pd.read_csv(INPUTS/'component_results.csv'),on=['dataset','fold','part','arm'],validate='1:1')
assert len(chk)==135 and (chk.n_original==chk.Hout).all()
np.testing.assert_allclose(chk.AP_original,chk.half50,atol=1e-7,rtol=0)
pc.to_csv(out/'prefix.csv',index=False)
av=pc.groupby(['dataset','arm'])[['n_original','n_equal','AP_original','AP_equal','loss_G_equal','loss_F_equal']].mean()
print(av.round(4).to_string())
print(av.groupby('arm').mean().round(4).to_string())
for ds in DS:
 print(ds,'D',av.loc[(ds,'no_u'),'AP_equal']-av.loc[(ds,'no_v'),'AP_equal'],'R',av.loc[(ds,'BiME'),'loss_F_equal']-av.loc[(ds,'BiME'),'loss_G_equal'])
