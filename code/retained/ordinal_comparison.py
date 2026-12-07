import numpy as np,pandas as pd,json
from scipy.special import expit
from scipy.optimize import minimize
from pathlib import Path
rng=np.random.default_rng(60614)
d=pd.read_csv('results/judgment_clean_trials.csv');d['cond']=d.condition.eq('preemption').astype(int);d['cellid']=d.cell.map({'attested':0,'alternating':1,'novel':2,'unattested':3});d['y']=d.response.astype(int)-1

def prob(t,full):
 raw=t[:8].reshape(2,4);cuts=np.column_stack([raw[:,0],raw[:,0,None]+np.cumsum(np.exp(raw[:,1:]),axis=1)])
 eta=np.r_[0,t[8:11]][None,:].repeat(2,axis=0);eta[1,3]+=t[11]
 if full:eta[1,1:3]+=t[12:14]
 F=expit(cuts[:,None,:]-eta[:,:,None]);return np.clip(np.diff(np.concatenate([np.zeros((2,4,1)),F,np.ones((2,4,1))],axis=2),axis=2),1e-12,1)
def count(x):
 z=np.zeros((2,4,5));np.add.at(z,(x.cond,x.cellid,x.y),1);return z

def fit(cnt,full,init=None):
 if init is None:
  init=np.r_[np.tile([-3.,0.,0.,0.],2),[-.5,-1.5,-1.5],-1.]
  if full:init=np.r_[init,0.,0.]
 def f(t):return -np.sum(cnt*np.log(prob(t,full)))
 bounds=[(-15,12),(-5,3),(-5,3),(-5,3)]*2+[(-15,15)]*(len(init)-8)
 r=minimize(f,init,method='L-BFGS-B',bounds=bounds,options={'maxiter':1200,'ftol':1e-11,'gtol':1e-5});return r
rows=[];fits=[]
for exp,g in d.groupby('experiment'):
 full0=fit(count(g),False);full1=fit(count(g),True,np.r_[full0.x,0,0]);fits.append(dict(experiment=exp,null_nll=float(full0.fun),full_nll=float(full1.fun),null_success=bool(full0.success),full_success=bool(full1.success),null_parameters=full0.x.tolist(),full_parameters=full1.x.tolist()))
 folds={}
 for _,h in g.groupby('cond'):
  ids=h.pid.unique().to_numpy(copy=True);rng.shuffle(ids)
  folds.update({pid:i%8 for i,pid in enumerate(ids)})
 for k in range(8):
  tr=g[g.pid.map(folds).ne(k)];te=g[g.pid.map(folds).eq(k)]
  r0=fit(count(tr),False);r1=fit(count(tr),True,np.r_[r0.x,0,0]);p0=prob(r0.x,False);p1=prob(r1.x,True)
  tmp=te[['pid','condition']].copy();tmp['gain']=np.log(p1[te.cond,te.cellid,te.y])-np.log(p0[te.cond,te.cellid,te.y]);tmp['nll0']=-np.log(p0[te.cond,te.cellid,te.y]);tmp['nll1']=-np.log(p1[te.cond,te.cellid,te.y])
  for (pid,cond),h in tmp.groupby(['pid','condition']):rows.append(dict(experiment=exp,pid=pid,condition=cond,fold=k,n=len(h),gain=h.gain.mean(),null_loss=h.nll0.mean(),full_loss=h.nll1.mean(),null_success=bool(r0.success),full_success=bool(r1.success)))
 print(exp,'done',flush=True)
r=pd.DataFrame(rows);r.to_csv('results/ordinal_cv_subjects.csv',index=False);Path('results/ordinal_full_fits.json').write_text(json.dumps(fits,indent=2))
summary=[];bs=[]
for exp,g in r.groupby('experiment'):
 a=g.gain.to_numpy();b=a[rng.integers(len(a),size=(20000,len(a)))].mean(1);bs.append(b);ci=np.quantile(b,[.025,.975]);summary.append(dict(experiment=exp,n=len(a),gain=a.mean(),lo=ci[0],hi=ci[1],null_loss=g.null_loss.mean(),full_loss=g.full_loss.mean()))
a=np.mean(bs,0);ci=np.quantile(a,[.025,.975]);summary.append(dict(experiment='study_equal',n=len(r),gain=np.mean([x['gain'] for x in summary]),lo=ci[0],hi=ci[1]))
pd.DataFrame(summary).to_csv('results/ordinal_cv_summary.csv',index=False);print(pd.DataFrame(summary).round(6).to_csv(index=False),flush=True)
