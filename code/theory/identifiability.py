"""Identifiability of latent semantic opportunity q and form choice r.
All records are simulated; no human experimental data are used.
"""
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
q,r=.35,.60
N=128;theta=q*r
# Fisher information under Y only (Bernoulli(q*r))
grad=np.array([r,q]);I_only=N/(theta*(1-theta))*np.outer(grad,grad)
# Fisher info with O and Y observed: independent q-Bernoulli O likelihood and r-Bernoulli choice among O=1
I_labelled=np.diag([N/(q*(1-q)),N*q/(r*(1-r))])
assert abs(np.linalg.det(I_only))<1e-8
assert np.linalg.det(I_labelled)>0
rng=np.random.default_rng(20261114)
rows=[]
for n in [32,64,128,256,512]:
 for i in range(4000):
  O=rng.binomial(1,q,n);Y=O*rng.binomial(1,r,n)
  qhat=O.mean();rhat=Y.sum()/O.sum() if O.sum()>0 else np.nan
  phat=Y.mean()
  rows.append(dict(n=n,rep=i,qhat=qhat,rhat=rhat,product=phat))
p=pd.DataFrame(rows)
out=p.groupby('n').agg(nrep=('rep','size'),q_mae=('qhat',lambda x:np.mean(abs(x-q))),r_mae=('rhat',lambda x:np.nanmean(abs(x-r))),product_mae=('product',lambda x:np.mean(abs(x-theta)))).reset_index()
out.to_csv(OUT/'q_r_recovery.csv',index=False)
pick=[]
for qgrid in [.21,.25,.30,.35,.40,.50,.60,.70,.80]:
 rgrid=theta/qgrid
 if rgrid<=1:pick.append(dict(q=qgrid,r=rgrid,theta=qgrid*rgrid,loglik_yonly_at_example=50*np.log(theta)+78*np.log1p(-theta)))
pd.DataFrame(pick).to_csv(OUT/'q_r_nonidentifiability_ridge.csv',index=False)
(OUT/'fisher_information.json').write_text(json.dumps({'q':q,'r':r,'N':N,'yonly':I_only.tolist(),'labeled':I_labelled.tolist(),'yonly_eigenvalues':np.linalg.eigvalsh(I_only).tolist(),'labeled_eigenvalues':np.linalg.eigvalsh(I_labelled).tolist()},indent=2))
print('Fisher Y-only',I_only,'eigs',np.linalg.eigvalsh(I_only))
print('Fisher O-observed',I_labelled,'eigs',np.linalg.eigvalsh(I_labelled))
print('RECOVERY',out.to_string(index=False))
