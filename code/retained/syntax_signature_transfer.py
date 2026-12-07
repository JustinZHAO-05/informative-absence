"""Counterpart to the right-context bridge: observed morphosyntactic signatures.
Gold grammatical context is supplied, and target article labels remain excluded.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.special import expit,betaln,logit
from scipy.optimize import minimize
rng=np.random.default_rng(60623)
c=pd.read_csv('results/syntax_counts.csv');tr=c[(c.split!='test')&(c.role=='adult')];tot=tr.groupby('word')[['yes','n']].sum();tot=tot[tot.n>=8].sort_index();words=list(tot.index);wi={w:i for i,w in enumerate(words)};N=tot.n.to_numpy();Y=tot.yes.to_numpy()
sig=tr.pivot_table(index='word',columns='stratum',values='n',aggfunc='sum',fill_value=0).reindex(words).fillna(0);X=sig.to_numpy()/N[:,None];X=np.column_stack([np.ones(len(words)),X]);order=rng.permutation(len(words));fold=np.empty(len(words),int);fold[order]=np.arange(len(words))%5
checks=[]
def fit(B,lam):
 base=Y[B].sum()/N[B].sum();init=np.r_[logit(base),np.zeros(X.shape[1]-1)]
 def f(b):
  z=X[B]@b;p=expit(z);v=np.sum(N[B]*np.logaddexp(0,z)-Y[B]*z)+lam*np.sum(b[1:]**2)/2;g=X[B].T@(N[B]*p-Y[B]);g[1:]+=lam*b[1:];return v,g
 r=minimize(f,init,jac=True,method='L-BFGS-B',options={'maxiter':1000,'gtol':1e-7,'ftol':1e-11});checks.append(bool(r.success));return r.x
pred=np.zeros(len(words));pool=np.zeros(len(words));selected=[]
for f in range(5):
 fitidx=np.flatnonzero(fold!=f);test=np.flatnonzero(fold==f);loss=[]
 for lam in [.1,1,10,100]:
  v=0
  for g in [i for i in range(5) if i!=f]:
   A=np.flatnonzero(fold==g);B=np.flatnonzero((fold!=f)&(fold!=g));b=fit(B,lam);z=X[A]@b;v+=np.sum(N[A]*np.logaddexp(0,z)-Y[A]*z)
  loss.append(v)
 lam=[.1,1,10,100][int(np.argmin(loss))];b=fit(fitidx,lam);pred[test]=expit(X[test]@b);pool[test]=Y[fitidx].sum()/N[fitidx].sum();selected.append(dict(fold=f,lambda_ridge=lam,inner_loss=loss))
te=pd.read_csv('results/bridge_rate_predictions.csv');idx=te.word.map(wi).to_numpy();te['mu_syntax_signature']=pred[idx];te['ll_syntax_signature']=betaln(4*pred[idx]+te.yes,4*(1-pred[idx])+te.n-te.yes)-betaln(4*pred[idx],4*(1-pred[idx]));te.to_csv('results/syntax_signature_predictions.csv',index=False)
rows=[];rng=np.random.default_rng(60624)
for role,x in te.groupby('role'):
 for baseline in ['pool','bridge']:
  q=x.assign(gain=x.ll_syntax_signature-x['ll_'+baseline]).groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ids=rng.integers(len(q),size=(20000,len(q)));v=q.gain.to_numpy()[ids].sum(1)/q.n.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);rows.append(dict(role=role,baseline=baseline,words=len(q),tokens=int(q.n.sum()),gain=q.gain.sum()/q.n.sum(),lo=ci[0],hi=ci[1]))
pd.DataFrame(rows).to_csv('results/syntax_signature_summary.csv',index=False);Path('results/syntax_signature_audit.json').write_text(json.dumps({'features':list(sig.columns),'folds':selected,'all_optimizers_successful':all(checks),'kappa_fixed':4,'n_training_fits':len(checks)},indent=2));print(pd.DataFrame(rows).round(6).to_csv(index=False))
