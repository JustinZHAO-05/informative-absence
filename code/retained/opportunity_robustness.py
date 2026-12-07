import numpy as np,pandas as pd,json
from scipy.special import betaln,gammaln
from pathlib import Path
rng=np.random.default_rng(60617)
d=pd.read_csv('results/opportunity_test_predictions.csv');rows=[];fams=[];surv=[]
for role,z in d.groupby('role'):
 for sub,x in [('all',z),('seen8',z[z.n_train>=8])]:
  for base in ['pool','word_point','word_beta']:
   t=x.assign(gain=x.ll_context_beta-x['ll_'+base]).groupby('word').agg(gain=('gain','sum'),n=('n','sum'),pairs=('word','size'))
   ids=rng.integers(len(t),size=(20000,len(t))); gs=t.gain.to_numpy()[ids].sum(1)/t.n.to_numpy()[ids].sum(1);ci=np.quantile(gs,[.025,.975])
   rows.append(dict(role=role,subset=sub,comparison='context_minus_'+base,words=len(t),tokens=int(t.n.sum()),gain_nats_token=t.gain.sum()/t.n.sum(),lo=ci[0],hi=ci[1]))
   for f,y in x.groupby('family'):fams.append(dict(role=role,subset=sub,baseline=base,family=f,tokens=int(y.n.sum()),gain_nats_token=(y.ll_context_beta-y['ll_'+base]).sum()/y.n.sum()))
 for n in [4,8,16,32]:
  x=z[(z.n>=n)&(z.n_train>=8)].copy()
  if len(x)<3:continue
  N=x.n.to_numpy();K=x.yes.to_numpy();ok=N-K>=n;obs=np.zeros(len(x));obs[ok]=np.exp(gammaln(N[ok]-K[ok]+1)-gammaln(N[ok]-K[ok]-n+1)-gammaln(N[ok]+1)+gammaln(N[ok]-n+1))
  pars=json.loads(Path('results/opportunity_parameters.json').read_text());kap=pars['kappa_context'];pctx=np.exp(betaln(kap*x.mu,kap*(1-x.mu)+n)-betaln(kap*x.mu,kap*(1-x.mu)))
  pbeta=np.exp(betaln(x.ap,x.bp+n)-betaln(x.ap,x.bp));ppoint=(1-x.mu)**n
  for name,p in [('word_point',ppoint),('word_beta',pbeta)]:
   x['diff']=(p*p-2*p*obs)-(pctx*pctx-2*pctx*obs);x['obs']=obs;x['ctx']=pctx;x['base']=p
   q=x.groupby('word').agg(diff=('diff','sum'),pairs=('word','size'),obs=('obs','sum'),ctx=('ctx','sum'),base=('base','sum'));ids=rng.integers(len(q),size=(20000,len(q)));v=q['diff'].to_numpy()[ids].sum(1)/q.pairs.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);surv.append(dict(role=role,n=n,baseline=name,words=len(q),pairs=len(x),observed=obs.mean(),context=pctx.mean(),baseline_pred=p.mean(),brier_gain=x['diff'].mean(),lo=ci[0],hi=ci[1]))
pd.DataFrame(rows).to_csv('results/opportunity_cluster_inference.csv',index=False);pd.DataFrame(fams).to_csv('results/opportunity_family_scores.csv',index=False);pd.DataFrame(surv).to_csv('results/opportunity_survival_inference.csv',index=False)
print('TOKEN GAINS',flush=True);print(pd.DataFrame(rows).query("subset=='seen8'").round(5).to_csv(index=False),flush=True)
print('SURVIVAL',flush=True);print(pd.DataFrame(surv).query("n==16 and baseline=='word_beta'").round(5).to_csv(index=False),flush=True)
