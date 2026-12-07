from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.special import betaln,logsumexp
from scipy.stats import beta
from scipy.optimize import minimize_scalar
from numpy.polynomial.legendre import leggauss
pa=json.loads(Path('results/opportunity_parameters.json').read_text());a,b=pa['a'],pa['b'];d=pd.read_csv('results/word_family_counts.csv');tr=d[(d.split!='test')&(d.role=='adult')].groupby(['family','word'])[['yes','n']].sum().reset_index();tot=tr.groupby('word')[['yes','n']].sum();tr=tr.join(tot,on='word',rsuffix='_all');tr=tr[(tr.n_all-tr.n)>=8].copy();tr['A']=a+tr.yes_all-tr.yes;tr['B']=b+tr.n_all-tr.n-tr.yes_all+tr.yes
te=pd.read_csv('results/opportunity_test_predictions.csv');te['A']=te.ap;te['B']=te.bp

def nodes(x,Q):
 u,w=leggauss(Q);u=(u+1)/2;w=w/2;mu=beta.ppf(u[None,:],x.A.to_numpy()[:,None],x.B.to_numpy()[:,None]);return np.clip(mu,1e-12,1-1e-12),np.log(w)
def likelihood(x,mu,lw,k):
 aa=k*mu;bb=k*(1-mu);return logsumexp(lw[None,:]+betaln(aa+x.yes.to_numpy()[:,None],bb+(x.n-x.yes).to_numpy()[:,None])-betaln(aa,bb),axis=1)
mu,lw=nodes(tr,64);opt=minimize_scalar(lambda z:-likelihood(tr,mu,lw,np.exp(z)).sum(),bounds=(-4,10),method='bounded');k=float(np.exp(opt.x));m64,w64=nodes(te,64);m128,w128=nodes(te,128);ll64=likelihood(te,m64,w64,k);ll128=likelihood(te,m128,w128,k);te['ll_nested']=ll128;te.to_csv('results/nested_test_predictions.csv',index=False)
rng=np.random.default_rng(60620);out=[];fam=[]
for role,z in te.groupby('role'):
 x=z[z.n_train>=8].copy()
 for base in ['word_point','word_beta','context_beta']:
  x['gain']=x.ll_nested-x['ll_'+base];g=x.groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ids=rng.integers(len(g),size=(20000,len(g)));v=g.gain.to_numpy()[ids].sum(1)/g.n.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);out.append(dict(role=role,baseline=base,words=len(g),tokens=int(g.n.sum()),gain=g.gain.sum()/g.n.sum(),lo=ci[0],hi=ci[1]))
  for f,t in x.groupby('family'):fam.append(dict(role=role,baseline=base,family=f,tokens=int(t.n.sum()),gain=t.gain.sum()/t.n.sum()))
pd.DataFrame(out).to_csv('results/nested_summary.csv',index=False);pd.DataFrame(fam).to_csv('results/nested_family_summary.csv',index=False);audit=dict(kappa=k,success=bool(opt.success),quadrature64_128_max_abs_logdiff=float(np.max(abs(ll64-ll128))),quadrature64_128_mean_abs_logdiff=float(np.mean(abs(ll64-ll128))),fit_rows=len(tr));Path('results/nested_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True);print(pd.DataFrame(out).round(6).to_csv(index=False),flush=True)
