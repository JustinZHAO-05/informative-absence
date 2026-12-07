"""Nested opportunity uncertainty: finite integrals and conditional asymptotic checks.
All experiments here are mathematical/simulated, not human evidence.
"""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.integrate import quad
from scipy.special import betaln,gammaln,digamma
R=Path(__file__).resolve().parents[1]/'results';rng=np.random.default_rng(60622)
def log_m(mu,k,n):
 return betaln(k*mu,k*(1-mu)+n)-betaln(k*mu,k*(1-mu))
def nested(A,B,k,n,C):
 f=lambda mu:np.exp((A-1)*np.log(mu)+(B-1)*np.log1p(-mu)-betaln(A,B)+C*log_m(mu,k,n))
 return quad(f,0,1,epsabs=2e-11,epsrel=1e-10,limit=300)[0]
rows=[]
for A,B,k in [(1,4,4),(2,8,4),(4,16,8)]:
 for n,C in [(1,1),(4,1),(16,1),(64,1),(4,4),(4,16),(16,16),(1,64)]:
  exact=nested(A,B,k,n,C);mu=rng.beta(A,B,1000000);v=np.exp(C*log_m(mu,k,n));mean=v.mean();se=v.std(ddof=1)/np.sqrt(len(v));rows.append(dict(A=A,B=B,kappa=k,n_per_context=n,contexts=C,exact=exact,mc=mean,se=se,z=(mean-exact)/se,plugin=np.exp(C*log_m(A/(A+B),k,n))))
pd.DataFrame(rows).to_csv(R/'hierarchical_mc.csv',index=False)
# Diversity tends to a power law, conditional independence given an uncertain shared mean.
curves=[]
for A,B,k in [(1,4,4),(2,8,4),(4,16,8)]:
 const=np.exp(gammaln(A+B)-gammaln(B))
 for n in [1,4,16]:
  d=k*(digamma(k+n)-digamma(k))
  for C in [1,4,16,64,256,1024,4096,16384,65536,262144]:
   def fn(t):
    mu=t/C
    logm=sum(np.log1p(-k*mu/(k+j)) for j in range(n))
    return np.exp((A-1)*np.log(t)+(B-1)*np.log1p(-mu)+C*logm)
   val=quad(fn,0,min(C,100/d),epsabs=1e-11,limit=300)[0]*np.exp(-A*np.log(C)-betaln(A,B))
   asym=const/(d*C)**A
   curves.append(dict(A=A,B=B,kappa=k,n_per_context=n,contexts=C,survival=val,asymptotic=asym,ratio=val/asym,scale='context_power'))
 # A single persistent local propensity under an uncertain global mean yields log-power decay.
 for logn in [2,4,8,16,32,64,128,256,512,1024,4096]:
  lam=k*logn
  def fn(t):
   mu=t/lam
   lm=log_m(mu,k,np.exp(logn)) if logn<14 else gammaln(k)-gammaln(k*(1-mu))-k*mu*logn
   return np.exp((A-1)*np.log(t)+(B-1)*np.log1p(-mu)+lm)
  val=quad(fn,0,min(lam,100),epsabs=1e-11,limit=300)[0]*np.exp(-A*np.log(lam)-betaln(A,B))
  asym=const/lam**A
  curves.append(dict(A=A,B=B,kappa=k,n_per_context=np.nan,contexts=1,log_n=logn,survival=val,asymptotic=asym,ratio=val/asym,scale='persistent_log_power'))
pd.DataFrame(curves).to_csv(R/'hierarchical_asymptotics.csv',index=False)
checks=[]
for A,B in [(1,4),(2,8),(4,16)]:
 for n in [1,4,16,64]:checks.append(abs(nested(A,B,4,1,n)-np.exp(betaln(A,B+n)-betaln(A,B))))
summary=dict(mc_points=len(rows),mc_draws_per_point=1000000,max_mc_abs_z=float(max(abs(x['z']) for x in rows)),one_per_context_exact_beta_max_error=max(checks),large_context_max_ratio_error=max(abs(x['ratio']-1) for x in curves if x['scale']=='context_power' and x['contexts']==262144),large_logn_max_ratio_error=max(abs(x['ratio']-1) for x in curves if x.get('log_n')==4096))
(R/'hierarchical_audit.json').write_text(json.dumps(summary,indent=2));print(summary)
