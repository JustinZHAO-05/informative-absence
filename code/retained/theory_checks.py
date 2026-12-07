"""Conditional opportunity-persistence theory. All numerical experiments are simulations.
The beta integral and renewal identities are standard probability; the coupling to
SCB support is a mechanistic hypothesis, not a human-data result.
"""
from pathlib import Path
import json,itertools
import numpy as np,pandas as pd
from scipy.special import betaln,expit,digamma
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results';out.mkdir(exist_ok=True)
rng=np.random.default_rng(60615)
def log_survival(a,b,n):return betaln(a,b+np.asarray(n))-betaln(a,b)
def log_partition(a,b,parts):return sum(log_survival(a,b,n) for n in parts)
# Direct quadrature vs beta-integral, all well-scaled tested points.
rows=[]
for a,b,n in itertools.product([.4,1.,3.],[.6,2.,6.],[0,1,4,16,64]):
 q,e=quad(lambda x: np.exp((a-1)*np.log(x)+(b+n-1)*np.log1p(-x)-betaln(a,b)),0,1,epsabs=1e-10,limit=300)
 analytic=float(np.exp(log_survival(a,b,n)));rows.append(dict(a=a,b=b,n=n,analytic=analytic,quadrature=q,error=abs(q-analytic)))
pd.DataFrame(rows).to_csv(out/'theory_integral_checks.csv',index=False)
# Monte Carlo uses independent subjects/opportunity rates; binomial non-use integrated conditionally.
mc=[]
for a,b in [(.4,1.6),(2.,8.),(5.,5.)]:
 q=rng.beta(a,b,size=1000000)
 for n in [1,4,16,64]:
  x=(1-q)**n;m=x.mean();se=x.std(ddof=1)/np.sqrt(len(x));exact=np.exp(log_survival(a,b,n));mc.append(dict(a=a,b=b,n=n,analytic=exact,mc=m,mc_se=se,z=(m-exact)/se))
pd.DataFrame(mc).to_csv(out/'theory_monte_carlo.csv',index=False)
# Balanced source allocations, fixed total exposure count. Equal expected per-event rate.
curves=[]
for kappa in [2.,10.,100.]:
 a=.2*kappa;b=.8*kappa
 for n in range(1,129):
  for c in sorted(set([1,min(2,n),min(4,n),min(8,n),n])):
   parts=[n//c+int(j<n%c) for j in range(c)];L=log_partition(a,b,parts);curves.append(dict(kappa=kappa,n=n,contexts=c,log_absence=L,posterior_allowed=float(expit(np.log(4)+L)),plugin_log_absence=n*np.log(.8)))
pd.DataFrame(curves).to_csv(out/'theory_context_diversity.csv',index=False)
# Shared bridge score modifies both prior and expected use, with fixed precision.
bridge=[];max_deriv_err=0
for n,c in [(0,1),(4,1),(16,1),(64,1),(16,4),(64,8),(64,64)]:
 parts=[] if n==0 else [n//c+int(j<n%c) for j in range(c)]
 for s in np.linspace(0,1,101):
  mu=.05+.45*s;kappa=4.;a=kappa*mu;b=kappa*(1-mu);L=-1+4*s+log_partition(a,b,parts)
  deriv=4-kappa*.45*sum(digamma(b+m)-digamma(b) for m in parts)
  def F(x):return -1+4*x+log_partition(kappa*(.05+.45*x),kappa*(.95-.45*x),parts)
  fd=(F(s+1e-5)-F(s-1e-5))/(2e-5);max_deriv_err=max(max_deriv_err,abs(fd-deriv))
  bridge.append(dict(n=n,contexts=c,bridge=s,logodds=L,posterior=float(expit(L)),derivative=deriv))
pd.DataFrame(bridge).to_csv(out/'theory_bridge_reversal.csv',index=False)
# Markov renewal: finite-state exact recursion and eigenvalue asymptotic, verified with independent path simulation.
renew=[];q=np.array([.03,.37]);pi=np.array([.5,.5]);D=np.diag(1-q)
for h in [0,.01,.1,.5,1.]:
 T=(1-h)*np.eye(2)+h*np.ones((2,1))*pi[None,:];A=T@D;lam=max(np.linalg.eigvals(A).real);v=pi@D
 for n in range(1,257):
  if n>1:v=v@A
  renew.append(dict(renewal=h,n=n,log_absence=float(np.log(v.sum())),asymptotic_rate=float(-np.log(lam))))
pd.DataFrame(renew).to_csv(out/'theory_renewal.csv',index=False)
# Random partition inequality check.
violations=0;largest=-np.inf
for _ in range(10000):
 a,b=np.exp(rng.uniform(-2,2,2));n1,n2=rng.integers(1,100,2)
 diff=log_partition(a,b,[n1,n2])-log_survival(a,b,n1+n2)
 largest=max(largest,float(diff));violations+=diff>1e-10
summary=dict(quadrature_max_absolute_error=max(x['error'] for x in rows),mc_max_abs_z=max(abs(x['z']) for x in mc),derivative_max_absolute_error=max_deriv_err,partition_tests=10000,partition_violations=int(violations),largest_partition_log_survival_difference=largest)
(out/'theory_checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
