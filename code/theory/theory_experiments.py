"""Exact hierarchical opportunity evidence, structural reversal, and calibration.

Usage: python code/theory_experiments.py
Model equations are based on clearly specified Beta mixtures; simulation only.
"""
from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.special import betaln, logsumexp, expit, logit
from scipy.integrate import quad
from scipy.stats import beta
from numpy.polynomial.legendre import leggauss
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
RES.mkdir(exist_ok=True)

def logm(n,mu,kappa=4.):
    # exact conditional absence log probability in one local context
    if n==0:return np.zeros_like(mu,dtype=float)
    return betaln(kappa*mu,kappa*(1-mu)+n)-betaln(kappa*mu,kappa*(1-mu))

def hierarchical_L(C,n,A=1.,B=4.,kappa=4.,nodes=180):
    z,w=leggauss(nodes);z=(z+1)/2;w=w/2
    mu=np.clip(z,1e-14,1-1e-14)
    lp=(A-1)*np.log(mu)+(B-1)*np.log1p(-mu)-betaln(A,B)
    return float(np.sum(w*np.exp(lp+C*logm(n,mu,kappa))))

def persistent_L(N,alpha,beta0):
    return float(np.exp(betaln(alpha,beta0+N)-betaln(alpha,beta0)))

# Independence and nesting + conditional comparisons at fixed total exposure N=16
rows=[]
for C,n in [(1,16),(2,8),(4,4),(8,2),(16,1)]:
    fixed=.8**(C*n)
    persist=float(np.exp(C*(betaln(.8,3.2+n)-betaln(.8,3.2))))
    shared=hierarchical_L(C,n,A=1.,B=4.,kappa=4.)
    rows.append(dict(contexts=C,obs_per_context=n,obs_total=C*n,fixed=fixed,local_persistent=persist,shared_uncertain=shared))
df=pd.DataFrame(rows);df.to_csv(RES/'diversity_likelihoods.csv',index=False)

# Shared-unknown evidence calibration from external categorical opportunity probes,
# in which Bernoulli(mean) outcomes update Beta(A,B) to Beta(A+k,B+M-k).
rows=[]
for M in [0,4,12,32]:
    for k in ([0] if M==0 else sorted(set([0,max(1,M//4),M//2,3*M//4,M]))):
        A=1+k;B=4+M-k;C=4;n=4
        L=hierarchical_L(C,n,A,B,4)
        pi=.80
        post=pi*L/(1-pi+pi*L)
        rows.append(dict(probes=M,positive_probes=k,posterior_mean=A/(A+B),C=C,n=n,L=L,evidence=-np.log(L),posterior_permission=post))
pd.DataFrame(rows).to_csv(RES/'calibration.csv',index=False)

# Reversal thresholds with independent expected-use propensities; exact formula and numerical check.
pr_hi,pr_lo=.9,.6
p_hi,p_lo=.3,.04
ell_gap=logit(pr_hi)-logit(pr_lo)
gap=np.log1p(-p_lo)-np.log1p(-p_hi)
cross=ell_gap/gap
assert cross>0
rows=[]
for n in range(0,31):
    odds_hi=expit(logit(pr_hi)+n*np.log1p(-p_hi))
    odds_lo=expit(logit(pr_lo)+n*np.log1p(-p_lo))
    rows.append(dict(n=n,prior_hi=pr_hi,prior_lo=pr_lo,theta_hi=p_hi,theta_lo=p_lo,posterior_hi=odds_hi,posterior_lo=odds_lo,reversed=bool(odds_hi<odds_lo)))
pd.DataFrame(rows).to_csv(RES/'reversal_independent.csv',index=False)

# Hierarchical reversal under matched opportunity means with different uncertainty priors:
# high structural cue predicts higher opportunity mean and lower low-mean mass,
# so enough diverse contexts can reverse high initial permission.
rows=[]
models=[('High',.9,4.,8.),('Low',.6,1.,11.5)]
for C in [1,2,4,8,16,32]:
    for n in [1,2,4,8,16,32,64]:
        a=[]
        for label,pi,A,B in models:
            L=hierarchical_L(C,n,A,B,4)
            a.append(float(expit(logit(pi)+np.log(L))))
        rows.append(dict(C=C,n=n,exposures=C*n,post_high=a[0],post_low=a[1],reversed=a[0]<a[1]))
pd.DataFrame(rows).to_csv(RES/'reversal_hierarchical.csv',index=False)

# Numerically compare integrals (independent numerical method for 18 representative points)
checks=[]
for C in [1,4,16]:
    for n in [1,4,16]:
        for A,B in [(1,4),(4,8)]:
            val=hierarchical_L(C,n,A,B)
            z=quad(lambda t: np.exp((A-1)*np.log(t)+(B-1)*np.log1p(-t)-betaln(A,B)+C*logm(n,t,4)),1e-12,1-1e-12,epsabs=2e-12,epsrel=2e-12,limit=400)[0]
            checks.append(dict(C=C,n=n,A=A,B=B,gauss=val,quad=z,abs_error=abs(val-z)))
pd.DataFrame(checks).to_csv(RES/'quadrature_check.csv',index=False)
assert max(q['abs_error'] for q in checks)<2e-8

# fixed-C, fixed-total split inequality random numerical stress checks
rng=np.random.default_rng(20261114)
violations=0
for i in range(140):
    A,B,K=10**rng.uniform(-.5,1),10**rng.uniform(-.5,1),10**rng.uniform(-.5,1)
    N=int(rng.integers(2,33));split=int(rng.integers(1,N))
    orig=hierarchical_L(1,N,A,B,K)
    # conditional: two newly independent local θ's share unknown mean µ
    z,w=leggauss(128);mu=np.clip((z+1)/2,1e-14,1-1e-14)
    lp=(A-1)*np.log(mu)+(B-1)*np.log1p(-mu)-betaln(A,B)
    new=float(np.sum(w/2*np.exp(lp+logm(split,mu,K)+logm(N-split,mu,K))))
    if new>orig+2e-8:violations+=1
assert violations==0
record={"independent_crossing_theoretical":cross,"first_integer_reversal":next(x['n'] for x in rows if False) if False else int(np.floor(cross)+1),"diversity_monotonic_violations":violations,"independent_quad_checks":len(checks),"max_quadrature_absolute_error":max(q['abs_error'] for q in checks)}
(RES/'theory_audit.json').write_text(json.dumps(record,indent=2))
print('DIVERSITY\n',df.to_string(index=False));print('CALIBRATION examples:\n',pd.DataFrame(pd.read_csv(RES/'calibration.csv')).query('probes in [0,12]').to_string(index=False));print('THRESHOLD',cross);print('REVERSAL\n',pd.read_csv(RES/'reversal_hierarchical.csv').query('C==4 or C==16').to_string(index=False));print('AUDIT',record)
