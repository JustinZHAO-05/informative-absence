"""Renewal-survival analysis; conditional mathematical result.
The selection-reset operator is equivalent to Kingman's house-of-cards model
(Kingman 1978; Dereich & Moerters 2013). No claim of mathematical priority.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import betaln,hyp2f1,roots_jacobi
from scipy.optimize import brentq
R=Path(__file__).resolve().parents[1]/'results';R.mkdir(exist_ok=True)
def rate(a,b,h):
 if h==0:return 1.,'persistent'
 if h==1:return b/(a+b),'independent'
 hc=0 if a<=1 else (a-1)/(a+b-1)
 if h<=hc+1e-13:return 1-h,'edge' if h<hc-1e-13 else 'critical'
 f=lambda t:h*hyp2f1(1,b,a+b,t)-1
 t=brentq(f,0,1-1e-15,xtol=1e-14);return (1-h)/t,'pole'
def recurrence(a,b,h,N):
 r,regime=rate(a,b,h);ns=np.arange(N+1);m=np.exp(betaln(a,b+ns)-betaln(a,b))
 if h==0:return np.log(m),r,regime
 if h==1:return ns*np.log(r),r,regime
 c=1-h;A=m*(c/r)**ns/c;K=h*A;v=np.ones(N+1)
 for n in range(1,N+1):v[n]=A[n]+np.dot(K[1:n],v[n-1:0:-1])
 return ns*np.log(r)+np.log(v),r,regime
def filter_quad(a,b,h,N,Q=256):
 x,w=roots_jacobi(Q,b-1,a-1);theta=(x+1)/2;w=w/w.sum();p=w.copy();out=[0.]
 for _ in range(N):
  po=p*(1-theta);z=po.sum();out.append(out[-1]+np.log(z));p=(1-h)*po/z+h*w
 return np.array(out)
rows=[];audit=[];curves=[]
for a,b in [(.5,2.),(1.5,3.),(3.,6.)]:
 hc=0 if a<=1 else (a-1)/(a+b-1)
 hs=sorted(set([0.,.01,.05,.2,.5,1.] if hc==0 else [0.,hc/2,hc,hc*1.5,.5,1.]))
 for h in hs:
  logs,r,reg=recurrence(a,b,h,4000);quad=filter_quad(a,b,h,256)
  audit.append(dict(a=a,b=b,h=h,max_log_error=float(np.max(np.abs(logs[:257]-quad)))))
  n=np.arange(1,len(logs));correct=logs[1:]-n*np.log(r)
  slope=np.polyfit(np.log(n[-1000:]),correct[-1000:],1)[0]
  rows.append(dict(a=a,b=b,h=h,h_critical=hc,regime=reg,r=r,asymptotic_rate=-np.log(r),last_increment_rate=-(logs[-1]-logs[-2]),power_slope=float(slope)))
  for i in sorted(set([0,1,2,4,8,16,32,64,128,256,512,1000,2000,4000]+list(range(10,4010,10)))):
   curves.append(dict(a=a,b=b,h=h,n=i,log_survival=float(logs[i]),log_spectral_residual=float(logs[i]-i*np.log(r)),regime=reg))
pd.DataFrame(rows).to_csv(R/'renewal_threshold_summary.csv',index=False);pd.DataFrame(audit).to_csv(R/'renewal_threshold_checks.csv',index=False);pd.DataFrame(curves).to_csv(R/'renewal_threshold_curves.csv',index=False)
# Independent Monte Carlo of the exact latent reset process, Rao-Blackwellized over emissions.
rng=np.random.default_rng(60619);mc=[]
for a,b,h in [(1.5,3,.01),(1.5,3,.2),(3,6,.5),(.5,2,.05)]:
 M=300000;q=rng.beta(a,b,M);w=np.ones(M);logs,_,_=recurrence(a,b,h,32)
 for n in range(1,33):
  w*=1-q
  if n in [1,4,8,16,32]:
   mean=w.mean();se=w.std(ddof=1)/np.sqrt(M);ex=np.exp(logs[n]);mc.append(dict(a=a,b=b,h=h,n=n,exact=ex,mc=mean,se=se,z=(mean-ex)/se))
  reset=rng.random(M)<h;q[reset]=rng.beta(a,b,reset.sum())
pd.DataFrame(mc).to_csv(R/'renewal_monte_carlo.csv',index=False)
result=dict(max_quadrature_log_error=max(x['max_log_error'] for x in audit),max_mc_abs_z=max(abs(x['z']) for x in mc),regimes=len(rows),max_n=4000)
(R/'renewal_threshold_audit.json').write_text(json.dumps(result,indent=2));print(result);print(pd.DataFrame(rows).round(6).to_string(index=False))
