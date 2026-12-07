"""Finite-product check of the joint C*d_n asymptotic, an explicit R6 extension."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.integrate import quad
from scipy.special import betaln,gammaln,digamma
R=Path(__file__).resolve().parents[1]/'results';rows=[]
for A,B,k in [(1.,4.,4.),(2.,8.,4.),(4.,16.,8.)]:
 for n in [1,4,16,128,2048]:
  c=k/(k+np.arange(n));dn=float(c.sum())
  for C in [1,4,64,4096,65536]:
   scale=C*dn
   def f(t):
    mu=t/scale
    if mu>=1 or t<=0:return 0.
    return np.exp((A-1)*np.log(t)+(B-1)*np.log1p(-mu)+C*np.log1p(-mu*c).sum())
   integ=quad(f,0,min(scale,100.),epsabs=1e-11,epsrel=1e-10,limit=300)[0]
   ratio=integ/np.exp(gammaln(A))
   rows.append(dict(A=A,B=B,kappa=k,n=n,C=C,d_n=dn,effective_scale=scale,ratio_to_joint_asymptotic=ratio))
d=pd.DataFrame(rows);d.to_csv(R/'joint_hierarchical_law.csv',index=False)
o={'conditions':len(rows),'exact_evaluation':'finite product inside scaled quadrature; transformed tail beyond 100 omitted','max_ratio_error_C65536':float(abs(d.loc[d.C==65536,'ratio_to_joint_asymptotic']-1).max()),'max_digamma_identity_error':max(abs(r['d_n']-r['kappa']*(digamma(r['kappa']+r['n'])-digamma(r['kappa']))) for r in rows)}
(R/'joint_hierarchical_audit.json').write_text(json.dumps(o,indent=2));print(o)
