"""Effective-rate and meaning-opportunity calibration under explicit observation models."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.special import betaln,comb
from scipy.integrate import quad
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
def m(n,v,k=4):
    if not n:return 1.
    return np.prod(1-k*v/(k+np.arange(n)))
def local(n,v,r):
    return sum(comb(n,j)*(1-r)**(n-j)*r**j*m(j,v) for j in range(n+1))
rows=[]
for r in [1.,.6]:
    for k in range(13):
        A,B=1+k,16-k
        L=quad(lambda v: np.exp((A-1)*np.log(v)+(B-1)*np.log1p(-v)-betaln(A,B))*local(4,v,r)**4,0,1,epsabs=1e-12)[0]
        rows.append(dict(selection=r,positive_probes=k,probes=12,L=L,posterior=.8*L/(.2+.8*L),boundary_exponent=A))
d=pd.DataFrame(rows);d.to_csv(out/'calibration_observation_models.csv',index=False)
assert all((g.posterior.diff().dropna()<0).all() for _,g in d.groupby('selection'))
print(d[d.positive_probes.isin([0,3,6])].to_string(index=False))
