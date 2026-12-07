"""Independent fixed-parameter verification of the finite opportunity experiment.
Executed study conditions use A=1, B=4, kappa=4, mean opportunity=.2.
Run: python extension_code/finite_sample_recovery.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import beta
from numpy.polynomial.legendre import leggauss

OUT=Path("results/extension")
OUT.mkdir(parents=True,exist_ok=True)
A,B,KAP=1.,4.,4.
MU=A/(A+B)
U,W=leggauss(128)
U=(U+1)/2
W=W/2
rows=[]
for c in [1,2,4,8,16]:
    for n in [1,2,4,8,16,32]:
        p_fixed=(1-MU)**(c*n)
        p_persist=np.exp(c*(betaln(KAP*MU,KAP*(1-MU)+n)-betaln(KAP*MU,KAP*(1-MU))))
        loglocal=betaln(KAP*U,KAP*(1-U)+n)-betaln(KAP*U,KAP*(1-U))
        p_shared=np.dot(W*beta.pdf(U,A,B),np.exp(c*loglocal))
        rows.append((c,n,c*n,p_fixed,p_persist,p_shared))
df=pd.DataFrame(rows,columns=["C","n","N","fixed","persistent","shared"])
df.to_csv(OUT/"finite_full_grid.csv",index=False)

D=df[(df.C>=2)&(df.N<=64)]
P=np.array([D.fixed,D.persistent,D.shared])
rng=np.random.default_rng(20261114)
rows=[]
for true in range(3):
    for percell in [2,5,10,25,50]:
        Y=rng.random((3000,len(D),percell))<P[true][None,:,None]
        scores=np.empty((3000,3))
        for k in range(3):
            q=np.clip(P[k],1e-15,1-1e-15)
            scores[:,k]=(Y*np.log(q)[None,:,None]+(~Y)*np.log1p(-q)[None,:,None]).sum((1,2))
        rows.append((["fixed","persistent","shared"][true],percell*len(D),float(np.mean(np.argmax(scores,axis=1)==true))))
pd.DataFrame(rows,columns=["truth","total_items","oracle_accuracy"]).to_csv(OUT/"finite_recomputed_recovery.csv",index=False)
print(df[df.N==16].to_string(index=False))
