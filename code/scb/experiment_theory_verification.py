"""Numerically check analytic contrast K(1-eps)^2 in the infinite-exposure limit."""
import pandas as pd,numpy as np,json
from experiment_context_bridge import generate_events,estimate,K,ND
rows=[]
for eps in [0,.2,.4,.6,.8,1.0]:
 for seed in range(6):
  e,(zd,zn,zv,novel)=generate_events(seed,8000,eps)
  q=estimate(e)
  s=q['bridge'];same=np.array([s[d,(zn==zd[d])&novel].mean() for d in range(ND)])
  cross=np.array([s[d,(zn!=zd[d])&novel].mean() for d in range(ND)])
  rows.append(dict(eps=eps,seed=seed,observed_gap=float(np.mean(same-cross)),analytic_gap=K*(1-eps)**2))
p=str(__import__('pathlib').Path(__file__).resolve().parent / 'theory_verification.csv');pd.DataFrame(rows).to_csv(p,index=False)
print(pd.DataFrame(rows).groupby('eps')[['observed_gap','analytic_gap']].agg(['mean','std']).round(4).to_string())
