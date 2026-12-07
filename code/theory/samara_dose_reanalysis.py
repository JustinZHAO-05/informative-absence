"""Reanalyze the five archived Samara experiment cohorts from public source CSV.
No new participants. This estimates descriptive post-training task outcomes, not independent
causal effects of exposure dose. Run with `--data /path/to/all_judgment_data.csv`.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='results/samara_dose_subjects.csv')
a=p.parse_args();d=pd.read_csv(a.data)
d['pid']=d.experiment.astype(str)+':'+d.participant_private_id.astype(str)
d=d[d.semantically_correct.eq(1)].copy()
d['cell']=np.where(d.verb_noun_type_training2.eq('novel'),'novel',np.where(d.verb_noun_type_training2.isin(['construction1','construction2']) & d.attested_unattested.eq(0),'restricted_unattested','other'))
d=d[d.cell.isin(['novel','restricted_unattested'])]
g=d.groupby(['experiment','condition','pid','cell']).response.mean().unstack('cell').dropna()
g['novel_minus_restricted']=g.novel-g.restricted_unattested
path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
g.reset_index().to_csv(path,index=False)
rng=np.random.default_rng(26262);res=[]
for (exp,condition),z in g.groupby(level=['experiment','condition']):
 x=z.novel_minus_restricted.to_numpy();bs=x[rng.integers(len(x),size=(8000,len(x)))].mean(1)
 res.append(dict(experiment=exp,condition=condition,n_subjects=len(x),mean_novel_minus_restricted=x.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975)))
r=pd.DataFrame(res);r.to_csv(path.parent/'samara_dose_summary.csv',index=False);print(r.to_string(index=False))
