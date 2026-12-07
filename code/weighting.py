"""Matched source-weight intervals and exact archive-cohort sensitivity."""
from pathlib import Path
import sys,json,itertools
import numpy as np,pandas as pd
out=Path(sys.argv[1]);rng=np.random.default_rng(20261114);rows=[]
x=pd.read_csv(out/'corpus/cross_corpus_predictions.csv')
for role,g in x.groupby('role'):
    z=g.groupby('corpus').agg(n=('n','sum'),gain=('gain','sum'));n=z.n.to_numpy();v=z.gain.to_numpy();ii=rng.integers(len(z),size=(20000,len(z)))
    for w,point,draw in [('corpus_equal',np.mean(v/n),np.mean((v/n)[ii],1)),('token_weighted',v.sum()/n.sum(),v[ii].sum(1)/n[ii].sum(1))]:
        lo,hi=np.quantile(draw,[.025,.975]);rows.append(dict(role=role,weighting=w,gain=point,lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(out/'corpus/cross_corpus_weighting.csv',index=False)
s=pd.read_csv(out/'round6/judgment_subjects.csv');s=s[s.experiment=='exp1'].reset_index(drop=True);effects=[]
for i,j in itertools.combinations(range(len(s)),2):
    t=s.drop([i,j]);effects.append(t[t.condition=='preemption'].restriction.mean()-t[t.condition=='entrenchment'].restriction.mean())
(out/'samara_e1_sensitivity.json').write_text(json.dumps(dict(archived_n=82,archived_entrenchment=43,archived_preemption=39,published_total=80,possible_two_record_omissions=len(effects),restriction_contrast_min=min(effects),restriction_contrast_max=max(effects),sample_rule='All archived identifiers with the stated trial filters.'),indent=2))
print(pd.DataFrame(rows).to_string(index=False))
