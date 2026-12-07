from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.stats import pearsonr,spearmanr
rng=np.random.default_rng(60613)
p=Path('data/samara/OSF_Submission1')
j=pd.read_csv(p/'all_judgment_data.csv');j['pid']=j.experiment.astype(str)+':'+j.participant_private_id.astype(str)
j['cell']=np.select([j.old_new.eq('new'),j.verb_noun_type_training2.eq('alternating'),j.attested_unattested.eq(1)],['novel','alternating','attested'],'unattested')
j['y']=pd.to_numeric(j.response)-1
j=j[j.semantically_correct.eq(1)].copy()
j.to_csv('results/judgment_clean_trials.csv',index=False)
s=j.groupby(['experiment','condition','pid','cell']).response.mean().unstack('cell').reset_index()
for c in ['novel','alternating','unattested']:s[c+'_anchor']=s[c]-s.attested
s['restriction']=s.novel-s.unattested
s.to_csv('results/judgment_subjects.csv',index=False)
rows=[]
for exp,g in s.groupby('experiment'):
 for c in ['attested','alternating','novel','unattested','novel_anchor','alternating_anchor','unattested_anchor','restriction']:
  a=g[g.condition.eq('entrenchment')][c].to_numpy();b=g[g.condition.eq('preemption')][c].to_numpy()
  aa=a[rng.integers(len(a),size=(10000,len(a)))].mean(1);bb=b[rng.integers(len(b),size=(10000,len(b)))].mean(1);ci=np.quantile(bb-aa,[.025,.975]);
  rows.append(dict(experiment=exp,contrast=c,n_ent=len(a),n_pre=len(b),ent=a.mean(),pre=b.mean(),effect=b.mean()-a.mean(),lo=ci[0],hi=ci[1]))
d=pd.DataFrame(rows);d.to_csv('results/human_fingerprints.csv',index=False)
meta=[]
for c in d.contrast.unique():
 es=[]
 for exp,g in s.groupby('experiment'):
  a=g[g.condition.eq('entrenchment')][c].to_numpy();b=g[g.condition.eq('preemption')][c].to_numpy();es.append(b[rng.integers(len(b),size=(20000,len(b)))].mean(1)-a[rng.integers(len(a),size=(20000,len(a)))].mean(1))
 arr=np.mean(es,axis=0);v=d[d.contrast.eq(c)].effect.to_numpy();ci=np.quantile(arr,[.025,.975]);meta.append(dict(contrast=c,effect=v.mean(),lo=ci[0],hi=ci[1],leave_one_study_min=min((sum(v)-x)/4 for x in v),leave_one_study_max=max((sum(v)-x)/4 for x in v)))
pd.DataFrame(meta).to_csv('results/human_meta.csv',index=False)
print('MEAN FINGERPRINTS\n'+pd.DataFrame(meta).round(5).to_csv(index=False))
print('E5\n'+d[d.experiment.eq('exp5')].round(4).to_csv(index=False))
