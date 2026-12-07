"""Independent recomputation from Round 1 archived, *real human* Ordin recognition choices.
Exploratory reanalysis of existing data, not independent confirmation of Round 3 mechanism.
"""
import numpy as np,pandas as pd, json, os
from scipy.stats import ttest_1samp
PATH=str(__import__('pathlib').Path(__file__).resolve().parent)+'/'
b=pd.read_csv(PATH+'ordin_recognition_pairs.csv')
assert b.subject.nunique()==28 and len(b)==2016
b['correct']=( (b.first_category=='W') & (b.second_category!='W') & (b.choose_first==1) ) | ( (b.second_category=='W') & (b.first_category!='W') & (b.choose_first==0) ) | ( (b.first_category=='Ph') & (b.second_category=='NW') & (b.choose_first==1)) | ( (b.second_category=='Ph') & (b.first_category=='NW') & (b.choose_first==0))
b['contrast']=np.where((b.first_category=='W')|(b.second_category=='W'),np.where((b.first_category=='Ph')|(b.second_category=='Ph'),'W_Ph','W_NW'),'Ph_NW')
assert np.all(b['contrast'].isin(['W_Ph','W_NW','Ph_NW']))
subs=b.groupby(['subject','contrast']).correct.mean().unstack()
assert subs.shape==(28,3)
subs['W_Ph_late_minus_early']=(b[b.contrast=='W_Ph'].groupby('subject').apply(lambda g: g.sort_values('progress').correct.iloc[12:].mean()-g.sort_values('progress').correct.iloc[:12].mean(),include_groups=False))
subs.to_csv(PATH+'ordin_subject_reanalysis.csv')
rng=np.random.default_rng(724120);out={};bootn=20000
for c in ['W_Ph','W_NW','Ph_NW','W_Ph_late_minus_early']:
 x=subs[c].to_numpy();boot=np.mean(rng.choice(x,(bootn,len(x))),axis=1)
 out[c]=dict(n_subjects=len(x),n_pairs_per_subject=24 if c!='W_Ph_late_minus_early' else 12,mean=float(x.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),ttest_p=float(ttest_1samp(x, .0 if 'late' in c else .5).pvalue))
x=(subs['W_NW']-subs['Ph_NW']).to_numpy();boot=np.mean(rng.choice(x,(bootn,len(x))),axis=1)
out['W_NW_minus_Ph_NW']=dict(n_subjects=28,mean=float(x.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),ttest_p=float(ttest_1samp(x,0).pvalue))
with open(PATH+'ordin_reanalysis_summary.json','w') as f:json.dump(out,f,indent=2)
print(json.dumps(out,indent=2))
