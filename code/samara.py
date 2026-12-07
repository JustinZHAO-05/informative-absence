"""Participant-held-out and experiment-held-out judgment/production comparisons.

Run: python samara.py /path/to/OSF_Submission1 /path/to/output
All summaries use identical held-out predictions. Counts weight the binomial
training likelihood; participant and production averages are reported separately.
"""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

src,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
j=pd.read_csv(src/'all_judgment_data.csv');q=pd.read_csv(src/'all_production_data.csv')
for a in (j,q):a['pid']=a.experiment.astype(str)+':'+a.participant_private_id.astype(str)
cohort={'judgment_records':len(j),'production_records':len(q),'archive_participants':j.pid.nunique()}
j=j[j.semantically_correct.eq(1)].copy()
j['cell']=np.select([j.verb_noun_type_training2.eq('novel'),j.verb_noun_type_training2.eq('alternating'),j.attested_unattested.eq(1)],['novel','alternating','attested'],default='unattested')
js=j.groupby(['pid','experiment','condition','cell']).response.mean().unstack('cell').reset_index()
q=q[q.verb_noun_type_training2.isin(['construction1','construction2']) & q.det_lenient_adapted.isin(['det_construction1','det_construction2']) & q.scene_test2.ne(q.verb_noun_type_training2)].copy()
q['restricted_choice']=q.attested_unattested.eq(0).astype(int)
counts=q.groupby('pid').agg(n=('restricted_choice','size'),k=('restricted_choice','sum')).reset_index()
d=js.merge(counts,on='pid',validate='one_to_one').dropna(subset=['novel','attested','unattested','alternating']).reset_index(drop=True)
cohort.update(paired_participants=len(d),valid_productions=int(d.n.sum()))
d.to_csv(out/'samara_participants.csv',index=False)
ct=pd.get_dummies(d.experiment+'_'+d.condition,dtype=float).to_numpy()
general=np.column_stack([ct,d.novel,d.attested])
x={'condition':ct,'general':general,'restricted':np.column_stack([general,d.unattested]),'alternating':np.column_stack([general,d.alternating])}
cond=d.condition.eq('preemption').astype(float).to_numpy()[:,None]
ge=np.column_stack([cond,d.attested,d.novel])
xe={'condition':cond,'general':ge,'restricted':np.column_stack([ge,d.unattested]),'alternating':np.column_stack([ge,d.alternating])}
rows=[]
def score(mats,tr,te,holdout,fold):
    for name,mat in mats.items():
        w=np.r_[d.iloc[tr].k.to_numpy(),(d.iloc[tr].n-d.iloc[tr].k).to_numpy()]
        model=LogisticRegression(C=10,max_iter=3000,fit_intercept=holdout=='experiment').fit(np.r_[mat[tr],mat[tr]],np.r_[np.ones(len(tr)),np.zeros(len(tr))],sample_weight=w)
        p=np.clip(model.predict_proba(mat[te])[:,1],1e-8,1-1e-8)
        for idx,prob in zip(te,p):
            a=d.iloc[idx];ll=a.k*np.log(prob)+(a.n-a.k)*np.log1p(-prob)
            rows.append(dict(pid=a.pid,experiment=a.experiment,condition=a.condition,n=int(a.n),k=int(a.k),holdout=holdout,fold=str(fold),model=name,p=float(prob),ll=float(ll),mean_ll=float(ll/a.n)))
labels=(d.experiment+'_'+d.condition).astype('category').cat.codes
for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=561206).split(d,labels)):score(x,tr,te,'participant',f)
for ex in sorted(d.experiment.unique()):score(xe,np.flatnonzero(d.experiment.ne(ex)),np.flatnonzero(d.experiment.eq(ex)),'experiment',ex)
r=pd.DataFrame(rows);r.to_csv(out/'samara_predictions.csv',index=False)
rng=np.random.default_rng(20261114);summary=[];byexp=[]
for holdout,g in r.groupby('holdout'):
    w=g.pivot(index='pid',columns='model',values='mean_ll');meta=g.drop_duplicates('pid').set_index('pid').loc[w.index]
    for baseline,extended in [('condition','general'),('general','restricted'),('general','alternating')]:
        delta=(w[extended]-w[baseline]).to_numpy();n=meta.n.to_numpy();ii=rng.integers(len(delta),size=(20000,len(delta)))
        for weighting,point,draw in [('participant_equal',delta.mean(),delta[ii].mean(1)),('production_weighted',np.sum(n*delta)/n.sum(),np.sum(n[ii]*delta[ii],axis=1)/n[ii].sum(1))]:
            lo,hi=np.quantile(draw,[.025,.975]);summary.append(dict(holdout=holdout,comparison=extended+'/'+baseline,weighting=weighting,participants=len(delta),productions=int(n.sum()),gain=point,lo=lo,hi=hi))
        temp=meta.assign(delta=delta)
        for ex,z in temp.groupby('experiment'):byexp.append(dict(holdout=holdout,comparison=extended+'/'+baseline,experiment=ex,participants=len(z),productions=int(z.n.sum()),participant_equal=z.delta.mean(),production_weighted=np.average(z.delta,weights=z.n)))
pd.DataFrame(summary).to_csv(out/'samara_summary.csv',index=False);pd.DataFrame(byexp).to_csv(out/'samara_by_experiment.csv',index=False)
(out/'samara_cohort.json').write_text(json.dumps(cohort,indent=2));print(cohort);print(pd.DataFrame(summary).to_string(index=False))
