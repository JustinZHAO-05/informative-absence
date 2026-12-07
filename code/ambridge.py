"""Five-language available-input/new-behavior comparison.
Run: python code/ambridge.py PATH_TO_BinaryModeling OUTPUT_DIRECTORY
Includes the published original softmax architecture via published_network.py.
Behavioral folds hold out whole verbs; corpus input remains available to all models.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('data/CLASS_R_Analyses/BinaryJudgmentsAndProduction/BinaryModeling')
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
features={
'form_only':['form'],
'frequency':['form','freq_sgn','total_log'],
'semantics':['form','s_EventMerge','s_Autonomy','s_Directive','s_Requires'],
'additive':['form','freq_sgn','total_log','s_EventMerge','s_Autonomy','s_Directive','s_Requires'],
'frequency_shrunk':['form','beta_sgn','total_log'],
'published_network':['form','network_logit'],
'semantics_plus_shrinkage':['form','beta_sgn','total_log','s_EventMerge','s_Autonomy','s_Directive','s_Requires']}
from published_network import fit_predictions
import json
records=[]; netinfo=[]
for lang,code in [('English','ENG'),('Hebrew','HEB'),('Hindi','HIN'),('Japanese','JAP'),('Kiche','KIC')]:
    original=pd.read_csv(root/f'{lang}_Binary_Raw.csv')
    lex=pd.read_csv(root/f'{code}_Input.csv').drop_duplicates('verb').set_index('verb')
    full_input=pd.read_csv(root/f'{code}_Input.csv')
    verbs,pp,info,err=fit_predictions(full_input,20261114+len(records))
    netinfo.append(dict(language=lang,runs=info,gradient_error=err))
    predicted=pd.DataFrame(pp,index=verbs,columns=['net_less','net_more','net_other'])
    predicted.to_csv(out/f'network_{code}.csv')
    data=original.join(lex,on='verb',rsuffix='_input').join(predicted,on='verb')
    data['form']=np.where(data.type=='IRR_LessPredictable',1,-1)
    data['y']=pd.to_numeric(data['rating.response'],errors='coerce')
    cols=['VERB_TOTAL','VERB_LESS_TRANSPARENT','VERB_MORE_TRANSPARENT','EventMerge','Autonomy','Directive','Requires']
    for c in cols:data[c]=pd.to_numeric(data[c],errors='coerce')
    d=data.dropna(subset=cols+['y']).reset_index(drop=True)
    d['network_logit']=np.log(np.clip(np.where(d.type=='IRR_LessPredictable',d.net_less,d.net_more),1e-8,1-1e-8)/np.clip(1-np.where(d.type=='IRR_LessPredictable',d.net_less,d.net_more),1e-8,1))
    d['freq_sgn']=d.form*np.log((d.VERB_LESS_TRANSPARENT+1)/(d.VERB_MORE_TRANSPARENT+1))
    d['total_log']=np.log1p(d.VERB_TOTAL)
    for c in ['EventMerge','Autonomy','Directive','Requires']:d['s_'+c]=d.form*d[c]
    y=d.y.astype(int).to_numpy()
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(d,y,d.verb)):
        freq=d.iloc[tr].drop_duplicates('verb')
        K=freq.VERB_LESS_TRANSPARENT.to_numpy();M=freq.VERB_MORE_TRANSPARENT.to_numpy()
        o=minimize(lambda loga:-np.sum(betaln(np.exp(loga[0])+K,np.exp(loga[1])+M)-betaln(*np.exp(loga))),np.log([.5,.5]),method='Nelder-Mead',options={'maxiter':1500})
        a,b=np.exp(o.x)
        x=d.copy();x['beta_sgn']=x.form*np.log((x.VERB_LESS_TRANSPARENT+a)/(x.VERB_MORE_TRANSPARENT+b))
        for name,cols in features.items():
            X=x[cols].to_numpy(dtype=float)
            scale=StandardScaler().fit(X[tr]);m=LogisticRegression(C=1.0,max_iter=2500,solver='lbfgs').fit(scale.transform(X[tr]),y[tr])
            p=np.clip(m.predict_proba(scale.transform(X[te]))[:,1],1e-8,1-1e-8)
            ll=y[te]*np.log(p)+(1-y[te])*np.log1p(-p)
            records.extend((lang,str(x.iloc[idx].verb),name,float(logp)) for idx,logp in zip(te,ll))
    print(lang,'trials',len(d),'unique verbs',d.verb.nunique())
r=pd.DataFrame(records,columns=['language','verb','model','log_likelihood'])
r.to_csv(out/'ambridge_recomputed_heldout_scores.csv',index=False)
by_verb = r.groupby(['language', 'model', 'verb']).log_likelihood.mean()
comparison = by_verb.groupby(['language', 'model']).agg(
    verbs='size', verb_equal_mean_log_score='mean'
)
comparison.to_csv(out/'ambridge_verb_equal_scores.csv')
(out/'network_optimization.json').write_text(json.dumps(netinfo,indent=2))
rng=np.random.default_rng(56789);res=[]
for language,g in r.groupby('language'):
    v=g.groupby(['verb','model']).log_likelihood.mean().unstack()
    counts=g[g.model=='additive'].groupby('verb').size().reindex(v.index).to_numpy()
    for ext,base in [('semantics_plus_shrinkage','additive'),('published_network','additive'),('semantics_plus_shrinkage','published_network')]:
        delta=(v[ext]-v[base]).to_numpy();ii=rng.integers(len(delta),size=(20000,len(delta)))
        for weighting,mean,draws in [('verb_equal',delta.mean(),delta[ii].mean(1)),('trial_weighted',np.average(delta,weights=counts),(delta[ii]*counts[ii]).sum(1)/counts[ii].sum(1))]:
            lo,hi=np.quantile(draws,[.025,.975]);res.append(dict(language=language,comparison=ext+'/'+base,weighting=weighting,verbs=len(v),trials=int(counts.sum()),mean_gain=mean,lo=lo,hi=hi))
pd.DataFrame(res).to_csv(out/'ambridge_summary.csv',index=False)
print(pd.DataFrame(res).to_string(index=False))
