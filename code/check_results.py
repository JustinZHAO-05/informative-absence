"""Check scientific summaries against their saved observation-level predictions."""
from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.special import betaln,expit,logit,comb
from scipy.integrate import quad
R=Path(__file__).resolve().parents[1];D=R/'results';checks={}
p=pd.read_csv(D/'samara_predictions.csv');s=pd.read_csv(D/'samara_summary.csv')
errs=[]
for h,g in p.groupby('holdout'):
    w=g.pivot(index='pid',columns='model',values='mean_ll');n=g.drop_duplicates('pid').set_index('pid').loc[w.index].n
    for base,ext in [('condition','general'),('general','restricted'),('general','alternating')]:
        delta=w[ext]-w[base]
        for weighting,point in [('participant_equal',delta.mean()),('production_weighted',np.average(delta,weights=n))]:
            recorded=s[(s.holdout==h)&(s.comparison==ext+'/'+base)&(s.weighting==weighting)].gain.iloc[0];errs.append(abs(point-recorded))
assert max(errs)<1e-12;checks['max_summary_prediction_difference']=max(errs)
assert p.pid.nunique()==399 and p.drop_duplicates('pid').n.sum()==3162
checks['linked_participants']=399;checks['valid_productions']=3162
a=pd.read_csv(D/'ambridge_summary.csv');assert set(a.language)=={'English','Hebrew','Hindi','Japanese','Kiche'}
assert len(a)==30 and a.trials.drop_duplicates().sum()==13169
net=json.loads((D/'network_optimization.json').read_text());assert all(len(g['runs'])==48 for g in net)
checks['network_runs']=sum(len(g['runs']) for g in net);checks['max_network_gradient_check_error']=max(g['gradient_error'] for g in net)
assert checks['max_network_gradient_check_error']<1e-5
c=pd.read_csv(D/'calibration_observation_models.csv');assert all((g.posterior.diff().dropna()<0).all() for _,g in c.groupby('selection'))
def finite(n,v,r):
    return sum(comb(n,j)*(1-r)**(n-j)*r**j*(np.prod(1-4*v/(4+np.arange(j))) if j else 1) for j in range(n+1))
errors=[]
for v in [.2,.5,.8]:
    A,B=4*v,4*(1-v)
    for n in [1,4,16]:
        direct=quad(lambda q:(1-.6*q)**n,0,1,weight='alg',wvar=(A-1,B-1),epsabs=1e-12)[0]/np.exp(betaln(A,B))
        errors.append(abs(direct-finite(n,v,.6)))
assert max(errors)<1e-11;checks['semantic_likelihood_independent_checks']=len(errors);checks['semantic_likelihood_max_difference']=max(errors)
threshold=(logit(.9)-logit(.6))/(np.log(.96)-np.log(.7));assert int(np.floor(threshold)+1)==6
checks['reversal_threshold']=float(threshold)
f=pd.read_csv(D/'corpus/repaired_families.csv');f=f[f.design=='LOFO'];assert (f.gain>0).all() and len(f)==22
z=pd.read_csv(D/'corpus/cross_corpus_groups.csv');assert (z.gain>0).all() and len(z)==12
checks['positive_family_folds']=22;checks['positive_corpus_folds']=12
checks['all_checks_passed']=True
(D/'recomputed_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
