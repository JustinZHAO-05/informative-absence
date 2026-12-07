"""Cross-word context transfer for article-use propensities.
Exploratory extension frozen in this script before execution. Gold POS selects
noun vocabulary; model features are right-context tokens, not syntactic tags.
Every test word's article labels are excluded from its fold's fitting/tuning.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,numpy as np,pandas as pd
from scipy.special import betaln
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
rng=np.random.default_rng(60623)
# Use parser only; do not re-execute the earlier analysis.
s=Path('code/corpus_opportunities.py').read_text();ns={};exec(s[s.index('def parse('):s.index('counts=Counter()')],ns);parse=ns['parse']
roles={'Mother','Father','Investigator','Grandmother','Caretaker','Relative'}
c=pd.read_csv('results/word_family_counts.csv');train=c[(c.split!='test')&(c.role=='adult')].groupby('word')[['yes','n']].sum();train=train[train.n>=8].sort_index();words=list(train.index);wi={w:i for i,w in enumerate(words)}
feat=defaultdict(Counter);fc=Counter()
for split in ['train','dev']:
 for m,t in parse('data/childes_'+split+'.conllu'):
  if m.get('gold_annotation')!='True' or m.get('speaker_role') not in roles:continue
  for i,x in enumerate(t):
   w=(x[2] if x[2]!='_' else x[1]).lower()
   if x[3]!='NOUN' or w not in wi:continue
   for lag in [1,2]:
    v=t[i+lag][1].lower() if i+lag<len(t) else '<END>'
    key=str(lag)+':'+v;feat[w][key]+=1;fc[key]+=1
keys=sorted(k for k,v in fc.items() if v>=5);ki={k:i for i,k in enumerate(keys)};ii=[];jj=[];vv=[]
for w,co in feat.items():
 for k,v in co.items():
  if k in ki:ii.append(wi[w]);jj.append(ki[k]);vv.append(v/train.loc[w,'n']/np.sqrt(fc[k]))
X=normalize(csr_matrix((vv,(ii,jj)),shape=(len(words),len(keys))));K=(X@X.T).toarray();N=train.n.to_numpy();Y=train.yes.to_numpy();target=(Y+1)/(N+2)
order=rng.permutation(len(words));fold=np.empty(len(words),int);fold[order]=np.arange(len(words))%5
params=[(p,s) for p in [1,2,4] for s in [0.,.25,.5]]
def predict(S,A,B,p,shrink):
 base=Y[B].sum()/N[B].sum();W=np.maximum(S[np.ix_(A,B)],0)**p;den=W.sum(1);mu=np.divide(W@target[B],den,out=np.full(len(A),base),where=den>1e-14);return np.clip((1-shrink)*mu+shrink*base,1e-6,1-1e-6),base

def fit_predict(S):
 pred=np.zeros(len(words));basevec=np.zeros(len(words));chosen=[]
 for f in range(5):
  test=np.flatnonzero(fold==f);fit=np.flatnonzero(fold!=f);scores=[]
  for p,sh in params:
   loss=0.
   for g in [x for x in range(5) if x!=f]:
    A=np.flatnonzero(fold==g);B=np.flatnonzero((fold!=f)&(fold!=g));mu,_=predict(S,A,B,p,sh);loss-=np.sum(Y[A]*np.log(mu)+(N[A]-Y[A])*np.log1p(-mu))
   scores.append(loss)
  q=int(np.argmin(scores));p,sh=params[q];mu,base=predict(S,test,fit,p,sh);pred[test]=mu;basevec[test]=base;chosen.append(dict(fold=f,power=p,shrink=sh,inner_loss=scores[q],train_words=len(fit),test_words=len(test)))
 return pred,basevec,chosen
mu,base,chosen=fit_predict(K);te=c[(c.split=='test')&c.word.isin(words)].copy();idx=te.word.map(wi).to_numpy();te['mu_bridge']=mu[idx];te['mu_pool']=base[idx]
def loglik(pred,x):return betaln(4*pred+x.yes,4*(1-pred)+x.n-x.yes)-betaln(4*pred,4*(1-pred))
te['ll_bridge']=loglik(te.mu_bridge,te);te['ll_pool']=loglik(te.mu_pool,te);te.to_csv('results/bridge_rate_predictions.csv',index=False)
rows=[]
for role,z in te.groupby('role'):
 g=z.assign(gain=z.ll_bridge-z.ll_pool).groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ids=rng.integers(len(g),size=(20000,len(g)));v=g.gain.to_numpy()[ids].sum(1)/g.n.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);rows.append(dict(role=role,words=len(g),tokens=int(g.n.sum()),gain_nats_token=g.gain.sum()/g.n.sum(),lo=ci[0],hi=ci[1]))
pd.DataFrame(rows).to_csv('results/bridge_rate_summary.csv',index=False)
# Label-blind frequency-binned scrambling; rerun inner model selection.
# This is a computational removal of shared context, not a human intervention.
bins=pd.qcut(pd.Series(N),4,labels=False,duplicates='drop').to_numpy();null=[]
for b in range(199):
 perm=np.arange(len(words))
 for q in np.unique(bins):
  ids=np.flatnonzero(bins==q);perm[ids]=rng.permutation(ids)
 pm,_,_=fit_predict(K[np.ix_(perm,perm)])
 for role,z in te.groupby('role'):
  zz=z.word.map(wi).to_numpy();gain=(loglik(pm[zz],z)-z.ll_pool).sum()/z.n.sum();null.append(dict(permutation=b,role=role,gain_nats_token=gain))
nu=pd.DataFrame(null);nu.to_csv('results/bridge_rate_permutations.csv',index=False);audit=dict(seed=60623,n_features=len(keys),train_words=len(words),folds=chosen,kappa_fixed=4,permutations=199)
for row in rows:
 v=nu[nu.role.eq(row['role'])].gain_nats_token.to_numpy();audit[row['role']]={'observed_gain':row['gain_nats_token'],'scrambled_mean':v.mean(),'permutation_p':(1+np.sum(v>=row['gain_nats_token']))/200}
Path('results/bridge_rate_audit.json').write_text(json.dumps(audit,indent=2));print(pd.DataFrame(rows).round(6).to_csv(index=False));print(json.dumps(audit,indent=2))
