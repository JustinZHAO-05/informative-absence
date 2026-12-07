from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,json
from scipy.special import betaln
# Import parser without executing the previous analysis again.
src=Path('code/corpus_opportunities.py').read_text();ns={};exec(src[src.index('def parse('):src.index('counts=Counter()')],ns);parse=ns['parse']
roles={'Mother','Father','Investigator','Grandmother','Caretaker','Relative'}
rows=[]
for split in ['train','dev','test']:
 for m,t in parse('data/childes_'+split+'.conllu'):
  if m.get('gold_annotation')!='True':continue
  role='adult' if m.get('speaker_role') in roles else 'child' if m.get('speaker_role')=='Target_Child' else None
  if role is None:continue
  heads={x[6] for x in t if x[3]=='DET' and x[7].split(':')[0]=='det' and (x[2] if x[2]!='_' else x[1]).lower() in ['a','the']}
  for x in t:
   w=(x[2] if x[2]!='_' else x[1]).lower()
   if x[3]=='NOUN' and w.isalpha() and len(w)>1:rows.append(dict(split=split,family=m['child_name'],role=role,word=w,y=int(x[0] in heads),age=float(m['child_age']),sid=int(m['original_sent_id']),tid=int(x[0])))
d=pd.DataFrame(rows).sort_values(['family','role','word','age','sid','tid']);d.to_csv('results/ordered_article_tokens.csv',index=False)
pa=json.loads(Path('results/opportunity_parameters.json').read_text());a,b,kap=pa['a'],pa['b'],pa['kappa_context']
counts=pd.read_csv('results/word_family_counts.csv');tr=counts[(counts.split!='test')&(counts.role=='adult')].groupby(['word','family'])[['yes','n']].sum();tot=tr.groupby('word')[['yes','n']].sum()
hs=np.array([0.,.001,.005,.01,.02,.05,.1,.2,.5,1.])
def forward(y,aa,bb,hvals):
 y=np.asarray(y);hvals=np.atleast_1d(hvals);P=len(hvals);w=np.ones((P,1));s=np.zeros(1);f=np.zeros(1);ll=np.zeros(P)
 for v in y:
  p=(aa+s)/(aa+bb+s+f);lik=p if v else 1-p;z=w@lik;ll+=np.log(z);w=w*lik[None,:]/z[:,None];s+=v;f+=1-v
  w=np.column_stack([hvals,(1-hvals[:,None])*w]);s=np.r_[0,s];f=np.r_[0,f]
 return ll
seq=[];trainll=np.zeros(len(hs));errs=[]
for (f,w),g in d[(d.split!='test')&(d.role=='adult')].groupby(['family','word']):
 kt,nt=tot.loc[w,['yes','n']];k,n=tr.loc[(w,f),['yes','n']]
 if nt-n<8:continue
 mu=(kt-k+a)/(nt-n+a+b);y=g.y.to_numpy();ll=forward(y,kap*mu,kap*(1-mu),hs);trainll+=ll
 errs.append(abs(ll[0]-(betaln(kap*mu+y.sum(),kap*(1-mu)+len(y)-y.sum())-betaln(kap*mu,kap*(1-mu)))))
 seq.append(dict(family=f,word=w,n=len(y),mu=mu,**{str(h):v for h,v in zip(hs,ll)}))
h=float(hs[np.argmax(trainll)]);pd.DataFrame(seq).to_csv('results/sequential_training_grid.csv',index=False);pd.DataFrame({'h':hs,'log_likelihood':trainll}).to_csv('results/sequential_h_grid.csv',index=False)
r=[]
for (role,f,w),g in d[d.split=='test'].groupby(['role','family','word']):
 if w not in tot.index or tot.loc[w,'n']<8:continue
 mu=(tot.loc[w,'yes']+a)/(tot.loc[w,'n']+a+b);y=g.y.to_numpy();ll=forward(y,kap*mu,kap*(1-mu),hs)
 r.append(dict(role=role,family=f,word=w,n=len(y),yes=int(sum(y)),mu=mu,ll_h=float(ll[np.argmax(trainll)]),ll0=float(ll[0]),ll1=float(ll[-1]),h=h))
r=pd.DataFrame(r);r.to_csv('results/sequential_test_scores.csv',index=False)
rng=np.random.default_rng(60618);out=[]
for role,z in r.groupby('role'):
 for base in ['ll0','ll1']:
  x=z.assign(gain=z.ll_h-z[base]).groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ids=rng.integers(len(x),size=(10000,len(x)));v=x.gain.to_numpy()[ids].sum(1)/x.n.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);out.append(dict(role=role,baseline=base,h=h,words=len(x),tokens=int(x.n.sum()),gain=x.gain.sum()/x.n.sum(),lo=ci[0],hi=ci[1]))
pd.DataFrame(out).to_csv('results/sequential_summary.csv',index=False);Path('results/sequential_checks.json').write_text(json.dumps(dict(max_h0_beta_error=max(errs),h=h,n_train_sequences=len(seq)),indent=2));print(pd.DataFrame(out).round(6).to_csv(index=False),flush=True);print('h0exacterr',max(errs),flush=True)
