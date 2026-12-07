from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd,json
from scipy.special import betaln,logsumexp
from scipy.optimize import minimize_scalar
from scipy.stats import beta
from numpy.polynomial.legendre import leggauss
src=Path('code/corpus_opportunities.py').read_text();ns={};exec(src[src.index('def parse('):src.index('counts=Counter()')],ns);parse=ns['parse']
roles={'Mother','Father','Investigator','Grandmother','Caretaker','Relative'};count=Counter()
for split in ['train','dev','test']:
 for m,t in parse('data/childes_'+split+'.conllu'):
  if m.get('gold_annotation')!='True':continue
  role='adult' if m.get('speaker_role') in roles else 'child' if m.get('speaker_role')=='Target_Child' else None
  if role is None:continue
  heads={x[6] for x in t if x[3]=='DET' and x[7].split(':')[0]=='det' and (x[2] if x[2]!='_' else x[1]).lower() in ['a','the']}
  for x in t:
   w=(x[2] if x[2]!='_' else x[1]).lower()
   if x[3]!='NOUN' or not w.isalpha() or len(w)<=1:continue
   number='Sing' if 'Number=Sing' in x[5] else 'Plur' if 'Number=Plur' in x[5] else 'Unknown';rel=x[7].split(':')[0];rel='subject' if rel in ['nsubj','csubj'] else 'object' if rel in ['obj','iobj'] else 'root' if rel=='root' else 'other'
   count[(split,m['child_name'],role,w,number+'_'+rel,int(x[0] in heads))]+=1
r=pd.DataFrame([dict(split=k[0],family=k[1],role=k[2],word=k[3],stratum=k[4],y=k[5],count=v) for k,v in count.items()]);r=r.pivot_table(index=['split','family','role','word','stratum'],columns='y',values='count',aggfunc='sum',fill_value=0).reset_index().rename(columns={0:'no',1:'yes'});r['n']=r.no+r.yes;r.to_csv('results/syntax_counts.csv',index=False)
tr=r[(r.split!='test')&(r.role=='adult')].groupby(['family','word','stratum'])[['yes','n']].sum().reset_index();ws=tr.groupby(['word','stratum'])[['yes','n']].sum();wf=tr.groupby(['family','word'])[['yes','n']].sum();wt=tr.groupby('word')[['yes','n']].sum();pa=json.loads(Path('results/opportunity_parameters.json').read_text());a,b=pa['a'],pa['b']
x=tr.join(ws,on=['word','stratum'],rsuffix='_all').join(wf,on=['family','word'],rsuffix='_family').join(wt,on='word',rsuffix='_word');x['K']=x.yes_all-x.yes;x['N']=x.n_all-x.n;x['mu']=(x.yes_word-x.yes_family+a)/(x.n_word-x.n_family+a+b);x=x[(x.n_word-x.n_family)>=8].copy()
res=minimize_scalar(lambda z: -np.sum(betaln(np.exp(z)*x.mu+x.K+x.yes,np.exp(z)*(1-x.mu)+x.N-x.K+x.n-x.yes)-betaln(np.exp(z)*x.mu+x.K,np.exp(z)*(1-x.mu)+x.N-x.K)),bounds=(-4,10),method='bounded');lam=float(np.exp(res.x))
def getnodes(A,B,Q=64):
 u,w=leggauss(Q);mu=beta.ppf(((u+1)/2)[None,:],np.asarray(A)[:,None],np.asarray(B)[:,None]);return np.clip(mu,1e-12,1-1e-12),np.log(w/2)
def ll(y,n,mu,lw,k):return logsumexp(lw[None,:]+betaln(k*mu+np.asarray(y)[:,None],k*(1-mu)+np.asarray(n-y)[:,None])-betaln(k*mu,k*(1-mu)),axis=1)
m,lw=getnodes(lam*x.mu+x.K,lam*(1-x.mu)+x.N-x.K);res2=minimize_scalar(lambda z:-ll(x.yes,x.n,m,lw,np.exp(z)).sum(),bounds=(-4,10),method='bounded');kap=float(np.exp(res2.x))
te=r[r.split=='test'].join(ws,on=['word','stratum'],rsuffix='_train').join(wt,on='word',rsuffix='_word');te=te[te.n_word>=8].copy();te[['yes_train','n_train']]=te[['yes_train','n_train']].fillna(0);mu=(te.yes_word+a)/(te.n_word+a+b);A=lam*mu+te.yes_train;BB=lam*(1-mu)+te.n_train-te.yes_train;te['ll_syntax']=betaln(A+te.yes,BB+te.n-te.yes)-betaln(A,BB);m,lw=getnodes(A,BB);te['ll_context']=ll(te.yes,te.n,m,lw,kap);te.to_csv('results/syntax_predictions.csv',index=False)
rng=np.random.default_rng(60621);out=[]
for role,g in te.groupby('role'):
 z=g.assign(gain=g.ll_context-g.ll_syntax).groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ids=rng.integers(len(z),size=(20000,len(z)));v=z.gain.to_numpy()[ids].sum(1)/z.n.to_numpy()[ids].sum(1);ci=np.quantile(v,[.025,.975]);out.append(dict(role=role,words=len(z),tokens=int(z.n.sum()),gain=z.gain.sum()/z.n.sum(),lo=ci[0],hi=ci[1]))
pd.DataFrame(out).to_csv('results/syntax_summary.csv',index=False);Path('results/syntax_audit.json').write_text(json.dumps(dict(lambda_stratum=lam,kappa_context=kap,train_rows=len(x),null_success=bool(res.success),context_success=bool(res2.success)),indent=2));print('params',lam,kap,len(x),flush=True);print(pd.DataFrame(out).round(6).to_csv(index=False),flush=True)
