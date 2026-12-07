from pathlib import Path
import numpy as np,pandas as pd,json
rng=np.random.default_rng(60619);B=999
p=json.loads(Path('results/opportunity_parameters.json').read_text());kap=p['kappa_context'];h=json.loads(Path('results/sequential_checks.json').read_text())['h']
d=pd.read_csv('results/ordered_article_tokens.csv');scores=pd.read_csv('results/sequential_test_scores.csv').set_index(['role','family','word'])
def forward_batch(Y,a,b,h):
 P,N=Y.shape;w=np.ones((P,1));s=np.zeros((P,1));f=np.zeros((P,1));ll=np.zeros(P)
 for t in range(N):
  v=Y[:,t,None];q=(a+s)/(a+b+s+f);lik=np.where(v==1,q,1-q);z=np.sum(w*lik,axis=1);ll+=np.log(z);w=w*lik/z[:,None];s+=v;f+=1-v
  w=np.column_stack([np.full(P,h),(1-h)*w]);s=np.column_stack([np.zeros(P),s]);f=np.column_stack([np.zeros(P),f])
 return ll
rows=[];nulls={};checks=[]
for role,z in d[d.split=='test'].groupby('role'):
 for mode in ['whole_sequence','six_month_age_bin']:
  total=np.zeros(B+1);tokens=0;contributing=0
  for (family,word),g in z.groupby(['family','word']):
   key=(role,family,word)
   if key not in scores.index:continue
   g=g.sort_values(['age','sid','tid']);y=g.y.to_numpy();mu=scores.loc[key,'mu'];Y=np.tile(y,(B+1,1));groups=[np.arange(len(y))] if mode=='whole_sequence' else [np.flatnonzero(np.floor(g.age.to_numpy()/6)==v) for v in np.unique(np.floor(g.age.to_numpy()/6))]
   for ix in groups:
    if len(ix)>1:
     for i in range(1,B+1):Y[i,ix]=rng.permutation(y[ix])
   ll=forward_batch(Y,kap*mu,kap*(1-mu),h);total+=ll;tokens+=len(y);contributing+=int(np.std(ll[1:])>1e-10)
   checks.append(abs(ll[0]-scores.loc[key,'ll_h']))
   rows.append(dict(role=role,mode=mode,family=family,word=word,n=len(y),observed=ll[0],permutation_mean=ll[1:].mean(),permutation_sd=ll[1:].std(),excess=ll[0]-ll[1:].mean()))
  nulls[role+'__'+mode]=total.tolist();print(role,mode,tokens,'excess/token',(total[0]-total[1:].mean())/tokens,'p',(1+np.sum(total[1:]>=total[0]))/(B+1),flush=True)
pd.DataFrame(rows).to_csv('results/order_permutation_word_scores.csv',index=False)
out=[]
for key,total in nulls.items():
 role,mode=key.split('__');x=pd.DataFrame(rows).query('role==@role and mode==@mode');total=np.array(total);out.append(dict(role=role,mode=mode,permutations=B,tokens=int(x.n.sum()),pairs=len(x),excess_nats_token=(total[0]-total[1:].mean())/x.n.sum(),p_upper=(1+np.sum(total[1:]>=total[0]))/(B+1),null_lo=np.quantile(total[1:],.025),null_hi=np.quantile(total[1:],.975),actual_ll=total[0]))
pd.DataFrame(out).to_csv('results/order_permutation_summary.csv',index=False);Path('results/order_permutation_audit.json').write_text(json.dumps({'max_forward_reimplementation_error':max(checks),'seed':60619,'B':B},indent=2));np.savez_compressed('results/order_permutation_nulls.npz',**{k:np.array(v) for k,v in nulls.items()})
