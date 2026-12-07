from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,json
from scipy.special import betaln,gammaln
from scipy.optimize import minimize,minimize_scalar
rng=np.random.default_rng(60616)
roles={'Mother','Father','Investigator','Grandmother','Caretaker','Relative'}
def parse(p):
 meta={};tok=[]
 for line in open(p):
  line=line.rstrip('\n')
  if line.startswith('# ') and ' = ' in line:
   k,v=line[2:].split(' = ',1);meta[k]=v
  elif not line:
   if tok:yield meta,tok
   meta={};tok=[]
  else:
   x=line.split('\t')
   if len(x)==10 and x[0].isdigit():tok.append(x)
 if tok:yield meta,tok
counts=Counter();audit=[]
for split in ['train','dev','test']:
 seen=set();au=Counter()
 for m,t in parse('data/childes_'+split+'.conllu'):
  au['utterances']+=1;au['duplicate_sent_ids']+=m.get('sent_id') in seen;seen.add(m.get('sent_id'))
  if m.get('gold_annotation')!='True':continue
  role='adult' if m.get('speaker_role') in roles else 'child' if m.get('speaker_role')=='Target_Child' else None
  if role is None:continue
  au['gold_'+role+'_utterances']+=1
  det_heads={x[6] for x in t if x[3]=='DET' and x[7].split(':')[0]=='det' and (x[2] if x[2]!='_' else x[1]).lower() in ['a','the']}
  for x in t:
   w=(x[2] if x[2]!='_' else x[1]).lower()
   if x[3]=='NOUN' and w.isalpha() and len(w)>1:
    key=(split,m.get('child_name','UNKNOWN'),role,w,int(x[0] in det_heads));counts[key]+=1
 audit.append(dict(split=split,**au))
r=pd.DataFrame([dict(split=k[0],family=k[1],role=k[2],word=k[3],article=k[4],count=v) for k,v in counts.items()]);r=r.pivot_table(index=['split','family','role','word'],columns='article',values='count',aggfunc='sum',fill_value=0).reset_index().rename(columns={0:'no',1:'yes'});r['n']=r.no+r.yes;r.to_csv('results/word_family_counts.csv',index=False);Path('results/corpus_audit.json').write_text(json.dumps(audit,indent=2))
tr=r[r.split.ne('test')&r.role.eq('adult')].groupby(['family','word'])[['yes','n']].sum().reset_index();total=tr.groupby('word')[['yes','n']].sum();fitwords=total[total.n>=8]
def loss(z):
 a,b=np.exp(z);return -np.sum(betaln(a+fitwords.yes,b+fitwords.n-fitwords.yes)-betaln(a,b))
rr=minimize(loss,np.log([1.,2.]),method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-9});a,b=np.exp(rr.x)
tr=tr.join(total,on='word',rsuffix='_all');tr['mu_loo']=(tr.yes_all-tr.yes+a)/(tr.n_all-tr.n+a+b);use=tr[(tr.n_all-tr.n)>=8]
def k_loss(z):
 k=np.exp(z);aa=k*use.mu_loo;bb=k*(1-use.mu_loo);return -np.sum(betaln(aa+use.yes,bb+use.n-use.yes)-betaln(aa,bb))
kk=minimize_scalar(k_loss,bounds=(-4,10),method='bounded');kappa=np.exp(kk.x);pool=total.yes.sum()/total.n.sum()
params=dict(a=float(a),b=float(b),mu_prior=float(a/(a+b)),kappa_context=float(kappa),pooled_rate=float(pool),fit_lemmas=len(fitwords),train_families=sorted(tr.family.unique()),kappa_fit_rows=len(use),beta_success=bool(rr.success),kappa_success=bool(kk.success))
Path('results/opportunity_parameters.json').write_text(json.dumps(params,indent=2));print('PARAMS',json.dumps(params),flush=True)
te=r[r.split.eq('test')].copy();te=te.join(total,on='word',rsuffix='_train');te['n_train']=te.n_train.fillna(0);te['yes_train']=te.yes_train.fillna(0);te['ap']=a+te.yes_train;te['bp']=b+te.n_train-te.yes_train;te['mu']=te.ap/(te.ap+te.bp)
for name,aa,bb in [('word_beta',te.ap,te.bp),('context_beta',kappa*te.mu,kappa*(1-te.mu))]:te['ll_'+name]=betaln(aa+te.yes,bb+te.n-te.yes)-betaln(aa,bb)
for name,p in [('pool',pool),('word_point',te.mu)]:te['ll_'+name]=te.yes*np.log(p)+(te.n-te.yes)*np.log1p(-p)
te.to_csv('results/opportunity_test_predictions.csv',index=False)
summary=[]
for role,z in te.groupby('role'):
 for domain,x in [('all',z),('seen8',z[z.n_train>=8])]:
  for model in ['pool','word_point','word_beta','context_beta']:
   summary.append(dict(role=role,subset=domain,model=model,pairs=len(x),words=x.word.nunique(),tokens=int(x.n.sum()),mean_pair_nll=float((-x['ll_'+model]).mean()),nll_per_token=float(-x['ll_'+model].sum()/x.n.sum())))
pd.DataFrame(summary).to_csv('results/opportunity_model_scores.csv',index=False)
curves=[]
for role,z in te.groupby('role'):
 x=z[(z.n>=16)&(z.n_train>=8)]
 for n in [1,2,4,8,16]:
  logobs=np.full(len(x),-np.inf);ok=(x.n-x.yes)>=n;N=x.n.to_numpy();K=x.yes.to_numpy();ok=ok.to_numpy();logobs[ok]=gammaln(N[ok]-K[ok]+1)-gammaln(N[ok]-K[ok]-n+1)-gammaln(N[ok]+1)+gammaln(N[ok]-n+1);obs=np.exp(logobs)
  ps={'pool':np.full(len(x),(1-pool)**n),'word_point':(1-x.mu.to_numpy())**n,'word_beta':np.exp(betaln(x.ap,x.bp+n)-betaln(x.ap,x.bp)),'context_beta':np.exp(betaln(kappa*x.mu,kappa*(1-x.mu)+n)-betaln(kappa*x.mu,kappa*(1-x.mu)))}
  for mod,pred in ps.items():curves.append(dict(role=role,n=n,model=mod,pairs=len(x),words=x.word.nunique(),observed=float(obs.mean()),predicted=float(np.mean(pred)),brier=float(np.mean(pred**2-2*pred*obs+obs))))
pd.DataFrame(curves).to_csv('results/opportunity_survival.csv',index=False)
print('SCORES\n'+pd.DataFrame(summary).round(5).to_csv(index=False),flush=True);print('SURVIVAL16\n'+pd.DataFrame(curves).query('n==16').round(5).to_csv(index=False),flush=True)
