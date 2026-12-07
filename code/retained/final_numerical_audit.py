from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.stats import beta
from scipy.special import betaln,logsumexp
from numpy.polynomial.legendre import leggauss
p=json.loads(Path('results/opportunity_parameters.json').read_text());out={}
def integrated(mu,lw,y,n,k):
 return logsumexp(lw+betaln(k*mu+y[:,None],k*(1-mu)+(n-y)[:,None])-betaln(k*mu,k*(1-mu)),axis=1)
def nodes(A,B,Q):
 u,w=leggauss(Q);q=beta.ppf(((u+1)/2)[None,:],A[:,None],B[:,None]);return np.clip(q,1e-12,1-1e-12),np.log(w/2)[None,:]
for kind in ['nested','syntax']:
 if kind=='nested':
  d=pd.read_csv('results/nested_test_predictions.csv');A=d.A.to_numpy();B=d.B.to_numpy();k=json.loads(Path('results/nested_audit.json').read_text())['kappa'];old=d.ll_nested.to_numpy();oldq=128
 else:
  d=pd.read_csv('results/syntax_predictions.csv');pars=json.loads(Path('results/syntax_audit.json').read_text());lam=pars['lambda_stratum'];k=pars['kappa_context'];m=(d.yes_word+p['a'])/(d.n_word+p['a']+p['b']);A=(lam*m+d.yes_train).to_numpy();B=(lam*(1-m)+d.n_train-d.yes_train).to_numpy();old=d.ll_context.to_numpy();oldq=64
 m,lw=nodes(A,B,256);new=integrated(m,lw,d.yes.to_numpy(),d.n.to_numpy(),k)
 z=[]
 for role in ['adult','child']:
  mask=d.role.eq(role)&(d.n_train.ge(8) if kind=='nested' else True);z.append({'role':role,'old_q':oldq,'new_q':256,'gain_change_per_token':float((new[mask]-old[mask]).sum()/d.loc[mask,'n'].sum()),'max_abs_log_diff':float(np.max(abs(new[mask]-old[mask])))})
 out[kind]=z
j=pd.read_csv('data/samara/OSF_Submission1/all_judgment_data.csv');j.groupby(['experiment','condition','semantically_correct']).size().rename('n').to_csv('results/semantic_anchor_availability.csv')
Path('results/final_numerical_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
