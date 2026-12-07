from pathlib import Path
from collections import Counter
import argparse,json
import numpy as np,pandas as pd
from scipy.special import betaln,logsumexp
from scipy.optimize import minimize,minimize_scalar
from scipy.stats import beta
from numpy.polynomial.legendre import leggauss
OUT=Path('final/results');OUT.mkdir(parents=True,exist_ok=True)
ROLES={'Mother','Father','Investigator','Grandmother','Caretaker','Relative'}
SEED=2026111301

def parse(path):
    meta={};tokens=[]
    for line in open(path,encoding='utf-8'):
        line=line.rstrip('\n')
        if line.startswith('# ') and ' = ' in line:
            k,v=line[2:].split(' = ',1);meta[k]=v
        elif not line:
            if tokens:yield meta,tokens
            meta={};tokens=[]
        else:
            x=line.split('\t')
            if len(x)==10 and x[0].isdigit():tokens.append(x)
    if tokens:yield meta,tokens

def build():
    counts=Counter();coverage=Counter();utter=Counter();corpora={};seen=set();duplicates=[]
    for split in ['train','dev','test']:
        for m,t in parse('data/childes_'+split+'.conllu'):
            if m.get('gold_annotation')!='True':continue
            role='adult' if m.get('speaker_role') in ROLES else 'child' if m.get('speaker_role')=='Target_Child' else None
            if role is None:continue
            family=m['child_name'];corpora[family]=m.get('corpus_name','unknown')
            sid=m.get('original_sent_id',m['sent_id']);key=(family,sid)
            if key in seen:duplicates.append(key)
            seen.add(key);utter[(split,family,role)]+=1
            heads={x[6] for x in t if x[3]=='DET' and x[7].split(':')[0]=='det' and (x[2] if x[2]!='_' else x[1]).lower() in ['a','the']}
            for x in t:
                word=(x[2] if x[2]!='_' else x[1]).lower()
                if x[3]!='NOUN' or not word.isalpha() or len(word)<=1:continue
                number='Sing' if x[4]=='NN' else 'Plur' if x[4]=='NNS' else 'Unknown'
                rel=x[7].split(':')[0];rel='subject' if rel in ['nsubj','csubj'] else 'object' if rel in ['obj','iobj'] else 'root' if rel=='root' else 'other'
                coverage[(role,x[4],number)]+=1
                counts[(split,family,role,word,number,rel,int(x[0] in heads))]+=1
    d=pd.DataFrame([dict(split=k[0],family=k[1],role=k[2],word=k[3],number=k[4],relation=k[5],y=k[6],count=v) for k,v in counts.items()])
    d=d.pivot_table(index=['split','family','role','word','number','relation'],columns='y',values='count',aggfunc='sum',fill_value=0).reset_index().rename(columns={0:'no',1:'yes'})
    d['n']=d.no+d.yes;d['stratum']=d.number+'_'+d.relation;d['corpus']=d.family.map(corpora)
    d.to_csv(OUT/'repaired_counts.csv',index=False)
    pd.DataFrame([dict(role=k[0],xpos=k[1],number=k[2],n=v) for k,v in coverage.items()]).to_csv(OUT/'number_coverage.csv',index=False)
    pd.DataFrame([dict(split=k[0],family=k[1],role=k[2],n=v) for k,v in utter.items()]).to_csv(OUT/'gold_utterances.csv',index=False)
    (OUT/'parser_audit.json').write_text(json.dumps({'families_corpora':corpora,'duplicate_original_sent_ids':duplicates,'seed':SEED},indent=2))
    return d

def nodes(A,B,Q=64):
    u,w=leggauss(Q);mu=beta.ppf(((u+1)/2)[None,:],np.asarray(A)[:,None],np.asarray(B)[:,None]);return np.clip(mu,1e-12,1-1e-12),np.log(w/2)
def mixed_ll(y,n,mu,lw,kap):
    aa=kap*mu;bb=kap*(1-mu)
    return logsumexp(lw[None,:]+betaln(aa+np.asarray(y)[:,None],bb+np.asarray(n-y)[:,None])-betaln(aa,bb),axis=1)

def fit_fold(d,train_families,test_families,label):
    tr=d[d.family.isin(train_families)&d.role.eq('adult')].groupby(['family','word','stratum'])[['yes','n']].sum().reset_index()
    wt=tr.groupby('word')[['yes','n']].sum();fitw=wt[wt.n>=8]
    opt=minimize(lambda z:-np.sum(betaln(np.exp(z[0])+fitw.yes,np.exp(z[1])+fitw.n-fitw.yes)-betaln(*np.exp(z))),np.log([1.,2.]),method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-8})
    a,b=np.exp(opt.x);ws=tr.groupby(['word','stratum'])[['yes','n']].sum();wf=tr.groupby(['family','word'])[['yes','n']].sum()
    x=tr.join(ws,on=['word','stratum'],rsuffix='_all').join(wf,on=['family','word'],rsuffix='_family').join(wt,on='word',rsuffix='_word')
    x['K']=x.yes_all-x.yes;x['N']=x.n_all-x.n;x['mu']=(x.yes_word-x.yes_family+a)/(x.n_word-x.n_family+a+b);x=x[(x.n_word-x.n_family)>=8].copy()
    optl=minimize_scalar(lambda z:-np.sum(betaln(np.exp(z)*x.mu+x.K+x.yes,np.exp(z)*(1-x.mu)+x.N-x.K+x.n-x.yes)-betaln(np.exp(z)*x.mu+x.K,np.exp(z)*(1-x.mu)+x.N-x.K)),bounds=(-4,10),method='bounded')
    lam=np.exp(optl.x);mu,lw=nodes(lam*x.mu+x.K,lam*(1-x.mu)+x.N-x.K)
    optk=minimize_scalar(lambda z:-mixed_ll(x.yes,x.n,mu,lw,np.exp(z)).sum(),bounds=(-4,10),method='bounded');kap=np.exp(optk.x)
    te=d[d.family.isin(test_families)].groupby(['family','corpus','role','word','stratum'])[['yes','n']].sum().reset_index()
    te=te.join(ws,on=['word','stratum'],rsuffix='_train').join(wt,on='word',rsuffix='_word');te=te[te.n_word>=8].copy();te[['yes_train','n_train']]=te[['yes_train','n_train']].fillna(0)
    mean=(te.yes_word+a)/(te.n_word+a+b);A=lam*mean+te.yes_train;B=lam*(1-mean)+te.n_train-te.yes_train
    te['A']=A;te['B']=B;te['kappa']=kap;te['ll_null']=betaln(A+te.yes,B+te.n-te.yes)-betaln(A,B);mu,lw=nodes(A,B,128);te['ll_mixture']=mixed_ll(te.yes,te.n,mu,lw,kap);te['gain']=te.ll_mixture-te.ll_null;te['fold']=label
    te['pzero_null']=np.exp(betaln(A,B+te.n)-betaln(A,B));te['pzero_mixture']=np.exp(mixed_ll(np.zeros(len(te)),te.n,mu,lw,kap));te['zero']=(te.yes==0).astype(int)
    params=dict(fold=label,train_families=train_families,test_families=test_families,a=float(a),b=float(b),lambda_stratum=float(lam),kappa=float(kap),fit_rows=len(x),success=bool(opt.success and optl.success and optk.success))
    print('DONE',label,'kap',round(kap,4),'test',len(te),flush=True)
    return te,params

def inference(scores):
    rng=np.random.default_rng(SEED);rows=[];families=[]
    for design,x in scores.groupby('design'):
        for role,z in x.groupby('role'):
            by=z.groupby(['family','corpus']).agg(gain=('gain','sum'),n=('n','sum'),zero=('zero','sum'),pzero_null=('pzero_null','sum'),pzero_mixture=('pzero_mixture','sum'),cells=('word','size')).reset_index();by['gain_per_token']=by.gain/by.n;by['role']=role;by['design']=design;families.extend(by.to_dict('records'))
            ids=rng.integers(len(by),size=(20000,len(by)));vv=by.gain_per_token.to_numpy()[ids].mean(1);ci=np.quantile(vv,[.025,.975]);tw=by.gain.to_numpy()[ids].sum(1)/by.n.to_numpy()[ids].sum(1);cit=np.quantile(tw,[.025,.975])
            w=z.groupby('word').agg(gain=('gain','sum'),n=('n','sum'));ii=rng.integers(len(w),size=(10000,len(w)));ww=w.gain.to_numpy()[ii].sum(1)/w.n.to_numpy()[ii].sum(1);ciw=np.quantile(ww,[.025,.975])
            rows.append(dict(design=design,role=role,families=len(by),positive_families=int((by.gain>0).sum()),words=len(w),tokens=int(z.n.sum()),family_equal=by.gain_per_token.mean(),family_lo=ci[0],family_hi=ci[1],token_weighted=z.gain.sum()/z.n.sum(),token_family_lo=cit[0],token_family_hi=cit[1],word_lo=ciw[0],word_hi=ciw[1]))
    pd.DataFrame(rows).to_csv(OUT/'repaired_summary.csv',index=False);pd.DataFrame(families).to_csv(OUT/'repaired_families.csv',index=False)
    print(pd.DataFrame(rows).round(6).to_csv(index=False),flush=True)

def permutation(d,B=1999):
    rng=np.random.default_rng(SEED+1);rows=[]
    for role,z in d.groupby('role'):
        g=z.groupby(['word','stratum','family'])[['yes','n']].sum().reset_index();obszero=0;obsdisp=0;nullzero=np.zeros(B);nulldisp=np.zeros(B);ng=0;cells=0
        for (_, _),t in g.groupby(['word','stratum']):
            t=t[t.n>=2];N=t.n.to_numpy().astype(int);K=int(t.yes.sum());NN=int(N.sum())
            if len(t)<2 or NN<8 or K==0 or K==NN:continue
            p=K/NN;den=N*p*(1-p);obszero+=int((t.yes==0).sum());obsdisp+=float(np.sum((t.yes-N*p)**2/den));cells+=len(t);ng+=1
            remK=np.full(B,K);remN=NN;sample=[]
            for n in N[:-1]:
                k=rng.hypergeometric(remK,remN-remK,n);sample.append(k);remK-=k;remN-=n
            sample.append(remK);Y=np.column_stack(sample);nullzero+=(Y==0).sum(1);nulldisp+=np.sum((Y-N*p)**2/den,axis=1)
        for name,ob,nu in [('zero_cells',obszero,nullzero),('dispersion',obsdisp,nulldisp)]:
            rows.append(dict(role=role,statistic=name,groups=ng,cells=cells,observed=float(ob),null_mean=float(nu.mean()),null_lo=float(np.quantile(nu,.025)),null_hi=float(np.quantile(nu,.975)),p_upper=float((1+(nu>=ob).sum())/(B+1)),permutations=B))
    pd.DataFrame(rows).to_csv(OUT/'conditional_permutation.csv',index=False);print(pd.DataFrame(rows).round(5).to_csv(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--skip-lofo',action='store_true');args=p.parse_args();d=build();permutation(d)
    allf=sorted(d.family.unique());trainf=sorted(d[d.split!='test'].family.unique());testf=sorted(set(allf)-set(trainf));r,pa=fit_fold(d,trainf,testf,'original');r['design']='original';rs=[r];pas=[pa]
    if not args.skip_lofo:
        for f in allf:
            r,pa=fit_fold(d,[v for v in allf if v!=f],[f],f);r['design']='LOFO';rs.append(r);pas.append(pa)
    out=pd.concat(rs,ignore_index=True);out.to_csv(OUT/'repaired_predictions.csv',index=False);(OUT/'repaired_parameters.json').write_text(json.dumps(pas,indent=2));inference(out)
