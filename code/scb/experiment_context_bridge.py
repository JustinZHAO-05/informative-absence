"""Round 3: causal test of context-mediated lexical composition.
Synthetic grammars only; real human data handled in a separate script.
Requirements numpy,scipy,sklearn,pandas. No experiment results hardcoded.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import rankdata

K=3; D_PER=4; N_PER=12; V_PER=4
ND=K*D_PER; NN=K*N_PER; NV=K*V_PER
REG_PER=9; NOV_PER=N_PER-REG_PER

def make_language(seed:int):
    rng=np.random.default_rng(seed)
    z_d=np.repeat(np.arange(K),D_PER)[rng.permutation(ND)]
    z_n=np.repeat(np.arange(K),N_PER)[rng.permutation(NN)]
    z_v=np.repeat(np.arange(K),V_PER)[rng.permutation(NV)]
    novel=np.zeros(NN,dtype=bool)
    for k in range(K):
        new=rng.choice(np.where(z_n==k)[0],NOV_PER,replace=False)
        novel[new]=True
    return z_d,z_n,z_v,novel

def generate_events(seed:int,n:int,noise:float=0.2,bare_rate:float=0.30):
    rng=np.random.default_rng(seed+100_000)
    zd,zn,zv,novel=make_language(seed)
    # Unseen nouns occur with neutral B rather than category-specific D.
    # Every unseen noun can nevertheless occur before a verb.
    rows=[]
    for _ in range(n):
        k=int(rng.integers(K)); bare=bool(rng.random()<bare_rate)
        nids=np.where((zn==k)&(novel if bare else ~novel))[0]
        no=int(rng.choice(nids))
        d=-1 if bare else int(rng.choice(np.where(zd==k)[0]))
        v=int(rng.choice(np.where(zv==k)[0])) if rng.random()>=noise else int(rng.integers(NV))
        rows.append((d,no,v,int(bare)))
    return np.array(rows,dtype=np.int16),(zd,zn,zv,novel)

def estimate(events,alpha=.20):
    dr=np.zeros((ND,NV),float);nr=np.zeros((NN,NV),float); dn=np.zeros((ND,NN),float)
    d,n,v,b=events.T
    np.add.at(nr,(n,v),1)
    mask=d>=0
    np.add.at(dr,(d[mask],v[mask]),1)
    np.add.at(dn,(d[mask],n[mask]),1)
    # Dirichlet posterior means (no latent class labels)
    pdr=(dr+alpha)/(dr.sum(1,keepdims=True)+NV*alpha)
    pnr=(nr+alpha)/(nr.sum(1,keepdims=True)+NV*alpha)
    q=(np.bincount(v,minlength=NV)+alpha)/(len(v)+NV*alpha)
    # Whiten the context fingerprint to discount common tokens
    drc=(pdr-q)/np.sqrt(q); nrc=(pnr-q)/np.sqrt(q)
    # Hebbian/correlation bridge in shared right-context space
    bridge=drc@nrc.T
    # cosine on same distributed co-occurrence representation
    drn=drc/(np.linalg.norm(drc,axis=1,keepdims=True)+1e-10)
    nrn=nrc/(np.linalg.norm(nrc,axis=1,keepdims=True)+1e-10)
    cosine=drn@nrn.T
    # unstructured next-word memory, Laplace smoothed
    bigram=(dn+.25)/(dn.sum(1,keepdims=True)+NN*.25)
    unigram=nr.sum(1)/nr.sum()
    return {'bridge':bridge,'cosine':cosine,'bigram':bigram,'unigram':np.broadcast_to(unigram,(ND,NN)),
            'drf':drc,'nrf':nrc}

def auc_unseen(scores,zd,zn,novel):
    # Per-D paired AUC over all positive-class vs negative-class entirely unseen nouns.
    terms=[]
    for d in range(ND):
        pos=scores[d,(zn==zd[d])&novel]
        neg=scores[d,(zn!=zd[d])&novel]
        dif=pos[:,None]-neg[None,:]
        terms.append(float(np.mean((dif>0)+.5*(dif==0))))
    return float(np.mean(terms))

def kmeans_score(obj,seed):
    # Matching token categories from their right-context distribution only
    X=np.concatenate([obj['drf'],obj['nrf']],axis=0)
    labs=KMeans(n_clusters=K,random_state=seed,n_init=10,max_iter=250).fit_predict(X)
    return (labs[:ND,None]==labs[ND:][None,:]).astype(float)

def simulate(seed,n,noise,do_kmeans=True):
    E,(zd,zn,zv,novel)=generate_events(seed,n,noise)
    est=estimate(E)
    ret={"seed":seed,"n":n,"noise":noise,"novel_pair_count":int((E[:,1][E[:,0]>=0][:,None]==np.where(novel)[0][None,:]).sum())}
    assert ret['novel_pair_count']==0
    for key in ['bridge','cosine','bigram','unigram']:
        ret[key]=auc_unseen(est[key],zd,zn,novel)
    if do_kmeans:
        ret['kmeans']=auc_unseen(kmeans_score(est,seed),zd,zn,novel)
    # Counterfactual: keep D,N and R marginals, remove link from their co-occurrence.
    rng=np.random.default_rng(seed+n*734+int(noise*1000)+5_000_000)
    Em=E.copy(); Em[:,2]=Em[rng.permutation(len(E)),2]
    est_m=estimate(Em)
    ret['scrambled_bridge']=auc_unseen(est_m['bridge'],zd,zn,novel)
    # Specificity of shared R, not an artefact of direct D-N pair counts.
    return ret

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,default=30)
    ap.add_argument('--output',type=str,default=str(Path(__file__).resolve().parent))
    args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    ns=[120,300,700,1500,4000]
    results=[]
    for seed in range(args.seeds):
        for n in ns:
            results.append(simulate(seed,n,.2,True))
        for eps in [.0,.4,.6,.8,1.0]:
            results.append(simulate(seed,4000,eps,False))
    df=pd.DataFrame(results)
    df.to_csv(out/'synthetic_context_bridge_trials.csv',index=False)
    rng=np.random.default_rng(10202)
    summaries=[]
    for (n,eps),g in df.groupby(['n','noise']):
        for m in ['bridge','cosine','bigram','unigram','scrambled_bridge']+(['kmeans'] if g['kmeans'].notna().all() else []):
            x=g[m].dropna().to_numpy()
            if len(x)==0:continue
            boots=np.mean(rng.choice(x,(10000,len(x)),replace=True),axis=1)
            lo,hi=np.quantile(boots,[.025,.975])
            summaries.append(dict(n=n,noise=eps,method=m,mean=float(x.mean()),ci_low=float(lo),ci_high=float(hi),seeds=len(x),sd=float(x.std(ddof=1))))
    sm=pd.DataFrame(summaries);sm.to_csv(out/'synthetic_context_bridge_summary.csv',index=False)
    print('RUN_OK',args.seeds,len(results));print(sm.loc[(sm.n.isin([120,700,4000])) & (np.isclose(sm.noise,.2)),['n','method','mean','ci_low','ci_high']].round(4).to_string(index=False))
    print('NOISE STRESS')
    print(sm.loc[(sm.n==4000)&(sm.method.isin(['bridge','scrambled_bridge'])),['noise','method','mean','ci_low','ci_high']].round(4).to_string(index=False))
    with open(out/'synthetic_context_bridge_contract.json','w') as f:json.dump({'protocol':'Round3 E1 context bridge','grammar':'3 latent classes, 4 D, 12 N, 4 R per class; 3 of 12 N per class bare-only; R class-contingent with eps noise; exposures [B,N,R] or [D,N,R]','seed_count':args.seeds,'seeds':list(range(args.seeds)),'n_exposures':ns,'noise_main':.2,'stress_noises':[0,.4,.6,.8,1.0],'metrics':'paired per-D rank-AUC of unseen same-class vs unseen other-class nouns; participants=independent generated grammars not humans','confidence':'nonparametric bootstrap across independent grammar seeds 10000 replicates','negative_control':'shuffle R across utterance events, preserving D/N/R marginals','hypothesis':'shared contextual evidence can mediate compositional transfer to D-N combinations never directly experienced; not uniquely categorical'},f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
