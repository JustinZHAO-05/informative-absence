from final_corpus import *
d=pd.read_csv(OUT/'repaired_counts.csv');rs=[];pars=[]
for corp in sorted(d.corpus.unique()):
 tr=sorted(d[d.corpus!=corp].family.unique());te=sorted(d[d.corpus==corp].family.unique());r,p=fit_fold(d,tr,te,corp);r['design']='LOCO';rs.append(r);pars.append(p)
r=pd.concat(rs,ignore_index=True);r.to_csv(OUT/'cross_corpus_predictions.csv',index=False);(OUT/'cross_corpus_parameters.json').write_text(json.dumps(pars,indent=2));rng=np.random.default_rng(SEED+10);rows=[];groups=[]
for role,x in r.groupby('role'):
 c=x.groupby('corpus').agg(gain=('gain','sum'),n=('n','sum'));c['rate']=c.gain/c.n;ii=rng.integers(len(c),size=(20000,len(c)));vv=c.rate.to_numpy()[ii].mean(1);ci=np.quantile(vv,[.025,.975]);rows.append(dict(role=role,corpora=len(c),positive=int((c.gain>0).sum()),tokens=int(c.n.sum()),mean=c.rate.mean(),lo=ci[0],hi=ci[1],token_mean=c.gain.sum()/c.n.sum()))
 for name,t in c.iterrows():groups.append(dict(corpus=name,role=role,n=int(t.n),gain=t.rate))
pd.DataFrame(rows).to_csv(OUT/'cross_corpus_summary.csv',index=False);pd.DataFrame(groups).to_csv(OUT/'cross_corpus_groups.csv',index=False);print(pd.DataFrame(rows).to_csv(index=False))
