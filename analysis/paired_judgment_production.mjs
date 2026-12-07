/**
 * Reproduce the paired bootstrap and standardized rating–production curves.
 * Run: node analysis/paired_judgment_production.mjs samara_predictions.csv samara_participants.csv > analysis/paired_judgment_production.json
 * Input CSVs can be regenerated from the Samara OSF archive.
 * Uses the exact saved held-out predictions; no model is trained on evaluation data.
 * No participant identifiers are written to the resulting aggregate JSON.
 */
import fs from 'node:fs';
import {createHash} from 'node:crypto';
const fileHash=path=>createHash('sha256').update(fs.readFileSync(path)).digest('hex');
if(process.argv.length!==4)throw Error('Usage: node paired_judgment_production.mjs PREDICTIONS.csv PARTICIPANTS.csv');
const parse=s=>{const rows=s.trim().split(/\r?\n/).map(x=>x.split(','));const head=rows.shift();return rows.map(r=>Object.fromEntries(head.map((k,i)=>[k,r[i]])))};
const pred=parse(fs.readFileSync(process.argv[2],'utf8')),d=parse(fs.readFileSync(process.argv[3],'utf8'));
const groups={participant:new Map(),experiment:new Map()};
for(const x of pred){const g=groups[x.holdout];if(!g)throw Error('Unexpected holdout');const id=x.pid;if(!g.has(id))g.set(id,{n:+x.n,k:+x.k,scores:{}});const rec=g.get(id);if(rec.n!==+x.n||rec.k!==+x.k)throw Error('Nonmatching outcomes');if(x.model in rec.scores)throw Error('Duplicate prediction');rec.scores[x.model]=+x.mean_ll;}
// Same deterministic generator and percentile interpolation used for the reported contrasts.
function rng(seed){let a=seed>>>0;return()=>{a=(a+0x6D2B79F5)>>>0;let t=a;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;}}
const random=rng(20261207),pct=(x,p)=>{const t=(x.length-1)*p,i=Math.floor(t);return x[i]+(x[Math.min(i+1,x.length-1)]-x[i])*(t-i);};
const paired=[];
for(const [holdout,records] of Object.entries(groups)){
    const data=[...records.entries()].sort((a,b)=>a[0].localeCompare(b[0])).map(([,x])=>x);
    if(data.length!==399||data.reduce((s,x)=>s+x.n,0)!==3162||data.some(x=>!Number.isFinite(x.scores.restricted)||!Number.isFinite(x.scores.alternating)||!Number.isFinite(x.scores.general)))throw Error('Unexpected cohort or missing scores');
    const n=data.length,ds=data.map(x=>x.scores.restricted-x.scores.alternating),weights=data.map(x=>x.n);
    const person=ds.reduce((s,x)=>s+x,0)/n,weight=ds.reduce((s,x,i)=>s+x*weights[i],0)/weights.reduce((s,x)=>s+x,0);
    const b1=[],b2=[];
    for(let b=0;b<20000;b++){let sum=0,sw=0,ww=0;for(let i=0;i<n;i++){const j=Math.floor(random()*n);sum+=ds[j];sw+=ds[j]*weights[j];ww+=weights[j];}b1.push(sum/n);b2.push(sw/ww);}
    b1.sort((a,b)=>a-b);b2.sort((a,b)=>a-b);
    paired.push({holdout,restricted_gain:data.reduce((s,x)=>s+x.scores.restricted-x.scores.general,0)/n,alternating_gain:data.reduce((s,x)=>s+x.scores.alternating-x.scores.general,0)/n,participant_equal:{point:person,lo:pct(b1,.025),hi:pct(b1,.975)},production_weighted:{point:weight,lo:pct(b2,.025),hi:pct(b2,.975)}});
}
// Recover each original fold's linear predictor from saved logits and covariates.
// This is a reconstruction of the archived model, not a new fit to held-out outcomes.
const ps=pred.filter(x=>x.holdout==='participant'&&x.model==='restricted'),bypid=new Map(d.map(x=>[x.pid,x]));
const cats=[...new Set(d.map(x=>x.experiment+'_'+x.condition))].sort(),folds=[...new Set(ps.map(x=>x.fold))].sort();
const logistic=x=>1/(1+Math.exp(-x)),logit=p=>Math.log(p/(1-p));
function solve(A,b){const m=b.length;A=A.map((r,i)=>[...r,b[i]]);for(let k=0;k<m;k++){let j=k;for(let i=k+1;i<m;i++)if(Math.abs(A[i][k])>Math.abs(A[j][k]))j=i;if(Math.abs(A[j][k])<1e-10)throw Error('Singular design');[A[k],A[j]]=[A[j],A[k]];const q=A[k][k];for(let l=k;l<=m;l++)A[k][l]/=q;for(let i=0;i<m;i++)if(i!==k){const q=A[i][k];for(let l=k;l<=m;l++)A[i][l]-=q*A[k][l];}}return A.map(x=>x[m]);}
const coef={},residuals={};
for(const f of folds){const items=ps.filter(x=>x.fold===f).map(x=>({d:bypid.get(x.pid),p:+x.p}));const X=items.map(x=>[...cats.map(c=>+(c===x.d.experiment+'_'+x.d.condition)),+x.d.novel,+x.d.attested,+x.d.unattested]);const y=items.map(x=>logit(x.p)),m=X[0].length;const A=Array.from({length:m},(_,i)=>Array.from({length:m},(_,j)=>X.reduce((s,x)=>s+x[i]*x[j],0)));const b=Array.from({length:m},(_,i)=>X.reduce((s,x,j)=>s+x[i]*y[j],0));const w=solve(A,b);coef[f]=w[m-1];residuals[f]=Math.max(...X.map((x,i)=>Math.abs(x.reduce((s,a,j)=>s+a*w[j],0)-y[i])));if(residuals[f]>1e-8)throw Error('Saved logits could not be reconstructed');}
const rec=ps.map(p=>({rating:+bypid.get(p.pid).unattested,n:+p.n,k:+p.k,condition:p.condition,p:+p.p,beta:coef[p.fold]}));
const curves={};for(const cond of ['entrenchment','preemption']){const sub=rec.filter(x=>x.condition===cond);const range=Array.from({length:17},(_,i)=>1+i/4);curves[cond]={n:sub.length,curves:range.map(r=>[r,sub.reduce((s,x)=>s+logistic(logit(x.p)+x.beta*(r-x.rating)),0)/sub.length]),bins:[1,2,3,4,5].map(k=>{const a=sub.filter(x=>Math.min(5,Math.max(1,Math.floor(x.rating+.5)))===k);return {bin:k,n:a.length,rating:a.reduce((s,x)=>s+x.rating,0)/a.length,choice:a.reduce((s,x)=>s+x.k/x.n,0)/a.length};}).filter(b=>b.n>0)};}
console.log(JSON.stringify({source:'Samara et al., https://osf.io/4jdvf/',predictions_sha256:fileHash(process.argv[2]),participants_sha256:fileHash(process.argv[3]),n_participants:399,n_productions:3162,bootstrap_seed:20261207,bootstrap_replicates:20000,paired,rating_coefficients:folds.map(f=>coef[f]),maximum_logit_reconstruction_residual:Math.max(...Object.values(residuals)),curves},null,2));
