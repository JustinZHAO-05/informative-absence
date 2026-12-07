"""Publication figures from recomputed data and exact probabilities."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import textwrap
from matplotlib.ticker import NullFormatter
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from scipy.special import betaln
from scipy.integrate import quad
R=Path(__file__).resolve().parents[1];D=R/'results';F=R/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':10,'axes.labelsize':10,'legend.fontsize':8.5,'pdf.fonttype':42,'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
colors=['#2364AA','#E08B36','#389586','#B04E68']
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),dpi=200,bbox_inches='tight');plt.close(fig)
def panel(ax,label,title):
    ax.set_title(textwrap.fill(title,34),loc='left',pad=12,fontsize=9.5);ax.text(-.13,1.08,label,transform=ax.transAxes,fontweight='bold',fontsize=12);ax.grid(alpha=.13)
def points(ax,d,labels,key='gain',color=colors[0],offset=0):
    y=np.arange(len(d))+offset;x=d[key].to_numpy();ax.errorbar(x,y,xerr=[x-d.lo.to_numpy(),d.hi.to_numpy()-x],fmt='o',ms=4,capsize=2,color=color);ax.set_yticks(np.arange(len(d)),labels);ax.axvline(0,color='0.5',ls='--',lw=.8);ax.invert_yaxis()

fig,axs=plt.subplots(1,2,figsize=(7.5,3.4),layout='constrained',gridspec_kw={'width_ratios':[1.05,1]})
ax=axs[0];ax.set_axis_off();panel(ax,'A','From structure to observed expression')
boxes=[(.03,.67,.42,.17,'Structural evidence S\nPermission Z, prior π(S)'),(.52,.67,.44,.17,'Scene / discourse\nSemantic opportunity O'),(.30,.32,.55,.18,'Form choice, r\nTarget emission Y')]
for x,y,w,h,t in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025',facecolor='#F0F4F8',edgecolor=colors[0],transform=ax.transAxes));ax.text(x+w/2,y+h/2,t,ha='center',va='center',transform=ax.transAxes,fontsize=8)
for a,b in [((.25,.64),(.48,.53)),((.72,.64),(.65,.53))]:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,transform=ax.transAxes,color=colors[0]))
ax.text(.54,.10,'P(Y = 1 | Z = 1) = q × r\nOmissions update permission via expected use',ha='center',transform=ax.transAxes,fontsize=8)
ax=axs[1];d=pd.read_csv(D/'scb/synthetic_context_bridge_summary.csv');d=d[np.isclose(d.noise,.2)]
for m,label,c in [('bridge','Shared-context bridge',colors[0]),('scrambled_bridge','Scrambled continuations',colors[1]),('bigram','Direct pair counts',colors[2])]:
    z=d[d.method==m].sort_values('n');ax.plot(z.n,z['mean'],'o-',label=label,color=c,ms=3);ax.fill_between(z.n,z.ci_low,z.ci_high,color=c,alpha=.14)
ax.set_xscale('log');ax.set_xticks([120,300,700,1500,4000],['120','300','700','1,500','4,000']);ax.xaxis.set_minor_formatter(NullFormatter());ax.set_ylim(.44,1.03);ax.set_xlabel('Training sentences');ax.set_ylabel('Unseen-combination AUC');ax.legend(loc='center right');panel(ax,'B','Shared continuations support generalization');save(fig,'Figure1')

ns=np.unique(np.geomspace(1,100000,100).astype(int));curves=[]
for n in ns:
    L=quad(lambda u:4*(1-u)**3*np.exp(betaln(4*u,4*(1-u)+n)-betaln(4*u,4*(1-u))),0,1,epsabs=1e-11)[0]
    curves.append(dict(n=n,fixed=-n*np.log(.8),persistent=-(betaln(.8,3.2+n)-betaln(.8,3.2)),shared=-np.log(L)))
e=pd.DataFrame(curves);e.to_csv(D/'figure_evidence.csv',index=False)
fig=plt.figure(figsize=(7.5,5.5),layout='constrained');grid=fig.add_gridspec(2,2);axs=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])]
ax=axs[0]
for col,label,c in [('fixed','Known rate',colors[0]),('persistent','Local unknown rate',colors[1]),('shared','Shared unknown mean',colors[2])]:ax.plot(e.n,e[col],label=label,color=c)
ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Observation occasions');ax.set_ylabel('Evidence, −log L');ax.legend(loc='upper left');panel(ax,'A','Dependence changes evidence growth')
ax=axs[1];z=pd.read_csv(D/'theory/diversity_likelihoods.csv')
for col,label,c in [('fixed','Known rate',colors[0]),('local_persistent','Local unknown rate',colors[1]),('shared_uncertain','Shared unknown mean',colors[2])]:ax.plot(z.contexts,z[col],'o-',color=c,label=label,ms=3)
ax.set_xlabel('Contexts (16 occasions in total)');ax.set_ylabel('Complete-absence probability');panel(ax,'B','Context refinement at fixed exposure')
ax=axs[2];z=pd.read_csv(D/'round6/joint_hierarchical_law.csv');z=z[(z.A==1)&(z.B==4)]
for n,g in z.groupby('n'):ax.plot(g.effective_scale,g.ratio_to_joint_asymptotic,'o-',ms=3,label=f'n = {n}')
ax.axhline(1,color='.5',ls='--',lw=.8);ax.set_xscale('log');ax.set_xlabel('Joint scale, C dₙ');ax.set_ylabel('Exact / asymptotic likelihood');ax.legend(loc='lower right',ncols=3);panel(ax,'C','Convergence on the joint scale');save(fig,'Figure2')

fig=plt.figure(figsize=(7.5,5.5),layout='constrained');grid=fig.add_gridspec(2,2);axs=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])]
ax=axs[0];z=pd.read_csv(D/'calibration_observation_models.csv')
for r,g in z.groupby('selection'):ax.plot(g.positive_probes,g.posterior,'o-',ms=3,label='Effective-rate probes' if r==1 else 'Scene labels, choice = .6')
ax.set_xlabel('Positive auxiliary observations / 12');ax.set_ylabel('Permission after 16 omissions');ax.legend(loc='upper right');panel(ax,'A','Positive experience calibrates absence')
ax=axs[1];z=pd.read_csv(D/'theory/reversal_independent.csv');ax.plot(z.n,z.posterior_hi,color=colors[0],label='Prior .9; use .30');ax.plot(z.n,z.posterior_lo,color=colors[1],label='Prior .6; use .04');ax.axvline(5.6727647,ls='--',color='.5',lw=.8);ax.set_xlabel('Target omissions');ax.set_ylabel('Posterior permission');ax.legend();panel(ax,'B','Initial support reverses after six omissions')
ax=axs[2];z=pd.read_csv(D/'theory/reversal_hierarchical.csv')
for C in [1,4,16]:
    g=z[z.C==C];ax.plot(g.exposures,g.post_high-g.post_low,'o-',ms=3,label=f'{C} context'+('s' if C>1 else ''))
ax.axhline(0,color='.5',ls='--',lw=.8);ax.set_xscale('log');ax.set_xlabel('Total observation occasions');ax.set_ylabel('High − low posterior permission');ax.legend(ncols=3);panel(ax,'C','Allocation shifts the hierarchical crossing');save(fig,'Figure3')

fig,axs=plt.subplots(1,2,figsize=(7.5,3.2),layout='constrained')
ax=axs[0];q=np.linspace(.21,1,250);ax.plot(q,.21/q,color=colors[0],lw=2);ax.scatter([.35],[.60],color=colors[1],s=35,zorder=3,label='Generating pair');ax.set_xlim(.18,1.02);ax.set_ylim(.18,1.02);ax.set_xlabel('Semantic opportunity q');ax.set_ylabel('Conditional choice r');ax.legend();panel(ax,'A','Equivalent occurrence probabilities: q r = .21')
ax=axs[1];z=pd.read_csv(D/'theory/q_r_recovery.csv')
for key,label,c in [('q_mae','Opportunity q (O observed)',colors[0]),('r_mae','Choice r (O observed)',colors[1]),('product_mae','Product qr (Y only)',colors[2])]:ax.plot(z.n,z[key],'o-',color=c,ms=3,label=label)
ax.set_xlabel('Observation occasions');ax.set_ylabel('Mean absolute error');ax.legend();panel(ax,'B','Scene labels separate opportunity and choice');save(fig,'Figure4')

fig,axs=plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
ax=axs[0];z=pd.read_csv(D/'round6/human_fingerprints.csv');z=z[z.contrast=='restriction'];points(ax,z,['E1 adult verbs','E2 adult verbs','E3 adult verbs','E4 adult nouns','E5 child nouns'],key='effect');ax.set_xlabel('Preemption − entrenchment (rating points)');panel(ax,'A','Meaning competition strengthens restriction')
ax=axs[1];z=pd.read_csv(D/'samara_summary.csv');z=z[z.comparison=='restricted/general']
for w,c,o in [('participant_equal',colors[0],-.07),('production_weighted',colors[1],.07)]:
    a=z[z.weighting==w].set_index('holdout').loc[['participant','experiment']].reset_index();x=a.gain.to_numpy();ax.errorbar(x,np.arange(2)+o,xerr=[x-a.lo.to_numpy(),a.hi.to_numpy()-x],fmt='o',color=c,capsize=2,label=w.replace('_',' '))
ax.set_yticks([0,1],['Participant held out','Experiment held out']);ax.invert_yaxis();ax.axvline(0,color='.5',ls='--',lw=.8);ax.set_xlabel('Added log score (nats / production)');ax.legend(loc='center left',frameon=False);panel(ax,'B','Restricted-item knowledge transfers across tasks');save(fig,'Figure5')

fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
ax=axs[0];f=pd.read_csv(D/'corpus/repaired_summary.csv');f=f[f.design=='LOFO'];c=pd.read_csv(D/'corpus/cross_corpus_weighting.csv');c=c[c.weighting=='token_weighted'];rows=[]
for _,z in f.iterrows():rows.append(dict(label='Family held out: '+z.role,gain=z.token_weighted,lo=z.token_family_lo,hi=z.token_family_hi))
for _,z in c.iterrows():rows.append(dict(label='Corpus held out: '+z.role,gain=z.gain,lo=z.lo,hi=z.hi))
z=pd.DataFrame(rows);points(ax,z,z.label);ax.set_xlabel('Source-variation gain (nats / noun token)');panel(ax,'A','Variation beyond lexical and syntactic controls')
ax=axs[1];z=pd.read_csv(D/'corpus/conditional_permutation.csv');z=z[z.statistic=='zero_cells'];x=np.arange(2);ax.bar(x-.17,z.observed,.32,color=colors[0],label='Observed');ax.bar(x+.17,z.null_mean,.32,color=colors[1],label='Conditional expectation');ax.errorbar(x+.17,z.null_mean,yerr=[z.null_mean-z.null_lo,z.null_hi-z.null_mean],fmt='none',color='black',capsize=3);ax.set_xticks(x,['Adult','Child']);ax.set_ylabel('Fully absent article cells');ax.legend();panel(ax,'B','Absence is concentrated across sources');save(fig,'Figure6')

fig,axs=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
ax=axs[0];z=pd.read_csv(D/'round6/bridge_rate_summary.csv').rename(columns={'gain_nats_token':'gain'});points(ax,z,['Adult input','Child speech']);ax.set_xlabel('Gain over pooled article rates (nats / token)');panel(ax,'A','Fine-grained use-rate transfer from continuations')
ax=axs[1];z=pd.read_csv(D/'ambridge_summary.csv');z=z[z.weighting=='verb_equal'];langs=['English','Hebrew','Hindi','Japanese','Kiche']
for model,c,o in [('semantics_plus_shrinkage/additive',colors[0],-.1),('published_network/additive',colors[1],.1)]:
    a=z[z.comparison==model].set_index('language').loc[langs];x=a.mean_gain.to_numpy();ax.errorbar(x,np.arange(5)+o,xerr=[x-a.lo.to_numpy(),a.hi.to_numpy()-x],fmt='o',color=c,capsize=2,ms=4,label='Lexical smoothing' if model.startswith('semantics') else 'Published softmax architecture')
ax.set_yticks(np.arange(5),['English','Hebrew','Hindi','Japanese',"K’iche’"]);ax.set_ylim(4.5,-1.5);ax.axvline(0,color='.5',ls='--',lw=.8);ax.set_xlabel('Gain over additive model (nats / judgment)');ax.legend(loc='upper right',frameon=False);panel(ax,'B','Language-dependent corpus-to-form contributions');save(fig,'Figure7')

fig,ax=plt.subplots(figsize=(6.5,3.2),layout='constrained');z=pd.read_csv(D/'round6/ordinal_cv_summary.csv');points(ax,z,['E1','E2','E3','E4','E5','Experiment-equal']);ax.set_xlabel('Added log score (nats / judgment)');ax.set_title('Broad shifts after condition-specific ordinal thresholds');save(fig,'FigureS1')
fig,axs=plt.subplots(1,2,figsize=(7.5,3),layout='constrained');d=pd.read_csv(D/'round6/opportunity_survival.csv')
for ax,role in zip(axs,['adult','child']):
    z=d[d.role==role];o=z.drop_duplicates('n').sort_values('n');ax.plot(o.n,o.observed,'o-',color=colors[0],label='Observed subset probability')
    for model,label,c in [('word_beta','Lexical Beta',colors[1]),('context_beta','Context model',colors[2])]:
        g=z[z.model==model].sort_values('n');ax.plot(g.n,g.predicted,'s--',label=label,color=c)
    ax.set_xlabel('Subset size');ax.set_ylabel('Zero-article probability');ax.set_title(role.capitalize());ax.legend()
save(fig,'FigureS2')
fig,ax=plt.subplots(figsize=(6.5,3),layout='constrained');z=pd.read_csv(D/'round6/order_permutation_summary.csv');x=np.arange(len(z));ax.bar(x,z.excess_nats_token,color=[colors[0],colors[1],colors[0],colors[1]]);ax.set_xticks(x,['Adult\nUnrestricted','Adult\nAge bins','Child\nUnrestricted','Child\nAge bins']);ax.set_ylabel('Score excess over permutation mean');ax.set_xlabel('Permutation scheme');
for i,(_,a) in enumerate(z.iterrows()):ax.text(i,a.excess_nats_token+.0001,f'p = {a.p_upper:.3f}',ha='center',fontsize=8)
ax.set_ylim(0,z.excess_nats_token.max()*1.25);save(fig,'FigureS3')
print('Rendered seven main and three supplementary figures')
