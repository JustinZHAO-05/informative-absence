"""Visualize theory and real archival design-level evidence; one chart per figure."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];res=root/'results';figs=root/'figures';figs.mkdir(exist_ok=True)

def emit(fig,stem):
 fig.tight_layout()
 fig.savefig(figs/(stem+'.pdf'),bbox_inches='tight')
 fig.savefig(figs/(stem+'.png'),dpi=220,bbox_inches='tight')
 plt.close(fig)

p=pd.read_csv(res/'diversity_likelihoods.csv')
fig,ax=plt.subplots(figsize=(7.5,4.4))
for c,lab in [('fixed','Independent known opportunities'),('local_persistent','Independent contexts, uncertain local rates'),('shared_uncertain','Persistent contexts, uncertain shared mean')]:
 ax.plot(p.contexts,p[c],marker='o',label=lab)
ax.set(xlabel='Number of contexts (16 observations total)',ylabel='Probability of complete absence',title='Opportunity dependence changes the meaning of identical absence counts')
ax.set_xticks(p.contexts);ax.legend(fontsize=8)
emit(fig,'F01_fixed_total_contexts')

p=pd.read_csv(res/'reversal_independent.csv')
fig,ax=plt.subplots(figsize=(7.1,4.3))
ax.plot(p.n,p.posterior_hi,label='Initially stronger structural support (prior .90; use .30)')
ax.plot(p.n,p.posterior_lo,label='Initially weaker support (prior .60; use .04)')
ax.axvline(5.672764723352742,linestyle='--',linewidth=1,label='Posterior-order crossing')
ax.set(xlabel='Semantically relevant nonoccurrences',ylabel='Posterior structural permission',title='Stronger prior structure can generate stronger subsequent restriction')
ax.legend(fontsize=8)
emit(fig,'F02_structure_support_reversal')

p=pd.read_csv(res/'calibration.csv').query('probes==12')
fig,ax=plt.subplots(figsize=(7.3,4.5))
ax.plot(p.positive_probes,p.posterior_permission,marker='o',label='Posterior permission after 16 absences (4 contexts)')
ax.set(xlabel='Positive external opportunity probes (out of 12)',ylabel='Posterior permission',title='Independent positive evidence calibrates the weight of later absence')
ax.set_ylim(0,.74);ax.legend(fontsize=9)
emit(fig,'F03_positive_opportunity_calibration')

p=pd.read_csv(res/'reversal_hierarchical.csv')
fig,ax=plt.subplots(figsize=(7.1,4.3))
for C in [1,2,4,8,16]:
 z=p[p.C==C]
 ax.plot(z.exposures,z.post_high-z.post_low,marker='o',label=f'{C} contexts')
ax.axhline(0,linestyle='--',linewidth=1)
ax.set_xscale('log',base=2)
ax.set(xlabel='Total missing-form observations',ylabel='High minus low structural posterior',title='Hierarchical expectation reversals depend on context diversity')
ax.legend(fontsize=9)
emit(fig,'F04_hierarchical_reversal')

p=pd.read_csv(res/'q_r_recovery.csv')
fig,ax=plt.subplots(figsize=(7.1,4.3))
ax.plot(p.n,p.q_mae,marker='o',label='Semantic opportunity q (observed O)')
ax.plot(p.n,p.r_mae,marker='o',label='Selection probability r (observed O)')
ax.plot(p.n,p.product_mae,marker='o',label='Occurrence probability q×r (Y only)')
ax.set(xlabel='Number of generative observations',ylabel='Mean absolute error (4,000 simulations)',title='Observing semantic opportunities separates two latent mechanisms')
ax.legend(fontsize=8)
emit(fig,'F05_identifiability_with_opportunity_labels')

p=pd.read_csv(res/'samara_training_design_metadata.csv');
fig,ax=plt.subplots(figsize=(6.7,4.2))
ax.bar(p.experiment,p.restricted_train_per_word)
ax.set(xlabel='Artificial-language experiment',ylabel='Competing constructions per restricted word',title='Training dose varies between studies, not within an experiment')
for i,row in p.iterrows():ax.text(i,row.restricted_train_per_word+2,f'{row.restricted_train_per_word}',ha='center',fontsize=9)
ax.set_ylim(0,150)
emit(fig,'F06_samara_training_dose')
print('FIGURES',len(list(figs.glob('*.pdf'))))
