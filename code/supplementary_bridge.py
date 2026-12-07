"""Render the retained continuation-noise intervention and separation margin."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];D=R/'results/scb';F=R/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(7.5,3.2),layout='constrained')
d=pd.read_csv(D/'synthetic_context_bridge_summary.csv');d=d[d.n==4000]
for name,label,c in [('bridge','Shared-context bridge','#2364AA'),('scrambled_bridge','Scrambled continuations','#E08B36')]:
    z=d[d.method==name].sort_values('noise');axs[0].plot(z.noise,z['mean'],'o-',color=c,label=label);axs[0].fill_between(z.noise,z.ci_low,z.ci_high,color=c,alpha=.13)
axs[0].axhline(.5,color='.6',ls='--',lw=.7);axs[0].set_xlabel('Continuation noise');axs[0].set_ylabel('Unseen-combination AUC');axs[0].set_title('A  Continuation-noise intervention',loc='left',fontsize=10);axs[0].legend(loc='center left');axs[0].set_ylim(.43,1.04)
d=pd.read_csv(D/'theory_verification.csv');g=d.groupby('eps').agg(mean=('observed_gap','mean'),sd=('observed_gap','std'),analytic=('analytic_gap','mean')).reset_index()
axs[1].plot(g.eps,g.analytic,'-',color='#389586',label='Analytic margin');axs[1].errorbar(g.eps,g['mean'],yerr=g.sd,fmt='o',color='#2364AA',capsize=3,label='Generated grammars (mean ± SD)');axs[1].set_xlabel('Continuation noise');axs[1].set_ylabel('Within − between category margin');axs[1].set_title('B  Predictive separation margin',loc='left',fontsize=10);axs[1].legend()
for ax in axs:ax.grid(alpha=.15)
fig.savefig(F/'FigureS4.pdf',bbox_inches='tight');fig.savefig(F/'FigureS4.png',dpi=200,bbox_inches='tight');plt.close(fig)
