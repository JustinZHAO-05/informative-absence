from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
j=json.loads((p/'paired_judgment_production.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(8,3.45),sharex=True,sharey=True)
for ax,(name,dat) in zip(axs,j['curves'].items()):
    color={'entrenchment':'#23679b','preemption':'#b97010'}[name]
    xy=np.array(dat['curves']); bins=dat['bins']; support=[b['rating'] for b in bins if b['n']>=10];lo,hi=min(support),max(support)
    ax.plot(xy[:,0],xy[:,1],linestyle=':',color=color,lw=2.2,zorder=2)
    xx=np.linspace(lo,hi,100);ax.plot(xx,np.interp(xx,xy[:,0],xy[:,1]),color=color,lw=2.2,zorder=3)
    for b in bins:
        ax.scatter(b['rating'],b['choice'],s=25+1.15*b['n'],facecolor='white',edgecolor=color,linewidth=1.6,zorder=4)
        dy=9 if b['choice']<.87 else -15
        if b['rating']>4.65: dx=-7; ha='right'
        else: dx=3;ha='left'
        ax.annotate(f"n={b['n']}",(b['rating'],b['choice']),xytext=(dx,dy),textcoords='offset points',fontsize=8,ha=ha,color='#374151')
    ax.set(xlim=(.88,5.12),ylim=(-.045,1.055),xticks=[1,2,3,4,5],yticks=[0,.25,.5,.75,1],title=f"{name.capitalize()}  (N = {dat['n']})",xlabel='Mean acceptability of restricted combinations')
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].set_ylabel('Proportion of restricted productions')
fig.legend(handles=[Line2D([0],[0],marker='o',mfc='white',mec='#374151',linestyle='',label='Observed bin mean'),Line2D([0],[0],color='#374151',lw=2,label='Standardized held-out prediction'),Line2D([0],[0],color='#374151',lw=2,ls=':',label='Sparse-support range')],loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False,fontsize=8.5)
fig.subplots_adjust(left=.115,right=.98,top=.87,bottom=.24,wspace=.19)
fig.savefig(p.parent/'FigureS2.pdf',bbox_inches='tight',pad_inches=.08)
