"""Plot measured transfer against the diagnostic, coloring the held-out series."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

root=Path(__file__).resolve().parents[1]
with (root/'derived'/'configurations.csv').open() as f:
    data=list(csv.DictReader(f))
assert len(data)==87
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':7.5,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#95a5b2',
                     'axes.labelcolor':'#263e56','xtick.color':'#375168','ytick.color':'#375168'})
fig,axes=plt.subplots(1,3,figsize=(7.05,2.56))
series=['Objective','Supply','Public','Multi','Compression']
for ax,t,title in zip(axes,['sleepedf','tusl','erpcore_p3'],['A   Sleep staging','B   EEG slowing','C   P300']):
    x=np.array([float(r['state']) for r in data])
    y=np.array([float(r[t]) for r in data])
    ax.grid(axis='y',color='#e0e8ef',lw=.6)
    ax.set_axisbelow(True)
    for j,g in enumerate(series):
        mask=[r['series']==g for r in data]
        ax.scatter(x[mask],y[mask],s=13,color=['#92559d','#d8782f','#158483','#224e8c','#646e76'][j],
                   marker=['^','o','s','D','v'][j],label=['Objective screen','Data supply','TUH','Multi-site','Compression'][j],
                   linewidths=.26,edgecolors='white',alpha=.86)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=8.5,color='#213a56',pad=9)
    ax.text(1,1.06,r'$\rho$ = %.2f'%spearmanr(x,y).statistic,ha='right',transform=ax.transAxes,fontsize=7)
    ax.set_xlabel('State sensitivity')
    ax.set_ylabel('Trial AUROC' if t=='erpcore_p3' else 'Balanced accuracy (%)')
    ax.tick_params(length=2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,handletextpad=.2,columnspacing=1.5)
fig.subplots_adjust(left=.065,right=.988,bottom=.305,top=.86,wspace=.39)
fig.savefig(root/'figures'/'screening.pdf',metadata={'CreationDate':None})
