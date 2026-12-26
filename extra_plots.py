"""Generate the two additional sample diagnostics."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'
d=pd.read_csv(R/'sector_coverage.csv').set_index('broad_sector')
q=d[['lower_ranked','high_ranked']].rename(columns={'lower_ranked':'Lower-ranked','high_ranked':'High-ranked'})
fig,ax=plt.subplots(figsize=(9,5.5));q.plot.barh(ax=ax,color=['#d79739','#287c8e'])
ax.set(xlabel='Number of retained reports',ylabel='',title='Retained reports by broad sector and EY rank');ax.legend(frameon=False)
for bar in ax.containers:ax.bar_label(bar,fontsize=8,padding=2)
ax.set_xlim(0,q.to_numpy().max()+6);fig.tight_layout();fig.savefig(R/'fig6_sector_coverage.png',dpi=220);plt.close(fig)
d=pd.read_csv(R/'availability_by_year_label.csv').groupby('quality_label')[['ranking_rows','retained']].sum()
d.index=['Lower-ranked','High-ranked'];d['Not retained']=d.ranking_rows-d.retained
q=d[['retained','Not retained']].rename(columns={'retained':'Retained'})
fig,ax=plt.subplots(figsize=(7,4));q.plot.bar(ax=ax,stacked=True,color=['#287c8e','#d9d9d9'])
ax.set(xlabel='',ylabel='Number of ranking entries',title='Retention from the transcribed EY ranking frame');ax.set_xticklabels(q.index,rotation=0)
for bar in ax.containers:ax.bar_label(bar,label_type='center',fontsize=10)
ax.legend(frameon=False);fig.tight_layout();fig.savefig(R/'fig7_sample_retention.png',dpi=220);plt.close(fig)
