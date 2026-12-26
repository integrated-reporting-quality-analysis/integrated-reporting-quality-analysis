"""Exploratory unadjusted comparisons; uncertainty accounts for repeated company groups.
No confirmatory hypothesis tests or causal claims; individual intervals not multiplicity-adjusted.
"""
from pathlib import Path
import numpy as np,pandas as pd
from model import NORM,LENGTH
ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'data/final_dataset.csv')
cols=NORM+LENGTH
x=d[cols].to_numpy(float)
y=d.quality_label.to_numpy(int)
g=d.split_group.to_numpy()
groups=np.unique(g)
ix=[np.flatnonzero(g==v) for v in groups]
rng=np.random.default_rng(43)
mean0=x[y==0].mean(axis=0);mean1=x[y==1].mean(axis=0)
sd0=x[y==0].std(axis=0,ddof=1);sd1=x[y==1].std(axis=0,ddof=1)
n0=(y==0).sum();n1=(y==1).sum()
pooled=np.sqrt(((n0-1)*sd0**2+(n1-1)*sd1**2)/(n0+n1-2))
difs=[]
for _ in range(2000):
 i=np.concatenate([ix[k] for k in rng.integers(len(ix),size=len(ix))])
 if len(np.unique(y[i]))<2:continue
 difs.append(x[i][y[i]==1].mean(axis=0)-x[i][y[i]==0].mean(axis=0))
ci=np.quantile(np.asarray(difs),[.025,.975],axis=0)
out=pd.DataFrame({'feature':cols,'n_lower':n0,'n_higher':n1,'mean_lower':mean0,'mean_higher':mean1,'sd_lower':sd0,'sd_higher':sd1,'mean_difference_high_minus_lower':mean1-mean0,'standardised_mean_difference':np.divide(mean1-mean0,pooled,out=np.full_like(pooled,np.nan),where=pooled>0),'cluster_bootstrap_ci_low':ci[0],'cluster_bootstrap_ci_high':ci[1],'valid_bootstrap_replicates':len(difs)})
out.to_csv(ROOT/'results/feature_group_comparisons.csv',index=False)
print(out[['feature','mean_difference_high_minus_lower','standardised_mean_difference','cluster_bootstrap_ci_low','cluster_bootstrap_ci_high']].to_string(index=False))
