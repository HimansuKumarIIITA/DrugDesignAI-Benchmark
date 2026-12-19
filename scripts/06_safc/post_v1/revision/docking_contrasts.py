"""Paired exploratory post-hoc tests on the 65 common targets, using the revised Fig. 5a table."""
from pathlib import Path
import numpy as np
import pandas as pd
import itertools
from scipy.stats import wilcoxon

h=Path(__file__).resolve().parent/'fig5a'
a=pd.read_csv(h/'targets.csv',index_col=0,float_precision='round_trip')
assert a.shape==(65,12) and not a.isna().any().any()
rows=[]
ix=np.random.default_rng(20261219).integers(65,size=(10000,65))
for i,j in itertools.combinations(a.columns,2):
    d=(a[i]-a[j]).to_numpy()
    x=wilcoxon(np.round(d,12),zero_method='wilcox',correction=False,alternative='two-sided',method='approx')
    low,high=np.quantile(np.median(d[ix],axis=1),[.025,.975])
    rows.append(dict(first=i,second=j,n=len(d),median_difference=np.median(d),lower=low,upper=high,
        n_positive=int((d>1e-12).sum()),n_negative=int((d< -1e-12).sum()),W=x.statistic,p=x.pvalue))
out=pd.DataFrame(rows)
assert len(out)==66
o=np.argsort(out.p.values)
out.loc[o,'p_holm']=np.minimum(1,np.maximum.accumulate(out.p.values[o]*np.arange(66,0,-1)))
out.to_csv(h/'paired.csv',index=False,mode='x')
print(out.iloc[:2].to_string(index=False))
print('Holm <0.05',int((out.p_holm<.05).sum()))
