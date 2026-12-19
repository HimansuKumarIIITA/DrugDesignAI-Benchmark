"""Paired fixed-prediction inference for SAFC revision; no threshold or fold tuning."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json,hashlib,tempfile,sys
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, balanced_accuracy_score
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
N=10000
SEED=20261219
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok,what):
    if not ok:raise ValueError(str(what))

def read(p):
    return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')

def checked_source(folder,pin):
    folder=ROOT/folder/'results'
    check(sha(folder/'summary.json')==pin,folder)
    meta=json.loads((folder/'summary.json').read_text())
    check(meta['status']=='complete' and meta['encoder']['checkpoint_profile']=='leadopt',folder)
    for key,h in meta['output_sha256'].items():check(sha(folder/key)==h,key)
    return folder,meta

def ranking(y,x,weights,threshold=True):
    # Each row: counts per ligand, from a bootstrap sample of whole scaffolds.
    # Collapse score ties *before* taking cumulative totals for ROC-AUC and AP.
    ix=np.argsort(-x,kind='stable')
    start=np.r_[0,np.flatnonzero(np.diff(x[ix]))+1]
    w=weights[:,ix]
    pos=np.add.reduceat(w*y[ix],start,axis=1)
    neg=np.add.reduceat(w*(1-y[ix]),start,axis=1)
    tp=pos.cumsum(axis=1)
    fp=neg.cumsum(axis=1)
    P=tp[:,-1];Q=fp[:,-1]
    check(np.all(P*Q>0),'bootstrap sample lacks one class')
    auc=((tp-.5*pos)*neg).sum(axis=1)/(P*Q)
    precision=tp/np.maximum(1,tp+fp)
    ap=(precision*pos).sum(axis=1)/P
    out={'roc_auc':auc,'average_precision':ap}
    if threshold:
        hits=x[ix][start]>=.5
        t=pos[:,hits].sum(axis=1)/P
        s=1-neg[:,hits].sum(axis=1)/Q
        out.update(balanced_accuracy=(s+t)*.5,sensitivity=t,specificity=s)
    return out

def ci(values):
    lo,hi=np.quantile(values,[.025,.975])
    return dict(lower=lo,upper=hi)

def cohort(name,df,models,comparisons,seed):
    y=df.label.to_numpy(dtype=np.int32)
    unique,group=np.unique(df.scaffold,return_inverse=True)
    k=len(unique)
    check(set(y)=={0,1} and not (df.scaffold=='').any(),name)
    check({'BRAF':943,'TNIK-development':188}.get(name,k)==k,'scaffold count')
    hold=name=='TNIK-assay'
    rng=np.random.default_rng(seed)
    res={m:{} for m in models}
    for offset in range(0,N,100):
        batch=min(100,N-offset)
        if hold:
            w=np.zeros((batch,len(y)),dtype=np.int32)
            for label in [0,1]:
                ids=np.flatnonzero(y==label)
                w[:,ids]=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=batch)
        else:
            w=rng.multinomial(k,np.ones(k)/k,size=batch)[:,group].astype(np.int32)
        if not offset:w=np.vstack((np.ones(len(y),dtype=np.int32),w))
        for m,x in models.items():
            v=ranking(y,x,w,not m.startswith('vina_'))
            for stat,values in v.items():res[m].setdefault(stat,[]).append(values)
    for m,x in models.items():
        check(np.isfinite(x).all(),m)
        for stat,arr in res[m].items():
            point,*rest=np.concatenate(arr)
            res[m][stat]=np.asarray([point,*rest])
            fn={'roc_auc':roc_auc_score,'average_precision':average_precision_score,
                'balanced_accuracy':balanced_accuracy_score}.get(stat)
            if fn:check(abs(point-fn(y,x>=.5 if stat=='balanced_accuracy' else x))<1e-12,(m,stat))
            row=dict(cohort=name,method=m,metric=stat,n=len(y),positive=int(y.sum()),groups=k,
                estimate=point,**ci(rest))
            if hold and stat in ('sensitivity','specificity'):
                # Three controls, do not report a collapsed bootstrap interval for specificity.
                c=int(stat=='sensitivity')
                interval=binomtest(int(((x[y==c]>=.5)==c).sum()),int((y==c).sum())).proportion_ci()
                row.update(lower=interval.low,upper=interval.high)
            scores.append(row)
    for a,b in comparisons:
        for metric in res[a]:
            if metric not in res[b]:continue
            values=res[a][metric]-res[b][metric]
            d,r=values[0],values[1:]
            row=dict(cohort=name,method=a,reference=b,metric=metric,estimate=d,**ci(r))
            if name=='BRAF' and metric=='roc_auc':
                row['p_centered']=(1+int((np.abs(r-d)>=abs(d)).sum()))/(1+N)
            differences.append(row)
    return res

def comparisons_adjust():
    rows=sorted((r for r in differences if 'p_centered' in r),key=lambda x:x['p_centered'])
    last=0
    for j,r in enumerate(rows):
        last=max(last,min(1,(len(rows)-j)*r['p_centered']))
        r['p_holm']=last
    return len(rows)

def selftest():
    y=np.array([1,0,1,0,1,0,0])
    x=np.array([.4,.4,.3,.3,.7,.7,.1])
    counts=np.array([[1,1,0,2,1,0,1],[2,1,2,1,2,1,0],[1,1,1,1,1,1,1]])
    got=ranking(y,x,counts)
    for k,w in enumerate(counts):
        I=np.repeat(np.arange(len(y)),w)
        check(abs(roc_auc_score(y[I],x[I])-got['roc_auc'][k])<1e-12,'AUC test')
        check(abs(average_precision_score(y[I],x[I])-got['average_precision'][k])<1e-12,'AP test')
        check(abs(balanced_accuracy_score(y[I],x[I]>=.5)-got['balanced_accuracy'][k])<1e-12,'BAcc test')

scores=[]
differences=[]
def main():
    selftest()
    if sys.argv[1:]==['--test']:return print('PASS ties and bootstrap weights')
    dest=HERE/'results'
    check(not dest.exists(),'existing stats results')
    os.umask(0o077)
    b,bm=checked_source('braf_model','f31543387d975e313838a629ab4077f0ce40de6a9ad2448e9d09592790baef60')
    a=ROOT/'ablation/results'
    base=read(b/'oof_predictions.csv')
    ab=read(a/'oof.csv')
    check(len(base)==len(ab)==2570 and set(base.ligand_id)==set(ab.ligand_id),'BRAF IDs')
    df=base.merge(ab,on='ligand_id',validate='one_to_one')
    check(np.allclose(df.oof_probability,df.full_50,rtol=0,atol=1e-7),'re-fit')
    methods=['ecfp4_lr','ecfp4_rf','dnn_fp','dnn_fp_vina','single_3skc','state_3skc','mixed_10']
    preds={k:df[k].values for k in methods}
    preds.update(safc=df.oof_probability.values,vina_mean=-df.vina_ensemble_mean.values,
                 vina_best=-df.vina_ensemble_best.values)
    comparisons=[('safc',k) for k in methods+['vina_best','vina_mean']]
    comparisons.extend([('mixed_10','state_3skc'),('dnn_fp_vina','dnn_fp')])
    res=cohort('BRAF',df,preds,comparisons,SEED)

    for m,orig in [('safc','safc_equiscore_tl'),('ecfp4_lr','ecfp4_lr'),('ecfp4_rf','ecfp4_rf'),
                   ('vina_mean','negated_mean_vina'),('vina_best','negated_best_vina')]:
        for stat,v in res[m].items():
            check(abs(bm['metrics']['oof'][orig][stat]-v[0])<1e-10,(m,stat))
    count=comparisons_adjust()
    check(count==11,count)
    work=Path(tempfile.mkdtemp(dir=HERE,prefix='.new-'))
    table=pd.DataFrame(scores)
    table['interval']='scaffold percentile'
    table.to_csv(work/'performance.csv',index=False)
    diff=pd.DataFrame(differences)
    diff.to_csv(work/'paired.csv',index=False)
    frame=df[['ligand_id','label','scaffold']].copy()
    for k,v in preds.items():frame[k]=v
    frame.to_csv(work/'braf_scores.csv',index=False)
    summary=dict(n_boot=N,seed=SEED,holm_auc_contrasts=count,
        conditional='Fixed predictions; no refit; pair by shared resamples; 95% percentile intervals.',
        braf_auc_p='Two-sided centered bootstrap, add-one correction; Holm across 11 exploratory BRAF contrasts',
        sources={str(p.relative_to(ROOT)):sha(p) for p in [b/'summary.json',a/'oof.csv',Path(__file__)]},
        outputs={f.name:sha(f) for f in work.iterdir()})
    (work/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    work.rename(dest)
    print(table[table.metric=='roc_auc'].to_string(index=False))
    print(diff[diff.metric=='roc_auc'].to_string(index=False))

if __name__=='__main__':main()
