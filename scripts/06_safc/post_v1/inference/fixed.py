"""Fixed-panel sensitivity: resample shared scaffolds, not five panels as replicates."""
from paired import HERE,ROOT,sha,read,check,ci,ranking,N,SEED,np,pd,json

a=ROOT/'ablation/fixed'
meta=json.loads((a/'summary.json').read_text())
base=read(HERE/'results/braf_scores.csv')
df=base[['ligand_id','label','scaffold','state_3skc']].merge(read(a/'oof.csv'),
         on='ligand_id',validate='one_to_one')
check(len(df)==2570 and np.array_equal(df.state_3skc_x,df.state_3skc_y),'data')
y=df.label.to_numpy(dtype=np.int32)
k,g=np.unique(df.scaffold,return_inverse=True)
check(len(k)==943,'scaffolds')
rng=np.random.default_rng(SEED)
rows=[]
for offset in range(0,N,100):
    w=rng.multinomial(len(k),np.ones(len(k))/len(k),size=100)[:,g].astype(np.int32)
    if offset==0:w=np.vstack((np.ones(len(y),dtype=np.int32),w))
    comp=ranking(y,df.state_3skc_x.values,w)
    vals=[ranking(y,df[f'draw_{j}'].values,w) for j in range(5)]
    for stat in ('roc_auc','balanced_accuracy','average_precision'):
        arr=np.stack([v[stat]-comp[stat] for v in vals])
        if offset==0:check(np.allclose(arr[:,0],read(a/'contrasts.csv')['delta_'+stat],atol=1e-12),stat)
        rows.append(pd.DataFrame(dict(metric=stat,delta=arr.mean(axis=0))))
out=[]
for metric,rows in pd.concat(rows).groupby('metric'):
    d=rows.delta.values
    check(len(d)==N+1,'count')
    out.append(dict(metric=metric,delta_mixed_minus_3skc=d[0],**ci(d[1:]),N=N,
                scores_sha256=sha(a/'oof.csv')))
print(pd.DataFrame(out).to_string(index=False))
pd.DataFrame(out).to_csv(HERE/'sensitivity.csv',index=False,mode='x')
