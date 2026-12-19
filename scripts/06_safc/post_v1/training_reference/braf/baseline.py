"""Freeze BRAF scaffold folds and fit ligand-only baselines before any pose scoring."""
import os, sys, csv, json, hashlib, tempfile, warnings
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT.parent/'encoder/source/scripts/06_safc/equiscore_tl'))
from train_transfer_head import scaffold_folds, _scaffold, _metrics
from common import require_reference_runtime,load_config
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
import numpy as np
warnings.simplefilter('error',ConvergenceWarning)

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def write(f,rows):
    with f.open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run():
    require_reference_runtime(load_config()[0])
    file='inputs/train.csv'
    assert sha(file)==json.load(open('source.json'))['files'][file]
    data=list(csv.DictReader(open(file)))
    ids=np.array([r['inchikey'] for r in data])
    assert len(set(ids))==len(ids)==2570
    smiles=np.array([r['smiles_canon'] for r in data])
    y=np.array([int(r['label']) for r in data])
    assert y.sum()==2272
    sf=np.array([_scaffold(s,k) for s,k in zip(smiles,ids)])
    fp=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True)
    x=np.stack([fp.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in smiles])
    out=Path('ligand_reference')
    if out.exists():raise FileExistsError(out)
    stage=Path(tempfile.mkdtemp(dir='.',prefix='.baseline-'))
    oof=np.full((len(ids),5,2),np.nan)
    folds=[]
    scores=[]
    for rep in range(5):
        groups=scaffold_folds(ids,smiles,y,5,42+rep)
        for fold,va in enumerate(groups):
            tr=np.concatenate([g for i,g in enumerate(groups) if i!=fold])
            assert not set(sf[va])&set(sf[tr])
            assert not set(k[:14] for k in ids[va])&set(k[:14] for k in ids[tr])
            assert len(np.unique(y[va]))==len(np.unique(y[tr]))==2
            seed=42+rep*1000+fold
            for idx in va:
                folds.append(dict(repeat=rep,fold=fold,model_seed=seed,inchikey=ids[idx],
                                  label=y[idx],scaffold=sf[idx]))
            models=[LogisticRegression(C=1.0,solver='lbfgs',max_iter=2000,tol=1e-6,random_state=seed),
                    RandomForestClassifier(n_estimators=500,n_jobs=4,random_state=seed,max_features='sqrt')]
            for j,model in enumerate(models):
                model.fit(x[tr],y[tr])
                assert np.isnan(oof[va,rep,j]).all()
                v=model.predict_proba(x[va])[:,1]
                oof[va,rep,j]=v
                scores.append(dict(repeat=rep,fold=fold,method=['LR','RF'][j],n=len(va),
                                   n_neg=int((y[va]==0).sum()),**_metrics(y[va],v,.5)))
            print('OOF',rep,fold,len(va),flush=True)

    assert np.isfinite(oof).all() and len(folds)==12850
    write(stage/'folds.csv',folds)
    write(stage/'fold_metrics.csv',scores)
    np.savez_compressed(stage/'predictions.npz',oof=oof,inchikey=ids,labels=y,scaffold=sf)
    write(stage/'oof.csv',[dict(inchikey=k,label=y[i],scaffold=sf[i],ecfp4_lr=p[0],ecfp4_rf=p[1])
                           for i,(k,p) in enumerate(zip(ids,oof.mean(axis=1)))])
    meta=dict(n=len(ids),n_scaffolds=len(set(sf)),source_sha256=sha(file),code_sha256=sha(__file__),
              rdkit=rdBase.rdkitVersion,fingerprint="Morgan radius 2 2048 bits chirality",
              evaluation='5 scaffold folds x 5 repeats, mean of 5 OOF probabilities per compound, threshold 0.5',
              output_sha256={f.name:sha(f) for f in stage.iterdir()})
    for j,name in enumerate(['LR','RF']):
        meta[name]=_metrics(y,oof[:,:,j].mean(axis=1),0.5)
    (stage/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    stage.rename(out)
    print(meta,flush=True)

if __name__=='__main__':run()
