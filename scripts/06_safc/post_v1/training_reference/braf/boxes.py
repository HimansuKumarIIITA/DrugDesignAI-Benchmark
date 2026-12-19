"""Ligand-centred boxes for chain A, retaining both receptor protomers.
No docking scores, labels or downstream results are used to select a centre.
"""
from pathlib import Path
import csv, gzip, hashlib, os, sys
import numpy as np

os.chdir(Path(__file__).resolve().parent)
ligand = {'1UWH':'BAX', '2FB8':'215', '3SKC':'BR2'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def xyz(l):
    return np.array([float(l[i:i+8]) for i in (30,38,46)])

def chains(path):
    lines=[]
    prev=-1
    part=0
    for l in Path(path).read_text().splitlines(keepends=True):
        if l.startswith('ATOM  '):
            n=int(l[22:26])
            if n<prev: part+=1
            prev=n
            assert part<=1 and l[21]==' '
            l=l[:21]+'AB'[part]+l[22:]
        lines.append(l)
    assert part==1
    return lines

def ca(lines):
    return {(l[21], int(l[22:26])):(l[17:20],xyz(l)) for l in lines
            if l.startswith('ATOM  ') and l[12:16].strip()=='CA' and l[16] in ' A'}

def transform(p,q):
    u,s,vh=np.linalg.svd((p-p.mean(0)).T@(q-q.mean(0)))
    rot=u@np.diag([1.,1.,np.sign(np.linalg.det(u@vh))])@vh
    return lambda x:(x-p.mean(0))@rot+q.mean(0)

def process(r,historical):
    k=r['receptor_key']
    code=r['state_arm'].split('_')[-1]
    ref=Path('templates')/(code+'.pdb')
    xtal=ref.read_text().splitlines()
    prot=chains(r['pdb_path'])
    qt=chains(r['pdbqt_path'])
    ca_ref,ca_md,ca_qt=map(ca,[xtal,prot,qt])
    assert ca_ref.keys()==ca_md.keys()==ca_qt.keys(),k
    for key in ca_ref:
        assert ca_ref[key][0]==ca_md[key][0]==ca_qt[key][0],(k,key)
        assert np.allclose(ca_md[key][1],ca_qt[key][1],rtol=0,atol=.001),k
    lig=np.array([xyz(l) for l in xtal if l.startswith('HETATM') and l[21]=='A'
                  and l[17:20]==ligand[code] and l[16] in ' A' and l[76:78].strip()!='H'])
    assert len(lig)>=30
    # Use all pocket C-alpha atoms in residues within 8 A of the crystal ligand.
    sel=sorted({('A',int(l[22:26])) for l in xtal if l.startswith('ATOM  ') and
        l[21]=='A' and l[16] in ' A' and l[76:78].strip()!='H' and
        np.linalg.norm(lig-xyz(l),axis=1).min()<=8.0})
    assert len(sel)>=20
    p,q=[np.array([m[key][1] for key in sel]) for m in [ca_ref,ca_md]]
    fn=transform(p,q)
    rmsd=float(np.sqrt(np.mean(np.sum((fn(p)-q)**2,axis=1))))
    mapped=fn(lig)
    center=mapped.mean(axis=0)
    extent=float(abs(mapped-center).max())
    old=np.array([float(r['box_c'+a]) for a in 'xyz'])
    d_old=float(np.linalg.norm(center-old))
    d_train=float(np.linalg.norm(center-historical[k]))
    print(k,len(sel),round(rmsd,2),round(extent,2),round(d_old,2),round(d_train,2),flush=True)
    assert rmsd<3.0 and extent<11.0
    dest=Path('receptors')/r['state_arm']
    dest.mkdir(exist_ok=True,parents=True)
    for col,lines in [('pdb_path',prot),('pdbqt_path',qt)]:
        target=dest/Path(r[col]).name
        target.write_text(''.join(lines))
        r[col]=str(target)
        r[col+'_sha256']=sha(target)
    for a,x in zip('xyz',center):
        r['old_c'+a]=r['box_c'+a]
        r['box_c'+a]=f'{x:.3f}'
    return dict(r,template=code,template_sha256=sha(ref),chain='A',ligand=ligand[code],
                ca_count=len(sel),ca_rmsd_A=f'{rmsd:.4f}',ligand_max_axis_A=f'{extent:.4f}',
                manifest_shift_A=f'{d_old:.4f}',historical_train_shift_A=f'{d_train:.4f}',
                align_residues=' '.join(str(key[1]) for key in sel))

if __name__=='__main__':
    if Path('poses').exists():raise SystemExit('Do not change receptors in a live run')
    historical={}
    with gzip.open(sys.argv[1],'rt') as f:
        for r in csv.DictReader(f):
            k=r['state_arm']+'__'+r['receptor']
            value=tuple(float(r['box_c'+a]) for a in 'xyz')
            assert historical.setdefault(k,value)==value
    with open('receptors.csv') as f:
        rows=[process(r,historical) for r in csv.DictReader(f)]
    assert len(rows)==50
    with open('boxes.tmp','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path('boxes.tmp').replace('boxes.csv')
