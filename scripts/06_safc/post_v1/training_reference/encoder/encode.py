"""Stream local SAFC revision poses into checked, per-shard LeadOpt NPZ files.

No docking, head training, score selection or publication here. This is a
local sharded runner, NOT a substitute for canonical completed-run provenance.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["DGLBACKEND"] = "pytorch"
os.environ["GIT_OPTIONAL_LOCKS"] = "0"
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SAFC = ROOT.parent.parent
SOURCE = BASE / "source"
sys.path.insert(0, str(SOURCE / "scripts/06_safc/equiscore_tl"))
import numpy as np
import common
import prepare_complexes as prep
import extract_embeddings as ext
from topology import map_first_pose

sha = common.sha256_file


def checked_source():
    cfg, path = common.load_config()
    common.require_reference_device(cfg, "cpu")
    common.require_reference_runtime(cfg)
    upstream, checkpoint = common.verify_upstream(cfg, "leadopt")
    smoke = SOURCE / cfg["runtime"]["result_dir"] / "smoke/leadopt.json"
    contract = json.loads(smoke.read_text())
    provenance = common.provenance(cfg, path, checkpoint)
    for key in ("adapter_source_sha256", "upstream_revision", "checkpoint_sha256",
                "checkpoint_profile", "config_sha256", "runtime_versions"):
        if provenance[key] != contract[key]:
            raise RuntimeError("Run official smoke test again; mismatch " + key)
    if not contract.get("golden_reference_validated"):
        raise RuntimeError("Missing validated official golden reference")
    provenance.update(runner_sha256=sha(Path(__file__)), topology_sha256=sha(BASE/"topology.py"),
                      smoke_sha256=sha(smoke), paper_revision="fd68209dce4e48cff91919aa27a28e5fb669b9e9",
                      mode="local_batch_revision", device="cpu", batch_size=16,
                      embedding_hook="EquiScore.MLP_layer.forward_pre_hook",
                      official_classifier_probability_is_diagnostic_only=True)
    return cfg, upstream, checkpoint, provenance


def initialize():
    global cfg, graph_class, ifp, model, capture, torch
    cfg, upstream, spec, _ = checked_source()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ext._install_dgl_compatibility()
    graph_class = ext._load_dataset_class(upstream)
    ifp = ext._load_ifp_function(upstream)
    model = ext._load_model(cfg, upstream, spec, "cpu")
    capture = {}
    def capture_embedding(module, inputs):
        capture["value"] = inputs[0].detach()
    model.MLP_layer.register_forward_pre_hook(capture_embedding)


def encode(rows):
    failures = []
    samples = []
    records = []
    with tempfile.TemporaryDirectory(prefix="safc-cpu-") as folder:
        cache = [str(Path(folder)/f"{i:04d}.pkl") for i in range(len(rows))]
        ds = graph_class(cache, common.equiscore_namespace(cfg), data_dir="", debug=False)
        for i, row in enumerate(rows):
            try:
                stage = "topology"
                ligand, drift, vina = map_first_pose(row)
                stage = "pocket"
                pocket = prep._extract_pocket(row["receptor_pdb"], ligand,
                                              cfg["preprocessing"]["pocket_cutoff_angstrom"])
                p = Path(cache[i])
                with p.open("xb") as f:
                    pickle.dump((ligand, pocket), f, protocol=pickle.HIGHEST_PROTOCOL)
                stage = "ifp"
                dist, contacts = ext._geometric_contact_qc(p, cfg["encoder"]["geometric_cutoff_angstrom"])
                pairs, unique = ext._write_official_ifp_cache(p, ifp, cfg["preprocessing"]["zero_ifp_policy"])
                stage = "graph"
                sample = ds[i]
                if sample is None:
                    raise RuntimeError("Official dataset rejected graph")
                records.append(dict(complex_ids=row["complex_id"], ligand_ids=row["ligand_id"],
                    receptor_ids=row["receptor_id"], state_arms=row["state_arm"], subsets=row["subset"],
                    inchi_keys=row["inchi_key"], pose_sha256=row["pose_pdbqt_sha256"],
                    ligand_pdbqt_sha256=row["ligand_pdbqt_sha256"],
                    ligand_sdf_sha256=row.get("ligand_sdf_sha256",""),
                    receptor_sha256=row["receptor_pdb_sha256"], vina_scores=vina,
                    covalent_max_delta_angstrom=drift, ifp_interaction_counts=pairs,
                    ifp_unique_atom_pair_counts=unique, minimum_ligand_pocket_distances=dist,
                    geometric_cross_edge_counts=contacts, ligand_atoms=ligand.GetNumAtoms(),
                    pocket_atoms=pocket.GetNumAtoms()))
                samples.append(sample)
            except Exception as e:
                failures.append(dict(complex_id=row["complex_id"], stage=stage, error=repr(e)[:800]))
        values, probs = [], []
        for i in range(0, len(samples), 16):
            sub = samples[i:i+16]
            g, full, _ = ds.collate(sub)
            capture.clear()
            with torch.inference_mode():
                logits = model(g.to("cpu"), full.to("cpu"))
            batch = capture["value"].numpy().astype(np.float32)
            score = torch.softmax(logits, dim=1)[:, 1].numpy().astype(np.float32)
            if batch.shape != (len(sub), 128) or tuple(logits.shape) != (len(sub), 2):
                raise RuntimeError("Bad official encoder dimensions")
            if not np.isfinite(batch).all() or not np.isfinite(score).all():
                raise RuntimeError("Non-finite output")
            values.append(batch)
            probs.append(score)
    arrays = {k:np.asarray([item[k] for item in records]) for k in (records[0] if records else {})}
    arrays["embeddings"] = np.vstack(values) if values else np.empty((0,128),np.float32)
    arrays["official_equiscore_probability"] = np.concatenate(probs) if probs else np.empty(0,np.float32)
    return arrays, failures

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def tnik(manifest, diagnostic=False):
    labels = SAFC/"tnik/data/processed/chembl/chembl_internal_augmented_bindingdb_negatives_old57_docked418.csv"
    smiles = {r["inchikey"]: r["smiles_canon"] for r in read(labels)}
    recs = defaultdict(dict)
    for r in read(manifest):
        arm, rec, lig = r["state_arm"], r["receptor"], r["inchikey"]
        if not diagnostic and r["docking_backend"] != "gpu":
            raise ValueError("Mixed TNIK docking backends")
        key = f"{arm}__{rec}"
        if lig in recs[key]:
            raise ValueError(f"Duplicate {key} {lig}")
        recs[key][lig] = dict(r, receptor_id=rec, complex_id=f"{lig}__{key}", ligand_id=lig,
                              inchi_key=lig, canonical_smiles=smiles[lig], subset="tnik_panel")
    if len(smiles) != 418 or len(recs) != 40 or any(set(m)!=set(smiles) for m in recs.values()):
        raise ValueError("TNIK coverage mismatch")
    sources = dict(manifest=sha(manifest), labels=sha(labels))
    for rec, data in sorted(recs.items()):
        keys = sorted(data)
        for i in range(0,len(keys),24):
            yield Path(rec)/f"b{i//24:04d}", SAFC, [data[k] for k in keys[i:i+24]], sources


def braf(root, seen):
    for f in sorted((root/"poses").glob("b*/*.csv")):
        key = f.relative_to(root/"poses").with_suffix("")
        if key in seen:
            continue
        rows = read(f)
        if not rows or len(rows)>24:
            raise ValueError(f"Invalid batch count {f}")
        for row in rows:
            if f.stem != row["state_arm"]+"__"+row["receptor_id"]:
                raise ValueError(f"Receptor key mismatch {f}")
            row["ligand_sdf"]=str(Path(row["ligand_pdbqt"]).with_suffix(".sdf"))
        yield key, root, rows, dict(batch_csv=sha(f))


def digest(rows, base):
    entries=[]
    hashed={}
    for row in rows:
        entry=dict(row)
        for field in ("receptor_pdb","ligand_pdbqt","pose_pdbqt","ligand_sdf"):
            if not row.get(field):
                continue
            path=(base/row[field]).resolve()
            entry[field]=str(path.relative_to(base.resolve()))
            if path not in hashed:
                hashed[path]=sha(path)
            row[field+"_sha256"]=entry[field+"_sha256"]=hashed[path]
            row[field]=path
        entries.append(entry)
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def shard(job):
    key, base, rows, source, dest, prov, retry = job
    begin=time.monotonic()
    if shutil.disk_usage(dest).free < 3*1024**3:
        raise RuntimeError("Disk free below 3 GiB")
    fn=(dest/key).with_suffix(".npz")
    meta=fn.with_suffix(".json")
    if len({r["complex_id"] for r in rows}) != len(rows):
        raise ValueError(f"Repeated complex ID in {key}")
    for row in rows:
        for field in ("ligand_id","complex_id","receptor_id","state_arm"):
            common.safe_identifier(row[field],field)
    contract=dict(prov, input_sha256=digest(rows,base), sources=source, n_requested=len(rows),
                  shard=str(key), target=dest.name)
    if meta.exists():
        previous=json.loads(meta.read_text())
        if any(previous.get(k)!=v for k,v in contract.items()):
            raise RuntimeError(f"Changed input or code; use a new output directory: {key}")
        if sha(fn)!=previous["output_sha256"]:
            raise RuntimeError(f"Corrupt output {key}")
        if not retry or not previous["failures"]:
            return key,previous["n_embedded"],previous["n_failed"],"verified"
    out,errors=encode(rows)
    n=len(out["embeddings"])
    if len(errors)+n != len(rows) or digest(rows,base)!=contract["input_sha256"]:
        raise RuntimeError(f"Changed input or output accounting error {key}")
    fn.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=fn.parent, prefix=".part-", delete=False) as tmp:
        np.savez_compressed(tmp,**out)
    Path(tmp.name).replace(fn)
    summary=dict(contract,n_embedded=n,n_failed=len(errors),failures=errors,output_sha256=sha(fn),
                 zero_ifp=int(np.count_nonzero(out.get("ifp_interaction_counts",[])==0)),
                 zero_contacts=int(np.count_nonzero(out.get("geometric_cross_edge_counts",[])==0)),
                 seconds=round(time.monotonic()-begin,3))
    common.atomic_json(meta,summary)
    return key,n,len(errors),summary["seconds"]


def consume_braf(pool, out, prov, args):
    seen, pending = set(), {}
    done = failed = 0
    deadline = time.monotonic() + args.watch
    while True:
        if (out/"PAUSE").exists():
            raise SystemExit("Paused by PAUSE file")
        room = args.workers * 2 - len(pending)
        if room:
            for key, base, rows, source in braf(ROOT/"braf",seen):
                if len(set(row["ligand_id"] for row in rows)) != len(rows):
                    raise RuntimeError(f"Duplicate ligand in {key}")
                job = (key,base,rows,source,out,prov,args.retry)
                pending[pool.submit(shard, job)] = key
                seen.add(key)
                room -= 1
                if not room:
                    break
        if pending:
            finished, _ = wait(pending, timeout=4, return_when=FIRST_COMPLETED)
            for job in finished:
                del pending[job]
                key,n,bad,sec = job.result()
                done += n
                failed += bad
                print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"braf",key,n,bad,sec,
                      f"cumulative={done} failed={failed}",flush=True)
            deadline = time.monotonic() + args.watch
            if not pending and args.expected and done+failed >= args.expected:
                break
        elif time.monotonic() >= deadline:
            break
        else:
            time.sleep(4)
    return seen, done, failed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("tnik","braf","pilot_checked","tnik_check"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--watch", type=int, default=0, help="Maximum idle seconds while waiting for manifests")
    ap.add_argument("--expected", type=int, help="Exit BRAF watch when this many published poses were processed")
    ap.add_argument("--retry", action="store_true")
    ap.add_argument("--output", type=Path, default=BASE/"encoded")
    args=ap.parse_args()
    if not 1<=args.workers<=8 or args.watch<0:
        ap.error("Set workers 1–8 and nonnegative --watch")
    mode=args.mode
    out=args.output.resolve()/mode
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prov=checked_source()[-1]
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"ready", mode, "workers",args.workers,
          "waiting up to", args.watch, "idle seconds",flush=True)
    seen=set()
    done=failed=0
    stopping=time.monotonic()+args.watch
    with ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        if mode == "braf":
            seen,done,failed = consume_braf(pool,out,prov,args)
        while mode != "braf":
            if (out/"PAUSE").exists():
                raise SystemExit("Paused by PAUSE file")
            if mode=="tnik":
                index=ROOT/"tnik/complex_manifest.csv"
                jobs=list(tnik(index)) if index.is_file() else []
            elif mode=="tnik_check":
                index=SAFC/"tnik/docking/results/complex_manifest.csv"
                jobs=[next(tnik(index,True))]
            else:
                jobs=list(braf(BASE/mode,seen))
            if jobs:
                for pos in range(0,len(jobs),args.workers*2):
                    if (out/"PAUSE").exists():
                        raise SystemExit("Paused by PAUSE file")
                    todo=[(*j,out,prov,args.retry) for j in jobs[pos:pos+args.workers*2]]
                    for key,n,bad,sec in pool.map(shard,todo):
                        seen.add(key)
                        done+=n
                        failed+=bad
                        print(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),mode,key,n,bad,sec,
                              f"cumulative={done} failed={failed}",flush=True)
                stopping=time.monotonic()+args.watch
                break
            if time.monotonic()>=stopping:
                break
            time.sleep(10)
    summary=dict(mode=mode,seen_shards=len(seen),n_embedded=done,n_failed=failed,
                 n_expected=16720 if mode=="tnik" else args.expected)
    common.atomic_json(out/"run_summary.json",summary)
    print(summary,flush=True)
    if failed or not done or summary["n_expected"] not in (None,done):
        raise SystemExit("Incomplete run. Inspect shard JSON failures and coverage.")


if __name__=="__main__":
    main()
