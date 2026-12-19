"""Verify a post-v1 release snapshot, optionally re-run the fixed-score statistics."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import io
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / 'result/06_safc/post_v1'
HISTORICAL = ROOT / 'result/06_safc/braf_safc_scores/all_12_workflows_braf_3skc_safc_extra_trees.csv'
LABELS = ROOT / 'data/06_safc/model_development/labeled_data/braf_chembl5145_binary_labels.csv'
BRAF = Path('braf_model/results')
OLD_FIELDS = ['molecule_uid', 'tool', 'safc_extra_trees_score', 'safc_global_rank', 'safc_tool_rank']
NEW_FIELDS = ['safc_equiscore_tl_score', 'safc_equiscore_tl_global_rank', 'safc_equiscore_tl_tool_rank']


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def rows(path, pin=None):
    raw = path.read_bytes()
    if pin is not None:
        # Accept a Git checkout with CRLF for the two pre-existing repository tables.
        check(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest() == pin, path)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline='')))


def serialize(records, fields):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode('utf-8')


def migration():
    old = rows(HISTORICAL, 'a62e13484956098f06ef04c01d9145c1d8d671de5a0327c14067891d719b80b6')
    by_uid = {r['molecule_uid']: r for r in old}
    new = rows(DATA / 'candidates.csv')
    check(len(old) == len(by_uid) == len(new) == 1117, 'candidate counts')
    check({r['molecule_uid'] for r in new} == by_uid.keys(), 'candidate UIDs')
    score, global_rank, tool_rank = NEW_FIELDS
    ranks = Counter()
    n_static = n_half = n_joint = 0
    for rank, r in enumerate(sorted(new, key=lambda x: -float(x[score])), 1):
        uid = r['molecule_uid']
        ref = by_uid[uid]
        tool = ref['tool']
        ranks[tool] += 1
        check(0 <= float(r[score]) <= 1, ('score', uid))
        check(int(r[global_rank]) == rank and int(r[tool_rank]) == ranks[tool], ('rank', uid))
        check(r[score + '_n_models'] == '25' and r[score + '_n_conformations'] == '50',
              ('coverage', uid))
        static = (float(ref['qed']) >= .70 and float(ref['normalized_sa']) >= .667
                  and float(ref['vina_score']) <= -7)
        half = float(r[score]) >= .5
        check(r['passes_static_three'] == str(static) and r['tl_ge_half'] == str(half),
              ('threshold flags', uid))
        n_static += static
        n_half += half
        n_joint += static and half
    check(len(ranks) == 12 and (n_static, n_half, n_joint) == (180, 545, 49), 'candidate filters')
    joined = []
    for r in new:
        ref = by_uid[r['molecule_uid']]
        joined.append({**{k: ref[k] for k in OLD_FIELDS}, **{k: r[k] for k in NEW_FIELDS}})
    return serialize(joined, OLD_FIELDS + NEW_FIELDS)


def restore_oof():
    original = rows(LABELS, 'b8ec3bc68eddaa0cf33fed74e3970ea0e8eb7e0c7e7d5d36e758373087fdcb82')
    check(len(original) == len({r['inchikey'] for r in original}) == 2570, 'BRAF keys')
    ordered = sorted(original, key=lambda r: r['inchikey'])
    labels = {f'B{i:05d}': r['label'] for i, r in enumerate(ordered, 1)}
    folder = DATA / 'input' / BRAF
    predictions = rows(folder / 'oof_predictions.csv')
    groups = {r['ligand_id']: r['scaffold'] for r in predictions}
    check(len(predictions) == len(labels) and groups.keys() == labels.keys(), 'BRAF IDs')
    check(len(set(groups.values())) == 943 and all(groups.values()), 'BRAF scaffolds')
    fields = list(predictions[0])
    fields.insert(2, 'label')
    for r in predictions:
        check(r['oof_repeats'] == '5', r['ligand_id'])
        r['label'] = labels[r['ligand_id']]
    content = serialize(predictions, fields)
    summary = json.loads((folder / 'summary.json').read_text())
    check(hashlib.sha256(content).hexdigest() == summary['output_sha256']['oof_predictions.csv'],
          'restored OOF table')
    seen = set()
    by_scaffold = {}
    sizes = Counter()
    for r in rows(DATA / 'audit/braf_folds.csv'):
        rep, fold = int(r['repeat']), int(r['fold'])
        uid, group = r['ligand_id'], r['scaffold']
        check(rep in range(5) and fold in range(5), ('partition', rep, fold))
        check(int(r['model_seed']) == 42 + 1000 * rep + fold, ('seed', rep, fold))
        check(groups.get(uid) == group and (rep, uid) not in seen, ('held-out ligand', rep, uid))
        seen.add((rep, uid))
        check(by_scaffold.setdefault((rep, group), fold) == fold, ('split scaffold', rep, group))
        sizes[rep, fold] += 1
    check(len(seen) == 5 * len(labels) and len(sizes) == 25, '5 x 5 held-out folds')
    metrics = rows(DATA / 'audit/braf_metrics.csv')
    counts = {(int(r['repeat']), int(r['fold'])): int(r['n'])
              for r in metrics if r['method'] == 'safc_equiscore_tl'}
    check(counts == dict(sizes), 'fold sizes')
    return content


def verify():
    manifest = (DATA / 'SHA256SUMS').read_text().splitlines()
    check(manifest, 'empty manifest')
    for line in manifest:
        digest, name = line.split('  ', 1)
        p = Path(name)
        check(not p.is_absolute() and '..' not in p.parts, p)
        f = ROOT / p
        check(f.is_file() and not f.is_symlink(), f)
        check(hashlib.sha256(f.read_bytes()).hexdigest() == digest, f)
    joined, oof = migration(), restore_oof()
    print('PASS hashes, 1117 candidates, ranks, coverage, 49 joint passes and BRAF scaffold folds')
    return joined, oof


def compare(reference, actual):
    import numpy as np
    with reference.open(newline='') as f, actual.open(newline='') as g:
        old, new = list(csv.reader(f)), list(csv.reader(g))
    check(len(old) == len(new), reference)
    for i, (a, b) in enumerate(zip(old, new)):
        check(len(a) == len(b), (reference, i))
        for x, y in zip(a, b):
            if x != y:
                check(np.isclose(float(x), float(y), rtol=0, atol=1e-10), (reference, i, x, y))


def run(dest, benchmark_repo=None):
    import numpy as np
    import pandas as pd
    from scipy.stats import friedmanchisquare

    joined, oof = verify()
    (dest / 'migration.csv').write_bytes(joined)
    (dest / BRAF).mkdir(parents=True)
    (dest / BRAF / 'oof_predictions.csv').write_bytes(oof)
    shutil.copyfile(DATA / 'input' / BRAF / 'summary.json', dest / BRAF / 'summary.json')
    for d in ('ablation/results', 'ablation/fixed'):
        shutil.copytree(DATA / 'input' / d, dest / d)
    for name in ('inference/paired.py', 'inference/fixed.py', 'revision/docking_contrasts.py'):
        (dest / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(HERE / name, dest / name)
    src = DATA / 'docking'
    stage = dest / 'revision/fig5a'
    stage.mkdir(parents=True)
    shutil.copyfile(src / 'targets.csv', stage / 'targets.csv')
    for name in ('inference/paired.py', 'inference/fixed.py', 'revision/docking_contrasts.py'):
        subprocess.run([sys.executable, '-B', str(dest / name)], cwd=dest, check=True)
    for name in ('performance.csv', 'paired.csv'):
        compare(DATA / 'expected' / name, dest / 'inference/results' / name)
    compare(DATA / 'expected/sensitivity.csv', dest / 'inference/sensitivity.csv')
    compare(src / 'paired.csv', stage / 'paired.csv')
    t = pd.read_csv(stage / 'targets.csv', index_col=0, float_precision='round_trip')
    check(t.shape == (65, 12) and t.index.is_unique, 'targets')
    audit = json.loads((src / 'audit.json').read_text())
    stat = friedmanchisquare(*t.values.T).statistic
    check(np.isclose(stat, audit['friedman_chi2'], rtol=0, atol=1e-10), 'Friedman')
    idx = np.random.default_rng(20261219).integers(65, size=(10000, 65))
    low, high = np.quantile(np.median(t.values[idx], axis=1), [.025, .975], axis=0)
    summary = pd.DataFrame(dict(tool=t.columns, median=t.median().values, lower=low, upper=high,
                                q25=t.quantile(.25).values, q75=t.quantile(.75).values, n_targets=65))
    summary.to_csv(stage / 'intervals.csv', index=False)
    compare(src / 'intervals.csv', stage / 'intervals.csv')
    print('PASS BRAF inference, docking contrasts, intervals and Friedman statistic:', dest)
    from benchmark.replay_extra import replay_extra
    replay_extra(src, dest, compare, repo=benchmark_repo)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='replay in a new directory; default: verify only')
    parser.add_argument('--benchmark-repo', type=Path, help='optional benchmark checkout for --output')
    args = parser.parse_args()
    if args.benchmark_repo is not None and args.output is None:
        parser.error('--benchmark-repo requires --output')
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(mode=0o700, exist_ok=False)
        run(folder, benchmark_repo=args.benchmark_repo)
    else:
        verify()
