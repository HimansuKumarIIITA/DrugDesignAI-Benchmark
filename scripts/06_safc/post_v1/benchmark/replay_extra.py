"""Replay joint-threshold statistics and descriptive source sensitivity."""

import hashlib
import io
import itertools
import json
import math
import os
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


COMMIT = "fd68209dce4e48cff91919aa27a28e5fb669b9e9"
SECTION = "04_docking_and_multiobjective_analysis"
SOURCE_SHA256 = "79c82ffcaab7e5b73886796a9e031850dd078c29f34e2f02178ed57103403436"
SEED, DRAWS = 20261219, 10_000
ATTEMPTED = {"ADB": 61, "PB": 40, "PL": 75}
KEY = ["target_id", "tool"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git_counts(repo):
    """Regenerate counts from the pinned Git objects, without fetching."""
    def blob(path):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo), "show", f"{COMMIT}:{path}"],
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file"),
        )

    raw = blob(f"data/{SECTION}/molecule_level/common_target_molecules_normalized.csv.gz")
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "Molecule table checksum")
    data = pd.read_csv(io.BytesIO(raw), compression="gzip", low_memory=False,
                       float_precision="round_trip")
    require(len(data) == 73501 and data.complete_case.eq(True).all(), "Complete cases")
    qed = data.qed >= 0.70
    sa = data.sa_norm >= 0.667
    vina = data.vina_score <= -7
    for name, mask in {"qed_pass": qed, "sa_pass": sa, "vina_pass": vina,
                       "triple_pass": qed & sa & vina}.items():
        require(data[name].equals(mask), f"Mismatch in {name}")

    data["sa_switch"] = sa != (data.sa_raw <= 4)
    data["alternative"] = qed & (data.sa_raw <= 4) & vina
    data["joint_switch"] = data.alternative != data.triple_pass
    counts = data.groupby(KEY).agg(
        n=("tool", "size"), n_joint=("triple_pass", "sum"), n_vina=("vina_pass", "sum"),
        n_raw4=("alternative", "sum"), n_sa_switch=("sa_switch", "sum"),
        n_joint_switch=("joint_switch", "sum"),
    )
    raw = blob(f"result/{SECTION}/tool_target_summary_common_targets.csv")
    ref = pd.read_csv(io.BytesIO(raw)).set_index(KEY).sort_index()
    require(counts.index.equals(ref.index) and (counts.n == ref.n_molecules).all()
            and (counts.n_joint == ref.triple_pass_count).all(), "Git target counts")
    require(np.allclose(counts.n_joint / counts.n, ref.triple_pass_rate,
                        rtol=0, atol=1e-13), "Git target fractions")
    return counts.reset_index()


def joint_statistics(counts, out):
    """Pair workflows by target and use the same target draws for all contrasts."""
    frame = counts.set_index(KEY, verify_integrity=True).sort_index()
    require(len(frame) == 780 and frame.n.sum() == 73501 and (frame.n > 0).all()
            and frame.ge(0).all().all() and frame.le(frame.n, axis=0).all().all(),
            "Invalid workflow counts")
    rates = (frame.n_joint / frame.n).unstack()
    raw4 = (frame.n_raw4 / frame.n).unstack()
    vina = (frame.n_vina / frame.n).unstack()
    require(rates.shape == (65, 12) and rates.notna().all().all(), "Incomplete panel")
    order = rates.median().sort_values(ascending=False, kind="stable").index
    rates = rates[order]
    n = len(rates)
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))

    def interval(values):
        return np.quantile(np.median(values[draws], axis=1), [0.025, 0.975], axis=0)

    low, high = interval(rates.to_numpy())
    summary = pd.DataFrame({
        "median": rates.median(), "low": low, "high": high, "covered": rates.gt(0).sum(),
        "raw4_median": raw4.median(), "vina_median": vina.median(),
    }, index=order)
    summary.to_csv(out / "intervals.csv")

    rows = []
    for first, second in itertools.combinations(order, 2):
        diff = (rates[first] - rates[second]).to_numpy()
        low, high = interval(diff)
        rounded = diff.round(12)  # Avoid artificial rank differences in tied fractions.
        test = wilcoxon(rounded, zero_method="wilcox", correction=False,
                        method="approx", alternative="two-sided")
        rows.append(dict(first=first, second=second, median_difference=np.median(diff),
                         low=low, high=high, nonzero=np.count_nonzero(rounded),
                         W=test.statistic, p=test.pvalue))
    pairs = pd.DataFrame(rows)
    idx = np.argsort(pairs.p.to_numpy())
    scaled = pairs.p.to_numpy()[idx] * np.arange(len(pairs), 0, -1)
    pairs.loc[idx, "p_holm"] = np.minimum(1, np.maximum.accumulate(scaled))
    require(len(pairs) == 66 and (pairs.p_holm >= pairs.p).all(), "Holm adjustment")
    pairs.to_csv(out / "paired.csv", index=False)

    test = friedmanchisquare(*rates.to_numpy().T)
    audit = dict(
        source=COMMIT, seed=SEED, draws=DRAWS, unit="target", scale="fraction, not percent",
        statistic="Friedman", chi2=float(test.statistic), df=len(order) - 1, p=float(test.pvalue),
        sa_changed=int(frame.n_sa_switch.sum()), joint_changed=int(frame.n_joint_switch.sum()),
        largest_abs_change_in_workflow_median=float((rates.median() - raw4.median()).abs().max()),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
    return rates, audit


def sensitivity(scores, rates):
    """Report paired medians by source and after omitting each source in turn."""
    require(scores.sort_index().index.equals(rates.index)
            and set(scores.columns) == set(rates.columns) and np.isfinite(scores).all().all(),
            "Inconsistent score and threshold panels")
    sources = rates.index.str.split("_", n=1).str[0]
    require(set(sources) == set(ATTEMPTED), "Unexpected sources")
    groups = {"all": rates.index}
    groups.update({s: rates.index[sources == s] for s in ATTEMPTED})
    groups.update({f"without_{s}": rates.index[sources != s] for s in ATTEMPTED})
    rows = []
    for label, ids in groups.items():
        attempted = sum(ATTEMPTED.values()) if label == "all" else ATTEMPTED.get(label)
        z, r = scores.loc[ids], rates.loc[ids]
        rows.append(dict(
            source=label, included=len(ids), attempted=attempted or "",
            inclusion_pct=round(100 * len(ids) / attempted, 2) if attempted else "",
            PFM_minus_MolJO_z=round((z.PFM - z.MolJO).median(), 6),
            FlowMol_minus_PFM_pp=round(100 * (r.FlowMol - r.PFM).median(), 6),
            FlowMol_minus_Pocket2Mol_pp=round(100 * (r.FlowMol - r.Pocket2Mol).median(), 6),
        ))
    return pd.DataFrame(rows)


def replay_extra(src, dest, compare, *, repo=None):
    """Use archived counts unless repo points to a local benchmark Git checkout."""
    ref = src / "joint"
    out = dest / "joint"
    out.mkdir(parents=True, exist_ok=False)
    counts = git_counts(repo) if repo is not None else pd.read_csv(ref / "counts.csv")
    counts.to_csv(out / "counts.csv", index=False)
    compare(ref / "counts.csv", out / "counts.csv")
    rates, audit = joint_statistics(counts, out)
    for name in ("intervals.csv", "paired.csv"):
        compare(ref / name, out / name)
    expected = json.loads((ref / "audit.json").read_text(encoding="utf-8"))
    require(expected.keys() == audit.keys(), "Joint audit fields")
    for key, value in audit.items():
        # A relative tolerance preserves the significance of very small p-values.
        ok = (math.isclose(value, expected[key], rel_tol=1e-10)
              if isinstance(value, float) else value == expected[key])
        require(ok, f"Joint audit mismatch: {key}")
    scores = pd.read_csv(src / "targets.csv", index_col="target_id", float_precision="round_trip")
    name = "source_sensitivity.csv"
    sensitivity(scores, rates).to_csv(dest / name, index=False)
    compare(src / name, dest / name)
