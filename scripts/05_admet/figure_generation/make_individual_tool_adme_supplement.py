#!/usr/bin/env python3
"""Create per-model supplementary ADME tables and concise result text.

This is a post-processing script. It does not run ADMET-AI.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


TOOL_ORDER = [
    "TargetDiff", "Pocket2Mol", "FlowMol", "DrugFlow", "PFM", "ShEPhERD",
    "FLOWR", "SynFormer", "ReaSyn", "REINVENT4", "PrexSyn", "MolJO",
]

CONTINUOUS = {
    "adme_solubility": "Aqueous solubility (AqSolDB)",
    "adme_caco2": "Caco-2 permeability (Wang)",
    "adme_ppb": "Plasma protein binding (AZ)",
    "adme_vdss": "Volume of distribution (Lombardo)",
    "adme_clearance_hepatocyte": "Hepatocyte clearance (AZ)",
    "adme_clearance_microsome": "Microsomal clearance (AZ)",
    "adme_half_life": "Half-life (Obach)",
}

BINARY = {
    "adme_hia": "Predicted HIA-positive",
    "adme_bioavailability": "Predicted bioavailability-positive",
    "adme_pgp": "Predicted P-gp inhibition",
    "adme_bbb": "Predicted BBB penetration",
    "adme_cyp1a2": "Predicted CYP1A2 inhibition",
    "adme_cyp2c9": "Predicted CYP2C9 inhibition",
    "adme_cyp2c19": "Predicted CYP2C19 inhibition",
    "adme_cyp2d6": "Predicted CYP2D6 inhibition",
    "adme_cyp3a4": "Predicted CYP3A4 inhibition",
}

DOMAIN_FLAGS = {
    "absorption_pass": "Absorption pass",
    "distribution_pass": "Distribution pass",
    "metabolism_pass": "Metabolism pass",
    "excretion_pass": "Excretion pass",
    "adme_soft_pass": "Overall ADME soft pass",
    "lipinski_ro5_pass": "Lipinski Rule-of-Five pass",
}


def as_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    return series.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


def ordered(df):
    present = list(dict.fromkeys(TOOL_ORDER + sorted(set(df["tool"]) - set(TOOL_ORDER))))
    return [x for x in present if x in set(df["tool"])]


def summarize_continuous(df, tools):
    rows = []
    for col, label in CONTINUOUS.items():
        if col not in df:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        work = df[["tool", "target_id"]].copy()
        work["value"] = values
        work = work.dropna(subset=["value"])
        # First take the median within each target; then summarize targets per tool.
        target = work.groupby(["tool", "target_id"], observed=True)["value"].median().reset_index()
        for tool in tools:
            x = target.loc[target.tool.eq(tool), "value"]
            pooled = work.loc[work.tool.eq(tool), "value"]
            rows.append({
                "tool": tool, "endpoint": label, "source_column": col,
                "n_molecules": int(pooled.size), "n_targets": int(x.size),
                "molecule_median": pooled.median(), "molecule_q1": q25(pooled),
                "molecule_q3": q75(pooled),
                "target_balanced_median": x.median(),
                "target_balanced_q1": q25(x), "target_balanced_q3": q75(x),
            })
    return pd.DataFrame(rows)


def summarize_binary(df, tools):
    rows = []
    specs = dict(BINARY)
    specs.update(DOMAIN_FLAGS)
    for col, label in specs.items():
        if col not in df:
            continue
        work = df[["tool", "target_id"]].copy()
        if col in BINARY:
            work["positive"] = pd.to_numeric(df[col], errors="coerce").ge(0.5)
            work.loc[pd.to_numeric(df[col], errors="coerce").isna(), "positive"] = np.nan
        else:
            work["positive"] = as_bool(df[col])
        work = work.dropna(subset=["positive"])
        work["positive"] = work["positive"].astype(float)
        target = (work.groupby(["tool", "target_id"], observed=True)["positive"]
                      .mean().mul(100).reset_index(name="target_prevalence_pct"))
        for tool in tools:
            pooled = work.loc[work.tool.eq(tool), "positive"] * 100
            x = target.loc[target.tool.eq(tool), "target_prevalence_pct"]
            rows.append({
                "tool": tool, "endpoint": label, "source_column": col,
                "n_molecules": int(pooled.size), "n_targets": int(x.size),
                "molecule_pooled_prevalence_pct": pooled.mean(),
                "target_balanced_median_pct": x.median(),
                "target_balanced_q1_pct": q25(x),
                "target_balanced_q3_pct": q75(x),
            })
    return pd.DataFrame(rows)


def overview(df, binary, tools):
    rows = []
    for tool in tools:
        g = df[df.tool.eq(tool)]
        row = {
            "tool": tool,
            "n_molecule_rows": len(g),
            "n_unique_smiles": g["prediction_smiles"].nunique() if "prediction_smiles" in g else np.nan,
            "n_targets": g["target_id"].nunique(),
        }
        for col, outcol in [
            ("lipinski_violations", "median_lipinski_violations"),
            ("cyp_inhibition_burden", "median_cyp_inhibition_burden"),
            ("adme_domain_score_pct", "median_adme_domain_score_pct"),
        ]:
            if col in g:
                row[outcol] = pd.to_numeric(g[col], errors="coerce").median()
        rows.append(row)
    out = pd.DataFrame(rows)
    for endpoint, short in [
        ("Lipinski Rule-of-Five pass", "ro5"),
        ("Absorption pass", "absorption"),
        ("Distribution pass", "distribution"),
        ("Metabolism pass", "metabolism"),
        ("Excretion pass", "excretion"),
        ("Overall ADME soft pass", "overall_adme"),
    ]:
        s = binary[binary.endpoint.eq(endpoint)][
            ["tool", "target_balanced_median_pct", "target_balanced_q1_pct", "target_balanced_q3_pct"]
        ].rename(columns={
            "target_balanced_median_pct": f"{short}_median_target_pct",
            "target_balanced_q1_pct": f"{short}_q1_target_pct",
            "target_balanced_q3_pct": f"{short}_q3_target_pct",
        })
        out = out.merge(s, on="tool", how="left")
    return out


def make_text(overview_df, binary_df, continuous_df, metadata):
    lines = [
        "Supplementary Note | Model-specific ADME profiles",
        "",
        ("ADME endpoints were predicted with ADMET-AI for RDKit-valid molecules. "
         "Binary endpoints were classified at a probability threshold of 0.5. "
         "To reduce bias from unequal output counts, endpoint prevalence and continuous "
         "properties were first summarized within each protein target and then compared "
         "across targets using the median and interquartile range (IQR)."),
        "",
    ]
    for _, row in overview_df.iterrows():
        tool = row["tool"]
        n_mol, n_tar = int(row["n_molecule_rows"]), int(row["n_targets"])
        overall = row.get("overall_adme_median_target_pct", np.nan)
        ro5 = row.get("ro5_median_target_pct", np.nan)
        cyp = row.get("median_cyp_inhibition_burden", np.nan)
        b = binary_df[binary_df.tool.eq(tool)].set_index("endpoint")
        hia = b.loc["Predicted HIA-positive", "target_balanced_median_pct"] if "Predicted HIA-positive" in b.index else np.nan
        bio = b.loc["Predicted bioavailability-positive", "target_balanced_median_pct"] if "Predicted bioavailability-positive" in b.index else np.nan
        pgp = b.loc["Predicted P-gp inhibition", "target_balanced_median_pct"] if "Predicted P-gp inhibition" in b.index else np.nan
        bbb = b.loc["Predicted BBB penetration", "target_balanced_median_pct"] if "Predicted BBB penetration" in b.index else np.nan
        def pct(x): return "NA" if pd.isna(x) else f"{x:.1f}%"
        def num(x): return "NA" if pd.isna(x) else f"{x:.1f}"
        lines.extend([
            tool,
            (f"The {tool} analysis included {n_mol:,} molecule records across {n_tar} targets. "
             f"The median target-level overall ADME soft-pass rate was {pct(overall)}, and the "
             f"median target-level Lipinski pass rate was {pct(ro5)}. Median target-level "
             f"predicted-positive rates were {pct(hia)} for intestinal absorption, {pct(bio)} "
             f"for bioavailability, {pct(pgp)} for P-gp inhibition and {pct(bbb)} for BBB "
             f"penetration. The molecule-level median major-CYP inhibition burden was "
             f"{num(cyp)} of five CYP isoforms. Continuous endpoint medians and IQRs are "
             "reported in Supplementary Table X."),
            "",
        ])
    lines.extend([
        "Interpretation note",
        ("The overall ADME soft-pass score is a comparative prioritization measure, not a "
         "clinical developability classification. Distribution and excretion non-extreme "
         "bands were defined from the pooled 5th–95th percentile range. BBB penetration was "
         "reported descriptively and was not included in the universal soft-pass score. "
         "Differences are predictions and require experimental validation."),
    ])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indir", type=Path, required=True)
    p.add_argument("--outdir", type=Path, default=None)
    args = p.parse_args()
    outdir = args.outdir or args.indir / "supplementary_individual_ADME"
    outdir.mkdir(parents=True, exist_ok=True)

    score_file = args.indir / "ADMET_AI_ADME_molecule_level_scores.csv"
    metadata_file = args.indir / "ADME_analysis_metadata.json"
    if not score_file.exists():
        raise FileNotFoundError(score_file)
    df = pd.read_csv(score_file, low_memory=False)
    required = {"tool", "target_id", "molecule_id"}
    if missing := required - set(df):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    tools = ordered(df)
    metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}

    continuous = summarize_continuous(df, tools)
    binary = summarize_binary(df, tools)
    model = overview(df, binary, tools)

    continuous.to_csv(outdir / "Supplementary_Table_ADME_continuous_by_model.csv", index=False)
    binary.to_csv(outdir / "Supplementary_Table_ADME_prevalence_by_model.csv", index=False)
    model.to_csv(outdir / "Supplementary_Table_ADME_model_overview.csv", index=False)

    with pd.ExcelWriter(outdir / "Supplementary_ADME_individual_models.xlsx") as xw:
        model.to_excel(xw, sheet_name="Model overview", index=False)
        binary.to_excel(xw, sheet_name="Binary and pass rates", index=False)
        continuous.to_excel(xw, sheet_name="Continuous endpoints", index=False)

    text = make_text(model, binary, continuous, metadata)
    (outdir / "Supplementary_ADME_individual_results.txt").write_text(text, encoding="utf-8")
    print(f"Saved supplementary outputs to: {outdir}")


if __name__ == "__main__":
    main()
