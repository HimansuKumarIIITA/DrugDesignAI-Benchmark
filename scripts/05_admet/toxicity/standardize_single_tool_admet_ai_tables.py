#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Universal ADMET-AI standard table generator for one tool.

This script reads ADMET-AI prediction chunks from one tool and creates
standardized downstream tables for cross-tool comparison.

It does not rerun ADMET-AI.
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


GENERAL_TOX_ENDPOINTS = [
    "AMES",
    "Carcinogens_Lagunin",
    "ClinTox",
    "DILI",
    "hERG",
    "Skin_Reaction",
]

NUCLEAR_RECEPTOR_ENDPOINTS = [
    "NR-AR-LBD",
    "NR-AR",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER-LBD",
    "NR-ER",
    "NR-PPAR-gamma",
]

STRESS_RESPONSE_ENDPOINTS = [
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]

TOXICITY_ENDPOINTS = (
    GENERAL_TOX_ENDPOINTS
    + NUCLEAR_RECEPTOR_ENDPOINTS
    + STRESS_RESPONSE_ENDPOINTS
)

SAFETY_DDI_ENDPOINTS = [
    "CYP1A2_Veith",
    "CYP2C19_Veith",
    "CYP2C9_Veith",
    "CYP2D6_Veith",
    "CYP3A4_Veith",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "CYP3A4_Substrate_CarbonMangels",
    "Pgp_Broccatelli",
]

ADME_CLASSIFICATION_ENDPOINTS = [
    "BBB_Martins",
    "Bioavailability_Ma",
    "HIA_Hou",
    "PAMPA_NCATS",
    "Pgp_Broccatelli",
    "CYP1A2_Veith",
    "CYP2C19_Veith",
    "CYP2C9_Veith",
    "CYP2D6_Veith",
    "CYP3A4_Veith",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "CYP3A4_Substrate_CarbonMangels",
]

ADME_REGRESSION_ENDPOINTS = [
    "Caco2_Wang",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
    "Half_Life_Obach",
    "HydrationFreeEnergy_FreeSolv",
    "LD50_Zhu",
    "Lipophilicity_AstraZeneca",
    "PPBR_AZ",
    "Solubility_AqSolDB",
    "VDss_Lombardo",
]

PHYSICOCHEM_ENDPOINTS = [
    "molecular_weight",
    "logP",
    "hydrogen_bond_acceptors",
    "hydrogen_bond_donors",
    "Lipinski",
    "QED",
    "stereo_centers",
    "tpsa",
]

CLASSIFICATION_ENDPOINTS = sorted(set(
    TOXICITY_ENDPOINTS
    + SAFETY_DDI_ENDPOINTS
    + ADME_CLASSIFICATION_ENDPOINTS
))

ALL_ENDPOINTS = sorted(set(
    TOXICITY_ENDPOINTS
    + SAFETY_DDI_ENDPOINTS
    + ADME_CLASSIFICATION_ENDPOINTS
    + ADME_REGRESSION_ENDPOINTS
    + PHYSICOCHEM_ENDPOINTS
))

LABELS = {
    "AMES": "Ames mutagenicity",
    "Carcinogens_Lagunin": "Carcinogenicity",
    "ClinTox": "Clinical toxicity",
    "DILI": "DILI",
    "hERG": "hERG liability",
    "Skin_Reaction": "Skin reaction",

    "NR-AR-LBD": "AR-LBD",
    "NR-AR": "AR",
    "NR-AhR": "AhR",
    "NR-Aromatase": "Aromatase",
    "NR-ER-LBD": "ER-LBD",
    "NR-ER": "ER",
    "NR-PPAR-gamma": "PPARγ",

    "SR-ARE": "ARE stress",
    "SR-ATAD5": "ATAD5",
    "SR-HSE": "HSE",
    "SR-MMP": "MMP",
    "SR-p53": "p53",

    "CYP1A2_Veith": "CYP1A2",
    "CYP2C19_Veith": "CYP2C19",
    "CYP2C9_Veith": "CYP2C9",
    "CYP2D6_Veith": "CYP2D6",
    "CYP3A4_Veith": "CYP3A4",
    "CYP2C9_Substrate_CarbonMangels": "CYP2C9 substrate",
    "CYP2D6_Substrate_CarbonMangels": "CYP2D6 substrate",
    "CYP3A4_Substrate_CarbonMangels": "CYP3A4 substrate",
    "Pgp_Broccatelli": "P-gp",

    "BBB_Martins": "BBB",
    "Bioavailability_Ma": "Bioavailability",
    "HIA_Hou": "HIA",
    "PAMPA_NCATS": "PAMPA",

    "Caco2_Wang": "Caco-2",
    "Clearance_Hepatocyte_AZ": "Hepatocyte clearance",
    "Clearance_Microsome_AZ": "Microsome clearance",
    "Half_Life_Obach": "Half-life",
    "HydrationFreeEnergy_FreeSolv": "Hydration free energy",
    "LD50_Zhu": "LD50",
    "Lipophilicity_AstraZeneca": "Lipophilicity",
    "PPBR_AZ": "PPBR",
    "Solubility_AqSolDB": "Solubility",
    "VDss_Lombardo": "VDss",

    "molecular_weight": "MW",
    "logP": "logP",
    "hydrogen_bond_acceptors": "HBA",
    "hydrogen_bond_donors": "HBD",
    "Lipinski": "Lipinski",
    "QED": "QED",
    "stereo_centers": "Stereo centers",
    "tpsa": "TPSA",
}


def endpoint_class(endpoint):
    if endpoint in GENERAL_TOX_ENDPOINTS:
        return "General toxicity"
    if endpoint in NUCLEAR_RECEPTOR_ENDPOINTS:
        return "Nuclear receptor"
    if endpoint in STRESS_RESPONSE_ENDPOINTS:
        return "Stress response"
    if endpoint in SAFETY_DDI_ENDPOINTS:
        return "Safety/DDI"
    if endpoint in ADME_CLASSIFICATION_ENDPOINTS:
        return "ADME classification"
    if endpoint in ADME_REGRESSION_ENDPOINTS:
        return "ADME regression"
    if endpoint in PHYSICOCHEM_ENDPOINTS:
        return "Physicochemical"
    return "Other"


def endpoint_type(endpoint):
    if endpoint in CLASSIFICATION_ENDPOINTS:
        return "classification_probability"
    if endpoint in ADME_REGRESSION_ENDPOINTS:
        return "regression"
    if endpoint in PHYSICOCHEM_ENDPOINTS:
        return "physicochemical"
    return "unknown"


def available(df, endpoints):
    return [e for e in endpoints if e in df.columns]


def read_predictions(pred_dir):
    pred_dir = Path(pred_dir)
    files = sorted(pred_dir.glob("*_admet_ai_predictions.csv"))
    if not files:
        files = sorted(pred_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No prediction CSV files found in: {pred_dir}")

    parts = []
    for f in files:
        d = pd.read_csv(f)
        d["prediction_chunk_file"] = str(f)
        parts.append(d)

    df = pd.concat(parts, ignore_index=True)

    key_cols = [c for c in ["molecule_id", "smiles"] if c in df.columns]
    if key_cols:
        before = len(df)
        df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
        after = len(df)
        print(f"[INFO] Deduplicated rows: {before} -> {after}")

    return df, files


def summarize_endpoints(df, tool_name, threshold):
    rows = []

    for ep in available(df, ALL_ENDPOINTS):
        x = pd.to_numeric(df[ep], errors="coerce")
        nonmissing = x.dropna()

        row = {
            "tool": tool_name,
            "endpoint": ep,
            "endpoint_label": LABELS.get(ep, ep),
            "endpoint_class": endpoint_class(ep),
            "endpoint_type": endpoint_type(ep),
            "n_total_molecules": len(df),
            "n_nonmissing": len(nonmissing),
            "n_missing": int(x.isna().sum()),
            "mean": np.nan,
            "median": np.nan,
            "sd": np.nan,
            "q05": np.nan,
            "q25": np.nan,
            "q75": np.nan,
            "q95": np.nan,
            "min": np.nan,
            "max": np.nan,
            "predicted_positive_threshold": np.nan,
            "predicted_positive_count": np.nan,
            "predicted_positive_fraction": np.nan,
            "predicted_positive_percent": np.nan,
        }

        if len(nonmissing) > 0:
            row.update({
                "mean": nonmissing.mean(),
                "median": nonmissing.median(),
                "sd": nonmissing.std(),
                "q05": nonmissing.quantile(0.05),
                "q25": nonmissing.quantile(0.25),
                "q75": nonmissing.quantile(0.75),
                "q95": nonmissing.quantile(0.95),
                "min": nonmissing.min(),
                "max": nonmissing.max(),
            })

        if ep in CLASSIFICATION_ENDPOINTS and len(nonmissing) > 0:
            flags = nonmissing >= threshold
            row.update({
                "predicted_positive_threshold": threshold,
                "predicted_positive_count": int(flags.sum()),
                "predicted_positive_fraction": flags.mean(),
                "predicted_positive_percent": flags.mean() * 100.0,
            })

        rows.append(row)

    return pd.DataFrame(rows)


def make_toxicity_burden(df, tool_name, threshold):
    tox_eps = available(df, TOXICITY_ENDPOINTS)
    if not tox_eps:
        return pd.DataFrame()

    tox_values = df[tox_eps].apply(pd.to_numeric, errors="coerce")
    tox_flags = tox_values >= threshold

    general_eps = available(df, GENERAL_TOX_ENDPOINTS)
    nr_eps = available(df, NUCLEAR_RECEPTOR_ENDPOINTS)
    sr_eps = available(df, STRESS_RESPONSE_ENDPOINTS)

    out = pd.DataFrame(index=df.index)
    out["tool"] = tool_name

    for col in ["target_id", "pdb_id", "cohort", "molecule_id", "smiles"]:
        if col in df.columns:
            out[col] = df[col]

    out["toxicity_endpoint_count_available"] = len(tox_eps)
    out["toxicity_positive_count_all"] = tox_flags.sum(axis=1)
    out["toxicity_positive_fraction_all"] = tox_flags.mean(axis=1)
    out["any_toxicity_positive"] = tox_flags.any(axis=1).astype(int)
    out["mean_toxicity_probability"] = tox_values.mean(axis=1)
    out["max_toxicity_probability"] = tox_values.max(axis=1)
    out["max_toxicity_endpoint"] = tox_values.idxmax(axis=1)
    out["max_toxicity_endpoint_label"] = out["max_toxicity_endpoint"].map(lambda x: LABELS.get(str(x), str(x)))

    if general_eps:
        out["general_toxicity_positive_count"] = tox_flags[general_eps].sum(axis=1)
        out["general_toxicity_any_positive"] = tox_flags[general_eps].any(axis=1).astype(int)

    if nr_eps:
        out["nuclear_receptor_positive_count"] = tox_flags[nr_eps].sum(axis=1)
        out["nuclear_receptor_any_positive"] = tox_flags[nr_eps].any(axis=1).astype(int)

    if sr_eps:
        out["stress_response_positive_count"] = tox_flags[sr_eps].sum(axis=1)
        out["stress_response_any_positive"] = tox_flags[sr_eps].any(axis=1).astype(int)

    return out


def make_class_summary(df, tool_name, threshold):
    rows = []

    class_defs = [
        ("General toxicity", available(df, GENERAL_TOX_ENDPOINTS)),
        ("Nuclear receptor", available(df, NUCLEAR_RECEPTOR_ENDPOINTS)),
        ("Stress response", available(df, STRESS_RESPONSE_ENDPOINTS)),
        ("Safety/DDI", available(df, SAFETY_DDI_ENDPOINTS)),
    ]

    for class_label, eps in class_defs:
        if not eps:
            continue

        vals = df[eps].apply(pd.to_numeric, errors="coerce")
        flags = vals >= threshold

        rows.append({
            "tool": tool_name,
            "endpoint_class": class_label,
            "n_endpoints": len(eps),
            "endpoints": ",".join(eps),
            "mean_probability_across_endpoints": vals.mean(axis=0).mean(),
            "median_probability_across_endpoints": vals.median(axis=0).median(),
            "mean_endpoint_predicted_positive_fraction": flags.mean(axis=0).mean(),
            "mean_endpoint_predicted_positive_percent": flags.mean(axis=0).mean() * 100.0,
            "molecules_with_at_least_one_positive_fraction": flags.any(axis=1).mean(),
            "molecules_with_at_least_one_positive_percent": flags.any(axis=1).mean() * 100.0,
            "mean_positive_endpoint_count_per_molecule": flags.sum(axis=1).mean(),
            "median_positive_endpoint_count_per_molecule": flags.sum(axis=1).median(),
        })

    return pd.DataFrame(rows)


def make_target_summary(df, tool_name, threshold):
    tox_eps = available(df, TOXICITY_ENDPOINTS)
    if not tox_eps or "target_id" not in df.columns:
        return pd.DataFrame()

    rows = []

    for target_id, g in df.groupby("target_id", dropna=False):
        tox_values = g[tox_eps].apply(pd.to_numeric, errors="coerce")
        tox_flags = tox_values >= threshold

        row = {
            "tool": tool_name,
            "target_id": target_id,
            "n_molecules": len(g),
            "toxicity_endpoint_count_available": len(tox_eps),
            "mean_toxicity_probability": tox_values.mean(axis=1).mean(),
            "mean_max_toxicity_probability": tox_values.max(axis=1).mean(),
            "mean_toxicity_positive_count": tox_flags.sum(axis=1).mean(),
            "median_toxicity_positive_count": tox_flags.sum(axis=1).median(),
            "fraction_molecules_any_toxicity_positive": tox_flags.any(axis=1).mean(),
            "percent_molecules_any_toxicity_positive": tox_flags.any(axis=1).mean() * 100.0,
        }

        for optional in ["pdb_id", "cohort"]:
            if optional in g.columns:
                row[optional] = g[optional].iloc[0]

        rows.append(row)

    return pd.DataFrame(rows)


def make_global_summary(df, files, tool_name, pred_dir, threshold):
    tox_eps = available(df, TOXICITY_ENDPOINTS)
    class_eps = available(df, CLASSIFICATION_ENDPOINTS)
    all_eps = available(df, ALL_ENDPOINTS)

    rows = [
        ("tool", tool_name),
        ("prediction_directory", str(pred_dir)),
        ("prediction_chunk_files", len(files)),
        ("merged_prediction_rows", len(df)),
        ("unique_smiles", df["smiles"].nunique() if "smiles" in df.columns else np.nan),
        ("unique_molecule_ids", df["molecule_id"].nunique() if "molecule_id" in df.columns else np.nan),
        ("unique_targets", df["target_id"].nunique() if "target_id" in df.columns else np.nan),
        ("threshold_for_classification_endpoints", threshold),
        ("total_endpoint_columns_detected", len(all_eps)),
        ("toxicity_endpoint_columns_detected", len(tox_eps)),
        ("classification_endpoint_columns_detected", len(class_eps)),
        ("all_detected_endpoints", ",".join(all_eps)),
        ("toxicity_detected_endpoints", ",".join(tox_eps)),
    ]

    return pd.DataFrame(rows, columns=["metric", "value"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool-name", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-n", type=int, default=200)
    args = parser.parse_args()

    tool_name = args.tool_name
    pred_dir = Path(args.pred_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Tool: {tool_name}")
    print(f"[INFO] Prediction dir: {pred_dir}")
    print(f"[INFO] Outdir: {outdir}")
    print(f"[INFO] Threshold: {args.threshold}")

    df, files = read_predictions(pred_dir)

    endpoint_df = summarize_endpoints(df, tool_name, args.threshold)
    burden_df = make_toxicity_burden(df, tool_name, args.threshold)
    class_df = make_class_summary(df, tool_name, args.threshold)
    target_df = make_target_summary(df, tool_name, args.threshold)
    global_df = make_global_summary(df, files, tool_name, pred_dir, args.threshold)

    endpoint_df.to_csv(outdir / "admetai_endpoint_summary.tsv", sep="\t", index=False)
    burden_df.to_csv(outdir / "admetai_molecule_toxicity_burden.tsv", sep="\t", index=False)
    class_df.to_csv(outdir / "admetai_toxicity_class_summary.tsv", sep="\t", index=False)
    target_df.to_csv(outdir / "admetai_target_toxicity_summary.tsv", sep="\t", index=False)
    global_df.to_csv(outdir / "admetai_global_summary.tsv", sep="\t", index=False)

    with open(outdir / "admetai_column_inventory.tsv", "w") as out:
        out.write("tool\tcolumn\n")
        for c in df.columns:
            out.write(f"{tool_name}\t{c}\n")

    if len(burden_df):
        top = burden_df.sort_values(
            ["toxicity_positive_count_all", "max_toxicity_probability"],
            ascending=[False, False]
        ).head(args.top_n)
        top.to_csv(outdir / "admetai_top_high_risk_molecules.tsv", sep="\t", index=False)

    # Save compact merged prediction metadata for traceability, not always needed for main analysis.
    metadata_cols = [
        c for c in [
            "tool", "target_id", "pdb_id", "cohort",
            "molecule_id", "smiles"
        ]
        if c in df.columns
    ]
    if metadata_cols:
        meta = df[metadata_cols].copy()
        meta.insert(0, "standardized_tool", tool_name)
        meta.to_csv(outdir / "admetai_prediction_metadata.tsv", sep="\t", index=False)

    print("[DONE]")
    print(f"[TABLE] {outdir / 'admetai_endpoint_summary.tsv'}")
    print(f"[TABLE] {outdir / 'admetai_molecule_toxicity_burden.tsv'}")
    print(f"[TABLE] {outdir / 'admetai_toxicity_class_summary.tsv'}")
    print(f"[TABLE] {outdir / 'admetai_target_toxicity_summary.tsv'}")
    print(f"[TABLE] {outdir / 'admetai_global_summary.tsv'}")


if __name__ == "__main__":
    main()
