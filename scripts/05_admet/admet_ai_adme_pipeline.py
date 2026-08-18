#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""ADMET-AI ADME benchmarking pipeline for a harmonized molecule cohort.

Modes
-----
predict : predict all ADMET-AI endpoints for unique canonical SMILES
plot    : merge predictions, calculate non-toxicity ADME summaries, and plot
all     : run predict followed by plot

The script deliberately excludes toxicity, nuclear-receptor, and stress-response
endpoints from the ADME figure. Continuous excretion/distribution soft-pass
bands are dataset-relative (5th-95th percentiles) and are intended only for
comparative benchmarking, not as clinical cutoffs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = None
DEFAULT_OUTDIR = None

TOOL_ORDER = [
    "TargetDiff", "Pocket2Mol", "FlowMol", "DrugFlow", "PFM", "ShEPhERD",
    "FLOWR", "SynFormer", "ReaSyn", "REINVENT4", "PrexSyn", "MolJO",
]

# Aliases accommodate ADMET-AI v1/v2 naming differences. The resolver first
# attempts normalized exact matching, then conservative substring matching.
ENDPOINT_ALIASES = {
    "solubility": ["Solubility_AqSolDB", "AqSolDB", "Solubility"],
    "caco2": ["Caco2_Wang", "Caco2", "Caco-2"],
    "hia": ["HIA_Hou", "HIA", "Human_Intestinal_Absorption"],
    "bioavailability": ["Bioavailability_Ma", "Bioavailability"],
    "pgp": ["Pgp_Broccatelli", "Pgp", "P-gp"],
    "bbb": ["BBB_Martins", "BBB", "Blood_Brain_Barrier"],
    "ppb": ["PPBR_AZ", "PPB", "Plasma_Protein_Binding"],
    "vdss": ["VDss_Lombardo", "VDss", "Volume_Distribution"],
    "cyp1a2": ["CYP1A2_Veith", "CYP1A2_inhibition", "CYP1A2"],
    "cyp2c9": ["CYP2C9_Veith", "CYP2C9_inhibition", "CYP2C9"],
    "cyp2c19": ["CYP2C19_Veith", "CYP2C19_inhibition", "CYP2C19"],
    "cyp2d6": ["CYP2D6_Veith", "CYP2D6_inhibition", "CYP2D6"],
    "cyp3a4": ["CYP3A4_Veith", "CYP3A4_inhibition", "CYP3A4"],
    "clearance_hepatocyte": [
        "Clearance_Hepatocyte_AZ", "Hepatocyte_Clearance", "Clearance_Hepatocyte"
    ],
    "clearance_microsome": [
        "Clearance_Microsome_AZ", "Microsome_Clearance", "Clearance_Microsome"
    ],
    "half_life": ["Half_Life_Obach", "Half_Life", "HalfLife"],
}


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes", "y", "t"}
    )


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def resolve_endpoint(columns: list[str], aliases: list[str]) -> str | None:
    normalized = {normalize_name(col): col for col in columns}
    for alias in aliases:
        key = normalize_name(alias)
        if key in normalized:
            return normalized[key]
    candidates = []
    inhibition_request = any(
        token in normalize_name(alias)
        for alias in aliases
        for token in ("veith", "inhibition", "inhibitor")
    )
    for col in columns:
        norm_col = normalize_name(col)
        for alias in aliases:
            norm_alias = normalize_name(alias)
            if len(norm_alias) >= 4 and norm_alias in norm_col:
                # Avoid percentile/reference columns when a raw prediction exists.
                penalty = int("percentile" in norm_col or "drugbank" in norm_col)
                # CYP substrate endpoints must never substitute for inhibition.
                if inhibition_request and "substrate" in norm_col:
                    penalty += 10
                candidates.append((penalty, len(norm_col), col))
    if not candidates:
        return None
    best = sorted(candidates)[0]
    if best[0] >= 10:
        return None
    return best[2]


def load_base(input_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_csv, low_memory=False)
    required = {"tool", "molecule_id", "target_id", "rdkit_valid"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    smiles_col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles_input"
    if smiles_col not in df.columns:
        raise ValueError("Neither canonical_smiles nor smiles_input is present.")

    df["prediction_smiles"] = df[smiles_col].astype("string").str.strip()
    valid = df[
        truthy(df["rdkit_valid"])
        & df["prediction_smiles"].notna()
        & df["prediction_smiles"].ne("")
    ].copy()
    valid["prediction_smiles"] = valid["prediction_smiles"].astype(str)
    return df, valid


def predict_unique(input_csv: Path, outdir: Path, batch_size: int) -> Path:
    try:
        from admet_ai import ADMETModel
    except ImportError as exc:
        raise SystemExit(
            "ADMET-AI is not installed. Run: pip install admet-ai"
        ) from exc

    _, valid = load_base(input_csv)
    unique_smiles = sorted(valid["prediction_smiles"].unique().tolist())
    parts_dir = outdir / "prediction_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    output_path = outdir / "ADMET_AI_unique_smiles_predictions.csv"

    print(f"Valid molecule rows: {len(valid):,}")
    print(f"Unique canonical SMILES to predict: {len(unique_smiles):,}")
    model = ADMETModel()
    n_parts = math.ceil(len(unique_smiles) / batch_size)

    for part_idx, start in enumerate(range(0, len(unique_smiles), batch_size), 1):
        part_path = parts_dir / f"admet_part_{part_idx:05d}.csv"
        if part_path.exists() and part_path.stat().st_size > 100:
            print(f"[{part_idx}/{n_parts}] Existing checkpoint: {part_path.name}")
            continue

        batch = unique_smiles[start : start + batch_size]
        print(f"[{part_idx}/{n_parts}] Predicting {len(batch):,} molecules")
        pred = pd.DataFrame(model.predict(smiles=batch))
        if len(pred) != len(batch):
            raise RuntimeError(
                f"Prediction row mismatch in part {part_idx}: {len(pred)} != {len(batch)}"
            )

        index_values = pred.index.astype(str).tolist()
        if set(index_values) == set(batch):
            pred.insert(0, "prediction_smiles", index_values)
        else:
            pred.insert(0, "prediction_smiles", batch)
        pred.to_csv(part_path, index=False)

    parts = []
    for part_idx in range(1, n_parts + 1):
        part_path = parts_dir / f"admet_part_{part_idx:05d}.csv"
        if not part_path.exists():
            raise RuntimeError(f"Missing checkpoint: {part_path}")
        parts.append(pd.read_csv(part_path, low_memory=False))

    predictions = pd.concat(parts, ignore_index=True)
    predictions = predictions.drop_duplicates("prediction_smiles", keep="first")
    predictions.to_csv(output_path, index=False)
    print(f"Saved predictions: {output_path}")
    return output_path


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def calculate_lipinski_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Lipinski Rule-of-Five descriptors once per unique SMILES."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski

    unique_smiles = df["prediction_smiles"].dropna().astype(str).unique()
    records = []
    for smiles in unique_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        mw = float(Descriptors.MolWt(mol))
        logp = float(Crippen.MolLogP(mol))
        hbd = int(Lipinski.NumHDonors(mol))
        hba = int(Lipinski.NumHAcceptors(mol))
        violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
        records.append({
            "prediction_smiles": smiles,
            "lipinski_mw": mw,
            "lipinski_logp": logp,
            "lipinski_hbd": hbd,
            "lipinski_hba": hba,
            "lipinski_violations": violations,
            # Conventional Ro5 interpretation permits no more than one violation.
            "lipinski_ro5_pass": violations <= 1,
        })
    descriptors = pd.DataFrame.from_records(records)
    return df.merge(descriptors, on="prediction_smiles", how="left", validate="many_to_one")


def central_band(series: pd.Series, low: float = 0.05, high: float = 0.95):
    values = numeric(series).dropna()
    if values.empty:
        return np.nan, np.nan
    return float(values.quantile(low)), float(values.quantile(high))


def calculate_scores(merged: pd.DataFrame, resolved: dict[str, str | None]):
    out = merged.copy()
    available = lambda key: resolved.get(key) is not None

    for key, col in resolved.items():
        if col:
            out[f"adme_{key}"] = numeric(out[col])

    # Binary probabilities use the conventional 0.5 decision threshold.
    if available("hia"):
        out["flag_hia_favorable"] = out["adme_hia"] >= 0.5
    if available("bioavailability"):
        out["flag_bioavailability_favorable"] = out["adme_bioavailability"] >= 0.5
    if available("pgp"):
        # Pgp_Broccatelli is treated as P-gp inhibition liability.
        out["flag_pgp_favorable"] = out["adme_pgp"] < 0.5

    absorption_flags = [
        col for col in [
            "flag_hia_favorable", "flag_bioavailability_favorable", "flag_pgp_favorable"
        ] if col in out
    ]
    if absorption_flags:
        required = max(1, math.ceil(2 * len(absorption_flags) / 3))
        out["absorption_pass"] = out[absorption_flags].sum(axis=1) >= required

    distribution_flags = []
    for key in ["ppb", "vdss"]:
        if available(key):
            lo, hi = central_band(out[f"adme_{key}"])
            col = f"flag_{key}_non_extreme"
            out[col] = out[f"adme_{key}"].between(lo, hi, inclusive="both")
            distribution_flags.append(col)
    if distribution_flags:
        out["distribution_pass"] = out[distribution_flags].all(axis=1)

    cyp_cols = []
    for key in ["cyp1a2", "cyp2c9", "cyp2c19", "cyp2d6", "cyp3a4"]:
        if available(key):
            col = f"flag_{key}_inhibitor"
            out[col] = out[f"adme_{key}"] >= 0.5
            cyp_cols.append(col)
    if cyp_cols:
        out["cyp_inhibition_burden"] = out[cyp_cols].sum(axis=1)
        out["metabolism_pass"] = out["cyp_inhibition_burden"] <= 1

    excretion_flags = []
    for key in ["clearance_hepatocyte", "clearance_microsome", "half_life"]:
        if available(key):
            lo, hi = central_band(out[f"adme_{key}"])
            col = f"flag_{key}_non_extreme"
            out[col] = out[f"adme_{key}"].between(lo, hi, inclusive="both")
            excretion_flags.append(col)
    if excretion_flags:
        required = max(1, math.ceil(2 * len(excretion_flags) / 3))
        out["excretion_pass"] = out[excretion_flags].sum(axis=1) >= required

    domain_cols = [
        col for col in [
            "absorption_pass", "distribution_pass", "metabolism_pass", "excretion_pass"
        ] if col in out
    ]
    if not domain_cols:
        raise RuntimeError("No ADME domain scores could be calculated.")

    out["domains_available"] = out[domain_cols].notna().sum(axis=1)
    out["adme_domain_score_pct"] = out[domain_cols].mean(axis=1) * 100
    required_domains = min(3, len(domain_cols))
    out["adme_soft_pass"] = out[domain_cols].sum(axis=1) >= required_domains
    return out, domain_cols


def target_and_model_summaries(scored: pd.DataFrame, tools: list[str]):
    target = (
        scored.groupby(["tool", "target_id"], observed=True)
        .agg(
            n_molecules=("molecule_id", "size"),
            adme_soft_pass_pct=("adme_soft_pass", lambda x: 100 * x.mean()),
            median_adme_domain_score=("adme_domain_score_pct", "median"),
        )
        .reset_index()
    )
    model = (
        target.groupby("tool", observed=True)
        .agg(
            n_targets=("target_id", "nunique"),
            median_target_soft_pass_pct=("adme_soft_pass_pct", "median"),
            q1_target_soft_pass_pct=("adme_soft_pass_pct", lambda x: x.quantile(0.25)),
            q3_target_soft_pass_pct=("adme_soft_pass_pct", lambda x: x.quantile(0.75)),
            median_target_domain_score=("median_adme_domain_score", "median"),
        )
        .reindex(tools)
        .reset_index()
    )
    return target, model


def sample_by_tool(df: pd.DataFrame, max_per_tool: int = 3000) -> pd.DataFrame:
    pieces = []
    for _, group in df.groupby("tool", observed=True):
        pieces.append(group.sample(min(len(group), max_per_tool), random_state=17))
    return pd.concat(pieces, ignore_index=True) if pieces else df.iloc[0:0]


def build_figure(
    all_rows: pd.DataFrame,
    valid: pd.DataFrame,
    scored: pd.DataFrame,
    target_summary: pd.DataFrame,
    model_summary: pd.DataFrame,
    resolved: dict[str, str | None],
    tools: list[str],
    output_prefix: Path,
):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })
    palette = sns.color_palette("tab20", n_colors=max(12, len(tools)))
    tool_colors = dict(zip(tools, palette))

    fig = plt.figure(figsize=(17.5, 13.0))
    outer = fig.add_gridspec(
        3, 6, height_ratios=[1.15, 1.75, 1.35],
        left=0.06, right=0.975, bottom=0.065, top=0.925,
        hspace=0.42, wspace=0.55,
    )

    # A: Lipinski Rule-of-Five violation composition.
    ax_a = fig.add_subplot(outer[0, 0:2])
    lipinski = scored[["tool", "lipinski_violations"]].dropna().copy()
    lipinski["violation_group"] = pd.cut(
        lipinski["lipinski_violations"], [-0.1, 0.5, 1.5, np.inf],
        labels=["0 violations", "1 violation", ">=2 violations"],
    )
    lipinski_comp = pd.crosstab(
        lipinski["tool"], lipinski["violation_group"], normalize="index"
    )
    lipinski_comp = lipinski_comp.reindex(
        index=tools,
        columns=["0 violations", "1 violation", ">=2 violations"],
        fill_value=0,
    ) * 100
    lipinski_comp.plot.barh(
        stacked=True, ax=ax_a, width=0.76,
        color=["#4E9F6D", "#A8D08D", "#D95F5F"],
    )
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Molecule composition (%)")
    ax_a.set_ylabel("")
    ax_a.set_title(
        "A. Lipinski Rule-of-Five profile", loc="left", fontweight="bold", pad=30
    )
    ax_a.legend(
        title="Ro5 violations", frameon=False, ncol=3,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7,
    )
    sns.despine(ax=ax_a)

    # C: classification probability/prevalence matrix.
    ax_c = fig.add_subplot(outer[0, 2:6])
    class_specs = [
        ("hia", "HIA positive", True),
        ("bioavailability", "Bioavailability positive", True),
        ("pgp", "P-gp inhibition", True),
        ("bbb", "BBB penetration", True),
    ]
    class_specs = [spec for spec in class_specs if resolved.get(spec[0])]
    matrix = []
    for tool in tools:
        row = []
        subset = scored[scored["tool"] == tool]
        for key, _, _ in class_specs:
            values = numeric(subset[f"adme_{key}"]).dropna()
            row.append(100 * (values >= 0.5).mean() if len(values) else np.nan)
        matrix.append(row)
    matrix = np.asarray(matrix, dtype=float)
    if class_specs:
        sns.heatmap(
            matrix, ax=ax_c, cmap="YlGnBu", vmin=0, vmax=100, annot=True,
            fmt=".1f", linewidths=0.4, linecolor="white",
            xticklabels=[x[1] for x in class_specs], yticklabels=tools,
            cbar_kws={"label": "Predicted-positive prevalence (%)"},
        )
    else:
        ax_c.text(0.5, 0.5, "No classification endpoints resolved", ha="center")
    ax_c.set_title("C. Absorption and distribution probabilities", loc="left", fontweight="bold")
    ax_c.tick_params(axis="x", rotation=25)

    # B: six continuous-property distributions.
    gs_b = outer[1, 0:6].subgridspec(2, 3, wspace=0.34, hspace=0.48)
    continuous_specs = [
        ("solubility", "Aqueous solubility"),
        ("caco2", "Caco-2 permeability"),
        ("ppb", "Plasma protein binding"),
        ("vdss", "Volume of distribution"),
        ("clearance_hepatocyte", "Hepatocyte clearance"),
        ("half_life", "Half-life"),
    ]
    sampled = sample_by_tool(scored)
    for idx, (key, label) in enumerate(continuous_specs):
        ax = fig.add_subplot(gs_b[idx // 3, idx % 3])
        if resolved.get(key):
            plot_df = sampled[["tool", f"adme_{key}"]].dropna()
            sns.boxplot(
                data=plot_df, x=f"adme_{key}", y="tool", order=tools,
                palette=tool_colors, showfliers=False, linewidth=0.65, ax=ax,
            )
            ax.set_xlabel(label)
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelsize=7.2)
            if idx % 3 != 0:
                ax.tick_params(axis="y", left=False, labelleft=False)
        else:
            ax.text(0.5, 0.5, f"{label}\nnot available", ha="center", va="center")
            ax.set_axis_off()
        if idx == 0:
            ax.set_title("B. Continuous ADME property distributions", loc="left", fontweight="bold")
        sns.despine(ax=ax)

    # D: CYP inhibition burden.
    ax_d = fig.add_subplot(outer[2, 0:2])
    if "cyp_inhibition_burden" in scored:
        burden = scored[["tool", "cyp_inhibition_burden"]].dropna().copy()
        burden["group"] = pd.cut(
            burden["cyp_inhibition_burden"], [-0.1, 0.5, 1.5, 2.5, np.inf],
            labels=["0", "1", "2", ">=3"],
        )
        comp = pd.crosstab(burden["tool"], burden["group"], normalize="index")
        comp = comp.reindex(index=tools, columns=["0", "1", "2", ">=3"], fill_value=0) * 100
        comp.plot.barh(
            stacked=True, ax=ax_d,
            color=["#4E9F6D", "#9CCB86", "#F2C66D", "#D95F5F"], width=0.75,
        )
        ax_d.set_xlabel("Target-pooled molecule composition (%)")
        ax_d.set_ylabel("")
        ax_d.legend(
            title="CYPs inhibited", frameon=False, ncol=4,
            loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7,
        )
    else:
        ax_d.text(0.5, 0.5, "CYP endpoints not resolved", ha="center")
    ax_d.set_title(
        "D. Major CYP inhibition burden", loc="left", fontweight="bold", pad=30
    )
    sns.despine(ax=ax_d)

    # E: target-balanced median and IQR.
    ax_e = fig.add_subplot(outer[2, 2:4])
    ms = model_summary.set_index("tool").reindex(tools)
    y = np.arange(len(tools))
    med = ms["median_target_soft_pass_pct"].to_numpy(float)
    q1 = ms["q1_target_soft_pass_pct"].to_numpy(float)
    q3 = ms["q3_target_soft_pass_pct"].to_numpy(float)
    ax_e.errorbar(
        med, y, xerr=np.vstack([med - q1, q3 - med]), fmt="o", color="#1F4E79",
        ecolor="#7EA6C9", elinewidth=2, capsize=3,
    )
    ax_e.set_yticks(y)
    ax_e.set_yticklabels(tools)
    ax_e.invert_yaxis()
    finite_bounds = np.concatenate([q1[np.isfinite(q1)], q3[np.isfinite(q3)]])
    if len(finite_bounds):
        focused_min = max(0, 5 * math.floor((float(finite_bounds.min()) - 3) / 5))
        ax_e.set_xlim(focused_min, 100)
    else:
        ax_e.set_xlim(0, 100)
    ax_e.set_xlabel("Target-level ADME soft-pass rate: median and IQR (%)")
    ax_e.set_title("E. Target-balanced comparative ADME readiness", loc="left", fontweight="bold")
    sns.despine(ax=ax_e)

    # F: target-level distributions.
    ax_f = fig.add_subplot(outer[2, 4:6])
    sns.violinplot(
        data=target_summary, x="tool", y="adme_soft_pass_pct", order=tools,
        palette=tool_colors, inner="quartile", cut=0, linewidth=0.65, ax=ax_f,
    )
    ax_f.set_ylim(0, 100)
    ax_f.set_xlabel("")
    ax_f.set_ylabel("ADME soft-pass molecules per target (%)")
    ax_f.tick_params(axis="x", rotation=55)
    ax_f.set_title("F. Across-target ADME robustness", loc="left", fontweight="bold")
    sns.despine(ax=ax_f)

    fig.suptitle(
        "Comparative ADME profiling of molecules generated by 12 AI models",
        fontsize=16, fontweight="bold",
    )
    fig.savefig(output_prefix.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def analyze_and_plot(input_csv: Path, predictions_csv: Path, outdir: Path):
    all_rows, valid = load_base(input_csv)
    predictions = pd.read_csv(predictions_csv, low_memory=False)
    if "prediction_smiles" not in predictions.columns:
        raise ValueError("Predictions file lacks prediction_smiles.")

    pred_cols = [col for col in predictions.columns if col != "prediction_smiles"]
    resolved = {
        key: resolve_endpoint(pred_cols, aliases)
        for key, aliases in ENDPOINT_ALIASES.items()
    }
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "ADME_endpoint_resolution.json", "w", encoding="utf-8") as handle:
        json.dump(resolved, handle, indent=2)
    print("Resolved endpoints:")
    for key, value in resolved.items():
        print(f"  {key:24s} -> {value}")

    merged = valid.merge(predictions, on="prediction_smiles", how="left", validate="many_to_one")
    marker_cols = [col for col in resolved.values() if col]
    if not marker_cols:
        raise RuntimeError("No requested ADME endpoint columns were resolved.")
    merged = merged[merged[marker_cols].notna().any(axis=1)].copy()
    print("Calculating Lipinski Rule-of-Five descriptors with RDKit...")
    merged = calculate_lipinski_descriptors(merged)
    scored, domain_cols = calculate_scores(merged, resolved)
    tools_present = [tool for tool in TOOL_ORDER if tool in set(all_rows["tool"])]
    tools_present += sorted(set(all_rows["tool"]) - set(tools_present))

    target_summary, model_summary = target_and_model_summaries(scored, tools_present)
    scored.to_csv(outdir / "ADMET_AI_ADME_molecule_level_scores.csv", index=False)
    target_summary.to_csv(outdir / "ADMET_AI_ADME_target_level_summary.csv", index=False)
    model_summary.to_csv(outdir / "ADMET_AI_ADME_model_summary.csv", index=False)

    metadata = {
        "input_csv": str(input_csv),
        "predictions_csv": str(predictions_csv),
        "domain_columns": domain_cols,
        "binary_probability_threshold": 0.5,
        "cyp_metabolism_pass": "no more than 1 of 5 major CYP inhibition flags",
        "continuous_non_extreme_band": "pooled 5th-95th percentile; comparative only",
        "soft_pass_rule": f"at least {min(3, len(domain_cols))} of {len(domain_cols)} available domains",
        "bbb_note": "BBB is displayed but excluded from universal soft-pass scoring",
        "lipinski_rule_of_five": (
            "RDKit descriptors: MW <= 500 Da, MolLogP <= 5, HBD <= 5, "
            "HBA <= 10; compliant when no more than one criterion is violated"
        ),
    }
    with open(outdir / "ADME_analysis_metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    prefix = outdir / "ADMET_AI_ADME_12_Tools_Main"
    build_figure(
        all_rows, valid, scored, target_summary, model_summary,
        resolved, tools_present, prefix,
    )
    print(f"Saved figure: {prefix}.png")
    print(f"Saved figure: {prefix}.pdf")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "plot", "all"], default="all")
    parser.add_argument("--input", type=Path, required=True, help="Harmonized molecule-level input CSV or CSV.GZ")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory for ADME predictions, summaries and figures")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    return parser.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    predictions = args.predictions or (
        args.outdir / "ADMET_AI_unique_smiles_predictions.csv"
    )
    if args.mode in {"predict", "all"}:
        predictions = predict_unique(args.input, args.outdir, args.batch_size)
    if args.mode in {"plot", "all"}:
        if not predictions.exists():
            raise FileNotFoundError(f"Predictions file not found: {predictions}")
        analyze_and_plot(args.input, predictions, args.outdir)


if __name__ == "__main__":
    main()
