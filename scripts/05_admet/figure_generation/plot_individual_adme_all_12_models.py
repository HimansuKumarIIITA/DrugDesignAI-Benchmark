#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create 12 model-specific ADME pages and one combined supplementary PDF.

This script reads the completed molecule-level ADME score table. It does not
run ADMET-AI and does not modify the source results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


TOOL_ORDER = [
    "TargetDiff", "Pocket2Mol", "FlowMol", "DrugFlow", "PFM", "ShEPhERD",
    "FLOWR", "SynFormer", "ReaSyn", "REINVENT4", "PrexSyn", "MolJO",
]

TOOL_ALIASES = {
    "MolJo": "MolJO",
    "Moljo": "MolJO",
    "Shepherd": "ShEPhERD",
    "SHEPHERD": "ShEPhERD",
}

PROBABILITY_ENDPOINTS = [
    ("adme_hia", "HIA positive", "#2C7FB8"),
    ("adme_bioavailability", "Bioavailability positive", "#41AB5D"),
    ("adme_pgp", "P-gp inhibition", "#F28E2B"),
    ("adme_bbb", "BBB penetration", "#756BB1"),
    ("adme_cyp1a2", "CYP1A2 inhibition", "#D95F5F"),
    ("adme_cyp2c9", "CYP2C9 inhibition", "#D95F5F"),
    ("adme_cyp2c19", "CYP2C19 inhibition", "#D95F5F"),
    ("adme_cyp2d6", "CYP2D6 inhibition", "#D95F5F"),
    ("adme_cyp3a4", "CYP3A4 inhibition", "#D95F5F"),
]

CONTINUOUS_ENDPOINTS = [
    ("adme_solubility", "Aqueous solubility"),
    ("adme_caco2", "Caco-2 permeability"),
    ("adme_ppb", "Plasma protein binding"),
    ("adme_vdss", "Volume of distribution"),
    ("adme_clearance_hepatocyte", "Hepatocyte clearance"),
    ("adme_half_life", "Half-life"),
]

PASS_ENDPOINTS = [
    ("lipinski_ro5_pass", "Lipinski Ro5"),
    ("absorption_pass", "Absorption"),
    ("distribution_pass", "Distribution"),
    ("metabolism_pass", "Metabolism"),
    ("excretion_pass", "Excretion"),
    ("adme_soft_pass", "Overall ADME"),
]


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def boolean_values(series: pd.Series) -> pd.Series:
    """Return Boolean-like data as 0/1 while retaining missing values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype("Float64")
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map({
        "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
        "yes": 1.0, "no": 0.0, "t": 1.0, "f": 0.0,
    })
    # Also accepts numeric 0/1 columns imported as floats.
    raw = pd.to_numeric(series, errors="coerce")
    return mapped.fillna(raw.where(raw.isin([0, 1])))


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def percent_positive_probability(df: pd.DataFrame, col: str) -> float:
    if col not in df:
        return np.nan
    x = numeric(df[col]).dropna()
    return 100.0 * x.ge(0.5).mean() if len(x) else np.nan


def percent_true(df: pd.DataFrame, col: str) -> float:
    if col not in df:
        return np.nan
    x = boolean_values(df[col]).dropna()
    return 100.0 * x.mean() if len(x) else np.nan


def style_axis(ax):
    ax.grid(axis="y", color="#BDBDBD", alpha=0.30, linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_letter(ax, letter: str):
    ax.text(
        -0.13, 1.08, letter, transform=ax.transAxes,
        fontsize=18, fontweight="bold", ha="left", va="top",
    )


def add_endpoint_prevalence(ax, df):
    records = []
    for col, label, color in PROBABILITY_ENDPOINTS:
        if col in df:
            records.append((label, percent_positive_probability(df, col), color))
    labels = [x[0] for x in records]
    values = np.array([x[1] for x in records], dtype=float)
    colors = [x[2] for x in records]
    y = np.arange(len(records))
    ax.barh(y, values, color=colors, height=0.70, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Predicted-positive molecules (%)")
    ax.set_title("Predicted ADME endpoint prevalence", fontsize=11, pad=8)
    for yi, val in zip(y, values):
        if np.isfinite(val):
            ax.text(min(val + 1.2, 98), yi, f"{val:.1f}", va="center", fontsize=7.5)
    style_axis(ax)
    panel_letter(ax, "A")


def add_continuous_distributions(container, fig, df):
    gs = container.subgridspec(2, 3, wspace=0.34, hspace=0.58)
    first_ax = None
    for idx, (col, label) in enumerate(CONTINUOUS_ENDPOINTS):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        if first_ax is None:
            first_ax = ax
        if col in df:
            x = numeric(df[col]).replace([np.inf, -np.inf], np.nan).dropna()
        else:
            x = pd.Series(dtype=float)
        if len(x):
            # Percentile clipping affects display only and prevents extreme tails
            # from compressing the central distribution.
            lo, hi = x.quantile([0.01, 0.99])
            shown = x[x.between(lo, hi, inclusive="both")]
            ax.hist(shown, bins=30, color="#4C8FBD", alpha=0.90, edgecolor="white", linewidth=0.20)
            median = x.median()
            ax.axvline(median, color="#D95F02", linestyle="--", linewidth=1.25)
            ax.text(
                0.98, 0.92, f"median = {median:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.0,
            )
        else:
            ax.text(0.5, 0.5, "Not available", transform=ax.transAxes, ha="center")
        ax.set_title(label, fontsize=8.5, pad=3)
        ax.set_ylabel("Count", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#BDBDBD", alpha=0.25, linewidth=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if first_ax is not None:
        first_ax.text(
            -0.18, 1.38, "B", transform=first_ax.transAxes,
            fontsize=18, fontweight="bold", ha="left", va="top",
        )
        first_ax.text(
            1.68, 1.38, "Continuous ADME property distributions",
            transform=first_ax.transAxes, fontsize=11, ha="center", va="top",
        )


def add_pass_profile(ax, df):
    records = []
    for col, label in PASS_ENDPOINTS:
        if col in df:
            records.append((label, percent_true(df, col)))
    labels = [x[0] for x in records]
    values = np.array([x[1] for x in records], dtype=float)
    colors = ["#6BAED6", "#74C476", "#74C476", "#F2C66D", "#74C476", "#2C7FB8"][:len(records)]
    x = np.arange(len(records))
    ax.bar(x, values, color=colors, width=0.72, edgecolor="none")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.2)
    ax.set_ylabel("Molecules passing criterion (%)")
    ax.set_title("ADME domain and Lipinski pass profile", fontsize=11, pad=8)
    for xi, val in zip(x, values):
        if np.isfinite(val):
            ax.text(xi, val + 2.0, f"{val:.1f}", ha="center", fontsize=8)
    style_axis(ax)
    panel_letter(ax, "C")


def category_composition(values: pd.Series, bins, labels):
    x = numeric(values).dropna()
    if x.empty:
        return pd.Series(0.0, index=labels)
    cats = pd.cut(x, bins=bins, labels=labels, include_lowest=True, right=True)
    return cats.value_counts(normalize=True, sort=False).reindex(labels, fill_value=0) * 100


def add_burden_profiles(container, fig, df):
    gs = container.subgridspec(1, 2, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    cyp_labels = ["0", "1", "2", ">=3"]
    if "cyp_inhibition_burden" in df:
        cyp = category_composition(
            df["cyp_inhibition_burden"], [-0.1, 0.5, 1.5, 2.5, np.inf], cyp_labels
        )
    else:
        cyp = pd.Series(0.0, index=cyp_labels)
    ax1.bar(cyp.index, cyp.values, color=["#4E9F6D", "#9CCB86", "#F2C66D", "#D95F5F"])
    ax1.set_title("Major CYPs inhibited", fontsize=9)
    ax1.set_xlabel("Number of CYP endpoints")
    ax1.set_ylabel("Molecules (%)")
    for i, val in enumerate(cyp.values):
        ax1.text(i, val + 1.0, f"{val:.1f}", ha="center", fontsize=7.5)

    ro5_labels = ["0", "1", ">=2"]
    if "lipinski_violations" in df:
        ro5 = category_composition(
            df["lipinski_violations"], [-0.1, 0.5, 1.5, np.inf], ro5_labels
        )
    else:
        ro5 = pd.Series(0.0, index=ro5_labels)
    ax2.bar(ro5.index, ro5.values, color=["#4E9F6D", "#A8D08D", "#D95F5F"])
    ax2.set_title("Lipinski Rule-of-Five violations", fontsize=9)
    ax2.set_xlabel("Number of violations")
    ax2.set_ylabel("Molecules (%)")
    for i, val in enumerate(ro5.values):
        ax2.text(i, val + 1.0, f"{val:.1f}", ha="center", fontsize=7.5)

    ymax = max(10.0, float(max(cyp.max(), ro5.max())) * 1.16)
    for ax in (ax1, ax2):
        ax.set_ylim(0, min(108, ymax))
        ax.tick_params(labelsize=8)
        style_axis(ax)
    ax1.text(
        -0.23, 1.15, "D", transform=ax1.transAxes,
        fontsize=18, fontweight="bold", ha="left", va="top",
    )
    ax1.text(
        1.12, 1.15, "Per-molecule metabolic and physicochemical burden",
        transform=ax1.transAxes, fontsize=11, ha="center", va="top",
    )


def build_page(tool: str, df: pd.DataFrame):
    fig = plt.figure(figsize=(13.1, 10.0), facecolor="white")
    outer = fig.add_gridspec(
        2, 2, left=0.075, right=0.975, bottom=0.105, top=0.875,
        hspace=0.48, wspace=0.34,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    add_endpoint_prevalence(ax_a, df)
    add_continuous_distributions(outer[0, 1], fig, df)

    ax_c = fig.add_subplot(outer[1, 0])
    add_pass_profile(ax_c, df)
    add_burden_profiles(outer[1, 1], fig, df)

    n_rows = len(df)
    n_smiles = df["prediction_smiles"].nunique() if "prediction_smiles" in df else n_rows
    n_targets = df["target_id"].nunique() if "target_id" in df else np.nan
    target_text = "NA" if pd.isna(n_targets) else f"{int(n_targets):,}"

    fig.suptitle(
        f"ADMET-AI ADME profiling of {tool}-generated molecules",
        fontsize=20, fontweight="bold", y=0.965,
    )
    fig.text(
        0.01, 0.020,
        f"n = {n_rows:,} molecule records ({n_smiles:,} unique SMILES) across "
        f"{target_text} targets; predicted-positive threshold = 0.5.",
        fontsize=8.5, ha="left",
    )
    fig.text(
        0.99, 0.020,
        "Distribution and excretion pass bands are comparative pooled 5th-95th percentile ranges.",
        fontsize=7.8, ha="right", color="#555555",
    )
    return fig


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        type=Path,
        default=Path("../ADMET_AI_ADME_molecule_level_scores.csv"),
        help="Molecule-level scores CSV from the combined ADME pipeline.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("."),
        help="Directory for individual pages and the combined supplementary PDF.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    individual_dir = args.outdir / "individual_ADME_figures"
    individual_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.scores, low_memory=False)
    required = {"tool", "target_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["tool"] = df["tool"].replace(TOOL_ALIASES)

    tools_present = [t for t in TOOL_ORDER if t in set(df["tool"])]
    extras = sorted(set(df["tool"]) - set(tools_present))
    tools_present.extend(extras)
    if not tools_present:
        raise RuntimeError("No tools were found in the scores table.")

    combined_path = args.outdir / "Supplementary_Figure_ADMETAI_ADME_All_12_Models.pdf"
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": args.dpi,
    })

    with PdfPages(combined_path, metadata={
        "Title": "Supplementary Figure - ADMET-AI ADME profiles across 12 generative models",
        "Subject": "Model-specific ADME profiles of generated molecules",
        "Author": "Himansu Kumar",
    }) as combined_pdf:
        for page_number, tool in enumerate(tools_present, start=1):
            subset = df[df["tool"].eq(tool)].copy()
            print(f"[{page_number}/{len(tools_present)}] Plotting {tool}: {len(subset):,} rows")
            fig = build_page(tool, subset)
            individual_pdf = individual_dir / f"Figure_{safe_name(tool)}_ADMETAI_ADME.pdf"
            individual_png = individual_dir / f"Figure_{safe_name(tool)}_ADMETAI_ADME.png"
            fig.savefig(individual_pdf, facecolor="white")
            fig.savefig(individual_png, dpi=args.dpi, facecolor="white")
            combined_pdf.savefig(fig, facecolor="white")
            plt.close(fig)

    print(f"Combined supplementary PDF: {combined_path}")
    print(f"Individual PDF/PNG files: {individual_dir}")


if __name__ == "__main__":
    main()
