#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Universal ADMET-AI toxicity-only figure generator for one tool.

This script reads ADMET-AI prediction chunks and standardized tables
and generates a consistent supplementary toxicity figure for each tool.
"""

from pathlib import Path
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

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

ALL_TOX_ENDPOINTS = GENERAL_TOX_ENDPOINTS + NUCLEAR_RECEPTOR_ENDPOINTS + STRESS_RESPONSE_ENDPOINTS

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
}


def setup_plotting():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, label):
    ax.text(
        -0.13,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def read_prediction_chunks(pred_dir):
    pred_dir = Path(pred_dir)
    files = sorted(pred_dir.glob("*_admet_ai_predictions.csv"))

    if not files:
        files = sorted(pred_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No ADMET-AI prediction CSV files found in: {pred_dir}")

    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["prediction_chunk_file"] = str(f)
        dfs.append(d)

    df = pd.concat(dfs, ignore_index=True)

    key_cols = [c for c in ["molecule_id", "smiles"] if c in df.columns]
    if key_cols:
        df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)

    return df, files


def available(df, endpoints):
    return [e for e in endpoints if e in df.columns]


def make_endpoint_summary(df, endpoints, threshold):
    rows = []

    for ep in endpoints:
        x = pd.to_numeric(df[ep], errors="coerce").dropna()
        if len(x) == 0:
            continue

        rows.append({
            "endpoint": ep,
            "label": LABELS.get(ep, ep),
            "mean": x.mean(),
            "median": x.median(),
            "q05": x.quantile(0.05),
            "q25": x.quantile(0.25),
            "q75": x.quantile(0.75),
            "q95": x.quantile(0.95),
            "predicted_positive_fraction": (x >= threshold).mean(),
            "predicted_positive_percent": (x >= threshold).mean() * 100.0,
        })

    return pd.DataFrame(rows)


def make_molecule_burden(df, endpoints, threshold):
    tox_values = df[endpoints].apply(pd.to_numeric, errors="coerce")
    tox_flags = tox_values >= threshold

    burden = pd.DataFrame(index=df.index)
    burden["toxicity_positive_count_all"] = tox_flags.sum(axis=1)
    burden["toxicity_positive_fraction_all"] = tox_flags.mean(axis=1)
    burden["any_toxicity_positive"] = tox_flags.any(axis=1).astype(int)
    burden["mean_toxicity_probability"] = tox_values.mean(axis=1)
    burden["max_toxicity_probability"] = tox_values.max(axis=1)

    return burden


def make_class_summary(df, endpoints, threshold):
    class_defs = [
        ("General toxicity", [e for e in GENERAL_TOX_ENDPOINTS if e in endpoints]),
        ("Nuclear receptor", [e for e in NUCLEAR_RECEPTOR_ENDPOINTS if e in endpoints]),
        ("Stress response", [e for e in STRESS_RESPONSE_ENDPOINTS if e in endpoints]),
    ]

    rows = []

    for class_name, eps in class_defs:
        if not eps:
            continue

        values = df[eps].apply(pd.to_numeric, errors="coerce")
        flags = values >= threshold

        rows.append({
            "class": class_name,
            "n_endpoints": len(eps),
            "mean_endpoint_predicted_positive_percent": flags.mean(axis=0).mean() * 100.0,
            "molecules_with_at_least_one_positive_percent": flags.any(axis=1).mean() * 100.0,
            "mean_positive_endpoint_count_per_molecule": flags.sum(axis=1).mean(),
        })

    return pd.DataFrame(rows)


def draw_barh(ax, labels, values, xlabel, title, xlim=None):
    y = np.arange(len(labels))
    ax.barh(y, values)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    if xlim is not None:
        ax.set_xlim(*xlim)

    ax.grid(axis="x", alpha=0.25, linewidth=0.5)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Bar-value labels intentionally omitted for cleaner cross-tool supplementary figures.
    # Exact endpoint percentages are stored in figure_toxicity_endpoint_summary.tsv


def draw_boxplot(ax, df, endpoints, threshold, title):
    data = []
    labels = []

    for ep in endpoints:
        if ep in df.columns:
            x = pd.to_numeric(df[ep], errors="coerce").dropna()
            if len(x):
                data.append(x.values)
                labels.append(LABELS.get(ep, ep))

    bp = ax.boxplot(
        data,
        vert=False,
        labels=labels,
        showfliers=False,
        patch_artist=True,
        widths=0.65,
    )

    for box in bp["boxes"]:
        box.set_alpha(0.65)
        box.set_linewidth(0.7)

    for med in bp["medians"]:
        med.set_linewidth(1.2)

    ax.axvline(threshold, linestyle="--", linewidth=0.9, alpha=0.65)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)


def clean_tool_name_for_file(tool_name):
    return (
        tool_name
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tool-name", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    setup_plotting()

    tool_name = args.tool_name
    pred_dir = Path(args.pred_dir)
    outdir = Path(args.outdir)
    fig_dir = outdir / "supplementary_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, files = read_prediction_chunks(pred_dir)
    tox_eps = available(df, ALL_TOX_ENDPOINTS)

    if not tox_eps:
        raise ValueError(f"No toxicity endpoints found for {tool_name}")

    endpoint_df = make_endpoint_summary(df, tox_eps, args.threshold)
    burden_df = make_molecule_burden(df, tox_eps, args.threshold)
    class_df = make_class_summary(df, tox_eps, args.threshold)

    endpoint_df.to_csv(outdir / "figure_toxicity_endpoint_summary.tsv", sep="\t", index=False)
    burden_df.to_csv(outdir / "figure_molecule_toxicity_burden.tsv", sep="\t", index=False)
    class_df.to_csv(outdir / "figure_toxicity_class_summary.tsv", sep="\t", index=False)

    fig = plt.figure(figsize=(14.5, 10.0))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.36)

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    # A. Toxicity endpoint prevalence
    ep_plot = endpoint_df.sort_values("predicted_positive_percent", ascending=True)
    xmax = max(5, ep_plot["predicted_positive_percent"].max() * 1.18)

    draw_barh(
        axA,
        ep_plot["label"].tolist(),
        ep_plot["predicted_positive_percent"].values,
        xlabel="Predicted positive (%)",
        title="Toxicity liability prevalence",
        xlim=(0, xmax),
    )
    panel_label(axA, "A")

    # B. General/clinical toxicity probability distributions
    direct_eps = [e for e in GENERAL_TOX_ENDPOINTS if e in tox_eps]
    direct_order = (
        endpoint_df[endpoint_df["endpoint"].isin(direct_eps)]
        .sort_values("median", ascending=True)["endpoint"]
        .tolist()
    )

    draw_boxplot(
        axB,
        df,
        direct_order,
        threshold=args.threshold,
        title="Clinical-toxicity probability distributions",
    )
    panel_label(axB, "B")

    # C. Per-molecule toxicity burden
    counts = burden_df["toxicity_positive_count_all"].astype(int)

    bin_labels = ["0", "1", "2", "3", "4–5", "≥6"]
    bin_counts = [
        (counts == 0).sum(),
        (counts == 1).sum(),
        (counts == 2).sum(),
        (counts == 3).sum(),
        ((counts >= 4) & (counts <= 5)).sum(),
        (counts >= 6).sum(),
    ]

    bin_percent = np.array(bin_counts, dtype=float) / len(counts) * 100.0
    x = np.arange(len(bin_labels))

    axC.bar(x, bin_percent, width=0.68)
    axC.set_xticks(x)
    axC.set_xticklabels(bin_labels)
    axC.set_ylabel("Molecules (%)")
    axC.set_xlabel("Number of toxicity endpoints predicted positive")
    axC.set_title("Per-molecule multi-endpoint toxicity burden")
    axC.grid(axis="y", alpha=0.25, linewidth=0.5)

    for xi, yi in zip(x, bin_percent):
        axC.text(
            xi,
            yi + max(0.25, bin_percent.max() * 0.02),
            f"{yi:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for spine in ["top", "right"]:
        axC.spines[spine].set_visible(False)

    panel_label(axC, "C")

    # D. Mechanistic class burden
    class_order = ["General toxicity", "Nuclear receptor", "Stress response"]
    class_df["class"] = pd.Categorical(class_df["class"], categories=class_order, ordered=True)
    class_df = class_df.sort_values("class")

    x = np.arange(len(class_df))
    width = 0.36

    vals_endpoint = class_df["mean_endpoint_predicted_positive_percent"].values
    vals_any = class_df["molecules_with_at_least_one_positive_percent"].values

    axD.bar(x - width / 2, vals_endpoint, width=width, label="Mean endpoint positive")
    axD.bar(x + width / 2, vals_any, width=width, label="≥1 endpoint positive")

    axD.set_xticks(x)
    axD.set_xticklabels(class_df["class"].tolist(), rotation=18, ha="right")
    axD.set_ylabel("Molecules or endpoints (%)")
    axD.set_title("Toxicity burden by mechanistic class")
    axD.grid(axis="y", alpha=0.25, linewidth=0.5)
    axD.legend(frameon=False, loc="upper right")

    ymax = max(vals_endpoint.max(), vals_any.max()) if len(vals_endpoint) else 1
    for xi, v1, v2 in zip(x, vals_endpoint, vals_any):
        axD.text(xi - width / 2, v1 + max(0.3, ymax * 0.015), f"{v1:.1f}", ha="center", fontsize=7)
        axD.text(xi + width / 2, v2 + max(0.3, ymax * 0.015), f"{v2:.1f}", ha="center", fontsize=7)

    for spine in ["top", "right"]:
        axD.spines[spine].set_visible(False)

    panel_label(axD, "D")

    n_mols = len(df)
    n_targets = df["target_id"].nunique() if "target_id" in df.columns else "NA"

    fig.suptitle(
        f"ADMET-AI toxicity profiling of {tool_name}-generated molecules",
        fontsize=16,
        fontweight="bold",
        y=0.985,
    )

    fig.text(
        0.01,
        0.01,
        f"n = {n_mols:,} molecules across {n_targets} targets; predicted-positive threshold = {args.threshold}.",
        fontsize=8,
    )

    tool_safe = clean_tool_name_for_file(tool_name)

    out_png = fig_dir / f"Figure_{tool_safe}_ADMETAI_ToxicityOnly_Nature.png"
    out_pdf = fig_dir / f"Figure_{tool_safe}_ADMETAI_ToxicityOnly_Nature.pdf"
    out_svg = fig_dir / f"Figure_{tool_safe}_ADMETAI_ToxicityOnly_Nature.svg"

    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)

    print("[DONE]")
    print(f"[FIG] {out_png}")
    print(f"[FIG] {out_pdf}")
    print(f"[FIG] {out_svg}")
    print(f"[TABLE] {outdir / 'figure_toxicity_endpoint_summary.tsv'}")
    print(f"[TABLE] {outdir / 'figure_molecule_toxicity_burden.tsv'}")
    print(f"[TABLE] {outdir / 'figure_toxicity_class_summary.tsv'}")


if __name__ == "__main__":
    main()
