#!/usr/bin/env python3
"""Plot SAFC score distributions for the 12 generative methods."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_ROOT = REPO_ROOT / "result/06_safc/braf_safc_scores"
DEFAULT_INPUT = (
    PREDICTION_ROOT
    / "all_12_workflows_braf_3skc_safc_extra_trees.csv"
)
DEFAULT_OUTPUT = REPO_ROOT / "figure/supplementary/06_safc/score_distributions"

METHOD_ORDER = [
    "DrugFlow",
    "FLOWR",
    "FlowMol",
    "MolJO",
    "PFM",
    "Pocket2Mol",
    "REINVENT4",
    "ShEPhERD",
    "TargetDiff",
    "PrexSyn",
    "ReaSyn",
    "SynFormer",
]

PALETTE = [
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
    "#B07AA1",
    "#59A14F",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--score-column", default="safc_extra_trees_score")
    parser.add_argument(
        "--title",
        default="SAFC Score Distribution Across Generative Methods",
    )
    parser.add_argument(
        "--output-stem",
        default="safc_score_violin_12_methods",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    required = {"tool", args.score_column}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {sorted(missing)}")
    unknown = sorted(set(frame["tool"].dropna()) - set(METHOD_ORDER))
    absent = sorted(set(METHOD_ORDER) - set(frame["tool"].dropna()))
    if unknown or absent:
        raise RuntimeError(f"Method mismatch: unknown={unknown}, absent={absent}")
    if frame[args.score_column].isna().any():
        raise RuntimeError(f"{args.score_column} contains missing values")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(24, 10))

    sns.violinplot(
        data=frame,
        x="tool",
        y=args.score_column,
        order=METHOD_ORDER,
        hue="tool",
        hue_order=METHOD_ORDER,
        palette=PALETTE,
        inner="box",
        cut=0,
        density_norm="width",
        bw_adjust=0.8,
        linewidth=1.8,
        saturation=0.9,
        width=0.88,
        legend=False,
        ax=ax,
    )

    ax.axhline(
        args.threshold,
        color="#2D2D2D",
        linestyle="--",
        linewidth=2.2,
        zorder=4,
    )
    ax.set_title(
        args.title,
        fontsize=27,
        pad=20,
        weight="normal",
    )
    ax.set_xlabel("")
    ax.set_ylabel("SAFC Score", fontsize=24)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=18, width=1.5, length=6)
    ax.tick_params(axis="x", labelsize=18, width=1.5, length=0, pad=8)
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", rotation_mode="anchor")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#2F2F2F")
        spine.set_linewidth(1.6)
    ax.grid(False)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.25)
    stem = args.output_dir / args.output_stem
    fig.savefig(stem.with_suffix(".png"), dpi=220, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)

    counts = frame.groupby("tool")[args.score_column].count().reindex(METHOD_ORDER)
    means = frame.groupby("tool")[args.score_column].mean().reindex(METHOD_ORDER)
    print(f"Saved: {stem}.png/.pdf/.svg")
    print(pd.DataFrame({"n": counts, "mean": means}).to_string())


if __name__ == "__main__":
    main()
