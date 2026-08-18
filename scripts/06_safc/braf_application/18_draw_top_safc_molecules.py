#!/usr/bin/env python3
"""Draw the top-k SAFC-scoring molecules for every generative method."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_ROOT = REPO_ROOT / "result/06_safc/braf_safc_scores"
DEFAULT_INPUT = (
    PREDICTION_ROOT
    / "all_12_workflows_braf_3skc_safc_extra_trees.csv"
)
DEFAULT_OUTPUT = REPO_ROOT / "figure/supplementary/06_safc/top5_molecules_by_method"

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

REGULAR_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
BOLD_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def centered_text(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str = "#222222",
) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    draw.text((center_x - width / 2, y), text, font=font, fill=fill)


def draw_molecule_card(
    row: pd.Series,
    output_path: Path,
    width: int,
    height: int,
) -> None:
    smiles = str(row.get("canonical_smiles") or row["smiles"])
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse {row['identifier']}: {smiles}")
    rdDepictor.Compute2DCoords(molecule)

    title_font = ImageFont.truetype(str(BOLD_FONT), max(34, round(width * 0.031)))
    metric_font = ImageFont.truetype(str(REGULAR_FONT), max(25, round(width * 0.020)))
    canvas = Image.new("RGB", (width, height), "white")
    canvas_draw = ImageDraw.Draw(canvas)

    title_y = round(height * 0.030)
    header_line_y = round(height * 0.105)
    centered_text(canvas_draw, width // 2, title_y, str(row["tool"]), title_font)
    canvas_draw.line(
        [(round(width * 0.045), header_line_y), (round(width * 0.955), header_line_y)],
        fill="#D0D0D0",
        width=max(2, width // 700),
    )

    molecule_width = round(width * 0.90)
    molecule_height = round(height * 0.675)
    draw_options = rdMolDraw2D.MolDrawOptions()
    draw_options.padding = 0.08
    draw_options.bondLineWidth = 2.4
    draw_options.minFontSize = 16
    draw_options.maxFontSize = 38
    structure = Draw.MolToImage(
        molecule,
        size=(molecule_width, molecule_height),
        fitImage=True,
        options=draw_options,
    ).convert("RGB")
    structure_x = (width - molecule_width) // 2
    structure_y = round(height * 0.120)
    canvas.paste(structure, (structure_x, structure_y))

    metrics_line_y = round(height * 0.815)
    canvas_draw.line(
        [(round(width * 0.045), metrics_line_y), (round(width * 0.955), metrics_line_y)],
        fill="#D0D0D0",
        width=max(2, width // 700),
    )
    left_x = round(width * 0.27)
    right_x = round(width * 0.73)
    first_y = round(height * 0.845)
    second_y = round(height * 0.915)
    centered_text(canvas_draw, left_x, first_y, f"SA: {float(row['normalized_sa']):.3f}", metric_font)
    centered_text(canvas_draw, right_x, first_y, f"QED: {float(row['qed']):.3f}", metric_font)
    centered_text(canvas_draw, left_x, second_y, f"Vina score: {float(row['vina_score']):.3f}", metric_font)
    centered_text(
        canvas_draw,
        right_x,
        second_y,
        f"SAFC score: {float(row['safc_extra_trees_score']):.4f}",
        metric_font,
    )

    border_width = max(2, width // 650)
    canvas_draw.rectangle(
        [(border_width // 2, border_width // 2), (width - border_width, height - border_width)],
        outline="#444444",
        width=border_width,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1100)
    args = parser.parse_args()
    if args.top_k < 1 or args.width < 600 or args.height < 500:
        parser.error("top-k must be positive and image dimensions must be at least 600x500")
    for font_path in (REGULAR_FONT, BOLD_FONT):
        if not font_path.exists():
            raise FileNotFoundError(f"Required font not found: {font_path}")

    frame = pd.read_csv(args.input)
    required = {
        "tool",
        "identifier",
        "smiles",
        "qed",
        "normalized_sa",
        "vina_score",
        "safc_extra_trees_score",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing required columns: {sorted(missing)}")
    methods = set(frame["tool"].dropna())
    if methods != set(METHOD_ORDER):
        raise RuntimeError(
            f"Method mismatch: missing={sorted(set(METHOD_ORDER) - methods)}, "
            f"unknown={sorted(methods - set(METHOD_ORDER))}"
        )
    numeric_columns = ["qed", "normalized_sa", "vina_score", "safc_extra_trees_score"]
    if frame[numeric_columns].isna().any().any():
        raise RuntimeError("One or more annotation columns contain missing values")

    manifest_rows: list[dict] = []
    for method in METHOD_ORDER:
        ranked = (
            frame[frame["tool"] == method]
            .sort_values(["safc_extra_trees_score", "identifier"], ascending=[False, True])
            .head(args.top_k)
            .reset_index(drop=True)
        )
        if len(ranked) != args.top_k:
            raise RuntimeError(f"{method} has only {len(ranked)} rows; requested top {args.top_k}")
        method_dir = args.output_dir / safe_name(method)
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
            output_path = method_dir / f"{safe_name(method)}_top{rank:02d}.png"
            draw_molecule_card(row, output_path, args.width, args.height)
            manifest_rows.append({
                "tool": method,
                "tool_rank": rank,
                "identifier": row["identifier"],
                "smiles": row["smiles"],
                "canonical_smiles": row.get("canonical_smiles", ""),
                "normalized_sa": float(row["normalized_sa"]),
                "qed": float(row["qed"]),
                "vina_score": float(row["vina_score"]),
                "safc_extra_trees_score": float(row["safc_extra_trees_score"]),
                "image_file": str(output_path.resolve()),
            })

    manifest = pd.DataFrame(manifest_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "top_molecule_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Generated {len(manifest)} molecule images in {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    print(manifest.groupby("tool", sort=False)["safc_extra_trees_score"].agg(["count", "min", "max"]).to_string())


if __name__ == "__main__":
    main()
