#!/usr/bin/env python3
"""Draw each method's top SAFC molecules using the original card layout.

By default, the script reads the combined 12-method ExtraTrees prediction CSV,
selects the top five molecules per method, and overwrites the corresponding PNG
files. Images contain only the model name and requested metric annotations.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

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

METHODS = [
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

METRIC_COLUMNS = {
    "sa": ("normalized_sa", "sa_score", "sa"),
    "qed": ("qed",),
    "vina": ("vina_score", "vina"),
    "safc": ("safc_extra_trees_score", "safc_score", "safc"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw per-method top-N molecules ranked by SAFC score."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--image-width", type=int, default=900)
    parser.add_argument("--image-height", type=int, default=700)
    parser.add_argument("--mol-width", type=int, default=820)
    parser.add_argument("--mol-height", type=int, default=520)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Defaults to <output-dir>/top_molecule_manifest.csv.",
    )
    return parser.parse_args()


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(str(value).strip())
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def get_value(row: dict[str, str], aliases: tuple[str, ...]) -> float | None:
    for name in aliases:
        value = safe_float(row.get(name))
        if value is not None:
            return value
    return None


def fmt_metric(value: float | None, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return name.strip("_") or "unknown"


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for directory in (
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/dejavu"),
    ):
        path = directory / filename
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int) -> ImageFont.ImageFont:
    for size in range(26, 17, -1):
        font = load_font(size)
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_width:
            return font
    return load_font(18)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def draw_labeled_molecule(
    row: dict[str, str],
    model_name: str,
    metrics: dict[str, float | None],
    out_path: Path,
    image_size: tuple[int, int],
    mol_size: tuple[int, int],
) -> None:
    smiles = (row.get("canonical_smiles") or row.get("smiles") or "").strip()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")
    rdDepictor.Compute2DCoords(molecule)

    canvas = Image.new("RGB", image_size, "white")
    canvas_draw = ImageDraw.Draw(canvas)
    margin_x = 36
    canvas_draw.text(
        (margin_x, 24),
        model_name,
        fill=(20, 24, 32),
        font=load_font(36, bold=True),
    )
    metric_text = (
        f"SA: {fmt_metric(metrics['sa'])}    "
        f"QED: {fmt_metric(metrics['qed'])}    "
        f"Vina score: {fmt_metric(metrics['vina'])}    "
        f"SAFC score: {fmt_metric(metrics['safc'], 4)}"
    )
    metric_font = fit_font(canvas_draw, metric_text, image_size[0] - 2 * margin_x)
    canvas_draw.text(
        (margin_x, 78),
        metric_text,
        fill=(48, 55, 65),
        font=metric_font,
    )

    options = rdMolDraw2D.MolDrawOptions()
    options.padding = 0.08
    options.bondLineWidth = 2.0
    molecule_image = Draw.MolToImage(
        molecule,
        size=mol_size,
        fitImage=True,
        kekulize=True,
        options=options,
    ).convert("RGB")
    molecule_x = (image_size[0] - molecule_image.width) // 2
    canvas.paste(molecule_image, (molecule_x, 145))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)


def main() -> None:
    args = parse_args()
    if args.top_n < 1:
        raise SystemExit("--top-n must be at least 1")
    if args.mol_width > args.image_width or args.mol_height + 145 > args.image_height:
        raise SystemExit("Molecule dimensions do not fit within the image canvas")
    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    rows = load_rows(args.input)
    present_methods = {str(row.get("tool", "")).strip() for row in rows}
    expected_methods = set(METHODS)
    if present_methods != expected_methods:
        raise RuntimeError(
            f"Method mismatch: missing={sorted(expected_methods - present_methods)}, "
            f"unknown={sorted(present_methods - expected_methods)}"
        )

    manifest_rows: list[dict[str, object]] = []
    for model_name in METHODS:
        scored_rows = []
        for row in rows:
            if str(row.get("tool", "")).strip() != model_name:
                continue
            metrics = {
                metric: get_value(row, aliases)
                for metric, aliases in METRIC_COLUMNS.items()
            }
            if all(value is not None for value in metrics.values()):
                scored_rows.append((row, metrics))

        scored_rows.sort(
            key=lambda item: (
                -float(item[1]["safc"]),
                str(item[0].get("identifier", "")),
            )
        )
        selected = scored_rows[: args.top_n]
        if len(selected) != args.top_n:
            raise RuntimeError(
                f"{model_name} has only {len(selected)} complete rows; "
                f"requested top {args.top_n}"
            )

        model_dir = args.output_dir / safe_name(model_name)
        for rank, (row, metrics) in enumerate(selected, start=1):
            out_path = model_dir / f"{safe_name(model_name)}_top{rank:02d}.png"
            draw_labeled_molecule(
                row,
                model_name,
                metrics,
                out_path,
                (args.image_width, args.image_height),
                (args.mol_width, args.mol_height),
            )
            manifest_rows.append(
                {
                    "tool": model_name,
                    "tool_rank": rank,
                    "identifier": row.get("identifier", ""),
                    "smiles": row.get("smiles", ""),
                    "canonical_smiles": row.get("canonical_smiles", ""),
                    "normalized_sa": metrics["sa"],
                    "qed": metrics["qed"],
                    "vina_score": metrics["vina"],
                    "safc_extra_trees_score": metrics["safc"],
                    "image_file": str(out_path.resolve()),
                }
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest or args.output_dir / "top_molecule_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Generated {len(manifest_rows)} molecule images in {args.output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()

