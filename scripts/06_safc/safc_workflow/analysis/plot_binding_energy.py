#!/usr/bin/env python3
"""Plot endpoint/effective MM/GB(PB)SA delta-energy estimates."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PLOT_DPI = 300


def infer_method(path: Path, requested: str | None) -> str:
    if requested:
        return requested.upper()
    name = path.name.upper()
    text = path.read_text(errors="ignore", encoding="utf-8")[:500]
    if "MMPBSA" in name or "POISSON BOLTZMANN" in text.upper():
        return "MMPBSA"
    if "MMGBSA" in name or "GENERALIZED BORN" in text.upper():
        return "MMGBSA"
    return "MMPBSA" if "PB" in str(path).upper() else "MMGBSA"


def method_label(method: str) -> str:
    method = method.upper()
    if method == "MMPBSA":
        return "MM/PBSA"
    if method == "MMGBSA":
        return "MM/GBSA"
    return method


def read_delta_table(csv_path: Path) -> list[dict[str, float]]:
    lines = csv_path.read_text(errors="ignore", encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        if line.strip().lower() == "delta energy terms":
            block = []
            for row in lines[idx + 1 :]:
                if not row.strip():
                    if block:
                        break
                    continue
                block.append(row)
            reader = csv.DictReader(StringIO("\n".join(block)))
            data: list[dict[str, float]] = []
            for row_number, row in enumerate(reader, 1):
                parsed: dict[str, float] = {}
                for key, value in row.items():
                    if key is None or value is None or value.strip() == "":
                        continue
                    try:
                        parsed[key.strip()] = float(value)
                    except ValueError as exc:
                        raise SystemExit(
                            f"Non-numeric value in Delta Energy Terms row {row_number}: "
                            f"{key}={value!r}"
                        ) from exc
                if parsed:
                    data.append(parsed)
            if data:
                return data
    raise SystemExit(f"Could not find Delta Energy Terms in {csv_path}")


def validate_delta_data(data: list[dict[str, float]]) -> None:
    required = {"Frame #", "TOTAL"}
    for row_number, row in enumerate(data, 1):
        missing = required - row.keys()
        if missing:
            raise SystemExit(
                f"Delta Energy Terms row {row_number} is missing: "
                f"{', '.join(sorted(missing))}"
            )
        for name, value in row.items():
            if not np.isfinite(value):
                raise SystemExit(
                    f"Delta Energy Terms row {row_number} has a non-finite "
                    f"value for {name}: {value}"
                )

    frame = np.asarray([row["Frame #"] for row in data], dtype=float)
    if frame.size > 1 and np.any(np.diff(frame) <= 0):
        raise SystemExit("Frame # values must be strictly increasing")


def frame_axis(
    frame: np.ndarray, frame_interval_ps: float | None
) -> tuple[np.ndarray, str]:
    if frame_interval_ps is None:
        return frame, "Frame ordinal"
    if not np.isfinite(frame_interval_ps) or frame_interval_ps <= 0:
        raise SystemExit("--frame-interval-ps must be a finite number greater than zero")
    return (frame - frame[0]) * frame_interval_ps / 1000.0, "Relative time (ns)"


def plot_timeseries(
    data: list[dict[str, float]],
    out_png: Path,
    out_pdf: Path,
    method: str,
    title: str | None,
    frame_interval_ps: float | None,
) -> None:
    frame = np.asarray([row["Frame #"] for row in data], dtype=float)
    total = np.asarray([row["TOTAL"] for row in data], dtype=float)
    x_values, x_label = frame_axis(frame, frame_interval_ps)
    label = method_label(method)
    text_color = "#000000"

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    ax.plot(x_values, total, color="#2a6f97", lw=1.8)
    mean = float(total.mean())
    std = float(total.std(ddof=1)) if total.size > 1 else 0.0
    ax.axhline(
        mean,
        color="#d1495b",
        lw=1.2,
        ls="--",
        label=f"Frame mean = {mean:.2f}; frame SD = {std:.2f}",
    )
    ax.set_xlabel(x_label, fontsize=25, color=text_color, labelpad=14)
    ax.set_ylabel(
        "Endpoint ΔTOTAL estimate (kcal/mol)",
        fontsize=24,
        color=text_color,
        labelpad=14,
    )
    ax.set_title(
        title or f"{label} endpoint ΔTOTAL estimate",
        fontsize=25,
        color=text_color,
        pad=14,
    )
    ax.tick_params(axis="both", labelsize=20, colors=text_color, width=1.25)
    legend = ax.legend(frameon=False, fontsize=18)
    for text in legend.get_texts():
        text.set_color(text_color)
    for spine in ax.spines.values():
        spine.set_linewidth(1.15)
        spine.set_color(text_color)
    fig.tight_layout()
    fig.savefig(out_png, dpi=PLOT_DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("endpoint_effective_delta_total")
    print("  frame_mean_kcal_mol", f"{mean:.3f}")
    print("  frame_sd_kcal_mol", f"{std:.3f}")
    print("  min_kcal_mol", f"{total.min():.3f}")
    print("  max_kcal_mol", f"{total.max():.3f}")
    print("  note", "frame SD describes sampled-frame dispersion, not uncertainty of the mean")


def plot_terms(
    data: list[dict[str, float]],
    out_png: Path,
    out_pdf: Path,
    method: str,
    title: str | None,
) -> None:
    ignore = {"Frame #", "TOTAL"}
    priority = [
        "VDWAALS",
        "EEL",
        "EGB",
        "EPB",
        "ESURF",
        "ENPOLAR",
        "EDISPER",
        "GGAS",
        "GSOLV",
    ]
    common_terms = set.intersection(*(set(row) for row in data))
    candidates = [term for term in priority if term in common_terms]
    candidates.extend(
        term
        for term in data[0]
        if term not in ignore and term not in candidates and term in common_terms
    )
    term_means = [
        (term, float(np.mean([row[term] for row in data]))) for term in candidates
    ]
    # Bonded and 1-4 delta terms are often exactly zero after subtraction. Omit
    # near-zero terms so the bar plot focuses on informative contributions.
    term_means = [(term, value) for term, value in term_means if abs(value) > 1e-6]
    available = [term for term, _ in term_means]
    means = [value for _, value in term_means]
    colors = ["#2a6f97" if value < 0 else "#d1495b" for value in means]
    label = method_label(method)
    text_color = "#000000"

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    ax.bar(range(len(available)), means, color=colors, alpha=0.9)
    ax.axhline(0, color="#333333", lw=0.9)
    ax.set_xticks(range(len(available)), available)
    ax.set_ylabel(
        "Mean endpoint Δ energy term (kcal/mol)",
        fontsize=24,
        color=text_color,
        labelpad=14,
    )
    ax.set_title(
        title or f"{label} endpoint Δ energy terms",
        fontsize=25,
        color=text_color,
        pad=14,
    )
    ax.tick_params(
        axis="x", labelrotation=35, labelsize=18, colors=text_color, width=1.25
    )
    ax.tick_params(axis="y", labelsize=20, colors=text_color, width=1.25)
    for spine in ax.spines.values():
        spine.set_linewidth(1.15)
        spine.set_color(text_color)
    fig.tight_layout()
    fig.savefig(out_png, dpi=PLOT_DPI, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="gmx_MMPBSA FINAL_RESULTS_*.csv")
    parser.add_argument(
        "--method", choices=["MMGBSA", "MMPBSA", "mmgbsa", "mmpbsa"]
    )
    parser.add_argument(
        "--prefix", help="Output prefix. Defaults to the method inferred from the CSV."
    )
    parser.add_argument("--title", help="Optional title for the series plot")
    parser.add_argument("--terms-title", help="Optional title for the terms bar plot")
    parser.add_argument(
        "--frame-interval-ps",
        type=float,
        help=(
            "Explicit spacing in ps between Frame # ordinals. When omitted, "
            "Frame # remains an ordinal and is not interpreted as time."
        ),
    )
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    if not csv_path.is_file():
        raise SystemExit(f"CSV file not found: {csv_path}")
    method = infer_method(csv_path, args.method)
    data = read_delta_table(csv_path)
    validate_delta_data(data)
    prefix = args.prefix
    if prefix is None:
        prefix = "gbsa" if method == "MMGBSA" else "pbsa"
    out_dir = csv_path.parent
    series_png = out_dir / f"{prefix}_endpoint_delta_total_series.png"
    series_pdf = out_dir / f"{prefix}_endpoint_delta_total_series.pdf"
    terms_png = out_dir / f"{prefix}_endpoint_terms.png"
    terms_pdf = out_dir / f"{prefix}_endpoint_terms.pdf"

    plot_timeseries(
        data,
        series_png,
        series_pdf,
        method,
        args.title,
        args.frame_interval_ps,
    )
    plot_terms(data, terms_png, terms_pdf, method, args.terms_title)
    print(f"wrote {series_png}")
    print(f"wrote {series_pdf}")
    print(f"wrote {terms_png}")
    print(f"wrote {terms_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
