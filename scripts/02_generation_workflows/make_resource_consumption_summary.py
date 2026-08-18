#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_ALIASES = [
    "tool",
    "model",
    "model_name",
    "tool_name",
    "method",
    "generator",
]


def identify_model_column(df):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for alias in MODEL_ALIASES:
        if alias in lookup:
            return lookup[alias]

    raise ValueError(
        "Could not identify the model column. Available columns:\n"
        + "\n".join(map(str, df.columns))
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build model-level computational-resource summary tables."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Target-level or attempt-level resource CSV.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help="Output path prefix without an extension.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, low_memory=False)
    model_col = identify_model_column(df)

    # Convert columns to numeric when most non-missing values are numeric.
    numeric_columns = []

    for column in df.columns:
        if column == model_col:
            continue

        converted = pd.to_numeric(df[column], errors="coerce")
        original_nonmissing = df[column].notna().sum()
        converted_nonmissing = converted.notna().sum()

        if original_nonmissing and converted_nonmissing / original_nonmissing >= 0.80:
            df[column] = converted
            numeric_columns.append(column)

    if not numeric_columns:
        raise ValueError("No numeric resource columns were identified.")

    grouped = df.groupby(model_col, dropna=False)

    records = []

    for model, group in grouped:
        row = {
            "model": model,
            "records": len(group),
        }

        for metric in numeric_columns:
            values = pd.to_numeric(group[metric], errors="coerce")
            finite = values[np.isfinite(values)].astype(float)

            row[f"{metric}__n"] = len(finite)

            if len(finite):
                row[f"{metric}__median"] = finite.median()
                row[f"{metric}__q1"] = finite.quantile(0.25)
                row[f"{metric}__q3"] = finite.quantile(0.75)
                row[f"{metric}__mean"] = finite.mean()
                row[f"{metric}__sd"] = finite.std(ddof=1)
                row[f"{metric}__minimum"] = finite.min()
                row[f"{metric}__maximum"] = finite.max()
            else:
                for suffix in [
                    "median", "q1", "q3", "mean",
                    "sd", "minimum", "maximum",
                ]:
                    row[f"{metric}__{suffix}"] = np.nan

        records.append(row)

    summary = pd.DataFrame(records).sort_values("model")

    # A compact display table using median [Q1-Q3].
    compact = summary[["model", "records"]].copy()

    for metric in numeric_columns:
        median = summary[f"{metric}__median"]
        q1 = summary[f"{metric}__q1"]
        q3 = summary[f"{metric}__q3"]

        compact[metric] = [
            (
                f"{m:.3g} [{a:.3g}-{b:.3g}]"
                if pd.notna(m) else "NA"
            )
            for m, a, b in zip(median, q1, q3)
        ]

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    detailed_csv = args.output_prefix.with_name(
        args.output_prefix.name + "_detailed.csv"
    )
    compact_csv = args.output_prefix.with_name(
        args.output_prefix.name + "_compact.csv"
    )
    compact_xlsx = args.output_prefix.with_name(
        args.output_prefix.name + "_compact.xlsx"
    )

    summary.to_csv(detailed_csv, index=False)
    compact.to_csv(compact_csv, index=False)

    try:
        compact.to_excel(compact_xlsx, index=False)
        print("Saved:", compact_xlsx)
    except ImportError:
        print("Excel output skipped: install openpyxl.")

    print("Model column:", model_col)
    print("Numeric metrics:", len(numeric_columns))
    print("Saved:", detailed_csv)
    print("Saved:", compact_csv)


if __name__ == "__main__":
    main()
