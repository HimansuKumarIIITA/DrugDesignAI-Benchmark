#!/usr/bin/env python3
"""
Summarize the current 7.0 mainline CV metrics and render the OOF ROC curve.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "equiscore_tl"
ANALYSIS_DIR = ROOT / "analysis"


def prediction_accuracy(path: Path) -> float | None:
    if not path.exists():
        return None
    pred_df = pd.read_csv(path)
    if pred_df.empty:
        return None
    y_true = pred_df["y_true"].astype(int).to_numpy()
    y_pred = pred_df["y_pred"].astype(float).to_numpy()
    return float(((y_pred >= 0.5).astype(int) == y_true).mean())


def load_json(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def load_cv_row() -> dict:
    path = MODEL_DIR / "metrics_cv.json"
    payload = load_json(path)
    oof_metrics = payload.get("oof", {})
    row = {
        "split_type": "cv",
        "aggregator": payload.get("aggregator"),
        "label_threshold": payload.get("label_threshold"),
        "n_samples": payload.get("n_samples"),
        "n_folds": payload.get("n_folds"),
    }
    for key in ["auc_roc", "auc_pr", "acc", "precision", "recall", "specificity", "f1", "balanced_acc", "ef1", "ef5", "tp", "tn", "fp", "fn"]:
        row[f"oof_{key}"] = oof_metrics.get(key)
        stats = payload.get("cv_summary", {}).get(key, {})
        row[f"fold_mean_{key}"] = stats.get("mean")
        row[f"fold_std_{key}"] = stats.get("std")
    pred_acc = prediction_accuracy(MODEL_DIR / "predictions_cv.csv")
    if pred_acc is not None:
        row["oof_acc"] = pred_acc
    return row


def load_external_metric_row() -> dict:
    path = MODEL_DIR / "metrics_external_cv.json"
    payload = load_json(path)
    row = {
        "split_type": "external_cv",
        "aggregator": payload.get("aggregator"),
        "label_threshold": payload.get("label_threshold"),
        "n_samples": np.nan,
        "n_folds": payload.get("n_folds"),
        "n_test": payload.get("n_test"),
    }
    metrics = payload.get("test", {})
    row["external_auc_roc"] = metrics.get("auc_roc")
    row["external_auc_pr"] = metrics.get("auc_pr")
    row["external_acc"] = metrics.get("acc")
    row["external_precision"] = metrics.get("precision")
    row["external_recall"] = metrics.get("recall")
    row["external_specificity"] = metrics.get("specificity")
    row["external_f1"] = metrics.get("f1")
    row["external_balanced_acc"] = metrics.get("balanced_acc")
    row["external_tp"] = metrics.get("tp")
    row["external_tn"] = metrics.get("tn")
    row["external_fp"] = metrics.get("fp")
    row["external_fn"] = metrics.get("fn")
    row["external_ef1"] = metrics.get("ef1")
    row["external_ef5"] = metrics.get("ef5")
    pred_acc = prediction_accuracy(MODEL_DIR / "predictions_external_cv.csv")
    if pred_acc is not None:
        row["external_acc"] = pred_acc
    return row


def collect_rows() -> pd.DataFrame:
    rows = [
        load_cv_row(),
        load_external_metric_row(),
    ]
    return pd.DataFrame(rows)


def _fmt(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3f}"


def build_markdown(df: pd.DataFrame, summary_path: Path) -> None:
    cv_row = df[df["split_type"] == "cv"].iloc[0]
    ext_row = df[df["split_type"] == "external_cv"].iloc[0]

    lines = [
        "# Mainline 7.0 CV Metrics Summary",
        "",
        "- Output directory: models/equiscore_tl",
        f"- Aggregator: {cv_row['aggregator']}",
        f"- Label threshold: {_fmt(cv_row['label_threshold'])}",
        f"- CV scheme: {_fmt(cv_row['n_folds'])}-fold stratified CV",
        "",
        "## OOF Metrics",
        "",
        f"- OOF ROC-AUC {_fmt(cv_row['oof_auc_roc'])}, PR-AUC {_fmt(cv_row['oof_auc_pr'])}, ACC {_fmt(cv_row['oof_acc'])}, Precision {_fmt(cv_row['oof_precision'])}, Recall {_fmt(cv_row['oof_recall'])}, Specificity {_fmt(cv_row['oof_specificity'])}, F1 {_fmt(cv_row['oof_f1'])}, Balanced ACC {_fmt(cv_row['oof_balanced_acc'])}, EF1 {_fmt(cv_row['oof_ef1'])}, EF5 {_fmt(cv_row['oof_ef5'])}.",
        f"- OOF confusion counts: TP {_fmt(cv_row['oof_tp'])}, TN {_fmt(cv_row['oof_tn'])}, FP {_fmt(cv_row['oof_fp'])}, FN {_fmt(cv_row['oof_fn'])}.",
        "",
        "## Fold Summary",
        "",
        f"- Fold mean ROC-AUC {_fmt(cv_row['fold_mean_auc_roc'])} +/- {_fmt(cv_row['fold_std_auc_roc'])}.",
        f"- Fold mean PR-AUC {_fmt(cv_row['fold_mean_auc_pr'])} +/- {_fmt(cv_row['fold_std_auc_pr'])}.",
        f"- Fold mean ACC {_fmt(cv_row['fold_mean_acc'])} +/- {_fmt(cv_row['fold_std_acc'])}.",
        f"- Fold mean Precision {_fmt(cv_row['fold_mean_precision'])} +/- {_fmt(cv_row['fold_std_precision'])}, Recall {_fmt(cv_row['fold_mean_recall'])} +/- {_fmt(cv_row['fold_std_recall'])}, Specificity {_fmt(cv_row['fold_mean_specificity'])} +/- {_fmt(cv_row['fold_std_specificity'])}, F1 {_fmt(cv_row['fold_mean_f1'])} +/- {_fmt(cv_row['fold_std_f1'])}.",
        f"- Fold mean EF1 {_fmt(cv_row['fold_mean_ef1'])} +/- {_fmt(cv_row['fold_std_ef1'])}.",
        f"- Fold mean EF5 {_fmt(cv_row['fold_mean_ef5'])} +/- {_fmt(cv_row['fold_std_ef5'])}.",
        "",
        "## External Test Metrics",
        "",
        f"- External CV ensemble: ROC-AUC {_fmt(ext_row['external_auc_roc'])}, PR-AUC {_fmt(ext_row['external_auc_pr'])}, ACC {_fmt(ext_row['external_acc'])}, Precision {_fmt(ext_row['external_precision'])}, Recall {_fmt(ext_row['external_recall'])}, Specificity {_fmt(ext_row['external_specificity'])}, F1 {_fmt(ext_row['external_f1'])}, Balanced ACC {_fmt(ext_row['external_balanced_acc'])}, EF1 {_fmt(ext_row['external_ef1'])}, EF5 {_fmt(ext_row['external_ef5'])}.",
        f"- External confusion counts: TP {_fmt(ext_row['external_tp'])}, TN {_fmt(ext_row['external_tn'])}, FP {_fmt(ext_row['external_fp'])}, FN {_fmt(ext_row['external_fn'])}.",
        "",
        "## Dataset Size",
        "",
        f"- Internal labeled samples: {_fmt(cv_row['n_samples'])}.",
        f"- External test samples: {_fmt(ext_row['n_test'])}.",
        "",
        "## ROC Figure",
        "",
        "- OOF ROC curve: analysis/roc_summary_7p0.png",
    ]

    summary_path.write_text("\n".join(lines) + "\n")


def build_roc_figure(fig_path: Path) -> None:
    plt.figure(figsize=(6.0, 6.0))

    pred_path = MODEL_DIR / "predictions_cv.csv"
    pred_df = pd.read_csv(pred_path)
    y_true = pred_df["y_true"].astype(int).to_numpy()
    y_pred = pred_df["y_pred"].astype(float).to_numpy()
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    plt.step(fpr, tpr, where="post", lw=2, color="#4C84B8",
             label=f"Historical engineered-feature DNN OOF CV (AUC = {auc:.2f})")

    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Historical BRAF internal OOF ROC (threshold = 7.0)")
    plt.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = collect_rows()
    csv_path = ANALYSIS_DIR / "metric_summary_7p0.csv"
    md_path = ANALYSIS_DIR / "metric_summary_7p0.md"
    fig_path = ANALYSIS_DIR / "roc_summary_7p0.png"

    df.to_csv(csv_path, index=False)
    build_markdown(df, md_path)
    build_roc_figure(fig_path)

    print(f"[12] Wrote CSV summary: {csv_path}")
    print(f"[12] Wrote Markdown summary: {md_path}")
    print(f"[12] Wrote figure: {fig_path}")


if __name__ == "__main__":
    main()
