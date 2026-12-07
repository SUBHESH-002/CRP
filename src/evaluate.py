"""Evaluation metrics (Accuracy, Precision, Recall, F1, F2, ROC-AUC, Confusion Matrix),
Markdown/CSV comparison tables, and publication-style plots saved to `results/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from src.data_loader import PreparedSplit


@dataclass
class EvaluationResult:
    """Complete evaluation summary for a single model on a test split."""

    model_label: str
    accuracy: float
    roc_auc: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    macro_f2: float
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    per_class_f2: np.ndarray
    per_class_auc: np.ndarray
    confusion_mat: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray


def compute_f2_score(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    """Compute F2-score per class using Eq. (7): F2 = 5*P*R / (4*P + R)."""
    denom = 4.0 * precision + recall
    numer = 5.0 * precision * recall
    return np.divide(numer, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0.0)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    model_label: str,
    y_pred_override: Optional[np.ndarray] = None,
) -> EvaluationResult:
    """Compute all paper metrics from ground-truth labels and predicted probabilities."""
    num_classes = len(class_names)
    y_pred = y_pred_override if y_pred_override is not None else np.argmax(y_prob, axis=1)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    f2 = compute_f2_score(precision, recall)

    per_class_auc = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        y_bin = (y_true == c).astype(np.int64)
        if len(np.unique(y_bin)) == 2:
            per_class_auc[c] = float(roc_auc_score(y_bin, y_prob[:, c]))
        else:
            per_class_auc[c] = float("nan")

    if num_classes == 2:
        roc_auc = float(roc_auc_score(y_true, y_prob[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return EvaluationResult(
        model_label=model_label,
        accuracy=accuracy,
        roc_auc=roc_auc,
        macro_precision=float(np.mean(precision)),
        macro_recall=float(np.mean(recall)),
        macro_f1=float(np.mean(f1)),
        macro_f2=float(np.mean(f2)),
        per_class_precision=precision,
        per_class_recall=recall,
        per_class_f1=f1,
        per_class_f2=f2,
        per_class_auc=per_class_auc,
        confusion_mat=cm,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
    )


def save_comparison_tables(
    baseline_res: EvaluationResult,
    weighted_res: EvaluationResult,
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> Tuple[Path, Path]:
    """Save side-by-side CSV and Markdown comparison tables (Tables 5 & 6 style)."""
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for c, cname in enumerate(class_names):
        rows.append(
            {
                "Class": cname,
                "Unweighted_Precision": round(float(baseline_res.per_class_precision[c]), 4),
                "Unweighted_Recall": round(float(baseline_res.per_class_recall[c]), 4),
                "Unweighted_F1": round(float(baseline_res.per_class_f1[c]), 4),
                "Unweighted_F2": round(float(baseline_res.per_class_f2[c]), 4),
                "Unweighted_AUC": round(float(baseline_res.per_class_auc[c]), 4),
                "Weighted_Precision": round(float(weighted_res.per_class_precision[c]), 4),
                "Weighted_Recall": round(float(weighted_res.per_class_recall[c]), 4),
                "Weighted_F1": round(float(weighted_res.per_class_f1[c]), 4),
                "Weighted_F2": round(float(weighted_res.per_class_f2[c]), 4),
                "Weighted_AUC": round(float(weighted_res.per_class_auc[c]), 4),
            }
        )

    rows.append(
        {
            "Class": "Macro Average / Overall",
            "Unweighted_Precision": round(baseline_res.macro_precision, 4),
            "Unweighted_Recall": round(baseline_res.macro_recall, 4),
            "Unweighted_F1": round(baseline_res.macro_f1, 4),
            "Unweighted_F2": round(baseline_res.macro_f2, 4),
            "Unweighted_AUC": round(baseline_res.roc_auc, 4),
            "Weighted_Precision": round(weighted_res.macro_precision, 4),
            "Weighted_Recall": round(weighted_res.macro_recall, 4),
            "Weighted_F1": round(weighted_res.macro_f1, 4),
            "Weighted_F2": round(weighted_res.macro_f2, 4),
            "Weighted_AUC": round(weighted_res.roc_auc, 4),
        }
    )

    df = pd.DataFrame(rows)
    csv_path = results_dir / f"{dataset_name}_comparison.csv"
    df.to_csv(csv_path, index=False)

    try:
        md_table = df.to_markdown(index=False)
    except ImportError:
        md_table = _dataframe_to_markdown(df)

    md_lines = [
        f"# {dataset_name.upper()} Credit Risk — Unweighted vs. Weighted TabTransformer Comparison",
        "",
        f"- **Unweighted TabTransformer Accuracy**: `{baseline_res.accuracy * 100:.2f}%` | **ROC-AUC**: `{baseline_res.roc_auc:.4f}` | **Macro F2**: `{baseline_res.macro_f2:.4f}`",
        f"- **Weighted Loss TabTransformer Accuracy**: `{weighted_res.accuracy * 100:.2f}%` | **ROC-AUC**: `{weighted_res.roc_auc:.4f}` | **Macro F2**: `{weighted_res.macro_f2:.4f}`",
        "",
        md_table,
        "",
    ]
    md_path = results_dir / f"{dataset_name}_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Fallback Markdown table formatter if `tabulate` is not installed."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def plot_split_distribution(split: PreparedSplit, results_dir: Path) -> Path:
    """Plot stacked bar chart of class counts across Train / Validation / Test splits."""
    results_dir.mkdir(parents=True, exist_ok=True)
    split_labels = ["Training (80%)", "Validation (10%)", "Testing (10%)"]
    ys = [split.y_train, split.y_val, split.y_test]
    num_classes = split.metadata.num_classes

    counts_matrix = np.zeros((len(split_labels), num_classes), dtype=np.int64)
    for row_idx, y_arr in enumerate(ys):
        counts_matrix[row_idx] = np.bincount(y_arr, minlength=num_classes)

    palette = ["#4C72B0", "#55A868", "#E5AE38", "#C44E52"]
    fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
    bottom = np.zeros(len(split_labels), dtype=np.int64)

    for c in range(num_classes):
        vals = counts_matrix[:, c]
        bars = ax.bar(
            split_labels,
            vals,
            bottom=bottom,
            label=split.metadata.class_names[c],
            color=palette[c % len(palette)],
            edgecolor="white",
            linewidth=0.8,
            width=0.52,
        )
        for idx, bar in enumerate(bars):
            if vals[idx] > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bottom[idx] + vals[idx] / 2.0,
                    str(vals[idx]),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
        bottom += vals

    ax.set_title(
        f"{split.metadata.name.upper()} Stratified 80:10:10 Class Distribution",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel("Sample Count")
    ax.set_xlabel("Dataset Split")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(title="Class", frameon=True)
    plt.tight_layout()

    out_path = results_dir / f"{split.metadata.name}_split_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_loss_curves(
    baseline_history: Dict[str, List[float]],
    weighted_history: Dict[str, List[float]],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Plot Train vs. Val loss curves side-by-side for Unweighted vs. Weighted models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)

    panels = [
        (axes[0], baseline_history, "(A) Before Weighted Loss (Unweighted CrossEntropy)"),
        (axes[1], weighted_history, "(B) After Weighted Loss (Eq. 1-2 Inverse-Frequency)"),
    ]
    for ax, hist, subtitle in panels:
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs, hist["train_loss"], label="Train Loss", color="#1f77b4", linewidth=1.6)
        ax.plot(epochs, hist["val_loss"], label="Validation Loss", color="#ff7f0e", linewidth=1.6)
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True)

    fig.suptitle(
        f"{dataset_name.upper()} Training vs. Validation Loss Curves",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = results_dir / f"{dataset_name}_loss_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_roc_curves(
    baseline_res: EvaluationResult,
    weighted_res: EvaluationResult,
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Plot overlaid ROC curves comparing Unweighted vs. Weighted AUC."""
    results_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)

    if num_classes == 2:
        fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=150)
        fpr_w, tpr_w, _ = roc_curve(weighted_res.y_true, weighted_res.y_prob[:, 1])
        fpr_b, tpr_b, _ = roc_curve(baseline_res.y_true, baseline_res.y_prob[:, 1])

        ax.plot(
            fpr_w,
            tpr_w,
            color="#1f77b4",
            linewidth=2.2,
            label=f"Weighted (AUC = {weighted_res.roc_auc:.4f})",
        )
        ax.plot(
            fpr_b,
            tpr_b,
            color="#ff7f0e",
            linewidth=2.0,
            label=f"Not-Weighted (AUC = {baseline_res.roc_auc:.4f})",
        )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, alpha=0.6, label="Random Chance")
        ax.set_title(f"{dataset_name.upper()} ROC Curve Comparison", fontsize=12, fontweight="bold")
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", frameon=True)
    else:
        cols = 2
        rows = int(np.ceil(num_classes / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(11, 4.6 * rows), dpi=150)
        axes_flat = np.ravel(axes)
        for c in range(num_classes):
            ax = axes_flat[c]
            y_bin_w = (weighted_res.y_true == c).astype(int)
            y_bin_b = (baseline_res.y_true == c).astype(int)
            fpr_w, tpr_w, _ = roc_curve(y_bin_w, weighted_res.y_prob[:, c])
            fpr_b, tpr_b, _ = roc_curve(y_bin_b, baseline_res.y_prob[:, c])

            ax.plot(
                fpr_w,
                tpr_w,
                color="#1f77b4",
                linewidth=2.0,
                label=f"Weighted (AUC = {weighted_res.per_class_auc[c]:.4f})",
            )
            ax.plot(
                fpr_b,
                tpr_b,
                color="#ff7f0e",
                linewidth=1.8,
                label=f"Not-Weighted (AUC = {baseline_res.per_class_auc[c]:.4f})",
            )
            ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random Chance")
            ax.set_title(f"{class_names[c]} ROC", fontsize=11, fontweight="bold")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower right", fontsize=8.5, frameon=True)
        for idx in range(num_classes, len(axes_flat)):
            axes_flat[idx].axis("off")
        fig.suptitle(
            f"{dataset_name.upper()} Multiclass OvR ROC Curves (Unweighted vs. Weighted)",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )

    plt.tight_layout()
    out_path = results_dir / f"{dataset_name}_roc_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices(
    baseline_res: EvaluationResult,
    weighted_res: EvaluationResult,
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Plot side-by-side Confusion Matrices for Unweighted vs. Weighted models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    short_names = [name.split("(")[0].strip() for name in class_names]
    for ax, res, title in [
        (axes[0], baseline_res, f"Unweighted (Acc: {baseline_res.accuracy * 100:.2f}%)"),
        (axes[1], weighted_res, f"Weighted Loss (Acc: {weighted_res.accuracy * 100:.2f}%)"),
    ]:
        sns.heatmap(
            res.confusion_mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_names,
            yticklabels=short_names,
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle(
        f"{dataset_name.upper()} Confusion Matrices",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = results_dir / f"{dataset_name}_confusion_matrices.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_multi_model_comparison(
    eval_results: List[EvaluationResult],
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> tuple[Path, Path]:
    """Save comprehensive 4-tier model comparison CSV and Markdown report."""
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for res in eval_results:
        row = {
            "Model": res.model_label,
            "Accuracy": f"{res.accuracy * 100:.2f}%",
            "Accuracy_Raw": round(res.accuracy, 4),
            "ROC_AUC": round(res.roc_auc, 4),
            "Macro_Precision": round(res.macro_precision, 4),
            "Macro_Recall": round(res.macro_recall, 4),
            "Macro_F1": round(res.macro_f1, 4),
            "Macro_F2": round(res.macro_f2, 4),
            "Minority_Class0_Precision": round(float(res.per_class_precision[0]), 4),
            "Minority_Class0_Recall": round(float(res.per_class_recall[0]), 4),
            "Minority_Class0_F1": round(float(res.per_class_f1[0]), 4),
            "Minority_Class0_F2": round(float(res.per_class_f2[0]), 4),
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    csv_path = results_dir / f"{dataset_name}_upgraded_comparison.csv"
    summary_df.to_csv(csv_path, index=False)

    display_df = summary_df.drop(columns=["Accuracy_Raw"])
    try:
        md_table = display_df.to_markdown(index=False)
    except ImportError:
        md_table = _dataframe_to_markdown(display_df)

    # Also build per-class detailed breakdown for the best upgraded model vs baseline weighted
    per_class_rows = []
    for c, cname in enumerate(class_names):
        entry: Dict[str, object] = {"Class": cname}
        for res in eval_results:
            short = res.model_label.split("(")[0].strip()
            entry[f"{short}_Prec"] = round(float(res.per_class_precision[c]), 4)
            entry[f"{short}_Rec"] = round(float(res.per_class_recall[c]), 4)
            entry[f"{short}_F1"] = round(float(res.per_class_f1[c]), 4)
            entry[f"{short}_AUC"] = round(float(res.per_class_auc[c]), 4)
        per_class_rows.append(entry)
    pc_df = pd.DataFrame(per_class_rows)
    try:
        pc_md = pc_df.to_markdown(index=False)
    except ImportError:
        pc_md = _dataframe_to_markdown(pc_df)

    md_lines = [
        f"# {dataset_name.upper()} Credit Risk — Baseline vs. Upgraded Weighted FT-TabTransformer & Hybrid Benchmark",
        "",
        "## Overall Model Progression",
        "",
        md_table,
        "",
        "## Per-Class Breakdown",
        "",
        pc_md,
        "",
    ]
    md_path = results_dir / f"{dataset_name}_upgraded_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


def plot_multi_model_roc(
    eval_results: List[EvaluationResult],
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Plot overlaid ROC curves for all evaluated models (binary or multiclass macro OvR)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]
    styles = ["--", "-.", "-", "-"]

    if num_classes == 2:
        fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=150)
        for idx, res in enumerate(eval_results):
            fpr, tpr, _ = roc_curve(res.y_true, res.y_prob[:, 1])
            ax.plot(
                fpr,
                tpr,
                color=colors[idx % len(colors)],
                linestyle=styles[idx % len(styles)],
                linewidth=2.2 if idx >= 2 else 1.7,
                label=f"{res.model_label} (AUC = {res.roc_auc:.4f})",
            )
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.1, alpha=0.6, label="Random Chance")
        ax.set_title(f"{dataset_name.upper()} ROC Curve Progression", fontsize=12, fontweight="bold")
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    else:
        cols = 2
        rows = int(np.ceil(num_classes / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(11.5, 4.7 * rows), dpi=150)
        axes_flat = np.ravel(axes)
        for c in range(num_classes):
            ax = axes_flat[c]
            for idx, res in enumerate(eval_results):
                y_bin = (res.y_true == c).astype(int)
                fpr, tpr, _ = roc_curve(y_bin, res.y_prob[:, c])
                ax.plot(
                    fpr,
                    tpr,
                    color=colors[idx % len(colors)],
                    linestyle=styles[idx % len(styles)],
                    linewidth=2.1 if idx >= 2 else 1.6,
                    label=f"{res.model_label} (AUC = {res.per_class_auc[c]:.4f})",
                )
            ax.plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6, label="Random")
            ax.set_title(f"{class_names[c]} ROC", fontsize=11, fontweight="bold")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="lower right", fontsize=7.5, frameon=True)
        for idx in range(num_classes, len(axes_flat)):
            axes_flat[idx].axis("off")
        fig.suptitle(
            f"{dataset_name.upper()} Multiclass OvR ROC Progression",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )

    plt.tight_layout()
    out_path = results_dir / f"{dataset_name}_upgraded_roc_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multi_model_confusion(
    eval_results: List[EvaluationResult],
    class_names: List[str],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Plot grid of Confusion Matrices across all evaluated models."""
    results_dir.mkdir(parents=True, exist_ok=True)
    n_models = len(eval_results)
    cols = 2
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 4.6 * rows), dpi=150)
    axes_flat = np.ravel(axes)
    short_names = [name.split("(")[0].strip() for name in class_names]

    for idx, res in enumerate(eval_results):
        ax = axes_flat[idx]
        sns.heatmap(
            res.confusion_mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_names,
            yticklabels=short_names,
            ax=ax,
        )
        ax.set_title(
            f"{res.model_label}\nAcc: {res.accuracy * 100:.2f}% | AUC: {res.roc_auc:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    for idx in range(n_models, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(
        f"{dataset_name.upper()} Confusion Matrices — Baseline vs. Upgraded Models",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = results_dir / f"{dataset_name}_upgraded_confusion_matrices.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_improvement_summary(
    eval_results: List[EvaluationResult],
    dataset_name: str,
    results_dir: Path,
) -> Path:
    """Bar chart comparing Accuracy, ROC-AUC, Macro F1, and Macro F2 across model tiers."""
    results_dir.mkdir(parents=True, exist_ok=True)
    labels = [r.model_label for r in eval_results]
    metrics = {
        "Accuracy": [r.accuracy * 100 for r in eval_results],
        "ROC-AUC": [r.roc_auc * 100 for r in eval_results],
        "Macro F1": [r.macro_f1 * 100 for r in eval_results],
        "Macro F2": [r.macro_f2 * 100 for r in eval_results],
    }

    x = np.arange(len(labels))
    width = 0.19
    colors = ["#4C72B0", "#55A868", "#E5AE38", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150)
    for i, (m_name, vals) in enumerate(metrics.items()):
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_name, color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.8,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_title(
        f"{dataset_name.upper()} Performance Progression Across Model Upgrades",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4, loc="upper left", frameon=True)
    plt.tight_layout()

    out_path = results_dir / f"{dataset_name}_improvement_summary.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
