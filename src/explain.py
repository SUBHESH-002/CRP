"""Post-modeling Explainable AI (XAI) with SHAP KernelExplainer.

Generates:
1. Global Feature Importance Bar Chart (`mean(|SHAP value|)`).
2. SHAP Beeswarm Summary Plot.
3. Local Borrower Explanation (Waterfall plot + human-readable JSON/text report).
4. Live single-borrower explanation helper for the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from src.data_loader import PreparedSplit
from src.model import TabTransformer
from src.train import get_device


class TabTransformerShapWrapper:
    """Callable probability wrapper for `shap.KernelExplainer`."""

    def __init__(
        self,
        model: TabTransformer,
        cat_cardinalities: List[int],
        device: torch.device,
    ) -> None:
        self.model = model
        self.cat_cardinalities = cat_cardinalities
        self.num_cat = len(cat_cardinalities)
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Accept `(N, num_cat + num_cont)` float array and return class probabilities."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        if self.num_cat > 0:
            cat_raw = X_arr[:, : self.num_cat]
            cat_int = np.empty_like(cat_raw, dtype=np.int64)
            for j, card in enumerate(self.cat_cardinalities):
                cat_int[:, j] = np.clip(np.round(cat_raw[:, j]), 0, card - 1).astype(np.int64)
            cat_t = torch.tensor(cat_int, dtype=torch.long, device=self.device)
        else:
            cat_t = torch.empty((X_arr.shape[0], 0), dtype=torch.long, device=self.device)

        cont_raw = X_arr[:, self.num_cat :]
        cont_t = torch.tensor(cont_raw, dtype=torch.float32, device=self.device)

        logits = self.model(cat_t, cont_t)
        return torch.softmax(logits, dim=-1).cpu().numpy()


def combine_encoded_features(X_cat: np.ndarray, X_num: np.ndarray) -> np.ndarray:
    """Concatenate integer-encoded categoricals and scaled numericals into a 2D array."""
    return np.hstack([X_cat.astype(np.float32), X_num.astype(np.float32)])


def _normalize_shap_values(
    raw_shap_values: Any,
    num_classes: int,
) -> np.ndarray:
    """Normalize SHAP output across SHAP versions into shape `(n_samples, n_features, n_classes)`."""
    if isinstance(raw_shap_values, list):
        # Older SHAP returns list of (n_samples, n_features)
        return np.stack([np.asarray(arr) for arr in raw_shap_values], axis=-1)
    arr = np.asarray(raw_shap_values)
    if arr.ndim == 2:
        # Single output fallback
        return arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[-1] == num_classes:
        return arr
    raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")


def build_kernel_explainer(
    model: TabTransformer,
    split: PreparedSplit,
    device: Optional[torch.device] = None,
    kmeans_k: int = 25,
) -> Tuple[shap.KernelExplainer, TabTransformerShapWrapper]:
    """Create a `shap.KernelExplainer` backed by `shap.kmeans` on training features."""
    if device is None:
        device = get_device()
    wrapper = TabTransformerShapWrapper(
        model=model,
        cat_cardinalities=split.cat_cardinalities,
        device=device,
    )
    X_train_comb = combine_encoded_features(split.X_train_cat, split.X_train_num)
    k = min(kmeans_k, len(X_train_comb))
    background = shap.kmeans(X_train_comb, k)
    explainer = shap.KernelExplainer(wrapper.predict_proba, background)
    return explainer, wrapper


def _build_display_dataframe(split: PreparedSplit, indices: np.ndarray) -> pd.DataFrame:
    """Create a numeric display DataFrame with original unscaled numerical values for SHAP plots."""
    raw_sub = split.raw_test_df.iloc[indices].reset_index(drop=True)
    cat_codes = split.X_test_cat[indices]
    data: Dict[str, Any] = {}
    for j, col in enumerate(split.metadata.cat_cols):
        data[col] = cat_codes[:, j]
    for col in split.metadata.num_cols:
        data[col] = raw_sub[col].astype(float).to_numpy()
    return pd.DataFrame(data, columns=split.feature_names)


def generate_local_report(
    split: PreparedSplit,
    raw_row: pd.Series,
    probs: np.ndarray,
    shap_vec_for_class: np.ndarray,
    base_value: float,
    target_class: int,
    true_label: Optional[int] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Build a structured JSON & human-readable text self-assessment report for one borrower."""
    pred_class = int(np.argmax(probs))
    pred_name = split.metadata.class_names[pred_class]
    target_name = split.metadata.class_names[target_class]

    contributions = []
    for idx, fname in enumerate(split.feature_names):
        val = raw_row[fname]
        if isinstance(val, (np.floating, float)):
            val_fmt: Any = round(float(val), 2)
        elif isinstance(val, (np.integer, int)):
            val_fmt = int(val)
        else:
            val_fmt = str(val)
        contributions.append(
            {
                "feature": fname,
                "value": val_fmt,
                "shap_value": round(float(shap_vec_for_class[idx]), 5),
                "abs_shap": abs(float(shap_vec_for_class[idx])),
            }
        )

    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)
    positive_drivers = [c for c in contributions if c["shap_value"] > 0][:top_k]
    negative_drivers = [c for c in contributions if c["shap_value"] < 0][:top_k]

    summary_lines = [
        f"Borrower Self-Assessment Report ({split.metadata.name.upper()})",
        f"Predicted Outcome : {pred_name} (confidence: {probs[pred_class] * 100:.2f}%)",
        f"Class Probabilities: "
        + ", ".join(
            f"{split.metadata.class_names[c]}={probs[c] * 100:.2f}%"
            for c in range(len(probs))
        ),
    ]
    if true_label is not None:
        summary_lines.append(f"Ground Truth Label: {split.metadata.class_names[true_label]}")

    summary_lines.extend(
        [
            f"Explained Class   : {target_name} (base={base_value:.4f} -> pred={probs[target_class]:.4f})",
            "",
            f"Top Factors Supporting {target_name}:",
        ]
    )
    for item in positive_drivers:
        summary_lines.append(
            f"  + {item['feature']} = {item['value']} (SHAP: +{item['shap_value']:.4f})"
        )
    summary_lines.append("")
    summary_lines.append(f"Top Factors Pushing Against {target_name}:")
    for item in negative_drivers:
        summary_lines.append(
            f"  - {item['feature']} = {item['value']} (SHAP: {item['shap_value']:.4f})"
        )

    return {
        "dataset": split.metadata.name,
        "predicted_class": pred_class,
        "predicted_label": pred_name,
        "true_label": int(true_label) if true_label is not None else None,
        "probabilities": {
            split.metadata.class_names[c]: round(float(probs[c]), 5) for c in range(len(probs))
        },
        "explained_class": target_name,
        "base_value": round(float(base_value), 5),
        "explained_probability": round(float(probs[target_class]), 5),
        "top_supporting_factors": [
            {k: v for k, v in d.items() if k != "abs_shap"} for d in positive_drivers
        ],
        "top_opposing_factors": [
            {k: v for k, v in d.items() if k != "abs_shap"} for d in negative_drivers
        ],
        "all_feature_contributions": [
            {k: v for k, v in d.items() if k != "abs_shap"} for d in contributions
        ],
        "human_readable_summary": "\n".join(summary_lines),
    }


def explain_single_borrower(
    explainer: shap.KernelExplainer,
    wrapper: TabTransformerShapWrapper,
    split: PreparedSplit,
    raw_borrower_df: pd.DataFrame,
    target_class: int = 1,
    nsamples: int = 150,
) -> Tuple[Dict[str, Any], shap.Explanation]:
    """Compute local SHAP explanation and `shap.Explanation` for a single borrower row."""
    cat_enc, num_scaled = split.transform_df(raw_borrower_df)
    X_comb = combine_encoded_features(cat_enc, num_scaled)
    probs = wrapper.predict_proba(X_comb)[0]

    raw_sv = explainer.shap_values(X_comb, nsamples=nsamples, silent=True)
    sv_3d = _normalize_shap_values(raw_sv, split.metadata.num_classes)
    shap_vec = sv_3d[0, :, target_class]
    expected_vals = np.asarray(explainer.expected_value).reshape(-1)
    base_val = float(expected_vals[target_class])

    raw_row = raw_borrower_df.iloc[0]
    report = generate_local_report(
        split=split,
        raw_row=raw_row,
        probs=probs,
        shap_vec_for_class=shap_vec,
        base_value=base_val,
        target_class=target_class,
        true_label=None,
    )

    display_vals = []
    for fname in split.feature_names:
        v = raw_row[fname]
        display_vals.append(f"{v}" if fname in split.metadata.cat_cols else round(float(v), 2))

    explanation = shap.Explanation(
        values=shap_vec,
        base_values=base_val,
        data=np.array(display_vals, dtype=object),
        feature_names=split.feature_names,
    )
    return report, explanation


def run_shap_analysis(
    model: TabTransformer,
    split: PreparedSplit,
    results_dir: Path,
    device: Optional[torch.device] = None,
    max_explain_samples: int = 80,
    kmeans_k: int = 25,
    nsamples: int = 150,
    borrower_idx: int = 0,
) -> Dict[str, Any]:
    """Run global + local SHAP analysis and save bar, beeswarm, waterfall, and reports."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = get_device()

    explainer, wrapper = build_kernel_explainer(
        model=model,
        split=split,
        device=device,
        kmeans_k=kmeans_k,
    )

    X_test_comb = combine_encoded_features(split.X_test_cat, split.X_test_num)
    n_test = len(X_test_comb)
    if n_test > max_explain_samples:
        rng = np.random.default_rng(42)
        eval_indices = np.sort(rng.choice(n_test, size=max_explain_samples, replace=False))
    else:
        eval_indices = np.arange(n_test)

    if borrower_idx not in eval_indices:
        eval_indices = np.unique(np.append([borrower_idx], eval_indices))

    X_eval = X_test_comb[eval_indices]
    X_display = _build_display_dataframe(split, eval_indices)

    raw_sv = explainer.shap_values(X_eval, nsamples=nsamples, silent=True)
    sv_3d = _normalize_shap_values(raw_sv, split.metadata.num_classes)

    # Global mean(|SHAP value|) across explained samples and classes (matches Figs 9 & 10)
    mean_abs_shap = np.mean(np.abs(sv_3d), axis=(0, 2))
    importance_df = pd.DataFrame(
        {
            "Feature": split.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap,
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False)

    # 1. Global Feature Importance Bar Chart
    fig, ax = plt.subplots(figsize=(8.2, max(4.5, 0.34 * len(split.feature_names))), dpi=150)
    ordered = importance_df.iloc[::-1]
    bars = ax.barh(ordered["Feature"], ordered["Mean_Abs_SHAP"], color="#1f77b4", edgecolor="none")
    ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
    ax.set_ylabel("Features")
    ax.set_title(
        f"{split.metadata.name.upper()} Global Feature Importance (Weighted TabTransformer + SHAP)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    bar_path = results_dir / f"{split.metadata.name}_shap_bar.png"
    fig.savefig(bar_path, bbox_inches="tight")
    plt.close(fig)

    # 2. SHAP Beeswarm Summary Plot (for Class 1: Good Credit / Low Risk)
    target_class = 1 if split.metadata.num_classes > 1 else 0
    sv_target = sv_3d[:, :, target_class]
    plt.figure(figsize=(8.5, max(4.8, 0.34 * len(split.feature_names))), dpi=150)
    shap.summary_plot(
        sv_target,
        X_display,
        feature_names=split.feature_names,
        show=False,
    )
    plt.title(
        f"{split.metadata.name.upper()} SHAP Beeswarm Summary ({split.metadata.class_names[target_class]})",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    beeswarm_path = results_dir / f"{split.metadata.name}_shap_beeswarm.png"
    plt.savefig(beeswarm_path, bbox_inches="tight")
    plt.close("all")

    # 3. Local Borrower Explanation (Waterfall + JSON/Text Report)
    local_pos = int(np.where(eval_indices == borrower_idx)[0][0])
    local_probs = wrapper.predict_proba(X_eval[local_pos : local_pos + 1])[0]
    expected_vals = np.asarray(explainer.expected_value).reshape(-1)
    base_val = float(expected_vals[target_class])
    local_sv = sv_target[local_pos]
    raw_row = split.raw_test_df.iloc[borrower_idx]

    display_vals = []
    for fname in split.feature_names:
        v = raw_row[fname]
        display_vals.append(f"{v}" if fname in split.metadata.cat_cols else round(float(v), 2))

    explanation = shap.Explanation(
        values=local_sv,
        base_values=base_val,
        data=np.array(display_vals, dtype=object),
        feature_names=split.feature_names,
    )

    plt.figure(figsize=(8.5, 5.5), dpi=150)
    shap.plots.waterfall(explanation, max_display=min(12, len(split.feature_names)), show=False)
    plt.title(
        f"Local Borrower #{borrower_idx} Explanation ({split.metadata.class_names[target_class]})",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    waterfall_path = results_dir / f"{split.metadata.name}_shap_local_borrower_{borrower_idx}.png"
    plt.savefig(waterfall_path, bbox_inches="tight")
    plt.close("all")

    report = generate_local_report(
        split=split,
        raw_row=raw_row,
        probs=local_probs,
        shap_vec_for_class=local_sv,
        base_value=base_val,
        target_class=target_class,
        true_label=int(split.y_test[borrower_idx]),
    )
    json_path = results_dir / f"{split.metadata.name}_local_report.json"
    txt_path = results_dir / f"{split.metadata.name}_local_report.txt"
    imp_csv_path = results_dir / f"{split.metadata.name}_shap_importance.csv"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    txt_path.write_text(report["human_readable_summary"], encoding="utf-8")
    importance_df.to_csv(imp_csv_path, index=False)

    print(f"Saved SHAP bar chart      : {bar_path}")
    print(f"Saved SHAP beeswarm plot  : {beeswarm_path}")
    print(f"Saved SHAP local waterfall: {waterfall_path}")
    print(f"Saved local text report   : {txt_path}")

    return {
        "importance_df": importance_df,
        "local_report": report,
        "bar_path": bar_path,
        "beeswarm_path": beeswarm_path,
        "waterfall_path": waterfall_path,
        "json_path": json_path,
        "txt_path": txt_path,
    }
