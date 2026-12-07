"""Post-modeling Explainable AI (XAI) with resilient KernelSHAP.

Supports both standard `shap.KernelExplainer` and a pure-NumPy/SciPy
KernelSHAP fallback (when native SHAP C-extensions are unavailable or blocked
by OS policy), as well as explaining both the vanilla TabTransformer and the
upgraded Hybrid Weighted FT-TabTransformer pipeline in original borrower feature space.

Generates:
1. Global Feature Importance Bar Chart (`mean(|SHAP value|)`).
2. SHAP Beeswarm Summary Plot.
3. Local Borrower Explanation (Waterfall plot + human-readable JSON/text report).
4. Live single-borrower explanation helper for the Streamlit dashboard.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

try:
    import shap  # type: ignore
    _HAS_SHAP = True
except Exception:
    shap = None  # type: ignore
    _HAS_SHAP = False

from src.data_loader import PreparedSplit
from src.model import TabTransformer
from src.train import HybridCreditBundle, get_device


@dataclass
class LocalExplanationData:
    """Lightweight SHAP Explanation container compatible with both `shap` and fallback plots."""

    values: np.ndarray
    base_values: float
    data: np.ndarray
    feature_names: List[str]


class TabTransformerShapWrapper:
    """Callable probability wrapper for encoded TabTransformer inputs."""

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


class RawSpaceModelWrapper:
    """Wrapper that accepts encoded raw-space vectors, reconstructs raw DataFrame,
    applies leakage-free domain feature engineering, and returns model probabilities.
    """

    def __init__(
        self,
        predictor: Any,
        split: PreparedSplit,
        device: torch.device,
    ) -> None:
        self.predictor = predictor
        self.split = split
        self.device = device
        self.cat_cols = split.metadata.cat_cols
        self.num_cols = split.metadata.num_cols
        self.num_cat = len(self.cat_cols)
        self.cat_categories = split.cat_encoder.categories_

    def _array_to_raw_df(self, X: np.ndarray) -> pd.DataFrame:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        data: Dict[str, Any] = {}
        for j, col in enumerate(self.cat_cols):
            cats = self.cat_categories[j]
            idx = np.clip(np.round(X_arr[:, j]).astype(np.int64), 0, len(cats) - 1)
            data[col] = cats[idx]

        # X[:, num_cat:] stores unscaled raw numerical values for interpretable perturbations
        for k, col in enumerate(self.num_cols):
            data[col] = X_arr[:, self.num_cat + k].astype(np.float64)

        return pd.DataFrame(data, columns=self.cat_cols + self.num_cols)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_df = self._array_to_raw_df(X)
        if isinstance(self.predictor, HybridCreditBundle):
            return self.predictor.predict_proba_df(raw_df, self.split, self.device)
        cat_enc, num_scaled, _ = self.split.transform_engineered_df(raw_df)
        with torch.no_grad():
            cat_t = torch.tensor(cat_enc, dtype=torch.long, device=self.device)
            num_t = torch.tensor(num_scaled, dtype=torch.float32, device=self.device)
            logits = self.predictor(cat_t, num_t)
            return torch.softmax(logits, dim=-1).cpu().numpy()


class PurePythonKernelShap:
    """Pure-NumPy KernelSHAP solver implementing Lundberg & Lee (NeurIPS 2017).

    Uses the exact Shapley kernel weighting:
      pi(z') = (M - 1) / (C(M, |z'|) * |z'| * (M - |z'|))
    with weighted ridge regression and efficiency constraint normalization.
    """

    def __init__(
        self,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        background: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.predict_fn = predict_fn
        self.background = np.asarray(background, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        bg_preds = self.predict_fn(self.background)
        self.expected_value = np.mean(bg_preds, axis=0)
        self.num_classes = bg_preds.shape[1]
        self.n_features = self.background.shape[1]

    def shap_values(
        self,
        X: np.ndarray,
        nsamples: int = 150,
        silent: bool = True,
    ) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        M = self.n_features
        n_rows = X_arr.shape[0]
        sv_out = np.zeros((n_rows, M, self.num_classes), dtype=np.float64)

        # Sample coalition subsets (paired with complements for variance reduction)
        half_n = max(M + 4, nsamples // 2)
        subset_sizes = np.arange(1, M)
        # Weight subset sizes proportional to Shapley kernel mass
        size_probs = np.array(
            [(M - 1) / (k * (M - k)) for k in subset_sizes], dtype=np.float64
        )
        size_probs /= size_probs.sum()

        for row_idx in range(n_rows):
            x = X_arr[row_idx]
            fx = self.predict_fn(x.reshape(1, -1))[0]

            masks = []
            weights = []
            for _ in range(half_n):
                k = int(self.rng.choice(subset_sizes, p=size_probs))
                chosen = self.rng.choice(M, size=k, replace=False)
                z = np.zeros(M, dtype=np.float64)
                z[chosen] = 1.0
                w = (M - 1) / (math.comb(M, k) * k * (M - k))
                masks.append(z)
                weights.append(w)
                masks.append(1.0 - z)
                weights.append(w)

            Z = np.vstack(masks)  # (S, M)
            W = np.asarray(weights, dtype=np.float64)
            W = W / np.sum(W)

            # Evaluate coalitions against background prototypes
            n_bg = len(self.background)
            S = len(Z)
            synth_batches = np.repeat(self.background[np.newaxis, :, :], S, axis=0)
            for m_idx in range(M):
                mask_col = Z[:, m_idx].astype(bool)
                synth_batches[mask_col, :, m_idx] = x[m_idx]
            flat_synth = synth_batches.reshape(S * n_bg, M)
            preds = self.predict_fn(flat_synth).reshape(S, n_bg, self.num_classes).mean(axis=1)

            # Solve weighted ridge regression for each class with efficiency enforcement
            ZW = Z * W[:, None]
            XtWX = ZW.T @ Z + 1e-6 * np.eye(M)
            for c in range(self.num_classes):
                y_diff = preds[:, c] - self.expected_value[c]
                phi = np.linalg.solve(XtWX, ZW.T @ y_diff)
                # Enforce exact local accuracy: sum(phi) = f(x) - E[f(X)]
                target_sum = fx[c] - self.expected_value[c]
                residual = target_sum - np.sum(phi)
                phi = phi + residual / M
                sv_out[row_idx, :, c] = phi

        return sv_out


def combine_encoded_features(X_cat: np.ndarray, X_num: np.ndarray) -> np.ndarray:
    """Concatenate integer-encoded categoricals and numericals into a 2D array."""
    return np.hstack([X_cat.astype(np.float32), X_num.astype(np.float32)])


def build_raw_feature_matrix(split: PreparedSplit, part: str = "train") -> np.ndarray:
    """Combine integer-encoded categoricals with unscaled raw numericals for raw-space SHAP."""
    if part == "train":
        cat_arr = split.X_train_cat
        raw_df = split.raw_train_df
    elif part == "val":
        cat_arr = split.X_val_cat
        raw_df = split.raw_val_df
    else:
        cat_arr = split.X_test_cat
        raw_df = split.raw_test_df

    num_raw = raw_df[split.metadata.num_cols].astype(np.float32).to_numpy()
    return np.hstack([cat_arr.astype(np.float32), num_raw])


def _normalize_shap_values(
    raw_shap_values: Any,
    num_classes: int,
) -> np.ndarray:
    """Normalize SHAP output into shape `(n_samples, n_features, n_classes)`."""
    if isinstance(raw_shap_values, list):
        return np.stack([np.asarray(arr) for arr in raw_shap_values], axis=-1)
    arr = np.asarray(raw_shap_values)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[-1] == num_classes:
        return arr
    raise ValueError(f"Unexpected SHAP values shape: {arr.shape}")


def build_kernel_explainer(
    model: Any,
    split: PreparedSplit,
    device: Optional[torch.device] = None,
    kmeans_k: int = 20,
    raw_space: bool = True,
) -> Tuple[Any, Any]:
    """Create a SHAP explainer (native `shap.KernelExplainer` or pure-Python fallback)."""
    if device is None:
        device = get_device()

    if raw_space:
        wrapper: Any = RawSpaceModelWrapper(predictor=model, split=split, device=device)
        X_train_mat = build_raw_feature_matrix(split, part="train")
    else:
        wrapper = TabTransformerShapWrapper(
            model=model,
            cat_cardinalities=split.cat_cardinalities,
            device=device,
        )
        X_train_mat = combine_encoded_features(split.X_train_cat, split.X_train_num)

    k = min(kmeans_k, len(X_train_mat))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_train_mat)
    background = km.cluster_centers_

    if _HAS_SHAP and shap is not None:
        explainer = shap.KernelExplainer(wrapper.predict_proba, background)
    else:
        explainer = PurePythonKernelShap(wrapper.predict_proba, background, seed=42)
    return explainer, wrapper


def _build_display_dataframe(split: PreparedSplit, indices: np.ndarray) -> pd.DataFrame:
    """Create numeric display DataFrame with original unscaled values for beeswarm coloring."""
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
        "Class Probabilities: "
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


def plot_beeswarm_fallback(
    sv_matrix: np.ndarray,
    X_display: pd.DataFrame,
    feature_names: List[str],
    title: str,
    out_path: Path,
) -> None:
    """Publication-grade beeswarm summary plot using Matplotlib."""
    mean_abs = np.mean(np.abs(sv_matrix), axis=0)
    order = np.argsort(mean_abs)
    max_feats = min(16, len(feature_names))
    order = order[-max_feats:]

    fig, ax = plt.subplots(figsize=(8.6, max(4.8, 0.36 * max_feats)), dpi=150)
    cmap = plt.cm.coolwarm
    rng = np.random.default_rng(42)

    for plot_y, feat_idx in enumerate(order):
        vals = sv_matrix[:, feat_idx]
        raw_col = X_display.iloc[:, feat_idx].to_numpy(dtype=np.float64)
        vmin, vmax = np.nanmin(raw_col), np.nanmax(raw_col)
        norm_col = (raw_col - vmin) / (vmax - vmin + 1e-9)
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(
            vals,
            np.full_like(vals, plot_y, dtype=float) + jitter,
            c=norm_col,
            cmap=cmap,
            s=18,
            alpha=0.82,
            edgecolors="none",
        )

    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([feature_names[i] for i in order], fontsize=9)
    ax.set_xlabel("SHAP Value (Impact on Model Output)")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, aspect=30)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", rotation=270, labelpad=12)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_waterfall_figure(
    explanation: Any,
    title: str,
    max_display: int = 12,
) -> plt.Figure:
    """Render a crisp SHAP waterfall figure using `shap` if available, else Matplotlib."""
    if _HAS_SHAP and shap is not None:
        fig = plt.figure(figsize=(8.5, 5.5), dpi=150)
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        plt.title(title, fontsize=11, fontweight="bold")
        plt.tight_layout()
        return fig

    vals = np.asarray(explanation.values, dtype=np.float64)
    base = float(explanation.base_values)
    fnames = list(explanation.feature_names)
    data_vals = list(explanation.data)

    order = np.argsort(np.abs(vals))[::-1][:max_display]
    # Plot from smallest to largest bottom-to-top
    order = order[::-1]
    selected_vals = vals[order]
    selected_labels = [f"{fnames[i]} = {data_vals[i]}" for i in order]

    other_sum = float(np.sum(vals) - np.sum(selected_vals))
    if len(vals) > max_display and abs(other_sum) > 1e-6:
        selected_vals = np.insert(selected_vals, 0, other_sum)
        selected_labels = [f"{len(vals) - max_display} other features"] + selected_labels

    fig, ax = plt.subplots(figsize=(8.8, max(4.8, 0.42 * len(selected_vals))), dpi=150)
    cum = base
    starts = []
    for v in selected_vals:
        starts.append(cum)
        cum += v

    y_pos = np.arange(len(selected_vals))
    colors = ["#ff0051" if v >= 0 else "#008bfb" for v in selected_vals]
    ax.barh(y_pos, selected_vals, left=starts, color=colors, height=0.62, edgecolor="none")

    for i, (s, v) in enumerate(zip(starts, selected_vals)):
        end = s + v
        ha = "left" if v >= 0 else "right"
        offset = 0.004 if v >= 0 else -0.004
        ax.text(
            end + offset,
            i,
            f"{v:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
            color=colors[i],
        )

    x_min, x_max = ax.get_xlim()
    span = max(1e-6, x_max - x_min)
    ax.set_xlim(x_min - 0.16 * span, x_max + 0.16 * span)
    ax.axvline(base, color="#777777", linestyle="--", linewidth=1.0, label=f"E[f(X)] = {base:.3f}")
    ax.axvline(cum, color="#222222", linestyle="-", linewidth=1.2, label=f"f(x) = {cum:.3f}")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(selected_labels, fontsize=9)
    ax.set_xlabel("Predicted Probability Contribution")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=22)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=8.5, frameon=True)
    plt.tight_layout()
    return fig


def explain_single_borrower(
    explainer: Any,
    wrapper: Any,
    split: PreparedSplit,
    raw_borrower_df: pd.DataFrame,
    target_class: int = 1,
    nsamples: int = 150,
) -> Tuple[Dict[str, Any], Any]:
    """Compute local SHAP explanation and Explanation object for a single borrower row."""
    if isinstance(wrapper, RawSpaceModelWrapper):
        cat_enc, _ = split.transform_df(raw_borrower_df)
        num_raw = raw_borrower_df[split.metadata.num_cols].astype(np.float32).to_numpy()
        X_comb = np.hstack([cat_enc.astype(np.float32), num_raw])
    else:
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

    if _HAS_SHAP and shap is not None:
        explanation: Any = shap.Explanation(
            values=shap_vec,
            base_values=base_val,
            data=np.array(display_vals, dtype=object),
            feature_names=split.feature_names,
        )
    else:
        explanation = LocalExplanationData(
            values=shap_vec,
            base_values=base_val,
            data=np.array(display_vals, dtype=object),
            feature_names=split.feature_names,
        )
    return report, explanation


def run_shap_analysis(
    model: Any,
    split: PreparedSplit,
    results_dir: Path,
    device: Optional[torch.device] = None,
    max_explain_samples: int = 60,
    kmeans_k: int = 20,
    nsamples: int = 120,
    borrower_idx: int = 0,
) -> Dict[str, Any]:
    """Run global + local SHAP analysis and save bar, beeswarm, waterfall, and reports."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = get_device()

    raw_space = isinstance(model, HybridCreditBundle) or hasattr(split, "eng_power_scaler") and not isinstance(model, TabTransformer)
    explainer, wrapper = build_kernel_explainer(
        model=model,
        split=split,
        device=device,
        kmeans_k=kmeans_k,
        raw_space=raw_space,
    )

    if raw_space:
        X_test_mat = build_raw_feature_matrix(split, part="test")
    else:
        X_test_mat = combine_encoded_features(split.X_test_cat, split.X_test_num)

    n_test = len(X_test_mat)
    if n_test > max_explain_samples:
        rng = np.random.default_rng(42)
        eval_indices = np.sort(rng.choice(n_test, size=max_explain_samples, replace=False))
    else:
        eval_indices = np.arange(n_test)

    if borrower_idx not in eval_indices:
        eval_indices = np.unique(np.append([borrower_idx], eval_indices))

    X_eval = X_test_mat[eval_indices]
    X_display = _build_display_dataframe(split, eval_indices)

    raw_sv = explainer.shap_values(X_eval, nsamples=nsamples, silent=True)
    sv_3d = _normalize_shap_values(raw_sv, split.metadata.num_classes)

    mean_abs_shap = np.mean(np.abs(sv_3d), axis=(0, 2))
    importance_df = pd.DataFrame(
        {
            "Feature": split.feature_names,
            "Mean_Abs_SHAP": mean_abs_shap,
        }
    ).sort_values("Mean_Abs_SHAP", ascending=False)

    # 1. Global Feature Importance Bar Chart
    fig, ax = plt.subplots(figsize=(8.4, max(4.5, 0.34 * len(split.feature_names))), dpi=150)
    ordered = importance_df.iloc[::-1]
    bars = ax.barh(ordered["Feature"], ordered["Mean_Abs_SHAP"], color="#1f77b4", edgecolor="none")
    ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
    ax.set_ylabel("Features")
    ax.set_title(
        f"{split.metadata.name.upper()} Global Feature Importance (Upgraded Weighted TabTransformer + SHAP)",
        fontsize=11.2,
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
    beeswarm_path = results_dir / f"{split.metadata.name}_shap_beeswarm.png"
    beeswarm_title = (
        f"{split.metadata.name.upper()} SHAP Beeswarm Summary ({split.metadata.class_names[target_class]})"
    )
    if _HAS_SHAP and shap is not None:
        plt.figure(figsize=(8.5, max(4.8, 0.34 * len(split.feature_names))), dpi=150)
        shap.summary_plot(sv_target, X_display, feature_names=split.feature_names, show=False)
        plt.title(beeswarm_title, fontsize=11.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(beeswarm_path, bbox_inches="tight")
        plt.close("all")
    else:
        plot_beeswarm_fallback(sv_target, X_display, split.feature_names, beeswarm_title, beeswarm_path)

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

    if _HAS_SHAP and shap is not None:
        explanation: Any = shap.Explanation(
            values=local_sv,
            base_values=base_val,
            data=np.array(display_vals, dtype=object),
            feature_names=split.feature_names,
        )
    else:
        explanation = LocalExplanationData(
            values=local_sv,
            base_values=base_val,
            data=np.array(display_vals, dtype=object),
            feature_names=split.feature_names,
        )

    waterfall_path = results_dir / f"{split.metadata.name}_shap_local_borrower_{borrower_idx}.png"
    wf_fig = plot_waterfall_figure(
        explanation,
        title=f"Local Borrower #{borrower_idx} Explanation ({split.metadata.class_names[target_class]})",
        max_display=min(12, len(split.feature_names)),
    )
    wf_fig.savefig(waterfall_path, bbox_inches="tight")
    plt.close(wf_fig)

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
