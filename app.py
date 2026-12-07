"""Interactive Streamlit dashboard for Upgraded Weighted Loss FT-TabTransformer + SHAP XAI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import DATA_DIR, prepare_stratified_split
from src.explain import build_kernel_explainer, explain_single_borrower, plot_waterfall_figure
from src.train import RESULTS_DIR, get_device, load_checkpoint, load_hybrid_bundle

st.set_page_config(
    page_title="Weighted FT-TabTransformer Credit Risk XAI",
    layout="wide",
)

st.title("Upgraded Weighted Loss FT-TabTransformer + Explainable AI (Credit Risk)")
st.caption(
    "Extended from Hartomo et al. (IEEE Access 2025): "
    "PLR Numerical Tokenization + Domain Ratios + Tempered Weighted Loss + Hybrid Ensemble + KernelSHAP"
)

dataset_name = st.sidebar.selectbox("Dataset", options=["german", "bisaid"], index=0)
hyb_path = Path(RESULTS_DIR) / f"{dataset_name}_hybrid_bundle.pkl"
ft_path = Path(RESULTS_DIR) / f"{dataset_name}_ft_weighted_best.pt"
ckpt_path = Path(RESULTS_DIR) / f"{dataset_name}_weighted_best.pt"

if not (hyb_path.exists() and ft_path.exists()) and not ckpt_path.exists():
    st.warning(
        f"Trained checkpoint not found in `{RESULTS_DIR}`. "
        f"Run `python main.py --dataset {dataset_name} --explain` first."
    )
    st.stop()


@st.cache_resource
def load_assets(ds_name: str):
    device = get_device()
    split = prepare_stratified_split(ds_name, seed=42, data_dir=DATA_DIR)
    h_p = Path(RESULTS_DIR) / f"{ds_name}_hybrid_bundle.pkl"
    f_p = Path(RESULTS_DIR) / f"{ds_name}_ft_weighted_best.pt"
    if h_p.exists() and f_p.exists():
        predictor = load_hybrid_bundle(ds_name, results_dir=Path(RESULTS_DIR), device=device)
        explainer, wrapper = build_kernel_explainer(
            predictor, split, device=device, kmeans_k=20, raw_space=True
        )
    else:
        predictor, _ = load_checkpoint(
            Path(RESULTS_DIR) / f"{ds_name}_weighted_best.pt", device=device
        )
        explainer, wrapper = build_kernel_explainer(
            predictor, split, device=device, kmeans_k=20, raw_space=False
        )
    return split, predictor, explainer, wrapper


split, predictor, explainer, wrapper = load_assets(dataset_name)

tab_score, tab_bench = st.tabs(
    ["Borrower Risk Scoring & Local SHAP", "Benchmark Metrics & Global Plots"]
)

with tab_score:
    st.subheader("Select or Customize Borrower Profile")
    use_preset = st.checkbox("Start from a test-set borrower", value=True)
    if use_preset:
        idx = st.slider("Test Borrower Index", 0, len(split.raw_test_df) - 1, 0)
        base_row = split.raw_test_df.iloc[idx].to_dict()
        true_lbl = split.metadata.class_names[int(split.y_test[idx])]
        st.info(f"Selected Test Borrower #{idx} — Ground Truth: **{true_lbl}**")
    else:
        base_row = split.raw_train_df.iloc[0].to_dict()

    with st.form("borrower_form"):
        col_left, col_right = st.columns(2)
        user_input = {}

        with col_left:
            st.markdown("**Categorical Attributes**")
            for col in split.metadata.cat_cols:
                options = sorted(split.raw_train_df[col].astype(str).unique().tolist())
                default_val = str(base_row[col])
                if default_val not in options:
                    options = [default_val] + options
                user_input[col] = st.selectbox(
                    col, options=options, index=options.index(default_val)
                )

        with col_right:
            st.markdown("**Numerical Attributes**")
            for col in split.metadata.num_cols:
                col_min = float(split.raw_train_df[col].min())
                col_max = float(split.raw_train_df[col].max())
                default_num = float(base_row[col])
                user_input[col] = st.number_input(
                    col,
                    min_value=min(0.0, col_min),
                    max_value=max(col_max * 2.0, default_num * 1.5, 1.0),
                    value=default_num,
                )

        submitted = st.form_submit_button("Score Borrower & Explain Decision")

    if submitted or use_preset:
        input_df = pd.DataFrame([user_input])
        target_class = 1 if split.metadata.num_classes > 1 else 0
        report, explanation = explain_single_borrower(
            explainer=explainer,
            wrapper=wrapper,
            split=split,
            raw_borrower_df=input_df,
            target_class=target_class,
            nsamples=120,
        )

        m1, m2 = st.columns([1, 1.4])
        with m1:
            st.markdown("### Prediction")
            st.success(f"**Predicted Class:** {report['predicted_label']}")
            prob_df = pd.DataFrame(
                {
                    "Class": list(report["probabilities"].keys()),
                    "Probability": list(report["probabilities"].values()),
                }
            )
            st.bar_chart(prob_df.set_index("Class"))
            st.text(report["human_readable_summary"])

        with m2:
            st.markdown("### Local SHAP Waterfall Explanation")
            fig = plot_waterfall_figure(
                explanation,
                title=f"Local Explanation ({split.metadata.class_names[target_class]})",
                max_display=12,
            )
            st.pyplot(fig, clear_figure=True)

with tab_bench:
    st.subheader(f"{dataset_name.upper()} Comparative Evaluation Artifacts")
    up_csv = Path(RESULTS_DIR) / f"{dataset_name}_upgraded_comparison.csv"
    comp_csv = up_csv if up_csv.exists() else Path(RESULTS_DIR) / f"{dataset_name}_comparison.csv"
    if comp_csv.exists():
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

    img_cols = st.columns(2)
    for col_widget, fname, caption in [
        (img_cols[0], f"{dataset_name}_improvement_summary.png", "Model Progression Summary"),
        (img_cols[1], f"{dataset_name}_upgraded_roc_curves.png", "Upgraded ROC Curve Progression"),
        (img_cols[0], f"{dataset_name}_upgraded_confusion_matrices.png", "Confusion Matrices"),
        (img_cols[1], f"{dataset_name}_loss_curves.png", "Baseline Loss Curves"),
        (img_cols[0], f"{dataset_name}_shap_bar.png", "Global SHAP Feature Importance"),
        (img_cols[1], f"{dataset_name}_shap_beeswarm.png", "SHAP Beeswarm Summary"),
    ]:
        p = Path(RESULTS_DIR) / fname
        if p.exists():
            col_widget.image(str(p), caption=caption, use_container_width=True)
