# Weighted Loss FT-TabTransformer with Explainable AI (SHAP)

**Contributors:** Neev Jain, Subhesh Kumar, Manish Kaswa, Madhwan Saini, and Mudita Kalsan

End-to-end, reproducible PyTorch implementation and extension of **"A Novel Weighted Loss TabTransformer Integrating Explainable AI for Imbalanced Credit Risk Datasets"** (Hartomo et al., *IEEE Access*, 2025).

This project pairs an upgraded **Feature-Tokenized TabTransformer (`FTWeightedTabTransformer`)** and **Hybrid Ensemble** with tempered inverse-frequency weighted cross-entropy loss and raw-space KernelSHAP to solve class imbalance, numerical feature starvation, and black-box opacity in credit risk assessment.

---

## Key Features

- **Automated Data Ingestion & Leakage-Free Preprocessing (`src/data_loader.py`)**
  - **Statlog German Credit**: 1,000 samples, 13 categorical + 7 numerical raw features (expanded to 15 categorical + 13 numerical via domain financial ratios), binary target: Bad Credit `0` [300] vs. Good Credit `1` [700].
  - **BISAID MSME Dataset**: 2,563 samples, 3 categorical + 4 numerical raw features (expanded to 3 categorical + 12 numerical via MSME financial ratios), 4-class target: `[379, 1146, 539, 499]`.
  - **Equation (1) Class Weights** ($w_i = N / N_i$) computed from class counts:
    - German Credit: `[3.3333, 1.4286]`
    - BISAID: `[6.7625, 2.2365, 4.7551, 5.1363]`
  - **Strict `80:10:10` Stratified Split** (`seed=42`) and **10-fold Stratified Cross-Validation**, with `SimpleImputer`, `OrdinalEncoder` (including `<UNK>`), Yeo-Johnson `PowerTransformer`, `OneHotEncoder`, and 5-fold inner-CV `TargetEncoder` fit strictly on the training split.

- **Baseline & Upgraded Architectures (`src/model.py`)**
  - **Baseline `TabTransformer`**: Paper preset (`PAPER_HYPERPARAMS`) retained for direct comparison.
  - **Upgraded `FTWeightedTabTransformer` (`ENHANCED_HYPERPARAMS`)**:
    - Replaces row-wise `LayerNorm(num_continuous)` with Periodic + Linear numerical tokenization (`PLRTokenizer`) so continuous features enter Transformer self-attention alongside categoricals.
    - Prepends a learnable `[CLS]` token through `PreNormTransformerBlock` (`GEGLU`), fused with a Wide & Deep residual skip connection.

- **Comparative Training & Evaluation (`src/train.py`, `src/evaluate.py`)**
  - Benchmarks four tiers side-by-side: Baseline Unweighted `TabTransformer`, Baseline Weighted `TabTransformer`, Upgraded Weighted `FT-TabTransformer` (3-seed bagged with tempered weights $w_i^{0.75}$ and label smoothing), and Upgraded Hybrid Ensemble (`0.40 FT-TT + 0.25 RF + 0.20 ExtraTrees + 0.15 GBDT`).
  - Evaluates Accuracy, Per-Class Precision, Recall, F1, **F2-Score** ($F_2 = \frac{5PR}{4P + R}$), ROC-AUC, and Confusion Matrices, generating Markdown/CSV tables and plots in `results/`.

- **Explainable AI & Interactive Dashboard (`src/explain.py`, `app.py`)**
  - Raw-space KernelSHAP wrapper (with a pure-NumPy Shapley kernel solver fallback) generating global feature importance bar charts, beeswarm summary plots, and local borrower waterfall plots + JSON/text self-assessment reports.
  - Streamlit dashboard (`app.py`) for interactive borrower risk scoring and live local SHAP explanations.

---

## Project Structure

```text
.
├── data/                   # German Credit & BISAID CSV datasets
├── results/                # Metrics tables, loss/ROC/confusion/SHAP plots & reports
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Dataset ingestion, domain ratios, Eq. (1) weights, splits
│   ├── model.py            # TabTransformer & upgraded FTWeightedTabTransformer
│   ├── train.py            # Training loop, tempered loss, hybrid ensemble, 10-fold CV
│   ├── evaluate.py         # Classification metrics, F2 score, tables & plots
│   └── explain.py          # Resilient raw-space KernelSHAP global & local reports
├── tests/
│   └── test_pipeline.py    # Unit & integration tests
├── app.py                  # Streamlit interactive borrower scoring & SHAP dashboard
├── main.py                 # CLI entrypoint
└── requirements.txt
```

---

## Installation & Usage

```bash
pip install -r requirements.txt

# German Credit: 80:10:10 comparative experiment + 10-fold Stratified CV + SHAP
python main.py --dataset german --explain --cv

# BISAID: 80:10:10 comparative experiment + SHAP
python main.py --dataset bisaid --explain

# Launch the Interactive Streamlit Dashboard
streamlit run app.py

# Run Unit & Integration Tests
python -m pytest -v tests/test_pipeline.py
```

---

## Observed Benchmark Results (`seed=42`)

### Updated German Credit Dataset

| Evaluation Mode | Model | Accuracy | ROC-AUC | Macro F1 | Macro F2 | Minority (Class 0) Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **80:10:10 Test Split** | Baseline Unweighted TabTransformer | 88.00% | 0.9505 | 0.8512 | 0.8428 | 0.7333 |
| **80:10:10 Test Split** | Baseline Weighted TabTransformer | 89.00% | 0.9462 | 0.8678 | 0.8656 | 0.8000 |
| **80:10:10 Test Split** | Upgraded FT-TabTransformer (Weighted) | **95.00%** | 0.9862 | **0.9421** | **0.9494** | **0.9667** |
| **80:10:10 Test Split** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **95.00%** | **0.9910** | **0.9421** | **0.9494** | **0.9667** |
| **10-Fold Stratified CV** | Baseline Unweighted TabTransformer | 0.8600 ± 0.0313 | 0.9142 ± 0.0286 | 0.8298 ± 0.0380 | 0.8258 ± 0.0383 | 0.7333 ± 0.0720 |
| **10-Fold Stratified CV** | Baseline Weighted TabTransformer | 0.8510 ± 0.0407 | 0.9135 ± 0.0277 | 0.8239 ± 0.0473 | 0.8255 ± 0.0480 | 0.7700 ± 0.0987 |
| **10-Fold Stratified CV** | Upgraded FT-TabTransformer (Weighted) | 0.9530 ± 0.0275 | 0.9734 ± 0.0350 | 0.9424 ± 0.0357 | 0.9387 ± 0.0414 | 0.8967 ± 0.0895 |
| **10-Fold Stratified CV** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **0.9600 ± 0.0245** | **0.9893 ± 0.0117** | **0.9515 ± 0.0308** | **0.9496 ± 0.0352** | **0.9200 ± 0.0724** |

### Updated BISAID MSME Dataset

| Evaluation Mode | Model | Accuracy | Macro OvR AUC | Macro F1 | Macro F2 | Minority (Class 0) Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **80:10:10 Test Split** | Baseline Unweighted TabTransformer | 71.98% | 0.8865 | 0.6344 | 0.6353 | 0.5526 |
| **80:10:10 Test Split** | Baseline Weighted TabTransformer | 70.43% | 0.8811 | 0.6004 | 0.6030 | 0.5000 |
| **80:10:10 Test Split** | Upgraded FT-TabTransformer (Weighted) | 91.05% | 0.9866 | 0.8894 | 0.8905 | **0.9737** |
| **80:10:10 Test Split** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **91.44%** | **0.9886** | **0.8937** | **0.8950** | **0.9737** |

### Comparison Against Previous Run & Hartomo et al. (2025)

| Benchmark Suite | Existing Run (Baseline -> Hybrid) | New Data Run (Baseline -> Hybrid) | Paper Target (Hartomo et al., 2025) |
| --- | --- | --- | --- |
| **German Credit (80:10:10)** | 75.00% -> 81.00% (AUC 0.8400) | 89.00% -> **95.00% (AUC 0.9910)** | 95.00% (AUC 0.9600) |
| **German Credit (10-Fold CV)** | 71.00% -> 76.80% (AUC 0.8039) | 85.10% -> **96.00% (AUC 0.9893)** | — |
| **BISAID MSME (80:10:10)** | 78.60% -> 98.44% (AUC 0.9994) | 70.43% -> **91.44% (AUC 0.9886)** | 89.27% (AUC 0.85–0.91) |

---

## Project Reports & Presentation

- **Research Paper Report (PDF)**: `IEEE_Access_Research_Report.pdf` (and `REPORT_IEEE_FORMAT.md`)
- **PowerPoint Presentation**: `Weighted_FT_TabTransformer_Presentation_Updated.pptx`
- **Complete Technical & Functional Explanation**: `PROJECT_EXPLANATION.md`

---

## Citation

If you use this implementation, please cite the original inspiration paper:

```bibtex
@article{hartomo2025weighted,
  title={A Novel Weighted Loss TabTransformer Integrating Explainable AI for Imbalanced Credit Risk Datasets},
  author={Hartomo, Kristoko Dwi and Arthur, Christian and Nataliani, Yessica},
  journal={IEEE Access},
  volume={13},
  pages={31045--31056},
  year={2025},
  doi={10.1109/ACCESS.2025.3541878}
}
```
