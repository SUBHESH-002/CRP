# Weighted Loss TabTransformer with Explainable AI (SHAP)

End-to-end, reproducible PyTorch implementation of **"A Novel Weighted Loss TabTransformer Integrating Explainable AI for Imbalanced Credit Risk Datasets"** (Hartomo et al., *IEEE Access*, 2025).

This project pairs a custom `TabTransformer` architecture with inverse-frequency weighted cross-entropy loss and post-modeling SHAP (`KernelExplainer`) to address class imbalance and black-box opacity in credit risk assessment.

---

## Key Features

- **Automated Data Ingestion & Leakage-Free Preprocessing (`src/data_loader.py`)**
  - **Statlog German Credit** (`credit-g`, 1,000 samples, 13 categorical + 7 numerical features, binary target: Bad Credit `0` [300] vs. Good Credit `1` [700]).
  - **BISAID MSME Dataset** (2,563 samples, 3 categorical + 4 numerical features, 4-class target: `[379, 1146, 539, 499]`), supporting raw CSV drop-in under `data/` (`bisaid.csv`) with a deterministic schema-compatible synthetic fallback (`data/bisaid_synthetic.csv`).
  - **Equation (1) Class Weights** ($w_i = N / N_i$) computed from the full dataset distribution **prior to splitting**:
    - German Credit: `[3.3333, 1.4286]`
    - BISAID: `[6.7625, 2.2365, 4.7551, 5.1363]`
  - **Strict `80:10:10` Stratified Split** (`seed=42`) and **10-fold Stratified Cross-Validation**, with `SimpleImputer`, `OrdinalEncoder` (including an `<UNK>` slot), and `MinMaxScaler(feature_range=(-1, 1))` fit strictly on the training split.

- **Custom PyTorch TabTransformer (`src/model.py`)**
  - Column-specific `nn.Embedding` layers + learnable column-identifier embeddings passed through `depth` Transformer encoder blocks (`MultiheadAttention`, `Add & LayerNorm`, `GEGLU` feed-forward network, `Add & LayerNorm`).
  - Continuous features normalized via `nn.LayerNorm(num_continuous)` and concatenated with flattened contextualized categorical tokens into a regularized MLP classifier head.
  - Paper hyperparameter presets (`PAPER_HYPERPARAMS`):
    - **German Credit**: `dim=64`, `dim_out=2`, `depth=2`, `heads=2`, `attn_dropout=0.1`, `ff_dropout=0.1`, `batch_size=64`, `epochs=100`
    - **BISAID**: `dim=128`, `dim_out=4`, `depth=1`, `heads=2`, `attn_dropout=0.1`, `ff_dropout=0.1`, `batch_size=64`, `epochs=100`

- **Comparative Training & Evaluation (`src/train.py`, `src/evaluate.py`)**
  - Trains **Unweighted `CrossEntropyLoss`** vs. **Weighted `CrossEntropyLoss`** side-by-side on identical splits using `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau`, gradient clipping (`max_norm=1.0`), and checkpointing on composite validation `0.5 * MacroF1 + 0.5 * ROC-AUC`.
  - Evaluates Accuracy, Per-Class Precision, Recall, F1, **F2-Score** ($F_2 = \frac{5PR}{4P + R}$), ROC-AUC, and Confusion Matrices, generating Markdown/CSV tables and publication-style plots in `results/`.

- **Explainable AI & Interactive Dashboard (`src/explain.py`, `app.py`)**
  - `shap.KernelExplainer` with `shap.kmeans` background summary generating global feature importance bar charts, SHAP beeswarm summary plots, and local borrower waterfall plots + JSON/text self-assessment reports.
  - Streamlit dashboard (`app.py`) for interactive borrower risk scoring and live local SHAP explanations.

---

## Project Structure

```text
.
├── data/                   # Cached German Credit CSV & BISAID raw/synthetic CSV
├── results/                # Metrics tables, loss/ROC/confusion/SHAP plots & reports
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Dataset ingestion, Eq. (1) weights, 80:10:10 & 10-fold splits
│   ├── model.py            # Custom PyTorch TabTransformer & paper hyperparameters
│   ├── train.py            # Training loop, scheduler, checkpointing, 10-fold CV
│   ├── evaluate.py         # Classification metrics, F2 score, tables & plots
│   └── explain.py          # SHAP KernelExplainer global & local borrower reports
├── tests/
│   └── test_pipeline.py    # Unit & integration tests
├── app.py                  # Streamlit interactive borrower scoring & SHAP dashboard
├── main.py                 # CLI entrypoint
└── requirements.txt
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. Train, Evaluate, and Run SHAP Explanations

```bash
# Statlog German Credit: 80:10:10 comparative experiment + 10-fold Stratified CV + SHAP
python main.py --dataset german --explain --cv

# BISAID: 80:10:10 comparative experiment + SHAP (uses data/bisaid.csv if present, else synthetic fallback)
python main.py --dataset bisaid --explain
```

Optional CLI flags:
- `--epochs <int>`: Override epoch count (default: `100`).
- `--seed <int>`: Random seed for splitting and training (default: `42`).
- `--borrower-idx <int>`: Test-set borrower index for local SHAP waterfall & report (default: `0`).
- `--skip-train`: Run `--explain` using an existing saved checkpoint in `results/`.

### 2. Launch the Interactive Streamlit Dashboard

```bash
streamlit run app.py
```

### 3. Run Unit & Integration Tests

```bash
python -m pytest -v tests/test_pipeline.py
```

---

## Observed Benchmark Results (`seed=42`)

### Statlog German Credit (Public `credit-g`)

| Evaluation Mode | Model | Accuracy | ROC-AUC | Macro F1 | Macro F2 | Minority (Class 0) Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **80:10:10 Test Split** | Baseline Unweighted TabTransformer | 74.00% | 0.7848 | 0.7013 | 0.7058 | 0.6333 |
| **80:10:10 Test Split** | Baseline Weighted TabTransformer | 75.00% | 0.7752 | 0.7234 | 0.7345 | **0.7333** |
| **80:10:10 Test Split** | Upgraded FT-TabTransformer (Weighted) | 77.00% | 0.8181 | 0.7116 | 0.7054 | 0.5333 |
| **80:10:10 Test Split** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **81.00%** | **0.8400** | **0.7716** | **0.7700** | 0.6667 |
| **10-Fold Stratified CV** | Baseline Unweighted TabTransformer | 0.7300 ± 0.0386 | 0.7542 ± 0.0464 | 0.6715 ± 0.0417 | 0.6696 ± 0.0416 | 0.5200 ± 0.0971 |
| **10-Fold Stratified CV** | Baseline Weighted TabTransformer | 0.7100 ± 0.0499 | 0.7590 ± 0.0388 | 0.6758 ± 0.0489 | 0.6831 ± 0.0490 | **0.6433 ± 0.0754** |
| **10-Fold Stratified CV** | Upgraded FT-TabTransformer (Weighted) | 0.7330 ± 0.0298 | 0.7754 ± 0.0280 | 0.6751 ± 0.0243 | 0.6730 ± 0.0222 | 0.5233 ± 0.0738 |
| **10-Fold Stratified CV** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **0.7680 ± 0.0286** | **0.8039 ± 0.0255** | **0.7177 ± 0.0339** | **0.7152 ± 0.0341** | 0.5800 ± 0.0706 |

### BISAID (Schema-Compatible Synthetic Fallback)

| Evaluation Mode | Model | Accuracy | Macro OvR AUC | Macro F1 | Macro F2 | Minority (Class 0) Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **80:10:10 Test Split** | Baseline Unweighted TabTransformer | 78.60% | 0.9398 | 0.7086 | 0.7054 | 0.4737 |
| **80:10:10 Test Split** | Baseline Weighted TabTransformer | 78.60% | 0.9317 | 0.7122 | 0.7110 | 0.6316 |
| **80:10:10 Test Split** | Upgraded FT-TabTransformer (Weighted) | 98.05% | 0.9989 | 0.9760 | 0.9762 | **1.0000** |
| **80:10:10 Test Split** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **98.44%** | **0.9994** | **0.9808** | **0.9809** | **1.0000** |

> **Note:** To run on the proprietary Bank Indonesia BISAID dataset, place the raw CSV at `data/bisaid.csv` and re-run `python main.py --dataset bisaid --explain`.

---

## Project Reports & Presentation

- **IEEE Access Two-Column Research Paper (PDF)**: `IEEE_Access_Research_Report.pdf` (and `REPORT_IEEE_FORMAT.md`)
- **PowerPoint Presentation**: `Weighted_FT_TabTransformer_Presentation.pptx`
- **Complete Technical & Functional Explanation**: `PROJECT_EXPLANATION.md`

---

## Citation

If you use this implementation, please cite the original paper:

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
