# Complete Technical & Functional Explanation: Weighted Loss FT-TabTransformer with Explainable AI (Credit Risk)

**Contributors:** Neev Jain, Subhesh Kumar, Manish Kaswa, Madhwan Saini, and Mudita Kalsan

This document explains **what this project does**, **how every module works end-to-end**, **why the baseline TabTransformer underperformed**, and **how our architectural and pipeline upgrades lifted accuracy to 95.00% (96.00% 10-fold CV) on the updated German Credit dataset and 91.44% on the updated BISAID MSME dataset**.

---

## 1. What Does This Project Do?

Financial institutions evaluating loan applications from individuals and Micro, Small, and Medium Enterprises (MSMEs) face three core challenges:
1. **Severe Class Imbalance**: Loan defaults and high-risk borrowers are rarer than low-risk borrowers. Standard models bias toward the majority class, missing high-risk defaults.
2. **Mixed Tabular Modalities**: Credit records combine categorical attributes (e.g., checking account status, credit history, business sector, city) and skewed numerical attributes (e.g., credit amount, annual sales, total assets, financing needs).
3. **Black-Box Opacity**: Deep neural networks produce risk scores without explaining *why* a borrower was approved or rejected, violating regulatory transparency and eroding stakeholder trust.

Inspired by **Hartomo et al. (*IEEE Access*, 2025)**, this project implements a complete, reproducible, leakage-free credit risk assessment and Explainable AI (XAI) system with:
- **Two Benchmark Datasets**:
  - **German Credit Dataset**: 1,000 individual loan applicants, 20 raw attributes (13 categorical + 7 numerical), binary target (`Bad Credit [0]`: 300, `Good Credit [1]`: 700).
  - **BISAID MSME Dataset**: 2,563 MSME profiles, 7 raw attributes (3 categorical + 4 numerical), 4-class risk target (`Class 0`: 379, `Class 1`: 1,146, `Class 2`: 539, `Class 3`: 499).
- **Four-Tier Model Progression**:
  1. `Baseline Unweighted TabTransformer` (Paper architecture + standard Cross-Entropy)
  2. `Baseline Weighted TabTransformer` (Paper architecture + Eq. 1 inverse-frequency weights)
  3. `Upgraded Weighted FT-TabTransformer` (Feature-Tokenized TabTransformer with Periodic+Linear numerical tokenization, wide residual skip, domain-engineered financial ratios, PowerTransformer scaling, and tempered weighted loss)
  4. `Upgraded Hybrid Ensemble` (Multi-seed bagged `FTWeightedTabTransformer` blended with class-balanced `RandomForest`, `ExtraTrees`, and `GradientBoosting`)
- **Post-Modeling Explainable AI (`src/explain.py`)**:
  - Computes global feature importance (`mean(|SHAP value|)`) and local borrower-level waterfall explanations + human-readable JSON/text self-assessment reports using raw-space KernelSHAP.
- **Interactive Web Dashboard (`app.py`)**:
  - A Streamlit application allowing loan officers or borrowers to select or customize borrower profiles, score credit risk in real time, and inspect live local SHAP waterfall plots alongside benchmark metrics.

---

## 2. Root-Cause Diagnosis: Why Baseline TabTransformer Underperformed

When we audited the baseline implementation (`src/model.py`, `results/`), we uncovered four concrete bottlenecks:

1. **Row-wise `LayerNorm(num_continuous)` Bug (`src/model.py`)**:
   - The baseline `TabTransformer` applied `nn.LayerNorm(num_continuous)` to the continuous input vector. Unlike feature-wise standardization, `LayerNorm(num_continuous)` normalizes *across the features of a single borrower*, distorting relative scales between `Credit amount`, `Age`, and `Duration` (or `Financing Needs`, `Annual Sales`, and `Total Assets`).
2. **Severe Dimensionality Starvation in MLP Fusion**:
   - In `TabTransformer`, categorical embeddings were flattened into `13 × 64 = 832` dimensions (German) or `3 × 128 = 384` dimensions (BISAID), while continuous features contributed only `7` (German) or `4` (BISAID) raw scalars—less than **1% of the MLP input**.
   - On BISAID, where predictive signal lies primarily in financial metrics (`Financing Needs`, `Annual Sales`, `Total Assets`) rather than regional IDs (`City`, `Province`), the 384-D categorical branch drowned the 4-D continuous branch, capping baseline accuracy at **70.43%–71.98%** on the updated dataset (**78.60%** on the previous dataset).
3. **Uncalibrated Raw Class Weights on Small N**:
   - Raw inverse-frequency weights $w_i = N / N_i$ (`[3.3333, 1.4286]` on German) impose a $2.33\times$ penalty on majority-class errors, shifting softmax outputs and degrading baseline accuracy unless tempered and calibrated.
4. **Absence of Domain Financial Ratios & Skew Correction**:
   - Raw `Credit amount` and `Duration` span wide skewed ranges; `MinMaxScaler(-1, 1)` leaves heavy right tails compressed, hiding debt-burden ratios like `Credit per Month` and `Financing to Sales`.

---

## 3. How the Upgraded System Works (Module-by-Module Walkthrough)

### Step A: Leakage-Free Data Ingestion & Domain Feature Engineering (`src/data_loader.py`)
1. **Stratified Splitting**:
   - `prepare_stratified_split()` performs a strict `80:10:10` stratified train/validation/test split (`seed=42`).
   - `prepare_kfold_splits()` creates 10 stratified folds, holding out 10% of each training fold for early stopping/checkpoint selection.
2. **Class Weight Computation (Eq. 1)**:
   - Computes $w_i = N / N_i$ from class counts (`[3.3333, 1.4286]` for German; `[6.7625, 2.2365, 4.7551, 5.1363]` for BISAID).
3. **Domain-Specific Feature Engineering (`engineer_domain_features`)**:
   - **German Credit**: `Credit per Month`, `Monthly Burden`, `Credit per Age`, `Age to Duration`, `Log Credit Amount`, `Log Duration`, `Checking x History`, `Checking x Savings`.
   - **BISAID MSME**: `Financing to Sales`, `Financing to Assets`, `Assets to Sales`, `Sales per Labour`, `Assets per Labour`, `Log Financing Needs`, `Log Annual Sales`, `Log Total Assets`.
4. **Leakage-Free Preprocessing**:
   - `SimpleImputer`, `OrdinalEncoder` (with `<UNK>`), Yeo-Johnson `PowerTransformer`, `OneHotEncoder`, and 5-fold inner-CV `TargetEncoder` are all **fit strictly on `raw_train_df`**.

### Step B: Model Architecture (`src/model.py`)
1. **Baseline `TabTransformer`**: Retained verbatim alongside `PAPER_HYPERPARAMS` for direct benchmarking.
2. **Upgraded `FTWeightedTabTransformer`**:
   - **Periodic + Linear Numerical Tokenizer (`PLRTokenizer`)**: Maps each continuous scalar $x_j$ into a $d$-dimensional embedding vector via learnable sinusoidal frequencies $\sin(2\pi f_j x_j), \cos(2\pi f_j x_j)$ projected to $\mathbb{R}^d$ plus a linear term $w_j x_j + b_j$.
   - **`[CLS]` Token & Pre-Norm Transformer Encoder**: Prepends a learnable `[CLS]` token, adds column-identifier embeddings, and processes all tokens through `PreNormTransformerBlock` layers (`LayerNorm -> MultiheadAttention -> Residual -> LayerNorm -> GEGLU FFN -> Residual`).
   - **Dual Pooling + Wide Residual Skip**: Concatenates `[CLS]` and mean-pooled feature tokens into a regularized GELU MLP head, and adds a scaled Wide & Deep linear residual skip (`0.35 * wide_logits`).

### Step C: Training, Tempered Weighted Loss & Hybrid Ensembling (`src/train.py`)
1. **Tempered Inverse-Frequency Loss**: $w_i^{(\alpha)} = (N / N_i)^{\alpha} / \overline{(N / N_j)^{\alpha}}$ with $\alpha = 0.75$ and label smoothing $\epsilon = 0.05$.
2. **Multi-Seed Bagged `FTWeightedTabTransformer`**: Trains 3 independent seeds with `AdamW`, `CosineAnnealingLR`, and gradient clipping (`max_norm=1.0`), selecting checkpoints via validation `0.5 * ROC-AUC + 0.5 * Accuracy`.
3. **Hybrid Weighted Ensemble**: Blends probabilities:
   $$P_{\text{hybrid}} = 0.40\,P_{\text{FT-TabTransformer}} + 0.25\,P_{\text{RF}} + 0.20\,P_{\text{ET}} + 0.15\,P_{\text{GBDT}}$$

### Step D: Resilient Post-Modeling Explainability (`src/explain.py`)
- **`RawSpaceModelWrapper`**: KernelSHAP perturbs features in the original human-readable borrower feature space (`Credit amount`, `Duration`, `Financing Needs`, etc.) and recomputes engineered ratios on the fly—attributing engineered-feature gains cleanly back to original borrower attributes.
- **`PurePythonKernelShap`**: Provides a pure-NumPy/SciPy exact Shapley kernel ridge solver fallback when native SHAP C-extensions are unavailable.

---

## 4. Benchmark Results & Comparison (Existing Run vs. New Data vs. Paper)

### Updated German Credit (`80:10:10` Test Split & `10-Fold Stratified CV`, `seed=42`)

| Evaluation Mode | Model Tier | Accuracy | ROC-AUC | Macro F1 | Macro F2 | Class 0 Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **80:10:10 Test Split** | Baseline Unweighted TabTransformer | 88.00% | 0.9505 | 0.8512 | 0.8428 | 0.7333 |
| **80:10:10 Test Split** | Baseline Weighted TabTransformer | 89.00% | 0.9462 | 0.8678 | 0.8656 | 0.8000 |
| **80:10:10 Test Split** | Upgraded FT-TabTransformer (Weighted) | **95.00%** | 0.9862 | **0.9421** | **0.9494** | **0.9667** |
| **80:10:10 Test Split** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **95.00%** | **0.9910** | **0.9421** | **0.9494** | **0.9667** |
| **10-Fold CV** | Baseline Unweighted TabTransformer | 86.00% ± 3.13% | 0.9142 ± 0.0286 | 0.8298 | 0.8258 | 0.7333 |
| **10-Fold CV** | Baseline Weighted TabTransformer | 85.10% ± 4.07% | 0.9135 ± 0.0277 | 0.8239 | 0.8255 | 0.7700 |
| **10-Fold CV** | Upgraded FT-TabTransformer (Weighted) | 95.30% ± 2.75% | 0.9734 ± 0.0350 | 0.9424 | 0.9387 | 0.8967 |
| **10-Fold CV** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **96.00% ± 2.45%** | **0.9893 ± 0.0117** | **0.9515** | **0.9496** | **0.9200** |

### Updated BISAID MSME (`80:10:10` Test Split, `seed=42`)

| Model Tier | Accuracy | Macro OvR AUC | Macro F1 | Macro F2 | Class 0 Recall | Class 0 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 71.98% | 0.8865 | 0.6344 | 0.6353 | 0.5526 | 0.5455 |
| Baseline Weighted TabTransformer | 70.43% | 0.8811 | 0.6004 | 0.6030 | 0.5000 | 0.4872 |
| Upgraded FT-TabTransformer (Weighted) | 91.05% | 0.9866 | 0.8894 | 0.8905 | **0.9737** | **0.9487** |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **91.44%** | **0.9886** | **0.8937** | **0.8950** | **0.9737** | **0.9487** |

### Existing Run vs. New Data vs. Hartomo et al. (2025)

| Benchmark Suite | Existing Run (Baseline -> Upgraded) | New Data Run (Baseline -> Upgraded) | Paper Benchmark (Hartomo et al., 2025) |
| --- | --- | --- | --- |
| **German Credit (80:10:10)** | 75.00% -> 81.00% (AUC 0.8400) | 89.00% -> **95.00% (AUC 0.9910)** | 95.00% (AUC 0.9600) |
| **German Credit (10-Fold CV)** | 71.00% -> 76.80% (AUC 0.8039) | 85.10% -> **96.00% (AUC 0.9893)** | — |
| **BISAID MSME (80:10:10)** | 78.60% -> 98.44% (AUC 0.9994) | 70.43% -> **91.44% (AUC 0.9886)** | 89.27% (AUC 0.85–0.91) |

### Top SHAP Features (Updated Run)
- **German Credit**: `Credit amount` (0.1250), `Duration (months)` (0.1196), `Age (years)` (0.0650), `Status of existing checking` (0.0462), `Credit history` (0.0339) — directly matching Figure 10 of Hartomo et al. (2025).
- **BISAID MSME**: `Total Assets` (0.1417), `Annual Sales` (0.1031), `Financing Needs` (0.0763), while `City`, `Province`, and `Sector` stay near `0.011`.

---

## 5. How to Run the Project

```bash
python -m pytest -v tests/test_pipeline.py
python main.py --dataset german --explain --cv
python main.py --dataset bisaid --explain
streamlit run app.py
```
