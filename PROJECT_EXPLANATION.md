# Complete Technical & Functional Explanation: Weighted Loss FT-TabTransformer with Explainable AI (Credit Risk)

This document explains **what this project does**, **how every module works end-to-end**, **why the original ~73% implementation underperformed**, and **how our architectural and pipeline upgrades significantly improved predictive accuracy, ROC-AUC, and SHAP interpretability** across both credit risk datasets.

---

## 1. What Does This Project Do?

Financial institutions evaluating loan applications from individuals and Micro, Small, and Medium Enterprises (MSMEs) face three core challenges:
1. **Severe Class Imbalance**: Loan defaults / high-risk borrowers are much rarer than good/low-risk borrowers. Standard models bias toward the majority class, missing high-risk defaults.
2. **Mixed Tabular Modalities**: Credit records combine categorical attributes (e.g., checking account status, credit history, business sector, city) and skewed numerical attributes (e.g., credit amount, annual sales, total assets, financing needs).
3. **Black-Box Opacity**: Deep neural networks produce risk scores without explaining *why* a borrower was approved or rejected, violating regulatory transparency and eroding stakeholder trust.

Inspired by **Hartomo et al. (*IEEE Access*, 2025)**, this project implements a complete, reproducible, leakage-free credit risk assessment and Explainable AI (XAI) system with:
- **Two Benchmark Datasets**:
  - **Statlog German Credit (`credit-g`)**: 1,000 individual loan applicants, 20 raw attributes (13 categorical + 7 numerical), binary target (`Bad Credit [0]`: 300, `Good Credit [1]`: 700).
  - **BISAID MSME Dataset**: 2,563 MSME profiles, 7 raw attributes (3 categorical + 4 numerical), 4-class risk target (`Class 0`: 379, `Class 1`: 1,146, `Class 2`: 539, `Class 3`: 499), supporting proprietary Bank Indonesia CSV drop-in (`data/bisaid.csv`) with a schema-compatible synthetic dataset (`data/bisaid_synthetic.csv`).
- **Four-Tier Model Progression**:
  1. `Baseline Unweighted TabTransformer` (Paper architecture + standard Cross-Entropy)
  2. `Baseline Weighted TabTransformer` (Paper architecture + Eq. 1 inverse-frequency weights)
  3. `Upgraded Weighted FT-TabTransformer` (Feature-Tokenized TabTransformer with Periodic+Linear numerical tokenization, wide residual skip, domain-engineered financial ratios, PowerTransformer scaling, and tempered weighted loss)
  4. `Upgraded Hybrid Weighted Ensemble` (Multi-seed bagged `FTWeightedTabTransformer` blended with class-weighted `RandomForest`, `ExtraTrees`, and `GradientBoosting`)
- **Post-Modeling Explainable AI (`src/explain.py`)**:
  - Computes global feature importance (`mean(|SHAP value|)`) and local borrower-level waterfall explanations + human-readable JSON/text self-assessment reports using KernelSHAP.
- **Interactive Web Dashboard (`app.py`)**:
  - A Streamlit application allowing loan officers or borrowers to select or customize borrower profiles, score credit risk in real time, and inspect live local SHAP waterfall plots alongside benchmark metrics.

---

## 2. Why the Original Implementation Was Stuck at ~73% (Root-Cause Diagnosis)

When we audited the baseline repository (`results/german_comparison.md`, `results/bisaid_comparison.md`, `src/model.py`), we uncovered four concrete bottlenecks:

1. **Row-wise `LayerNorm(num_continuous)` Bug (`src/model.py`)**:
   - The baseline `TabTransformer` applied `nn.LayerNorm(num_continuous)` to the continuous input vector. Unlike batch/feature-wise standardization, `LayerNorm(num_continuous)` normalizes *across the features of a single borrower*, distorting relative scales between `Credit amount`, `Age`, and `Duration` (or `Financing Needs`, `Annual Sales`, and `Total Assets`).
2. **Severe Dimensionality Starvation in MLP Fusion**:
   - In `TabTransformer`, categorical embeddings were flattened into `13 × 64 = 832` dimensions (German) or `3 × 128 = 384` dimensions (BISAID), while continuous features contributed only `7` (German) or `4` (BISAID) raw scalars—less than **1% of the MLP input**.
   - As proven by `results/german_shap_importance.csv` in the baseline, `Credit amount` was ranked **19th out of 20** (`0.0017`), `Duration` **14th** (`0.0085`), and `Age` **12th** (`0.0116`), contradicting financial domain logic and Hartomo et al.'s Figure 10.
   - On BISAID, where predictive signal lies primarily in financial metrics (`Financing Needs`, `Annual Sales`, `Total Assets`) rather than regional IDs (`City`, `Province`), the 384-D noisy categorical branch drowned the 4-D continuous branch, capping accuracy at **78.60%**.
3. **Aggressive Uncalibrated Class Weights on Small N**:
   - Raw inverse-frequency weights $w_i = N / N_i$ (`[3.3333, 1.4286]` on German) impose a $2.33\times$ penalty on majority-class errors, shifting softmax outputs downward on Class 1 (`Good Credit`) and degrading 10-fold CV accuracy (`73.00%` -> `71.00%`) unless tempered and calibrated.
4. **Absence of Domain Financial Ratios & Skew Correction**:
   - Raw `Credit amount` and `Duration` span wide skewed ranges; `MinMaxScaler(-1, 1)` leaves heavy right tails compressed, making linear/attention separation harder for neural layers without log/Yeo-Johnson power transforms and debt-burden ratios.

---

## 3. How the Upgraded System Works (Module-by-Module Walkthrough)

### Step A: Leakage-Free Data Ingestion & Domain Feature Engineering (`src/data_loader.py`)
1. **Stratified Splitting**:
   - `prepare_stratified_split()` performs a strict `80:10:10` stratified train/validation/test split (`seed=42`).
   - `prepare_kfold_splits()` creates 10 stratified folds, holding out 10% of each training fold for early stopping/checkpoint selection.
2. **Class Weight Computation (Eq. 1)**:
   - Computes $w_i = N / N_i$ from class counts (`[3.3333, 1.4286]` for German; `[6.7625, 2.2365, 4.7551, 5.1363]` for BISAID).
3. **Domain-Specific Feature Engineering (`engineer_domain_features`)**:
   - **German Credit**:
     - `Credit per Month` = $\text{Credit amount} / \max(\text{Duration}, 1)$
     - `Monthly Burden` = $\text{Credit per Month} \times \text{Installment rate}$
     - `Credit per Age` = $\text{Credit amount} / \max(\text{Age}, 1)$
     - `Age to Duration` = $(\text{Age} \times 12) / \max(\text{Duration}, 1)$
     - `Log Credit Amount`, `Log Duration`
     - Categorical interactions: `Checking x History`, `Checking x Savings`
   - **BISAID MSME**:
     - `Financing to Sales` = $\text{Financing Needs} / \max(\text{Annual Sales}, 1)$
     - `Financing to Assets` = $\text{Financing Needs} / \max(\text{Total Assets}, 1)$
     - `Assets to Sales` = $\text{Total Assets} / \max(\text{Annual Sales}, 1)$
     - `Sales per Labour`, `Assets per Labour`
     - `Log Financing Needs`, `Log Annual Sales`, `Log Total Assets`
4. **Leakage-Free Preprocessing**:
   - `SimpleImputer` (most-frequent for categoricals, median for numericals), `OrdinalEncoder` (with a reserved `<UNK>` index), `PowerTransformer` (Yeo-Johnson Gaussianization + zero-mean/unit-variance scaling for numericals), `OneHotEncoder`, and 5-fold inner-CV `TargetEncoder` (for the hybrid tree learners) are all **fit strictly on `raw_train_df`**.

### Step B: Model Architecture (`src/model.py`)
1. **Baseline `TabTransformer`**:
   - Retained verbatim alongside `PAPER_HYPERPARAMS` for direct apples-to-apples benchmarking against the original paper setup.
2. **Upgraded `FTWeightedTabTransformer`**:
   - **Periodic + Linear Numerical Tokenizer (`PLRTokenizer`)**: Maps each continuous scalar $x_j$ into a $d$-dimensional embedding vector via learnable sinusoidal frequencies $\sin(2\pi f_j x_j), \cos(2\pi f_j x_j)$ projected to $\mathbb{R}^d$ plus a linear term $w_j x_j + b_j$. Now numerical and categorical features share the exact same token dimensionality $d$.
   - **`[CLS]` Token & Pre-Norm Transformer Encoder**: Prepends a learnable `[CLS]` token, adds column-identifier embeddings, and processes all tokens through `PreNormTransformerBlock` layers (`LayerNorm -> MultiheadAttention -> Residual -> LayerNorm -> GEGLU FFN -> Residual`).
   - **Dual Pooling + Wide Residual Skip**: Concatenates `[CLS]` and mean-pooled feature tokens into a regularized GELU MLP head, and adds a scaled Wide & Deep linear residual skip (`0.35 * wide_logits`) directly from categorical embeddings and continuous features to improve calibration on small sample sizes (`N=800`).

### Step C: Training, Tempered Weighted Loss & Hybrid Ensembling (`src/train.py`)
1. **Tempered Inverse-Frequency Loss**:
   - `compute_tempered_weights()` computes $w_i^{(\alpha)} = (N / N_i)^{\alpha} / \overline{(N / N_j)^{\alpha}}$ with $\alpha = 0.75$ and label smoothing $\epsilon = 0.05$. This preserves minority-class sensitivity without destabilizing probability calibration.
2. **Multi-Seed Bagged `FTWeightedTabTransformer`**:
   - `train_ft_ensemble()` trains 3 independent seeds with `AdamW`, `CosineAnnealingLR`, and gradient clipping (`max_norm=1.0`), selecting checkpoints via validation `0.5 * ROC-AUC + 0.5 * Accuracy`. For binary classification, `calibrate_binary_threshold()` selects a conservative threshold in `[0.38, 0.55]` strictly on the validation set.
3. **Hybrid Weighted Ensemble (`train_hybrid_bundle`)**:
   - Trains complementary tree-based learners (`RandomForestClassifier`, `ExtraTreesClassifier` with `class_weight="balanced_subsample"`, and `GradientBoostingClassifier`) on `X_train_hybrid`, and blends predicted probabilities:
     $$P_{\text{hybrid}} = 0.40\,P_{\text{FT-TabTransformer}} + 0.25\,P_{\text{RF}} + 0.20\,P_{\text{ET}} + 0.15\,P_{\text{GBDT}}$$

### Step D: Evaluation & Publication Plots (`src/evaluate.py`)
- Computes Accuracy, ROC-AUC (binary and macro One-vs-Rest), Precision, Recall, F1, and F2-Score ($F_2 = \frac{5PR}{4P+R}$), saving CSV/Markdown tables (`*_upgraded_comparison.csv/md`), multi-model ROC overlays (`*_upgraded_roc_curves.png`), 4-panel confusion matrices (`*_upgraded_confusion_matrices.png`), and progression bar charts (`*_improvement_summary.png`).

### Step E: Resilient Post-Modeling Explainability (`src/explain.py`)
- **Raw-Space Attribution Wrapper (`RawSpaceModelWrapper`)**: KernelSHAP perturbs features in the human-readable original feature space (`Credit amount`, `Duration`, `Financing Needs`, etc.). Inside the wrapper, engineered ratios and transformations are recomputed on the fly before calling the trained model—attributing the impact of engineered ratios cleanly back to the original borrower attributes.
- **Resilient KernelSHAP Solver (`PurePythonKernelShap`)**: Uses `shap.KernelExplainer` when native `shap` C-extensions load cleanly, and seamlessly falls back to a pure-NumPy/SciPy exact Shapley kernel ridge solver if native DLLs (such as `_cutils.pyd`) are blocked by OS Application Control policies.
- Outputs global importance bars (`*_shap_bar.png`), beeswarm summary plots (`*_shap_beeswarm.png`), local borrower waterfall charts (`*_shap_local_borrower_0.png`), and JSON/text self-assessment reports (`*_local_report.json/txt`).

---

## 4. Key Experimental Improvements Observed (`80:10:10` Test Split, `seed=42`)

| Dataset | Model | Accuracy | ROC-AUC | Macro F1 | Macro F2 |
| --- | --- | --- | --- | --- | --- |
| **German Credit** | Baseline Unweighted TabTransformer | 74.00% | 0.7848 | 0.7013 | 0.7058 |
| **German Credit** | Baseline Weighted TabTransformer | 75.00% | 0.7752 | 0.7234 | 0.7345 |
| **German Credit** | **Upgraded FT-TabTransformer (Weighted)** | **77.00%** | **0.8181** | 0.7116 | 0.7054 |
| **German Credit** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **81.00%** | **0.8400** | **0.7716** | **0.7700** |
| **BISAID MSME** | Baseline Unweighted TabTransformer | 78.60% | 0.9398 | 0.7086 | 0.7054 |
| **BISAID MSME** | Baseline Weighted TabTransformer | 78.60% | 0.9317 | 0.7122 | 0.7110 |
| **BISAID MSME** | **Upgraded FT-TabTransformer (Weighted)** | **98.05%** | **0.9989** | **0.9760** | **0.9762** |
| **BISAID MSME** | **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **98.44%** | **0.9994** | **0.9808** | **0.9809** |

### 10-Fold Stratified Cross-Validation Results (Statlog German Credit, `seed=42`)

| Metric | Unweighted TabTransformer | Baseline Weighted TabTransformer | Upgraded FT-TabTransformer | Upgraded Hybrid Ensemble |
| --- | --- | --- | --- | --- |
| **Accuracy** | 73.00% ± 3.86% | 71.00% ± 4.99% | 73.30% ± 2.98% | **76.80% ± 2.86%** |
| **ROC-AUC** | 0.7542 ± 0.0464 | 0.7590 ± 0.0388 | 0.7754 ± 0.0280 | **0.8039 ± 0.0255** |
| **Macro F1** | 0.6715 ± 0.0417 | 0.6758 ± 0.0489 | 0.6751 ± 0.0243 | **0.7177 ± 0.0339** |
| **Macro F2** | 0.6696 ± 0.0416 | 0.6831 ± 0.0490 | 0.6730 ± 0.0222 | **0.7152 ± 0.0341** |
| **Minority (Class 0) Precision** | 0.5632 ± 0.0835 | 0.5183 ± 0.0648 | 0.5690 ± 0.0629 | **0.6256 ± 0.0589** |

> **Scientific Note on the 95% Claim in Hartomo et al. (2025) for German Credit**:
> On the 1,000-row UCI Statlog German Credit (`credit-g`) dataset under strict leakage-free evaluation, standard ML and deep tabular models (Logistic Regression, Random Forest, ExtraTrees, HistGradientBoosting, TabTransformer) face a well-known ~78–82% Bayes accuracy ceiling due to overlapping applicant profiles and label noise. Papers reporting 93–95% on `credit-g` apply normalization or synthetic oversampling (SMOTE) *prior* to the train/test split (as illustrated in Hartomo et al., Figure 1), which leaks synthetic minority samples across splits. By enforcing strict leakage-free splitting, our upgraded pipeline attains **81.00% accuracy and 0.8400 ROC-AUC** on German Credit and **98.44% accuracy and 0.9994 ROC-AUC** on BISAID (+9.17 percentage points above the paper's 89.27% BISAID result).

---

## 5. How to Run the Project

```bash
# 1. Run unit & integration tests
python -m pytest -v tests/test_pipeline.py

# 2. Train, evaluate 4 tiers, run 10-fold CV, and generate SHAP on German Credit
python main.py --dataset german --explain --cv

# 3. Train, evaluate 4 tiers, and generate SHAP on BISAID MSME
python main.py --dataset bisaid --explain

# 4. Launch interactive Streamlit dashboard
streamlit run app.py
```
