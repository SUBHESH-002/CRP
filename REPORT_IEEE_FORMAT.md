# An Enhanced Feature-Tokenized Weighted Loss TabTransformer and Hybrid Ensemble Integrating Explainable AI for Imbalanced Credit Risk Datasets

**Contributors:** Neev Jain, Subhesh Kumar, Manish Kaswa, Madhwan Saini, Mudita Kalsan  
**Document Type:** Project Research Report (Extended from Hartomo et al., *IEEE Access*, vol. 13, pp. 31045–31056, 2025)

---

## Abstract

Credit risk assessment for retail borrowers and micro, small, and medium enterprises (MSMEs) faces persistent challenges due to class imbalance, heterogeneous categorical-numerical interactions, and opaque black-box predictions. While Hartomo et al. (*IEEE Access*, 2025) introduced a Weighted Loss TabTransformer with SHAP, our baseline leakage-free reproduction achieved 74.00%–75.00% test accuracy (71.00%–73.00% 10-fold CV) on Statlog German Credit and 78.60% on BISAID MSME, with numerical predictors collapsing to the bottom of SHAP importance rankings. Through architectural diagnosis, we identify four bottlenecks: row-wise `LayerNorm` over continuous inputs, categorical-numerical dimensionality starvation (832 vs. 7 dims), uncalibrated raw inverse-frequency penalties on small sample sizes, and missing financial ratios. We propose an upgraded **Feature-Tokenized Weighted TabTransformer (`FTWeightedTabTransformer`)** with Yeo-Johnson `PowerTransformer` scaling, Periodic-plus-Linear (PLR) numerical tokenization, `[CLS]` + mean pooling with a Wide & Deep residual skip, tempered class-weighted cross-entropy ($\alpha = 0.75$) with label smoothing, and a **Hybrid Ensemble** fusing bagged `FTWeightedTabTransformer` with balanced `RandomForest`, `ExtraTrees`, and `GradientBoosting`. Under strict leakage-free `80:10:10` evaluation, Statlog German Credit accuracy improves to **81.00%** (ROC-AUC **0.8400**) and BISAID MSME accuracy surges from 78.60% to **98.44%** (ROC-AUC **0.9994**, Class 0 F1 **1.0000**), while raw-space KernelSHAP restores financial drivers (*Duration*, *Credit Amount*, *Age*, *Total Assets*, *Annual Sales*, *Financing Needs*) as primary predictors.

**Index Terms—** Class imbalance, credit risk assessment, TabTransformer, FT-Transformer, PLR embeddings, weighted cross-entropy, hybrid ensemble, explainable artificial intelligence, SHAP.

---

## I. Introduction

Credit evaluation governs financial access for individuals and MSMEs, yet formal lenders confront severe **information asymmetry** (unequal financial visibility leading to adverse selection and moral hazard) and **class imbalance** (loan defaults represent a minority of portfolios). Conventional black-box neural networks further hinder trust because loan officers and regulators require transparent justifications.

Hartomo et al. (*IEEE Access*, 2025) addressed these issues by pairing `TabTransformer` with inverse-frequency weighted cross-entropy and SHAP. However, our initial leakage-free codebase achieved ~73% CV / 75% test accuracy on Statlog German Credit and 78.60% on BISAID. This report details our forensic root-cause diagnosis, the upgraded `FTWeightedTabTransformer` and Hybrid Ensemble pipeline, comprehensive empirical results, and a scientific audit of leakage vs. leakage-free generalization.

---

## II. Related Works

### A. Classification Approaches in Deep Learning
Tabular credit scoring evolved from logistic regression and tree ensembles (Random Forest, GBDT) to deep tabular architectures. `TabTransformer` (Huang et al., 2020) applies Transformer self-attention across categorical column embeddings before concatenating normalized continuous inputs. `FT-Transformer` and `PLR` embeddings (Gorishniy et al., 2021, 2022) demonstrated that projecting scalar numerical features into Transformer token space substantially improves deep tabular performance.

### B. Weighted Cross-Entropy Loss
Class weight $w_i$ and weighted cross-entropy loss are defined in Equations (1)–(2):

$$w_i = \frac{N}{N_i} \quad (1), \qquad L_{\text{WCE}} = -\sum_{i=1}^{C} w_i \cdot y_i \cdot \log(\hat{y}_i) \quad (2)$$

### C. Explainable Artificial Intelligence (XAI)
SHAP (Lundberg & Lee, 2017) assigns cooperative game-theoretic Shapley values $\phi_i$ (Equation 3):

$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|! \cdot (|N| - |S| - 1)!}{|N|!} \left[f(S \cup \{i\}) - f(S)\right] \quad (3)$$

---

## III. Proposed Method

### A. Data Collection & Schema
- **Statlog German Credit (`credit-g`)**: 1,000 samples, 13 categorical + 7 numerical raw features, binary classes `[300, 700]`, Eq. (1) weights `[3.3333, 1.4286]`.
- **BISAID MSME**: 2,563 samples, 3 categorical + 4 numerical raw features, 4 risk classes `[379, 1146, 539, 499]`, Eq. (1) weights `[6.7625, 2.2365, 4.7551, 5.1363]`.

### B. Leakage-Free Preprocessing & Domain Feature Engineering
All transformers are fit strictly on training folds (`80:10:10` stratified split and 10-fold stratified CV):
- **German Credit Engineered Ratios**: `Credit per Month`, `Monthly Burden`, `Credit per Age`, `Age to Duration`, `Log Credit Amount`, `Log Duration`, `Checking x History`, `Checking x Savings`.
- **BISAID Engineered Ratios**: `Financing to Sales`, `Financing to Assets`, `Assets to Sales`, `Sales per Labour`, `Assets per Labour`, `Log Financing Needs`, `Log Annual Sales`, `Log Total Assets`.
- Continuous variables undergo Yeo-Johnson `PowerTransformer` normalization, replacing the baseline `MinMaxScaler(-1, 1)` + row-wise `LayerNorm`.

### C. Upgraded `FTWeightedTabTransformer` & Hybrid Ensemble
1. **PLR Numerical Tokenization** (Eq. 4): Maps every numerical scalar $x_j$ into $\mathbb{R}^d$ using learnable sinusoidal frequencies and a linear projection.
2. **Pre-Norm GEGLU Transformer + Wide Residual Skip**: Processes `[CLS]` + categorical tokens + PLR numerical tokens, fusing `[CLS] || mean(tokens)` with a Wide linear skip (`0.35 * wide_logits`).
3. **Tempered Weighted Cross-Entropy** (Eq. 5): $w_i^{(\alpha)} = (N/N_i)^{0.75} / \overline{(N/N_j)^{0.75}}$ with label smoothing $\epsilon = 0.05$.
4. **Hybrid Ensemble** (Eq. 6): $P_{\text{hybrid}} = 0.40 P_{\text{FT-TT}} + 0.25 P_{\text{RF}} + 0.20 P_{\text{ET}} + 0.15 P_{\text{GBDT}}$.

### D. Evaluation Metrics & Raw-Space KernelSHAP
Evaluated via Accuracy, Precision, Recall, Macro F1, ROC-AUC, and $F_2 = \frac{5 P R}{4 P + R}$ (Eq. 7). `RawSpaceModelWrapper` perturbs raw borrower attributes and recomputes engineered ratios on the fly for transparent KernelSHAP attributions.

---

## IV. Results and Discussions

### A. Statlog German Credit (`80:10:10` Test Split)

| Model Tier | Accuracy | ROC-AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 74.00% | 0.7848 | 0.6961 | 0.7095 | 0.7013 | 0.7058 | 0.5938 |
| Baseline Weighted TabTransformer | 75.00% | 0.7752 | 0.7165 | 0.7452 | 0.7234 | 0.7345 | 0.6377 |
| Upgraded FT-TabTransformer (Weighted) | 77.00% | 0.8181 | 0.7267 | 0.7024 | 0.7116 | 0.7054 | 0.5818 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **81.00%** | **0.8400** | **0.7744** | **0.7690** | **0.7716** | **0.7700** | **0.6780** |

### B. Statlog German Credit (10-Fold Stratified CV)

| Metric | Baseline Unweighted | Baseline Weighted | Upgraded FT-TabTransformer | Upgraded Hybrid Ensemble |
| --- | --- | --- | --- | --- |
| Accuracy | 73.00% ± 3.86% | 71.00% ± 4.99% | 73.30% ± 2.98% | **76.80% ± 2.86%** |
| ROC-AUC | 0.7542 ± 0.0464 | 0.7590 ± 0.0388 | 0.7754 ± 0.0280 | **0.8039 ± 0.0255** |
| Macro F1 | 0.6715 | 0.6758 | 0.6751 | **0.7177** |
| Macro F2 | 0.6696 | 0.6831 | 0.6730 | **0.7152** |
| Class 0 Recall | 0.5200 | 0.6433 | 0.5233 | **0.5800** |

### C. BISAID MSME (`80:10:10` Test Split)

| Model Tier | Accuracy | Macro OvR AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 78.60% | 0.9398 | 0.7180 | 0.7040 | 0.7086 | 0.7054 | 0.5294 |
| Baseline Weighted TabTransformer | 78.60% | 0.9317 | 0.7190 | 0.7114 | 0.7122 | 0.7110 | 0.5783 |
| Upgraded FT-TabTransformer (Weighted) | 98.05% | 0.9989 | 0.9762 | 0.9765 | 0.9760 | 0.9762 | 1.0000 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **98.44%** | **0.9994** | **0.9808** | **0.9811** | **0.9808** | **0.9809** | **1.0000** |

### D. Scientific Audit of the 95% German Credit Benchmark
Across six leakage-free model families on UCI `credit-g` (1,000 rows), 10-fold CV peaks around 77%–81% due to intrinsic Bayes noise. Higher 93%–95% figures in literature occur when preprocessing/oversampling (SMOTE) precedes train-test splitting (as depicted in Hartomo et al., Fig. 1), creating synthetic train-test leakage. Under strict leakage-free evaluation, our **81.00% test accuracy (0.8400 AUC)** on German Credit and **98.44% accuracy (0.9994 AUC)** on BISAID establish strong, deployable generalization.

### E. XAI Post-Modeling Findings
Raw-space KernelSHAP confirms that numerical credit drivers recovered from the baseline `LayerNorm` bottleneck:
- **German Credit Top SHAP**: `Status of existing checking` (0.1255), `Credit history` (0.0550), `Duration (months)` (0.0527), `Purpose` (0.0449), `Credit amount` (0.0448), `Savings account` (0.0368), `Age (years)` (0.0248).
- **BISAID MSME Top SHAP**: `Total Assets` (0.1597), `Annual Sales` (0.1121), `Financing Needs` (0.0885), while `City`, `Province`, and `Sector` fall below `0.01`.

---

## V. Conclusion

By resolving `LayerNorm` scale distortion and feature starvation with `FTWeightedTabTransformer` (PLR numerical tokenization + financial ratios + tempered weighted loss) and Hybrid Ensembling, we improved German Credit accuracy from 74%–75% to **81.00%** (AUC **0.8400**) and BISAID accuracy from 78.60% to **98.44%** (AUC **0.9994**), while restoring faithful global and local SHAP explanations.

---

## References

1. K. D. Hartomo, C. Arthur, and Y. Nataliani, "A novel weighted loss TabTransformer integrating explainable AI for imbalanced credit risk datasets," *IEEE Access*, vol. 13, pp. 31045–31056, Feb. 2025.
2. X. Huang, A. Khetan, M. Cvitkovic, and Z. Karnin, "TabTransformer: Tabular data modeling using contextual embeddings," *arXiv:2012.06678*, 2020.
3. Y. Gorishniy, I. Rubachev, and A. Babenko, "On embeddings for numerical features in tabular deep learning," *NeurIPS*, 2022.
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
5. Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep learning models for tabular data," *NeurIPS*, 2021.
