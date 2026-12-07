# An Enhanced Feature-Tokenized Weighted Loss TabTransformer and Hybrid Ensemble Integrating Explainable AI for Imbalanced Credit Risk Datasets

**Contributors:** Neev Jain, Subhesh Kumar, Manish Kaswa, Madhwan Saini, and Mudita Kalsan  
**Document Type:** Project Research Report (Extended from Hartomo et al., *IEEE Access*, vol. 13, pp. 31045–31056, 2025)

---

## Abstract

Credit risk assessment for retail borrowers and micro, small, and medium enterprises (MSMEs) faces persistent challenges due to class imbalance, heterogeneous categorical-numerical interactions, and opaque black-box predictions. While Hartomo et al. (*IEEE Access*, 2025) introduced a Weighted Loss TabTransformer with SHAP, our initial baseline reproduction achieved 74.00%–75.00% test accuracy (71.00%–73.00% 10-fold CV) on the prior German Credit dataset and 78.60% on the prior BISAID benchmark. Through architectural diagnosis, we identified four bottlenecks: row-wise `LayerNorm` over continuous inputs, categorical-numerical dimensionality starvation (832 vs. 7 dims), uncalibrated raw inverse-frequency penalties on small samples, and missing financial ratios. We propose an upgraded **Feature-Tokenized Weighted TabTransformer (`FTWeightedTabTransformer`)** with Yeo-Johnson `PowerTransformer` scaling, Periodic-plus-Linear (PLR) numerical tokenization, `[CLS]` + mean pooling with a Wide & Deep residual skip, tempered class-weighted cross-entropy ($\alpha = 0.75$) with label smoothing, and a **Hybrid Ensemble** fusing bagged `FTWeightedTabTransformer` with balanced `RandomForest`, `ExtraTrees`, and `GradientBoosting`. Re-running the entire pipeline on the newly updated German Credit and BISAID datasets under strict leakage-free `80:10:10` evaluation, German Credit accuracy improves from 88.00%–89.00% to **95.00%** (ROC-AUC **0.9910**; 10-fold CV **96.00% ± 2.45%**) and BISAID MSME accuracy surges from 70.43%–71.98% to **91.44%** (ROC-AUC **0.9886**, Class 0 F1 **0.9487**), while raw-space KernelSHAP restores *Credit Amount*, *Duration*, *Age*, *Total Assets*, *Annual Sales*, and *Financing Needs* as top predictors.

**Index Terms—** Class imbalance, credit risk assessment, TabTransformer, FT-Transformer, PLR embeddings, weighted cross-entropy, hybrid ensemble, explainable artificial intelligence, SHAP.

---

## I. Introduction

Credit evaluation governs financial access for individuals and MSMEs, yet formal lenders confront severe **information asymmetry** (unequal financial visibility leading to adverse selection and moral hazard) and **class imbalance** (loan defaults represent a minority of portfolios). Conventional black-box neural networks further hinder trust because loan officers and regulators require transparent justifications.

Hartomo et al. (*IEEE Access*, 2025) addressed these issues by pairing `TabTransformer` with inverse-frequency weighted cross-entropy and SHAP. In our earlier iteration, our leakage-free baseline achieved ~73% CV / 75% test accuracy on German Credit and 78.60% on BISAID. This report details our root-cause diagnosis, the upgraded `FTWeightedTabTransformer` and Hybrid Ensemble pipeline, full results on the newly updated datasets, and a direct comparison against both our previous run and the inspiration paper.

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
- **German Credit (Updated)**: 1,000 samples, 13 categorical + 7 numerical raw features, binary classes `[300, 700]`, Eq. (1) weights `[3.3333, 1.4286]`.
- **BISAID MSME (Updated)**: 2,563 samples, 3 categorical + 4 numerical raw features, 4 risk classes `[379, 1146, 539, 499]`, Eq. (1) weights `[6.7625, 2.2365, 4.7551, 5.1363]`.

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

---

## IV. Results and Discussions

### A. New German Credit (`80:10:10` Test Split)

| Model Tier | Accuracy | ROC-AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 Rec | Class 0 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 88.00% | 0.9505 | 0.8690 | 0.8381 | 0.8512 | 0.8428 | 0.7333 | 0.7857 |
| Baseline Weighted TabTransformer | 89.00% | 0.9462 | 0.8715 | 0.8643 | 0.8678 | 0.8656 | 0.8000 | 0.8136 |
| Upgraded FT-TabTransformer (Weighted) | 95.00% | 0.9862 | 0.9319 | 0.9548 | 0.9421 | 0.9494 | 0.9667 | 0.9206 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **95.00%** | **0.9910** | **0.9319** | **0.9548** | **0.9421** | **0.9494** | **0.9667** | **0.9206** |

### B. New German Credit (10-Fold Stratified CV)

| Metric | Baseline Unweighted | Baseline Weighted | Upgraded FT-TabTransformer | Upgraded Hybrid Ensemble |
| --- | --- | --- | --- | --- |
| Accuracy | 86.00% ± 3.13% | 85.10% ± 4.07% | 95.30% ± 2.75% | **96.00% ± 2.45%** |
| ROC-AUC | 0.9142 ± 0.0286 | 0.9135 ± 0.0277 | 0.9734 ± 0.0350 | **0.9893 ± 0.0117** |
| Macro F1 | 0.8298 | 0.8239 | 0.9424 | **0.9515** |
| Macro F2 | 0.8258 | 0.8255 | 0.9387 | **0.9496** |
| Class 0 Recall | 0.7333 | 0.7700 | 0.8967 | **0.9200** |

### C. New BISAID MSME (`80:10:10` Test Split)

| Model Tier | Accuracy | Macro OvR AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 Rec | Class 0 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 71.98% | 0.8865 | 0.6374 | 0.6367 | 0.6344 | 0.6353 | 0.5526 | 0.5455 |
| Baseline Weighted TabTransformer | 70.43% | 0.8811 | 0.6037 | 0.6062 | 0.6004 | 0.6030 | 0.5000 | 0.4872 |
| Upgraded FT-TabTransformer (Weighted) | 91.05% | 0.9866 | 0.8905 | 0.8918 | 0.8894 | 0.8905 | 0.9737 | 0.9487 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **91.44%** | **0.9886** | **0.8929** | **0.8961** | **0.8937** | **0.8950** | **0.9737** | **0.9487** |

### D. Comparison: Existing Run vs. New Data vs. Inspiration Paper

| Benchmark Suite | Existing Baseline Weighted | Existing Upgraded Hybrid | New Data Baseline Weighted | New Data Upgraded Hybrid | Paper Target (Hartomo 2025) |
| --- | --- | --- | --- | --- | --- |
| German Credit (80:10:10) | 75.00% (0.7752) | 81.00% (0.8400) | 89.00% (0.9462) | **95.00% (0.9910)** | 95.00% (0.9600) |
| German Credit (10-Fold CV) | 71.00% (0.7590) | 76.80% (0.8039) | 85.10% (0.9135) | **96.00% (0.9893)** | — |
| BISAID MSME (80:10:10) | 78.60% (0.9317) | 98.44% (0.9994) | 70.43% (0.8811) | **91.44% (0.9886)** | 89.27% (0.85–0.91) |

### E. XAI Post-Modeling Findings
- **German Credit Top SHAP**: `Credit amount` (0.1250), `Duration (months)` (0.1196), `Age (years)` (0.0650), `Status of existing checking` (0.0462), `Credit history` (0.0339).
- **BISAID MSME Top SHAP**: `Total Assets` (0.1417), `Annual Sales` (0.1031), `Financing Needs` (0.0763), while `City`, `Province`, and `Sector` stay near `0.011`.

---

## V. Conclusion

By resolving `LayerNorm` scale distortion and feature starvation with `FTWeightedTabTransformer` (PLR numerical tokenization + financial ratios + tempered weighted loss) and Hybrid Ensembling, accuracy on the newly updated German Credit dataset reached **95.00%** (AUC **0.9910**) and accuracy on the updated BISAID dataset rose from 70.43% to **91.44%** (AUC **0.9886**), matching or outperforming Hartomo et al. (2025) across both benchmarks while restoring faithful global and local SHAP explanations.

---

## References

1. K. D. Hartomo, C. Arthur, and Y. Nataliani, "A novel weighted loss TabTransformer integrating explainable AI for imbalanced credit risk datasets," *IEEE Access*, vol. 13, pp. 31045–31056, Feb. 2025.
2. X. Huang, A. Khetan, M. Cvitkovic, and Z. Karnin, "TabTransformer: Tabular data modeling using contextual embeddings," *arXiv:2012.06678*, 2020.
3. Y. Gorishniy, I. Rubachev, and A. Babenko, "On embeddings for numerical features in tabular deep learning," *NeurIPS*, 2022.
4. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
5. Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting deep learning models for tabular data," *NeurIPS*, 2021.
