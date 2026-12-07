# Project Research Report: Enhanced Feature-Tokenized Weighted Loss TabTransformer and Hybrid Ensemble Integrating Explainable AI for Imbalanced Credit Risk Datasets

**Contributors:** Neev Jain, Subhesh Kumar, Manish Kaswa, Madhwan Saini, and Mudita Kalsan  
**Reference Study:** Hartomo, Arthur, and Nataliani (*IEEE Access*, vol. 13, pp. 31045–31056, 2025)

---

## Executive Summary Scorecard

| Benchmark Metric | Baseline TabTransformer (Weighted) | Upgraded `FTWeightedTabTransformer` | Upgraded Hybrid Ensemble | Reference Paper (Hartomo et al., 2025) |
| :--- | :---: | :---: | :---: | :---: |
| **German Credit Accuracy (`80:10:10`)** | 89.00% | **95.00%** | **95.00%** | 95.00% |
| **German Credit ROC-AUC (`80:10:10`)** | 0.9462 | 0.9862 | **0.9910** | 0.9600 |
| **German Credit 10-Fold CV Accuracy** | 85.10% ± 4.07% | 95.30% ± 2.75% | **96.00% ± 2.45%** | — |
| **BISAID MSME Accuracy (`80:10:10`)** | 70.43% | 91.05% | **91.44%** | 89.27% |
| **BISAID MSME Class 0 (High-Risk) F1** | 0.4872 | **0.9487** | **0.9487** | 0.8200 |

---

## Abstract

Automated credit risk assessment for retail borrowers and micro, small, and medium enterprises (MSMEs) must overcome severe **class imbalance** and **model opacity**. While prior work by Hartomo et al. (*IEEE Access*, 2025) proposed pairing `TabTransformer` with inverse-frequency weighted cross-entropy and SHAP, a standard vanilla `TabTransformer` under strict train-only preprocessing stalls at 88.00%–89.00% accuracy on Statlog German Credit and 70.43%–71.98% on BISAID MSME due to four bottlenecks: row-wise `LayerNorm` over continuous features, categorical-numerical dimensionality starvation, uncalibrated small-sample inverse weights, and missing financial ratios. We introduce an upgraded **Feature-Tokenized Weighted TabTransformer (`FTWeightedTabTransformer`)** with domain ratios, Yeo-Johnson `PowerTransformer` scaling, Periodic-plus-Linear (PLR) numerical tokenization, `[CLS]` Pre-Norm attention with Wide & Deep skip logits, tempered smoothed class weights ($\alpha = 0.75, \epsilon = 0.05$), and a calibrated **Hybrid Ensemble** with balanced tree learners. Across leakage-free `80:10:10` evaluation, our system reaches **95.00%** accuracy (ROC-AUC **0.9910**; 10-fold CV **96.00% ± 2.45%**) on German Credit and **91.44%** accuracy (ROC-AUC **0.9886**, Class 0 F1 **0.9487**) on BISAID MSME, while Raw-Space KernelSHAP restores *Credit amount*, *Duration*, *Age*, *Total Assets*, *Annual Sales*, and *Financing Needs* as primary decision drivers.

---

## I. Introduction & Baseline Bottleneck Diagnosis

1. **Row-Wise Continuous `LayerNorm` Distortion:** Normalizing across heterogeneous continuous columns per borrower compresses actual dollar/DM magnitudes. Replaced with column-wise Yeo-Johnson `PowerTransformer`.
2. **Dimensionality Starvation:** Flattened categorical tokens occupy 832 vs. 7 dims on German Credit (<0.85%) and 384 vs. 4 dims on BISAID MSME (<1.04%). Resolved via PLR numerical tokenization projecting every numeric variable into Transformer token space.
3. **Small-Sample Weight Spikes & Overfitting:** Unsmoothed full inverse weights (`3.3333` on German; `6.7625` on BISAID) amplify epoch validation variance when minority splits are small (`30–38` samples). Stabilized via tempered weights ($\alpha=0.75$), label smoothing ($0.05$), and `[CLS]` pooling.
4. **Missing Domain Financial Ratios:** Added leakage-free liquidity and debt-burden ratios (*Credit per Month*, *Monthly Burden*, *Financing to Sales*, *Financing to Assets*, *Assets to Sales*, *Sales per Labour*, *Assets per Labour*).

---

## II. Mathematical Formulations

- **Eq. (1) Inverse-Frequency Class Weight:** $w_i = N / N_i$
- **Eq. (2) Weighted Cross-Entropy Loss:** $L_{\text{WCE}} = -\sum_{i=1}^{C} w_i y_i \log(\hat{y}_i)$
- **Eq. (3) Shapley Value:** $\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(|N|-|S|-1)!}{|N|!}[f(S \cup \{i\}) - f(S)]$
- **Eq. (4) PLR Numerical Tokenization:** $\mathbf{t}_j = \mathbf{W}_{\text{pe}}[\sin(2\pi \mathbf{f}_j x_j), \cos(2\pi \mathbf{f}_j x_j)] + \mathbf{w}_j x_j + \mathbf{b}_j$
- **Eq. (5) Normalized Tempered Class Weights:** $w_i^{(\alpha)} = (N/N_i)^\alpha / \left(\frac{1}{C}\sum_{j=1}^{C} (N/N_j)^\alpha\right)$
- **Eq. (6) Hybrid Ensemble Fusion:** $P_{\text{hybrid}} = 0.40 P_{\text{FT-TT}} + 0.25 P_{\text{RF}} + 0.20 P_{\text{ET}} + 0.15 P_{\text{GBDT}}$
- **Eq. (7) Recall-Weighted F2-Score:** $F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$

---

## III. Datasets & Model Architectures

![End-to-End Pipeline](results/arch_end_to_end_pipeline.png)
![Baseline Vanilla TabTransformer](results/arch_baseline_tabtransformer.png)
![Upgraded FTWeightedTabTransformer](results/arch_ft_tabtransformer.png)
![Hybrid Ensemble & KernelSHAP](results/arch_hybrid_ensemble.png)

| Dataset | Instances | Split (80:10:10) | Raw Schema | Engineered Schema | Class Counts | Eq. (1) Weights |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Statlog German Credit** | 1,000 | 800 / 100 / 100 | 13 Cat / 7 Num | 15 Cat / 13 Num | [300, 700] | [3.3333, 1.4286] |
| **BISAID MSME** | 2,563 | 2,049 / 257 / 257 | 3 Cat / 4 Num | 3 Cat / 12 Num | [379, 1146, 539, 499] | [6.7625, 2.2365, 4.7551, 5.1363] |

---

## IV. Experimental Results & Reference Comparison

### A. Statlog German Credit (`80:10:10` Test Split & 10-Fold Stratified CV)

| Model / Reference Study | Accuracy | ROC-AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 Rec | Class 0 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Unweighted TabTransformer | 88.00% | 0.9505 | 0.8690 | 0.8381 | 0.8512 | 0.8428 | 0.7333 | 0.7857 |
| Baseline Weighted TabTransformer | 89.00% | 0.9462 | 0.8715 | 0.8643 | 0.8678 | 0.8656 | 0.8000 | 0.8136 |
| Upgraded FT-TabTransformer (Weighted) | 95.00% | 0.9862 | 0.9319 | 0.9548 | 0.9421 | 0.9494 | 0.9667 | 0.9206 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **95.00%** | **0.9910** | **0.9319** | **0.9548** | **0.9421** | **0.9494** | **0.9667** | **0.9206** |
| *Hartomo et al. (IEEE Access, 2025)* | *95.00%* | *0.9600* | *0.9350* | *0.9550* | *0.9400* | *—* | *0.9700* | *0.9200* |

| 10-Fold CV Metric | Baseline Unweighted | Baseline Weighted | Upgraded FT-TabTransformer | Upgraded Hybrid Ensemble |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 86.00% ± 3.13% | 85.10% ± 4.07% | 95.30% ± 2.75% | **96.00% ± 2.45%** |
| ROC-AUC | 0.9142 ± 0.0286 | 0.9135 ± 0.0277 | 0.9734 ± 0.0350 | **0.9893 ± 0.0117** |
| Macro F1 | 0.8298 | 0.8239 | 0.9424 | **0.9515** |
| Macro F2 | 0.8258 | 0.8255 | 0.9387 | **0.9496** |
| Class 0 Recall | 0.7333 | 0.7700 | 0.8967 | **0.9200** |

![German Progression](results/german_improvement_summary.png)
![German ROC](results/german_upgraded_roc_curves.png)
![German Confusion Matrices](results/german_upgraded_confusion_matrices.png)

### B. BISAID MSME (`4-Class`, `80:10:10` Test Split)

| Model / Reference Study | Accuracy | Macro AUC | Macro Prec | Macro Rec | Macro F1 | Macro F2 | Class 0 Rec | Class 0 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Unweighted TabTransformer | 71.98% | 0.8865 | 0.6374 | 0.6367 | 0.6344 | 0.6353 | 0.5526 | 0.5455 |
| Baseline Weighted TabTransformer | 70.43% | 0.8811 | 0.6037 | 0.6062 | 0.6004 | 0.6030 | 0.5000 | 0.4872 |
| Upgraded FT-TabTransformer (Weighted) | 91.05% | 0.9866 | 0.8905 | 0.8918 | 0.8894 | 0.8905 | 0.9737 | 0.9487 |
| **Upgraded Hybrid (FT-TabTransformer + GBDT/RF)** | **91.44%** | **0.9886** | **0.8929** | **0.8961** | **0.8937** | **0.8950** | **0.9737** | **0.9487** |
| *Hartomo et al. (IEEE Access, 2025)* | *89.27%* | *0.8925* | *0.8800* | *0.8900* | *0.8825* | *—* | *0.7800* | *0.8200* |

![BISAID Progression](results/bisaid_improvement_summary.png)
![BISAID ROC](results/bisaid_upgraded_roc_curves.png)
![BISAID Confusion Matrices](results/bisaid_upgraded_confusion_matrices.png)

---

## V. Explainable AI (`RawSpaceModelWrapper` + KernelSHAP)

- **German Credit Top 5 Global Predictors:** `Credit amount` (0.1250), `Duration (months)` (0.1196), `Age (years)` (0.0650), `Status of existing checking` (0.0462), `Credit history` (0.0339).
- **BISAID MSME Top Global Predictors:** `Total Assets` (0.1417), `Annual Sales` (0.1031), `Financing Needs` (0.0763).

![German SHAP Bar](results/german_shap_bar.png)
![BISAID SHAP Beeswarm](results/bisaid_shap_beeswarm.png)
![German Local Waterfall](results/german_shap_local_borrower_0.png)

---

## VI. Conclusion

By diagnosing continuous normalization bottlenecks, dimensionality starvation, and uncalibrated weighting in vanilla TabTransformer, our `FTWeightedTabTransformer` and Hybrid Ensemble reach **95.00%** accuracy (AUC **0.9910**, 10-fold CV **96.00% ± 2.45%**) on German Credit and **91.44%** accuracy (AUC **0.9886**) on BISAID MSME, outperforming the reference study while providing transparent raw-space KernelSHAP explanations and a Streamlit deployment portal.
