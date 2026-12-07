# BISAID Credit Risk — Baseline vs. Upgraded Weighted FT-TabTransformer & Hybrid Benchmark

## Overall Model Progression

| Model | Accuracy | ROC_AUC | Macro_Precision | Macro_Recall | Macro_F1 | Macro_F2 | Minority_Class0_Precision | Minority_Class0_Recall | Minority_Class0_F1 | Minority_Class0_F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 71.98% | 0.8865 | 0.6374 | 0.6367 | 0.6344 | 0.6353 | 0.5385 | 0.5526 | 0.5455 | 0.5497 |
| Baseline Weighted TabTransformer | 70.43% | 0.8811 | 0.6037 | 0.6062 | 0.6004 | 0.603 | 0.475 | 0.5 | 0.4872 | 0.4948 |
| Upgraded FT-TabTransformer (Weighted) | 91.05% | 0.9866 | 0.8905 | 0.8918 | 0.8894 | 0.8905 | 0.925 | 0.9737 | 0.9487 | 0.9635 |
| Upgraded Hybrid (FT-TabTransformer + GBDT/RF) | 91.44% | 0.9886 | 0.8929 | 0.8961 | 0.8937 | 0.895 | 0.925 | 0.9737 | 0.9487 | 0.9635 |

## Per-Class Breakdown

| Class | Baseline Unweighted TabTransformer_Prec | Baseline Unweighted TabTransformer_Rec | Baseline Unweighted TabTransformer_F1 | Baseline Unweighted TabTransformer_AUC | Baseline Weighted TabTransformer_Prec | Baseline Weighted TabTransformer_Rec | Baseline Weighted TabTransformer_F1 | Baseline Weighted TabTransformer_AUC | Upgraded FT-TabTransformer_Prec | Upgraded FT-TabTransformer_Rec | Upgraded FT-TabTransformer_F1 | Upgraded FT-TabTransformer_AUC | Upgraded Hybrid_Prec | Upgraded Hybrid_Rec | Upgraded Hybrid_F1 | Upgraded Hybrid_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Class 0 (High Risk) | 0.5385 | 0.5526 | 0.5455 | 0.8953 | 0.475 | 0.5 | 0.4872 | 0.8885 | 0.925 | 0.9737 | 0.9487 | 0.9987 | 0.925 | 0.9737 | 0.9487 | 0.9988 |
| Class 1 (Low Risk) | 0.8952 | 0.9652 | 0.9289 | 0.9792 | 0.9268 | 0.9913 | 0.958 | 0.9903 | 0.9744 | 0.9913 | 0.9828 | 0.9994 | 0.9828 | 0.9913 | 0.987 | 0.9997 |
| Class 2 (Moderate Risk) | 0.5122 | 0.3889 | 0.4421 | 0.7686 | 0.4865 | 0.3333 | 0.3956 | 0.7619 | 0.8478 | 0.7222 | 0.78 | 0.9687 | 0.8367 | 0.7593 | 0.7961 | 0.9745 |
| Class 3 (Elevated Risk) | 0.6038 | 0.64 | 0.6214 | 0.9028 | 0.5263 | 0.6 | 0.5607 | 0.8836 | 0.8148 | 0.88 | 0.8462 | 0.9794 | 0.8269 | 0.86 | 0.8431 | 0.9815 |
