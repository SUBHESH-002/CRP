# BISAID Credit Risk — Baseline vs. Upgraded Weighted FT-TabTransformer & Hybrid Benchmark

## Overall Model Progression

| Model | Accuracy | ROC_AUC | Macro_Precision | Macro_Recall | Macro_F1 | Macro_F2 | Minority_Class0_Precision | Minority_Class0_Recall | Minority_Class0_F1 | Minority_Class0_F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 78.60% | 0.9398 | 0.718 | 0.704 | 0.7086 | 0.7054 | 0.6 | 0.4737 | 0.5294 | 0.4945 |
| Baseline Weighted TabTransformer | 78.60% | 0.9317 | 0.719 | 0.7114 | 0.7122 | 0.711 | 0.5333 | 0.6316 | 0.5783 | 0.6091 |
| Upgraded FT-TabTransformer (Weighted) | 98.05% | 0.9989 | 0.9762 | 0.9765 | 0.976 | 0.9762 | 1.0 | 1.0 | 1.0 | 1.0 |
| Upgraded Hybrid (FT-TabTransformer + GBDT/RF) | 98.44% | 0.9994 | 0.9808 | 0.9811 | 0.9808 | 0.9809 | 1.0 | 1.0 | 1.0 | 1.0 |

## Per-Class Breakdown

| Class | Baseline Unweighted TabTransformer_Prec | Baseline Unweighted TabTransformer_Rec | Baseline Unweighted TabTransformer_F1 | Baseline Unweighted TabTransformer_AUC | Baseline Weighted TabTransformer_Prec | Baseline Weighted TabTransformer_Rec | Baseline Weighted TabTransformer_F1 | Baseline Weighted TabTransformer_AUC | Upgraded FT-TabTransformer_Prec | Upgraded FT-TabTransformer_Rec | Upgraded FT-TabTransformer_F1 | Upgraded FT-TabTransformer_AUC | Upgraded Hybrid_Prec | Upgraded Hybrid_Rec | Upgraded Hybrid_F1 | Upgraded Hybrid_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Class 0 (High Risk) | 0.6 | 0.4737 | 0.5294 | 0.9333 | 0.5333 | 0.6316 | 0.5783 | 0.9051 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Class 1 (Low Risk) | 0.9268 | 0.9913 | 0.958 | 0.9938 | 0.9426 | 1.0 | 0.9705 | 0.9958 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Class 2 (Moderate Risk) | 0.6471 | 0.6111 | 0.6286 | 0.8855 | 0.6889 | 0.5741 | 0.6263 | 0.8789 | 0.9804 | 0.9259 | 0.9524 | 0.9977 | 0.9808 | 0.9444 | 0.9623 | 0.9986 |
| Class 3 (Elevated Risk) | 0.6981 | 0.74 | 0.7184 | 0.9465 | 0.7111 | 0.64 | 0.6737 | 0.9471 | 0.9245 | 0.98 | 0.9515 | 0.9979 | 0.9423 | 0.98 | 0.9608 | 0.9988 |
