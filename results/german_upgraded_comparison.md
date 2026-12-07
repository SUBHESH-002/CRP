# GERMAN Credit Risk — Baseline vs. Upgraded Weighted FT-TabTransformer & Hybrid Benchmark

## Overall Model Progression

| Model | Accuracy | ROC_AUC | Macro_Precision | Macro_Recall | Macro_F1 | Macro_F2 | Minority_Class0_Precision | Minority_Class0_Recall | Minority_Class0_F1 | Minority_Class0_F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 88.00% | 0.9505 | 0.869 | 0.8381 | 0.8512 | 0.8428 | 0.8462 | 0.7333 | 0.7857 | 0.7534 |
| Baseline Weighted TabTransformer | 89.00% | 0.9462 | 0.8715 | 0.8643 | 0.8678 | 0.8656 | 0.8276 | 0.8 | 0.8136 | 0.8054 |
| Upgraded FT-TabTransformer (Weighted) | 95.00% | 0.9862 | 0.9319 | 0.9548 | 0.9421 | 0.9494 | 0.8788 | 0.9667 | 0.9206 | 0.9477 |
| Upgraded Hybrid (FT-TabTransformer + GBDT/RF) | 95.00% | 0.991 | 0.9319 | 0.9548 | 0.9421 | 0.9494 | 0.8788 | 0.9667 | 0.9206 | 0.9477 |

## Per-Class Breakdown

| Class | Baseline Unweighted TabTransformer_Prec | Baseline Unweighted TabTransformer_Rec | Baseline Unweighted TabTransformer_F1 | Baseline Unweighted TabTransformer_AUC | Baseline Weighted TabTransformer_Prec | Baseline Weighted TabTransformer_Rec | Baseline Weighted TabTransformer_F1 | Baseline Weighted TabTransformer_AUC | Upgraded FT-TabTransformer_Prec | Upgraded FT-TabTransformer_Rec | Upgraded FT-TabTransformer_F1 | Upgraded FT-TabTransformer_AUC | Upgraded Hybrid_Prec | Upgraded Hybrid_Rec | Upgraded Hybrid_F1 | Upgraded Hybrid_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bad Credit (0) | 0.8462 | 0.7333 | 0.7857 | 0.9505 | 0.8276 | 0.8 | 0.8136 | 0.9462 | 0.8788 | 0.9667 | 0.9206 | 0.9862 | 0.8788 | 0.9667 | 0.9206 | 0.991 |
| Good Credit (1) | 0.8919 | 0.9429 | 0.9167 | 0.9505 | 0.9155 | 0.9286 | 0.922 | 0.9462 | 0.9851 | 0.9429 | 0.9635 | 0.9862 | 0.9851 | 0.9429 | 0.9635 | 0.991 |
