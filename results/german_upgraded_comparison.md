# GERMAN Credit Risk — Baseline vs. Upgraded Weighted FT-TabTransformer & Hybrid Benchmark

## Overall Model Progression

| Model | Accuracy | ROC_AUC | Macro_Precision | Macro_Recall | Macro_F1 | Macro_F2 | Minority_Class0_Precision | Minority_Class0_Recall | Minority_Class0_F1 | Minority_Class0_F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline Unweighted TabTransformer | 74.00% | 0.7848 | 0.6961 | 0.7095 | 0.7013 | 0.7058 | 0.5588 | 0.6333 | 0.5938 | 0.6169 |
| Baseline Weighted TabTransformer | 75.00% | 0.7752 | 0.7165 | 0.7452 | 0.7234 | 0.7345 | 0.5641 | 0.7333 | 0.6377 | 0.6918 |
| Upgraded FT-TabTransformer (Weighted) | 77.00% | 0.8181 | 0.7267 | 0.7024 | 0.7116 | 0.7054 | 0.64 | 0.5333 | 0.5818 | 0.5517 |
| Upgraded Hybrid (FT-TabTransformer + GBDT/RF) | 81.00% | 0.84 | 0.7744 | 0.769 | 0.7716 | 0.77 | 0.6897 | 0.6667 | 0.678 | 0.6711 |

## Per-Class Breakdown

| Class | Baseline Unweighted TabTransformer_Prec | Baseline Unweighted TabTransformer_Rec | Baseline Unweighted TabTransformer_F1 | Baseline Unweighted TabTransformer_AUC | Baseline Weighted TabTransformer_Prec | Baseline Weighted TabTransformer_Rec | Baseline Weighted TabTransformer_F1 | Baseline Weighted TabTransformer_AUC | Upgraded FT-TabTransformer_Prec | Upgraded FT-TabTransformer_Rec | Upgraded FT-TabTransformer_F1 | Upgraded FT-TabTransformer_AUC | Upgraded Hybrid_Prec | Upgraded Hybrid_Rec | Upgraded Hybrid_F1 | Upgraded Hybrid_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bad Credit (0) | 0.5588 | 0.6333 | 0.5938 | 0.7848 | 0.5641 | 0.7333 | 0.6377 | 0.7752 | 0.64 | 0.5333 | 0.5818 | 0.8181 | 0.6897 | 0.6667 | 0.678 | 0.84 |
| Good Credit (1) | 0.8333 | 0.7857 | 0.8088 | 0.7848 | 0.8689 | 0.7571 | 0.8092 | 0.7752 | 0.8133 | 0.8714 | 0.8414 | 0.8181 | 0.8592 | 0.8714 | 0.8652 | 0.84 |
