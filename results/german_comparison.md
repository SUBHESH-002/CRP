# GERMAN Credit Risk — Unweighted vs. Weighted TabTransformer Comparison

- **Unweighted TabTransformer Accuracy**: `88.00%` | **ROC-AUC**: `0.9505` | **Macro F2**: `0.8428`
- **Weighted Loss TabTransformer Accuracy**: `89.00%` | **ROC-AUC**: `0.9462` | **Macro F2**: `0.8656`

| Class | Unweighted_Precision | Unweighted_Recall | Unweighted_F1 | Unweighted_F2 | Unweighted_AUC | Weighted_Precision | Weighted_Recall | Weighted_F1 | Weighted_F2 | Weighted_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bad Credit (0) | 0.8462 | 0.7333 | 0.7857 | 0.7534 | 0.9505 | 0.8276 | 0.8 | 0.8136 | 0.8054 | 0.9462 |
| Good Credit (1) | 0.8919 | 0.9429 | 0.9167 | 0.9322 | 0.9505 | 0.9155 | 0.9286 | 0.922 | 0.9259 | 0.9462 |
| Macro Average / Overall | 0.869 | 0.8381 | 0.8512 | 0.8428 | 0.9505 | 0.8715 | 0.8643 | 0.8678 | 0.8656 | 0.9462 |
