# GERMAN Credit Risk — Unweighted vs. Weighted TabTransformer Comparison

- **Unweighted TabTransformer Accuracy**: `74.00%` | **ROC-AUC**: `0.7848` | **Macro F2**: `0.7058`
- **Weighted Loss TabTransformer Accuracy**: `75.00%` | **ROC-AUC**: `0.7752` | **Macro F2**: `0.7345`

| Class | Unweighted_Precision | Unweighted_Recall | Unweighted_F1 | Unweighted_F2 | Unweighted_AUC | Weighted_Precision | Weighted_Recall | Weighted_F1 | Weighted_F2 | Weighted_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bad Credit (0) | 0.5588 | 0.6333 | 0.5938 | 0.6169 | 0.7848 | 0.5641 | 0.7333 | 0.6377 | 0.6918 | 0.7752 |
| Good Credit (1) | 0.8333 | 0.7857 | 0.8088 | 0.7948 | 0.7848 | 0.8689 | 0.7571 | 0.8092 | 0.7771 | 0.7752 |
| Macro Average / Overall | 0.6961 | 0.7095 | 0.7013 | 0.7058 | 0.7848 | 0.7165 | 0.7452 | 0.7234 | 0.7345 | 0.7752 |
