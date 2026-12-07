# BISAID Credit Risk — Unweighted vs. Weighted TabTransformer Comparison

- **Unweighted TabTransformer Accuracy**: `71.98%` | **ROC-AUC**: `0.8865` | **Macro F2**: `0.6353`
- **Weighted Loss TabTransformer Accuracy**: `70.43%` | **ROC-AUC**: `0.8811` | **Macro F2**: `0.6030`

| Class | Unweighted_Precision | Unweighted_Recall | Unweighted_F1 | Unweighted_F2 | Unweighted_AUC | Weighted_Precision | Weighted_Recall | Weighted_F1 | Weighted_F2 | Weighted_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Class 0 (High Risk) | 0.5385 | 0.5526 | 0.5455 | 0.5497 | 0.8953 | 0.475 | 0.5 | 0.4872 | 0.4948 | 0.8885 |
| Class 1 (Low Risk) | 0.8952 | 0.9652 | 0.9289 | 0.9503 | 0.9792 | 0.9268 | 0.9913 | 0.958 | 0.9777 | 0.9903 |
| Class 2 (Moderate Risk) | 0.5122 | 0.3889 | 0.4421 | 0.4086 | 0.7686 | 0.4865 | 0.3333 | 0.3956 | 0.3557 | 0.7619 |
| Class 3 (Elevated Risk) | 0.6038 | 0.64 | 0.6214 | 0.6324 | 0.9028 | 0.5263 | 0.6 | 0.5607 | 0.5837 | 0.8836 |
| Macro Average / Overall | 0.6374 | 0.6367 | 0.6344 | 0.6353 | 0.8865 | 0.6037 | 0.6062 | 0.6004 | 0.603 | 0.8811 |
