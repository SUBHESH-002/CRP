# BISAID Credit Risk — Unweighted vs. Weighted TabTransformer Comparison

- **Unweighted TabTransformer Accuracy**: `78.60%` | **ROC-AUC**: `0.9398` | **Macro F2**: `0.7054`
- **Weighted Loss TabTransformer Accuracy**: `78.60%` | **ROC-AUC**: `0.9317` | **Macro F2**: `0.7110`

| Class | Unweighted_Precision | Unweighted_Recall | Unweighted_F1 | Unweighted_F2 | Unweighted_AUC | Weighted_Precision | Weighted_Recall | Weighted_F1 | Weighted_F2 | Weighted_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Class 0 (High Risk) | 0.6 | 0.4737 | 0.5294 | 0.4945 | 0.9333 | 0.5333 | 0.6316 | 0.5783 | 0.6091 | 0.9051 |
| Class 1 (Low Risk) | 0.9268 | 0.9913 | 0.958 | 0.9777 | 0.9938 | 0.9426 | 1.0 | 0.9705 | 0.988 | 0.9958 |
| Class 2 (Moderate Risk) | 0.6471 | 0.6111 | 0.6286 | 0.618 | 0.8855 | 0.6889 | 0.5741 | 0.6263 | 0.5939 | 0.8789 |
| Class 3 (Elevated Risk) | 0.6981 | 0.74 | 0.7184 | 0.7312 | 0.9465 | 0.7111 | 0.64 | 0.6737 | 0.6531 | 0.9471 |
| Macro Average / Overall | 0.718 | 0.704 | 0.7086 | 0.7054 | 0.9398 | 0.719 | 0.7114 | 0.7122 | 0.711 | 0.9317 |
