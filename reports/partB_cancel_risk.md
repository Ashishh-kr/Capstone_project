# Stage 2: Cancellation-Risk Classification

## Task 9: Class Imbalance and Baseline Metrics

### Positive class
The positive class is `cancelled = 1`, representing orders that were cancelled.

### Class distribution

| Dataset | Non-cancelled (0) | Cancelled (1) | Total |
|---|---:|---:|---:|
| Training | 8,942 | 626 | 9,568 |
| Test | 2,235 | 157 | 2,392 |

### Baseline performance

- Never-cancelled dummy classifier test accuracy: **0.9344 (93.44%)**
- Test positive-class rate: **0.0656 (6.56%)**
- No-skill PR-AUC: **0.0656**

The dummy classifier predicts every order as non-cancelled. Despite achieving 93.44% accuracy, it fails to identify any cancelled order.

### Why accuracy and ROC-AUC are not sufficient

Accuracy can be misleading because the majority class (non-cancelled orders) dominates the dataset, allowing a model to achieve high accuracy while failing to identify cancelled orders. ROC-AUC measures ranking performance across thresholds but does not directly show how reliable positive predictions are when cancellations are rare; therefore, PR-AUC is preferred because it focuses on precision and recall for the minority class.