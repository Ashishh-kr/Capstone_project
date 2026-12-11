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

## Task 10: Data Leakage Demonstration

### Leakage experiment

A plain Logistic Regression model was trained using two features:

- `refund_issued`
- `delivery_time_min`

**Test ROC-AUC: 0.9975**

### Interpretation

The ROC-AUC of 0.9975 indicates nearly perfect separation between cancelled and non-cancelled orders. However, this performance is misleading because both features contain information that is unavailable when an order is placed. Using them would introduce data leakage and produce unrealistic evaluation results.

### Leakage prevention

The following columns are excluded from the final cancellation-risk model:

| Column | Decision | Reason |
|---|---|---|
| `refund_issued` | Excluded | Refund information is not available at order time. |
| `delivery_time_min` | Excluded | Actual delivery duration is known only after delivery. |
| `prep_time_min` | Excluded | Actual preparation time is not available at order time. |
| `rider_load` | Excluded | Actual rider load at dispatch is not guaranteed to be available at order time. |