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

## Task 11: Logistic Regression Baselines

Two Logistic Regression classifiers were trained using the leak-free order-time feature set:

1. Default Logistic Regression.
2. Class-weighted Logistic Regression using `class_weight="balanced"`.

Both models used median imputation and standard scaling for numerical features, most-frequent imputation and one-hot encoding with `drop="first"` for categorical features.

### Default Logistic Regression

**Confusion Matrix**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2231 | 4 |
| Actual 1 | 153 | 4 |

- Precision: 0.5000
- Recall: 0.0255
- F1-score: 0.0485

### Class-weighted Logistic Regression

**Confusion Matrix**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1588 | 647 |
| Actual 1 | 48 | 109 |

- Precision: 0.1442
- Recall: 0.6943
- F1-score: 0.2388

### Manual metric verification

Precision, recall and F1-score were independently calculated from TP, FP and FN values for both models. All manually calculated values matched the corresponding scikit-learn metrics.

**Manual verification: PASSED**

### Five test-order predictions

The following predictions are from the default Logistic Regression model.

| Actual class | Predicted class | Cancellation probability |
|---:|---:|---:|
| 0 | 0 | 0.039836 |
| 0 | 0 | 0.029862 |
| 0 | 0 | 0.033978 |
| 0 | 0 | 0.012529 |
| 1 | 0 | 0.102407 |

### Observation

The default model achieved very low recall and identified only 4 of the 157 cancelled test orders. Class weighting increased recall to 69.43%, identifying 109 cancelled orders, but also increased false positives to 647. This demonstrates the precision-recall trade-off in imbalanced classification.

## Task 12: Five-Fold Cross-Validation and Model Selection

### Experimental protocol

- Used StratifiedKFold with 5 splits.
- Enabled shuffling with `random_state=42`.
- Evaluated all five models using the same cross-validation folds.
- Compared mean Precision, Recall, F1, PR-AUC and ROC-AUC.
- Used the standard deviation of PR-AUC to assess variation across folds.
- Preprocessing and SMOTE were kept inside the cross-validation pipeline to avoid data leakage.

### Cross-validation results

| Model | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | PR-AUC Std | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.356667 | 0.009587 | 0.018629 | 0.191425 | 0.022372 | 0.727890 |
| Class-weighted Logistic Regression | 0.131171 | 0.626197 | 0.216833 | 0.190710 | 0.024097 | 0.725436 |
| Logistic Regression + SMOTE | 0.130799 | 0.619835 | 0.215988 | 0.187838 | 0.018298 | 0.720148 |
| Random Forest | 0.328564 | 0.071962 | 0.117715 | 0.179796 | 0.013000 | 0.723665 |
| XGBoost | 0.185260 | 0.381841 | 0.249337 | 0.170991 | 0.019298 | 0.711866 |

### Model selection

Default Logistic Regression achieved the highest mean PR-AUC of **0.191425** and was selected as the numerical winner.

However, all five models fell within one standard deviation of the winning model's mean PR-AUC. Therefore, the differences are not sufficiently large to claim a clear separation between the models.

Class-weighted Logistic Regression achieved a much higher mean recall of **0.626197**, compared with **0.009587** for the default model. Its mean PR-AUC was also very close to the winner.

### Conclusion

Default Logistic Regression was selected based on the highest mean PR-AUC. Class-weighted Logistic Regression remains a strong alternative because it identifies substantially more cancelled orders. Threshold tuning will be used in Task 14 to select an operating threshold based on the business cost of false negatives and false positives.

## Task 13: Decision Tree, Gini Impurity and Pruning

### Unpruned Decision Tree

An unlimited-depth Decision Tree Classifier using the Gini criterion was trained.

| Metric | Result |
|---|---:|
| Training PR-AUC | 1.000000 |
| Test PR-AUC | 0.070971 |
| Train-Test Gap | 0.929029 |

The tree achieved perfect training PR-AUC but performed poorly on unseen test data, indicating severe overfitting.

### Pruned Decision Tree

Pruning was performed using:

- `max_depth=5`
- `min_samples_leaf=20`
- `criterion="gini"`

| Metric | Result |
|---|---:|
| Training PR-AUC | 0.221623 |
| Test PR-AUC | 0.184163 |
| Train-Test Gap | 0.037460 |

Pruning substantially reduced the train-test gap from 0.929029 to 0.037460. Test PR-AUC improved from 0.070971 to 0.184163, indicating better generalization.

### Manual Gini Impurity Verification

The root-node Gini impurity was calculated manually:

\[
Gini=1-(p_0^2+p_1^2)
\]

| Calculation | Value |
|---|---:|
| Manual Gini | 0.12229160957371832 |
| Library Gini | 0.12229160957371843 |
| Absolute Difference | 1.11 × 10⁻¹⁶ |

The assertion with tolerance `1e-9` passed successfully.

### Pruned Tree Rules

The pruned tree rules were printed using `export_text` with a maximum display depth of 4.

The tree primarily uses distance, payment mode, order value, weather, and other engineered features to make cancellation predictions. Most displayed leaves predict the majority class, reflecting the imbalanced target distribution.

### Conclusion

The unlimited-depth tree severely overfitted the training data. Pruning improved test PR-AUC and reduced the train-test gap substantially. The pruned tree was therefore preferred over the unlimited-depth tree for this comparison.

## Task 14: Decision Threshold Tuning and Business Cost Optimization

### Threshold selection protocol

- Selected Class-weighted Logistic Regression based on its high recall and near-best mean PR-AUC in Task 12.
- Generated out-of-fold (OOF) probabilities for all 9,568 training orders using stratified five-fold cross-validation.
- Evaluated thresholds from 0.05 to 0.95 in increments of 0.01.
- Selected the threshold minimizing the specified business cost.

### Business cost function

- False Negative cost: ₹120
- False Positive cost: ₹15

Cost per 1,000 orders:

\[
\frac{120FN+15FP}{N}\times1000
\]

### Optimal threshold

The minimum OOF validation cost was obtained at a threshold of **0.63**.

| Metric | OOF Result |
|---|---:|
| Selected Threshold | 0.63 |
| Cost per 1,000 | ₹6,396.32 |
| Precision | 0.176248 |
| Recall | 0.445687 |
| TN | 7638 |
| FP | 1304 |
| FN | 347 |
| TP | 279 |

### Test-set comparison

| Metric | Default Threshold (0.50) | Tuned Threshold (0.63) |
|---|---:|---:|
| TN | 1588 | 1889 |
| FP | 647 | 346 |
| FN | 48 | 78 |
| TP | 109 | 79 |
| Precision | 0.144180 | 0.185882 |
| Recall | 0.694268 | 0.503185 |
| Cost per 1,000 | ₹6,465.30 | ₹6,082.78 |

The tuned threshold reduced test-set business cost by approximately **5.92%** compared with the default threshold.

The threshold was selected using OOF training probabilities, not test data. The test set was used only for final evaluation.

### Saved artifact

The selected threshold and cost assumptions were saved in:

`models/cancel_threshold.json`

### Conclusion

Threshold 0.63 provided a lower business cost on the held-out test set than the default 0.50 threshold. It reduced false positives while increasing false negatives, reflecting the trade-off between unnecessary alerts and missed cancellations.

## Task 15: SHAP Model Explainability

### Model and methodology

A separate XGBoost classifier was trained for tree-based explainability using the training dataset.

SHAP TreeExplainer was used to calculate feature contributions on the test dataset. The explanations use the model's raw output (log-odds/margin) scale.

### Global feature importance

The top five features ranked by mean absolute SHAP value were:

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | numeric__order_value_inr | 0.593332 |
| 2 | numeric__distance_km | 0.551904 |
| 3 | categorical__payment_mode_cod | 0.435268 |
| 4 | categorical__promo_used_0 | 0.246638 |
| 5 | numeric__avg_prep_min | 0.233064 |

Order value and delivery distance had the highest average contribution magnitudes.

### Individual order explanations

Three test orders were selected based on predicted cancellation probability.

**Highest-risk order**

- Test row index: 2138
- Actual cancellation: 1
- Predicted probability: 0.944994
- Base value: 0.294228
- Raw model output: 2.843736

Top contributions:

| Feature | SHAP Value | Direction |
|---|---:|---|
| numeric__distance_km | +0.786690 | Increases risk score |
| categorical__payment_mode_cod | +0.661443 | Increases risk score |
| numeric__order_value_inr | +0.248336 | Increases risk score |

Distance was the strongest contributor, increasing this order's cancellation score.

**Median-ish-risk order**

- Test row index: 281
- Actual cancellation: 0
- Predicted probability: 0.181898
- Base value: 0.294228
- Raw model output: -1.503544

Top contributions:

| Feature | SHAP Value | Direction |
|---|---:|---|
| numeric__distance_km | -0.875004 | Decreases risk score |
| numeric__order_value_inr | +0.329895 | Increases risk score |
| numeric__hour_sin | -0.286902 | Decreases risk score |

Distance was the strongest contributor, decreasing this order's cancellation score.

**Lowest-risk order**

- Test row index: 1940
- Actual cancellation: 0
- Predicted probability: 0.002573
- Base value: 0.294228
- Raw model output: -5.960229

Top contributions:

| Feature | SHAP Value | Direction |
|---|---:|---|
| numeric__distance_km | -1.374650 | Decreases risk score |
| numeric__order_value_inr | -1.018856 | Decreases risk score |
| numeric__rating | -1.003507 | Decreases risk score |

Distance was again the strongest contributor, decreasing the order's cancellation score.

### SHAP additivity verification

The following assertion was checked for all three selected orders:

\[
\text{Base value}+\sum_i SHAP_i
=\text{Raw model output}
\]

| Order | Absolute Difference | Verification |
|---|---:|---|
| Highest risk | 0.0 | Passed |
| Median-ish risk | 0.000000477 | Passed |
| Lowest risk | 0.000000477 | Passed |

All three checks passed the required tolerance of `1e-4`.

### Conclusion

SHAP identified order value, distance, COD payment, promotion status and average preparation time as the five most influential features by mean absolute contribution.

Individual explanations demonstrated how positive and negative feature contributions move the XGBoost raw cancellation score. All additivity checks passed successfully.

## Task 16: Final Cancellation-Risk Pipeline

### Final model selection

Selected Class-weighted Logistic Regression as the final cancellation-risk model to maintain consistency with the business-focused threshold optimization performed in Task 14.

The model was retrained on the complete training dataset using the preprocessing and feature-engineering pipeline.

### Saved artifacts

- Final pipeline: `models/cancel_pipeline.joblib`
- Decision threshold: `models/cancel_threshold.json`
- Selected classification threshold: 0.63

### Pipeline verification

The final pipeline was saved using joblib and successfully reloaded.

| Verification | Result |
|---|---:|
| Pipeline training | Successful |
| Pipeline saved | Successful |
| Pipeline size | 0.0155 MB |
| Maximum allowed size | 25 MB |
| Pipeline reload | Successful |
| Maximum prediction difference | 0.0 |
| Feature builder as first pipeline step | Verified |
| Threshold artifact | Verified |

The maximum prediction difference between the original and reloaded pipeline was 0.0, confirming that the saved pipeline reproduces identical probability predictions.

The final pipeline size is well below the 25 MB limit.

### Conclusion

Task 16 completed successfully. The final cancellation-risk pipeline and its decision-threshold artifact are saved and verified.