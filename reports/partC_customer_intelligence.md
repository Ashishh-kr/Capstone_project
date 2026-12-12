# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## Task 1: Customer Segmentation

### Methodology

- Dataset: `customers.csv`
- Total customers: 1,800
- Selected features:
  - `monthly_orders`
  - `avg_order_value_inr`
  - `promo_share`
  - `late_night_share`
- Applied StandardScaler to standardize the four numerical features.
- Evaluated K-Means clustering for K = 2 to 7.
- Used WCSS (Within-Cluster Sum of Squares) and Dunn Index to select the number of clusters.
- K-Means configuration: `init="k-means++"`, `n_init=10`, `random_state=42`.

### K-Means Evaluation

| K | WCSS | Dunn Index |
|---:|---:|---:|
| 2 | 3587.0425 | 0.174048 |
| 3 | 900.6426 | 0.334182 |
| 4 | 811.7905 | 0.010842 |
| 5 | 741.7513 | 0.013770 |
| 6 | 702.1487 | 0.028165 |
| 7 | 667.2131 | 0.028165 |

### Selected K

K = 3 was selected because WCSS shows a major reduction from K=2 to K=3, followed by smaller improvements. K=3 also has the highest Dunn Index (0.334182), indicating the best cluster separation among the evaluated values.

## Task 2: Segment Profiles and PCA

### Segment Profiles

| Segment | Customers | Monthly Orders | Average Order Value (INR) | Promo Share | Late-Night Share |
|---:|---:|---:|---:|---:|---:|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

### Business Names and Actions

**Segment 0 — Premium Late-Night Customers**

These customers have the highest average order value and late-night share.

Suggested actions:
- Promote premium restaurants during late-night hours.
- Offer priority delivery options.
- Recommend premium meal combinations.

**Segment 1 — Low-Frequency Budget Customers**

These customers have the lowest monthly order frequency and average order value.

Suggested actions:
- Provide affordable meal bundles.
- Run customer re-engagement campaigns.
- Offer targeted incentives to encourage repeat orders.

**Segment 2 — Frequent Deal-Seeking Customers**

These customers order most frequently and have the highest promotional share.

Suggested actions:
- Provide personalized coupons.
- Introduce loyalty rewards.
- Recommend promotional restaurant offers.

These segment names and actions are business interpretations derived from the observed customer profiles.

### PCA Explained Variance

| Component | Explained Variance |
|---|---:|
| PC1 | 53.41% |
| PC2 | 40.46% |
| PC3 | 3.37% |
| PC4 | 2.76% |

Cumulative explained variance:

- First 2 components: 93.87%
- First 3 components: 97.24%
- First 4 components: 100%

**Components required for 95% variance: 3.**

The first two principal components were used to create a two-dimensional scatter plot of customer segments.

Visualization: `partC_pca_scatter.png`

**PCA limitation:** PCA maximizes overall variance rather than cluster separation. A two-dimensional projection loses some information, so visually overlapping clusters do not necessarily indicate that the original four-dimensional clusters are identical.

## Task 3: Anomaly Detection

### Methodology

Anomaly detection was performed on cleaned orders using three methods:

1. **Z-Score:** Flagged orders whose absolute Z-score for `order_value_inr` exceeded 3.
2. **IQR:** Flagged orders outside the lower and upper 1.5 × IQR fences for `order_value_inr`.
3. **Isolation Forest:** Used five features:
   - `items`
   - `order_value_inr`
   - `distance_km`
   - `prep_time_min`
   - `rider_load`

Isolation Forest configuration:
- `contamination=0.01`
- `random_state=42`
- Missing numerical feature values were imputed using the median.

The known anomaly labels were obtained by matching cleaned order IDs against `anomaly_truth.csv`.

### Dataset Information

- Raw orders: 12,400
- Cleaned orders: 11,960
- Known anomalies present after cleaning: 120

### Evaluation Results

| Method | Anomalies Detected | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Z-Score | 120 | 1.000 | 1.000 | 1.000 |
| IQR | 156 | 0.769 | 1.000 | 0.870 |
| Isolation Forest | 120 | 0.975 | 0.975 | 0.975 |

Z-Score achieved perfect precision and recall on this dataset. IQR detected all known anomalies but generated additional false positives. Isolation Forest achieved a strong balance between precision and recall.

These results are specific to the available labelled dataset and do not guarantee identical performance on future orders.

## Task 4: Sensitivity Analysis and Limitations

### Isolation Forest Sensitivity

The contamination parameter was evaluated at 0.005, 0.01 and 0.02.

| Contamination | Anomalies Detected | Precision | Recall | F1 Score |
|---:|---:|---:|---:|---:|
| 0.005 | 60 | 1.000 | 0.500 | 0.667 |
| 0.010 | 120 | 0.975 | 0.975 | 0.975 |
| 0.020 | 240 | 0.500 | 1.000 | 0.667 |

A contamination value of 0.01 provided the best precision-recall balance in this experiment.

### Deployment Approach and Limitations

The Isolation Forest model can run periodically on incoming orders and flag unusual transactions for review by the operations or fraud-detection team. A contamination value of 0.01 provided the best precision-recall balance in this experiment.

Anomaly detection is sensitive to the contamination parameter and feature distributions. Genuine unusual orders may be incorrectly flagged, while some fraudulent or abnormal orders may remain undetected. The model identifies unusual patterns, not confirmed fraud. Ground-truth labels may also be incomplete. Therefore, flagged orders should be reviewed by humans, and the model should be monitored and retrained as ordering behaviour changes.

## Task 5: Item-Based Collaborative Filtering

### Methodology

- Dataset: `interactions.csv`
- Total ratings: 19,694
- Columns: `user_id`, `restaurant_id`, `rating`
- Training/testing split: 80/20
- `random_state=42`
- Created a user-restaurant rating matrix using training data.
- Applied user mean-centering.
- Calculated item-item cosine similarity.
- Predicted ratings using similarity-weighted deviations from user means.
- Recommended the top five unrated restaurants for users 1, 2 and 3.

**Neighbour rule:** For each candidate restaurant, the model uses all restaurants already rated by the user as neighbours. It calculates a similarity-weighted sum of the user's mean-centred ratings and normalizes it by the sum of absolute cosine similarities. If usable neighbour information is unavailable, the prediction falls back to the user's mean rating.

### Matrix Information

| Metric | Result |
|---|---:|
| Training ratings | 15,755 |
| Testing ratings | 3,939 |
| Rating matrix shape | 2,991 × 80 |
| Matrix sparsity | 93.42% |

### RMSE Comparison

| Model | RMSE |
|---|---:|
| Global Mean Baseline | 1.1751 |
| Item-Based Collaborative Filtering | 1.0683 |

Item-Based Collaborative Filtering reduced RMSE by approximately 9.08% compared with the global mean baseline.

### Top 5 Restaurant Recommendations

**User 1**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 1 | 2.000 |
| 2 | 2 | 2.000 |
| 3 | 3 | 2.000 |
| 4 | 4 | 2.000 |
| 5 | 5 | 2.000 |

**User 2**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 59 | 4.133 |
| 2 | 35 | 4.129 |
| 3 | 55 | 4.080 |
| 4 | 68 | 4.078 |
| 5 | 58 | 4.066 |

**User 3**

| Rank | Restaurant ID | Predicted Rating |
|---:|---:|---:|
| 1 | 72 | 3.835 |
| 2 | 64 | 3.783 |
| 3 | 63 | 3.719 |
| 4 | 47 | 3.683 |
| 5 | 41 | 3.675 |

### Recommendation Limitations

User 1 has only four training